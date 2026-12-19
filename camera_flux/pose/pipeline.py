"""GEM-X native77 body-motion pipeline."""

from __future__ import annotations

import gc
import logging
import os
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from camera_flux._errors import is_oom_error
from camera_flux.types import ActorTrack, Camera, CameraFluxError, Clip, Motion, PoseResult

from ._convert import (
    build_intrinsics,
    build_motion,
    derive_static_camera,
    extract_soma_rig,
    fit_fixed_world_from_camera,
    rotvec_to_matrix,
    smooth_depth_preserve_rays,
)
from ._detect import detect_track_strided
from ._floor import contact_mask_from_logits, remove_floor_drift
from ._frames import LazyResampledFrames
from ._timeline import (
    GEMX_FPS,
    resample_boxes,
    resample_positions,
    resample_rotations,
    source_sample_positions,
)

logger = logging.getLogger(__name__)

# Single switch for GEM-X contact and ground correction (uses py-soma-x only;
# no FFmpeg and no rendering).
ENABLE_POSTPROCESS = True

# Run YOLOX on every frame when using GPU; strided CPU detection lagged fast arms.
DETECT_STRIDE = 1

# Slow Gaussian floor-height smoother (seconds) over foot-contact frames.
FLOOR_SIGMA_SECONDS = 0.35

# Small upward clearance (m) so foot-joint centers stay at or above y = 0.
FLOOR_SOLE_CLEARANCE_M = 0.008

# Gentle ray-preserving camera-space depth smoother (seconds) for static camera mode.
DEPTH_SMOOTH_SIGMA_SECONDS = 0.12

# High-pass anchor (seconds) blending GEM-X's contact-locked root translation
# with the fixed-camera trajectory in (X, Z) so feet stay locked without drifting
# far off the video.
STATIC_ANCHOR_SIGMA_SECONDS = 0.35

# Fail loudly if the tracked primary actor is visible in fewer than half of the frames.
MIN_ACTOR_VISIBLE_FRACTION = 0.5

# Edge margin (clip px) and minimum mean 2D keypoint confidence for static-camera fit.
STATIC_FIT_EDGE_MARGIN_PX = 4.0
STATIC_FIT_MIN_CONFIDENCE = 0.5
STATIC_FIT_MIN_FRAMES = 5

REQUIRED_WEIGHT_FILES = (
    "gem-x/body_config.json",
    "gem-x/body_video_native77.yaml",
    "gem-x/motion_native77.yaml",
    "gem-x/motion_stats_raw.npz",
    "gem-x/motion_native77_e774_s292175.ckpt",
    "gem-x/vitpose.pth",
    "gem-x/body_s240000.ckpt",
    "soma-x/SOMA_neutral.npz",
    "soma-x/SOMA_template_rig.usda",
    "soma-x/SOMA_procedural_transforms.json",
    "yolox/yolox_x.onnx",
)

_DLL_DIR_HANDLES: list[Any] = []


def _check_weights(weights_dir: Path) -> None:
    missing = [rel for rel in REQUIRED_WEIGHT_FILES if not (weights_dir / rel).is_file()]
    if missing:
        listed = ", ".join(missing)
        raise CameraFluxError(
            f"Missing pose model weights in {weights_dir}: {listed}. "
            "Run the weight download step before running pose estimation."
        )


def _free_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _configure_onnxruntime():
    """Import onnxruntime and disable telemetry before any session is created."""
    import onnxruntime as ort

    disable = getattr(ort, "disable_telemetry_events", None)
    if callable(disable):
        disable()
    return ort


def _onnxruntime_error_types() -> tuple[type[BaseException], ...]:
    """Return ONNX Runtime exception classes (they inherit from Exception, not RuntimeError)."""
    try:
        from onnxruntime.capi import onnxruntime_pybind11_state as ort_state
    except Exception:
        return ()
    return tuple(
        val
        for val in vars(ort_state).values()
        if isinstance(val, type) and issubclass(val, BaseException)
    )


def _is_onnxruntime_error(exc: BaseException) -> bool:
    if isinstance(exc, _onnxruntime_error_types()):
        return True
    return type(exc).__module__.startswith("onnxruntime")


def _oom_error(exc: BaseException) -> CameraFluxError:
    return CameraFluxError(
        "The system ran out of memory (RAM or GPU VRAM) during pose estimation. "
        "Close other programs, use a shorter --duration, or increase the Windows paging file."
    )


def _preload_torch_cuda_dlls() -> None:
    """Expose torch's bundled CUDA 13 / cuDNN 9 DLLs to ONNX Runtime on Windows."""
    import torch

    lib_dir = Path(torch.__file__).parent / "lib"
    if not lib_dir.is_dir():
        return
    lib_str = str(lib_dir)
    if hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(lib_str))
    path_val = os.environ.get("PATH", "")
    if lib_str.lower() not in path_val.lower():
        os.environ["PATH"] = lib_str + os.pathsep + path_val
    try:
        ort = _configure_onnxruntime()
        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload(directory=lib_str)
    except Exception as exc:
        logger.debug("onnxruntime preload_dlls skipped: %s", exc)


def _create_detector(det_opts: dict[str, Any]):
    """Instantiate YOLOXONNX after disabling ORT telemetry; fall back to CPU if CUDA fails."""
    from gem.common.detectors import YOLOXONNX

    _configure_onnxruntime()
    checkpoint = det_opts.pop("checkpoint")
    req_device = det_opts.get("device", "cpu")
    try:
        return YOLOXONNX(checkpoint, **det_opts), req_device
    except Exception as exc:
        if is_oom_error(exc):
            raise
        if not (isinstance(exc, (RuntimeError, OSError)) or _is_onnxruntime_error(exc)):
            raise
        if req_device == "cpu":
            if _is_onnxruntime_error(exc):
                raise CameraFluxError(
                    f"The person detector (ONNX Runtime) failed to initialize: {exc}. "
                    "Verify weights/yolox/yolox_x.onnx is complete and valid."
                ) from exc
            raise
        logger.warning(
            "ONNX Runtime CUDA failed for YOLOX (%s). Falling back to CPU detection, "
            "which is much slower (~0.85 s/frame).",
            exc,
        )
        print(
            f"Warning: ONNX Runtime CUDA failed for YOLOX ({exc}). "
            "Falling back to CPU detection, which is much slower (~0.85 s/frame).",
            flush=True,
        )
        fallback_opts = {**det_opts, "device": "cpu"}
        try:
            return YOLOXONNX(checkpoint, **fallback_opts), "cpu"
        except Exception as cpu_exc:
            if is_oom_error(cpu_exc):
                raise
            if _is_onnxruntime_error(cpu_exc):
                raise CameraFluxError(
                    f"The person detector (ONNX Runtime) failed on CPU after CUDA fallback: "
                    f"{cpu_exc}. Verify weights/yolox/yolox_x.onnx is complete and valid."
                ) from cpu_exc
            raise


def _detector_device(torch_device: str) -> str:
    if not torch_device.startswith("cuda"):
        return "cpu"
    _preload_torch_cuda_dlls()
    try:
        ort = _configure_onnxruntime()
        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
        msg = (
            "ONNX Runtime CUDAExecutionProvider is unavailable. "
            "Falling back to CPU person detection, which is much slower (~0.85 s/frame)."
        )
    except Exception as exc:
        msg = (
            f"Could not query ONNX Runtime CUDA provider ({exc}). "
            "Falling back to CPU person detection, which is much slower (~0.85 s/frame)."
        )
    logger.warning(msg)
    print(f"Warning: {msg}", flush=True)
    return "cpu"


def _load_gemx_config(
    weights_dir: Path,
    camera_mode: Literal["static", "background"],
    intrinsics: np.ndarray,
    *,
    detector_device: str = "cpu",
) -> dict[str, Any]:
    from gem.inference.body_video import load_body_video_config

    yaml_path = weights_dir / "gem-x" / "body_video_native77.yaml"
    config = load_body_video_config(yaml_path)
    config["detector"]["checkpoint"] = str((weights_dir / "yolox" / "yolox_x.onnx").resolve())
    config["detector"]["device"] = detector_device
    config["camera"] = {
        **config.get("camera", {}),
        "mode": camera_mode,
        "intrinsics": intrinsics.tolist(),
    }
    return config


def _build_soma_adapter(soma_dir: Path, device: str):
    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig

    return SomaFixedGs1BodyAdapter(
        SomaRuntimeConfig(
            data_root=soma_dir,
            device=device,
            lod="xlo",
            mode="warp",
            apply_correctives=False,
            enable_procedural_transforms=True,
            procedural_reference="runtime",
        )
    )


def _evaluate_joints(adapter, params: dict[str, Any], device: str) -> np.ndarray:
    import torch

    with torch.inference_mode():
        out = adapter(
            global_orient=params["global_orient"].to(device),
            body_pose=params["body_pose"].to(device),
            identity_coeffs=params["identity_coeffs"].to(device),
            scale_params=params["scale_params"].to(device),
            transl=params["transl"].to(device),
            return_joints_only=True,
        )
        return out["joints"][0].detach().cpu().numpy().astype(np.float64)


def _static_fit_frame_mask(
    boxes_xyxy: np.ndarray,
    keypoints: np.ndarray,
    observed_primary: np.ndarray,
    width: int,
    height: int,
    *,
    edge_margin_px: float = STATIC_FIT_EDGE_MARGIN_PX,
    min_confidence: float = STATIC_FIT_MIN_CONFIDENCE,
    min_frames: int = STATIC_FIT_MIN_FRAMES,
) -> tuple[np.ndarray, bool]:
    """Select uncropped, observed, high-confidence frames for fitting the static camera.

    Falls back to all frames with a warning when too few frames pass the filter.
    Returns ``(mask, used_fallback)``.
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    kp = np.asarray(keypoints, dtype=np.float64)
    obs = np.asarray(observed_primary, dtype=bool)
    t_count = len(boxes)

    not_cropped = (
        (boxes[:, 0] > edge_margin_px)
        & (boxes[:, 1] > edge_margin_px)
        & (boxes[:, 2] < (width - 1 - edge_margin_px))
        & (boxes[:, 3] < (height - 1 - edge_margin_px))
    )
    high_conf = kp[:, :, 2].mean(axis=1) >= min_confidence
    mask = obs & not_cropped & high_conf

    needed = min(t_count, min_frames)
    if int(mask.sum()) < needed:
        msg = (
            f"Only {int(mask.sum())}/{t_count} frames are uncropped and high-confidence "
            f"for the static camera fit (need {needed}); falling back to all frames."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
        return np.ones(t_count, dtype=bool), True
    return mask, False


def _shift_world_origin(
    motion: Motion,
    camera: Camera,
) -> tuple[Motion, Camera, np.ndarray]:
    """Shift motion and camera horizontally so frame-0 root sits at x = z = 0."""
    offset = np.array(
        [float(motion.root_positions[0, 0]), 0.0, float(motion.root_positions[0, 2])],
        dtype=np.float64,
    )
    shifted_motion = Motion(
        fps=motion.fps,
        joint_names=motion.joint_names,
        parents=motion.parents,
        rest_positions=motion.rest_positions,
        rest_orientations=motion.rest_orientations,
        rotations=motion.rotations,
        root_positions=motion.root_positions - offset[None, :],
    )
    shifted_camera = Camera(
        intrinsics=camera.intrinsics,
        rotation=camera.rotation,
        position=camera.position - offset,
    )
    return shifted_motion, shifted_camera, offset


def _apply_static_camera_root(
    params_cam: dict[str, Any],
    params_wld_rollout: dict[str, Any],
    fps: float,
    *,
    depth_smooth_sigma_seconds: float = DEPTH_SMOOTH_SIGMA_SECONDS,
    frame_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Map camera-space root and global orientation through one fixed ``world_from_camera``."""
    import torch

    g_cam = params_cam["global_orient"][0].detach().cpu().numpy()
    g_wld = params_wld_rollout["global_orient"][0].detach().cpu().numpy()
    t_cam = params_cam["transl"][0].detach().cpu().numpy()

    r_static = fit_fixed_world_from_camera(g_cam, g_wld, frame_mask=frame_mask)
    t_cam_smooth = smooth_depth_preserve_rays(
        t_cam, fps, sigma_seconds=depth_smooth_sigma_seconds
    )
    r_body_w = np.einsum("ij,tjk->tik", r_static, rotvec_to_matrix(g_cam))
    g_w_static = Rotation.from_matrix(r_body_w).as_rotvec().astype(np.float32)
    t_w_static = (t_cam_smooth @ r_static.T).astype(np.float32)

    params_static = {
        **params_cam,
        "global_orient": torch.from_numpy(g_w_static).unsqueeze(0),
        "transl": torch.from_numpy(t_w_static).unsqueeze(0),
    }
    return params_static, r_static


def _run_anchored_contact_static(
    params_cam: dict[str, Any],
    params_wld: dict[str, Any],
    static_conf_logits,
    soma_dir: Path,
    device: str,
    fps: float,
    *,
    anchor_sigma_seconds: float = STATIC_ANCHOR_SIGMA_SECONDS,
) -> dict[str, Any]:
    """Keep GEM-X contact-locked (X, Z) micro-motion anchored to the static camera, then CCD IK."""
    import torch
    from gem.motion.postprocess.api import PostprocessBody, ieee_geometry
    from gem.motion.postprocess.contact import correct_static_pose, correct_static_translation

    t_w_cam = params_wld["transl"][0].detach().cpu().numpy().astype(np.float64)
    adapter = _build_soma_adapter(soma_dir, device)
    try:
        body = PostprocessBody(adapter)
        world = {k: v.detach().to(device) for k, v in params_wld.items()}
        logits = static_conf_logits.detach().to(device)
        dev_type = device.type if isinstance(device, torch.device) else torch.device(device).type
        with torch.inference_mode(), ieee_geometry(), torch.autocast(dev_type, enabled=False):
            t_locked_t = correct_static_translation(world, logits, body)
            t_locked = t_locked_t[0].detach().cpu().numpy().astype(np.float64)
            delta_xz = t_locked[:, [0, 2]] - t_w_cam[:, [0, 2]]
            sigma_frames = max(1.0, float(anchor_sigma_seconds) * float(fps))
            low_xz = gaussian_filter1d(delta_xz, sigma=sigma_frames, axis=0, mode="nearest")
            t_anchored = t_locked.copy()
            t_anchored[:, [0, 2]] = t_locked[:, [0, 2]] - low_xz
            world["transl"] = torch.from_numpy(t_anchored.astype(np.float32)).unsqueeze(0).to(device)
            corrected_pose = correct_static_pose(world, logits, body)
        return {
            **params_wld,
            "transl": torch.from_numpy(t_anchored.astype(np.float32)).unsqueeze(0),
            "body_pose": corrected_pose.detach().cpu(),
        }
    finally:
        del adapter
        _free_memory()


def _check_track_visibility(observed_primary: np.ndarray) -> None:
    obs = np.asarray(observed_primary, dtype=bool)
    visible = int(obs.sum())
    total = len(obs)
    if total == 0 or visible == 0:
        raise CameraFluxError(
            "No person was detected in the video. "
            "Use a clip where the actor is clearly visible."
        )
    fraction = visible / total
    if fraction < MIN_ACTOR_VISIBLE_FRACTION:
        raise CameraFluxError(
            f"The primary actor is only visible in {visible}/{total} frames "
            f"({fraction * 100:.0f}%, minimum {MIN_ACTOR_VISIBLE_FRACTION * 100:.0f}%). "
            "Use a clip with less occlusion or trimming out empty sections."
        )


def _save_raw_stage(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _run_pipeline(
    clip: Clip,
    work_dir: Path,
    weights_dir: Path,
    *,
    camera_mode: Literal["static", "background"] = "static",
    focal_px: float | None = None,
    device: str | None = None,
    detect_stride: int = DETECT_STRIDE,
    save_raw_path: Path | None = None,
    on_stage: Callable[[str, dict[str, Any]], None] | None = None,
) -> tuple[PoseResult, dict[str, Any]]:
    import torch
    from dataclasses import asdict

    from gem.common.detectors import YOLOXONNX
    from gem.common.pose2d import load_native77_detector
    from gem.inference.body_video import body_release, extract_body_features
    from gem.inference.camera_motion import camera_motion
    from gem.inference.motion import load_predictor, run_motion
    from gem.inference.postprocess import postprocess_motion_result
    from gem.motion.api import MotionConditionSpec
    from gem.motion.frontend.joint_sets import get_observation_schema
    from gem.pose.api import load_pose_checkpoint

    if camera_mode not in ("static", "background"):
        raise CameraFluxError(
            f"Unsupported camera_mode {camera_mode!r}. Use 'static' or 'background'."
        )
    if clip.frame_count <= 0:
        raise CameraFluxError("The input clip has no frames.")

    weights_dir = Path(weights_dir)
    _check_weights(weights_dir)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        intrinsics_np = build_intrinsics(clip.width, clip.height, focal_px)
    except ValueError as exc:
        raise CameraFluxError(str(exc)) from exc

    try:
        det_device = _detector_device(device)
        config = _load_gemx_config(
            weights_dir,
            camera_mode,
            intrinsics_np,
            detector_device=det_device,
        )
        intrinsics_t = torch.from_numpy(intrinsics_np.astype(np.float32))
        expected = MotionConditionSpec(**config["motion"]["condition_spec"])
        schema = get_observation_schema(expected.observation_joint_set)
        release = body_release(config)
    except CameraFluxError:
        _free_memory()
        raise
    except Exception as exc:
        if is_oom_error(exc):
            _free_memory()
            raise _oom_error(exc) from exc
        raise
    soma_dir = weights_dir / "soma-x"

    diagnostics: dict[str, Any] = {
        "device": device,
        "detector_device": det_device,
        "detect_stride": detect_stride,
        "camera_mode": camera_mode,
        "postprocess": ENABLE_POSTPROCESS,
        "intrinsics": intrinsics_np,
    }

    def notify(stage: str, payload: dict[str, Any] | None = None) -> None:
        if on_stage is not None:
            on_stage(stage, payload or {})

    try:
        with LazyResampledFrames(clip, dst_fps=GEMX_FPS) as frames:
            gem_count = len(frames)
            diagnostics["gem_frame_count"] = gem_count

            # 1. Person detection & tracking (Megvii COCO YOLOX-X + ByteTrack)
            notify("detect_start")
            det_opts = dict(config["detector"])
            detector, det_device = _create_detector(det_opts)
            diagnostics["detector_device"] = det_device
            try:
                tracks = detect_track_strided(
                    frames,
                    detector,
                    stride=detect_stride,
                    fps=GEMX_FPS,
                    **config.get("tracking", {}),
                )
            except ValueError as exc:
                raise CameraFluxError(
                    "No person was found in the video. "
                    "Use a clip where at least one person is clearly visible."
                ) from exc
            except Exception as exc:
                if is_oom_error(exc):
                    raise
                if _is_onnxruntime_error(exc):
                    raise CameraFluxError(
                        f"The person detector (ONNX Runtime) failed while processing frames: {exc}."
                    ) from exc
                raise
            finally:
                del detector
                _free_memory()
            _check_track_visibility(tracks.observed_primary)
            notify(
                "detect_done",
                {
                    "detector_device": det_device,
                    "visible_fraction": float(tracks.observed_primary.mean()),
                },
            )

            # 2. Native77 2D keypoints (ViTPose DINOv3-H+)
            notify("keypoints_start")
            obs_cfg = config["observations"]
            kp_detector = load_native77_detector(
                obs_cfg["checkpoint"],
                release_id=obs_cfg["release_id"],
                device=device,
                batch_size=obs_cfg.get("batch_size", 4),
            )
            try:
                keypoints = kp_detector.predict(frames, tracks.boxes_xys)
                detector_release = kp_detector.release_id
            finally:
                del kp_detector
                _free_memory()
            notify("keypoints_done")

            # 3. Camera rotation (explicit mode; never fall back silently)
            notify("camera_start")
            try:
                camera_out = camera_motion(
                    frames,
                    intrinsics_np,
                    tracks.boxes_xyxy,
                    mode=camera_mode,
                    keypoints=keypoints.numpy(),
                    **config.get("camera", {}).get("options", {}),
                )
            except ValueError as exc:
                if camera_mode == "background":
                    raise CameraFluxError(
                        f"Could not track the background for camera_mode='background': {exc}. "
                        "Use camera_mode='static' for a tripod clip, or choose a segment with "
                        "more visible textured background."
                    ) from exc
                raise
            notify("camera_done", {"camera_diagnostics": camera_out["diagnostics"]})

            # 4. Frozen body Pose features (DINOv3-H+)
            notify("pose_features_start")
            pose_model = load_pose_checkpoint(
                config["pose"]["checkpoint"], release, device=device
            )
            try:
                features, feature_version = extract_body_features(
                    frames,
                    tracks.boxes_xys,
                    intrinsics_t,
                    pose_model,
                    batch_size=config["pose"].get("batch_size", 4),
                    device=device,
                )
            finally:
                del pose_model
                _free_memory()
            notify("pose_features_done")

        # 5. Temporal Body Motion network
        notify("motion_start")
        actual_spec = MotionConditionSpec(feature_version, detector_release, schema.name)
        sequence = {
            "condition_spec": asdict(actual_spec),
            "length": torch.tensor([gem_count]),
            "f_imgseq": features.unsqueeze(0),
            "kp2d_native77": keypoints.unsqueeze(0),
            "bbx_xys": torch.from_numpy(tracks.boxes_xys).unsqueeze(0),
            "K_fullimg": intrinsics_t.expand(gem_count, 3, 3).unsqueeze(0).clone(),
            "cam_angvel": camera_out["cam_angvel"].unsqueeze(0),
            "frame_times": (torch.arange(gem_count, dtype=torch.float64) / GEMX_FPS).unsqueeze(0),
            "sampling_fps": GEMX_FPS,
        }
        del features
        predictor = load_predictor(
            config["motion"]["checkpoint"],
            config["motion"],
            stats_path=config["motion"].get("stats"),
            device=device,
        )
        try:
            motion_result_raw = run_motion(predictor, sequence, device=device)
        finally:
            del predictor
            _free_memory()
        notify("motion_done")

        if save_raw_path is not None:
            _save_raw_stage(
                Path(save_raw_path),
                {
                    "clip_width": clip.width,
                    "clip_height": clip.height,
                    "clip_fps": clip.fps,
                    "clip_frame_count": clip.frame_count,
                    "gem_frame_count": gem_count,
                    "intrinsics_np": intrinsics_np,
                    "camera_mode": camera_mode,
                    "boxes_xyxy": tracks.boxes_xyxy,
                    "boxes_xys": tracks.boxes_xys,
                    "observed_primary": tracks.observed_primary,
                    "keypoints": keypoints.detach().cpu(),
                    "pred_soma_params_incam": {
                        k: v.detach().cpu()
                        for k, v in motion_result_raw["pred_soma_params_incam"].items()
                    },
                    "pred_soma_params_global": {
                        k: v.detach().cpu()
                        for k, v in motion_result_raw["pred_soma_params_global"].items()
                    },
                    "static_conf_logits": motion_result_raw["static_conf_logits"].detach().cpu(),
                    "frame_times": motion_result_raw["frame_times"].detach().cpu(),
                    "sampling_fps": GEMX_FPS,
                },
            )

        # 6. Postprocessing + world-frame assembly
        params_cam = motion_result_raw["pred_soma_params_incam"]
        params_wld_rollout = motion_result_raw["pred_soma_params_global"]
        logits_t = motion_result_raw["static_conf_logits"]
        r_static_fixed: np.ndarray | None = None
        fit_mask: np.ndarray | None = None

        if camera_mode == "static":
            fit_mask, fit_fallback = _static_fit_frame_mask(
                tracks.boxes_xyxy,
                keypoints.detach().cpu().numpy(),
                tracks.observed_primary,
                clip.width,
                clip.height,
            )
            diagnostics["static_fit_frames"] = int(fit_mask.sum())
            diagnostics["static_fit_fallback"] = fit_fallback
            params_wld, r_static_fixed = _apply_static_camera_root(
                params_cam,
                params_wld_rollout,
                GEMX_FPS,
                frame_mask=fit_mask,
            )
            t_w_cam_30 = params_wld["transl"][0].detach().cpu().numpy().astype(np.float64)
            if ENABLE_POSTPROCESS and gem_count >= 2:
                notify("postprocess_start")
                params_wld = _run_anchored_contact_static(
                    params_cam,
                    params_wld,
                    logits_t,
                    soma_dir,
                    device,
                    GEMX_FPS,
                )
                params_cam = {**params_cam, "body_pose": params_wld["body_pose"]}
                notify("postprocess_done")
            raw_params_wld = params_wld_rollout
        else:
            t_w_cam_30 = None
            raw_params_wld = params_wld_rollout
            if ENABLE_POSTPROCESS and gem_count >= 2:
                notify("postprocess_start")
                motion_result = postprocess_motion_result(
                    motion_result_raw, soma_assets=soma_dir, device=device
                )
                diagnostics["postprocessing"] = motion_result.get("postprocessing")
                params_cam = motion_result["pred_soma_params_incam"]
                params_wld = motion_result["pred_soma_params_global"]
                _free_memory()
                notify("postprocess_done")
            else:
                params_wld = params_wld_rollout

        # 7. SOMA forward kinematics & rest rig for this actor
        notify("soma_fk_start")
        adapter = _build_soma_adapter(soma_dir, device)
        try:
            joints_cam = _evaluate_joints(adapter, params_cam, device)
            joints_world = _evaluate_joints(adapter, params_wld, device)
            joints_world_raw = _evaluate_joints(adapter, raw_params_wld, device)
            joint_names, parents, rest_positions, rest_orientations = extract_soma_rig(
                adapter,
                params_wld["identity_coeffs"],
                params_wld["scale_params"],
            )
        finally:
            del adapter
            _free_memory()
        notify("soma_fk_done")

    except CameraFluxError:
        _free_memory()
        raise
    except Exception as exc:
        if is_oom_error(exc):
            _free_memory()
            raise _oom_error(exc) from exc
        raise

    # 8. Slow floor drift removal and clip-timeline assembly (CPU post-processing).
    try:
        logits_np = logits_t[0].detach().cpu().numpy()
        foot_contact = contact_mask_from_logits(logits_np)
        transl_30 = params_wld["transl"][0].detach().cpu().numpy().astype(np.float64)
        joints_world_corr, transl_30_corr, floor_y = remove_floor_drift(
            joints_world,
            transl_30,
            foot_contact,
            GEMX_FPS,
            sigma_seconds=FLOOR_SIGMA_SECONDS,
            sole_clearance_m=FLOOR_SOLE_CLEARANCE_M,
        )
        diagnostics["floor_height_30"] = floor_y

        if r_static_fixed is not None and t_w_cam_30 is not None:
            # Static camera mode: exact fixed world_from_camera rotation, with the
            # mean camera origin offset fitted over uncropped high-confidence frames.
            delta_cam = transl_30_corr - t_w_cam_30
            cam_pos = (delta_cam[fit_mask] if fit_mask is not None else delta_cam).mean(axis=0)
            camera = Camera(
                intrinsics=np.asarray(intrinsics_np, dtype=np.float64),
                rotation=r_static_fixed,
                position=cam_pos,
            )
            aligned = np.einsum("ij,tkj->tki", r_static_fixed, joints_cam) + cam_pos[None, None, :]
            joint_err_mm = np.linalg.norm(aligned - joints_world_corr, axis=-1) * 1000.0
            camera_fit = {
                "rotation_mean_deg": 0.0,
                "rotation_max_deg": 0.0,
                "position_mean_mm": float(np.linalg.norm(delta_cam - cam_pos, axis=-1).mean() * 1000.0),
                "position_max_mm": float(np.linalg.norm(delta_cam - cam_pos, axis=-1).max() * 1000.0),
                "joint_rms_mm": float(np.sqrt((joint_err_mm**2).mean())),
                "joint_max_mm": float(joint_err_mm.max()),
            }
        else:
            camera, camera_fit = derive_static_camera(joints_cam, joints_world_corr, intrinsics_np)

        diagnostics["camera_fit"] = camera_fit
        logger.info(
            "Static camera fit (%s): rot mean=%.2f deg max=%.2f deg, pos mean=%.1f mm max=%.1f mm, "
            "joint RMS=%.1f mm max=%.1f mm",
            camera_mode,
            camera_fit["rotation_mean_deg"],
            camera_fit["rotation_max_deg"],
            camera_fit["position_mean_mm"],
            camera_fit["position_max_mm"],
            camera_fit["joint_rms_mm"],
            camera_fit["joint_max_mm"],
        )

        motion_30 = build_motion(
            fps=GEMX_FPS,
            global_orient=params_wld["global_orient"][0].detach().cpu().numpy(),
            body_pose=params_wld["body_pose"][0].detach().cpu().numpy(),
            transl=transl_30_corr,
            joint_names=joint_names,
            parents=parents,
            rest_positions=rest_positions,
            rest_orientations=rest_orientations,
        )

        sample_pos = source_sample_positions(clip.frame_count, clip.fps, gem_count, GEMX_FPS)
        motion = Motion(
            fps=float(clip.fps),
            joint_names=motion_30.joint_names,
            parents=motion_30.parents,
            rest_positions=motion_30.rest_positions,
            rest_orientations=motion_30.rest_orientations,
            rotations=resample_rotations(motion_30.rotations, sample_pos),
            root_positions=resample_positions(motion_30.root_positions, sample_pos),
        )
        motion, camera, origin_offset = _shift_world_origin(motion, camera)
        joints_world_shifted = joints_world_corr - origin_offset[None, None, :]
        motion_30_shifted = Motion(
            fps=motion_30.fps,
            joint_names=motion_30.joint_names,
            parents=motion_30.parents,
            rest_positions=motion_30.rest_positions,
            rest_orientations=motion_30.rest_orientations,
            rotations=motion_30.rotations,
            root_positions=motion_30.root_positions - origin_offset[None, :],
        )
        boxes_clip, vis_clip = resample_boxes(
            tracks.boxes_xyxy, tracks.observed_primary, sample_pos
        )
        track = ActorTrack(boxes=boxes_clip, visible=vis_clip)

        diagnostics["world_origin_offset"] = origin_offset
        diagnostics["motion_30"] = motion_30_shifted
        diagnostics["joints_world_30"] = joints_world_shifted
        diagnostics["joints_world_raw_30"] = joints_world_raw
        diagnostics["joints_cam_30"] = joints_cam
        diagnostics["keypoints_2d_30"] = keypoints.detach().cpu().numpy()
        diagnostics["static_conf_logits_30"] = logits_np
        diagnostics["sample_pos"] = sample_pos
    except CameraFluxError:
        _free_memory()
        raise
    except Exception as exc:
        if is_oom_error(exc):
            _free_memory()
            raise _oom_error(exc) from exc
        raise

    return PoseResult(motion=motion, track=track, camera=camera), diagnostics


def estimate_motion(
    clip: Clip,
    work_dir: Path,
    weights_dir: Path,
    *,
    camera_mode: Literal["static", "background"] = "static",
    focal_px: float | None = None,
) -> PoseResult:
    """Estimate 77-joint SOMA motion, actor track and static camera from ``clip``."""
    result, _ = _run_pipeline(
        clip,
        work_dir,
        weights_dir,
        camera_mode=camera_mode,
        focal_px=focal_px,
    )
    return result

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from camera_flux.pose import estimate_motion
from camera_flux.pose.pipeline import (
    REQUIRED_WEIGHT_FILES,
    _check_track_visibility,
    _create_detector,
    _shift_world_origin,
    _static_fit_frame_mask,
)
from camera_flux.types import Camera, CameraFluxError, Clip, Motion, joint_positions


def _make_clip(frame_count: int = 4) -> Clip:
    return Clip(
        path=Path("clip.mp4"),
        width=64,
        height=64,
        fps=30.0,
        frame_count=frame_count,
        source_path=Path("source.mp4"),
        source_width=64,
        source_height=64,
    )


def _touch_fake_weights(root: Path) -> Path:
    for rel in REQUIRED_WEIGHT_FILES:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    return root


def _fake_iter_frames(clip: Clip):
    for _ in range(clip.frame_count):
        yield np.zeros((clip.height, clip.width, 3), dtype=np.uint8)


@pytest.fixture
def fake_video(monkeypatch: pytest.MonkeyPatch):
    mod = ModuleType("camera_flux.video")
    mod.iter_frames = _fake_iter_frames  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "camera_flux.video", mod)


def test_missing_weights_raises_camera_flux_error(tmp_path: Path):
    with pytest.raises(CameraFluxError, match="Missing pose model weights"):
        estimate_motion(_make_clip(), tmp_path, tmp_path / "weights")


def test_invalid_camera_mode_raises_camera_flux_error(tmp_path: Path):
    weights = _touch_fake_weights(tmp_path / "weights")
    with pytest.raises(CameraFluxError, match="camera_mode"):
        estimate_motion(_make_clip(), tmp_path, weights, camera_mode="vipe")  # type: ignore[arg-type]


def test_empty_clip_raises_camera_flux_error(tmp_path: Path):
    weights = _touch_fake_weights(tmp_path / "weights")
    with pytest.raises(CameraFluxError, match="no frames"):
        estimate_motion(_make_clip(frame_count=0), tmp_path, weights)


def test_invalid_focal_px_raises_camera_flux_error(tmp_path: Path):
    weights = _touch_fake_weights(tmp_path / "weights")
    with pytest.raises(CameraFluxError, match="focal_px"):
        estimate_motion(_make_clip(), tmp_path, weights, focal_px=-10.0)


def test_actor_missing_in_many_frames_raises():
    with pytest.raises(CameraFluxError, match="No person"):
        _check_track_visibility(np.zeros(10, dtype=bool))
    obs = np.array([True, True, False, False, False, False, False, False, False, False])
    with pytest.raises(CameraFluxError, match="only visible"):
        _check_track_visibility(obs)
    _check_track_visibility(np.array([True, True, True, False]))


def test_no_person_detected_raises_camera_flux_error(tmp_path: Path, fake_video):
    weights = _touch_fake_weights(tmp_path / "weights")
    clip = _make_clip()
    fake_cfg = {
        "detector": {"checkpoint": "x.onnx", "device": "cpu"},
        "motion": {"condition_spec": {"pose_release_id": "r", "observation_source": "o", "observation_joint_set": "soma77_native_v1"}},
        "pose": {"release": "body"},
        "observations": {"checkpoint": "v.pth", "release_id": "o"},
    }
    with (
        patch("camera_flux.pose.pipeline._load_gemx_config", return_value=fake_cfg),
        patch("gem.common.detectors.YOLOXONNX", return_value=object()),
        patch(
            "camera_flux.pose.pipeline.detect_track_strided",
            side_effect=ValueError("No person track was detected"),
        ),
    ):
        with pytest.raises(CameraFluxError, match="No person was found"):
            estimate_motion(clip, tmp_path, weights)


def test_untrackable_background_raises_without_fallback(tmp_path: Path, fake_video):
    weights = _touch_fake_weights(tmp_path / "weights")
    clip = _make_clip()
    fake_cfg = {
        "detector": {"checkpoint": "x.onnx", "device": "cpu"},
        "motion": {"condition_spec": {"pose_release_id": "r", "observation_source": "o", "observation_joint_set": "soma77_native_v1"}},
        "pose": {"release": "body"},
        "observations": {"checkpoint": "v.pth", "release_id": "o"},
    }
    fake_tracks = SimpleNamespace(
        observed_primary=np.ones(4, dtype=bool),
        boxes_xys=np.tile([32.0, 32.0, 40.0], (4, 1)).astype(np.float32),
        boxes_xyxy=np.tile([12.0, 12.0, 52.0, 52.0], (4, 1)).astype(np.float32),
    )

    class FakeKP:
        release_id = "o"

        def predict(self, frames, boxes):
            import torch

            return torch.zeros((len(boxes), 77, 3))

    with (
        patch("camera_flux.pose.pipeline._load_gemx_config", return_value=fake_cfg),
        patch("gem.common.detectors.YOLOXONNX", return_value=object()),
        patch("camera_flux.pose.pipeline.detect_track_strided", return_value=fake_tracks),
        patch("gem.common.pose2d.load_native77_detector", return_value=FakeKP()),
        patch(
            "gem.inference.camera_motion.camera_motion",
            side_effect=ValueError("insufficient background features"),
        ),
    ):
        with pytest.raises(CameraFluxError, match="camera_mode='static'"):
            estimate_motion(clip, tmp_path, weights, camera_mode="background")


def test_cuda_oom_raises_camera_flux_error(tmp_path: Path, fake_video):
    weights = _touch_fake_weights(tmp_path / "weights")
    clip = _make_clip()
    fake_cfg = {
        "detector": {"checkpoint": "x.onnx", "device": "cpu"},
        "motion": {"condition_spec": {"pose_release_id": "r", "observation_source": "o", "observation_joint_set": "soma77_native_v1"}},
        "pose": {"release": "body"},
        "observations": {"checkpoint": "v.pth", "release_id": "o"},
    }
    with (
        patch("camera_flux.pose.pipeline._load_gemx_config", return_value=fake_cfg),
        patch("gem.common.detectors.YOLOXONNX", side_effect=RuntimeError("CUDA out of memory.")),
    ):
        with pytest.raises(CameraFluxError, match="ran out of memory"):
            estimate_motion(clip, tmp_path, weights)


def test_is_oom_error_all_kinds_and_exact_1455():
    import subprocess
    from camera_flux._errors import is_oom_error
    from camera_flux.matte.tracker import is_oom_error as matte_is_oom_error

    assert matte_is_oom_error is is_oom_error

    class OutOfMemoryError(RuntimeError):
        pass

    err_win = OSError("paging file error")
    err_win.winerror = 1455
    err_win_not = OSError("other error")
    err_win_not.winerror = 14550

    for exc in (
        MemoryError(),
        OutOfMemoryError("boom"),
        err_win,
        OSError("os error 1455: paging file too small"),
        OSError("winerror 1455"),
        RuntimeError("error code: <1455>"),
        RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1024 bytes"),
        RuntimeError("CUDA out of memory."),
    ):
        assert is_oom_error(exc), f"Expected True for {exc!r}"

    for exc in (
        err_win_not,
        OSError("os error 14550"),
        RuntimeError("os error 14550"),
        RuntimeError("winerror 14550"),
        OSError("file not found"),
        RuntimeError("shape mismatch"),
    ):
        assert not is_oom_error(exc), f"Expected False for {exc!r}"

    # Verify camera_flux._errors never imports torch at import time.
    check = subprocess.run(
        [sys.executable, "-c", "import sys, camera_flux._errors; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr


@pytest.mark.parametrize(
    "stage,exc",
    [
        ("config", OSError("os error 1455")),
        ("detector", RuntimeError("DefaultCPUAllocator: not enough memory")),
        ("postprocess", MemoryError("cpu oom")),
    ],
)
def test_oom_at_any_stage_raises_guidance_camera_flux_error(
    tmp_path: Path, fake_video, stage: str, exc: BaseException
):
    weights = _touch_fake_weights(tmp_path / "weights")
    clip = _make_clip()
    fake_cfg = {
        "detector": {"checkpoint": "x.onnx", "device": "cuda"},
        "motion": {
            "condition_spec": {
                "pose_release_id": "r",
                "observation_source": "o",
                "observation_joint_set": "soma77_native_v1",
            }
        },
        "pose": {"release": "body"},
        "observations": {"checkpoint": "v.pth", "release_id": "o"},
    }
    if stage == "config":
        with patch("camera_flux.pose.pipeline._load_gemx_config", side_effect=exc):
            with pytest.raises(CameraFluxError, match=r"--duration") as info:
                estimate_motion(clip, tmp_path, weights)
    elif stage == "detector":
        with (
            patch("camera_flux.pose.pipeline._load_gemx_config", return_value=fake_cfg),
            patch("gem.common.detectors.YOLOXONNX", side_effect=exc),
        ):
            with pytest.raises(CameraFluxError, match=r"--duration") as info:
                estimate_motion(clip, tmp_path, weights)
    else:
        import torch

        fake_tracks = SimpleNamespace(
            observed_primary=np.ones(4, dtype=bool),
            boxes_xys=np.tile([32.0, 32.0, 40.0], (4, 1)).astype(np.float32),
            boxes_xyxy=np.tile([12.0, 12.0, 52.0, 52.0], (4, 1)).astype(np.float32),
        )
        fake_cfg_cpu = {
            **fake_cfg,
            "detector": {"checkpoint": "x.onnx", "device": "cpu"},
            "pose": {**fake_cfg["pose"], "checkpoint": "p.ckpt"},
            "motion": {**fake_cfg["motion"], "checkpoint": "m.ckpt"},
        }
        fake_motion_out = {
            "pred_soma_params_incam": {
                "global_orient": torch.zeros((1, 4, 3)),
                "body_pose": torch.zeros((1, 4, 76, 3)),
                "identity_coeffs": torch.zeros((1, 1, 10)),
                "scale_params": torch.zeros((1, 1, 10)),
                "transl": torch.zeros((1, 4, 3)),
            },
            "pred_soma_params_global": {
                "global_orient": torch.zeros((1, 4, 3)),
                "body_pose": torch.zeros((1, 4, 76, 3)),
                "identity_coeffs": torch.zeros((1, 1, 10)),
                "scale_params": torch.zeros((1, 1, 10)),
                "transl": torch.zeros((1, 4, 3)),
            },
            "static_conf_logits": torch.zeros((1, 4, 6)),
            "frame_times": torch.zeros((1, 4)),
        }

        class _FakeKP:
            release_id = "o"

            def predict(self, _f, boxes):
                return torch.full((len(boxes), 77, 3), 0.9)

        class _FakeAdapter:
            runtime_config = SimpleNamespace(device="cpu")
            runtime = SimpleNamespace(
                public_joint_names=["Root"] + [f"J{i}" for i in range(77)],
                output_joint_parent_ids=torch.tensor([-1, 0] + list(range(1, 77))),
                get_reference_pose=lambda version="0.2.0": torch.eye(3).unsqueeze(0).repeat(78, 1, 1),
            )

            def __call__(self, *, transl, **_kw):
                b, t, _ = transl.shape
                return {"joints": torch.zeros((b, t, 77, 3), device=transl.device)}

        with (
            patch("camera_flux.pose.pipeline._load_gemx_config", return_value=fake_cfg_cpu),
            patch("camera_flux.pose.pipeline._create_detector", return_value=(object(), "cpu")),
            patch("camera_flux.pose.pipeline.detect_track_strided", return_value=fake_tracks),
            patch("gem.common.pose2d.load_native77_detector", return_value=_FakeKP()),
            patch(
                "gem.inference.camera_motion.camera_motion",
                return_value={"cam_angvel": torch.zeros((4, 3)), "diagnostics": {}},
            ),
            patch("gem.pose.api.load_pose_checkpoint", return_value=object()),
            patch(
                "gem.inference.body_video.extract_body_features",
                return_value=(torch.zeros((4, 16)), "o"),
            ),
            patch("gem.inference.motion.load_predictor", return_value=object()),
            patch("gem.inference.motion.run_motion", return_value=fake_motion_out),
            patch("camera_flux.pose.pipeline._run_anchored_contact_static", side_effect=lambda _a, b, *_r: b),
            patch("camera_flux.pose.pipeline._build_soma_adapter", return_value=_FakeAdapter()),
            patch("camera_flux.pose.pipeline.remove_floor_drift", side_effect=exc),
        ):
            with pytest.raises(CameraFluxError, match=r"--duration") as info:
                estimate_motion(clip, tmp_path, weights)

    msg = str(info.value)
    assert "Close other programs" in msg
    assert "paging file" in msg


def test_detector_cuda_failure_warns_and_falls_back_to_cpu(capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture):
    calls: list[tuple[str, str]] = []

    def fake_yolox(checkpoint: str, **kwargs):
        calls.append((checkpoint, kwargs["device"]))
        if kwargs["device"] == "cuda":
            raise RuntimeError("CUDAExecutionProvider failed to initialize cublasLt")
        return SimpleNamespace(device="cpu")

    with (
        caplog.at_level("WARNING"),
        patch("gem.common.detectors.YOLOXONNX", side_effect=fake_yolox),
    ):
        detector, actual_device = _create_detector({"checkpoint": "yolox_x.onnx", "device": "cuda"})

    assert actual_device == "cpu"
    assert detector.device == "cpu"
    assert calls == [("yolox_x.onnx", "cuda"), ("yolox_x.onnx", "cpu")]
    out = capsys.readouterr().out
    assert "Falling back to CPU detection" in out
    assert "much slower" in out
    assert any("Falling back to CPU detection" in rec.message for rec in caplog.records)


def test_detector_cpu_failure_propagates():
    with patch("gem.common.detectors.YOLOXONNX", side_effect=RuntimeError("corrupt onnx")):
        with pytest.raises(RuntimeError, match="corrupt onnx"):
            _create_detector({"checkpoint": "yolox_x.onnx", "device": "cpu"})


def test_onnxruntime_telemetry_disabled_before_inference_session():
    import onnxruntime as ort

    order: list[str] = []

    def fake_disable():
        order.append("disable_telemetry_events")

    class FakeSession:
        def __init__(self, *_args, **_kwargs):
            order.append("InferenceSession")

        def get_providers(self):
            return ["CPUExecutionProvider"]

    with (
        patch.object(ort, "disable_telemetry_events", side_effect=fake_disable),
        patch.object(ort, "InferenceSession", FakeSession),
    ):
        detector, actual_device = _create_detector({"checkpoint": "yolox_x.onnx", "device": "cpu"})

    assert actual_device == "cpu"
    assert detector.execution_providers == ["CPUExecutionProvider"]
    assert order == ["disable_telemetry_events", "InferenceSession"]


def test_onnxruntime_exception_converted_to_camera_flux_error(tmp_path: Path, fake_video):
    from onnxruntime.capi import onnxruntime_pybind11_state as ort_state

    with patch(
        "gem.common.detectors.YOLOXONNX",
        side_effect=ort_state.Fail("bad protobuf"),
    ):
        with pytest.raises(CameraFluxError, match="ONNX Runtime"):
            _create_detector({"checkpoint": "yolox_x.onnx", "device": "cpu"})

    weights = _touch_fake_weights(tmp_path / "weights")
    clip = _make_clip()
    fake_cfg = {
        "detector": {"checkpoint": "x.onnx", "device": "cpu"},
        "motion": {"condition_spec": {"pose_release_id": "r", "observation_source": "o", "observation_joint_set": "soma77_native_v1"}},
        "pose": {"release": "body"},
        "observations": {"checkpoint": "v.pth", "release_id": "o"},
    }
    with (
        patch("camera_flux.pose.pipeline._load_gemx_config", return_value=fake_cfg),
        patch("gem.common.detectors.YOLOXONNX", return_value=object()),
        patch(
            "camera_flux.pose.pipeline.detect_track_strided",
            side_effect=ort_state.RuntimeException("provider crash"),
        ),
    ):
        with pytest.raises(CameraFluxError, match="ONNX Runtime"):
            estimate_motion(clip, tmp_path, weights)


def test_static_fit_frame_mask_filters_and_falls_back():
    boxes = np.array(
        [
            [0.0, 20.0, 50.0, 100.0],    # cropped left
            [20.0, 20.0, 60.0, 100.0],   # valid
            [20.0, 20.0, 60.0, 100.0],   # low confidence
            [20.0, 20.0, 60.0, 100.0],   # unobserved
            [20.0, 20.0, 60.0, 199.0],   # cropped bottom
        ]
    )
    kp = np.ones((5, 77, 3), dtype=np.float64)
    kp[2, :, 2] = 0.2
    obs = np.array([True, True, True, False, True])

    mask, fallback = _static_fit_frame_mask(boxes, kp, obs, width=100, height=200, min_frames=1)
    assert not fallback
    assert mask.tolist() == [False, True, False, False, False]

    with pytest.warns(UserWarning, match="falling back to all frames"):
        mask_fb, fallback_fb = _static_fit_frame_mask(
            boxes, kp, obs, width=100, height=200, min_frames=3
        )
    assert fallback_fb
    assert mask_fb.all()


def test_shift_world_origin_preserves_image_projections():
    t_count, j_count = 4, 3
    motion = Motion(
        fps=25.0,
        joint_names=np.array(["Hips", "Spine", "Head"]),
        parents=np.array([-1, 0, 1]),
        rest_positions=np.array([[0.0, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.6, 0.0]]),
        rest_orientations=np.tile(np.eye(3), (j_count, 1, 1)),
        rotations=np.tile(np.eye(3), (t_count, j_count, 1, 1)),
        root_positions=np.array(
            [
                [1.25, 0.95, 3.40],
                [1.40, 1.00, 3.30],
                [1.10, 0.90, 3.55],
                [1.50, 1.05, 3.20],
            ]
        ),
    )
    cam = Camera(
        intrinsics=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
        rotation=np.diag([-1.0, -1.0, 1.0]),
        position=np.array([0.2, 0.9, -0.3]),
    )

    def project(m: Motion, c: Camera) -> np.ndarray:
        jp = joint_positions(m)
        pc = np.einsum("ij,tkj->tki", c.rotation.T, jp - c.position[None, None, :])
        uv = np.einsum("ij,tkj->tki", c.intrinsics, pc)
        return uv[..., :2] / uv[..., 2:3]

    uv_before = project(motion, cam)
    m_shifted, c_shifted, offset = _shift_world_origin(motion, cam)
    uv_after = project(m_shifted, c_shifted)

    assert np.allclose(offset, [1.25, 0.0, 3.40])
    assert np.isclose(m_shifted.root_positions[0, 0], 0.0, atol=1e-12)
    assert np.isclose(m_shifted.root_positions[0, 2], 0.0, atol=1e-12)
    assert np.allclose(m_shifted.root_positions[:, 1], motion.root_positions[:, 1])
    assert np.allclose(uv_after, uv_before, atol=1e-10)

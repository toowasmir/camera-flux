import sys
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from camera_flux.pose import estimate_motion
from camera_flux.pose._floor import LEFT_FOOT_JOINTS, RIGHT_FOOT_JOINTS
from camera_flux.pose._timeline import resample_positions, resample_rotations, source_sample_positions
from camera_flux.pose.pipeline import (
    FLOOR_SOLE_CLEARANCE_M,
    REQUIRED_WEIGHT_FILES,
    _run_anchored_contact,
)
from camera_flux.types import ActorTrack, Camera, Clip, Motion, PoseResult, joint_positions


def _touch_fake_weights(root: Path) -> Path:
    for rel in REQUIRED_WEIGHT_FILES:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    return root


class _FakeRuntimeConfig:
    device = "cpu"


class _FakeSomaRuntime:
    def __init__(self):
        self.public_joint_names = ["Root"] + [f"J{i}" for i in range(77)]
        self.output_joint_parent_ids = torch.tensor(
            [-1, 0] + [i for i in range(1, 77)], dtype=torch.long
        )

    def get_reference_pose(self, version: str = "0.2.0") -> torch.Tensor:
        return torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(78, 1, 1)


class _KnownSomaAdapter:
    """Rigidly transforms a fixed 3D local skeleton by ``global_orient`` and ``transl``.

    Adds a known foot lift on airborne frames so tests verify contact-based
    floor removal and static-camera recovery without running the real SOMA model.
    """

    def __init__(self, foot_lift_by_frame: np.ndarray | None = None):
        self.runtime_config = _FakeRuntimeConfig()
        self.runtime = _FakeSomaRuntime()
        self.foot_lift_by_frame = foot_lift_by_frame

        local = np.zeros((77, 3), dtype=np.float32)
        # Spread joints in 3D so Kabsch rotation recovery is uniquely determined.
        local[:, 1] = -0.3
        local[0] = [0.0, 0.0, 0.0]         # Hips
        local[1] = [0.0, 0.45, 0.05]       # Spine/chest
        local[10] = [0.0, 0.72, -0.04]     # Head
        local[14] = [0.45, 0.40, 0.12]     # Left hand
        local[42] = [-0.45, 0.35, -0.10]   # Right hand
        for j in LEFT_FOOT_JOINTS:
            local[j] = [0.12, -0.90, 0.08]
        for j in RIGHT_FOOT_JOINTS:
            local[j] = [-0.12, -0.90, -0.06]
        self._local = torch.from_numpy(local)

    def __call__(self, *, global_orient, transl, **_kwargs):
        b, t, _ = transl.shape
        dev = transl.device
        g_np = global_orient[0].detach().cpu().numpy().astype(np.float64)
        rot = Rotation.from_rotvec(g_np).as_matrix().astype(np.float32)  # (T, 3, 3)
        local = self._local.to(dev).unsqueeze(0).repeat(t, 1, 1)  # (T, 77, 3)
        if self.foot_lift_by_frame is not None and t == len(self.foot_lift_by_frame):
            lift = torch.from_numpy(self.foot_lift_by_frame.astype(np.float32)).to(dev)
            for j in LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS:
                local[:, j, 1] = local[:, j, 1] + lift
        # Rotate local skeleton by global_orient, then translate by transl.
        rot_t = torch.from_numpy(rot).to(dev)
        joints = torch.einsum("tij,tkj->tki", rot_t, local)
        joints = joints + transl[0, :, None, :].float()
        return {"joints": joints.unsqueeze(0).repeat(b, 1, 1, 1)}


@pytest.mark.parametrize("camera_mode", ["static", "background"])
def test_full_pipeline_mocked_static_and_turning_camera(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    camera_mode: str,
):
    clip = Clip(
        path=Path("clip.mp4"),
        width=128,
        height=256,
        fps=25.0,
        frame_count=100,
        source_path=Path("source.mp4"),
        source_width=128,
        source_height=256,
    )
    gem_count = 120  # round(100 * 30 / 25) = 4.0 s, long enough for FLOOR_SIGMA_SECONDS=0.35 s
    weights = _touch_fake_weights(tmp_path / "weights")

    video_mod = ModuleType("camera_flux.video")
    video_mod.iter_frames = lambda c: (
        np.zeros((c.height, c.width, 3), dtype=np.uint8) for _ in range(c.frame_count)
    )
    monkeypatch.setitem(sys.modules, "camera_flux.video", video_mod)

    fake_cfg = {
        "detector": {"checkpoint": "x.onnx", "device": "cpu"},
        "motion": {
            "checkpoint": "m.ckpt",
            "condition_spec": {
                "pose_release_id": "r",
                "observation_source": "o",
                "observation_joint_set": "soma77_native_v1",
            },
        },
        "pose": {"checkpoint": "p.ckpt", "release": "body", "batch_size": 4},
        "observations": {"checkpoint": "v.pth", "release_id": "o", "batch_size": 4},
    }
    fake_tracks = SimpleNamespace(
        observed_primary=np.ones(gem_count, dtype=bool),
        boxes_xys=np.tile([64.0, 128.0, 140.0], (gem_count, 1)).astype(np.float32),
        boxes_xyxy=np.tile([30.0, 40.0, 98.0, 220.0], (gem_count, 1)).astype(np.float32),
    )

    class _FakeKP:
        release_id = "o"

        def predict(self, _frames, boxes):
            return torch.full((len(boxes), 77, 3), 0.9, dtype=torch.float32)

    # Known non-trivial tilted camera rotation (far from I and diag(-1,-1,1)).
    r_true = Rotation.from_euler("xyz", [12.0, -25.0, 4.0], degrees=True).as_matrix() @ np.diag(
        [-1.0, -1.0, 1.0]
    )
    cam_pos_true = np.array([0.25, 1.05, -0.40], dtype=np.float64)

    # Known non-trivial trajectory with real floor drift (+0.22 m -> +0.08 m)
    # and a jump on frames 50..69 (no foot contact).
    drift = np.linspace(0.22, 0.08, gem_count)
    foot_lift = np.zeros(gem_count, dtype=np.float64)
    foot_lift[50:70] = 0.25
    transl_wld_np = np.stack(
        [
            np.linspace(0.10, 0.95, gem_count),
            0.90 + drift,  # hips height = 0.90 + floor drift
            np.linspace(2.80, 3.60, gem_count),
        ],
        axis=-1,
    )
    # World orientations: slight pitch/roll/yaw motion so R_cam and R_wld are non-trivial.
    # Keep foot Y offsets near -0.90 m by rotating mainly about Y.
    yaw_w = np.linspace(-0.35, 0.45, gem_count)[:, None]
    g_wld_mat = Rotation.from_euler("y", yaw_w).as_matrix()
    g_wld_np = Rotation.from_matrix(g_wld_mat).as_rotvec().astype(np.float32)
    # In "background" mode the camera pans 25 degrees during the clip.
    pan = np.linspace(0.0, 25.0, gem_count) if camera_mode == "background" else np.zeros(gem_count)
    r_w2c = Rotation.from_euler("y", pan[:, None], degrees=True).as_matrix()
    r_wc = r_true @ np.swapaxes(r_w2c, -1, -2)
    g_cam_mat = np.einsum("tji,tjk->tik", r_wc, g_wld_mat)
    g_cam_np = Rotation.from_matrix(g_cam_mat).as_rotvec().astype(np.float32)
    transl_cam_np = np.einsum("tji,tj->ti", r_wc, transl_wld_np - cam_pos_true).astype(np.float32)

    # Non-zero local body_pose angles (sweeping across time).
    body_pose_np = np.zeros((gem_count, 76, 3), dtype=np.float32)
    body_pose_np[:, 0, 0] = np.linspace(0.20, 0.65, gem_count)
    body_pose_np[:, 5, 2] = np.linspace(-0.40, 0.30, gem_count)

    # Planted on frames 0..49 and 70..119; airborne (no contact) on frames 50..69.
    logits = torch.full((1, gem_count, 6), 2.5, dtype=torch.float32)
    logits[0, 50:70, :4] = -2.5

    raw_motion_out = {
        "pred_soma_params_incam": {
            "global_orient": torch.from_numpy(g_cam_np).unsqueeze(0),
            "body_pose": torch.from_numpy(body_pose_np).unsqueeze(0),
            "identity_coeffs": torch.zeros((1, 1, 10), dtype=torch.float32),
            "scale_params": torch.zeros((1, 1, 10), dtype=torch.float32),
            "transl": torch.from_numpy(transl_cam_np).unsqueeze(0),
        },
        "pred_soma_params_global": {
            "global_orient": torch.from_numpy(g_wld_np).unsqueeze(0),
            "body_pose": torch.from_numpy(body_pose_np).unsqueeze(0),
            "identity_coeffs": torch.zeros((1, 1, 10), dtype=torch.float32),
            "scale_params": torch.zeros((1, 1, 10), dtype=torch.float32),
            "transl": torch.from_numpy(transl_wld_np.astype(np.float32)).unsqueeze(0),
        },
        "static_conf_logits": logits,
        "frame_times": (torch.arange(gem_count, dtype=torch.float64) / 30.0).unsqueeze(0),
    }

    with (
        patch("camera_flux.pose.pipeline._load_gemx_config", return_value=fake_cfg),
        patch("camera_flux.pose.pipeline._create_detector", return_value=(object(), "cpu")),
        patch("camera_flux.pose.pipeline.detect_track_strided", return_value=fake_tracks),
        patch("gem.common.pose2d.load_native77_detector", return_value=_FakeKP()),
        patch(
            "gem.inference.camera_motion.camera_motion",
            return_value={
                "R_w2c": torch.from_numpy(r_w2c.astype(np.float32)),
                "cam_angvel": torch.zeros((gem_count, 3)),
                "diagnostics": {},
            },
        ),
        patch("gem.pose.api.load_pose_checkpoint", return_value=object()),
        patch(
            "gem.inference.body_video.extract_body_features",
            return_value=(torch.zeros((gem_count, 16)), "o"),
        ),
        patch("gem.inference.motion.load_predictor", return_value=object()),
        patch("gem.inference.motion.run_motion", return_value=raw_motion_out),
        patch(
            "camera_flux.pose.pipeline._run_anchored_contact",
            side_effect=lambda _pc, pw, l, *_a, **_kw: (pw, (l[0, :, :4].numpy() > 0).reshape(-1, 2, 2).any(axis=-1)),
        ),
        patch(
            "camera_flux.pose.pipeline._build_soma_adapter",
            return_value=_KnownSomaAdapter(foot_lift_by_frame=foot_lift),
        ),
        patch("camera_flux.pose.pipeline._detector_device", return_value="cpu"),
        # The fake keypoints are not a picture of this skeleton.
        patch(
            "camera_flux.pose.pipeline.refine_cam_root_to_kp2d",
            return_value=np.zeros((gem_count, 3)),
        ),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        result = estimate_motion(clip, tmp_path, weights, camera_mode=camera_mode)

    assert isinstance(result, PoseResult)
    assert isinstance(result.motion, Motion)
    assert isinstance(result.track, ActorTrack)
    assert isinstance(result.camera, Camera)

    assert result.motion.fps == clip.fps
    assert result.motion.joint_names.shape == (77,)
    assert result.motion.parents.shape == (77,)
    assert result.motion.rest_positions.shape == (77, 3)
    assert result.motion.rest_orientations.shape == (77, 3, 3)
    assert result.motion.rotations.shape == (clip.frame_count, 77, 3, 3)
    assert result.motion.root_positions.shape == (clip.frame_count, 3)
    assert result.track.boxes.shape == (clip.frame_count, 4)
    assert result.track.visible.shape == (clip.frame_count,)
    assert result.camera.intrinsics.shape == (3, 3)
    assert result.camera.rotation.shape == (3, 3)
    assert result.camera.position.shape == (3,)

    # 1. World origin at frame-0 root X=Z=0.
    assert np.isclose(result.motion.root_positions[0, 0], 0.0, atol=1e-12)
    assert np.isclose(result.motion.root_positions[0, 2], 0.0, atol=1e-12)

    # 2. Floor correction & contacts: planted feet sit near +FLOOR_SOLE_CLEARANCE_M
    #    at BOTH start (raw drift +0.22 m) and end (raw drift +0.08 m).
    #    If floor correction is disabled or contacts are ignored, frame 0 is far off.
    assert np.isclose(result.motion.root_positions[0, 1], 0.90 + FLOOR_SOLE_CLEARANCE_M, atol=0.025)
    assert np.isclose(result.motion.root_positions[-1, 1], 0.90 + FLOOR_SOLE_CLEARANCE_M, atol=0.025)
    # Check that joint_positions stays consistent and planted foot Y is near clearance.
    jp_clip = joint_positions(result.motion)
    assert jp_clip.shape == (clip.frame_count, 77, 3)

    # 3. Non-trivial resampled root trajectory over time (catches zeros mutation).
    sample_pos = source_sample_positions(clip.frame_count, clip.fps, gem_count, 30.0)
    disp_xz = np.linalg.norm(
        result.motion.root_positions[-1, [0, 2]] - result.motion.root_positions[0, [0, 2]]
    )
    assert disp_xz > 0.8
    # The same world trajectory comes out with a turning camera (heading is free).
    if camera_mode == "background":
        expected_root = resample_positions(transl_wld_np, sample_pos)
        moved = np.linalg.norm(result.motion.root_positions[:, [0, 2]], axis=1)
        expected = np.linalg.norm(expected_root[:, [0, 2]] - expected_root[0, [0, 2]], axis=1)
        assert np.allclose(moved, expected, atol=0.05)

    # 4. Non-trivial resampled local joint rotations (catches identity mutation).
    expected_j1 = resample_rotations(
        Rotation.from_rotvec(body_pose_np[:, 0]).as_matrix()[:, None, :, :],
        sample_pos,
    )[:, 0]
    expected_j6 = resample_rotations(
        Rotation.from_rotvec(body_pose_np[:, 5]).as_matrix()[:, None, :, :],
        sample_pos,
    )[:, 0]
    assert np.max(np.abs(result.motion.rotations[:, 1] - np.eye(3))) > 0.2
    assert np.allclose(result.motion.rotations[:, 1], expected_j1, atol=1e-3)
    assert np.allclose(result.motion.rotations[:, 6], expected_j6, atol=1e-3)

    # 5. Non-trivial camera rotation and position (catches identity-style mutation).
    cam_r = result.camera.rotation
    assert np.allclose(cam_r @ cam_r.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(cam_r), 1.0, atol=1e-6)
    assert np.linalg.norm(cam_r - np.eye(3)) > 1.0
    # Gravity-aligned: world up in the exported (frame 0) camera matches the true camera.
    assert np.allclose(cam_r[1], r_true[1], atol=1e-2)
    assert result.camera.position[2] < -2.0
    assert result.camera.is_moving == (camera_mode == "background")
    if camera_mode == "background":
        assert not any("exported camera does not move" in str(w.message) for w in caught)

    # 6. Evidence: the keypoints and the camera, on the clip timeline.
    evidence = result.evidence
    assert np.allclose(evidence.keypoints[:, :, 2], result.confidence)
    assert np.allclose(cam_r, evidence.camera_rotations[0], atol=1e-6)
    if camera_mode == "static":
        assert result.camera.rotations is None and result.camera.positions is None
        assert np.allclose(evidence.camera_rotations, result.camera.rotation)
        assert np.allclose(evidence.camera_positions, result.camera.position)
    else:
        assert result.camera.rotations is not None and result.camera.positions is not None
        assert len(result.camera.rotations) == clip.frame_count
        assert len(result.camera.positions) == clip.frame_count
        assert np.allclose(result.camera.rotations, evidence.camera_rotations)
        assert np.allclose(result.camera.positions, evidence.camera_positions)
        assert np.allclose(result.camera.rotation, result.camera.rotations[0])
        assert np.allclose(result.camera.position, result.camera.positions[0])
        turned = evidence.camera_rotations[0].T @ evidence.camera_rotations[-1]
        assert np.isclose(np.degrees(Rotation.from_matrix(turned).magnitude()), 25.0, atol=1.0)
        # The root is where the real camera saw it.
        seen = np.einsum("tji,tj->ti", evidence.camera_rotations,
                         result.motion.root_positions - evidence.camera_positions)
        assert np.allclose(seen, resample_positions(transl_cam_np, sample_pos), atol=0.05)


def test_run_anchored_contact_anchors_drift_and_runs_ccd():
    fps = 30.0
    t_count = 90
    times = np.arange(t_count, dtype=np.float64) / fps
    t_w_cam = np.stack([0.2 * times, np.full(t_count, 0.9), 3.0 + 0.1 * times], axis=-1)
    # Slow drift (removed by high-pass anchor) + fast step micro-motion (preserved).
    slow_drift_xz = np.stack([0.4 * times, -0.6 * times], axis=-1)
    fast_xz = np.stack(
        [0.015 * np.sin(2.0 * np.pi * 4.0 * times), 0.012 * np.cos(2.0 * np.pi * 4.0 * times)],
        axis=-1,
    )
    t_locked = t_w_cam.copy()
    t_locked[:, [0, 2]] += slow_drift_xz + fast_xz
    t_locked[:, 1] += 0.05  # vertical contact offset kept intact

    params_wld = {
        "global_orient": torch.zeros((1, t_count, 3), dtype=torch.float32),
        "body_pose": torch.zeros((1, t_count, 76, 3), dtype=torch.float32),
        "identity_coeffs": torch.zeros((1, 1, 10), dtype=torch.float32),
        "scale_params": torch.zeros((1, 1, 10), dtype=torch.float32),
        "transl": torch.from_numpy(t_w_cam.astype(np.float32)).unsqueeze(0),
    }
    logits = torch.full((1, t_count, 6), 2.0, dtype=torch.float32)
    seen_transl: list[np.ndarray] = []
    expected_pose = torch.full((1, t_count, 76, 3), 0.123, dtype=torch.float32)

    def fake_correct_pose(world, _logits, _body):
        seen_transl.append(world["transl"][0].detach().cpu().numpy().copy())
        return expected_pose

    with (
        patch("camera_flux.pose.pipeline._build_soma_adapter", return_value=_KnownSomaAdapter()),
        patch("gem.motion.postprocess.api.PostprocessBody", return_value=object()),
        patch(
            "gem.motion.postprocess.contact.correct_static_translation",
            return_value=torch.from_numpy(t_locked.astype(np.float32)).unsqueeze(0),
        ),
        patch(
            "gem.motion.postprocess.contact.correct_static_pose",
            side_effect=fake_correct_pose,
        ),
    ):
        out, fc_clean = _run_anchored_contact(
            params_wld,
            params_wld,
            logits,
            Path("unused"),
            "cpu",
            fps,
            anchor_sigma_seconds=0.35,
        )
    assert fc_clean.shape == (t_count, 2)

    assert len(seen_transl) == 1
    out_t = out["transl"][0].numpy()
    assert np.allclose(seen_transl[0], out_t, atol=1e-6)
    assert torch.allclose(out["body_pose"], expected_pose)
    # Slow drift in (X, Z) is removed; residual error stays far below raw 0.6*3s=1.8m drift.
    interior = slice(15, -15)
    err_xz = out_t[:, [0, 2]] - t_w_cam[:, [0, 2]]
    assert np.max(np.abs(err_xz[interior])) < 0.03
    assert np.max(np.abs(err_xz)) < 0.12
    # Fast micro-motion survives with high correlation against fast_xz.
    corr_x = np.corrcoef(err_xz[interior, 0], fast_xz[interior, 0])[0, 1]
    assert corr_x > 0.9
    # Vertical component from contact translation is preserved.
    assert np.allclose(out_t[:, 1], t_locked[:, 1], atol=1e-5)

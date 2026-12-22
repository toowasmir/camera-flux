"""Camera movement detection, the shared camera path and the automatic mode (CPU, synthetic)."""

from __future__ import annotations

import sys
import warnings
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from camera_flux.pose import estimate_motion
from camera_flux.pose._camera_motion import measure_camera_motion
from camera_flux.pose._root import camera_path, world_from_camera_rotations
from camera_flux.pose.pipeline import REQUIRED_WEIGHT_FILES, _clip_confidence
from camera_flux.types import CameraFluxError, Clip

FRAMES = 60
BOX = np.tile([120.0, 60.0, 200.0, 220.0], (FRAMES, 1))


def _scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.uniform(0, 255, size=(90, 130)).astype(np.float32)
    return cv2.resize(noise, (520, 360), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)


def _frames(offsets, *, actor_step: int = 0, scene: np.ndarray | None = None):
    scene = _scene() if scene is None else scene
    other = _scene(1)
    for t, (dx, dy) in enumerate(offsets):
        shift = np.float32([[1, 0, dx - 100], [0, 1, dy - 60]])
        gray = cv2.warpAffine(scene, shift, (320, 240))
        x = 130 + (t * actor_step) % 30
        gray[80:200, x : x + 40] = other[:120, :40]
        yield np.repeat(gray[..., None], 3, axis=2)


def test_tripod_and_hand_shake_of_a_pixel_are_still():
    jitter = np.random.default_rng(3).uniform(-1, 1, size=(FRAMES, 2))
    for offsets in (np.zeros((FRAMES, 2)), jitter):
        state, shift = measure_camera_motion(_frames(offsets, actor_step=3), BOX)
        assert state == "still" and shift < 0.01


def test_slow_pan_is_found_although_each_step_is_small():
    offsets = np.stack([np.arange(FRAMES) * 0.8, np.zeros(FRAMES)], axis=1)
    state, shift = measure_camera_motion(_frames(offsets), BOX)
    assert state == "moved"
    assert shift == pytest.approx(0.8 * FRAMES * 0.95 / 320, rel=0.15)


def test_plain_background_that_does_not_change_is_still():
    plain = np.full((360, 520), 200, dtype=np.uint8)
    state, _ = measure_camera_motion(_frames(np.zeros((FRAMES, 2)), scene=plain), BOX)
    assert state == "still"


def test_changing_but_untrackable_background_is_unknown():
    rng = np.random.default_rng(5)
    frames = (rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8) for _ in range(FRAMES))
    state, _ = measure_camera_motion(frames, BOX)
    assert state == "unknown"


def _crowd(offsets, *, overlay=None, background_moves=True):
    """Coherent traffic over about 70 % of the picture in front of a still or moving camera."""
    traffic = _scene(2)
    for t, frame in enumerate(_frames(offsets)):
        x = 20 + (3 * t) % 90
        frame[:, 0:205] = np.repeat(traffic[20:260, x : x + 205, None], 3, axis=2)
        if overlay is not None:
            y0, y1, x0, x1 = overlay
            frame[y0:y1, x0:x1] = np.repeat(_scene(3)[y0:y1, x0:x1, None], 3, axis=2)
        yield frame


def test_still_camera_with_traffic_over_most_of_the_picture_is_still():
    state, _ = measure_camera_motion(_crowd(np.zeros((FRAMES, 2))), BOX)
    assert state == "still"


@pytest.mark.parametrize("low, high", [(12, 22), (30, 60), (128, 140)])
@pytest.mark.parametrize("things", ["posts", "one box"])
def test_noise_on_a_dim_or_plain_wall_does_not_hide_a_pan(low, high, things):
    """Sensor noise gives "points" that never move; they must not count as background."""
    rng = np.random.default_rng(7)
    wall = np.full((360, 520), low, dtype=np.uint8)
    if things == "posts":
        wall[260:] = high
        for x in range(100, 520, 90):
            wall[40:260, x : x + 6] = high
    else:
        wall[60:130, 150:230] = high
    offsets = np.stack([np.arange(FRAMES) * 1.5, np.zeros(FRAMES)], axis=1)
    frames = (
        np.clip(f + rng.normal(0, 1.5, f.shape[:2])[..., None], 0, 255).round().astype(np.uint8)
        for f in _frames(offsets, scene=wall)
    )
    assert measure_camera_motion(frames, BOX)[0] == "moved"


@pytest.mark.parametrize(
    "overlay",
    [(8, 36, 8, 90), (205, 232, 30, 290), (0, 24, 0, 320), (178, 196, 60, 260)],
    ids=["logo", "subtitle", "border", "high subtitle"],
)
def test_still_overlay_does_not_turn_a_moving_shot_into_a_still_one(overlay):
    offsets = np.stack([np.arange(FRAMES) * 0.8, np.zeros(FRAMES)], axis=1)

    def frames():
        y0, y1, x0, x1 = overlay
        fixed = np.repeat(_scene(3)[y0:y1, x0:x1, None], 3, axis=2)
        for frame in _frames(offsets):
            frame[y0:y1, x0:x1] = fixed
            yield frame

    assert measure_camera_motion(frames(), BOX)[0] == "moved"


@pytest.mark.parametrize("zoom", [1.03, 0.97])
def test_slow_zoom_is_found(zoom):
    scene = _scene()[60:300, 100:420]

    def frames():
        for t in range(FRAMES):
            m = cv2.getRotationMatrix2D((160, 120), 0, 1 + (zoom - 1) * t / (FRAMES - 1))
            gray = cv2.warpAffine(scene, m, (320, 240), borderMode=cv2.BORDER_REFLECT)
            yield np.repeat(gray[..., None], 3, axis=2)

    assert measure_camera_motion(frames(), BOX)[0] == "moved"


def test_static_path_prefers_airborne_free_frames_over_the_fit_mask():
    delta = np.tile([1.0, 2.0, 3.0], (30, 1))
    delta[10:] = 9.0  # airborne
    contact = np.arange(30) < 10
    path = camera_path(delta, contact, ~contact, 30.0, moving=False)
    assert np.allclose(path, [1.0, 2.0, 3.0])


def test_panning_camera_keeps_gravity_and_returns_every_orientation():
    tilt = Rotation.from_euler("x", -15.0, degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    angles = np.stack([np.linspace(0, 40, 20), np.linspace(0, 8, 20)], axis=1)
    r_w2c = Rotation.from_euler("yx", angles, degrees=True).as_matrix()
    true_wc = tilt @ np.swapaxes(r_w2c, -1, -2)
    body = Rotation.from_euler("y", np.linspace(-20, 30, 20)[:, None], degrees=True).as_matrix()
    g_cam = Rotation.from_matrix(np.swapaxes(true_wc, -1, -2) @ body).as_rotvec()
    g_wld = Rotation.from_matrix(body).as_rotvec()

    got = world_from_camera_rotations(g_cam, g_wld, r_w2c)

    # Equal to the truth up to one turn about the vertical axis.
    turn = got @ np.swapaxes(true_wc, -1, -2)
    assert np.allclose(turn, turn[0], atol=1e-6)
    assert np.allclose(turn[0] @ [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], atol=1e-6)


def test_static_camera_path_is_one_median_of_contact_frames():
    delta = np.tile([1.0, 2.0, 3.0], (30, 1))
    delta[10:20] += 5.0  # flight: says nothing about the camera
    contact = np.ones(30, dtype=bool)
    contact[10:20] = False
    path = camera_path(delta, contact, np.ones(30, dtype=bool), 30.0, moving=False)
    assert np.allclose(path, [1.0, 2.0, 3.0])


def test_moving_camera_path_follows_contacts_and_bridges_flight():
    t = np.arange(120, dtype=float)
    delta = np.stack([t / 60.0, np.full(120, 1.5), np.zeros(120)], axis=1)
    contact = np.ones(120, dtype=bool)
    contact[50:70] = False
    noisy = delta.copy()
    noisy[50:70] += 3.0
    path = camera_path(noisy, contact, np.ones(120, dtype=bool), 30.0, moving=True)
    # The flight span follows the contacts around it, not the value measured in it.
    assert np.allclose(path[45:75], delta[45:75], atol=0.05)


def test_confidence_is_on_the_clip_timeline_and_zero_without_detection():
    keypoints = np.zeros((4, 77, 3), dtype=np.float32)
    keypoints[:, :, 2] = np.array([0.2, 0.6, 1.4, 0.8])[:, None]
    observed = np.array([True, True, True, False])
    sample_pos = np.array([0.0, 0.5, 2.0, 3.0])

    keypoints[:, :, :2] = 10.0
    keypoints[:, 1, :2] = [-5.0, 10.0]  # outside the picture
    keypoints[:, 2, :2] = [10.0, 500.0]

    conf = _clip_confidence(keypoints, observed, sample_pos, None, 77, (640, 480))

    assert conf.shape == (4, 77)
    assert np.allclose(conf[:, 0], [0.2, 0.4, 1.0, 0.0])
    assert not conf[:, 1:3].any()


@pytest.mark.parametrize("mode", ["auto", "background"])
def test_moved_camera_without_trackable_background(tmp_path, monkeypatch, mode):
    """auto falls back to static with a warning; explicit background raises."""
    for name in REQUIRED_WEIGHT_FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    video = ModuleType("camera_flux.video")
    video.iter_frames = lambda clip: (np.zeros((64, 64, 3), np.uint8) for _ in range(4))
    monkeypatch.setitem(sys.modules, "camera_flux.video", video)
    config = {
        "detector": {},
        "motion": {
            "condition_spec": {
                "pose_release_id": "r",
                "observation_source": "o",
                "observation_joint_set": "soma77_native_v1",
            }
        },
        "pose": {"checkpoint": "p", "release": "body"},
        "observations": {"checkpoint": "v", "release_id": "o"},
    }
    tracks = SimpleNamespace(
        observed_primary=np.ones(4, bool),
        boxes_xys=np.ones((4, 3), np.float32),
        boxes_xyxy=np.ones((4, 4), np.float32),
    )
    keypoints = SimpleNamespace(
        release_id="o", predict=lambda _f, boxes: torch.zeros((len(boxes), 77, 3))
    )
    modes: list[str] = []

    def fake_camera_motion(*_a, mode, **_kw):
        modes.append(mode)
        if mode == "background":
            raise ValueError("lost")
        raise RuntimeError("reached the static path")

    clip = Clip(tmp_path / "c.mp4", 64, 64, 30.0, 4, tmp_path / "s.mp4", 64, 64)
    with (
        patch("camera_flux.pose.pipeline._detector_device", return_value="cpu"),
        patch("camera_flux.pose.pipeline._load_gemx_config", return_value=config),
        patch("camera_flux.pose.pipeline._create_detector", return_value=(object(), "cpu")),
        patch("camera_flux.pose.pipeline.detect_track_strided", return_value=tracks),
        patch("camera_flux.pose.pipeline.measure_camera_motion", return_value=("moved", 0.2)),
        patch("gem.common.pose2d.load_native77_detector", return_value=keypoints),
        patch("gem.inference.camera_motion.camera_motion", side_effect=fake_camera_motion),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        if mode == "auto":
            with pytest.raises(RuntimeError, match="static path"):
                estimate_motion(clip, tmp_path, tmp_path)
            assert modes == ["background", "static"]
            assert any("could not be followed" in str(w.message) for w in caught)
        else:
            with pytest.raises(CameraFluxError, match="camera_mode='static'"):
                estimate_motion(clip, tmp_path, tmp_path, camera_mode="background")
            assert modes == ["background"]

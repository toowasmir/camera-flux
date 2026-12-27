"""Unit tests for write_camera_json (no Blender required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from camera_flux.export import write_camera_json
from camera_flux.types import Camera, CameraFluxError, Clip, default_intrinsics
from tests.export.helpers import rot_y


def test_write_camera_json_contents_and_conventions(tmp_path: Path) -> None:
    clip = Clip(
        path=tmp_path / "work.mp4",
        width=1280,
        height=720,
        fps=29.97,
        frame_count=120,
        source_path=tmp_path / "src.mp4",
        source_width=1920,
        source_height=1080,
    )
    camera = Camera(
        intrinsics=default_intrinsics(1280, 720),
        rotation=np.eye(3, dtype=np.float64),
        position=np.array([0.5, 1.4, -3.2], dtype=np.float64),
    )

    out = tmp_path / "Türkçe klasör şğİ" / "camera.json"
    write_camera_json(camera, clip, out)

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["image_size"] == {"width": 1280, "height": 720}
    assert data["fps"] == 29.97
    np.testing.assert_allclose(data["intrinsics"], camera.intrinsics)
    np.testing.assert_allclose(data["rotation"], camera.rotation)
    np.testing.assert_allclose(data["position"], camera.position)

    conventions = data["conventions"]
    assert "Y up" in conventions["world_space"]
    assert "OpenCV" in conventions["camera_space"]
    assert "world_from_camera" in conventions["rotation"]
    assert "metres" in conventions["units"]

    # Static camera: compact JSON, no per-frame arrays.
    assert data["moving"] is False
    assert "rotations" not in data
    assert "positions" not in data


def _make_clip(tmp_path: Path, frames: int = 6, fps: float = 30.0) -> Clip:
    return Clip(
        path=tmp_path / "work.mp4",
        width=1280,
        height=720,
        fps=fps,
        frame_count=frames,
        source_path=tmp_path / "src.mp4",
        source_width=1920,
        source_height=1080,
    )


def test_write_camera_json_moving_camera_roundtrip(tmp_path: Path) -> None:
    frames = 6
    clip = _make_clip(tmp_path, frames)
    rotations = np.stack([rot_y(30.0 * i) for i in range(frames)])
    positions = np.array([[0.1 * i, 1.2, -3.0 - 0.05 * i] for i in range(frames)], dtype=np.float64)
    camera = Camera(
        intrinsics=default_intrinsics(1280, 720),
        rotation=rotations[0],
        position=positions[0],
        rotations=rotations,
        positions=positions,
    )

    out = tmp_path / "camera.json"
    write_camera_json(camera, clip, out)
    data = json.loads(out.read_text(encoding="utf-8"))

    assert data["schema_version"] == 1
    assert data["moving"] is True
    assert data["fps"] == 30.0
    assert data["image_size"] == {"width": 1280, "height": 720}
    # Backward-compatible representative (frame 0) pose is still present.
    np.testing.assert_allclose(data["rotation"], camera.rotation)
    np.testing.assert_allclose(data["position"], camera.position)
    np.testing.assert_allclose(data["rotations"], rotations)
    np.testing.assert_allclose(data["positions"], positions)
    assert len(data["rotations"]) == frames and len(data["positions"]) == frames


@pytest.mark.parametrize("bad", ["rotations", "positions"])
def test_write_camera_json_moving_frame_count_mismatch_raises(tmp_path: Path, bad: str) -> None:
    frames = 6
    clip = _make_clip(tmp_path, frames)
    rotations = np.stack([rot_y(10.0 * i) for i in range(frames)])
    positions = np.array([[0.0, 1.2, -3.0]] * frames, dtype=np.float64)
    camera = Camera(
        intrinsics=default_intrinsics(1280, 720),
        rotation=rotations[0],
        position=positions[0],
        rotations=rotations,
        positions=positions,
    )
    if bad == "rotations":
        camera.rotations = rotations[:-1]
    else:
        camera.positions = positions[:-1]

    out = tmp_path / "camera.json"
    with pytest.raises(CameraFluxError, match="frame"):
        write_camera_json(camera, clip, out)
    assert not out.exists()


def test_write_fbx_moving_camera_length_mismatch_raises(tmp_path: Path) -> None:
    from camera_flux.export import write_fbx
    from tests.export.helpers import make_soma77_motion

    motion = make_soma77_motion(fps=30.0, frames=12, seed=1)
    frames = 5
    rotations = np.stack([rot_y(10.0 * i) for i in range(frames)])
    positions = np.array([[0.0, 1.2, -3.0]] * frames, dtype=np.float64)
    camera = Camera(
        intrinsics=default_intrinsics(1280, 720),
        rotation=rotations[0],
        position=positions[0],
        rotations=rotations,
        positions=positions,
    )
    fake_blender = tmp_path / "fake_blender.exe"
    fake_blender.write_bytes(b"fake")
    out = tmp_path / "motion.fbx"
    with pytest.raises(CameraFluxError, match="frames"):
        write_fbx(motion, camera, out, fake_blender)
    assert not out.exists()


@pytest.mark.parametrize("case", ["intrinsics", "rotation", "position", "fps"])
def test_write_camera_json_rejects_non_finite_static_values(tmp_path: Path, case: str) -> None:
    fps = 30.0
    if case == "fps":
        fps = float("nan")
    clip = _make_clip(tmp_path, frames=4, fps=fps)
    camera = Camera(
        intrinsics=default_intrinsics(1280, 720),
        rotation=np.eye(3, dtype=np.float64),
        position=np.array([0.0, 1.2, -3.0], dtype=np.float64),
    )
    if case == "intrinsics":
        camera.intrinsics[0, 0] = np.nan
    elif case == "rotation":
        camera.rotation[1, 1] = np.inf
    elif case == "position":
        camera.position[2] = -np.inf

    out = tmp_path / "camera.json"
    with pytest.raises(CameraFluxError, match="finite|NaN|infinite"):
        write_camera_json(camera, clip, out)
    assert not out.exists()


@pytest.mark.parametrize("bad", ["rotations", "positions"])
def test_write_camera_json_rejects_non_finite_moving_values(tmp_path: Path, bad: str) -> None:
    frames = 4
    clip = _make_clip(tmp_path, frames=frames)
    rotations = np.tile(np.eye(3, dtype=np.float64), (frames, 1, 1))
    positions = np.zeros((frames, 3), dtype=np.float64)
    camera = Camera(
        intrinsics=default_intrinsics(1280, 720),
        rotation=rotations[0],
        position=positions[0],
        rotations=rotations,
        positions=positions,
    )
    if bad == "rotations":
        camera.rotations[1, 0, 2] = np.nan
    else:
        camera.positions[2, 1] = np.inf

    out = tmp_path / "camera.json"
    with pytest.raises(CameraFluxError, match="finite|NaN|infinite"):
        write_camera_json(camera, clip, out)
    assert not out.exists()


def test_write_job_json_rejects_non_finite_values(tmp_path: Path) -> None:
    from camera_flux.export.blender_runner import write_job_json

    out = tmp_path / "job.json"
    with pytest.raises(CameraFluxError, match="finite JSON"):
        write_job_json(out, {"fps": float("nan"), "nested": {"x": [1.0, float("inf")]}})
    assert not out.exists()


def test_write_fbx_rejects_non_finite_camera_and_motion_fps(tmp_path: Path) -> None:
    from camera_flux.export import write_fbx
    from tests.export.helpers import make_soma77_motion

    fake_blender = tmp_path / "fake_blender.exe"
    fake_blender.write_bytes(b"fake")
    frames = 12
    motion = make_soma77_motion(fps=30.0, frames=frames, seed=1)
    out = tmp_path / "motion.fbx"

    camera = Camera(
        intrinsics=default_intrinsics(640, 480),
        rotation=np.eye(3, dtype=np.float64),
        position=np.array([0.0, 1.2, -3.0], dtype=np.float64),
    )
    camera.position[0] = np.nan
    with pytest.raises(CameraFluxError, match="finite|NaN|infinite"):
        write_fbx(motion, camera, out, fake_blender)
    assert not out.exists()

    rotations = np.tile(np.eye(3, dtype=np.float64), (frames, 1, 1))
    positions = np.zeros((frames, 3), dtype=np.float64)
    moving = Camera(
        intrinsics=default_intrinsics(640, 480),
        rotation=rotations[0],
        position=positions[0],
        rotations=rotations,
        positions=positions,
    )
    moving.positions[3, 2] = np.inf
    with pytest.raises(CameraFluxError, match="finite|NaN|infinite"):
        write_fbx(motion, moving, out, fake_blender)
    assert not out.exists()

    good = Camera(
        intrinsics=default_intrinsics(640, 480),
        rotation=np.eye(3, dtype=np.float64),
        position=np.array([0.0, 1.2, -3.0], dtype=np.float64),
    )
    motion.fps = float("inf")
    with pytest.raises(CameraFluxError, match="fps"):
        write_fbx(motion, good, out, fake_blender)
    assert not out.exists()

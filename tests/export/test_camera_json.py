"""Unit tests for write_camera_json (no Blender required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from camera_flux.export import write_camera_json
from camera_flux.types import Camera, Clip, default_intrinsics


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

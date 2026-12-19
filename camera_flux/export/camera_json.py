"""Write camera intrinsics, extrinsics, and clip metadata as JSON."""

from __future__ import annotations

import json
from pathlib import Path

from camera_flux.export._io import atomic_write_text
from camera_flux.types import Camera, Clip

CONVENTIONS = {
    "world_space": "right-handed, +Y up, actor T-pose faces +Z, metres",
    "camera_space": "OpenCV, +X right, +Y down, +Z forward",
    "rotation": "3x3 matrix world_from_camera acting on column vectors (p_world = R @ p_cam + position)",
    "intrinsics": "3x3 pinhole matrix in clip pixels [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]",
    "units": "metres",
}


def write_camera_json(camera: Camera, clip: Clip, path: Path) -> None:
    """Write camera intrinsics, image size, fps, rotation, and position to JSON atomically."""
    out_path = Path(path)
    payload = {
        "schema_version": 1,
        "conventions": CONVENTIONS,
        "image_size": {
            "width": int(clip.width),
            "height": int(clip.height),
        },
        "fps": float(clip.fps),
        "intrinsics": [[float(v) for v in row] for row in camera.intrinsics],
        "rotation": [[float(v) for v in row] for row in camera.rotation],
        "position": [float(v) for v in camera.position],
    }

    atomic_write_text(out_path, json.dumps(payload, indent=2) + "\n", encoding="utf-8")

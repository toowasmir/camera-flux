"""Write camera intrinsics, extrinsics, and clip metadata as JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path

from camera_flux.export._io import atomic_write_text
from camera_flux.types import Camera, CameraFluxError, Clip

CONVENTIONS = {
    "world_space": "right-handed, +Y up, actor T-pose faces +Z, metres",
    "camera_space": "OpenCV, +X right, +Y down, +Z forward",
    "rotation": "3x3 matrix world_from_camera acting on column vectors (p_world = R @ p_cam + position)",
    "intrinsics": "3x3 pinhole matrix in clip pixels [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]",
    "units": "metres",
}


def _finite_number(name: str, value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CameraFluxError(
            f"Camera {name} contains a value that is not a finite number. Re-run camera estimation."
        ) from exc
    if not math.isfinite(number):
        raise CameraFluxError(
            f"Camera {name} contains NaN or infinite values. Re-run camera estimation."
        )
    return number


def _finite_rows(name: str, rows) -> list[list[float]]:
    try:
        return [[_finite_number(name, value) for value in row] for row in rows]
    except (TypeError, ValueError) as exc:
        raise CameraFluxError(
            f"Camera {name} is not a valid numeric matrix. Re-run camera estimation."
        ) from exc


def _finite_values(name: str, values) -> list[float]:
    try:
        return [_finite_number(name, value) for value in values]
    except (TypeError, ValueError) as exc:
        raise CameraFluxError(
            f"Camera {name} is not a valid numeric vector. Re-run camera estimation."
        ) from exc


def write_camera_json(camera: Camera, clip: Clip, path: Path) -> None:
    """Write camera intrinsics, image size, fps, rotation, and position to JSON atomically.

    Moving cameras also carry per-frame ``rotations`` (T x 3 x 3) and ``positions`` (T x 3);
    static cameras omit them and only set ``"moving": false``.
    """
    moving = bool(camera.is_moving)
    if moving:
        n_rot = len(camera.rotations)
        n_pos = len(camera.positions)
        if n_rot != clip.frame_count or n_pos != clip.frame_count:
            raise CameraFluxError(
                f"Moving camera has {n_rot} rotations and {n_pos} positions, but the clip has "
                f"{clip.frame_count} frames. Pass one camera pose per clip frame."
            )

    fps = _finite_number("fps", clip.fps)
    intrinsics = _finite_rows("intrinsics", camera.intrinsics)
    rotation = _finite_rows("rotation", camera.rotation)
    position = _finite_values("position", camera.position)
    rotations = None
    positions = None
    if moving:
        try:
            rotations = [_finite_rows("rotations", frame) for frame in camera.rotations]
            positions = [_finite_values("positions", frame) for frame in camera.positions]
        except (TypeError, ValueError) as exc:
            raise CameraFluxError(
                "Camera per-frame trajectory is not valid numeric data. Re-run camera estimation."
            ) from exc

    out_path = Path(path)
    payload = {
        "schema_version": 1,
        "conventions": CONVENTIONS,
        "image_size": {
            "width": int(clip.width),
            "height": int(clip.height),
        },
        "fps": fps,
        "intrinsics": intrinsics,
        "rotation": rotation,
        "position": position,
        "moving": moving,
    }
    if moving:
        payload["rotations"] = rotations
        payload["positions"] = positions

    try:
        text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise CameraFluxError(
            f"Could not write {out_path.name}: camera data is not valid finite JSON. Re-run camera estimation."
        ) from exc
    atomic_write_text(out_path, text, encoding="utf-8")

"""What is in a result folder. No ``bpy`` here."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._shared.retarget_core import CameraFluxError, ParsedMotion, parse_motion_bvh


_FAR = 1e6  # metres or pixels; anything beyond is damage, and would overflow in Blender
_NEEDED_JOINTS = {"Hips", "LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"}


@dataclass
class Result:
    folder: Path
    bvh: Path  # for the retargeting mathematics
    motion: Path  # motion.fbx, or motion.bvh when there is no fbx
    camera: dict | None
    mask: Path | None
    edited: bool


def read_camera(path: Path) -> dict:
    """Read ``camera.json`` and check the numbers the add-on uses."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("intrinsics", "rotation"):
            rows = [[float(v) for v in row] for row in data[key]]
            if len(rows) != 3 or any(len(row) != 3 for row in rows):
                raise ValueError(key)
            data[key] = rows
        data["position"] = [float(v) for v in data["position"]]
        data["fps"] = float(data["fps"])
        k, turn = data["intrinsics"], data["rotation"]
        numbers = [v for row in k + turn for v in row] + data["position"]
        ok = (
            len(data["position"]) == 3
            and all(math.isfinite(v) and abs(v) <= _FAR for v in numbers)
            and all(abs(v) <= 1.001 for row in turn for v in row)
            and 0 < data["fps"] <= 1000
            and min(k[0][0], k[1][1]) > 0
            and all(0.5 <= centre <= 32768 for centre in (k[0][2], k[1][2]))  # picture sides up to 65536
        )
        if not ok:
            raise ValueError("values")
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise CameraFluxError(f"{path.name} is damaged or cannot be read. Run camera-flux again for this video.") from exc
    return data


def read_motion(path: Path) -> ParsedMotion:
    """``motion.bvh`` with the joints and numbers that import and retargeting can work with."""
    damaged = f"{path.name} is damaged. Run camera-flux again for this video."
    try:
        motion = parse_motion_bvh(path)
    except (ValueError, IndexError, KeyError, OverflowError) as exc:
        raise CameraFluxError(damaged) from exc
    names = set(motion.names)
    if not (
        _NEEDED_JOINTS <= names
        and names & {"Spine1", "Chest"}
        and 0 < motion.fps <= 1000
        # NaN fails the comparison too.
        and all(np.all(np.abs(a) <= _FAR) for a in (motion.rest_pos, motion.world_pos, motion.world_rot))
    ):
        raise CameraFluxError(damaged)
    return motion


def locate(folder: str | Path, *, edited: bool = False) -> Result:
    if not str(folder).strip():
        raise CameraFluxError("Choose a result folder first.")
    folder = Path(folder)
    if not folder.is_dir():
        raise CameraFluxError(f"Result folder not found: {folder}")
    stem = "motion_edited" if edited else "motion"
    bvh = folder / f"{stem}.bvh"
    if not bvh.is_file():
        raise CameraFluxError(f"There is no {stem}.bvh in {folder}. Choose a camera-flux result folder.")
    fbx = folder / f"{stem}.fbx"
    camera = folder / "camera.json"
    mask = folder / "mask.mp4"
    return Result(
        folder=folder,
        bvh=bvh,
        motion=fbx if fbx.is_file() else bvh,
        camera=read_camera(camera) if camera.is_file() else None,
        mask=mask if mask.is_file() else None,
        edited=edited,
    )

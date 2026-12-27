"""What is in a result folder. No ``bpy`` here."""

from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._shared.retarget_core import CameraFluxError, ParsedMotion, parse_motion_bvh


_FAR = 1e6  # metres or pixels; anything beyond is damage, and would overflow in Blender
_NEEDED_JOINTS = {"Hips", "LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"}
_SURFACE_KINDS = {"floor", "fence", "wall", "step", "prop"}
_CONTACT_JOINTS = {"LeftHand", "RightHand", "LeftFoot", "RightFoot"}
_CONTACT_SOURCES = {"auto", "ai", "manual"}
_MAX_SURFACES = 256
_MAX_CONTACTS = 4096
_MAX_TEXT = 120
_MAX_FRAME = 10_000_000
_UNIT_TOLERANCE = 1e-2


@dataclass
class Result:
    folder: Path
    bvh: Path  # for the retargeting mathematics
    motion: Path  # motion.fbx, or motion.bvh when there is no fbx
    camera: dict | None
    mask: Path | None
    edited: bool
    scene: dict | None = None


def _real_number(value) -> float:
    """Accept only real JSON numbers (never booleans or numeric strings)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("not a number") from exc
    if not math.isfinite(number):
        raise ValueError("not finite")
    return number


def _vector(value, length: int, limit: float) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError("vector shape")
    out = [_real_number(v) for v in value]
    if not all(abs(v) <= limit for v in out):
        raise ValueError("vector values")
    return out


def _matrix(value, rows: int, cols: int, limit: float) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise ValueError("matrix shape")
    out = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise ValueError("matrix row shape")
        cells = [_real_number(v) for v in row]
        if not all(abs(v) <= limit for v in cells):
            raise ValueError("matrix values")
        out.append(cells)
    return out


def _rotation(value) -> list[list[float]]:
    rotation = _matrix(value, 3, 3, 1.001)
    matrix = np.asarray(rotation, dtype=np.float64)
    if (
        not np.allclose(matrix.T @ matrix, np.eye(3), atol=_UNIT_TOLERANCE, rtol=0.0)
        or float(np.linalg.det(matrix)) <= 0.0
    ):
        raise ValueError("not a right-handed rotation")
    return rotation


def _unit_vector(value, length: int, limit: float) -> list[float]:
    vector = _vector(value, length, limit)
    norm = math.sqrt(sum(v * v for v in vector))
    if abs(norm - 1.0) > _UNIT_TOLERANCE:
        raise ValueError("not a unit vector")
    return vector


def _identifier(value) -> str:
    """Match ``camera_flux/scene/io.py``: printable text, no control chars, trimmed."""
    if not isinstance(value, str) or not value.strip() or len(value) > _MAX_TEXT:
        raise ValueError("bad identifier")
    if value != value.strip():
        raise ValueError("bad identifier")
    if any(unicodedata.category(ch).startswith("C") for ch in value):
        raise ValueError("bad identifier")
    return value


def _frame_number(value) -> int:
    """Match ``camera_flux/scene/io.py``: whole frames, accepting integral floats."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("bad frame number")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError("bad frame number")
        if not 0.0 <= value <= _MAX_FRAME:
            raise ValueError("bad frame number")
    number = int(value)
    if not 0 <= number <= _MAX_FRAME:
        raise ValueError("bad frame number")
    return number


def read_camera(path: Path) -> dict:
    """Read ``camera.json`` and check the numbers the add-on uses."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("root")
        k = _matrix(data["intrinsics"], 3, 3, _FAR)
        turn = _matrix(data["rotation"], 3, 3, 1.001)
        position = _vector(data["position"], 3, _FAR)
        data["intrinsics"], data["rotation"], data["position"] = k, turn, position
        data["fps"] = _real_number(data["fps"])
        ok = (
            0 < data["fps"] <= 1000
            and min(k[0][0], k[1][1]) > 0
            and all(0.5 <= centre <= 32768 for centre in (k[0][2], k[1][2]))  # picture sides up to 65536
        )
        if not ok:
            raise ValueError("values")
        moving = data.get("moving", False)
        if not isinstance(moving, bool):
            raise ValueError("moving")
        if moving:
            rotations = data["rotations"]
            positions = data["positions"]
            if not isinstance(rotations, (list, tuple)) or len(rotations) < 1:
                raise ValueError("rotations")
            if not isinstance(positions, (list, tuple)) or len(positions) != len(rotations):
                raise ValueError("positions")
            data["rotations"] = [_matrix(rotation, 3, 3, 1.001) for rotation in rotations]
            data["positions"] = [_vector(position, 3, _FAR) for position in positions]
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, IndexError) as exc:
        raise CameraFluxError(f"{path.name} is damaged or cannot be read. Run camera-flux again for this video.") from exc
    return data


def read_scene(path: Path) -> dict:
    """Read ``scene.json`` and check surface geometry and contacts the add-on uses."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("root")
        version = data.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int) or version != 1:
            raise ValueError("schema_version")
        if "conventions" in data:
            conventions = data["conventions"]
            if not isinstance(conventions, dict) or len(conventions) > 32:
                raise ValueError("conventions")
        surfaces = data["surfaces"]
        contacts = data["contacts"]
        if not isinstance(surfaces, list) or not isinstance(contacts, list):
            raise ValueError("lists")
        if len(surfaces) > _MAX_SURFACES or len(contacts) > _MAX_CONTACTS:
            raise ValueError("too many items")

        clean_surfaces = []
        seen: set[str] = set()
        for surface in surfaces:
            if not isinstance(surface, dict):
                raise ValueError("surface")
            surface_id = _identifier(surface["id"])
            if surface_id in seen:
                raise ValueError("duplicate surface id")
            seen.add(surface_id)
            kind = surface["kind"]
            if kind not in _SURFACE_KINDS:
                raise ValueError("surface kind")
            center = _vector(surface["center"], 3, _FAR)
            normal = _unit_vector(surface["normal"], 3, _FAR)
            size = _vector(surface["size"], 3, _FAR)
            if any(v <= 0.0 for v in size):
                raise ValueError("surface size")
            rotation = _rotation(surface["rotation"])
            confidence = _real_number(surface.get("confidence", 1.0))
            if not (0.0 <= confidence <= 1.0):
                raise ValueError("surface confidence")
            item = dict(surface)
            item.update(
                id=surface_id,
                kind=kind,
                center=center,
                normal=normal,
                size=size,
                rotation=rotation,
                confidence=confidence,
            )
            clean_surfaces.append(item)

        clean_contacts = []
        for contact in contacts:
            if not isinstance(contact, dict):
                raise ValueError("contact")
            joint = contact["joint"]
            surface_id = contact["surface_id"]
            if not isinstance(joint, str) or joint not in _CONTACT_JOINTS:
                raise ValueError("contact joint")
            if not isinstance(surface_id, str) or surface_id not in seen:
                raise ValueError("contact surface")
            start = _frame_number(contact["start"])
            end = _frame_number(contact["end"])
            if end <= start:
                raise ValueError("contact span")
            point = _vector(contact["point"], 3, _FAR)
            normal = _unit_vector(contact["normal"], 3, _FAR)
            source = contact.get("source", "auto")
            if source not in _CONTACT_SOURCES:
                raise ValueError("contact source")
            item = dict(contact)
            item.update(
                joint=joint,
                start=start,
                end=end,
                surface_id=surface_id,
                point=point,
                normal=normal,
                source=source,
            )
            clean_contacts.append(item)

        data["surfaces"] = clean_surfaces
        data["contacts"] = clean_contacts
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, IndexError) as exc:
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
    scene = folder / "scene.json"
    return Result(
        folder=folder,
        bvh=bvh,
        motion=fbx if fbx.is_file() else bvh,
        camera=read_camera(camera) if camera.is_file() else None,
        mask=mask if mask.is_file() else None,
        edited=edited,
        scene=read_scene(scene) if scene.is_file() else None,
    )

"""Strict JSON serialization of ``Scene`` (``scene.json``, schema_version 1)."""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path

import numpy as np

from camera_flux.export._io import atomic_write_text
from camera_flux.types import (
    CONTACT_SOURCES,
    SURFACE_KINDS,
    CameraFluxError,
    Scene,
    SceneContact,
    Surface,
)

SCHEMA_VERSION = 1
MAX_SURFACES = 256
MAX_CONTACTS = 2048
MAX_TEXT = 120
MAX_COORD = 1.0e4
MAX_SIZE = 1.0e4
MAX_FRAME = 10_000_000
MAX_JSON_CHARS = 4_000_000
CONTACT_JOINTS = ("LeftHand", "RightHand", "LeftFoot", "RightFoot")

CONVENTIONS = {
    "units": "metres",
    "up": [0, 1, 0],
    "handedness": "right-handed",
    "rotation": "world_from_local",
    "normal": "unit outward normal",
    "contact_frames": "clip frames, start inclusive, end exclusive",
}


def _vec(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]


def _matrix(values: np.ndarray) -> list[list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    return [[float(v) for v in row] for row in arr]


def scene_to_dict(scene: Scene) -> dict:
    """The JSON-ready dictionary for ``scene.json``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "conventions": {k: (list(v) if isinstance(v, list) else v) for k, v in CONVENTIONS.items()},
        "surfaces": [
            {
                "id": s.id,
                "kind": s.kind,
                "center": _vec(s.center),
                "normal": _vec(s.normal),
                "size": _vec(s.size),
                "rotation": _matrix(s.rotation),
                "confidence": float(s.confidence),
            }
            for s in scene.surfaces
        ],
        "contacts": [
            {
                "joint": c.joint,
                "start": int(c.start),
                "end": int(c.end),
                "surface_id": c.surface_id,
                "point": _vec(c.point),
                "normal": _vec(c.normal),
                "source": c.source,
            }
            for c in scene.contacts
        ],
    }


def _fields(value: object, where: str, names: tuple[str, ...]) -> dict:
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"{where} must be an object with exactly the fields {', '.join(names)}")
    return value


def _list(value: object, where: str, limit: int) -> list:
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError(f"{where} must be a list of at most {limit} entries")
    return value


def _identifier(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise ValueError(f"{where} must be a non-empty text of at most {MAX_TEXT} characters")
    if value != value.strip():
        raise ValueError(f"{where} must not start or end with whitespace")
    if any(unicodedata.category(c).startswith("C") for c in value):
        raise ValueError(f"{where} must not contain control characters")
    return value


def _number(value: object, where: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{where} must be a finite number from {low} to {high}") from None
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{where} must be a finite number from {low} to {high}")
    return number


def _vec3(value: object, where: str, limit: float) -> np.ndarray:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{where} must be a list of three numbers")
    return np.array([_number(v, where, -limit, limit) for v in value], dtype=np.float64)


def _size3(value: object, where: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{where} must be a list of three positive numbers")
    result = np.array([_number(v, where, 0.0, MAX_SIZE) for v in value], dtype=np.float64)
    if (result <= 0).any():
        raise ValueError(f"{where} must contain positive numbers")
    return result


def _unit_normal(value: object, where: str) -> np.ndarray:
    normal = _vec3(value, where, MAX_COORD)
    norm = float(np.linalg.norm(normal))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"{where} must be a unit vector (norm={norm:.4f})")
    return normal


def _rotation(value: object, where: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{where} must be a 3x3 list of numbers")
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"{where} must be a 3x3 list of numbers")
        rows.append([_number(v, where, -1.0e3, 1.0e3) for v in row])
    rotation = np.array(rows, dtype=np.float64)
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3):
        raise ValueError(f"{where} is not an orthonormal rotation matrix")
    det = float(np.linalg.det(rotation))
    if abs(det - 1.0) > 2e-3:
        raise ValueError(f"{where} is not a right-handed rotation matrix (determinant={det:.4f})")
    return rotation


def _frame_number(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a whole frame number")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{where} must be a whole frame number")
    number = int(value)
    if not 0 <= number <= MAX_FRAME:
        raise ValueError(f"{where} must be from 0 to {MAX_FRAME}")
    return number


def _validate(data: object) -> Scene:
    data = _fields(data, "the scene", ("schema_version", "conventions", "surfaces", "contacts"))
    version = data["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {version!r} (expected {SCHEMA_VERSION})")
    conventions = data["conventions"]
    if not isinstance(conventions, dict) or len(conventions) > 32:
        raise ValueError("conventions must be a small object")

    surfaces: list[Surface] = []
    ids: set[str] = set()
    for item in _list(data["surfaces"], "surfaces", MAX_SURFACES):
        item = _fields(item, "a surface", ("id", "kind", "center", "normal", "size", "rotation", "confidence"))
        sid = _identifier(item["id"], "a surface id")
        if sid in ids:
            raise ValueError(f"surface id {sid!r} is used more than once")
        ids.add(sid)
        kind = item["kind"]
        if kind not in SURFACE_KINDS:
            raise ValueError(f"surface {sid!r} has unknown kind {kind!r}; expected one of {', '.join(SURFACE_KINDS)}")
        center = _vec3(item["center"], f"surface {sid!r} center", MAX_COORD)
        normal = _unit_normal(item["normal"], f"surface {sid!r} normal")
        size = _size3(item["size"], f"surface {sid!r} size")
        rotation = _rotation(item["rotation"], f"surface {sid!r} rotation")
        confidence = _number(item["confidence"], f"surface {sid!r} confidence", 0.0, 1.0)
        try:
            surfaces.append(Surface(sid, kind, center, normal, size, rotation, confidence))
        except ValueError as problem:
            raise ValueError(f"surface {sid!r}: {problem}") from None

    contacts: list[SceneContact] = []
    for item in _list(data["contacts"], "contacts", MAX_CONTACTS):
        item = _fields(item, "a contact", ("joint", "start", "end", "surface_id", "point", "normal", "source"))
        joint = item["joint"]
        if joint not in CONTACT_JOINTS:
            raise ValueError(f"contact joint must be one of {', '.join(CONTACT_JOINTS)}")
        start = _frame_number(item["start"], "contact start")
        end = _frame_number(item["end"], "contact end")
        if end <= start:
            raise ValueError(f"contact span [{start}, {end}) must have end > start")
        sid = _identifier(item["surface_id"], "a contact surface_id")
        if sid not in ids:
            raise ValueError(f"contact references unknown surface {sid!r}")
        point = _vec3(item["point"], "contact point", MAX_COORD)
        normal = _unit_normal(item["normal"], "contact normal")
        source = item["source"]
        if source not in CONTACT_SOURCES:
            raise ValueError(f"contact source must be one of {', '.join(CONTACT_SOURCES)}")
        try:
            contacts.append(SceneContact(joint, start, end, sid, point, normal, source))
        except ValueError as problem:
            raise ValueError(f"contact: {problem}") from None

    try:
        return Scene(surfaces=surfaces, contacts=contacts)
    except ValueError as problem:
        raise ValueError(str(problem)) from None


def scene_from_dict(data: object) -> Scene:
    """Validate a decoded ``scene.json`` object strictly and return a ``Scene``."""
    try:
        return _validate(data)
    except ValueError as problem:
        raise CameraFluxError(
            f"The scene data cannot be used: {str(problem)[:300]}. Fix or regenerate scene.json."
        ) from None


def write_scene_json(scene: Scene, path: Path) -> None:
    """Validate and write ``scene`` atomically as UTF-8 JSON."""
    path = Path(path)
    try:
        payload = scene_to_dict(scene)
        _validate(payload)
    except ValueError as problem:
        raise CameraFluxError(
            f"Cannot write {path}: the scene cannot be saved: {str(problem)[:300]}. "
            "Fix the surface ids and values first."
        ) from None
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError, UnicodeError) as problem:
        raise CameraFluxError(
            f"Cannot write {path}: the scene contains invalid numbers or text ({problem})."
        ) from None
    try:
        atomic_write_text(path, text, encoding="utf-8")
    except UnicodeError as problem:
        raise CameraFluxError(
            f"Cannot write {path}: the scene contains text that is not valid Unicode ({problem})."
        ) from None


def read_scene_json(path: Path) -> Scene:
    """Read and strictly validate a ``scene.json`` file."""
    path = Path(path)
    try:
        if path.is_dir():
            raise CameraFluxError(
                f"Cannot read {path}: it is a folder. Give the path to a scene.json file."
            )
        text = path.read_text(encoding="utf-8-sig")
    except CameraFluxError:
        raise
    except FileNotFoundError:
        raise CameraFluxError(
            f"Cannot read {path}: the file does not exist. Check the path to scene.json."
        ) from None
    except UnicodeDecodeError:
        raise CameraFluxError(
            f"Cannot read {path}: it is not UTF-8 text. Restore scene.json or regenerate it."
        ) from None
    except OSError as exc:
        raise CameraFluxError(
            f"Cannot read {path}: {exc}. Check that the file exists and you can read it."
        ) from None
    if len(text) > MAX_JSON_CHARS:
        raise CameraFluxError(
            f"Cannot read {path}: the file is too large to be a scene.json. Restore or regenerate it."
        )
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise CameraFluxError(
            f"Cannot read {path}: it is not valid JSON. Restore scene.json or regenerate it."
        ) from None
    return scene_from_dict(data)

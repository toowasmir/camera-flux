"""Shared data types. This file is the contract between the modules.

Only the orchestrator changes it. See docs/ARCHITECTURE.md for the rules.

Conventions
-----------
World space:  right-handed, +Y up, the actor's T-pose faces +Z, metres.
              The floor is y = 0, and the origin lies below the root joint of the first frame.
Camera space: OpenCV, +X right, +Y down, +Z forward.
Images:       RGB, uint8, (height, width, 3). Alpha: float32 in [0, 1], (height, width).
Rotations:    3x3 matrices that act on column vectors.
Timeline:     every per-frame array has one entry per clip frame, at ``Clip.fps``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal

import numpy as np


SurfaceKind = Literal["floor", "fence", "wall", "step", "prop"]
ContactSource = Literal["auto", "ai", "manual"]
SURFACE_KINDS: tuple[SurfaceKind, ...] = ("floor", "fence", "wall", "step", "prop")
CONTACT_SOURCES: tuple[ContactSource, ...] = ("auto", "ai", "manual")


class CameraFluxError(Exception):
    """An expected failure. The message is shown to the user as it is, so say what to do."""


@dataclass(frozen=True)
class Clip:
    """The working copy of the input video, with a constant frame rate and upright frames."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    source_path: Path
    source_width: int  # upright, after the rotation flag is applied
    source_height: int


def default_intrinsics(width: int, height: int) -> np.ndarray:
    """Camera matrix used when the focal length is unknown: focal length = image diagonal."""
    focal = float(np.hypot(width, height))
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)


class _Saved:
    """Save and load a dataclass of arrays, so that each stage can run on its own."""

    def save(self, path: Path) -> None:
        arrays = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if val is not None:
                arrays[f.name] = np.asarray(val)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            kwargs = {}
            for f in fields(cls):
                if f.name in data:
                    kwargs[f.name] = data[f.name]
            return cls(**kwargs)


def _expect_rotations(name: str, r: np.ndarray) -> None:
    if not np.allclose(r @ np.swapaxes(r, -1, -2), np.eye(3), atol=1e-3) or (np.linalg.det(r) < 0).any():
        raise ValueError(f"{name} contains matrices that are not rotations")


def _expect(name: str, array: np.ndarray, shape: tuple) -> None:
    ok = array.ndim == len(shape) and all(want in (None, got) for want, got in zip(shape, array.shape))
    if not ok:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")


@dataclass
class ActorTrack(_Saved):
    """Where the chosen actor is. Pose and matte must both use this one track."""

    boxes: np.ndarray  # (T, 4) x0, y0, x1, y1 in clip pixels
    visible: np.ndarray  # (T,) bool; boxes of invisible frames must be ignored

    def __post_init__(self) -> None:
        _expect("boxes", self.boxes, (None, 4))
        _expect("visible", self.visible, (len(self.boxes),))


@dataclass
class Camera(_Saved):
    """The camera that is exported. The same ``intrinsics`` must be given to the pose model.

    For a static camera ``rotations`` and ``positions`` are ``None``. For a moving camera they
    hold one ``world_from_camera`` rotation and world position per clip frame, while ``rotation``
    and ``position`` hold the representative (frame 0) pose for backward-compatible callers.
    """

    intrinsics: np.ndarray  # (3, 3) in clip pixels
    rotation: np.ndarray  # (3, 3) world_from_camera
    position: np.ndarray  # (3,) camera centre in world space
    rotations: np.ndarray | None = None  # (T, 3, 3) world_from_camera per frame, or None
    positions: np.ndarray | None = None  # (T, 3) camera centre per frame, or None

    def __post_init__(self) -> None:
        _expect("intrinsics", self.intrinsics, (3, 3))
        _expect("rotation", self.rotation, (3, 3))
        _expect("position", self.position, (3,))
        if (self.rotations is None) != (self.positions is None):
            raise ValueError("Camera rotations and positions must both be set or both be None")
        if self.rotations is not None and self.positions is not None:
            _expect("rotations", self.rotations, (None, 3, 3))
            _expect("positions", self.positions, (len(self.rotations), 3))
            if len(self.rotations) < 1:
                raise ValueError("Camera trajectory must have at least one frame")
            _expect_rotations("rotations", self.rotations)

    @property
    def is_moving(self) -> bool:
        return self.rotations is not None and self.positions is not None

    @property
    def frame_count(self) -> int:
        return len(self.rotations) if self.rotations is not None else 1

    def rotation_at(self, frame: int) -> np.ndarray:
        if self.rotations is None:
            return self.rotation
        idx = max(0, min(int(frame), len(self.rotations) - 1))
        return self.rotations[idx]

    def position_at(self, frame: int) -> np.ndarray:
        if self.positions is None:
            return self.position
        idx = max(0, min(int(frame), len(self.positions) - 1))
        return self.positions[idx]


@dataclass
class Surface:
    """One reconstructed 3D scene surface in world metres (+Y up)."""

    id: str
    kind: SurfaceKind
    center: np.ndarray  # (3,) world metres
    normal: np.ndarray  # (3,) unit normal vector in world space
    size: np.ndarray  # (3,) (width, height, depth) in local axes, metres (> 0)
    rotation: np.ndarray  # (3, 3) world_from_local rotation matrix
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Surface id must be a non-empty string")
        if self.kind not in SURFACE_KINDS:
            raise ValueError(f"Unsupported surface kind {self.kind!r}")
        self.center = np.asarray(self.center, dtype=np.float64)
        self.normal = np.asarray(self.normal, dtype=np.float64)
        self.size = np.asarray(self.size, dtype=np.float64)
        self.rotation = np.asarray(self.rotation, dtype=np.float64)
        self.confidence = float(self.confidence)
        _expect("center", self.center, (3,))
        _expect("normal", self.normal, (3,))
        _expect("size", self.size, (3,))
        _expect("rotation", self.rotation, (3, 3))
        norm = float(np.linalg.norm(self.normal))
        if abs(norm - 1.0) > 1e-2:
            raise ValueError(f"Surface normal must be a unit vector (norm={norm})")
        if (self.size <= 0).any():
            raise ValueError("Surface size components must be positive")
        _expect_rotations("rotation", self.rotation)
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Surface confidence must be in [0, 1]")


@dataclass
class SceneContact:
    """A time span during which a hand or foot rests on a scene surface."""

    joint: str
    start: int  # inclusive clip frame
    end: int  # exclusive clip frame
    surface_id: str
    point: np.ndarray  # (3,) world metres on the surface
    normal: np.ndarray  # (3,) unit outward normal at the contact
    source: ContactSource = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.joint, str) or not self.joint.strip():
            raise ValueError("SceneContact joint must be a non-empty string")
        if not isinstance(self.surface_id, str) or not self.surface_id.strip():
            raise ValueError("SceneContact surface_id must be a non-empty string")
        self.start = int(self.start)
        self.end = int(self.end)
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid contact span [{self.start}, {self.end})")
        self.point = np.asarray(self.point, dtype=np.float64)
        self.normal = np.asarray(self.normal, dtype=np.float64)
        _expect("point", self.point, (3,))
        _expect("normal", self.normal, (3,))
        norm = float(np.linalg.norm(self.normal))
        if abs(norm - 1.0) > 1e-2:
            raise ValueError(f"SceneContact normal must be a unit vector (norm={norm})")
        if self.source not in CONTACT_SOURCES:
            raise ValueError(f"Unsupported contact source {self.source!r}")


@dataclass
class Scene:
    """Reconstructed scene surfaces and real hand/foot contacts in world space."""

    surfaces: list[Surface] = field(default_factory=list)
    contacts: list[SceneContact] = field(default_factory=list)

    def __post_init__(self) -> None:
        ids = [s.id for s in self.surfaces]
        if len(ids) != len(set(ids)):
            raise ValueError("Scene surface ids must be unique")
        known = set(ids)
        for contact in self.contacts:
            if contact.surface_id not in known:
                raise ValueError(f"SceneContact references unknown surface {contact.surface_id!r}")

    def surface(self, surface_id: str) -> Surface | None:
        for s in self.surfaces:
            if s.id == surface_id:
                return s
        return None


@dataclass
class Motion(_Saved):
    """Skeleton animation. ``joint_positions`` below defines what the numbers mean.

    ``rotations`` are relative to the T-pose and carry no joint orientation: identity
    everywhere gives the T-pose. ``rest_orientations`` only describe the bone axes, for
    formats that can store them. Parents come before their children; joint 0 is the only root.
    """

    fps: float
    joint_names: np.ndarray  # (J,) str
    parents: np.ndarray  # (J,) int, -1 for the root
    rest_positions: np.ndarray  # (J, 3) T-pose joint positions
    rest_orientations: np.ndarray  # (J, 3, 3) T-pose joint axes in world space
    rotations: np.ndarray  # (T, J, 3, 3) rotation of each joint relative to its parent
    root_positions: np.ndarray  # (T, 3) world position of joint 0

    def __post_init__(self) -> None:
        self.fps = float(self.fps)
        joints = len(self.joint_names)
        _expect("joint_names", self.joint_names, (joints,))
        _expect("parents", self.parents, (joints,))
        _expect("rest_positions", self.rest_positions, (joints, 3))
        _expect("rest_orientations", self.rest_orientations, (joints, 3, 3))
        _expect("rotations", self.rotations, (None, joints, 3, 3))
        _expect("root_positions", self.root_positions, (len(self.rotations), 3))
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.parents[0] != -1 or any(not 0 <= p < j for j, p in enumerate(self.parents) if j):
            raise ValueError("joint 0 must be the only root, and parents must come before children")
        for name in ("rest_orientations", "rotations"):
            r = getattr(self, name)
            if not np.allclose(r @ np.swapaxes(r, -1, -2), np.eye(3), atol=1e-3) or (np.linalg.det(r) < 0).any():
                raise ValueError(f"{name} contains matrices that are not rotations")


def joint_positions(motion: Motion) -> np.ndarray:
    """World joint positions (T, J, 3). Exporters are correct when they reproduce these."""
    world = np.empty_like(motion.rotations, dtype=np.float64)
    out = np.empty(motion.rotations.shape[:2] + (3,), dtype=np.float64)
    world[:, 0], out[:, 0] = motion.rotations[:, 0], motion.root_positions
    for j in range(1, len(motion.parents)):
        p = motion.parents[j]
        out[:, j] = out[:, p] + world[:, p] @ (motion.rest_positions[j] - motion.rest_positions[p])
        world[:, j] = world[:, p] @ motion.rotations[:, j]
    return out


@dataclass
class Evidence(_Saved):
    """What the picture itself showed, to compare a motion with. On the clip's timeline.

    It is resampled the way the motion is, so both share its timing: at most 0.4 frame off at 25 fps.
    """

    keypoints: np.ndarray  # (T, J, 3): x, y in clip pixels and confidence in [0, 1]; same joints as Motion
    camera_rotations: np.ndarray  # (T, 3, 3) world_from_camera of the real camera on each frame
    camera_positions: np.ndarray  # (T, 3) its centre in world space

    def __post_init__(self) -> None:
        _expect("keypoints", self.keypoints, (None, None, 3))
        _expect("camera_rotations", self.camera_rotations, (len(self.keypoints), 3, 3))
        _expect("camera_positions", self.camera_positions, (len(self.keypoints), 3))


@dataclass
class PoseResult:
    """Everything the pose stage hands over."""

    motion: Motion
    track: ActorTrack
    camera: Camera
    # (T, J) in [0, 1], on the clip's timeline: how well each joint was seen in the picture. None if unknown.
    confidence: np.ndarray | None = None
    evidence: Evidence | None = None  # None if the 2D keypoints do not fit the skeleton

    def __post_init__(self) -> None:
        if self.confidence is not None:
            _expect("confidence", self.confidence, self.motion.rotations.shape[:2])
        if self.evidence is not None:
            _expect("evidence.keypoints", self.evidence.keypoints, (*self.motion.rotations.shape[:2], 3))

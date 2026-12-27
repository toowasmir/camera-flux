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

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np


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
        np.savez_compressed(path, **{f.name: np.asarray(getattr(self, f.name)) for f in fields(self)})

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**{f.name: data[f.name] for f in fields(cls)})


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
    """The static camera that is exported. The same ``intrinsics`` must be given to the pose model."""

    intrinsics: np.ndarray  # (3, 3) in clip pixels
    rotation: np.ndarray  # (3, 3) world_from_camera
    position: np.ndarray  # (3,) camera centre in world space

    def __post_init__(self) -> None:
        _expect("intrinsics", self.intrinsics, (3, 3))
        _expect("rotation", self.rotation, (3, 3))
        _expect("position", self.position, (3,))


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

"""How well a motion, seen through the real camera, lies on what the picture showed.

The joints are projected with the camera of each frame and compared with the 2D keypoints.

* A joint's error is its distance in the picture, in percent of the actor's height: the height of the
  skeleton in the T-pose, seen at the depth of the root. A crouch therefore does not shrink the yardstick.
* Only main body joints count (``_WEIGHTS``; fingers, toe tips and the face do not), each by its weight
  times the confidence of its keypoint. Joints that were not seen do not count at all.
* One joint counts with at most ``MOST_ERROR``, so a single wild keypoint moves a frame by about 1 %.
* A frame's score is 100 / (1 + (error / HALF_ERROR)^2), and ``total`` is the mean over the frames.
  Keypoints are not exact and neither is the body shape, so a good motion still lies a few percent off:
  that must stay high (3 % scores 80), while 10 % (hips and head 17 cm too high) must be low (26).

A high score is no proof of depth: one camera cannot see it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_closing, label

from camera_flux.types import CameraFluxError, Evidence, Motion, joint_positions

SEEN = 0.5  # keypoint confidence from which a joint counts
MIN_JOINTS = 4  # seen main joints that a frame needs to be scored
NEAR = 0.1  # metres; closer to the camera than this, or behind it, there is no picture
MOST_ERROR = 20.0  # percent of the actor's height
HALF_ERROR = 6.0  # error that scores 50
BAD_ERROR = 5.0  # frames above this are listed in ``worst``
WORST_GAP = 5  # frames; bad runs closer than this are one
WORST_MOST = 5
_WEIGHTS = {"Hips": 1.0, "Chest": 1.0, "Head": 1.0, "Neck1": 0.5}
for _side in ("Left", "Right"):
    for _part, _weight in (("Arm", 1.0), ("ForeArm", 1.0), ("Hand", 1.0), ("Leg", 1.0), ("Shin", 1.0),
                           ("Foot", 1.0), ("ToeBase", 0.5)):
        _WEIGHTS[_side + _part] = _weight


@dataclass
class Likeness:
    total: float  # 0 to 100
    error: np.ndarray  # (T,) percent of the actor's height, NaN where too little was seen
    coverage: float  # share of the main joint-frames that were seen
    worst: list[tuple[int, int]]  # clip frames that leave the video most, worst first, end exclusive


def _camera_space(motion: Motion, evidence: Evidence) -> np.ndarray:
    """Joints ``(T, J, 3)`` as the camera of each frame sees them."""
    if evidence.keypoints.shape[:2] != motion.rotations.shape[:2]:
        raise CameraFluxError("The motion does not belong to this video: its frames or joints differ.")
    offset = joint_positions(motion) - evidence.camera_positions[:, None, :]
    return np.einsum("tji,tkj->tki", evidence.camera_rotations, offset)


def _pixels(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    depth = np.where(points[..., 2:] > NEAR, points[..., 2:], np.nan)
    return (points / depth) @ intrinsics[:2].T


def project(motion: Motion, evidence: Evidence, intrinsics: np.ndarray) -> np.ndarray:
    """Where every joint appears ``(T, J, 2)`` in clip pixels; NaN for joints behind the camera."""
    return _pixels(_camera_space(motion, evidence), intrinsics)


def measure(motion: Motion, evidence: Evidence, intrinsics: np.ndarray, span=None) -> Likeness:
    """Measures the whole motion, or the frames ``span`` (end exclusive) of it."""
    names = [str(n) for n in motion.joint_names]
    weights = np.array([_WEIGHTS.get(n, 0.0) for n in names])
    main = np.flatnonzero(weights)
    if not main.size:
        raise CameraFluxError("Cannot compare this motion with the video: it has no joint named like Hips or Head.")
    points = _camera_space(motion, evidence)
    frames = len(points)
    start, end = span if span is not None else (0, frames)
    inside = np.zeros(frames, dtype=bool)
    inside[start:end] = True

    focal = (intrinsics[0, 0] + intrinsics[1, 1]) / 2
    body = np.ptp(motion.rest_positions[:, 1])
    height = focal * body / np.maximum(points[:, 0, 2], 0.5)  # pixels
    distance = np.linalg.norm(_pixels(points[:, main], intrinsics) - evidence.keypoints[:, main, :2], axis=2)
    # NaN: the joint is behind the camera although the picture shows it.
    percent = np.fmin(100 * distance / height[:, None], MOST_ERROR)

    confidence = evidence.keypoints[:, main, 2]
    seen = (confidence >= SEEN) & inside[:, None]
    weight = np.where(seen, confidence * weights[main], 0.0)
    scored = seen.sum(1) >= min(MIN_JOINTS, main.size)
    error = np.full(frames, np.nan)
    error[scored] = (percent * weight)[scored].sum(1) / weight[scored].sum(1)

    coverage = float(seen[inside].mean()) if inside.any() else 0.0
    total = float((100 / (1 + (error[scored] / HALF_ERROR) ** 2)).mean()) if scored.any() else 0.0
    return Likeness(total, error, coverage, _worst(error))


def _worst(error: np.ndarray) -> list[tuple[int, int]]:
    """Runs of bad frames, the one that is furthest off in sum first."""
    excess = np.nan_to_num(error - BAD_ERROR, nan=0.0)
    bad = excess > 0
    padded = np.pad(bad, WORST_GAP)
    joined = binary_closing(padded, structure=np.ones(WORST_GAP))[WORST_GAP:-WORST_GAP] | bad
    runs, count = label(joined)
    spans = []
    for run in range(1, count + 1):
        where = np.flatnonzero(runs == run)
        spans.append((float(np.maximum(excess[where], 0).sum()), int(where[0]), int(where[-1]) + 1))
    return [(a, b) for _, a, b in sorted(spans, key=lambda s: -s[0])[:WORST_MOST]]

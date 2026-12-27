"""What of the motion was seen, and where its feet stand."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label, minimum_filter1d

from camera_flux import quality
from camera_flux.types import Evidence, Motion

SEEN = 0.5  # keypoint confidence
RAMP = 8  # frames over which a correction fades out towards an unseen frame
BRIDGE_S = 0.5  # shorter gaps in what was seen take the correction of the frames around them
# a planted foot, as quality.py sees it, that also stays where it is in the picture
STILL_SPEED, STILL_S = 0.25, 0.1  # m/s, and half the time it is compared over


def _gate(on: np.ndarray) -> np.ndarray:
    """0 where ``on`` is False, rising smoothly to 1 over RAMP frames away from there."""
    if on.all():
        return np.ones(len(on))
    ramp = np.clip(distance_transform_edt(on) / RAMP, 0, 1)
    return ramp * ramp * (3 - 2 * ramp)


def _bridge(on: np.ndarray, shorter: int) -> np.ndarray:
    """``on`` with its gaps of fewer than ``shorter`` frames closed."""
    out = on.copy()
    if on.any():
        gaps, count = label(~on)
        for gap in range(1, count + 1):
            frames = gaps == gap
            if frames.sum() < shorter:
                out |= frames
    return out


def _foot_seen(motion: Motion, evidence: Evidence, side: str) -> np.ndarray:
    feet = [j for j, n in enumerate(motion.joint_names) if str(n) in (side + "Foot", side + "ToeBase")]
    seen = (evidence.keypoints[:, feet, 2] >= SEEN).any(1)
    return _bridge(seen, round(BRIDGE_S * motion.fps))


def _picture_speed(motion: Motion, positions: np.ndarray, evidence: Evidence, intrinsics: np.ndarray,
                   joint: int) -> np.ndarray:
    """(T,) how fast (m/s) the keypoint moves other than a still point would; inf where it was not seen."""
    frames = len(positions)
    reach = max(1, round(STILL_S * motion.fps))
    at = np.arange(frames)
    first, last = np.maximum(at - reach, 0), np.minimum(at + reach, frames - 1)
    keypoints = evidence.keypoints[:, joint]

    def still(camera):  # where the camera of the frames ``camera`` sees the points of the frames ``at``
        p = np.einsum("tji,tj->ti", evidence.camera_rotations[camera],
                      positions[:, joint] - evidence.camera_positions[camera])
        return p[:, :2] / np.maximum(p[:, 2:], 0.1) * [intrinsics[0, 0], intrinsics[1, 1]], p[:, 2]

    moved = keypoints[last, :2] - keypoints[first, :2] - (still(last)[0] - still(first)[0])
    depth = np.maximum(still(at)[1], 0.3)
    seconds = np.maximum(last - first, 1) / motion.fps
    speed = np.linalg.norm(moved, axis=1) * depth / intrinsics[0, 0] / seconds
    seen = (keypoints[first, 2] >= SEEN) & (keypoints[last, 2] >= SEEN)
    return np.where(seen, speed, np.inf)


def _contacts(motion: Motion, positions: np.ndarray, evidence: Evidence,
              intrinsics: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """(joint, frames) of each foot joint that rests on the floor in the frame and the one after."""
    names = [str(n) for n in motion.joint_names]
    floor = motion.rest_positions[:, 1].min()
    sides = []
    for side in ("Left", "Right"):
        feet = [names.index(side + part) for part in ("Foot", "ToeBase") if side + part in names]
        if feet:
            sole = (positions[:, feet, 1] - (motion.rest_positions[feet, 1] - floor)).min(1)
            sides.append((side, feet, sole))
    if not sides:
        return []
    low = np.min([sole for _, _, sole in sides], axis=0)
    support = minimum_filter1d(low, int(round(motion.fps)) | 1, mode="nearest")
    out = []
    for side, feet, sole in sides:
        smooth = gaussian_filter1d(positions[:, feet[-1]], 2.0, axis=0, mode="nearest")
        speed = np.linalg.norm(np.gradient(smooth, axis=0), axis=1) * motion.fps if len(smooth) > 1 else np.zeros(1)
        picture = np.min([_picture_speed(motion, positions, evidence, intrinsics, j) for j in feet], axis=0)
        down = ((support < 0.12) & (sole < support + quality.CONTACT_HEIGHT) & (speed < 0.6)
                & (picture < STILL_SPEED))
        down = _bridge(down, round(STILL_S * motion.fps)) & _foot_seen(motion, evidence, side)
        runs, count = label(down)
        for run in range(1, count + 1):
            frames = np.flatnonzero(runs == run)
            if len(frames) >= motion.fps / 6:
                out.extend((joint, frames) for joint in feet)
    return out

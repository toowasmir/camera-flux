"""What of the motion was seen, and where its feet stand."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label, minimum_filter1d

from camera_flux import quality
from camera_flux.types import Evidence, Motion, Scene

_FOOT_JOINTS = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
_HAND_JOINTS = ("LeftHand", "RightHand")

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


def _contact_gate(on: np.ndarray) -> np.ndarray:
    """1 everywhere ``on`` is True, fading smoothly to 0 over RAMP frames outside it."""
    if on.all():
        return np.ones(len(on))
    if not on.any():
        return np.zeros(len(on))
    outside = distance_transform_edt(~on)
    ramp = np.clip(1.0 - outside / RAMP, 0.0, 1.0)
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


@dataclass(frozen=True)
class _SceneTarget:
    """One joint held on a non-floor scene surface during a contiguous span."""

    joint: int
    frames: np.ndarray  # clip frames, contiguous and end exclusive
    target: np.ndarray  # (3,) world target for the joint
    normal: np.ndarray  # (3,) outward surface normal
    surface_kind: str
    side: str  # "Left" or "Right"
    hand: bool
    plane_only: bool = False  # constrain height along normal only, not distance to target point


def _side_of(joint: str) -> str:
    if joint.startswith("Left"):
        return "Left"
    if joint.startswith("Right"):
        return "Right"
    return ""


def _scene_targets(motion: Motion, scene: Scene | None) -> list[_SceneTarget]:
    """Non-floor ``SceneContact`` spans as joint targets in world metres."""
    if scene is None:
        return []
    names = [str(n) for n in motion.joint_names]
    index = {n: i for i, n in enumerate(names)}
    frames = len(motion.rotations)
    floor = float(motion.rest_positions[:, 1].min())
    out: list[_SceneTarget] = []
    for contact in scene.contacts:
        surface = scene.surface(contact.surface_id)
        if surface is None or surface.kind == "floor":
            continue
        if contact.joint not in ("LeftFoot", "RightFoot", "LeftHand", "RightHand"):
            continue
        start, end = max(0, int(contact.start)), min(frames, int(contact.end))
        if end <= start or contact.joint not in index:
            continue
        span = np.arange(start, end)
        point = np.asarray(contact.point, dtype=np.float64)
        normal = np.asarray(contact.normal, dtype=np.float64)
        joints = [(contact.joint, False)]
        # on an upward-facing surface the foot sole rests on the plane; the toe keeps its own
        # horizontal place and only follows the surface height, never the ankle's x/z point
        if normal[1] > 0.7 and contact.joint in ("LeftFoot", "RightFoot"):
            toe = contact.joint[:-4] + "ToeBase"
            if toe in index:
                joints.append((toe, True))
        for name, plane_only in joints:
            j = index[name]
            target = point.copy()
            if normal[1] > 0.7 and name in _FOOT_JOINTS:
                target = target + np.array([0.0, float(motion.rest_positions[j, 1] - floor), 0.0])
            out.append(_SceneTarget(j, span, target, normal, surface.kind,
                                    _side_of(contact.joint), contact.joint in _HAND_JOINTS, plane_only))
    return out


def _blocked_feet(motion: Motion, scene: Scene | None, frames: int) -> dict[str, np.ndarray] | None:
    """Frames in which each foot has an active non-floor contact, so it must not be pulled to the floor."""
    if scene is None:
        return None
    blocked = {"Left": np.zeros(frames, dtype=bool), "Right": np.zeros(frames, dtype=bool)}
    for contact in scene.contacts:
        surface = scene.surface(contact.surface_id)
        if surface is None or surface.kind == "floor":
            continue
        if contact.joint not in ("LeftFoot", "RightFoot"):
            continue
        start, end = max(0, int(contact.start)), min(frames, int(contact.end))
        if end > start:
            blocked[_side_of(contact.joint)][start:end] = True
    return blocked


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

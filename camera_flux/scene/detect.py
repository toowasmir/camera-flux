"""Detect scene surfaces and real hand/foot contacts from a motion.

The detector is deliberately conservative: precision comes before recall. A motion on a flat
floor with swinging arms must produce only the ``"floor"`` surface and floor contacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d, label

from camera_flux.types import Evidence, Motion, Scene, SceneContact, Surface, joint_positions

if TYPE_CHECKING:
    from camera_flux.fill import Contact

JOINTS: tuple[str, ...] = ("LeftHand", "RightHand", "LeftFoot", "RightFoot")
HANDS: tuple[str, ...] = ("LeftHand", "RightHand")
FEET: tuple[str, ...] = ("LeftFoot", "RightFoot")

SEEN = 0.5  # keypoint confidence
STILL_S = 0.1  # half window of the picture-speed comparison (same as refine/_feet.py)
PICTURE_SPEED = 0.35  # m/s, camera-compensated 2D motion
WORLD_SPEED_FOOT = 0.35  # m/s
WORLD_SPEED_HAND = 0.18  # m/s
BRIDGE_S = 0.10  # bridge brief glitches up to 0.1 s
MIN_CONTACT_S = 0.12  # minimum contact duration (feet and hands)
HAND_MIN_CONTACT_S = 0.24  # non-floor auto hand contacts must stay still longer
HAND_MAX_SPREAD = 0.045  # m, 80th-percentile distance from median for a planted hand
HAND_BODY_MOVE = 0.12  # m, hips must move relative to a planted hand (or vault/occlusion)
FLOOR_HEIGHT = 0.14  # sole height at or below which a foot is on the floor

STEP_HEIGHT_TOL = 0.15  # |dy| when clustering elevated foot contacts
STEP_NEAR_HORIZONTAL = 1.2  # m
STEP_OTHER_FOOT_TOL = 0.20  # other foot must be at a comparable height for a real step
WALL_PUSH_MIN_HEIGHT = 0.25  # elevated foot must be above this for a wall push-off
WALL_BRIEF_S = 0.60
FENCE_MIN_Y, FENCE_MAX_Y = 0.50, 1.40
FENCE_HEIGHT_TOL = 0.18
FENCE_NEAR_HORIZONTAL = 1.5
PROP_MIN_Y, PROP_MAX_Y = 0.35, 1.35
WALL_HIGH_HAND = 1.35


def _bridge(on: np.ndarray, shorter: int) -> np.ndarray:
    """``on`` with its strictly interior gaps of fewer than ``shorter`` frames closed."""
    out = on.copy()
    if on.any():
        gaps, count = label(~on)
        last = len(on) - 1
        for gap in range(1, count + 1):
            frames = np.flatnonzero(gaps == gap)
            if frames.size == 0 or frames[0] == 0 or frames[-1] == last:
                continue  # never extend a contact onto leading/trailing boundary frames
            if frames.size < shorter:
                out[frames] = True
    return out


def _picture_speed(motion: Motion, positions: np.ndarray, evidence: Evidence, intrinsics: np.ndarray,
                   joint: int) -> np.ndarray:
    """(T,) how fast (m/s) the keypoint moves other than a still point would; inf where not seen.

    Same math as ``camera_flux/refine/_feet.py:_picture_speed``.
    """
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


def _smooth_speed(points: np.ndarray, fps: float) -> np.ndarray:
    """(T,) world speed in m/s after gentle smoothing so a 1-frame noise spike does not break a contact."""
    if len(points) < 2:
        return np.zeros(len(points), dtype=np.float64)
    sigma = max(1.0, fps * 0.03)
    smooth = gaussian_filter1d(points, sigma=sigma, axis=0, mode="nearest")
    return np.linalg.norm(np.gradient(smooth, axis=0), axis=1) * fps


def _anchor(positions: np.ndarray, joint: int, start: int, end: int) -> np.ndarray:
    """Robust mean position over ``[start, end)`` (ignores single-frame outliers)."""
    pts = positions[start:end, joint]
    median = np.median(pts, axis=0)
    dist = np.linalg.norm(pts - median, axis=1)
    near = dist <= max(2.0 * float(np.median(dist)), 0.02)
    if not near.any():
        near = np.ones(len(pts), dtype=bool)
    return pts[near].mean(axis=0)


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        if fallback is not None:
            return np.asarray(fallback, dtype=np.float64)
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _sole_series(motion: Motion, positions: np.ndarray, names: list[str], side: str) -> np.ndarray | None:
    """Sole height (T,) of one foot, or None when the foot joints are missing."""
    floor_rest = float(motion.rest_positions[:, 1].min())
    idxs = [i for i, n in enumerate(names) if n in (side + "Foot", side + "ToeBase", side + "ToeEnd")]
    if not idxs:
        return None
    heights = positions[:, idxs, 1] - (motion.rest_positions[idxs, 1] - floor_rest)[None, :]
    return heights.min(axis=1)


def _leg_indices(names: list[str]) -> list[int]:
    parts = ("Leg", "Shin", "Foot", "ToeBase", "ToeEnd")
    return [i for i, n in enumerate(names) if any(n == side + p for side in ("Left", "Right") for p in parts)]


def _evidence_usable(evidence: Evidence | None, frames: int, joints: int) -> bool:
    """True when ``evidence`` has the right shapes and contains only finite numbers."""
    if evidence is None:
        return False
    try:
        keypoints = np.asarray(evidence.keypoints, dtype=np.float64)
        rotations = np.asarray(evidence.camera_rotations, dtype=np.float64)
        positions = np.asarray(evidence.camera_positions, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return (
        keypoints.ndim == 3
        and keypoints.shape[0] == frames
        and keypoints.shape[1] >= joints
        and rotations.shape == (frames, 3, 3)
        and positions.shape == (frames, 3)
        and bool(np.isfinite(keypoints).all())
        and bool(np.isfinite(rotations).all())
        and bool(np.isfinite(positions).all())
    )


def _spread80(points: np.ndarray) -> float:
    """80th-percentile distance from the median position (metres)."""
    if len(points) == 0:
        return 0.0
    median = np.median(points, axis=0)
    return float(np.percentile(np.linalg.norm(points - median, axis=1), 80))


@dataclass
class _Candidate:
    joint: str
    start: int
    end: int
    source: str


@dataclass
class _Classified:
    joint: str
    start: int
    end: int
    source: str
    category: str  # floor, step, wall, fence, prop
    point: np.ndarray  # world contact point (sole point for feet, joint point for hands)
    normal: np.ndarray
    y: float
    travel: np.ndarray | None = None


def _ingest_ai(candidates: list[_Candidate], ai_contacts: Sequence[Contact], names: list[str],
               frames: int) -> None:
    for contact in ai_contacts:
        joint = getattr(contact, "joint", None)
        if not isinstance(joint, str) or joint not in JOINTS or joint not in names:
            continue
        raw_start, raw_end = getattr(contact, "start", None), getattr(contact, "end", None)
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            continue
        try:
            start, end = int(raw_start), int(raw_end)
        except (TypeError, ValueError):
            continue
        if isinstance(raw_start, float) and not raw_start.is_integer():
            continue
        if isinstance(raw_end, float) and not raw_end.is_integer():
            continue
        if start < 0 or end > frames or start >= end:
            continue
        span = end - start
        overlapping = []
        for i, cand in enumerate(candidates):
            if cand.joint != joint:
                continue
            overlap = max(0, min(end, cand.end) - max(start, cand.start))
            if overlap > 0.5 * min(span, cand.end - cand.start):
                overlapping.append(i)
        if overlapping:
            start = min([start] + [candidates[i].start for i in overlapping])
            end = max([end] + [candidates[i].end for i in overlapping])
            for i in sorted(overlapping, reverse=True):
                del candidates[i]
        candidates.append(_Candidate(joint, start, end, "ai"))


def _velocity_reverses(velocity_xz: np.ndarray, start: int, end: int, fps: float) -> bool:
    look = max(2, int(round(0.25 * fps)))
    frames = len(velocity_xz)
    before = velocity_xz[max(0, start - look):start]
    after = velocity_xz[end:min(frames, end + look)]
    if len(before) == 0 or len(after) == 0:
        return False
    vb = before.mean(axis=0)
    va = after.mean(axis=0)
    if np.linalg.norm(vb) < 0.08 or np.linalg.norm(va) < 0.08:
        return False
    return float(vb @ va) < -0.05


def _side_offset(hips_xz: np.ndarray, point_xz: np.ndarray, start: int, end: int):
    """Horizontal offset from contact point toward hips, and whether hips stay on that side."""
    offsets = hips_xz[start:end] - point_xz[None, :]
    med = np.median(offsets, axis=0)
    dist = float(np.linalg.norm(med))
    if dist < 1e-6:
        return None, False, 0.0
    normal_xz = med / dist
    dots = offsets @ normal_xz
    consistent = bool(np.mean(dots > 0.02) >= 0.8)
    normal = np.array([normal_xz[0], 0.0, normal_xz[1]], dtype=np.float64)
    return normal, consistent, dist


def _vault_crossing(hips_xz: np.ndarray, hand_xz: np.ndarray, start: int, end: int,
                    fps: float) -> tuple[bool, np.ndarray | None]:
    frames = len(hips_xz)
    pad = int(round(1.5 * fps))
    w0, w1 = max(0, start - pad), min(frames, end + pad)
    if w1 - w0 < 2:
        return False, None
    segment = hips_xz[w0:w1]
    displacement = segment[-1] - segment[0]
    distance = float(np.linalg.norm(displacement))
    if distance < 0.25:
        return False, None
    direction = displacement / distance
    signed = (segment - hand_xz[None, :]) @ direction
    crossed = bool(signed.min() < -0.05 and signed.max() > 0.05)
    return crossed, direction


def _legs_occluded(evidence: Evidence | None, names: list[str], start: int, end: int,
                   fps: float) -> bool:
    if evidence is None:
        return False
    try:
        keypoints = np.asarray(evidence.keypoints, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    if keypoints.ndim != 3 or keypoints.shape[1] < len(names):
        return False
    legs = _leg_indices(names)
    if not legs:
        return False
    frames = len(keypoints)
    pad = int(round(0.25 * fps))
    a, b = max(0, start - pad), min(frames, end + pad)
    if a >= b:
        return False
    window = keypoints[a:b]
    if not bool(np.isfinite(window).all()):
        return False
    confidence = window[..., 2]
    # All-zero or otherwise unseen evidence is not evidence of occlusion.
    if float(np.max(confidence)) < SEEN:
        return False
    return bool(float(np.mean(confidence[:, legs])) < SEEN)


def _cluster(items: list[_Classified], same) -> list[list[_Classified]]:
    """Greedy clustering where ``same(a, b)`` decides whether two items belong together."""
    clusters: list[list[_Classified]] = []
    for item in items:
        placed = False
        for cluster in clusters:
            if any(same(item, other) for other in cluster):
                cluster.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])
    return clusters


def _rotation_yz(normal: np.ndarray) -> np.ndarray:
    """Right-handed rotation with local +Y = world +Y and local +Z = horizontal ``normal``."""
    y = np.array([0.0, 1.0, 0.0])
    z = _unit(np.array([normal[0], 0.0, normal[2]]), fallback=np.array([1.0, 0.0, 0.0]))
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _rotation_xy(axis_x: np.ndarray) -> np.ndarray:
    """Right-handed rotation with local +X = horizontal ``axis_x`` and local +Y = world +Y."""
    y = np.array([0.0, 1.0, 0.0])
    x = _unit(np.array([axis_x[0], 0.0, axis_x[2]]), fallback=np.array([1.0, 0.0, 0.0]))
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def detect_scene(motion: Motion, evidence: Evidence | None = None, intrinsics: np.ndarray | None = None, *,
                 ai_contacts: Sequence[Contact] = ()) -> Scene:
    """Detect scene surfaces and real hand/foot contacts from ``motion``."""
    frames = len(motion.rotations)
    if frames == 0:
        return Scene(
            surfaces=[Surface(
                id="floor", kind="floor", center=np.array([0.0, -0.025, 0.0]),
                normal=np.array([0.0, 1.0, 0.0]), size=np.array([4.0, 0.05, 4.0]),
                rotation=np.eye(3), confidence=1.0)],
            contacts=[],
        )
    positions = joint_positions(motion)
    fps = float(motion.fps)
    names = [str(n) for n in motion.joint_names]
    hips_idx = names.index("Hips") if "Hips" in names else 0
    hips = positions[:, hips_idx]
    hips_xz = hips[:, [0, 2]]
    hips_y = hips[:, 1]

    # --- floor surface always exists ---
    all_x = positions[..., 0]
    all_z = positions[..., 2]
    margin = 2.0
    width = max(4.0, float(all_x.max() - all_x.min()) + 2.0 * margin)
    depth = max(4.0, float(all_z.max() - all_z.min()) + 2.0 * margin)
    floor_surface = Surface(
        id="floor",
        kind="floor",
        center=np.array([(float(all_x.max()) + float(all_x.min())) / 2.0, -0.025,
                         (float(all_z.max()) + float(all_z.min())) / 2.0]),
        normal=np.array([0.0, 1.0, 0.0]),
        size=np.array([width, 0.05, depth]),
        rotation=np.eye(3),
        confidence=1.0,
    )

    min_frames = max(3, int(round(fps * MIN_CONTACT_S)))
    hand_min_frames = max(6, int(round(fps * HAND_MIN_CONTACT_S)))
    bridge_gap = max(2, int(round(fps * BRIDGE_S)) + 1)

    evidence_ok = _evidence_usable(evidence, frames, len(names))
    use_picture = False
    if evidence_ok and intrinsics is not None:
        try:
            k = np.asarray(intrinsics, dtype=np.float64)
            use_picture = (k.shape == (3, 3) and np.isfinite(k).all() and abs(k[0, 0]) > 1e-6
                           and abs(k[1, 1]) > 1e-6)
        except (TypeError, ValueError):
            use_picture = False
    k = np.asarray(intrinsics, dtype=np.float64) if use_picture else None

    # --- auto contacts for feet and hands ---
    candidates: list[_Candidate] = []
    feet_idxs = {side: [i for i, n in enumerate(names) if n in (side + "Foot", side + "ToeBase", side + "ToeEnd")]
                 for side in ("Left", "Right")}
    for side in ("Left", "Right"):
        joint_name = side + "Foot"
        if joint_name not in names or not feet_idxs[side]:
            continue
        joint = names.index(joint_name)
        speed = _smooth_speed(positions[:, joint], fps)
        still = speed < WORLD_SPEED_FOOT
        if use_picture:
            rel = feet_idxs[side]
            seen = (evidence.keypoints[:, rel, 2] >= SEEN).any(axis=1)
            picture = np.min([_picture_speed(motion, positions, evidence, k, j) for j in rel], axis=0)
            still &= (picture < PICTURE_SPEED) & seen
        still = _bridge(still, bridge_gap)
        runs, count = label(still)
        for run in range(1, count + 1):
            idx = np.flatnonzero(runs == run)
            if len(idx) >= min_frames:
                candidates.append(_Candidate(joint_name, int(idx[0]), int(idx[-1]) + 1, "auto"))

    for joint_name in HANDS:
        if joint_name not in names:
            continue
        joint = names.index(joint_name)
        speed = _smooth_speed(positions[:, joint], fps)
        still = speed < WORLD_SPEED_HAND
        if use_picture:
            seen = evidence.keypoints[:, joint, 2] >= SEEN
            picture = _picture_speed(motion, positions, evidence, k, joint)
            still &= (picture < PICTURE_SPEED) & seen
        still = _bridge(still, bridge_gap)
        runs, count = label(still)
        for run in range(1, count + 1):
            idx = np.flatnonzero(runs == run)
            if len(idx) >= min_frames:
                candidates.append(_Candidate(joint_name, int(idx[0]), int(idx[-1]) + 1, "auto"))

    _ingest_ai(candidates, ai_contacts, names, frames)

    # --- motion derivatives used for classification ---
    if frames >= 2:
        sigma = max(1.0, fps * 0.03)
        smooth_hips = gaussian_filter1d(hips, sigma=sigma, axis=0, mode="nearest")
        hips_velocity_xz = (np.gradient(smooth_hips, axis=0) * fps)[:, [0, 2]]
    else:
        hips_velocity_xz = np.zeros((frames, 2), dtype=np.float64)
    evidence_arg = evidence if evidence_ok else None
    sole_by_side = {side: _sole_series(motion, positions, names, side) for side in ("Left", "Right")}
    feet_present = [s for s in sole_by_side.values() if s is not None]
    shoulder_idx: dict[str, int] = {}
    for side in ("Left", "Right"):
        for name in (side + "Arm", side + "Shoulder"):
            if name in names:
                shoulder_idx[side] = names.index(name)
                break

    def min_sole_in(start: int, end: int) -> float:
        if not feet_present:
            return np.inf
        return float(min(float(np.min(s[start:end])) for s in feet_present))

    classified: list[_Classified] = []
    for cand in candidates:
        joint = cand.joint
        start, end = cand.start, cand.end
        if joint not in names or start >= end:
            continue
        joint_idx = names.index(joint)
        anchor = _anchor(positions, joint_idx, start, end)
        explicit = cand.source == "ai"
        duration = (end - start) / fps

        if joint in FEET:
            side = "Left" if joint.startswith("Left") else "Right"
            sole = sole_by_side[side]
            if sole is None:
                continue
            sole_y = float(np.median(sole[start:end]))
            point_xz = anchor[[0, 2]]
            if sole_y <= FLOOR_HEIGHT:
                classified.append(_Classified(
                    joint, start, end, cand.source, "floor",
                    np.array([anchor[0], 0.0, anchor[2]]), np.array([0.0, 1.0, 0.0]), 0.0))
                continue
            # elevated foot contact
            hips_med = float(np.median(hips_y[start:end]))
            supported = bool(hips_med - sole_y >= 0.35)
            rest_hips_y = float(motion.rest_positions[hips_idx, 1])
            body_raised = bool(hips_med - rest_hips_y >= max(sole_y - 0.35, 0.20))
            other_side = "Right" if side == "Left" else "Left"
            other_sole = sole_by_side[other_side]
            if other_sole is not None:
                other_y = float(np.median(other_sole[start:end]))
                other_near = other_y >= sole_y - STEP_OTHER_FOOT_TOL
            else:
                other_near = True
            support_ok = other_near or body_raised
            sustained = duration >= 0.35
            normal, consistent, offset = _side_offset(hips_xz, point_xz, start, end)
            reversal = _velocity_reverses(hips_velocity_xz, start, end, fps)
            wall_like = (sole_y > WALL_PUSH_MIN_HEIGHT and duration < WALL_BRIEF_S
                         and offset >= 0.20 and (consistent or reversal))
            # A short supported landing on a raised surface (both feet at a similar
            # height, no push-off reversal) is a step, not a vertical wall push.
            bank_landing = bool(wall_like and supported and other_near and duration >= 0.15 and not reversal)
            if wall_like and not ((sustained and support_ok and supported) or bank_landing):
                category = "wall"
            elif explicit or ((sustained or duration >= 0.20) and supported and support_ok):
                category = "step"
            elif bank_landing:
                category = "step"
            else:
                continue  # transient airborne foot (e.g. jump apex)
            if category == "step":
                normal_out = np.array([0.0, 1.0, 0.0])
            else:
                if normal is None:
                    raw = np.median(hips_xz[start:end] - point_xz[None, :], axis=0)
                    normal = _unit(np.array([raw[0], 0.0, raw[1]]), fallback=np.array([1.0, 0.0, 0.0]))
                normal_out = normal
            classified.append(_Classified(
                joint, start, end, cand.source, category,
                np.array([anchor[0], sole_y, anchor[2]]), normal_out, sole_y))
            continue

        # hands
        hand_xz = anchor[[0, 2]]
        hand_y = float(anchor[1])
        grounded = min_sole_in(start, end) <= FLOOR_HEIGHT
        if not explicit and not grounded and duration < 0.25:
            continue  # transient hand stillness in the air (e.g. jump apex)
        duration_frames = end - start
        spread = _spread80(positions[start:end, joint_idx])
        offsets = hips_xz[start:end] - hand_xz[None, :]
        body_move = float(np.max(np.linalg.norm(offsets - offsets[0], axis=1))) if len(offsets) > 1 else 0.0
        crossing, travel = _vault_crossing(hips_xz, hand_xz, start, end, fps)
        occluded = _legs_occluded(evidence_arg, names, start, end, fps)
        geometry_ok = explicit or (duration_frames >= hand_min_frames and spread <= HAND_MAX_SPREAD)
        body_ok = explicit or (body_move >= HAND_BODY_MOVE or crossing or occluded)
        if FENCE_MIN_Y <= hand_y <= FENCE_MAX_Y and (crossing or occluded):
            if not explicit:
                if not (geometry_ok and body_ok):
                    continue
                if occluded and not crossing:
                    hips_med_xz = np.median(hips_xz[start:end], axis=0)
                    horizontal = float(np.hypot(hand_xz[0] - hips_med_xz[0], hand_xz[1] - hips_med_xz[1]))
                    if horizontal < 0.28:
                        continue  # hand hanging near the body, not planted on a rail
            classified.append(_Classified(
                joint, start, end, cand.source, "fence",
                np.array([anchor[0], hand_y, anchor[2]]), np.array([0.0, 1.0, 0.0]), hand_y,
                travel=travel))
            continue
        if hand_y > WALL_HIGH_HAND:
            if not explicit:
                if not (geometry_ok and body_ok):
                    continue
                side = "Left" if joint.startswith("Left") else "Right"
                if side in shoulder_idx:
                    shoulder = np.median(positions[start:end, shoulder_idx[side]], axis=0)
                    horizontal = float(np.hypot(hand_xz[0] - shoulder[0], hand_xz[1] - shoulder[2]))
                    if hand_y < float(shoulder[1]) - 0.20 and horizontal < 0.45:
                        continue  # relaxed hand hanging at the side (e.g. standing on a ledge)
            normal, _, _ = _side_offset(hips_xz, hand_xz, start, end)
            if normal is None:
                raw = np.median(hips_xz[start:end] - hand_xz[None, :], axis=0)
                normal = _unit(np.array([raw[0], 0.0, raw[1]]), fallback=np.array([1.0, 0.0, 0.0]))
            classified.append(_Classified(
                joint, start, end, cand.source, "wall",
                anchor.copy(), normal, hand_y))
            continue
        normal, consistent, offset = _side_offset(hips_xz, hand_xz, start, end)
        reversal = _velocity_reverses(hips_velocity_xz, start, end, fps)
        if end - start >= 2:
            drift = float(np.linalg.norm(hips_xz[end - 1] - hips_xz[start]))
        else:
            drift = 0.0
        if (hand_y >= 1.0 and offset >= 0.25 and consistent and (reversal or drift >= 0.08)
                and (explicit or (geometry_ok and body_ok))):
            classified.append(_Classified(
                joint, start, end, cand.source, "wall",
                anchor.copy(), normal, hand_y))
            continue
        if PROP_MIN_Y <= hand_y <= PROP_MAX_Y:
            if not explicit:
                if not (geometry_ok and body_ok):
                    continue
                hips_med_xz = np.median(hips_xz[start:end], axis=0)
                horizontal = float(np.hypot(hand_xz[0] - hips_med_xz[0], hand_xz[1] - hips_med_xz[1]))
                if horizontal < 0.28:
                    continue  # hand resting near the body, not on a prop
            classified.append(_Classified(
                joint, start, end, cand.source, "prop",
                anchor.copy(), np.array([0.0, 1.0, 0.0]), hand_y))
            continue
        if hand_y <= FLOOR_HEIGHT:
            classified.append(_Classified(
                joint, start, end, cand.source, "floor",
                np.array([anchor[0], 0.0, anchor[2]]), np.array([0.0, 1.0, 0.0]), 0.0))

    # --- build surfaces and contacts ---
    surfaces: list[Surface] = [floor_surface]
    contacts: list[SceneContact] = []

    def add_contact(c: _Classified, surface_id: str, point: np.ndarray, normal: np.ndarray) -> None:
        contacts.append(SceneContact(
            joint=c.joint, start=c.start, end=c.end, surface_id=surface_id,
            point=np.asarray(point, dtype=np.float64), normal=np.asarray(normal, dtype=np.float64),
            source=c.source))

    # floor contacts
    for c in classified:
        if c.category == "floor":
            add_contact(c, "floor", np.array([c.point[0], 0.0, c.point[2]]), np.array([0.0, 1.0, 0.0]))

    # step clusters
    step_items = [c for c in classified if c.category == "step"]
    step_clusters = _cluster(
        step_items,
        lambda a, b: abs(a.y - b.y) <= STEP_HEIGHT_TOL
        and float(np.hypot(a.point[0] - b.point[0], a.point[2] - b.point[2])) <= STEP_NEAR_HORIZONTAL)
    for number, cluster in enumerate(step_clusters, start=1):
        top_y = float(np.median([c.y for c in cluster]))
        xs = [float(c.point[0]) for c in cluster]
        zs = [float(c.point[2]) for c in cluster]
        size_x = max(1.0, max(xs) - min(xs) + 1.0)
        size_z = max(1.0, max(zs) - min(zs) + 1.0)
        surface = Surface(
            id=f"step_{number}", kind="step",
            center=np.array([(max(xs) + min(xs)) / 2.0, top_y / 2.0, (max(zs) + min(zs)) / 2.0]),
            normal=np.array([0.0, 1.0, 0.0]),
            size=np.array([size_x, max(top_y, 0.05), size_z]),
            rotation=np.eye(3),
            confidence=0.9,
        )
        surfaces.append(surface)
        for c in cluster:
            add_contact(c, surface.id, np.array([c.point[0], top_y, c.point[2]]), np.array([0.0, 1.0, 0.0]))

    # wall clusters
    wall_items = [c for c in classified if c.category == "wall"]
    wall_clusters = _cluster(
        wall_items,
        lambda a, b: float(a.normal @ b.normal) >= 0.7
        and float(np.hypot(a.point[0] - b.point[0], a.point[2] - b.point[2])) <= 1.5)
    for number, cluster in enumerate(wall_clusters, start=1):
        normal_sum = np.sum([c.normal for c in cluster], axis=0)
        normal = _unit(np.array([normal_sum[0], 0.0, normal_sum[2]]), fallback=np.array([1.0, 0.0, 0.0]))
        rotation = _rotation_yz(normal)
        tangent = rotation[:, 0]
        max_y = max(c.y for c in cluster)
        height = max(float(max_y) + 0.6, 2.0)
        depth = 0.12
        plane_d = float(np.mean([c.point @ normal for c in cluster]))
        tangent_vals = [float(c.point @ tangent) for c in cluster]
        tangent_center = float(np.mean(tangent_vals))
        width = max(2.0, max(tangent_vals) - min(tangent_vals) + 1.0)
        center = tangent_center * tangent + (plane_d - depth / 2.0) * normal
        center[1] = height / 2.0
        surface = Surface(
            id=f"wall_{number}", kind="wall", center=center, normal=normal,
            size=np.array([width, height, depth]), rotation=rotation, confidence=0.85)
        surfaces.append(surface)
        for c in cluster:
            add_contact(c, surface.id, c.point, normal)

    # fence clusters
    fence_items = [c for c in classified if c.category == "fence"]
    fence_clusters = _cluster(
        fence_items,
        lambda a, b: abs(a.y - b.y) <= FENCE_HEIGHT_TOL
        and float(np.hypot(a.point[0] - b.point[0], a.point[2] - b.point[2])) <= FENCE_NEAR_HORIZONTAL)
    for number, cluster in enumerate(fence_clusters, start=1):
        top_y = float(np.median([c.y for c in cluster]))
        axis = None
        joints_present = {c.joint for c in cluster}
        if "LeftHand" in joints_present and "RightHand" in joints_present:
            left = [c.point for c in cluster if c.joint == "LeftHand"]
            right = [c.point for c in cluster if c.joint == "RightHand"]
            vec = np.mean(right, axis=0) - np.mean(left, axis=0)
            vec = np.array([vec[0], 0.0, vec[2]])
            if float(np.linalg.norm(vec)) >= 0.10:
                axis = _unit(vec)
        if axis is None:
            travels = [c.travel for c in cluster if c.travel is not None and np.linalg.norm(c.travel) >= 0.2]
            if travels:
                t = _unit(np.mean(travels, axis=0))
                axis = np.array([-t[1], 0.0, t[0]])
        if axis is None:
            axis = np.array([1.0, 0.0, 0.0])
        rotation = _rotation_xy(axis)
        local_x = rotation[:, 0]
        xs = [float(c.point[0]) for c in cluster]
        zs = [float(c.point[2]) for c in cluster]
        center_x = float(np.mean(xs))
        center_z = float(np.mean(zs))
        along = [c.point[0] * local_x[0] + c.point[2] * local_x[2] for c in cluster]
        width = max(1.8, max(along) - min(along) + 0.8)
        surface = Surface(
            id=f"fence_{number}", kind="fence",
            center=np.array([center_x, top_y / 2.0, center_z]),
            normal=np.array([0.0, 1.0, 0.0]),
            size=np.array([width, max(top_y, 0.05), 0.12]),
            rotation=rotation,
            confidence=0.85,
        )
        surfaces.append(surface)
        for c in cluster:
            add_contact(c, surface.id, np.array([c.point[0], top_y, c.point[2]]),
                        np.array([0.0, 1.0, 0.0]))

    # prop surfaces: only genuinely world-stationary resting hands (fixed-point contacts)
    prop_number = 0
    resting_items = [c for c in classified if c.category == "prop"]
    resting_clusters = _cluster(
        resting_items,
        lambda a, b: abs(a.y - b.y) <= 0.15
        and float(np.hypot(a.point[0] - b.point[0], a.point[2] - b.point[2])) <= 1.2)
    for cluster in resting_clusters:
        prop_number += 1
        top_y = float(np.median([c.y for c in cluster]))
        xs = [float(c.point[0]) for c in cluster]
        zs = [float(c.point[2]) for c in cluster]
        width = max(0.4, max(xs) - min(xs) + 0.6)
        depth = max(0.4, max(zs) - min(zs) + 0.6)
        surface = Surface(
            id=f"prop_{prop_number}", kind="prop",
            center=np.array([(max(xs) + min(xs)) / 2.0, top_y / 2.0, (max(zs) + min(zs)) / 2.0]),
            normal=np.array([0.0, 1.0, 0.0]),
            size=np.array([width, max(top_y, 0.05), depth]),
            rotation=np.eye(3),
            confidence=0.8,
        )
        surfaces.append(surface)
        for c in cluster:
            add_contact(c, surface.id, np.array([c.point[0], top_y, c.point[2]]),
                        np.array([0.0, 1.0, 0.0]))

    contacts.sort(key=lambda c: (c.start, c.end, c.joint, c.surface_id))
    return Scene(surfaces=surfaces, contacts=contacts)


def scene_contact_error(motion: Motion, scene: Scene) -> dict[str, float]:
    """Honest contact diagnostics in centimetres across ``scene.contacts``."""
    positions = joint_positions(motion)
    names = [str(n) for n in motion.joint_names]
    frames = len(positions)
    floor_rest = float(motion.rest_positions[:, 1].min())

    all_gaps: list[float] = []
    all_slides: list[float] = []
    non_floor_gaps: list[float] = []
    non_floor_slides: list[float] = []
    non_floor_count = 0

    for contact in scene.contacts:
        surface = scene.surface(contact.surface_id)
        if surface is None or contact.joint not in names:
            continue
        joint = names.index(contact.joint)
        start, end = max(0, int(contact.start)), min(frames, int(contact.end))
        if start >= end:
            continue
        normal = _unit(np.asarray(surface.normal, dtype=np.float64))
        if surface.kind in ("floor", "step") and contact.joint in FEET:
            sole = positions[start:end, joint, 1] - (motion.rest_positions[joint, 1] - floor_rest)
            top = 0.0 if surface.kind == "floor" else float(surface.center[1] + surface.size[1] / 2.0)
            gaps = np.abs(sole - top) * 100.0
            pts = positions[start:end, joint].copy()
            pts[:, 1] = sole
        else:
            pts = positions[start:end, joint]
            gaps = np.abs((pts - contact.point) @ normal) * 100.0
        if len(pts) >= 2:
            relative = pts - contact.point
            tangent = relative - np.outer(relative @ normal, normal)
            speeds = np.linalg.norm(np.diff(tangent, axis=0), axis=1) * motion.fps * 100.0
            slide = float(speeds.mean())
        else:
            slide = 0.0
        all_gaps.extend(float(g) for g in gaps)
        all_slides.append(slide)
        if surface.kind != "floor":
            non_floor_count += 1
            non_floor_gaps.extend(float(g) for g in gaps)
            non_floor_slides.append(slide)

    def mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    def maximum(values: list[float]) -> float:
        return float(np.max(values)) if values else 0.0

    return {
        "all_gap_mean_cm": mean(all_gaps),
        "all_gap_max_cm": maximum(all_gaps),
        "all_slide_mean_cm_s": mean(all_slides),
        "non_floor_gap_mean_cm": mean(non_floor_gaps),
        "non_floor_gap_max_cm": maximum(non_floor_gaps),
        "non_floor_slide_mean_cm_s": mean(non_floor_slides),
        "non_floor_contact_count": float(non_floor_count),
    }

"""Edits of a finished motion. A closed list, computed on the CPU, without any randomness.

Frame numbers are clip frames of the motion that goes in; ``end`` is exclusive.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

from camera_flux.leg_ik import solve_leg
from camera_flux.types import CameraFluxError, Motion, joint_positions

SPEED_RANGE = (0.25, 4.0)
JUMP_RANGE = (0.5, 1.5)
AMOUNT_RANGE = (0.0, 1.0)
ENERGY_RANGE = (0.5, 1.5)
STYLE_RANGE = (-0.4, 0.4)
INPLACE_AXES = ("xz", "z", "xyz")


@dataclass(frozen=True)
class Trim:
    start: int
    end: int


@dataclass(frozen=True)
class Speed:
    factor: float  # 2 = twice as fast
    start: int | None = None  # None with end None: the whole motion
    end: int | None = None


@dataclass(frozen=True)
class Mirror:
    pass


@dataclass(frozen=True)
class JumpHeight:
    factor: float


@dataclass(frozen=True)
class SoftLanding:
    amount: float


@dataclass(frozen=True)
class Loop:
    blend_frames: int | None = None  # None: auto (~0.25 s, clamped to the clip)


@dataclass(frozen=True)
class InPlace:
    axes: Literal["xz", "z", "xyz"] = "xz"


@dataclass(frozen=True)
class Style:
    energy: float = 1.0
    lean: float = 0.0
    arm_spread: float = 0.0
    head_pitch: float = 0.0


@dataclass(frozen=True)
class Smooth:
    amount: float = 0.5  # [0.0, 1.0]; 0.0 is an exact no-op
    preserve_contacts: bool = True  # keep grounded soles planted and never sink below y = 0


Edit = Trim | Speed | Mirror | JumpHeight | SoftLanding | Loop | InPlace | Style | Smooth


@dataclass(frozen=True)
class Flight:
    """A time without any foot on the floor. ``takeoff``/``landing`` are the grounded frames around it."""

    takeoff: int | None  # None: already in the air in the first frame
    landing: int | None  # None: still in the air in the last frame


def _orthonormalize(rotations: np.ndarray) -> np.ndarray:
    """Project 3x3 matrices onto exact SO(3) (det = +1)."""
    u, _, vt = np.linalg.svd(rotations)
    out = u @ vt
    neg = np.linalg.det(out) < 0.0
    if np.any(neg):
        u = u.copy()
        u[neg, :, -1] *= -1.0
        out = u @ vt
    return out


def _index(motion: Motion, name: str) -> int:
    found = np.flatnonzero(motion.joint_names == name)
    if not len(found):
        raise CameraFluxError(f"This motion has no joint called {name}, so it cannot be edited.")
    return int(found[0])


def _foot_clearance(motion: Motion, positions: np.ndarray) -> np.ndarray:
    """(T,) height of the lowest foot joint above where it is when a person stands on the floor."""
    ids = []
    for side in ("Left", "Right"):
        for part in ("Foot", "ToeBase", "ToeEnd"):
            found = np.flatnonzero(motion.joint_names == side + part)
            if len(found):
                ids.append(int(found[0]))
    if not ids:
        return np.zeros(len(positions))
    standing = motion.rest_positions[ids, 1] - motion.rest_positions[ids, 1].min() + 0.015
    return (positions[:, ids, 1] - standing).min(axis=1)


def find_flights(motion: Motion) -> list[Flight]:
    """Jumps: both feet clearly off the floor (at some point by more than 15 cm)."""
    clearance = _foot_clearance(motion, joint_positions(motion))
    air = np.concatenate([[False], clearance > 0.05, [False]])
    edges = np.flatnonzero(air[1:] != air[:-1])
    out = []
    for first, stop in zip(edges[::2], edges[1::2]):
        if clearance[first:stop].max() < 0.15 or stop - first > 3 * motion.fps:
            continue
        out.append(Flight(int(first) - 1 if first else None, int(stop) if stop < len(clearance) else None))
    return out


def apply_edits(motion: Motion, edits: Sequence[Edit], weights_dir: Path | None = None) -> Motion:
    """Return the edited motion; the input is not changed. ``weights_dir`` is not needed.

    Whatever the order of ``edits``: the pose is changed first (jump height, landing, mirror), then
    speed and trim together, so that all frame numbers refer to the motion that goes in.
    """
    if not isinstance(motion, Motion) or len(motion.rotations) < 1:
        raise CameraFluxError("Motion must have at least one frame.")
    frames = len(motion.rotations)
    for edit in edits:
        _check(edit, frames)
    out = motion
    # Found once, before any change: a lowered jump may no longer look like one.
    flights = find_flights(motion)
    for edit in edits:
        if isinstance(edit, JumpHeight):
            out = _jump_height(out, edit.factor, flights)
    for edit in edits:
        if isinstance(edit, SoftLanding):
            out = _soft_landing(out, edit.amount, flights)
    for edit in edits:
        if isinstance(edit, Style):
            out = _style(out, edit.energy, edit.lean, edit.arm_spread, edit.head_pitch)
    for edit in edits:
        if isinstance(edit, Smooth):
            out = _smooth(out, edit.amount, edit.preserve_contacts)
    if sum(isinstance(e, Mirror) for e in edits) % 2:
        out = _mirror(out)
    speeds = [e for e in edits if isinstance(e, Speed)]
    trims = [e for e in edits if isinstance(e, Trim)]
    if speeds or trims:
        out = _retime(out, speeds, trims)
    for edit in edits:
        if isinstance(edit, InPlace):
            out = _in_place(out, edit.axes)
    for edit in edits:
        if isinstance(edit, Loop):
            out = _loop(out, edit.blend_frames)
    return out


def _check(edit: Edit, frames: int) -> None:
    def number(value: object) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            return False
        try:
            return bool(np.isfinite(float(value)))
        except (OverflowError, TypeError, ValueError):
            return False

    def inside(value: object, limits: tuple[float, float]) -> bool:
        return number(value) and limits[0] <= float(value) <= limits[1]

    def whole(value: object) -> bool:
        return not isinstance(value, bool) and isinstance(value, (int, np.integer))

    if isinstance(edit, Trim):
        ok = whole(edit.start) and whole(edit.end) and 0 <= int(edit.start) < int(edit.end) <= frames
    elif isinstance(edit, Speed):
        whole_span = edit.start is None and edit.end is None
        span = (
            edit.start is not None
            and edit.end is not None
            and whole(edit.start)
            and whole(edit.end)
            and 0 <= int(edit.start) < int(edit.end) <= frames
        )
        ok = inside(edit.factor, SPEED_RANGE) and (whole_span or span)
    elif isinstance(edit, JumpHeight):
        ok = inside(edit.factor, JUMP_RANGE)
    elif isinstance(edit, SoftLanding):
        ok = inside(edit.amount, AMOUNT_RANGE)
    elif isinstance(edit, Loop):
        if frames < 4:
            raise CameraFluxError("This clip is too short to loop: it needs at least 4 frames.")
        ok = edit.blend_frames is None or (
            whole(edit.blend_frames) and 2 <= int(edit.blend_frames) <= frames // 2
        )
    elif isinstance(edit, InPlace):
        ok = isinstance(edit.axes, str) and edit.axes in INPLACE_AXES
    elif isinstance(edit, Style):
        ok = (
            inside(edit.energy, ENERGY_RANGE)
            and inside(edit.lean, STYLE_RANGE)
            and inside(edit.arm_spread, STYLE_RANGE)
            and inside(edit.head_pitch, STYLE_RANGE)
        )
    elif isinstance(edit, Smooth):
        ok = inside(edit.amount, AMOUNT_RANGE) and isinstance(edit.preserve_contacts, bool)
    else:
        ok = isinstance(edit, Mirror)
    if not ok:
        raise CameraFluxError(f"This edit is not possible for a motion of {frames} frames: {edit}")


def _retime(motion: Motion, speeds: list[Speed], trims: list[Trim]) -> Motion:
    frames = len(motion.rotations)
    first, stop = 0, frames
    for trim in trims:
        first, stop = max(first, trim.start), min(stop, trim.end)
    if first >= stop:
        raise CameraFluxError("The cuts leave no frame. Ask for one part of the video only.")
    # One factor for every step from frame i to i + 1.
    factor = np.ones(max(frames - 1, 1))
    for speed in speeds:
        factor[slice(speed.start, speed.end)] *= speed.factor
    factor = np.clip(factor, *SPEED_RANGE)
    factor = np.exp(gaussian_filter1d(np.log(factor), 0.08 * motion.fps, mode="nearest"))
    time = np.concatenate([[0.0], np.cumsum(1.0 / factor)])[:frames]  # new time of each old frame
    count = int(round(time[stop - 1] - time[first])) + 1
    source = np.interp(np.linspace(time[first], time[stop - 1], count), time, np.arange(frames))

    low = np.clip(np.floor(source + 1e-9).astype(int), 0, frames - 1)
    high = np.minimum(low + 1, frames - 1)
    mix = np.clip(source - low, 0.0, 1.0)
    mix[mix < 1e-6] = 0.0
    joints = len(motion.joint_names)
    a = Rotation.from_matrix(motion.rotations[low].reshape(-1, 3, 3))
    b = Rotation.from_matrix(motion.rotations[high].reshape(-1, 3, 3))
    step = (a.inv() * b).as_rotvec() * np.repeat(mix, joints)[:, None]
    rotations = _orthonormalize((a * Rotation.from_rotvec(step)).as_matrix().reshape(count, joints, 3, 3))
    root = motion.root_positions[low] * (1 - mix[:, None]) + motion.root_positions[high] * mix[:, None]
    return replace(motion, rotations=rotations, root_positions=root)


def _mirror(motion: Motion) -> Motion:
    """Reflect through the plane x = 0, the sagittal plane of the T-pose, and swap left and right."""
    other = {"Left": "Right", "Right": "Left"}
    pair = []
    for name in motion.joint_names:
        name = str(name)
        side = next((s for s in other if name.startswith(s)), None)
        pair.append(_index(motion, other[side] + name[len(side):]) if side else _index(motion, name))
    flip = np.diag([-1.0, 1.0, 1.0])
    # Rotations are relative to the T-pose, without joint orientations, so they are simply conjugated.
    # The rest skeleton is mirrored too (it is not perfectly symmetric): the result is an exact mirror image.
    return replace(
        motion,
        rest_positions=motion.rest_positions[pair] @ flip,
        rotations=flip @ motion.rotations[:, pair] @ flip,
        root_positions=motion.root_positions @ flip,
    )


def _jump_height(motion: Motion, factor: float, flights: list[Flight]) -> Motion:
    clearance = _foot_clearance(motion, joint_positions(motion))
    root = motion.root_positions.copy()
    for flight in flights:
        a, b = flight.takeoff, flight.landing
        if a is None or b is None:
            continue
        height = motion.root_positions[a : b + 1, 1]
        arc = np.maximum(height - np.linspace(height[0], height[-1], len(height)), 0.0)
        change = (factor - 1.0) * arc
        # A lower jump must not push the feet into the floor.
        root[a : b + 1, 1] += np.maximum(change, -np.maximum(clearance[a : b + 1], 0.0))
    return replace(motion, root_positions=root)


def _ease(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (u * 6 - 15) + 10)


def _soft_landing(motion: Motion, amount: float, flights: list[Flight]) -> Motion:
    """Lower the hips after each landing and bend the knees so that both ankles stay where they were."""
    if amount <= 0 or not flights:
        return motion
    positions = joint_positions(motion)
    frames = len(motion.rotations)
    legs = [[_index(motion, side + part) for part in ("Leg", "Shin", "Foot")] for side in ("Left", "Right")]

    # How far the hips may sink before a leg is folded to half its length.
    room = np.full(frames, np.inf)
    for hip, knee, ankle in legs:
        length = np.linalg.norm(motion.rest_positions[knee] - motion.rest_positions[hip]) + np.linalg.norm(
            motion.rest_positions[ankle] - motion.rest_positions[knee]
        )
        reach = positions[:, ankle] - positions[:, hip]
        side2 = reach[:, 0] ** 2 + reach[:, 2] ** 2
        room = np.minimum(room, -reach[:, 1] - np.sqrt(np.maximum((0.5 * length) ** 2 - side2, 0.0)))
    room = np.maximum(room, 0.0)

    drop = np.zeros(frames)
    for i, flight in enumerate(flights):
        start = flight.landing
        if start is None:
            continue
        stop = min(frames - 1, start + round((0.5 + 0.5 * amount) * motion.fps))
        if i + 1 < len(flights) and flights[i + 1].takeoff is not None:
            stop = min(stop, flights[i + 1].takeoff)
        span = stop - start
        if span < 0.2 * motion.fps:
            continue
        u = np.arange(span + 1) / span
        curve = 0.22 * amount * np.where(u < 0.3, _ease(u / 0.3), 1.0 - _ease((u - 0.3) / 0.7))
        # A clip that ends in the middle of the bend keeps what it has; a cut before a new jump ends at 0.
        big = curve > 0.5 * curve.max()
        scale = min(1.0, float((room[start : stop + 1][big] / curve[big]).min()))
        drop[start : stop + 1] = np.maximum(drop[start : stop + 1], np.minimum(curve * scale, room[start : stop + 1]))
    if not drop.any():
        return motion

    world = np.empty_like(motion.rotations, dtype=np.float64)
    world[:, 0] = motion.rotations[:, 0]
    for j in range(1, len(motion.parents)):
        world[:, j] = world[:, motion.parents[j]] @ motion.rotations[:, j]
    rotations = motion.rotations.astype(np.float64)
    down = np.array([0.0, 1.0, 0.0])
    for hip, knee, ankle in legs:
        upper = np.linalg.norm(motion.rest_positions[knee] - motion.rest_positions[hip])
        lower = np.linalg.norm(motion.rest_positions[ankle] - motion.rest_positions[knee])
        for t in np.flatnonzero(drop > 1e-9):
            thigh, shin = solve_leg(
                upper, lower, positions[t, hip] - drop[t] * down, positions[t, ankle], positions[t, [hip, knee, ankle]],
                world[t, hip], world[t, knee], world[t, 0][:, 2], min(drop[t], 0.05),
            )
            rotations[t, hip] = world[t, motion.parents[hip]].T @ thigh
            rotations[t, knee] = thigh.T @ shin
            rotations[t, ankle] = shin.T @ world[t, ankle]  # the foot keeps its direction
    root = motion.root_positions.astype(np.float64).copy()
    root[:, 1] -= drop
    return replace(motion, rotations=_orthonormalize(rotations), root_positions=root)


def _strict_foot_ids(motion: Motion) -> list[int]:
    return [j for j, name in enumerate(motion.joint_names) if "Foot" in str(name) or "Toe" in str(name)]


def _foot_ids(motion: Motion) -> list[int]:
    feet = _strict_foot_ids(motion)
    return feet if feet else list(range(len(motion.joint_names)))


def _lowest_foot_y(motion: Motion, positions: np.ndarray) -> float:
    return float(positions[:, _foot_ids(motion), 1].min())


def _loop(motion: Motion, blend_frames: int | None) -> Motion:
    """Close the seam between the last and first frame over the final frames."""
    frames = len(motion.rotations)
    if frames < 4:
        raise CameraFluxError("This clip is too short to loop: it needs at least 4 frames.")
    if blend_frames is None:
        blend_frames = max(2, int(round(0.25 * motion.fps)))
        blend_frames = min(blend_frames, max(2, frames // 3))
        blend_frames = min(blend_frames, frames // 2)
    blend = int(blend_frames)
    if not 2 <= blend <= frames // 2:
        raise CameraFluxError(
            f"This edit is not possible for a motion of {frames} frames: Loop({blend_frames})"
        )

    rotations = motion.rotations.astype(np.float64).copy()
    root = motion.root_positions.astype(np.float64).copy()
    start = frames - blend
    # First blend frame already carries 1/blend of the closure: for blend=2 that is half.
    w = _ease(np.arange(1, blend + 1, dtype=np.float64) / float(blend))

    # Geodesic rotation delta from the last frame to the first, spread over the window.
    delta = rotations[0] @ np.swapaxes(rotations[-1], -1, -2)
    joints = rotations.shape[1]
    vec = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec().reshape(joints, 3)
    step = w[:, None, None] * vec[None, :, :]
    correction = Rotation.from_rotvec(step.reshape(-1, 3)).as_matrix().reshape(blend, joints, 3, 3)
    rotations[start:] = _orthonormalize(correction @ rotations[start:])
    rotations[-1] = rotations[0]

    # Vertical root closure, then floor clearance.
    root[start:, 1] += (root[0, 1] - root[-1, 1]) * w
    root[-1, 1] = root[0, 1]

    # Horizontal root: close small net travel; decompose travelling clips into linear progression + sway.
    travel = float(np.linalg.norm(root[-1, [0, 2]] - root[0, [0, 2]]))
    if travel < 0.15:
        delta_xz = root[0, [0, 2]] - root[-1, [0, 2]]
        root[start:, 0] += delta_xz[0] * w
        root[start:, 2] += delta_xz[1] * w
        root[-1, 0] = root[0, 0]
        root[-1, 2] = root[0, 2]
    else:
        xz = root[:, [0, 2]]
        net = xz[-1] - xz[0]
        u_all = np.arange(frames, dtype=np.float64) / float(frames - 1)
        trend = xz[0][None, :] + u_all[:, None] * net[None, :]
        residual = xz - trend
        residual[0] = 0.0
        residual[-1] = 0.0

        if blend == 2:
            # Only one free interior frame: its position splits the velocity step across the
            # two seam transitions (entering frame start and entering the last frame).
            # Estimate the entry velocity strictly before the blend window so T=4 does not read the frame it overwrites.
            k = max(1, min(2, start - 1))
            v_start = (residual[k] - residual[0]) / float(k)
            v_end = residual[-1] - residual[start]
            dv = v_start - v_end
            residual[start] -= dv
            residual[-1] = 0.0
        else:
            k = min(3, blend, frames - 1)
            v_start = (residual[k] - residual[0]) / float(k)
            v_end = (residual[-1] - residual[-1 - k]) / float(k)
            dv = v_start - v_end

            u_blend = np.linspace(0.0, 1.0, blend)
            phi = -_ease(u_blend) * (1.0 - u_blend)
            residual[start:] += float(blend - 1) * phi[:, None] * dv[None, :]
            residual[-1] = 0.0
        root[:, [0, 2]] = trend + residual

    temp = replace(motion, rotations=rotations, root_positions=root)
    lowest = _lowest_foot_y(motion, joint_positions(temp))
    if lowest < -1e-9:
        root[:, 1] -= lowest
    return replace(motion, rotations=rotations, root_positions=root)


def _in_place(motion: Motion, axes: str) -> Motion:
    root = motion.root_positions.astype(np.float64).copy()
    if axes == "xz":
        root[:, 0] = root[0, 0]
        root[:, 2] = root[0, 2]
    elif axes == "xyz":
        root[:] = root[0]
    else:  # "z": remove travel along the main horizontal walking direction
        net = root[-1, [0, 2]] - root[0, [0, 2]]
        distance = float(np.linalg.norm(net))
        if distance >= 0.05:
            direction = net / distance
            displacement = root[:, [0, 2]] - root[0, [0, 2]]
            along = displacement @ direction
            root[:, 0] -= along * direction[0]
            root[:, 2] -= along * direction[1]
        else:
            root[:, 2] = root[0, 2]
    return replace(motion, root_positions=root)


def _world_rotations(rotations: np.ndarray, parents: np.ndarray) -> np.ndarray:
    world = np.empty_like(rotations, dtype=np.float64)
    world[:, 0] = rotations[:, 0]
    for j in range(1, len(parents)):
        world[:, j] = world[:, parents[j]] @ rotations[:, j]
    return world


def _leg_chains(motion: Motion, strict_feet: list[int]) -> dict | None:
    """Named leg chains for each side, with the foot sole ids and T-pose heights above the floor."""
    names = [str(n) for n in motion.joint_names]
    floor = float(motion.rest_positions[:, 1].min())
    chains = {}
    for side in ("Left", "Right"):
        try:
            hip = names.index(side + "Leg")
            knee = names.index(side + "Shin")
            ankle = names.index(side + "Foot")
        except ValueError:
            return None
        feet = [j for j in strict_feet if names[j].startswith(side)]
        if not feet:
            feet = [ankle]
        chains[side] = (hip, knee, ankle, feet, motion.rest_positions[feet, 1] - floor)
    return chains


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _scale_rotation_sequence(rotations: np.ndarray, energy: float) -> np.ndarray:
    """Scale a (T, 3, 3) rotation sequence around its geodesic mean by ``energy``."""
    rots = Rotation.from_matrix(rotations)
    mean = rots.mean()
    vec = (mean.inv() * rots).as_rotvec() * energy
    norm = np.linalg.norm(vec, axis=1)
    over = norm > 1.4
    if over.any():
        vec[over] *= (1.4 / norm[over])[:, None]
    return _orthonormalize((mean * Rotation.from_rotvec(vec)).as_matrix())


def _retarget_legs(
    motion: Motion,
    rotations: np.ndarray,
    root: np.ndarray,
    chains: dict,
    original: np.ndarray,
    orig_world: np.ndarray,
    energy: float,
) -> np.ndarray:
    """Rebend each 3D leg smoothly on its exact sole-height manifold while preserving stride and foot orientation."""
    frames = len(rotations)
    if frames == 0:
        return rotations.copy()
    rotations = rotations.copy()
    scaled_world = _world_rotations(rotations, motion.parents)
    scaled_pos = joint_positions(replace(motion, rotations=rotations, root_positions=root))

    # Objective weights balancing horizontal stride fidelity, scaled-pose knee tracking,
    # angular smoothness, and peak-step suppression.
    # Alternating knees (dom_local is None) weight the scaled-pose knee reference higher
    # so the solver follows the pose across zero-crossings instead of locking to one branch.
    w_step, w_vel, w_rot4 = 1.6, 1.5, 360.0
    w_ank, w_knee, w_ank4, w_knee4 = 3.5, 7.0, 2400.0, 8800.0
    reach_slack = 1e-4

    chain_data = {}
    reach_over = -np.inf
    reach_guard = 0.0
    dy_diffs = []
    for side, (hip, knee, ankle, feet, offsets) in chains.items():
        # Target world foot orientation scales the original root-relative foot orientation around its mean.
        # This keeps flat planted feet level even on 3D non-planar clips and avoids retarget foot wobble.
        f_orig = np.swapaxes(orig_world[:, 0], -1, -2) @ orig_world[:, ankle]
        f_target = _scale_rotation_sequence(f_orig, energy)
        w_foot_target = scaled_world[:, 0] @ f_target

        # Exact foot-joint offsets below the ankle under w_foot_target (toe local rotations are unchanged).
        rel_world_orig = original[:, feet] - original[:, ankle : ankle + 1]
        rel_ankle = np.einsum("tij,tfj->tfi", np.swapaxes(orig_world[:, ankle], -1, -2), rel_world_orig)
        rel_world_target = np.einsum("tij,tfj->tfi", w_foot_target, rel_ankle)
        sole_below_ankle = (rel_world_target[:, :, 1] - offsets[None, :]).min(axis=1)
        tip_idx = int(np.argmax(np.linalg.norm(rel_ankle[0], axis=-1)))
        tip_rel = rel_world_target[:, tip_idx]

        target_sole = energy * np.maximum((original[:, feet, 1] - offsets[None, :]).min(axis=1), 0.0)
        target_ankle_y = target_sole - sole_below_ankle

        # Flexion axis is the thigh's local X axis in world space (works for planar, yawed, and 3D abducted legs).
        axes = scaled_world[:, hip, :, 0]
        v1s = scaled_pos[:, knee] - scaled_pos[:, hip]
        v2s = scaled_pos[:, ankle] - scaled_pos[:, knee]
        v1_par_y = (v1s * axes).sum(axis=1) * axes[:, 1]
        v2_par_y = (v2s * axes).sum(axis=1) * axes[:, 1]
        max_down = (
            -(v1_par_y + v2_par_y)
            + np.hypot(v1s[:, 1] - v1_par_y, np.cross(axes, v1s)[:, 1])
            + np.hypot(v2s[:, 1] - v2_par_y, np.cross(axes, v2s)[:, 1])
        )
        dy_down = scaled_pos[:, hip, 1] - target_ankle_y
        dy_scaled = scaled_pos[:, hip, 1] - scaled_pos[:, ankle, 1]
        dy_diffs.append(dy_scaled - dy_down)
        over = dy_down - max_down
        tight = int(np.argmax(over))
        raw_over = float(over[tight])
        if raw_over > reach_over:
            reach_over = raw_over
            scaled_slack = max_down[tight] - dy_scaled[tight]
            reach_guard = float(np.clip(scaled_slack, 0.0, 5e-3))

        # Detect whether the original leg bends predominantly to one horizontal side of the hip-ankle midpoint.
        knee_mid_orig = 0.5 * ((original[:, knee] - original[:, hip]) - (original[:, ankle] - original[:, knee]))
        km_local = np.einsum("tij,tj->ti", np.swapaxes(orig_world[:, 0], -1, -2), knee_mid_orig)
        km_xz = km_local.copy()
        km_xz[:, 1] = 0.0
        meaningful = np.hypot(km_xz[:, 0], km_xz[:, 2]) > 1e-3
        dom_local = None
        if meaningful.any():
            mean_km = km_xz[meaningful].mean(axis=0)
            mean_norm = float(np.linalg.norm(mean_km))
            if mean_norm > 0.005:
                cand = mean_km / mean_norm
                proj = km_xz[meaningful] @ cand
                # Robust majority vote tolerates isolated noisy/outlier frames while genuinely
                # alternating clips (where the knee switches sides) stay unconstrained.
                if float((proj >= -1e-4).mean()) >= 0.9 and float(np.median(proj)) > 0.005:
                    dom_local = cand

        chain_data[side] = (
            hip, knee, ankle, w_foot_target, target_ankle_y, axes, v1s, v2s, dom_local, tip_rel,
        )

    # Constant vertical shift keeps root velocity, curvature, and range strictly energy-scaled.
    shift_up = 0.0
    if reach_over > 1e-7:
        # Keep bent gaits away from the straight-leg singularity in proportion to their own
        # knee bend at the tightest frame, while straight boundary poses remain exact.
        shift_up = -(reach_over + reach_slack + reach_guard)
    elif dy_diffs:
        # If every frame's scaled leg is taller than its target hip-to-ankle drop (e.g. calm
        # energy<1 bounce whose grounded median sits below standing height), lift uniformly up
        # to the reach-guarded limit so the leg can cross through straight smoothly.
        want_up = float(np.concatenate(dy_diffs).min())
        max_up = -reach_over - reach_guard
        if want_up > 1e-7 and max_up > 1e-7:
            shift_up = min(want_up, max_up)
    if abs(shift_up) > 1e-9:
        root[:, 1] += shift_up
        scaled_pos = joint_positions(replace(motion, rotations=rotations, root_positions=root))

    u_lin = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    refine_offsets = np.linspace(-1.0, 1.0, 17, dtype=np.float64)

    for hip, knee, ankle, w_foot_target, target_ankle_y, axes, v1s, v2s, dom_local, tip_rel in chain_data.values():
        if dom_local is None:
            w_horiz, w_horiz4, w_kpose, w_pose = 13.0, 440.0, 2.5, 0.20
        else:
            w_horiz, w_horiz4, w_kpose, w_pose = 4.2, 240.0, 0.5, 0.12
        p_step0 = np.zeros(frames, dtype=np.float64)
        s_step0 = np.zeros(frames, dtype=np.float64)
        f_step0 = np.zeros(frames, dtype=np.float64)
        if frames > 1:
            r_hip_rel = scaled_world[1:, hip] @ np.swapaxes(scaled_world[:-1, hip], -1, -2)
            r_shin_rel = scaled_world[1:, knee] @ np.swapaxes(scaled_world[:-1, knee], -1, -2)
            r_foot_rel = w_foot_target[1:] @ np.swapaxes(w_foot_target[:-1], -1, -2)
            p_step0[1:] = (Rotation.from_matrix(r_hip_rel).as_rotvec() * axes[1:]).sum(axis=1)
            s_step0[1:] = (Rotation.from_matrix(r_shin_rel).as_rotvec() * axes[1:]).sum(axis=1)
            f_step0[1:] = (Rotation.from_matrix(r_foot_rel).as_rotvec() * axes[1:]).sum(axis=1)

        # Vectorized exact sole-height manifold generation across all frames.
        v1_par = axes * (v1s * axes).sum(axis=1, keepdims=True)
        v1_perp = v1s - v1_par
        v1_cross = np.cross(axes, v1s)
        v2_par = axes * (v2s * axes).sum(axis=1, keepdims=True)
        v2_perp = v2s - v2_par
        v2_cross = np.cross(axes, v2s)

        c1, s1 = v1_perp[:, 1], v1_cross[:, 1]
        r1 = np.hypot(c1, s1)
        phi1 = np.arctan2(s1, c1)
        c2, s2 = v2_perp[:, 1], v2_cross[:, 1]
        r2 = np.hypot(c2, s2)
        phi2 = np.arctan2(s2, c2)

        const_y = v1_par[:, 1] + v2_par[:, 1]
        target_dy = target_ankle_y - scaled_pos[:, hip, 1]
        rhs_total = target_dy - const_y
        feasible = (r1 >= 1e-9) & (r2 >= 1e-9) & ((rhs_total + r1) >= -r2 - 1e-9) & ((rhs_total - r1) <= r2 + 1e-9)

        safe_r1 = np.where(r1 >= 1e-9, r1, 1.0)
        safe_r2 = np.where(r2 >= 1e-9, r2, 1.0)
        a1 = np.arccos(np.clip((rhs_total + r1) / safe_r2, -1.0, 1.0))
        a2 = np.arccos(np.clip((rhs_total - r1) / safe_r2, -1.0, 1.0))
        a_min = np.minimum(a1, a2)
        a_max = np.maximum(a1, a2)

        u_mat = a_min[:, None] + (a_max - a_min)[:, None] * u_lin[None, :]
        ds_pos = _wrap_angle(phi2[:, None] + u_mat)
        ds_neg = _wrap_angle(phi2[:, None] - u_mat)
        zero_ok = feasible & (np.abs(rhs_total - c2) <= r1 + 1e-9)
        ds_zero = np.where(zero_ok, 0.0, ds_pos[:, 0])[:, None]
        ds_half = np.concatenate([ds_pos, ds_neg, ds_zero], axis=1)

        y2 = c2[:, None] * np.cos(ds_half) + s2[:, None] * np.sin(ds_half)
        ac = np.arccos(np.clip((rhs_total[:, None] - y2) / safe_r1[:, None], -1.0, 1.0))
        dp_all = _wrap_angle(np.concatenate([phi1[:, None] + ac, phi1[:, None] - ac], axis=1))
        ds_all = np.concatenate([ds_half, ds_half], axis=1)
        dq_all = _wrap_angle(ds_all - dp_all)

        if not feasible.all():
            bad = ~feasible
            dp_all[bad] = 0.0
            ds_all[bad] = 0.0
            dq_all[bad] = 0.0

        v1_all = (
            v1_par[:, None, :]
            + v1_perp[:, None, :] * np.cos(dp_all)[:, :, None]
            + v1_cross[:, None, :] * np.sin(dp_all)[:, :, None]
        )
        v2_all = (
            v2_par[:, None, :]
            + v2_perp[:, None, :] * np.cos(ds_all)[:, :, None]
            + v2_cross[:, None, :] * np.sin(ds_all)[:, :, None]
        )
        ank_all = v1_all + v2_all
        kn_all = v1_all

        h_target = scaled_pos[:, ankle, [0, 2]] - scaled_pos[:, hip, [0, 2]]
        dh = ank_all[:, :, [0, 2]] - h_target[:, None, :]
        h2 = (dh * dh).sum(axis=2)
        dk_pose = kn_all - v1s[:, None, :]
        kp2 = (dk_pose * dk_pose).sum(axis=2)

        boundary = np.ones((frames, 1), dtype=np.float64)
        boundary[0, 0] = 2.0
        boundary[-1, 0] = 2.0
        u_cost = boundary * (
            w_horiz * h2
            + w_horiz4 * (h2 * h2)
            + w_kpose * kp2
            + w_pose * (dp_all * dp_all + dq_all * dq_all + ds_all * ds_all)
        )

        dom_dirs = None
        if dom_local is not None:
            dom_dirs = np.einsum("tij,j->ti", scaled_world[:, 0], dom_local)
            side_proj = np.einsum("tci,ti->tc", 0.5 * (v1_all - v2_all), dom_dirs)
            has_ok = (side_proj >= 0.0).any(axis=1)
            neg = np.maximum(-side_proj, 0.0)
            u_cost = np.where(has_ok[:, None] & (side_proj < 0.0), 1e12, u_cost + 5000.0 * (neg * neg) + 100.0 * neg)
        u_cost = np.where(feasible[:, None], u_cost, 0.0)

        # Branch-preserving candidate selection keeps Viterbi O(T * K^2) fast on long clips
        # without ever dropping the smooth region of the manifold.
        c_raw = dp_all.shape[1]
        k_keep = min(32, c_raw)
        if dom_local is None and c_raw > k_keep:
            # Uniformly cover the full manifold while reserving slots for the lowest-unary poses
            # on each sagittal branch.
            stride_idx = np.linspace(0, c_raw - 1, 12, dtype=np.intp)
            stride_mat = np.broadcast_to(stride_idx[None, :], (frames, len(stride_idx)))
            sag = scaled_world[:, 0, :, 2]
            k_side = np.einsum("tci,ti->tc", 0.5 * (v1_all - v2_all), sag)
            n_branch = (k_keep - len(stride_idx)) // 2
            idx_pos = np.argpartition(np.where(k_side >= 0.0, u_cost, 1e15), n_branch - 1, axis=1)[:, :n_branch]
            idx_neg = np.argpartition(np.where(k_side < 0.0, u_cost, 1e15), n_branch - 1, axis=1)[:, :n_branch]
            sel = np.concatenate([stride_mat, idx_pos, idx_neg], axis=1)
        elif c_raw > k_keep:
            sel = np.argpartition(u_cost, k_keep - 1, axis=1)[:, :k_keep]
        else:
            sel = np.broadcast_to(np.arange(c_raw)[None, :], (frames, c_raw))

        rows = np.arange(frames)[:, None]
        c_dp = dp_all[rows, sel]
        c_ds = ds_all[rows, sel]
        c_dq = dq_all[rows, sel]
        c_ank = ank_all[rows, sel]
        c_kn = kn_all[rows, sel]
        c_u = u_cost[rows, sel]

        # Globally optimal discrete path over all frames (Viterbi dynamic programming).
        dp_prev = c_u[0].copy()
        back = np.empty((frames, k_keep), dtype=np.int32)
        back[0] = 0
        d_hips = np.diff(scaled_pos[:, hip], axis=0) if frames > 1 else np.empty((0, 3), dtype=np.float64)
        d_tips = d_hips + np.diff(tip_rel, axis=0) if frames > 1 else np.empty((0, 3), dtype=np.float64)
        ank_norm2 = (c_ank * c_ank).sum(axis=2)
        kn_norm2 = (c_kn * c_kn).sum(axis=2)
        cols = np.arange(k_keep)

        for t in range(1, frames):
            ddp = _wrap_angle(c_dp[t][None, :] - c_dp[t - 1][:, None])
            dds = _wrap_angle(c_ds[t][None, :] - c_ds[t - 1][:, None])
            ddq = _wrap_angle(c_dq[t][None, :] - c_dq[t - 1][:, None])
            sp = p_step0[t] + ddp
            ss = s_step0[t] + dds
            sq = ss - sp
            sa = f_step0[t] - ss

            u_a = c_ank[t] + d_hips[t - 1]
            u_t = c_ank[t] + d_tips[t - 1]
            u_k = c_kn[t] + d_hips[t - 1]
            da2_a = np.maximum(0.0, ank_norm2[t - 1][:, None] + (u_a * u_a).sum(axis=1)[None, :] - 2.0 * (c_ank[t - 1] @ u_a.T))
            da2_t = np.maximum(0.0, ank_norm2[t - 1][:, None] + (u_t * u_t).sum(axis=1)[None, :] - 2.0 * (c_ank[t - 1] @ u_t.T))
            da2 = np.maximum(da2_a, da2_t)
            dk2 = np.maximum(0.0, kn_norm2[t - 1][:, None] + (u_k * u_k).sum(axis=1)[None, :] - 2.0 * (c_kn[t - 1] @ u_k.T))

            sp2, sq2, sa2 = sp * sp, sq * sq, sa * sa
            total = (
                dp_prev[:, None]
                + w_vel * (ddp * ddp + ddq * ddq + dds * dds)
                + w_step * (sp2 + sq2 + sa2)
                + w_rot4 * (sp2 * sp2 + sq2 * sq2 + sa2 * sa2)
                + w_ank * da2
                + w_knee * dk2
                + w_ank4 * (da2 * da2)
                + w_knee4 * (dk2 * dk2)
                + c_u[t][None, :]
            )
            best_prev = np.argmin(total, axis=0)
            dp_prev = total[best_prev, cols]
            back[t] = best_prev

        idx = np.zeros(frames, dtype=np.int32)
        idx[-1] = int(np.argmin(dp_prev))
        for t in range(frames - 2, -1, -1):
            idx[t] = back[t + 1, idx[t + 1]]

        ar = np.arange(frames)
        dp_sol = c_dp[ar, idx].copy()
        ds_sol = c_ds[ar, idx].copy()
        ank_sol = c_ank[ar, idx].copy()
        kn_sol = c_kn[ar, idx].copy()

        # Vectorized Red-Black local manifold refinement eliminates discretization jitter cleanly.
        half_win = 0.14
        for _ in range(4):
            for parity in (0, 1):
                ts = np.arange(parity, frames, 2)
                ts = ts[feasible[ts]]
                if len(ts) == 0:
                    continue
                ds_grid = _wrap_angle(ds_sol[ts, None] + half_win * refine_offsets[None, :])
                y2_g = c2[ts, None] * np.cos(ds_grid) + s2[ts, None] * np.sin(ds_grid)
                valid = np.abs(rhs_total[ts, None] - y2_g) <= r1[ts, None] + 1e-12
                ac_g = np.arccos(np.clip((rhs_total[ts, None] - y2_g) / safe_r1[ts, None], -1.0, 1.0))
                dp_a = _wrap_angle(np.concatenate([phi1[ts, None] + ac_g, phi1[ts, None] - ac_g], axis=1))
                ds_a = np.concatenate([ds_grid, ds_grid], axis=1)
                valid2 = np.concatenate([valid, valid], axis=1)
                dq_a = _wrap_angle(ds_a - dp_a)

                v1_n = (
                    v1_par[ts, None, :]
                    + v1_perp[ts, None, :] * np.cos(dp_a)[:, :, None]
                    + v1_cross[ts, None, :] * np.sin(dp_a)[:, :, None]
                )
                v2_n = (
                    v2_par[ts, None, :]
                    + v2_perp[ts, None, :] * np.cos(ds_a)[:, :, None]
                    + v2_cross[ts, None, :] * np.sin(ds_a)[:, :, None]
                )
                ank_a = v1_n + v2_n
                kn_a = v1_n

                dh = ank_a[:, :, [0, 2]] - h_target[ts, None, :]
                h2 = (dh * dh).sum(axis=2)
                dk_p = kn_a - v1s[ts, None, :]
                kp2 = (dk_p * dk_p).sum(axis=2)
                bnd = np.where((ts == 0) | (ts == frames - 1), 2.0, 1.0)[:, None]
                cost = np.where(
                    valid2,
                    bnd * (
                        w_horiz * h2
                        + w_horiz4 * (h2 * h2)
                        + w_kpose * kp2
                        + w_pose * (dp_a * dp_a + dq_a * dq_a + ds_a * ds_a)
                    ),
                    1e18,
                )

                if dom_dirs is not None:
                    sp_proj = np.einsum("mci,mi->mc", 0.5 * (v1_n - v2_n), dom_dirs[ts])
                    has_ok = (valid2 & (sp_proj >= 0.0)).any(axis=1)
                    neg = np.maximum(-sp_proj, 0.0)
                    cost = np.where(
                        has_ok[:, None] & (sp_proj < 0.0),
                        1e15,
                        cost + 5000.0 * (neg * neg) + 100.0 * neg,
                    )

                for is_prev, mask in ((True, ts > 0), (False, ts + 1 < frames)):
                    if not mask.any():
                        continue
                    t_ref = ts[mask]
                    if is_prev:
                        ddp = _wrap_angle(dp_a[mask] - dp_sol[t_ref - 1, None])
                        dds = _wrap_angle(ds_a[mask] - ds_sol[t_ref - 1, None])
                        ddq = _wrap_angle(dq_a[mask] - _wrap_angle(ds_sol[t_ref - 1] - dp_sol[t_ref - 1])[:, None])
                        sp = p_step0[t_ref, None] + ddp
                        ss = s_step0[t_ref, None] + dds
                        f0 = f_step0[t_ref, None]
                        da = (ank_a[mask] - ank_sol[t_ref - 1, None, :]) + d_hips[t_ref - 1, None, :]
                        dt = (ank_a[mask] - ank_sol[t_ref - 1, None, :]) + d_tips[t_ref - 1, None, :]
                        dk = (kn_a[mask] - kn_sol[t_ref - 1, None, :]) + d_hips[t_ref - 1, None, :]
                    else:
                        ddp = _wrap_angle(dp_sol[t_ref + 1, None] - dp_a[mask])
                        dds = _wrap_angle(ds_sol[t_ref + 1, None] - ds_a[mask])
                        ddq = _wrap_angle(_wrap_angle(ds_sol[t_ref + 1] - dp_sol[t_ref + 1])[:, None] - dq_a[mask])
                        sp = p_step0[t_ref + 1, None] + ddp
                        ss = s_step0[t_ref + 1, None] + dds
                        f0 = f_step0[t_ref + 1, None]
                        da = (ank_sol[t_ref + 1, None, :] - ank_a[mask]) + d_hips[t_ref, None, :]
                        dt = (ank_sol[t_ref + 1, None, :] - ank_a[mask]) + d_tips[t_ref, None, :]
                        dk = (kn_sol[t_ref + 1, None, :] - kn_a[mask]) + d_hips[t_ref, None, :]
                    sq = ss - sp
                    sa = f0 - ss
                    da2 = np.maximum((da * da).sum(axis=2), (dt * dt).sum(axis=2))
                    dk2 = (dk * dk).sum(axis=2)
                    sp2, sq2, sa2 = sp * sp, sq * sq, sa * sa
                    cost[mask] += (
                        w_vel * (ddp * ddp + ddq * ddq + dds * dds)
                        + w_step * (sp2 + sq2 + sa2)
                        + w_rot4 * (sp2 * sp2 + sq2 * sq2 + sa2 * sa2)
                        + w_ank * da2
                        + w_knee * dk2
                        + w_ank4 * (da2 * da2)
                        + w_knee4 * (dk2 * dk2)
                    )

                best_i = np.argmin(cost, axis=1)
                mr = np.arange(len(ts))
                dp_sol[ts] = dp_a[mr, best_i]
                ds_sol[ts] = ds_a[mr, best_i]
                ank_sol[ts] = ank_a[mr, best_i]
                kn_sol[ts] = kn_a[mr, best_i]
            half_win *= 0.4

        r_hips = Rotation.from_rotvec(axes * dp_sol[:, None]).as_matrix()
        r_shins = Rotation.from_rotvec(axes * ds_sol[:, None]).as_matrix()
        thighs = r_hips @ scaled_world[:, hip]
        shins = r_shins @ scaled_world[:, knee]
        rotations[:, hip] = np.swapaxes(scaled_world[:, motion.parents[hip]], -1, -2) @ thighs
        rotations[:, knee] = np.swapaxes(thighs, -1, -2) @ shins
        rotations[:, ankle] = np.swapaxes(shins, -1, -2) @ w_foot_target

    return _orthonormalize(rotations)


def _style(motion: Motion, energy: float, lean: float, arm_spread: float, head_pitch: float) -> Motion:
    if energy == 1.0 and lean == 0.0 and arm_spread == 0.0 and head_pitch == 0.0:
        return motion
    rotations = motion.rotations.astype(np.float64).copy()
    root = motion.root_positions.astype(np.float64).copy()
    names = [str(n) for n in motion.joint_names]

    if energy != 1.0:
        orig_positions = joint_positions(motion)
        orig_world = _world_rotations(rotations, motion.parents)
        orig_lowest = _lowest_foot_y(motion, orig_positions)
        strict_feet = _strict_foot_ids(motion)
        foot_ids = _foot_ids(motion)
        floor = float(motion.rest_positions[:, 1].min())
        chains = _leg_chains(motion, strict_feet) if strict_feet else None
        if strict_feet:
            offsets = motion.rest_positions[foot_ids, 1] - floor
            orig_low = (orig_positions[:, foot_ids, 1] - offsets).min(axis=1)
        if chains is not None:
            grounded = orig_low < 0.02
            if grounded.any():
                base_y = float(np.median(root[grounded, 1]))
            else:
                # All-airborne clip: anchor the scale at standing/floor height.
                base_y = float(np.median(root[:, 1] - np.maximum(orig_low, 0.0)))
        else:
            base_y = float(np.percentile(root[:, 1], 10))

        skip = ("Thumb", "Index", "Middle", "Ring", "Pinky", "Toe")
        body = [j for j, name in enumerate(names) if j != 0 and not any(key in name for key in skip)]
        for j in body:
            rotations[:, j] = _scale_rotation_sequence(rotations[:, j], energy)
        if len(root):
            if strict_feet and chains is None:
                # No named leg chains to retarget: scale the lowest sole height directly.
                temp = replace(motion, rotations=rotations, root_positions=root)
                new_low = (joint_positions(temp)[:, foot_ids, 1] - offsets).min(axis=1)
                root[:, 1] += energy * orig_low - new_low
            else:
                # Scale the original vertical root curve; leg reach keeps scaled soles on target.
                root[:, 1] = base_y + energy * (root[:, 1] - base_y)
        if strict_feet and len(root) and chains is not None:
            rotations = _retarget_legs(motion, rotations, root, chains, orig_positions, orig_world, energy)
        temp = replace(motion, rotations=rotations, root_positions=root)
        if strict_feet and len(root):
            # Lift only frames that still dip below the floor so the guard cannot float the whole clip.
            low = (joint_positions(temp)[:, foot_ids, 1] - offsets).min(axis=1)
            deficit = np.maximum(0.0, -low)
            if np.any(deficit > 1e-12):
                root[:, 1] += deficit
                temp = replace(motion, rotations=rotations, root_positions=root)
            lowest = float((joint_positions(temp)[:, foot_ids, 1] - offsets).min(axis=1).min())
        else:
            lowest = _lowest_foot_y(motion, joint_positions(temp))
        if lowest < -1e-9:
            root[:, 1] -= lowest
        elif not strict_feet and orig_lowest <= 0.02 and lowest > max(0.0, orig_lowest) + 1e-9:
            root[:, 1] -= lowest - max(0.0, orig_lowest)

    if lean != 0.0:
        spine = [j for j, name in enumerate(names) if j != 0 and name in ("Spine1", "Spine2", "Chest")]
        if not spine:
            spine = [j for j, name in enumerate(names) if j != 0 and name == "Spine"]
        if spine:
            pitch = Rotation.from_euler("x", lean / len(spine)).as_matrix()
            for j in spine:
                rotations[:, j] = _orthonormalize(pitch @ rotations[:, j])

    if arm_spread != 0.0:
        for name, sign in (("LeftArm", 1.0), ("RightArm", -1.0)):
            found = [j for j, n in enumerate(names) if n == name]
            if found:
                spread = Rotation.from_euler("z", sign * arm_spread).as_matrix()
                rotations[:, found[0]] = _orthonormalize(spread @ rotations[:, found[0]])

    if head_pitch != 0.0:
        head = [j for j, name in enumerate(names) if j != 0 and name in ("Neck1", "Neck2", "Head")]
        if not head:
            head = [j for j, name in enumerate(names) if j != 0 and name == "Neck"]
        if head:
            pitch = Rotation.from_euler("x", head_pitch / len(head)).as_matrix()
            for j in head:
                rotations[:, j] = _orthonormalize(pitch @ rotations[:, j])

    return replace(motion, rotations=rotations, root_positions=root)


def _smoothstep(value: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gaussian_curve(values: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing along axis 0 that keeps both endpoints fixed.

    Linear extrapolation avoids the inward pull of constant edge padding, and a small
    linear correction pins the first and last samples so start/end never drift.
    """
    values = np.asarray(values, dtype=np.float64)
    frames = len(values)
    if frames < 3 or sigma <= 0.0:
        return values.copy()
    sigma = min(float(sigma), float(frames))
    pad = int(np.ceil(4.0 * sigma)) + 2
    k = min(6, frames)
    t = np.arange(k, dtype=np.float64)
    t_mean = float(t.mean())
    t_den = max(float(((t - t_mean) ** 2).sum()), 1e-12)
    left_slope = ((t - t_mean)[:, None] * (values[:k] - values[:k].mean(axis=0))).sum(axis=0) / t_den
    r = np.arange(frames - k, frames, dtype=np.float64)
    r_mean = float(r.mean())
    r_den = max(float(((r - r_mean) ** 2).sum()), 1e-12)
    right_slope = ((r - r_mean)[:, None] * (values[frames - k :] - values[frames - k :].mean(axis=0))).sum(axis=0) / r_den
    before = values[0] - left_slope[None, :] * np.arange(pad, 0, -1)[:, None]
    after = values[-1] + right_slope[None, :] * np.arange(1, pad + 1)[:, None]
    padded = np.concatenate([before, values, after], axis=0)
    smoothed = gaussian_filter1d(padded, sigma=sigma, axis=0, mode="nearest")[pad : pad + frames]
    u = np.linspace(0.0, 1.0, frames)[:, None]
    smoothed = (
        smoothed
        + (1.0 - u) * (values[0] - smoothed[0])[None, :]
        + u * (values[-1] - smoothed[-1])[None, :]
    )
    smoothed[0] = values[0]
    smoothed[-1] = values[-1]
    return smoothed


def _adaptive_weight(
    coords: np.ndarray,
    fps: float,
    low_speed: float,
    high_speed: float,
    *,
    smooth_calm: bool = True,
) -> np.ndarray:
    """Per-frame smoothing blend in [0, 1] for ``coords`` of shape (T, N, 3).

    Calm frames and high-frequency jitter or isolated spikes get a strong blend.
    Fast, sustained, smooth motion (consistent direction and low jerk relative to
    curvature) reduces the blend so jumps and fast turns stay sharp. With
    ``smooth_calm=False`` only jitter/spikes are blended, preserving smooth arcs.
    """
    frames = len(coords)
    if frames < 3:
        return np.zeros((frames, coords.shape[1]))
    vel = np.gradient(coords, axis=0) * fps
    acc = np.gradient(vel, axis=0) * fps
    jrk = np.gradient(acc, axis=0) * fps
    speed = np.linalg.norm(vel, axis=2)
    anorm = np.linalg.norm(acc, axis=2)
    jnorm = np.linalg.norm(jrk, axis=2)

    # Frame-to-frame change of acceleration: near zero for smooth arcs and constant motion,
    # large for high-frequency jitter and one-frame pops.
    roughness = jnorm / np.maximum(anorm * fps, 1e-9)
    rough = _smoothstep(roughness, 0.05, 0.3)

    # Isolated spikes stand far above the local acceleration median.
    win = min(9, frames if frames % 2 else frames - 1)
    if win >= 3:
        med = median_filter(anorm, size=(win, 1), mode="nearest")
    else:
        med = anorm
    spike_ratio = anorm / np.maximum(med, 1e-12)
    spike = _smoothstep(spike_ratio, 2.5, 6.0)

    prev = np.roll(vel, 1, axis=0)
    prev[0] = vel[0]
    nxt = np.roll(vel, -1, axis=0)
    nxt[-1] = vel[-1]
    align = np.clip(
        (prev * nxt).sum(axis=2)
        / np.maximum(np.linalg.norm(prev, axis=2) * np.linalg.norm(nxt, axis=2), 1e-12),
        -1.0,
        1.0,
    )
    fast = _smoothstep(speed, low_speed, high_speed)
    arc = np.clip(1.0 - np.maximum(roughness - 0.5, 0.0) / 0.75, 0.0, 1.0)
    preserve_fast = fast * np.clip(align, 0.0, 1.0) * arc
    jitter = np.maximum(rough, spike)
    if smooth_calm:
        return np.clip(1.0 - preserve_fast * (1.0 - jitter), 0.0, 1.0)
    return np.clip(jitter * (1.0 - preserve_fast * (1.0 - spike)), 0.0, 1.0)


def _smooth(motion: Motion, amount: float, preserve_contacts: bool) -> Motion:
    """Adaptive per-bone geodesic low-pass filter in so(3), plus an adaptive root filter."""
    if amount <= 0.0:
        return motion
    frames, joints = motion.rotations.shape[:2]
    if frames < 3:
        return motion
    fps = float(motion.fps)
    sigma = min((0.015 + 0.085 * amount) * fps, float(frames))

    # --- Rotations: unwrap consecutive log-map steps into a continuous tangent path. ---
    original = motion.rotations.astype(np.float64)
    rel = np.swapaxes(original[:-1], -1, -2) @ original[1:]
    steps = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(frames - 1, joints, 3)
    tangent = np.zeros((frames, joints, 3), dtype=np.float64)
    tangent[1:] = np.cumsum(steps, axis=0)

    weights = _adaptive_weight(tangent, fps, 1.0, 4.0)
    filtered = _gaussian_curve(tangent.reshape(frames, -1), sigma).reshape(frames, joints, 3)
    blended = tangent + weights[:, :, None] * (filtered - tangent)
    blended[0] = tangent[0]
    blended[-1] = tangent[-1]

    out_steps = np.diff(blended, axis=0)
    step_mats = Rotation.from_rotvec(out_steps.reshape(-1, 3)).as_matrix().reshape(frames - 1, joints, 3, 3)
    rotations = np.empty_like(original)
    rotations[0] = original[0]
    for t in range(1, frames):
        rotations[t] = rotations[t - 1] @ step_mats[t - 1]

    # Pin the last frame exactly: spread the tiny non-commutative residual smoothly over the clip.
    residual = np.swapaxes(rotations[-1], -1, -2) @ original[-1]
    residual_vec = Rotation.from_matrix(residual).as_rotvec()
    if np.abs(residual_vec).max() > 1e-12:
        u = _ease(np.linspace(0.0, 1.0, frames))[:, None, None]
        correction = Rotation.from_rotvec((u * residual_vec[None, :, :]).reshape(-1, 3)).as_matrix()
        rotations = rotations @ correction.reshape(frames, joints, 3, 3)
    rotations[-1] = original[-1]
    rotations = _orthonormalize(rotations)

    # --- Root positions: adaptive smoothing with clean fixed endpoints. ---
    root = motion.root_positions.astype(np.float64)
    root_curve = root[:, None, :]
    root_weights = _adaptive_weight(root_curve, fps, 1.0, 4.0, smooth_calm=False)[:, 0]
    root_smoothed = _gaussian_curve(root, sigma)
    new_root = root + root_weights[:, None] * (root_smoothed - root)
    new_root[0] = root[0]
    new_root[-1] = root[-1]

    if preserve_contacts:
        foot_ids = _foot_ids(motion)
        floor = float(motion.rest_positions[:, 1].min())
        offsets = motion.rest_positions[foot_ids, 1] - floor
        original_low = (joint_positions(motion)[:, foot_ids, 1] - offsets).min(axis=1)
        grounded = original_low <= 0.02
        if grounded.any():
            target = np.maximum(original_low, 0.0)
            temp = replace(motion, rotations=rotations, root_positions=new_root)
            new_low = (joint_positions(temp)[:, foot_ids, 1] - offsets).min(axis=1)
            correction = np.zeros(frames)
            correction[grounded] = target[grounded] - new_low[grounded]
            # Decay contact correction into nearby airborne frames so takeoff/landing stay smooth.
            taper = max(2, int(round(0.12 * fps)))
            grounded_at = np.flatnonzero(grounded)
            extended = correction.copy()
            for t in np.flatnonzero(~grounded):
                pos = int(np.searchsorted(grounded_at, t))
                nearest = []
                if pos < len(grounded_at):
                    nearest.append(int(grounded_at[pos]))
                if pos > 0:
                    nearest.append(int(grounded_at[pos - 1]))
                g = min(nearest, key=lambda idx: abs(idx - t))
                d = abs(t - g)
                if d <= taper:
                    extended[t] = correction[g] * 0.5 * (1.0 + np.cos(np.pi * d / (taper + 1)))
            if not grounded[0]:
                extended[0] = 0.0
            if not grounded[-1]:
                extended[-1] = 0.0
            new_root[:, 1] += extended
            # Never leave a sole under the floor after the corrective shift.
            temp = replace(motion, rotations=rotations, root_positions=new_root)
            sole = (joint_positions(temp)[:, foot_ids, 1] - offsets).min(axis=1)
            deficit = np.maximum(0.0, -sole)
            if deficit.any():
                new_root[:, 1] += deficit

    return replace(motion, rotations=rotations, root_positions=new_root)


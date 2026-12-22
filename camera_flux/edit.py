"""Edits of a finished motion. A closed list, computed on the CPU, without any randomness.

Frame numbers are clip frames of the motion that goes in; ``end`` is exclusive.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from camera_flux.leg_ik import solve_leg
from camera_flux.types import CameraFluxError, Motion, joint_positions

SPEED_RANGE = (0.25, 4.0)
JUMP_RANGE = (0.5, 1.5)
AMOUNT_RANGE = (0.0, 1.0)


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


Edit = Trim | Speed | Mirror | JumpHeight | SoftLanding


@dataclass(frozen=True)
class Flight:
    """A time without any foot on the floor. ``takeoff``/``landing`` are the grounded frames around it."""

    takeoff: int | None  # None: already in the air in the first frame
    landing: int | None  # None: still in the air in the last frame


def _index(motion: Motion, name: str) -> int:
    found = np.flatnonzero(motion.joint_names == name)
    if not len(found):
        raise CameraFluxError(f"This motion has no joint called {name}, so it cannot be edited.")
    return int(found[0])


def _foot_clearance(motion: Motion, positions: np.ndarray) -> np.ndarray:
    """(T,) height of the lowest foot joint above where it is when a person stands on the floor."""
    ids = [_index(motion, side + part) for side in ("Left", "Right") for part in ("Foot", "ToeBase", "ToeEnd")]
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
    if sum(isinstance(e, Mirror) for e in edits) % 2:
        out = _mirror(out)
    speeds = [e for e in edits if isinstance(e, Speed)]
    trims = [e for e in edits if isinstance(e, Trim)]
    if speeds or trims:
        out = _retime(out, speeds, trims)
    return out


def _check(edit: Edit, frames: int) -> None:
    def inside(value: float, limits: tuple[float, float]) -> bool:
        return limits[0] <= value <= limits[1]

    if isinstance(edit, Trim):
        ok = 0 <= edit.start < edit.end <= frames
    elif isinstance(edit, Speed):
        whole = edit.start is None and edit.end is None
        span = edit.start is not None and edit.end is not None and 0 <= edit.start < edit.end <= frames
        ok = inside(edit.factor, SPEED_RANGE) and (whole or span)
    elif isinstance(edit, JumpHeight):
        ok = inside(edit.factor, JUMP_RANGE)
    elif isinstance(edit, SoftLanding):
        ok = inside(edit.amount, AMOUNT_RANGE)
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
    rotations = (a * Rotation.from_rotvec(step)).as_matrix().reshape(count, joints, 3, 3)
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
    root = motion.root_positions.astype(np.float64)
    root[:, 1] -= drop
    return replace(motion, rotations=rotations, root_positions=root)


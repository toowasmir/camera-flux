"""What is taken from a generated variant: all of it, or only the legs where the upper body was seen."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import binary_opening, distance_transform_edt, label
from scipy.spatial.transform import Rotation

from camera_flux.leg_ik import solve_leg, unit
from camera_flux.types import Motion, joint_positions

_UPPER = ("Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")
RAMP_S = 0.3  # from "keep the seen upper body" to "take the whole variant"
PLANTED_SPEED = 0.4  # m/s along the floor: a foot slower than this,
PLANTED_HEIGHT = 0.08  # and at most this many metres above its standing height, stands
LOCK_S = 0.25  # how long it takes to come to rest, and to let go
SOFT_REACH = 0.98  # of the leg's length: beyond it a target is moved closer, smoothly


def ramp(on: np.ndarray, frames: float) -> np.ndarray:
    """1 where ``on``, falling smoothly to 0 over ``frames`` outside."""
    if not on.any():
        return np.zeros(len(on))
    x = np.clip(1 - distance_transform_edt(~on) / (frames + 1), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def upper_weight(confidence: np.ndarray, names: list[str], fps: float, seen: float, shortest: int) -> np.ndarray:
    """(T,) 1 where head, arms and hands were seen (on average), so that the input's upper body stays."""
    ids = [names.index(n) for n in _UPPER if n in names]
    if not ids:
        return np.zeros(len(confidence))
    on = confidence[:, ids].mean(1) > seen
    if shortest > 1 and not on.all():  # a few seen frames among unseen ones say little
        padded = np.pad(on, shortest, mode="edge")
        on = binary_opening(padded, np.ones(shortest))[shortest:-shortest]
    return ramp(on, RAMP_S * fps)


def _path(offset: np.ndarray, foot: np.ndarray, height: np.ndarray, fps: float) -> np.ndarray:
    """What is added to a variant's foot path (T, 3) to bring it below the input's hips.

    ``offset`` (T, 3) is input hips minus variant hips: added whole, it gives the variant's leg as
    seen from the hips. A standing foot must not follow the hips, so it is constant while the foot
    stands, and its vertical part is dropped near the floor. ``height`` is the foot above standing.
    """
    out = offset.copy()
    out[:, 1] *= np.clip((height - 0.05) / 0.15, 0.0, 1.0)
    speed = np.linalg.norm(np.diff(foot[:, [0, 2]], axis=0), axis=1) * fps
    slow = np.zeros(len(foot), bool)
    slow[1:] |= speed < PLANTED_SPEED
    slow[:-1] |= speed < PLANTED_SPEED
    standing = slow & (height < PLANTED_HEIGHT)
    if not standing.any():
        return out
    fix = np.zeros_like(out)
    runs, count = label(standing)
    for run in range(1, count + 1):
        fix[runs == run] = out[runs == run].mean(0) - out[runs == run]
    at, frames = np.flatnonzero(standing), np.arange(len(foot))
    nearby = np.stack([np.interp(frames, at, fix[at, k]) for k in range(3)], 1)
    return out + nearby * ramp(standing, LOCK_S * fps)[:, None]


def _world(motion: Motion) -> np.ndarray:
    world = np.empty_like(motion.rotations, dtype=np.float64)
    world[:, 0] = motion.rotations[:, 0]
    for j in range(1, len(motion.parents)):
        world[:, j] = world[:, motion.parents[j]] @ motion.rotations[:, j]
    return world


def _slerp(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """(N, 3, 3) rotations between ``a`` (weight 0) and ``b`` (weight 1)."""
    step = Rotation.from_matrix(np.swapaxes(a, -1, -2) @ b).as_rotvec() * weight[:, None]
    return a @ Rotation.from_rotvec(step).as_matrix()


def _piece(motion: Motion, start: int, end: int) -> Motion:
    return replace(motion, rotations=motion.rotations[start:end], root_positions=motion.root_positions[start:end])


def compose(motion: Motion, full: Motion, variant_rotations: np.ndarray, variant_root: np.ndarray,
            span: tuple[int, int], keep: np.ndarray, edge: np.ndarray,
            pinned: dict[str, tuple[np.ndarray, np.ndarray]]) -> Motion:
    """``full`` (the whole variant spliced into ``motion``), with the input's upper body kept.

    ``keep`` (span frames) is how much of the input's hips and upper body stays, ``edge`` how much of
    the variant the span takes near its borders, ``pinned`` (weight, position) of the hands and feet
    with a contact: the arm of such a hand is the variant's, and ends at the contact. Where ``keep`` is 0 the result is ``full``; where it is 1 the hips and everything above
    are the input's and the legs reach for the variant's feet.
    """
    if not keep.any():
        return full
    start, end = span
    names = [str(n) for n in motion.joint_names]
    legs = [[names.index(side + part) for part in ("Leg", "Shin", "Foot")] for side in ("Left", "Right")]
    leg_joints = [i for i, n in enumerate(names) if n.startswith(("Left", "Right"))
                  and n.removeprefix("Left").removeprefix("Right") in ("Leg", "Shin", "Foot", "ToeBase", "ToeEnd")]
    old, mixed = _piece(motion, start, end), _piece(full, start, end)
    variant = replace(motion, rotations=variant_rotations, root_positions=variant_root)

    rotations = mixed.rotations.astype(np.float64)
    none = np.zeros(end - start), np.zeros((end - start, 3))
    arms = {side + part: pinned.get(side + "Hand", none)[0]
            for side in ("Left", "Right") for part in ("Shoulder", "Arm", "ForeArm", "Hand")}
    for j in range(len(names)):
        if j not in leg_joints:
            rotations[:, j] = _slerp(mixed.rotations[:, j], old.rotations[:, j], keep * (1 - arms.get(names[j], 0)))
    root = mixed.root_positions + (old.root_positions - mixed.root_positions) * keep[:, None]
    out = replace(motion, rotations=rotations, root_positions=root)

    at_old, at_full, at_variant, at_out = (joint_positions(m) for m in (old, mixed, variant, out))
    world_old, world_full, world_variant, world_out = (_world(m) for m in (old, mixed, variant, out))
    offset = at_old[:, 0] - at_variant[:, 0]
    floor = motion.rest_positions[:, 1].min()

    for hip, knee, ankle in legs:
        upper = np.linalg.norm(motion.rest_positions[knee] - motion.rest_positions[hip])
        lower = np.linalg.norm(motion.rest_positions[ankle] - motion.rest_positions[knee])
        side = names[ankle].removesuffix("Foot")
        soles = [i for i in (ankle, *(names.index(side + p) for p in ("ToeBase", "ToeEnd") if side + p in names))]
        free = 1.0 - pinned.get(side + "Foot", none)[0]  # a foot on a contact stays there
        height = at_variant[:, ankle, 1] - (motion.rest_positions[ankle, 1] - floor)
        goal = at_variant[:, ankle] + _path(offset, at_variant[:, ankle], height, motion.fps) * free[:, None]
        goal = at_old[:, ankle] + (goal - at_old[:, ankle]) * edge[:, None]
        goal = at_full[:, ankle] + (goal - at_full[:, ankle]) * keep[:, None]
        foot = _slerp(world_full[:, ankle], _slerp(world_old[:, ankle], world_variant[:, ankle], edge), keep)
        for t in np.flatnonzero(keep > 0):
            target, origin = goal[t].copy(), at_out[t, hip]
            # no sole under the floor
            rigid = foot[t] @ world_full[t, ankle].T
            sole = min(target[1] + (rigid @ (at_full[t, j] - at_full[t, ankle]))[1]
                       - (motion.rest_positions[j, 1] - floor) for j in soles)
            # near the borders of the span, a sole that the input already had under the floor may stay there,
            # or the lift would start at once and the knee would jump
            under = max(-min(at_old[t, j, 1] - (motion.rest_positions[j, 1] - floor) for j in soles), 0.0)
            target[1] += keep[t] * max(-sole - (1 - edge[t]) * under, 0.0)
            distance = np.linalg.norm(target - origin)
            # a reach that the input already had is never shortened
            length = upper + lower
            had = np.linalg.norm(at_old[t, ankle] - at_old[t, hip])
            soft = max(SOFT_REACH * length, min(had, length))
            room = max(0.999 * length - soft, 0.0)
            if distance > soft:
                closer = soft + room * np.tanh((distance - soft) / max(room, 1e-9))
                target = origin + (target - origin) * (1 - keep[t] * (1 - closer / distance))
            forward = unit(world_out[t, 0][:, 2])
            thigh, shin = solve_leg(upper, lower, origin, target, at_full[t, [hip, knee, ankle]],
                                    world_full[t, hip], world_full[t, knee], forward, 0.01 * keep[t])
            rotations[t, hip] = world_out[t, motion.parents[hip]].T @ thigh
            rotations[t, knee] = thigh.T @ shin
            rotations[t, ankle] = shin.T @ foot[t]

    for side in ("Left", "Right"):
        chain = [side + part for part in ("Arm", "ForeArm", "Hand")]
        weight, goal = pinned.get(side + "Hand", none)
        weight = weight * edge
        if not all(n in names for n in chain) or not weight.any():
            continue
        arm, elbow, hand = (names.index(n) for n in chain)
        upper = np.linalg.norm(motion.rest_positions[elbow] - motion.rest_positions[arm])
        lower = np.linalg.norm(motion.rest_positions[hand] - motion.rest_positions[elbow])
        for t in np.flatnonzero((keep > 0) & (weight > 0)):
            # a straight way from the input's hand to the contact; where the upper body is not kept,
            # the variant is left alone
            line = at_old[t, hand] + (goal[t] - at_old[t, hand]) * weight[t]
            target = at_out[t, hand] + (line - at_out[t, hand]) * min(keep[t] * 2, 1.0)
            if np.linalg.norm(target - at_out[t, hand]) < 1e-4:
                continue
            backward = -unit(world_out[t, 0][:, 2])  # where an elbow goes if the arm was straight
            upper_world, lower_world = solve_leg(upper, lower, at_out[t, arm], target, at_out[t, [arm, elbow, hand]],
                                                 world_out[t, arm], world_out[t, elbow], backward, 0.001)
            rotations[t, arm] = world_out[t, motion.parents[arm]].T @ upper_world
            rotations[t, elbow] = upper_world.T @ lower_world
            rotations[t, hand] = lower_world.T @ world_out[t, hand]

    new_rotations, new_root = full.rotations.copy(), full.root_positions.copy()
    touched = keep > 0
    new_rotations[start:end][touched] = rotations[touched]
    new_root[start:end][touched] = root[touched]
    return replace(full, rotations=new_rotations, root_positions=new_root)

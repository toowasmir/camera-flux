"""Clip composition and loop diagnostics: seams, extensions and joins on the CPU.

Everything here is deterministic. Kimodo is used only when its weights are present and the
skeleton is SOMA; otherwise a smooth CPU continuation/bridge is used.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from camera_flux.types import CameraFluxError, Motion, joint_positions

MODEL_FPS = 30.0
MAX_EXTEND_S = 8.0
MAX_GUIDE_S = 8.0
MAX_TRANSITION_S = 3.0
BLEND_S = 0.2
CONTEXT_30 = 60  # up to 2.0 s of 30-fps context on each side of a Kimodo seam
KEY_STEP_30 = 8
CPU_ROOT_TAU_S = 0.15  # rapid ~0.25 s horizontal root deceleration on CPU
CPU_ROT_TAU_S = 0.12  # gentle ~0.20 s angular velocity settling on CPU
CPU_EFFECTOR_BELL_S = 0.35  # smooth temporal bell window around a CPU effector target
MAX_SETTLE_RAD = 0.25  # soft cap (~14.3 deg) on cumulative CPU angular settling
PLANTED_HEIGHT_M = 0.04
PLANTED_SPEED_MPS = 0.15
GUIDE_EFFECTORS = ("LeftHand", "RightHand", "LeftFoot", "RightFoot")

# The SOMA30 joint names (see camera_flux/_vendor/kimodo/skeleton.py); kept here so that
# skeleton checks do not need torch.
_SOMA_NAMES = (
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd",
    "RightHandMiddleEnd", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin",
    "RightFoot", "RightToeBase",
)

_SEAM_KEYS = ("joint_gap_mean_cm", "joint_gap_max_cm", "root_y_gap_cm", "root_xz_gap_cm", "rot_gap_max_deg")


def _ease(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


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


def _strict_foot_ids(motion: Motion) -> list[int]:
    return [j for j, name in enumerate(motion.joint_names) if "Foot" in str(name) or "Toe" in str(name)]


def _foot_ids(motion: Motion) -> list[int]:
    feet = _strict_foot_ids(motion)
    return feet if feet else list(range(len(motion.joint_names)))


def _lowest_foot_y(motion: Motion, positions: np.ndarray) -> float:
    return float(positions[:, _foot_ids(motion), 1].min())


def _frame_lowest_foot_y(motion: Motion, frame_index: int) -> float:
    sl = slice(frame_index, frame_index + 1) if frame_index >= 0 else slice(len(motion.rotations) - 1, len(motion.rotations))
    piece = replace(motion, rotations=motion.rotations[sl], root_positions=motion.root_positions[sl])
    return _lowest_foot_y(motion, joint_positions(piece))


def _clamp_extension_floor(
    motion: Motion,
    span_rot: np.ndarray,
    span_root: np.ndarray,
    boundary_lowest: float,
    *,
    seam_at_end: bool,
) -> np.ndarray:
    """Keep generated extension frames at or above y = 0 without snapping if the seam frame was slightly under."""
    if len(span_root) == 0:
        return span_root
    temp = replace(motion, rotations=span_rot, root_positions=span_root)
    lowest = joint_positions(temp)[:, _foot_ids(motion), 1].min(axis=1)
    under = max(0.0, -float(boundary_lowest))
    if under > 0.0:
        n = len(span_root)
        dist = np.arange(n, 0, -1, dtype=np.float64) if seam_at_end else np.arange(1, n + 1, dtype=np.float64)
        ramp_n = max(2.0, round(BLEND_S * float(motion.fps)))
        allow = under * (1.0 - _ease(np.clip(dist / ramp_n, 0.0, 1.0)))
    else:
        allow = 0.0
    lift = np.maximum(0.0, -lowest - allow)
    if np.any(lift > 1e-12):
        span_root = span_root.copy()
        span_root[:, 1] += lift
    return span_root


def _check_motion(motion: object) -> Motion:
    if not isinstance(motion, Motion):
        raise CameraFluxError("Expected a Motion object.")
    if len(motion.rotations) < 1:
        raise CameraFluxError("Motion must have at least one frame.")
    return motion


def _check_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise CameraFluxError("seed must be an integer.")
    return int(seed)


# ---------------------------------------------------------------------------
# Seam diagnostics


def loop_seam_error(motion: Motion) -> dict[str, float]:
    """How badly the last frame differs from the first (root-XZ aligned for joint gaps)."""
    if not isinstance(motion, Motion):
        raise CameraFluxError("Expected a Motion object.")
    frames = len(motion.rotations)
    if frames < 2:
        return {key: 0.0 for key in _SEAM_KEYS}
    positions = joint_positions(motion)
    root = motion.root_positions
    offset = root[-1, [0, 2]] - root[0, [0, 2]]
    last = positions[-1].copy()
    last[:, 0] -= offset[0]
    last[:, 2] -= offset[1]
    gaps = np.linalg.norm(last - positions[0], axis=1) * 100.0
    rel = np.swapaxes(motion.rotations[0], -1, -2) @ motion.rotations[-1]
    cos = (np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0
    angles = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return {
        "joint_gap_mean_cm": float(gaps.mean()),
        "joint_gap_max_cm": float(gaps.max()),
        "root_y_gap_cm": float(abs(root[-1, 1] - root[0, 1]) * 100.0),
        "root_xz_gap_cm": float(np.linalg.norm(offset) * 100.0),
        "rot_gap_max_deg": float(angles.max()),
    }


# ---------------------------------------------------------------------------
# Shared sampling / geometry helpers


def _sample(rotations: np.ndarray, root: np.ndarray, samples: np.ndarray):
    """Rotations and root positions at fractional frame indices (SLERP + linear)."""
    rotations = np.asarray(rotations, dtype=np.float64)
    root = np.asarray(root, dtype=np.float64)
    n = len(root)
    samples = np.clip(np.asarray(samples, dtype=np.float64), 0.0, max(n - 1, 0))
    if n == 1:
        index = np.zeros(len(samples), dtype=int)
        return rotations[index].copy(), root[index].copy()
    low = np.clip(np.floor(samples + 1e-9).astype(int), 0, n - 1)
    high = np.minimum(low + 1, n - 1)
    mix = np.clip(samples - low, 0.0, 1.0)
    mix[mix < 1e-9] = 0.0
    joints = rotations.shape[1]
    a = Rotation.from_matrix(rotations[low].reshape(-1, 3, 3))
    b = Rotation.from_matrix(rotations[high].reshape(-1, 3, 3))
    step = (a.inv() * b).as_rotvec() * np.repeat(mix, joints)[:, None]
    out_rot = _orthonormalize((a * Rotation.from_rotvec(step)).as_matrix().reshape(len(samples), joints, 3, 3))
    out_root = root[low] * (1.0 - mix[:, None]) + root[high] * mix[:, None]
    return out_rot, out_root


def _resample_arrays(rotations: np.ndarray, root: np.ndarray, source_fps: float, target_fps: float):
    frames = len(rotations)
    count = max(1, int(round(frames / float(source_fps) * float(target_fps))))
    if count == 1 or frames == 1:
        times = np.zeros(count, dtype=np.float64)
    else:
        times = np.linspace(0.0, frames - 1.0, count)
    return _sample(rotations, root, times)


def _resample_motion(motion: Motion, fps: float) -> Motion:
    if float(motion.fps) == float(fps):
        return motion
    rotations, root = _resample_arrays(motion.rotations, motion.root_positions, motion.fps, fps)
    return replace(motion, fps=float(fps), rotations=rotations, root_positions=root)


def _decay(n: int, fps: float = MODEL_FPS, tau_s: float = CPU_ROOT_TAU_S) -> np.ndarray:
    """Rapid physical time-constant + cosine decay factors (1 near seam, exact 0 at outer end)."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    u = np.array([0.5], dtype=np.float64) if n == 1 else np.arange(1, n + 1, dtype=np.float64) / n
    dt = np.arange(1, n + 1, dtype=np.float64) / max(float(fps), 1e-6)
    return 0.5 * (1.0 + np.cos(np.pi * u)) * np.exp(-dt / tau_s)


def _apply_rotation_delta(rotations: np.ndarray, delta_vec: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Left-multiply each frame by exp(weight * delta_vec) per joint."""
    joints = rotations.shape[1]
    step = weights[:, None, None] * delta_vec[None, :, :]
    correction = Rotation.from_rotvec(step.reshape(-1, 3)).as_matrix().reshape(len(rotations), joints, 3, 3)
    return _orthonormalize(correction @ rotations)


def _delta_between(first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Rotation vectors of first @ last^T per joint: the correction taking last onto first."""
    delta = first @ np.swapaxes(last, -1, -2)
    joints = first.shape[0]
    return Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec().reshape(joints, 3)


def _soft_cap_rotvec(vecs: np.ndarray, limit_rad: float = MAX_SETTLE_RAD) -> np.ndarray:
    """Smoothly cap rotation vector magnitudes via tanh so extrapolated limbs never over-rotate."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    scale = np.where(norms > 1e-12, limit_rad * np.tanh(norms / limit_rad) / safe, 1.0)
    return vecs * scale


def _boundary_planted(motion: Motion, pair_rot: np.ndarray, pair_root: np.ndarray, at_index: int) -> tuple[bool, list[int]]:
    """Detect whether a foot is planted on the floor at the boundary frame and which joints belong to planted legs."""
    feet = _strict_foot_ids(motion)
    if not feet:
        return False, []
    pair = replace(motion, rotations=pair_rot, root_positions=pair_root)
    pos = joint_positions(pair)
    floor_rest = float(motion.rest_positions[:, 1].min())
    names = [str(n) for n in motion.joint_names]
    planted_any = False
    locked: set[int] = set()
    for j in feet:
        rest_h = float(motion.rest_positions[j, 1]) - floor_rest
        height = float(pos[at_index, j, 1]) - rest_h
        speed = float(np.linalg.norm(pos[1, j, [0, 2]] - pos[0, j, [0, 2]])) * float(motion.fps)
        if height < PLANTED_HEIGHT_M and speed < PLANTED_SPEED_MPS:
            planted_any = True
            locked.add(0)
            locked.add(j)
            name = names[j]
            for side in ("Left", "Right"):
                if name.startswith(side):
                    for part in ("Leg", "Shin", "Foot", "ToeBase", "ToeEnd"):
                        if side + part in names:
                            locked.add(names.index(side + part))
    return planted_any, sorted(locked)


# ---------------------------------------------------------------------------
# Optional Kimodo path


def _weights_present(weights_dir: Path) -> bool:
    try:
        entries = json.loads(
            (Path(__file__).parent / "fill" / "weights.json").read_text(encoding="utf-8")
        )
    except Exception:
        return False
    try:
        for entry in entries:
            path = Path(weights_dir) / entry["path"]
            if not path.is_file() or path.stat().st_size != entry["size"]:
                return False
    except Exception:
        return False
    return True


def _is_soma(motion: Motion) -> bool:
    names = {str(n) for n in motion.joint_names}
    return all(name in names for name in _SOMA_NAMES)


def _kimodo_ready(motion: Motion, weights_dir: Path | None) -> bool:
    return weights_dir is not None and _weights_present(weights_dir) and _is_soma(motion)


def _try_kimodo_extend(
    motion: Motion, n_before: int, n_after: int, weights_dir: Path, seed: int
) -> Motion | None:
    try:
        from camera_flux.fill import _model

        fps = float(motion.fps)
        frames = len(motion.rotations)
        step = fps / MODEL_FPS
        n_b30 = max(1, int(round(n_before / fps * MODEL_FPS))) if n_before else 0
        n_a30 = max(1, int(round(n_after / fps * MODEL_FPS))) if n_after else 0
        if n_b30 + n_a30 == 0 or n_b30 >= _model.MAX_FRAMES or n_a30 >= _model.MAX_FRAMES:
            return None

        avail_30 = 1 if frames <= 1 else int(np.floor((frames - 1) / step)) + 1
        names = [str(n) for n in motion.joint_names]
        low_0 = _frame_lowest_foot_y(motion, 0) if n_before else 0.0
        low_last = _frame_lowest_foot_y(motion, -1) if n_after else 0.0

        prefix_rot = motion.rotations[:0]
        prefix_root = motion.root_positions[:0]
        suffix_rot = motion.rotations[:0]
        suffix_root = motion.root_positions[:0]

        model = _model.load(Path(weights_dir))
        try:
            if n_before:
                ctx_b = min(CONTEXT_30, _model.MAX_FRAMES - n_b30, max(1, avail_30))
                b_times = np.arange(ctx_b, dtype=np.float64) * step
                ctx_rot, ctx_root = _sample(motion.rotations, motion.root_positions, b_times)
                ctx_rot[0] = motion.rotations[0]
                ctx_root[0] = motion.root_positions[0]

                ctx_motion = replace(motion, fps=MODEL_FPS, rotations=ctx_rot, root_positions=ctx_root)
                init_b = _cpu_extend(ctx_motion, n_b30, 0)
                total_b = n_b30 + ctx_b
                hidden_b = np.zeros(total_b, dtype=bool)
                hidden_b[:n_b30] = True
                seen_b = [n_b30, min(total_b - 1, n_b30 + 1)] + list(range(n_b30, total_b, KEY_STEP_30)) + [total_b - 1]
                keyframes_b = sorted({k for k in seen_b if n_b30 <= k < total_b})

                out_rot_b, out_root_b = model.generate(
                    names, motion.rest_positions, init_b.rotations, init_b.root_positions,
                    hidden_b, keyframes_b, {}, seed=seed, variants=1,
                )
                gen_rot_b = np.asarray(out_rot_b[0], dtype=np.float64)
                gen_root_b = np.asarray(out_root_b[0], dtype=np.float64)

                # Exact C2 seam matching at index seam = n_b30 (which corresponds to clip frame 0).
                seam = n_b30
                dvec = _delta_between(motion.rotations[0], gen_rot_b[seam])
                droot = motion.root_positions[0] - gen_root_b[seam]
                dist = seam - np.arange(seam + 1, dtype=np.float64)
                decay_span = min(max(float(n_b30), 15.0), 45.0)
                w = 1.0 - _ease(np.clip(dist / decay_span, 0.0, 1.0))

                head_rot = _apply_rotation_delta(gen_rot_b[: seam + 1], dvec, w)
                head_rot[-1] = motion.rotations[0]
                head_root = gen_root_b[: seam + 1] + w[:, None] * droot[None, :]
                head_root[-1] = motion.root_positions[0]

                idx = np.clip(seam - np.arange(n_before, 0, -1, dtype=np.float64) * (MODEL_FPS / fps), 0.0, float(seam))
                prefix_rot, prefix_root = _sample(head_rot, head_root, idx)
                prefix_root = _clamp_extension_floor(motion, prefix_rot, prefix_root, low_0, seam_at_end=True)

            if n_after:
                ctx_a = min(CONTEXT_30, _model.MAX_FRAMES - n_a30, max(1, avail_30))
                a_times = (frames - 1) - np.arange(ctx_a - 1, -1, -1, dtype=np.float64) * step
                ctx_rot, ctx_root = _sample(motion.rotations, motion.root_positions, a_times)
                ctx_rot[-1] = motion.rotations[-1]
                ctx_root[-1] = motion.root_positions[-1]

                ctx_motion = replace(motion, fps=MODEL_FPS, rotations=ctx_rot, root_positions=ctx_root)
                init_a = _cpu_extend(ctx_motion, 0, n_a30)
                total_a = ctx_a + n_a30
                seam = ctx_a - 1
                hidden_a = np.zeros(total_a, dtype=bool)
                hidden_a[ctx_a:] = True
                seen_a = list(range(0, ctx_a, KEY_STEP_30)) + [max(0, seam - 1), seam]
                keyframes_a = sorted({k for k in seen_a if 0 <= k < ctx_a})

                out_rot_a, out_root_a = model.generate(
                    names, motion.rest_positions, init_a.rotations, init_a.root_positions,
                    hidden_a, keyframes_a, {}, seed=seed + (1 if n_before else 0), variants=1,
                )
                gen_rot_a = np.asarray(out_rot_a[0], dtype=np.float64)
                gen_root_a = np.asarray(out_root_a[0], dtype=np.float64)

                # Exact C2 seam matching at index seam = ctx_a - 1 (which corresponds to clip frame frames - 1).
                dvec = _delta_between(motion.rotations[-1], gen_rot_a[seam])
                droot = motion.root_positions[-1] - gen_root_a[seam]
                dist = np.arange(n_a30 + 1, dtype=np.float64)
                decay_span = min(max(float(n_a30), 15.0), 45.0)
                w = 1.0 - _ease(np.clip(dist / decay_span, 0.0, 1.0))

                tail_rot = _apply_rotation_delta(gen_rot_a[seam:], dvec, w)
                tail_rot[0] = motion.rotations[-1]
                tail_root = gen_root_a[seam:] + w[:, None] * droot[None, :]
                tail_root[0] = motion.root_positions[-1]

                idx = np.clip(np.arange(1, n_after + 1, dtype=np.float64) * (MODEL_FPS / fps), 0.0, float(n_a30))
                suffix_rot, suffix_root = _sample(tail_rot, tail_root, idx)
                suffix_root = _clamp_extension_floor(motion, suffix_rot, suffix_root, low_last, seam_at_end=False)
        finally:
            model.close()

        rotations = np.concatenate([prefix_rot, motion.rotations, suffix_rot], axis=0)
        root = np.concatenate([prefix_root, motion.root_positions, suffix_root], axis=0)
        return replace(motion, rotations=rotations, root_positions=root)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Extension


def _check_seconds(value: object, name: str) -> float:
    number = 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CameraFluxError(f"{name} must be a number from 0 to {MAX_EXTEND_S:g} seconds.")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise CameraFluxError(f"{name} must be a number from 0 to {MAX_EXTEND_S:g} seconds.") from None
    if not np.isfinite(number) or not 0.0 <= number <= MAX_EXTEND_S:
        raise CameraFluxError(f"{name} must be a number from 0 to {MAX_EXTEND_S:g} seconds.")
    return number


def _cpu_extend(motion: Motion, n_before: int, n_after: int) -> Motion:
    rotations = motion.rotations.astype(np.float64)
    root = motion.root_positions.astype(np.float64)
    frames = len(rotations)
    joints = rotations.shape[1]
    fps = float(motion.fps)
    prefix_rot = np.empty((n_before,) + rotations.shape[1:], dtype=np.float64)
    prefix_root = np.empty((n_before, 3), dtype=np.float64)
    suffix_rot = np.empty((n_after,) + rotations.shape[1:], dtype=np.float64)
    suffix_root = np.empty((n_after, 3), dtype=np.float64)

    if n_before:
        if frames >= 2:
            planted, locked = _boundary_planted(motion, rotations[:2], root[:2], 0)
            velocity = np.zeros(2) if planted else (root[1, [0, 2]] - root[0, [0, 2]])
            rel = np.swapaxes(rotations[0], -1, -2) @ rotations[1]
            omega = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(joints, 3)
            if locked:
                omega[locked] = 0.0
        else:
            velocity = np.zeros(2)
            omega = np.zeros((joints, 3), dtype=np.float64)

        root_decay = _decay(n_before, fps, CPU_ROOT_TAU_S)
        disp = np.cumsum(root_decay[:, None] * velocity[None, :], axis=0)
        distance = np.arange(n_before, 0, -1)
        prefix_root[:, 0] = root[0, 0] - disp[distance - 1, 0]
        prefix_root[:, 2] = root[0, 2] - disp[distance - 1, 1]
        prefix_root[:, 1] = root[0, 1]

        if np.any(np.abs(omega) > 1e-12):
            rot_decay = _decay(n_before, fps, CPU_ROT_TAU_S)
            cum_rot = _soft_cap_rotvec(np.cumsum(rot_decay)[:, None, None] * omega[None, :, :])
            ordered = -cum_rot[distance - 1]
            step_mat = Rotation.from_rotvec(ordered.reshape(-1, 3)).as_matrix().reshape(n_before, joints, 3, 3)
            prefix_rot[:] = _orthonormalize(rotations[0][None] @ step_mat)
        else:
            prefix_rot[:] = rotations[0][None]

        low_0 = _frame_lowest_foot_y(motion, 0)
        prefix_root = _clamp_extension_floor(motion, prefix_rot, prefix_root, low_0, seam_at_end=True)

    if n_after:
        if frames >= 2:
            planted, locked = _boundary_planted(motion, rotations[-2:], root[-2:], 1)
            velocity = np.zeros(2) if planted else (root[-1, [0, 2]] - root[-2, [0, 2]])
            rel = np.swapaxes(rotations[-2], -1, -2) @ rotations[-1]
            omega = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(joints, 3)
            if locked:
                omega[locked] = 0.0
        else:
            velocity = np.zeros(2)
            omega = np.zeros((joints, 3), dtype=np.float64)

        root_decay = _decay(n_after, fps, CPU_ROOT_TAU_S)
        disp = np.cumsum(root_decay[:, None] * velocity[None, :], axis=0)
        suffix_root[:, 0] = root[-1, 0] + disp[:, 0]
        suffix_root[:, 2] = root[-1, 2] + disp[:, 1]
        suffix_root[:, 1] = root[-1, 1]

        if np.any(np.abs(omega) > 1e-12):
            rot_decay = _decay(n_after, fps, CPU_ROT_TAU_S)
            cum_rot = _soft_cap_rotvec(np.cumsum(rot_decay)[:, None, None] * omega[None, :, :])
            step_mat = Rotation.from_rotvec(cum_rot.reshape(-1, 3)).as_matrix().reshape(n_after, joints, 3, 3)
            suffix_rot[:] = _orthonormalize(rotations[-1][None] @ step_mat)
        else:
            suffix_rot[:] = rotations[-1][None]

        low_last = _frame_lowest_foot_y(motion, -1)
        suffix_root = _clamp_extension_floor(motion, suffix_rot, suffix_root, low_last, seam_at_end=False)

    all_rot = np.concatenate([prefix_rot, rotations, suffix_rot], axis=0)
    all_root = np.concatenate([prefix_root, root, suffix_root], axis=0)
    return replace(motion, rotations=all_rot, root_positions=all_root)


def extend_motion(
    motion: Motion,
    *,
    before_s: float = 0.0,
    after_s: float = 0.0,
    weights_dir: Path | None = None,
    seed: int = 0,
) -> Motion:
    """Extend the start and/or end of a clip by up to 8 seconds each."""
    motion = _check_motion(motion)
    before_s = _check_seconds(before_s, "before_s")
    after_s = _check_seconds(after_s, "after_s")
    seed = _check_seed(seed)
    if before_s == 0.0 and after_s == 0.0:
        return motion
    n_before = int(round(before_s * motion.fps))
    n_after = int(round(after_s * motion.fps))
    if n_before == 0 and n_after == 0:
        return motion
    if _kimodo_ready(motion, weights_dir):
        made = _try_kimodo_extend(motion, n_before, n_after, Path(weights_dir), seed)
        if made is not None:
            return made
    return _cpu_extend(motion, n_before, n_after)


# ---------------------------------------------------------------------------
# Joining


def _heading_yaw(root_rotation: np.ndarray) -> float:
    forward = root_rotation @ np.array([0.0, 0.0, 1.0])
    if float(np.hypot(forward[0], forward[2])) >= 1e-3:
        return float(np.arctan2(forward[0], forward[2]))
    right = root_rotation @ np.array([1.0, 0.0, 0.0])
    return float(np.arctan2(-right[2], right[0]))


def _rotation_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _check_transition(value: object) -> float:
    number = 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CameraFluxError(f"transition_s must be a number from 0 to {MAX_TRANSITION_S:g} seconds.")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise CameraFluxError(f"transition_s must be a number from 0 to {MAX_TRANSITION_S:g} seconds.") from None
    if not np.isfinite(number) or not 0.0 <= number <= MAX_TRANSITION_S:
        raise CameraFluxError(f"transition_s must be a number from 0 to {MAX_TRANSITION_S:g} seconds.")
    return number


def _align_second(first: Motion, second: Motion, align_heading: bool) -> Motion:
    rotations = second.rotations.astype(np.float64).copy()
    root = second.root_positions.astype(np.float64).copy()
    if align_heading:
        yaw_a = _heading_yaw(first.rotations[-1, 0])
        yaw_b = _heading_yaw(second.rotations[0, 0])
        delta = float(np.arctan2(np.sin(yaw_a - yaw_b), np.cos(yaw_a - yaw_b)))
        yaw_rotation = _rotation_y(delta)
        rotations[:, 0] = _orthonormalize(yaw_rotation @ rotations[:, 0])
        pivot = root[0].copy()
        root = (root - pivot) @ yaw_rotation.T + pivot
    shift = first.root_positions[-1, [0, 2]] - root[0, [0, 2]]
    root[:, 0] += shift[0]
    root[:, 2] += shift[1]
    return replace(second, rotations=rotations, root_positions=root)


def _clamp_bridge_floor(
    first: Motion,
    second: Motion,
    bridge_rot: np.ndarray,
    bridge_root: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Ensure bridge feet stay above y = 0 while smoothly matching any slight boundary sink."""
    temp = replace(first, rotations=bridge_rot, root_positions=bridge_root)
    lowest = joint_positions(temp)[:, _foot_ids(first), 1].min(axis=1)
    under_a = max(0.0, -_frame_lowest_foot_y(first, -1))
    under_b = max(0.0, -_frame_lowest_foot_y(second, 0))
    w = _ease(u)
    allow = (1.0 - w) * under_a + w * under_b
    lift = np.maximum(0.0, -lowest - allow)
    if np.any(lift > 1e-12):
        bridge_root = bridge_root.copy()
        bridge_root[:, 1] += lift
    return bridge_root


def _cpu_bridge(first: Motion, second: Motion, n_bridge: int):
    p0 = first.root_positions[-1].astype(np.float64)
    p1 = second.root_positions[0].astype(np.float64)
    v0 = (
        (first.root_positions[-1] - first.root_positions[-2]).astype(np.float64)
        if len(first.root_positions) >= 2
        else np.zeros(3)
    )
    v1 = (
        (second.root_positions[1] - second.root_positions[0]).astype(np.float64)
        if len(second.root_positions) >= 2
        else np.zeros(3)
    )
    u = np.arange(1, n_bridge + 1, dtype=np.float64) / (n_bridge + 1)
    span = min(float(n_bridge + 1), max(12.0, 0.5 * float(first.fps)))
    m0, m1 = v0 * span, v1 * span
    uu = u[:, None]
    h00 = 2 * uu**3 - 3 * uu**2 + 1
    h10 = uu**3 - 2 * uu**2 + uu
    h01 = -2 * uu**3 + 3 * uu**2
    h11 = uu**3 - uu**2
    bridge_root = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

    last = first.rotations[-1].astype(np.float64)
    following = second.rotations[0].astype(np.float64)
    joints = last.shape[0]
    delta = np.swapaxes(last, -1, -2) @ following
    vec = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec().reshape(joints, 3)
    weight = _ease(u)
    step = weight[:, None, None] * vec[None, :, :]
    bridge_rot = _orthonormalize(
        last[None] @ Rotation.from_rotvec(step.reshape(-1, 3)).as_matrix().reshape(n_bridge, joints, 3, 3)
    )
    bridge_root = _clamp_bridge_floor(first, second, bridge_rot, bridge_root, u)
    return bridge_rot, bridge_root


def _try_kimodo_join(first: Motion, second: Motion, n_bridge: int, weights_dir: Path, seed: int):
    try:
        from camera_flux.fill import _model

        fps = float(first.fps)
        step = fps / MODEL_FPS
        n_bridge_30 = max(2, int(round(n_bridge / fps * MODEL_FPS)))
        max_ctx = min(CONTEXT_30, (_model.MAX_FRAMES - n_bridge_30) // 2)
        if max_ctx < 1:
            return None

        t_a = len(first.rotations)
        t_b = len(second.rotations)
        a_avail = 1 if t_a <= 1 else int(np.floor((t_a - 1) / step)) + 1
        b_avail = 1 if t_b <= 1 else int(np.floor((t_b - 1) / step)) + 1
        a_count = min(max_ctx, max(1, a_avail))
        b_count = min(max_ctx, max(1, b_avail))

        a_times = (t_a - 1) - np.arange(a_count - 1, -1, -1, dtype=np.float64) * step
        b_times = np.arange(b_count, dtype=np.float64) * step
        a_rot, a_root = _sample(first.rotations, first.root_positions, a_times)
        b_rot, b_root = _sample(second.rotations, second.root_positions, b_times)
        a_rot[-1] = first.rotations[-1]
        a_root[-1] = first.root_positions[-1]
        b_rot[0] = second.rotations[0]
        b_root[0] = second.root_positions[0]

        total = a_count + n_bridge_30 + b_count
        names = [str(n) for n in first.joint_names]
        joints = len(names)
        canvas_rot = np.empty((total, joints, 3, 3), dtype=np.float64)
        canvas_root = np.empty((total, 3), dtype=np.float64)
        a_last = a_count - 1
        b_first = a_count + n_bridge_30
        canvas_rot[:a_count] = a_rot
        canvas_root[:a_count] = a_root
        canvas_rot[b_first:] = b_rot
        canvas_root[b_first:] = b_root

        hidden = np.zeros(total, dtype=bool)
        hidden[a_count:b_first] = True
        fill = _cpu_bridge(
            replace(first, fps=MODEL_FPS, rotations=a_rot, root_positions=a_root),
            replace(second, fps=MODEL_FPS, rotations=b_rot, root_positions=b_root),
            n_bridge_30,
        )
        canvas_rot[a_count:b_first] = fill[0]
        canvas_root[a_count:b_first] = fill[1]

        seen_a = list(range(0, a_count, KEY_STEP_30)) + [max(0, a_last - 1), a_last]
        seen_b = [b_first, min(total - 1, b_first + 1)] + list(range(b_first, total, KEY_STEP_30)) + [total - 1]
        keyframes = sorted({k for k in (seen_a + seen_b) if 0 <= k < total and not hidden[k]})

        model = _model.load(Path(weights_dir))
        try:
            out_rot, out_root = model.generate(
                names, first.rest_positions, canvas_rot, canvas_root, hidden, keyframes, {},
                seed=seed, variants=1,
            )
        finally:
            model.close()

        gen_rot = np.asarray(out_rot[0], dtype=np.float64)
        gen_root = np.asarray(out_root[0], dtype=np.float64)

        # Exact C2 seam matching across [a_last .. b_first] so u=0 matches first[-1] and u=1 matches second[0].
        drot_start = _delta_between(first.rotations[-1], gen_rot[a_last])
        drot_end = _delta_between(second.rotations[0], gen_rot[b_first])
        droot_start = first.root_positions[-1] - gen_root[a_last]
        droot_end = second.root_positions[0] - gen_root[b_first]

        span_len = n_bridge_30 + 2
        w30 = _ease(np.linspace(0.0, 1.0, span_len))
        corr_vec = (1.0 - w30)[:, None, None] * drot_start[None, :, :] + w30[:, None, None] * drot_end[None, :, :]
        corr_mat = Rotation.from_rotvec(corr_vec.reshape(-1, 3)).as_matrix().reshape(span_len, joints, 3, 3)
        span_rot = _orthonormalize(corr_mat @ gen_rot[a_last : b_first + 1])
        span_rot[0] = first.rotations[-1]
        span_rot[-1] = second.rotations[0]

        span_root = (
            gen_root[a_last : b_first + 1]
            + (1.0 - w30)[:, None] * droot_start[None, :]
            + w30[:, None] * droot_end[None, :]
        )
        span_root[0] = first.root_positions[-1]
        span_root[-1] = second.root_positions[0]

        u = np.arange(1, n_bridge + 1, dtype=np.float64) / (n_bridge + 1)
        samples = u * (n_bridge_30 + 1)
        bridge_rot, bridge_root = _sample(span_rot, span_root, samples)
        bridge_root = _clamp_bridge_floor(first, second, bridge_rot, bridge_root, u)
        return bridge_rot, bridge_root
    except Exception:
        return None


def _join_pair(
    first: Motion,
    second: Motion,
    transition_s: float,
    align_heading: bool,
    weights_dir: Path | None,
    seed: int,
) -> Motion:
    aligned = _align_second(first, second, align_heading)
    if transition_s <= 0.0:
        rotations = np.concatenate([first.rotations, aligned.rotations], axis=0)
        root = np.concatenate([first.root_positions, aligned.root_positions], axis=0)
        return replace(first, rotations=rotations, root_positions=root)
    n_bridge = max(1, int(round(transition_s * first.fps)))
    if n_bridge < 2:
        n_bridge = 2
    bridge = None
    if _kimodo_ready(first, weights_dir) and _kimodo_ready(aligned, weights_dir):
        bridge = _try_kimodo_join(first, aligned, n_bridge, Path(weights_dir), seed)
    if bridge is None:
        bridge = _cpu_bridge(first, aligned, n_bridge)
    bridge_rot, bridge_root = bridge
    rotations = np.concatenate([first.rotations, bridge_rot, aligned.rotations], axis=0)
    root = np.concatenate([first.root_positions, bridge_root, aligned.root_positions], axis=0)
    return replace(first, rotations=rotations, root_positions=root)


def _skeleton_scale(reference: Motion, clip: Motion) -> float:
    """Check rest geometry compatibility and return the root scale for small proportion differences."""
    ref_orientations = np.asarray(reference.rest_orientations, dtype=np.float64)
    clip_orientations = np.asarray(clip.rest_orientations, dtype=np.float64)
    ref_rest = np.asarray(reference.rest_positions, dtype=np.float64)
    clip_rest = np.asarray(clip.rest_positions, dtype=np.float64)
    if (
        ref_orientations.shape != clip_orientations.shape
        or ref_rest.shape != clip_rest.shape
        or not np.allclose(clip_orientations, ref_orientations, atol=1e-2)
    ):
        raise CameraFluxError("Only motions on the same skeleton can be joined.")
    roots = np.flatnonzero(np.asarray(reference.parents) < 0)
    root = int(roots[0]) if len(roots) else 0
    ref_relative = ref_rest - ref_rest[root]
    clip_relative = clip_rest - clip_rest[root]
    if float(np.abs(clip_relative - ref_relative).max(initial=0.0)) > 0.15:
        raise CameraFluxError("Only motions on the same skeleton can be joined.")
    ref_height = float(np.ptp(ref_rest[:, 1]))
    clip_height = float(np.ptp(clip_rest[:, 1]))
    if ref_height < 1e-6 or clip_height < 1e-6:
        ref_height = float(np.linalg.norm(ref_relative, axis=1).max(initial=0.0))
        clip_height = float(np.linalg.norm(clip_relative, axis=1).max(initial=0.0))
    if ref_height < 1e-6 or clip_height < 1e-6:
        return 1.0
    ratio = clip_height / ref_height
    if abs(ratio - 1.0) > 0.15 + 1e-9:
        raise CameraFluxError("Only motions on the same skeleton can be joined.")
    return float(ref_height / clip_height)


def join_motions(
    motions: Sequence[Motion],
    *,
    transition_s: float = 0.35,
    align_heading: bool = True,
    weights_dir: Path | None = None,
    seed: int = 0,
) -> Motion:
    """Join two or more clips into one motion, aligning each clip to the previous one."""
    clips = [_check_motion(m) for m in motions]
    if len(clips) < 2:
        raise CameraFluxError("At least two motions are needed to join them.")
    transition_s = _check_transition(transition_s)
    if not isinstance(align_heading, (bool, np.bool_)):
        raise CameraFluxError("align_heading must be a boolean.")
    seed = _check_seed(seed)
    reference = clips[0]
    prepared = [reference]
    for clip in clips[1:]:
        if not np.array_equal(clip.joint_names, reference.joint_names) or not np.array_equal(
            clip.parents, reference.parents
        ):
            raise CameraFluxError("Only motions on the same skeleton can be joined.")
        scale = _skeleton_scale(reference, clip)
        clip = replace(
            clip,
            root_positions=np.asarray(clip.root_positions, dtype=np.float64) * scale,
            rest_positions=reference.rest_positions,
            rest_orientations=reference.rest_orientations,
        )
        prepared.append(clip)
    fps = float(reference.fps)
    resampled = [reference] + [_resample_motion(clip, fps) for clip in prepared[1:]]
    result = resampled[0]
    for idx, clip in enumerate(resampled[1:]):
        result = _join_pair(result, clip, transition_s, bool(align_heading), weights_dir, seed + idx)
    return result


# ---------------------------------------------------------------------------
# Guided motion editing


def _strict_int_value(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise CameraFluxError(f"{name} must be an integer.")
    return int(value)


def _strict_number(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CameraFluxError(f"{name} must be a finite number.")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise CameraFluxError(f"{name} must be a finite number.") from None
    if not np.isfinite(number):
        raise CameraFluxError(f"{name} must be a finite number.")
    return number


def _strict_vector(value: object, length: int, name: str) -> np.ndarray:
    if (
        isinstance(value, (str, bytes, Mapping))
        or not hasattr(value, "__len__")
        or not hasattr(value, "__iter__")
    ):
        raise CameraFluxError(f"{name} must be a sequence of {length} numbers.")
    try:
        items = list(value)
    except Exception:
        raise CameraFluxError(f"{name} must be a sequence of {length} numbers.") from None
    if len(items) != length:
        raise CameraFluxError(f"{name} must have {length} numbers.")
    return np.array([_strict_number(item, name) for item in items], dtype=np.float64)


def _check_guide_seed(seed: object) -> int:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise CameraFluxError("seed must be a finite integer.")
    value = int(seed)
    try:
        as_float = float(value)
    except OverflowError:
        raise CameraFluxError("seed must be a finite integer.") from None
    if not np.isfinite(as_float):
        raise CameraFluxError("seed must be a finite integer.")
    return value


def _check_edit_span(edit_span: object, frames: int, fps: float) -> tuple[int, int] | None:
    if edit_span is None:
        return None
    if isinstance(edit_span, (str, bytes, Mapping)) or not hasattr(edit_span, "__iter__"):
        raise CameraFluxError("edit_span must be a pair of frame indices (start, end).")
    try:
        parts = list(edit_span)
    except Exception:
        raise CameraFluxError("edit_span must be a pair of frame indices (start, end).") from None
    if len(parts) != 2:
        raise CameraFluxError("edit_span must be a pair of frame indices (start, end).")
    start = _strict_int_value(parts[0], "edit_span start")
    end = _strict_int_value(parts[1], "edit_span end")
    if not (0 <= start < end <= frames):
        raise CameraFluxError("edit_span must satisfy 0 <= start < end <= frame count.")
    if (end - start) / float(fps) > MAX_GUIDE_S + 1e-6:
        raise CameraFluxError(f"edit_span must be at most {MAX_GUIDE_S:g} seconds long.")
    return start, end


def _in_span(frame: int, span: tuple[int, int] | None, what: str) -> None:
    if span is not None and not (span[0] <= frame < span[1]):
        raise CameraFluxError(f"{what} frame {frame} is outside edit_span [{span[0]}, {span[1]}).")


def _check_pin_frames(
    pin_frames: object, frames: int, span: tuple[int, int] | None
) -> list[int]:
    if pin_frames is None:
        return []
    if isinstance(pin_frames, (str, bytes, Mapping)) or not hasattr(pin_frames, "__iter__"):
        raise CameraFluxError("pin_frames must be a sequence of frame indices.")
    result: list[int] = []
    try:
        raw = list(pin_frames)
    except Exception:
        raise CameraFluxError("pin_frames must be a sequence of frame indices.") from None
    for item in raw:
        frame = _strict_int_value(item, "pin_frames")
        if not 0 <= frame < frames:
            raise CameraFluxError(f"pin_frames must be between 0 and {frames - 1}.")
        _in_span(frame, span, "Pinned")
        result.append(frame)
    return sorted(set(result))


def _check_effectors(
    effectors: object, frames: int, span: tuple[int, int] | None
) -> dict[int, dict[str, np.ndarray]]:
    if effectors is None:
        return {}
    if not isinstance(effectors, Mapping):
        raise CameraFluxError("effectors must map frame indices to joint targets.")
    result: dict[int, dict[str, np.ndarray]] = {}
    for raw_frame, targets in effectors.items():
        frame = _strict_int_value(raw_frame, "effectors frame")
        if not 0 <= frame < frames:
            raise CameraFluxError(f"effectors frame must be between 0 and {frames - 1}.")
        _in_span(frame, span, "Effector")
        if not isinstance(targets, Mapping):
            raise CameraFluxError("effectors values must map joint names to 3D targets.")
        slot: dict[str, np.ndarray] = {}
        for joint, target in targets.items():
            if not isinstance(joint, str) or joint not in GUIDE_EFFECTORS:
                raise CameraFluxError(
                    f"effectors joint must be one of {', '.join(GUIDE_EFFECTORS)}."
                )
            slot[joint] = _strict_vector(target, 3, f"effectors {joint} target")
        result[frame] = slot
    return result


def _check_waypoints(
    waypoints: object, frames: int, span: tuple[int, int] | None
) -> dict[int, np.ndarray]:
    if waypoints is None:
        return {}
    if not isinstance(waypoints, Mapping):
        raise CameraFluxError("waypoints must map frame indices to [x, z] targets.")
    result: dict[int, np.ndarray] = {}
    for raw_frame, target in waypoints.items():
        frame = _strict_int_value(raw_frame, "waypoints frame")
        if not 0 <= frame < frames:
            raise CameraFluxError(f"waypoints frame must be between 0 and {frames - 1}.")
        _in_span(frame, span, "Waypoint")
        result[frame] = _strict_vector(target, 2, "waypoints target")
    return result


def _unit_vec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.shape != (3,):
        return np.zeros(3, dtype=np.float64)
    scale = float(np.max(np.abs(v)))
    if not np.isfinite(scale) or scale <= 1e-15:
        return np.zeros(3, dtype=np.float64)
    u = v / scale
    norm = float(np.linalg.norm(u))
    if not np.isfinite(norm) or norm <= 1e-15:
        return np.zeros(3, dtype=np.float64)
    return u / norm


def _turn_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation matrix bringing unit vector ``a`` onto ``b``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if float(np.linalg.norm(a)) <= 1e-12 or float(np.linalg.norm(b)) <= 1e-12:
        return np.eye(3)
    cross = np.cross(a, b)
    sine = float(np.linalg.norm(cross))
    dot = float(np.clip(a @ b, -1.0, 1.0))
    if sine < 1e-12:
        if dot > 0.0:
            return np.eye(3)
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = _unit_vec(helper - a * (helper @ a))
        if not np.any(axis):
            return np.eye(3)
        return Rotation.from_rotvec(axis * np.pi).as_matrix()
    return Rotation.from_rotvec(cross / sine * np.arctan2(sine, dot)).as_matrix()


def _solve_two_bone(
    origin: np.ndarray,
    elbow: np.ndarray,
    end: np.ndarray,
    target: np.ndarray,
    world_upper: np.ndarray,
    world_lower: np.ndarray,
    upper_length: float,
    lower_length: float,
    pole_hint: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    origin = np.asarray(origin, dtype=np.float64)
    elbow = np.asarray(elbow, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    old_axis = _unit_vec(end - origin)
    delta = target - origin
    axis = _unit_vec(delta)
    if not np.any(axis):
        axis = old_axis if np.any(old_axis) else np.array([0.0, -1.0, 0.0])
    raw_dist = float(np.linalg.norm(delta))
    min_reach = abs(upper_length - lower_length) + 1e-6
    max_reach = upper_length + lower_length - 1e-6
    if not np.isfinite(raw_dist):
        distance = max_reach
    else:
        distance = float(np.clip(raw_dist, min_reach, max_reach))
    old_bend = elbow - origin
    old_bend = old_bend - old_axis * (old_bend @ old_axis)
    bend_norm = float(np.linalg.norm(old_bend))
    if bend_norm > 1e-6:
        pole = _turn_vec(old_axis, axis) @ (old_bend / bend_norm)
    else:
        pole = np.asarray(pole_hint, dtype=np.float64)
    pole = pole - axis * (pole @ axis)
    if float(np.linalg.norm(pole)) < 1e-6:
        hint = np.asarray(pole_hint, dtype=np.float64)
        pole = hint - axis * (hint @ axis)
    if float(np.linalg.norm(pole)) < 1e-6:
        helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        pole = helper - axis * (helper @ axis)
    pole = _unit_vec(pole)
    along = (upper_length * upper_length - lower_length * lower_length + distance * distance) / (2.0 * distance)
    perpendicular = float(np.sqrt(max(upper_length * upper_length - along * along, 0.0)))
    new_elbow = origin + along * axis + perpendicular * pole
    new_end = origin + distance * axis
    new_upper = _turn_vec(_unit_vec(elbow - origin), _unit_vec(new_elbow - origin)) @ world_upper
    new_lower = _turn_vec(_unit_vec(end - elbow), _unit_vec(new_end - new_elbow)) @ world_lower
    return new_upper, new_lower


def _world_rotations(rotations: np.ndarray, parents: np.ndarray) -> np.ndarray:
    rotations = np.asarray(rotations, dtype=np.float64)
    out = np.empty_like(rotations)
    out[:, 0] = rotations[:, 0]
    for j in range(1, rotations.shape[1]):
        out[:, j] = out[:, int(parents[j])] @ rotations[:, j]
    return out


def _guide_side(name: str) -> str | None:
    if name.startswith("Left"):
        return "Left"
    if name.startswith("Right"):
        return "Right"
    return None


def _enforce_guide_floor(
    motion: Motion,
    rotations: np.ndarray,
    root: np.ndarray,
    editable: np.ndarray,
    exempt: set[tuple[int, str]],
) -> None:
    """Lift the root vertically so foot joints stay on or above y = 0 (in place)."""
    positions = joint_positions(replace(motion, rotations=rotations, root_positions=root))
    feet = _foot_ids(motion)
    names = [str(n) for n in motion.joint_names]
    for frame in np.flatnonzero(editable):
        frame_index = int(frame)
        lowest = np.inf
        for joint in feet:
            side = _guide_side(names[joint])
            if side is not None and (frame_index, side) in exempt:
                continue
            y = float(positions[frame_index, joint, 1])
            if y < lowest:
                lowest = y
        if np.isfinite(lowest) and lowest < 0.0:
            root[frame_index, 1] += -lowest


def _apply_waypoint_deltas(
    root: np.ndarray,
    editable: np.ndarray,
    pinned: list[int],
    waypoints: dict[int, np.ndarray],
    span: tuple[int, int] | None,
) -> np.ndarray:
    frames = len(root)
    pinned_set = set(pinned)
    waypoint_values: dict[int, np.ndarray] = {}
    for frame, target in waypoints.items():
        if frame in pinned_set:
            continue
        waypoint_values[int(frame)] = np.asarray(target, dtype=np.float64) - root[int(frame), [0, 2]]
    knots: dict[int, np.ndarray] = {}
    whole_clip = span is None or (span[0] == 0 and span[1] == frames)
    if not whole_clip:
        start, end = span
        if start - 1 >= 0:
            knots[start - 1] = np.zeros(2, dtype=np.float64)
        if end < frames:
            knots[end] = np.zeros(2, dtype=np.float64)
    for frame in pinned:
        if 0 <= frame < frames:
            knots[frame] = np.zeros(2, dtype=np.float64)
    for frame, value in waypoint_values.items():
        knots[frame] = value
    if not knots:
        return root
    knot_frames = sorted(knots)
    if len(knot_frames) == 1:
        delta = np.tile(knots[knot_frames[0]], (frames, 1))
    else:
        spline = CubicSpline(
            np.asarray(knot_frames, dtype=np.float64),
            np.stack([knots[f] for f in knot_frames], axis=0),
            axis=0,
            bc_type="natural",
        )
        all_frames = np.arange(frames, dtype=np.float64)
        delta = np.zeros((frames, 2), dtype=np.float64)
        inside = (all_frames >= knot_frames[0]) & (all_frames <= knot_frames[-1])
        if np.any(inside):
            delta[inside] = spline(all_frames[inside])
        delta[all_frames < knot_frames[0]] = knots[knot_frames[0]]
        delta[all_frames > knot_frames[-1]] = knots[knot_frames[-1]]
    delta = delta * editable[:, None]
    out = root.copy()
    out[:, 0] += delta[:, 0]
    out[:, 2] += delta[:, 1]
    return out


def _temporal_delta_field(
    editable: np.ndarray,
    points: dict[int, np.ndarray],
    radius: int,
) -> np.ndarray:
    """C2 local rotation-vector deltas: exact at target frames, smooth bell to zero."""
    frames = len(editable)
    field = np.zeros((frames, 3), dtype=np.float64)
    if not points:
        return field
    segments: list[tuple[int, int]] = []
    index = 0
    while index < frames:
        if not editable[index]:
            index += 1
            continue
        start = index
        while index < frames and editable[index]:
            index += 1
        segments.append((start, index - 1))
    for start, end in segments:
        targets = sorted(f for f in points if start <= f <= end)
        if not targets:
            continue
        knots: dict[int, np.ndarray] = {}
        if targets[0] > start:
            knots[max(start, targets[0] - radius)] = np.zeros(3, dtype=np.float64)
        if targets[-1] < end:
            knots[min(end, targets[-1] + radius)] = np.zeros(3, dtype=np.float64)
        for frame in targets:
            knots[frame] = np.asarray(points[frame], dtype=np.float64)
        knot_frames = sorted(knots)
        if len(knot_frames) == 1:
            field[knot_frames[0]] = knots[knot_frames[0]]
            continue
        spline = CubicSpline(
            np.asarray(knot_frames, dtype=np.float64),
            np.stack([knots[f] for f in knot_frames], axis=0),
            axis=0,
            bc_type="natural",
        )
        eval_frames = np.arange(start, end + 1, dtype=np.float64)
        values = np.zeros((len(eval_frames), 3), dtype=np.float64)
        inside = (eval_frames >= knot_frames[0]) & (eval_frames <= knot_frames[-1])
        if np.any(inside):
            values[inside] = spline(eval_frames[inside])
        field[start : end + 1] = values
    return field


def _apply_effectors(
    motion: Motion,
    rotations: np.ndarray,
    root: np.ndarray,
    editable: np.ndarray,
    effectors: dict[int, dict[str, np.ndarray]],
    fps: float,
) -> np.ndarray:
    names = [str(n) for n in motion.joint_names]
    parents = np.asarray(motion.parents, dtype=int)
    rest = np.asarray(motion.rest_positions, dtype=np.float64)
    world = _world_rotations(rotations, parents)
    positions = joint_positions(replace(motion, rotations=rotations, root_positions=root))
    radius = max(1, int(round(CPU_EFFECTOR_BELL_S * float(fps))))
    result = rotations.copy()
    for joint_name in GUIDE_EFFECTORS:
        targets_by_frame = [
            (int(frame), targets[joint_name])
            for frame, targets in sorted(effectors.items())
            if joint_name in targets and editable[int(frame)]
        ]
        if not targets_by_frame:
            continue
        try:
            end_joint = names.index(joint_name)
        except ValueError:
            raise CameraFluxError(f"The skeleton has no {joint_name} joint.") from None
        lower_joint = int(parents[end_joint])
        if lower_joint < 0:
            raise CameraFluxError(f"The skeleton has no limb chain for {joint_name}.")
        upper_joint = int(parents[lower_joint])
        if upper_joint < 0:
            raise CameraFluxError(f"The skeleton has no limb chain for {joint_name}.")
        upper_length = float(np.linalg.norm(rest[lower_joint] - rest[upper_joint]))
        lower_length = float(np.linalg.norm(rest[end_joint] - rest[lower_joint]))
        if upper_length <= 1e-6 or lower_length <= 1e-6:
            raise CameraFluxError(f"The skeleton has an invalid limb chain for {joint_name}.")
        if joint_name.endswith("Foot"):
            pole_hint = np.array([0.0, 0.0, 1.0])
        else:
            pole_hint = np.array([0.0, -0.35, -1.0])
        points_by_joint: dict[int, dict[int, np.ndarray]] = {
            upper_joint: {},
            lower_joint: {},
            end_joint: {},
        }
        for frame_index, target in targets_by_frame:
            p_upper = positions[frame_index, upper_joint]
            p_lower = positions[frame_index, lower_joint]
            p_end = positions[frame_index, end_joint]
            w_upper = world[frame_index, upper_joint]
            w_lower = world[frame_index, lower_joint]
            w_end = world[frame_index, end_joint]
            new_w_upper, new_w_lower = _solve_two_bone(
                p_upper,
                p_lower,
                p_end,
                target,
                w_upper,
                w_lower,
                upper_length,
                lower_length,
                pole_hint,
            )
            parent_joint = int(parents[upper_joint])
            w_parent = world[frame_index, parent_joint] if parent_joint >= 0 else np.eye(3)
            new_r_upper = w_parent.T @ new_w_upper
            new_r_lower = new_w_upper.T @ new_w_lower
            new_r_end = new_w_lower.T @ w_end
            orig_upper = rotations[frame_index, upper_joint]
            orig_lower = rotations[frame_index, lower_joint]
            orig_end = rotations[frame_index, end_joint]
            points_by_joint[upper_joint][frame_index] = Rotation.from_matrix(
                orig_upper.T @ new_r_upper
            ).as_rotvec()
            points_by_joint[lower_joint][frame_index] = Rotation.from_matrix(
                orig_lower.T @ new_r_lower
            ).as_rotvec()
            points_by_joint[end_joint][frame_index] = Rotation.from_matrix(
                orig_end.T @ new_r_end
            ).as_rotvec()
        for joint_index, points in points_by_joint.items():
            field = _temporal_delta_field(editable, points, radius)
            active = editable & np.any(field != 0.0, axis=1)
            if not np.any(active):
                continue
            step = Rotation.from_rotvec(field[active]).as_matrix()
            result[active, joint_index] = _orthonormalize(
                rotations[active, joint_index] @ step
            )
    return result


def _cpu_guide(
    motion: Motion,
    pinned: list[int],
    effectors: dict[int, dict[str, np.ndarray]],
    waypoints: dict[int, np.ndarray],
    span: tuple[int, int] | None,
) -> Motion:
    frames = len(motion.rotations)
    rotations = motion.rotations.astype(np.float64).copy()
    root = motion.root_positions.astype(np.float64).copy()
    editable = np.ones(frames, dtype=bool)
    if span is not None:
        editable[:] = False
        editable[span[0] : span[1]] = True
    for frame in pinned:
        editable[frame] = False
    if waypoints:
        root = _apply_waypoint_deltas(root, editable, pinned, waypoints, span)
    exempt: set[tuple[int, str]] = set()
    for frame, targets in effectors.items():
        for joint in targets:
            if joint in ("LeftFoot", "RightFoot"):
                exempt.add((int(frame), joint[:-4]))
    if np.any(editable):
        _enforce_guide_floor(motion, rotations, root, editable, exempt)
    if effectors:
        rotations = _apply_effectors(motion, rotations, root, editable, effectors, float(motion.fps))
    if np.any(editable):
        _enforce_guide_floor(motion, rotations, root, editable, exempt)
    out_rotations = motion.rotations.astype(np.float64).copy()
    if np.any(editable):
        out_rotations[editable] = _orthonormalize(rotations[editable])
    if np.any(~editable):
        root[~editable] = motion.root_positions[~editable]
    return replace(motion, rotations=out_rotations, root_positions=root)


def _try_kimodo_guide(
    motion: Motion,
    pinned: list[int],
    effectors: dict[int, dict[str, np.ndarray]],
    waypoints: dict[int, np.ndarray],
    span: tuple[int, int] | None,
    weights_dir: Path,
    seed: int,
) -> Motion | None:
    try:
        from camera_flux.fill import _model

        fps = float(motion.fps)
        frames = len(motion.rotations)
        step = fps / MODEL_FPS
        if step <= 0.0:
            return None
        if span is None:
            start, end = 0, frames
            if frames / fps > MAX_GUIDE_S + 1e-6:
                return None
        else:
            start, end = int(span[0]), int(span[1])
        span_length = end - start
        if span_length <= 2:
            return None
        # Enough 30-fps samples so every clip frame maps inside the hidden span without clamping.
        span_30 = max(2, int(np.ceil((span_length - 1) / step - 1e-9)) + 1)
        if span_30 > _model.MAX_FRAMES:
            return None
        spacing = (span_length - 1) / float(span_30 - 1)
        if spacing <= 1e-12:
            return None
        avail_before = max(0, int(np.floor(start / spacing + 1e-9)))
        avail_after = max(0, int(np.floor((frames - end) / spacing + 1e-9)))
        space = _model.MAX_FRAMES - span_30
        want_before = min(CONTEXT_30, avail_before)
        want_after = min(CONTEXT_30, avail_after)
        ctx_before, ctx_after = want_before, want_after
        if ctx_before + ctx_after > space:
            ctx_before = min(want_before, space // 2 + space % 2)
            ctx_after = min(want_after, space - ctx_before)
            if ctx_before + ctx_after < space:
                ctx_before = min(want_before, space - ctx_after)
        ctx_before = max(0, ctx_before)
        ctx_after = max(0, ctx_after)
        total = ctx_before + span_30 + ctx_after
        if total < 1 or total > _model.MAX_FRAMES:
            return None
        times = np.concatenate([
            start - np.arange(ctx_before, 0, -1, dtype=np.float64) * spacing,
            start + np.arange(span_30, dtype=np.float64) * spacing,
            start + (span_30 + np.arange(ctx_after, dtype=np.float64)) * spacing,
        ])
        canvas_rot, canvas_root = _sample(motion.rotations, motion.root_positions, times)
        hidden = np.zeros(total, dtype=bool)
        span_first = ctx_before
        span_last = ctx_before + span_30
        hidden[span_first:span_last] = True

        def to_model_frame(clip_frame: int) -> int:
            if span_length > 1:
                offset = (
                    (float(clip_frame) - float(start))
                    * float(span_30 - 1)
                    / float(span_length - 1)
                )
            else:
                offset = 0.0
            index = int(np.floor(offset + 0.5))
            return min(max(span_first + index, span_first), span_last - 1)

        keyframes: set[int] = set()
        if ctx_before:
            keyframes.add(0)
            keyframes.update(range(0, ctx_before, KEY_STEP_30))
            keyframes.add(ctx_before - 1)
            if ctx_before >= 2:
                keyframes.add(ctx_before - 2)
        if ctx_after:
            keyframes.add(span_last)
            if span_last + 1 < total:
                keyframes.add(span_last + 1)
            keyframes.update(range(span_last, total, KEY_STEP_30))
            keyframes.add(total - 1)
        for frame in pinned:
            keyframes.add(to_model_frame(frame))
        keyframes_list = sorted(k for k in keyframes if 0 <= k < total)

        eff_30: dict[int, dict[str, np.ndarray]] = {}
        for frame, targets in sorted(effectors.items()):
            slot = eff_30.setdefault(to_model_frame(frame), {})
            for joint, target in targets.items():
                slot[joint] = np.asarray(target, dtype=np.float64)
        wp_30: dict[int, np.ndarray] = {}
        for frame, target in sorted(waypoints.items()):
            wp_30[to_model_frame(frame)] = np.asarray(target, dtype=np.float64)
        names = [str(n) for n in motion.joint_names]
        model = _model.load(Path(weights_dir))
        try:
            if wp_30:
                out_rot, out_root = model.generate(
                    names,
                    motion.rest_positions,
                    canvas_rot,
                    canvas_root,
                    hidden,
                    keyframes_list,
                    eff_30,
                    seed=seed,
                    variants=1,
                    waypoints=wp_30,
                )
            else:
                out_rot, out_root = model.generate(
                    names,
                    motion.rest_positions,
                    canvas_rot,
                    canvas_root,
                    hidden,
                    keyframes_list,
                    eff_30,
                    seed=seed,
                    variants=1,
                )
        finally:
            model.close()
        gen_rot = np.asarray(out_rot[0], dtype=np.float64)
        gen_root = np.asarray(out_root[0], dtype=np.float64)
        if gen_rot.shape != canvas_rot.shape or gen_root.shape != canvas_root.shape:
            return None
        span_rot_src = gen_rot[span_first:span_last]
        span_root_src = gen_root[span_first:span_last]
        sample_idx = np.linspace(0.0, float(span_30 - 1), span_length)
        span_rot, span_root = _sample(span_rot_src, span_root_src, sample_idx)

        orig_rot = motion.rotations.astype(np.float64)
        orig_root = motion.root_positions.astype(np.float64)
        joints = orig_rot.shape[1]
        lock_start = start > 0
        lock_end = end < frames
        drot_start = _delta_between(orig_rot[start], span_rot[0])
        drot_end = _delta_between(orig_rot[end - 1], span_rot[-1])
        droot_start = orig_root[start] - span_root[0]
        droot_end = orig_root[end - 1] - span_root[-1]
        decay = max(1.0, min(float(span_length - 1), 45.0))
        idx = np.arange(span_length, dtype=np.float64)
        decay_start = 1.0 - _ease(np.clip(idx / decay, 0.0, 1.0))
        decay_end = 1.0 - _ease(
            np.clip((span_length - 1 - idx) / decay, 0.0, 1.0)
        )
        if lock_start and lock_end:
            w_start, w_end = decay_start, decay_end
            weight_sum = w_start + w_end
            norm = np.where(weight_sum > 1e-12, 1.0 / np.maximum(weight_sum, 1e-12), 0.0)
            w_start = w_start * norm
            w_end = w_end * norm
        elif lock_start:
            w_start = decay_start
            w_end = np.zeros(span_length, dtype=np.float64)
        elif lock_end:
            w_start = np.zeros(span_length, dtype=np.float64)
            w_end = decay_end
        else:
            w_start = np.zeros(span_length, dtype=np.float64)
            w_end = np.zeros(span_length, dtype=np.float64)
        corr_vec = (
            w_start[:, None, None] * drot_start[None, :, :]
            + w_end[:, None, None] * drot_end[None, :, :]
        )
        corr_mat = Rotation.from_rotvec(corr_vec.reshape(-1, 3)).as_matrix().reshape(
            span_length, joints, 3, 3
        )
        span_rot = _orthonormalize(corr_mat @ span_rot)
        span_root = (
            span_root
            + w_start[:, None] * droot_start[None, :]
            + w_end[:, None] * droot_end[None, :]
        )
        if lock_start:
            span_rot[0] = orig_rot[start]
            span_root[0] = orig_root[start]
        if lock_end:
            span_rot[-1] = orig_rot[end - 1]
            span_root[-1] = orig_root[end - 1]

        span_editable = np.ones(span_length, dtype=bool)
        if lock_start:
            span_editable[0] = False
        if lock_end:
            span_editable[-1] = False
        for frame in pinned:
            if start <= frame < end:
                span_editable[frame - start] = False
        exempt: set[tuple[int, str]] = set()
        for frame, targets in effectors.items():
            if not (start <= frame < end):
                continue
            for joint in targets:
                if joint in ("LeftFoot", "RightFoot"):
                    exempt.add((int(frame - start), joint[:-4]))
        if np.any(span_editable):
            temp_root = span_root.copy()
            temp_rot = span_rot.copy()
            span_motion = replace(motion, rotations=temp_rot, root_positions=temp_root)
            _enforce_guide_floor(span_motion, temp_rot, temp_root, span_editable, exempt)
            span_root = temp_root
            span_rot = temp_rot

        rotations = motion.rotations.astype(np.float64).copy()
        root = motion.root_positions.astype(np.float64).copy()
        rotations[start:end] = span_rot
        root[start:end] = span_root
        return replace(motion, rotations=rotations, root_positions=root)
    except Exception:
        return None


def guide_motion(
    motion: Motion,
    *,
    pin_frames: Sequence[int] = (),
    effectors: dict[int, dict[str, Sequence[float]]] | None = None,
    waypoints: dict[int, Sequence[float]] | None = None,
    edit_span: tuple[int, int] | None = None,
    weights_dir: Path | None = None,
    seed: int = 0,
) -> Motion:
    """Guide a motion to pinned poses, hand/foot targets and 2D root waypoints."""
    motion = _check_motion(motion)
    frames = len(motion.rotations)
    seed = _check_guide_seed(seed)
    span = _check_edit_span(edit_span, frames, float(motion.fps))
    pinned = _check_pin_frames(pin_frames, frames, span)
    checked_effectors = _check_effectors(effectors, frames, span)
    checked_waypoints = _check_waypoints(waypoints, frames, span)
    pinned_set = set(pinned)
    if pinned_set:
        # A pinned frame wins over any limb or root target placed on that same frame.
        checked_effectors = {
            frame: targets for frame, targets in checked_effectors.items()
            if frame not in pinned_set
        }
        checked_waypoints = {
            frame: target for frame, target in checked_waypoints.items()
            if frame not in pinned_set
        }
    has_effectors = any(bool(targets) for targets in checked_effectors.values())
    if not pinned and not has_effectors and not checked_waypoints:
        return motion
    if frames < 2:
        raise CameraFluxError("Motion must have at least two frames to guide edits.")
    span_length = (span[1] - span[0]) if span is not None else frames
    if span_length > 2 and _kimodo_ready(motion, weights_dir):
        made = _try_kimodo_guide(
            motion,
            pinned,
            checked_effectors,
            checked_waypoints,
            span,
            Path(weights_dir),
            seed,
        )
        if made is not None:
            return made
    return _cpu_guide(motion, pinned, checked_effectors, checked_waypoints, span)

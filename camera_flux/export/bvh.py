"""BVH exporter implementing the canonical Y-up, Z-Y-X Euler, metre convention."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from camera_flux.export._io import atomic_write_text
from camera_flux.types import CameraFluxError, Motion

_MIN_BONE_LENGTH = 1e-6
_GIMBAL_EPS = 1e-7
_POS_DECIMALS = 6  # max quantization error 0.5e-6 m = 0.0005 mm
_ANG_DECIMALS = 6  # max quantization error 0.5e-6 deg (~0.000009 mm at 1 m)
_FRAME_TIME_DECIMALS = 10  # >= 10 decimals so Blender recovers exact 30 fps


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _unwrap_to(target: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return target + 360.0 * np.round((ref - target) / 360.0)


def _matrix_to_zyx_deg(matrix: np.ndarray, prev_deg: np.ndarray | None = None) -> np.ndarray:
    """Decompose a 3x3 rotation matrix into intrinsic Z-Y-X Euler angles (degrees).

    Satisfies ``matrix == Rz(z) @ Ry(y) @ Rx(x)`` and returns ``[z, y, x]``.
    Handles gimbal lock (``|y| == 90 deg``) and selects the continuous branch
    closest to ``prev_deg`` when provided.
    """
    r = np.asarray(matrix, dtype=np.float64)
    sin_y = float(np.clip(-r[2, 0], -1.0, 1.0))
    y_rad = float(np.arcsin(sin_y))
    cos_y = float(np.cos(y_rad))

    if abs(cos_y) > _GIMBAL_EPS:
        z_rad = float(np.arctan2(r[1, 0], r[0, 0]))
        x_rad = float(np.arctan2(r[2, 1], r[2, 2]))
        primary = np.degrees(np.array([z_rad, y_rad, x_rad], dtype=np.float64))
        if prev_deg is None:
            return primary

        # Alternate equivalent branch for Rz(z) @ Ry(y) @ Rx(x).
        alt = np.array(
            [
                _wrap_deg(primary[0] + 180.0),
                _wrap_deg(180.0 - primary[1]),
                _wrap_deg(primary[2] + 180.0),
            ],
            dtype=np.float64,
        )
        cand1 = _unwrap_to(primary, prev_deg)
        cand2 = _unwrap_to(alt, prev_deg)
        if np.sum(np.abs(cand2 - prev_deg)) < np.sum(np.abs(cand1 - prev_deg)):
            return cand2
        return cand1

    # Gimbal lock: |R[2, 0]| ~= 1, so y ~= +/- 90 deg.
    # For y = +90 deg: z - x = atan2(-R[0, 1], R[1, 1])
    # For y = -90 deg: z + x = atan2(-R[0, 1], R[1, 1])
    x_deg = float(prev_deg[2]) if prev_deg is not None else 0.0
    angle_rad = float(np.arctan2(-r[0, 1], r[1, 1]))
    angle_deg = float(np.degrees(angle_rad))
    if sin_y >= 0.0:
        y_deg = 90.0
        z_deg = angle_deg + x_deg
    else:
        y_deg = -90.0
        z_deg = angle_deg - x_deg

    out = np.array([z_deg, y_deg, x_deg], dtype=np.float64)
    if prev_deg is not None:
        return _unwrap_to(out, prev_deg)
    return out


def _motion_to_bvh_euler_zyx(rotations: np.ndarray) -> np.ndarray:
    """Convert (T, J, 3, 3) rotations to continuous (T, J, 3) intrinsic Z-Y-X degrees."""
    frames, joints = rotations.shape[:2]
    euler = np.empty((frames, joints, 3), dtype=np.float64)
    for j in range(joints):
        prev: np.ndarray | None = None
        for t in range(frames):
            cur = _matrix_to_zyx_deg(rotations[t, j], prev)
            euler[t, j] = cur
            prev = cur
    return euler


def _fmt(value: float, decimals: int) -> str:
    threshold = 0.5 * (10.0 ** (-decimals))
    if abs(value) < threshold:
        value = 0.0
    return f"{value:.{decimals}f}"


def _fmt_vec(vec: np.ndarray, decimals: int) -> str:
    return " ".join(_fmt(float(v), decimals) for v in vec)


def _end_site_offset(joint_idx: int, parents: np.ndarray, rest_positions: np.ndarray) -> np.ndarray:
    """Compute a strictly non-zero End Site offset vector for a leaf joint."""
    parent = int(parents[joint_idx])
    if parent < 0:
        return np.array([0.0, 0.1, 0.0], dtype=np.float64)

    bone = rest_positions[joint_idx] - rest_positions[parent]
    length = float(np.linalg.norm(bone))
    if length < _MIN_BONE_LENGTH:
        return np.array([0.0, 0.05, 0.0], dtype=np.float64)

    tip_len = min(0.1, max(0.02, 0.5 * length))
    return bone * (tip_len / length)


def _validate_motion_for_bvh(motion: Motion) -> list[str]:
    if len(motion.rotations) == 0:
        raise CameraFluxError("Cannot write BVH: motion has 0 frames.")

    names: list[str] = []
    seen: set[str] = set()
    for raw_name in motion.joint_names:
        name = str(raw_name)
        if not name or any(ch.isspace() or ch in "{}" for ch in name):
            raise CameraFluxError(f"Invalid BVH joint name: {name!r}. Names cannot be empty or contain spaces/braces.")
        if not name.isascii():
            raise CameraFluxError(f"Invalid BVH joint name: {name!r}. BVH joint names must be ASCII.")
        if name in seen:
            raise CameraFluxError(f"Duplicate BVH joint name: {name!r}.")
        seen.add(name)
        names.append(name)

    for j in range(1, len(names)):
        parent = int(motion.parents[j])
        offset = motion.rest_positions[j] - motion.rest_positions[parent]
        if float(np.linalg.norm(offset)) < _MIN_BONE_LENGTH:
            raise CameraFluxError(
                f"Joint {names[j]!r} has a zero-length bone to parent {names[parent]!r}."
            )

    return names


def write_bvh(motion: Motion, path: Path) -> None:
    """Write ``motion`` as a metre-scale, Y-up, Z-Y-X Euler BVH file atomically."""
    out_path = Path(path)
    names = _validate_motion_for_bvh(motion)
    parents = np.asarray(motion.parents, dtype=np.int64)
    rest = np.asarray(motion.rest_positions, dtype=np.float64)
    root_pos = np.asarray(motion.root_positions, dtype=np.float64)
    rotations = np.asarray(motion.rotations, dtype=np.float64)
    euler_zyx = _motion_to_bvh_euler_zyx(rotations)

    children: list[list[int]] = [[] for _ in range(len(names))]
    for j in range(1, len(names)):
        children[int(parents[j])].append(j)

    lines: list[str] = ["HIERARCHY"]

    def emit_joint(j: int, depth: int) -> None:
        indent = "  " * depth
        inner = "  " * (depth + 1)
        if j == 0:
            lines.append(f"{indent}ROOT {names[j]}")
            offset = rest[j]
            channels = "CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation"
        else:
            lines.append(f"{indent}JOINT {names[j]}")
            offset = rest[j] - rest[int(parents[j])]
            channels = "CHANNELS 3 Zrotation Yrotation Xrotation"

        lines.append(f"{indent}{{")
        lines.append(f"{inner}OFFSET {_fmt_vec(offset, _POS_DECIMALS)}")
        lines.append(f"{inner}{channels}")

        if children[j]:
            for child in children[j]:
                emit_joint(child, depth + 1)
        else:
            end_offset = _end_site_offset(j, parents, rest)
            lines.append(f"{inner}End Site")
            lines.append(f"{inner}{{")
            lines.append(f"{inner}  OFFSET {_fmt_vec(end_offset, _POS_DECIMALS)}")
            lines.append(f"{inner}}}")

        lines.append(f"{indent}}}")

    emit_joint(0, 0)

    frames = len(rotations)
    frame_time = 1.0 / float(motion.fps)
    lines.append("MOTION")
    lines.append(f"Frames: {frames}")
    lines.append(f"Frame Time: {frame_time:.{_FRAME_TIME_DECIMALS}f}")

    # Depth-first channel order must match the hierarchy emitted above.
    joint_order: list[int] = []

    def collect_order(j: int) -> None:
        joint_order.append(j)
        for child in children[j]:
            collect_order(child)

    collect_order(0)

    for t in range(frames):
        parts = [_fmt_vec(root_pos[t], _POS_DECIMALS)]
        for j in joint_order:
            parts.append(_fmt_vec(euler_zyx[t, j], _ANG_DECIMALS))
        lines.append(" ".join(parts))

    atomic_write_text(out_path, "\n".join(lines) + "\n", encoding="ascii")

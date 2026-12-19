"""Timeline resampling between a clip's frame rate and GEM-X's 30 Hz rate."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

GEMX_FPS = 30.0


def target_frame_count(src_count: int, src_fps: float, dst_fps: float = GEMX_FPS) -> int:
    """Return the number of frames covering the clip at ``dst_fps``."""
    if src_count <= 0:
        raise ValueError("src_count must be positive")
    if not math.isfinite(src_fps) or src_fps <= 0 or not math.isfinite(dst_fps) or dst_fps <= 0:
        raise ValueError("frame rates must be finite and positive")
    if src_count == 1 or math.isclose(src_fps, dst_fps, rel_tol=0.0, abs_tol=1e-4):
        return src_count
    duration = (src_count - 1) / src_fps
    return max(2, int(round(duration * dst_fps)) + 1)


def resample_indices(src_count: int, src_fps: float, dst_fps: float = GEMX_FPS) -> np.ndarray:
    """Nearest source frame index for each frame on the ``dst_fps`` timeline."""
    dst_count = target_frame_count(src_count, src_fps, dst_fps)
    if dst_count == src_count and math.isclose(src_fps, dst_fps, rel_tol=0.0, abs_tol=1e-4):
        return np.arange(src_count, dtype=np.int64)
    times = np.arange(dst_count, dtype=np.float64) / dst_fps
    return np.clip(np.rint(times * src_fps).astype(np.int64), 0, src_count - 1)


def source_sample_positions(
    src_count: int, src_fps: float, dst_count: int, dst_fps: float = GEMX_FPS
) -> np.ndarray:
    """Fractional frame indices in ``[0, dst_count - 1]`` for each clip frame."""
    if src_count <= 0 or dst_count <= 0:
        raise ValueError("frame counts must be positive")
    if src_count == 1 or dst_count == 1:
        return np.zeros(src_count, dtype=np.float64)
    if src_count == dst_count and math.isclose(src_fps, dst_fps, rel_tol=0.0, abs_tol=1e-4):
        return np.arange(src_count, dtype=np.float64)
    times = np.arange(src_count, dtype=np.float64) / src_fps
    return np.clip(times * dst_fps, 0.0, float(dst_count - 1))


def resample_positions(values: np.ndarray, sample_pos: np.ndarray) -> np.ndarray:
    """Linearly interpolate ``(M, ...)`` positions at fractional ``sample_pos``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[0] == 1:
        return np.repeat(arr, len(sample_pos), axis=0)
    idx0 = np.floor(sample_pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, arr.shape[0] - 1)
    alpha = (sample_pos - idx0).reshape((len(sample_pos),) + (1,) * (arr.ndim - 1))
    return (1.0 - alpha) * arr[idx0] + alpha * arr[idx1]


def resample_rotations(matrices: np.ndarray, sample_pos: np.ndarray) -> np.ndarray:
    """SLERP ``(M, 3, 3)`` or ``(M, J, 3, 3)`` rotation matrices at ``sample_pos``."""
    arr = np.asarray(matrices, dtype=np.float64)
    m = arr.shape[0]
    if m == 1:
        return np.repeat(arr, len(sample_pos), axis=0)
    if len(sample_pos) == m and np.array_equal(sample_pos, np.arange(m, dtype=np.float64)):
        return arr.copy()

    times = np.arange(m, dtype=np.float64)
    if arr.ndim == 3:
        slerp = Slerp(times, Rotation.from_matrix(arr))
        return slerp(sample_pos).as_matrix()
    if arr.ndim == 4:
        joints = arr.shape[1]
        out = np.empty((len(sample_pos), joints, 3, 3), dtype=np.float64)
        for j in range(joints):
            slerp = Slerp(times, Rotation.from_matrix(arr[:, j]))
            out[:, j] = slerp(sample_pos).as_matrix()
        return out
    raise ValueError(f"Expected rotation array of shape (M, 3, 3) or (M, J, 3, 3), got {arr.shape}")


def resample_boxes(
    boxes: np.ndarray, visible: np.ndarray, sample_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Resample ``(M, 4)`` boxes and ``(M,)`` visibility onto the clip timeline.

    When both bracketing frames are visible, interpolate the box linearly.
    When only one or neither is visible, take the nearest frame's visibility
    and box so invisible placeholder boxes are never blended into real ones.
    """
    b = np.asarray(boxes, dtype=np.float32)
    v = np.asarray(visible, dtype=bool)
    m = len(b)
    if m == 1:
        return np.repeat(b, len(sample_pos), axis=0), np.repeat(v, len(sample_pos), axis=0)
    if len(sample_pos) == m and np.array_equal(sample_pos, np.arange(m, dtype=np.float64)):
        return b.copy(), v.copy()

    out_boxes = np.empty((len(sample_pos), 4), dtype=np.float32)
    out_vis = np.empty(len(sample_pos), dtype=bool)
    idx0 = np.floor(sample_pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, m - 1)
    alpha = sample_pos - idx0
    nearest = np.where(alpha <= 0.5, idx0, idx1)

    both_vis = v[idx0] & v[idx1]
    if both_vis.any():
        a = alpha[both_vis, None].astype(np.float32)
        out_boxes[both_vis] = (1.0 - a) * b[idx0[both_vis]] + a * b[idx1[both_vis]]
        out_vis[both_vis] = True

    rest = ~both_vis
    if rest.any():
        out_boxes[rest] = b[nearest[rest]]
        out_vis[rest] = v[nearest[rest]]
    return out_boxes, out_vis

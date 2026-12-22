"""Confidence-gated local limb rotation smoothing and hidden-limb warnings.

All operations are linear in clip length ``T``.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial.transform import Rotation

LEFT_LEG_JOINTS = (67, 68, 69, 70, 71)
RIGHT_LEG_JOINTS = (72, 73, 74, 75, 76)
LEFT_ARM_JOINTS = (11, 12, 13, 14)
RIGHT_ARM_JOINTS = (39, 40, 41, 42)
LIMB_GROUPS = (LEFT_LEG_JOINTS, RIGHT_LEG_JOINTS, LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS)


def _align_quaternions(quats: np.ndarray) -> np.ndarray:
    """Flip signs so adjacent quaternions sit in the same hemisphere."""
    out = quats.copy()
    for t in range(1, len(out)):
        if float(np.dot(out[t - 1], out[t])) < 0.0:
            out[t] = -out[t]
    return out


def _weighted_quaternion_smooth(
    quats: np.ndarray,
    conf: np.ndarray,
    *,
    conf_low: float,
    sigma_frames: float,
) -> np.ndarray:
    """Smooth uncertain frames via windowed confidence-weighted quaternion averaging."""
    t_count = len(quats)
    radius = max(1, int(np.ceil(3.0 * sigma_frames)))
    conf_w = np.where(
        conf >= conf_low,
        1.0,
        np.clip(conf / max(conf_low, 1e-6), 0.0, 1.0) ** 2,
    )
    # Include a small floor weight so totally occluded spans still borrow from themselves smoothly.
    conf_w = np.maximum(conf_w, 0.05)

    out = quats.copy()
    for t in np.flatnonzero(conf < conf_low):
        lo = max(0, int(t) - radius)
        hi = min(t_count, int(t) + radius + 1)
        idx = np.arange(lo, hi, dtype=np.float64)
        g_w = np.exp(-0.5 * ((idx - float(t)) / sigma_frames) ** 2)
        w = g_w * conf_w[lo:hi]
        ref = quats[t]
        neighbors = quats[lo:hi]
        signs = np.where((neighbors @ ref) < 0.0, -1.0, 1.0)[:, None]
        avg = (w[:, None] * (neighbors * signs)).sum(axis=0)
        norm = float(np.linalg.norm(avg))
        if norm > 1e-8:
            avg /= norm
        else:
            continue
        # Blend proportionally to uncertainty; conf >= conf_low is never modified.
        blend = 1.0 - float(np.clip(conf[t] / max(conf_low, 1e-6), 0.0, 1.0))
        if float(np.dot(ref, avg)) < 0.0:
            avg = -avg
        blended = (1.0 - blend) * ref + blend * avg
        bnorm = float(np.linalg.norm(blended))
        if bnorm > 1e-8:
            out[t] = blended / bnorm
    return out


def smooth_uncertain_joint_rotations(
    rotations: np.ndarray,
    keypoints_conf: np.ndarray | None,
    *,
    conf_low: float = 0.45,
    sigma_frames: float = 2.0,
) -> tuple[np.ndarray, int]:
    """Smooth local rotations ONLY on uncertain limb frames; leave confident frames identical.

    Returns ``(rotations_out, smoothed_frame_joint_count)``.
    """
    rots = np.asarray(rotations, dtype=np.float64).copy()
    if keypoints_conf is None or len(rots) < 3:
        return rots, 0
    kp_c = np.asarray(keypoints_conf, dtype=np.float64)
    if kp_c.ndim != 2 or kp_c.shape[0] != len(rots) or kp_c.shape[1] < rots.shape[1]:
        return rots, 0

    smoothed_count = 0
    for group in LIMB_GROUPS:
        valid_group = [j for j in group if j < rots.shape[1]]
        if not valid_group:
            continue
        limb_mean_conf = kp_c[:, valid_group].mean(axis=1)
        for j in valid_group:
            j_conf = np.minimum(kp_c[:, j], limb_mean_conf)
            uncertain = j_conf < conf_low
            if not uncertain.any() or uncertain.all():
                continue
            quats = Rotation.from_matrix(rots[:, j]).as_quat()
            quats = _align_quaternions(quats)
            q_smooth = _weighted_quaternion_smooth(
                quats,
                j_conf,
                conf_low=conf_low,
                sigma_frames=sigma_frames,
            )
            q_smooth[uncertain] = q_smooth[uncertain]
            rots[uncertain, j] = Rotation.from_quat(q_smooth[uncertain]).as_matrix()
            smoothed_count += int(uncertain.sum())
    return rots, smoothed_count


def _find_spans(mask: np.ndarray, fps: float, min_seconds: float) -> list[tuple[float, float]]:
    if not mask.any() or fps <= 0:
        return []
    padded = np.concatenate([[False], mask, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    spans: list[tuple[float, float]] = []
    for s, e in zip(starts, ends):
        if (e - s) / fps >= min_seconds:
            spans.append((float(s) / fps, float(e) / fps))
    return spans


def warn_hidden_limbs(
    keypoints_conf: np.ndarray | None,
    fps: float,
    *,
    conf_thresh: float = 0.35,
    min_seconds: float = 0.3,
) -> list[str]:
    """Emit at most one warning per body-part group (Legs, Arms) for hidden spans >= 0.3 s."""
    if keypoints_conf is None or fps <= 0 or len(keypoints_conf) == 0:
        return []
    kp_c = np.asarray(keypoints_conf, dtype=np.float64)
    if kp_c.ndim != 2:
        return []

    messages: list[str] = []
    groups = (
        ("Legs", LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS),
        ("Arms", LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS),
    )
    for label, idxs in groups:
        valid = [j for j in idxs if j < kp_c.shape[1]]
        if not valid:
            continue
        hidden = kp_c[:, valid].mean(axis=1) < conf_thresh
        spans = _find_spans(hidden, fps, min_seconds)
        if not spans:
            continue
        span_text = ", ".join(f"{s:.1f} s to {e:.1f} s" for s, e in spans)
        msg = f"{label} were hidden from {span_text}; the movement there is a guess."
        warnings.warn(msg, UserWarning, stacklevel=2)
        messages.append(msg)
    return messages

"""Estimate and remove slowly drifting floor height from foot-contact frames.

Limitation: the estimator assumes a single slowly drifting flat floor plane.
Slow changes (camera/depth drift) are followed. Sudden sustained height changes such as
stepping onto a platform are only followed up to ``max_rise_m_s`` (default 0.08 m/s),
so a real raised surface keeps its height for scene detection instead of being flattened.
Downward changes are followed immediately (stepping back down to lower ground).
"""

from __future__ import annotations

import math

import numpy as np

LEFT_FOOT_JOINTS = (69, 70, 71)  # LeftFoot, LeftToeBase, LeftToeEnd
RIGHT_FOOT_JOINTS = (74, 75, 76)  # RightFoot, RightToeBase, RightToeEnd


def contact_mask_from_logits(static_conf_logits: np.ndarray) -> np.ndarray:
    """Return ``(T, 2)`` bool array ``[left_in_contact, right_in_contact]``."""
    logits = np.asarray(static_conf_logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] < 4:
        raise ValueError(f"Expected static_conf_logits of shape (T, >=4), got {logits.shape}")
    left = (logits[:, 0] > 0.0) | (logits[:, 1] > 0.0)
    right = (logits[:, 2] > 0.0) | (logits[:, 3] > 0.0)
    return np.stack([left, right], axis=-1)


def estimate_floor_height(
    joints_world: np.ndarray,
    foot_contact: np.ndarray,
    fps: float,
    *,
    sigma_seconds: float = 0.5,
    huber_delta_m: float = 0.03,
    max_rise_m_s: float = 0.08,
) -> np.ndarray:
    """Estimate a slowly varying floor height ``(T,)`` in metres (+Y up).

    Uses Nadaraya-Watson Gaussian kernel smoothing strictly over frames where at
    least one foot is in contact, with two IRLS Huber passes to ignore isolated
    false-contact spikes (for example during a jump). Long spans without contact
    (jumps, sitting, lying) are bridged linearly between the smoothed floor
    heights at the surrounding contact frames so there is no step or
    extrapolation. Outside the first and last contact frames the boundary floor
    height is held constant.

    Upward floor rise is rate-limited to ``max_rise_m_s`` (default 0.08 m/s) so
    brief landings onto a raised surface (such as a bank or step) are not
    flattened as floor drift; downward transitions remain uncapped.

    If no frame has foot contact anywhere in the clip, returns a constant floor
    height equal to the global minimum Y (no relative motion is altered).
    """
    jp = np.asarray(joints_world, dtype=np.float64)
    contact = np.asarray(foot_contact, dtype=bool)
    if jp.ndim != 3 or jp.shape[2] != 3:
        raise ValueError(f"Expected joints_world (T, J, 3), got {jp.shape}")
    t_count = jp.shape[0]
    if contact.shape != (t_count, 2):
        raise ValueError(f"Expected foot_contact ({t_count}, 2), got {contact.shape}")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a finite positive number")
    if not math.isfinite(max_rise_m_s) or max_rise_m_s <= 0:
        raise ValueError("max_rise_m_s must be a finite positive number")

    obs_t: list[int] = []
    obs_y: list[float] = []
    for t in range(t_count):
        cands = []
        if contact[t, 0]:
            cands.append(float(jp[t, LEFT_FOOT_JOINTS, 1].min()))
        if contact[t, 1]:
            cands.append(float(jp[t, RIGHT_FOOT_JOINTS, 1].min()))
        if cands:
            obs_t.append(t)
            obs_y.append(min(cands))

    if not obs_t:
        return np.full(t_count, float(jp[:, :, 1].min()), dtype=np.float64)

    ts = np.asarray(obs_t, dtype=np.float64)
    ys = np.asarray(obs_y, dtype=np.float64)
    if len(ts) == 1:
        return np.full(t_count, ys[0], dtype=np.float64)

    sigma_frames = max(1.0, float(sigma_seconds) * float(fps))
    radius = 10.0 * sigma_frames
    n_obs = len(ts)
    obs_weights = np.ones(n_obs, dtype=np.float64)
    obs_floor = np.empty(n_obs, dtype=np.float64)
    row_block = 512
    col_block = 1024

    for _ in range(3):
        for a in range(0, n_obs, row_block):
            b = min(a + row_block, n_obs)
            q_ts = ts[a:b]
            win_lo = int(np.searchsorted(ts, q_ts[0] - radius, side="left"))
            win_hi = int(np.searchsorted(ts, q_ts[-1] + radius, side="right"))
            num = np.zeros(b - a, dtype=np.float64)
            den = np.zeros(b - a, dtype=np.float64)
            for c in range(win_lo, win_hi, col_block):
                d = min(c + col_block, win_hi)
                dist2 = ((q_ts[:, None] - ts[None, c:d]) / sigma_frames) ** 2
                w = np.where(dist2 <= 100.0, np.exp(-0.5 * np.minimum(dist2, 100.0)), 0.0)
                w *= obs_weights[None, c:d]
                num += w @ ys[c:d]
                den += w.sum(axis=1)
            obs_floor[a:b] = num / np.maximum(den, 1e-12)
        # Robust Huber weights against brief false contacts (e.g., mid-jump).
        residual = np.abs(ys - obs_floor)
        obs_weights = np.where(
            residual <= huber_delta_m,
            1.0,
            huber_delta_m / np.maximum(residual, 1e-9),
        )

    # Bridge gaps linearly between the smoothed contact-frame floor heights so
    # long contact-free spans never develop a kernel transition step.
    all_t = np.arange(t_count, dtype=np.float64)
    floor = np.interp(all_t, ts, obs_floor)

    # Real raised surfaces (steps, banks, platforms) look like an abrupt upward
    # change in contact height. Limit how fast the estimated floor may rise so
    # such a surface stays above the floor for scene detection; slower drift and
    # downward changes (stepping back to lower ground) are kept as they are.
    if t_count > 1:
        max_step = float(max_rise_m_s) / float(fps)
        limited = np.empty_like(floor)
        limited[0] = floor[0]
        for t in range(1, t_count):
            cap = limited[t - 1] + max_step
            raw = floor[t]
            limited[t] = raw if raw <= cap else cap
        floor = limited
    return floor


def remove_floor_drift(
    joints_world: np.ndarray,
    root_positions: np.ndarray,
    foot_contact: np.ndarray,
    fps: float,
    *,
    sigma_seconds: float = 0.35,
    sole_clearance_m: float = 0.0,
    max_rise_m_s: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtract the estimated slow floor height from world joints and root Y.

    ``sole_clearance_m`` adds a small positive lift so joint centers inside the
    foot do not dip below ``y = 0``. Returns ``(joints_corrected,
    root_positions_corrected, floor_height)``.
    """
    floor = estimate_floor_height(
        joints_world,
        foot_contact,
        fps,
        sigma_seconds=sigma_seconds,
        max_rise_m_s=max_rise_m_s,
    )
    shift = floor - float(sole_clearance_m)
    jp_corr = np.asarray(joints_world, dtype=np.float64).copy()
    jp_corr[:, :, 1] -= shift[:, None]
    root_corr = np.asarray(root_positions, dtype=np.float64).copy()
    root_corr[:, 1] -= shift
    return jp_corr, root_corr, shift

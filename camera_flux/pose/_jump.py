"""Jump refinement: filter airborne false contacts and fit root to 2D keypoints.

All operations are linear in clip length ``T``.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ._floor import LEFT_FOOT_JOINTS, RIGHT_FOOT_JOINTS


def filter_airborne_contacts(
    foot_contact: np.ndarray,
    joints_world_cam: np.ndarray,
    *,
    max_height_m: float = 0.10,
    min_stay_frames: int = 45,
    min_stay_fraction: float = 0.5,
) -> np.ndarray:
    """Clear claimed foot contacts that rise above the floor and come down again.

    A claim is raised when the foot is more than ``max_height_m`` above a lower
    claimed contact on *both* sides of it in time, so a step up onto a box that the
    actor stays on, and a slow vertical drift, are never touched. A raised stretch
    between two floor contacts is a real raised floor when it lasts at least
    ``min_stay_frames`` (1.5 s at 30 Hz) with a foot down in ``min_stay_fraction``
    of them. Otherwise it is a jump or a wall run, where claims are few or brief.
    """
    fc = np.asarray(foot_contact, dtype=bool).copy()
    jp = np.asarray(joints_world_cam, dtype=np.float64)
    if fc.ndim != 2 or fc.shape[1] != 2:
        raise ValueError(f"Expected foot_contact of shape (T, 2), got {fc.shape}")
    if jp.ndim != 3 or jp.shape[0] != len(fc) or jp.shape[2] != 3:
        raise ValueError(f"Expected joints_world_cam of shape ({len(fc)}, J, 3), got {jp.shape}")
    if len(fc) == 0:
        return fc

    feet_y = np.stack(
        [jp[:, LEFT_FOOT_JOINTS, 1].min(axis=1), jp[:, RIGHT_FOOT_JOINTS, 1].min(axis=1)], axis=1
    )
    claimed = np.where(fc, feet_y, np.inf).min(axis=1)
    level = np.maximum(
        np.minimum.accumulate(claimed), np.minimum.accumulate(claimed[::-1])[::-1]
    )
    high = fc & (feet_y - level[:, None] > max_height_m)

    floor_frames = np.flatnonzero((fc & ~high).any(axis=1))
    bounds = np.concatenate([[-1], floor_frames, [len(fc)]])
    for start, end in zip(bounds[:-1] + 1, bounds[1:]):
        stay = high[start:end].any(axis=1)
        if end - start >= min_stay_frames and stay.mean() >= min_stay_fraction:
            high[start:end] = False
    return fc & ~high


def refine_cam_root_to_kp2d(
    joints_cam: np.ndarray,
    keypoints: np.ndarray | None,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    *,
    min_conf: float = 0.5,
    min_kps: int = 4,
    huber_px: float = 15.0,
    depth_sigma_m: float = 0.08,
    xy_sigma_m: float = 0.60,
    px_sigma: float = 8.0,
    smooth_sigma_frames: float = 1.2,
    max_iters: int = 4,
) -> np.ndarray:
    """Solve per-frame robust least squares over camera-space root offset ``(T, 3)``.

    Fits projected ``joints_cam + offset`` to confident, in-bounds 2D keypoints
    with a Huber loss (robust to bad detections and hidden legs) and a strong
    depth prior. Returns zeros when ``keypoints`` is ``None`` or too sparse.
    """
    jp = np.asarray(joints_cam, dtype=np.float64)
    t_count = len(jp)
    offsets = np.zeros((t_count, 3), dtype=np.float64)
    if keypoints is None or len(keypoints) != t_count or t_count == 0:
        return offsets

    kp = np.asarray(keypoints, dtype=np.float64)
    if kp.ndim != 3 or kp.shape[1] != jp.shape[1] or kp.shape[2] < 3:
        return offsets

    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    lam_z = (px_sigma / depth_sigma_m) ** 2
    lam_xy = (px_sigma / xy_sigma_m) ** 2
    prior_diag = np.array([lam_xy, lam_xy, lam_z], dtype=np.float64)

    for t in range(t_count):
        uv_obs = kp[t, :, :2]
        conf = kp[t, :, 2]
        valid = (
            np.isfinite(uv_obs).all(axis=1)
            & np.isfinite(conf)
            & (conf >= min_conf)
            & (uv_obs[:, 0] >= 0.0)
            & (uv_obs[:, 0] < float(width))
            & (uv_obs[:, 1] >= 0.0)
            & (uv_obs[:, 1] < float(height))
            & (jp[t, :, 2] > 0.1)
        )
        if int(valid.sum()) < min_kps:
            continue

        pts0 = jp[t, valid]
        obs = uv_obs[valid]
        w_conf = np.clip(conf[valid], 0.0, 1.0)
        d = np.zeros(3, dtype=np.float64)
        for _ in range(max_iters):
            p = pts0 + d[None, :]
            z = np.maximum(p[:, 2], 0.1)
            inv_z = 1.0 / z
            inv_z2 = inv_z * inv_z
            ru = obs[:, 0] - (fx * p[:, 0] * inv_z + cx)
            rv = obs[:, 1] - (fy * p[:, 1] * inv_z + cy)
            err = np.hypot(ru, rv)
            w = w_conf * np.where(err <= huber_px, 1.0, huber_px / np.maximum(err, 1e-6))

            ju0, ju2 = fx * inv_z, -fx * p[:, 0] * inv_z2
            jv1, jv2 = fy * inv_z, -fy * p[:, 1] * inv_z2
            jtj = np.diag(prior_diag).copy()
            jtr = -prior_diag * d
            jtj[0, 0] += float(np.sum(w * ju0 * ju0))
            jtj[1, 1] += float(np.sum(w * jv1 * jv1))
            jtj[2, 2] += float(np.sum(w * (ju2 * ju2 + jv2 * jv2)))
            jtj[0, 2] = jtj[2, 0] = float(np.sum(w * ju0 * ju2))
            jtj[1, 2] = jtj[2, 1] = float(np.sum(w * jv1 * jv2))
            jtr[0] += float(np.sum(w * ju0 * ru))
            jtr[1] += float(np.sum(w * jv1 * rv))
            jtr[2] += float(np.sum(w * (ju2 * ru + jv2 * rv)))

            step = np.linalg.solve(jtj, jtr)
            d += step
            if np.linalg.norm(step) < 1e-4:
                break
        offsets[t] = d

    if smooth_sigma_frames > 0.0 and t_count >= 3:
        offsets = gaussian_filter1d(offsets, sigma=smooth_sigma_frames, axis=0, mode="nearest")
    return offsets


def build_flight_weight(
    contact_any: np.ndarray,
    *,
    min_flight_frames: int = 6,
    ramp_sigma_frames: float = 2.0,
) -> np.ndarray:
    """Return smooth flight weight ``(T,)`` in ``[0, 1]`` ignoring brief contact blinks."""
    flight = (~np.asarray(contact_any, dtype=bool)).copy()
    if len(flight) == 0:
        return np.empty(0, dtype=np.float64)
    if min_flight_frames > 1 and flight.any():
        padded = np.concatenate([[False], flight, [False]])
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for s, e in zip(starts, ends):
            if (e - s) < min_flight_frames:
                flight[s:e] = False
    if not flight.any():
        return np.zeros(len(flight), dtype=np.float64)
    if flight.all():
        return np.ones(len(flight), dtype=np.float64)
    return np.clip(
        gaussian_filter1d(flight.astype(np.float64), sigma=ramp_sigma_frames, mode="nearest"),
        0.0,
        1.0,
    )


def blend_contact_and_flight(
    transl_contact: np.ndarray,
    transl_image: np.ndarray,
    contact_any: np.ndarray,
    *,
    min_flight_frames: int = 6,
    ramp_sigma_frames: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly blend contact-locked root (planted) with 2D-keypoint root (flight)."""
    tc = np.asarray(transl_contact, dtype=np.float64)
    ti = np.asarray(transl_image, dtype=np.float64)
    alpha = build_flight_weight(
        contact_any,
        min_flight_frames=min_flight_frames,
        ramp_sigma_frames=ramp_sigma_frames,
    )
    blended = (1.0 - alpha[:, None]) * tc + alpha[:, None] * ti
    return blended, alpha

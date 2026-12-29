"""Optional depth-based 3D scene geometry (section 6H, Apache-2.0).

The optional depth backend uses ``depth-anything/Depth-Anything-V2-Small-hf``
through the already-installed ``transformers`` package, loaded strictly from
local files (``local_files_only=True``).  Nothing in this module downloads
weights; only ``camera_flux/scene/weights.json`` declares them for the optional
``--depth-scene`` path wired in section 6I.

The geometry helpers are pure CPU NumPy and deterministic, so they can be
tested without loading any model.
"""

from __future__ import annotations

import gc
import json
import math
import struct
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from camera_flux._errors import is_oom_error
from camera_flux.types import (
    Camera,
    CameraFluxError,
    Evidence,
    Motion,
    Scene,
    SceneContact,
    Surface,
    joint_positions,
)

# Manifest/loader contract.
DEPTH_MODEL_DIR = "depth-anything-v2-small"
DEPTH_REQUIRED_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")

# Geometry constants.
MIN_DEPTH_M = 0.2
MAX_DEPTH_M = 30.0
MIN_CAMERA_Z_M = 0.2
ACTOR_BOX_MARGIN = 0.15
MAX_TRAJECTORY_DISTANCE_M = 4.0
MAX_POINTS_FOR_RANSAC = 200_000
HORIZONTAL_THICKNESS_M = 0.05
VERTICAL_THICKNESS_M = 0.12
MIN_PLANE_EXTENT_M = 0.05

# Plane acceptance thresholds.
HORIZONTAL_NORMAL_Y = 0.85
VERTICAL_NORMAL_Y = 0.25
FLOOR_MAX_Y_M = 0.12
STEP_MIN_Y_M = 0.15
STEP_MAX_Y_M = 1.8
FENCE_MAX_HEIGHT_M = 1.35
FENCE_MAX_TOP_M = 1.55


def _as_float64(name: str, value: object) -> np.ndarray:
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CameraFluxError(f"{name} is not a numeric array: {exc}.") from exc


def _require_finite(name: str, array: np.ndarray, guidance: str) -> None:
    if not bool(np.isfinite(array).all()):
        raise CameraFluxError(f"{name} contains NaN or infinity. {guidance}")


def _valid_intrinsics(intrinsics: object) -> np.ndarray:
    k = _as_float64("Camera intrinsics", intrinsics)
    if k.shape != (3, 3):
        raise CameraFluxError(f"Camera intrinsics must be a 3x3 matrix, got shape {k.shape}.")
    _require_finite("Camera intrinsics", k, "Regenerate the camera calibration.")
    if abs(float(k[0, 0])) < 1e-9 or abs(float(k[1, 1])) < 1e-9:
        raise CameraFluxError("Camera intrinsics have a zero focal length; depth back-projection cannot run.")
    return k


def _valid_rotation(rotation: object, name: str = "Camera rotation") -> np.ndarray:
    r = _as_float64(name, rotation)
    if r.shape != (3, 3):
        raise CameraFluxError(f"{name} must be a 3x3 matrix, got shape {r.shape}.")
    _require_finite(name, r, "Regenerate the camera trajectory.")
    return r


def _sample_bilinear(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinearly sample ``image[v, u]`` for finite pixel coordinates ``u, v``."""
    h, w = image.shape
    u = np.clip(u, 0.0, float(w - 1))
    v = np.clip(v, 0.0, float(h - 1))
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    dx = u - x0
    dy = v - y0
    return (
        (1.0 - dx) * (1.0 - dy) * image[y0, x0]
        + dx * (1.0 - dy) * image[y0, x1]
        + (1.0 - dx) * dy * image[y1, x0]
        + dx * dy * image[y1, x1]
    )


def calibrate_metric_depth(
    inv_depth: np.ndarray,
    joints_cam: np.ndarray,
    intrinsics: np.ndarray,
    *,
    min_points: int = 4,
) -> tuple[np.ndarray, float]:
    """Calibrate relative inverse depth to metric depth using visible actor joints.

    Fits ``1 / Z_metric ~= a * inv_depth + b`` robustly (RANSAC initialisation
    followed by Huber IRLS) from the actor's visible 3D joints in camera space,
    requiring a positive scale ``a > 0``.  Returns the metric depth map in
    metres clipped to ``[0.2, 30.0]`` and a calibration confidence in ``[0, 1]``.
    """
    inv = _as_float64("Inverse depth", inv_depth)
    if inv.ndim != 2 or inv.size == 0:
        raise CameraFluxError(f"Inverse depth must be a non-empty 2D array, got shape {inv.shape}.")
    _require_finite("Inverse depth", inv, "The depth model returned invalid values; check the frame.")

    joints = _as_float64("Camera-space joints", joints_cam)
    if joints.ndim != 2 or joints.shape[1] != 3:
        raise CameraFluxError(f"Camera-space joints must have shape (K, 3), got {joints.shape}.")
    _require_finite("Camera-space joints", joints, "Regenerate the pose or choose another frame.")

    k = _valid_intrinsics(intrinsics)
    if isinstance(min_points, bool) or not isinstance(min_points, (int, np.integer)):
        raise CameraFluxError(f"min_points must be an integer >= 3, got {min_points!r}.")
    required = int(min_points)
    if required < 3:
        raise CameraFluxError(f"min_points must be an integer >= 3, got {min_points!r}.")

    h, w = inv.shape
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])

    if joints.shape[0] == 0:
        raise CameraFluxError(
            f"Depth calibration failed: no visible actor joints in front of the camera (need {required})."
        )

    z = joints[:, 2]
    valid = z > MIN_CAMERA_Z_M
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * joints[:, 0] / np.where(valid, z, 1.0) + cx
        v = fy * joints[:, 1] / np.where(valid, z, 1.0) + cy
    valid &= np.isfinite(u) & np.isfinite(v)
    valid &= (u >= 0.0) & (u <= float(w - 1)) & (v >= 0.0) & (v <= float(h - 1))

    if int(valid.sum()) < required:
        raise CameraFluxError(
            f"Depth calibration failed: only {int(valid.sum())} visible actor joint(s) in front of the camera, "
            f"need at least {required} with z > {MIN_CAMERA_Z_M} m inside the frame."
        )

    x = _sample_bilinear(inv, u[valid], v[valid])
    y = 1.0 / z[valid]
    if float(np.ptp(x)) <= 1e-9:
        raise CameraFluxError(
            "Depth calibration failed: the sampled inverse depth is constant, so a metric scale cannot be fitted. "
            "Try a frame where the actor spans different depths."
        )

    n = int(x.size)
    y_scale = float(np.median(np.abs(y)))
    tol = max(1e-3, 0.05 * max(y_scale, 1e-6))

    # Robust initialisation: best positive-slope pair (or least-squares fallback).
    pairs: list[tuple[int, int]] = []
    if n <= 40:
        for i in range(n):
            for j in range(i + 1, n):
                if abs(float(x[j] - x[i])) > 1e-9:
                    pairs.append((i, j))
    else:
        rng = np.random.default_rng(0)
        for _ in range(300):
            i, j = (int(v) for v in rng.choice(n, size=2, replace=False))
            if abs(float(x[j] - x[i])) > 1e-9:
                pairs.append((i, j))

    candidates: list[tuple[float, float]] = []
    for i, j in pairs:
        a = float((y[j] - y[i]) / (x[j] - x[i]))
        if np.isfinite(a) and a > 0.0:
            candidates.append((a, float(y[i] - a * x[i])))
    design = np.column_stack([x, np.ones_like(x)])
    try:
        ls_coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        if np.isfinite(ls_coef).all() and float(ls_coef[0]) > 0.0:
            candidates.append((float(ls_coef[0]), float(ls_coef[1])))
    except np.linalg.LinAlgError:
        pass

    best_key: tuple[int, float] | None = None
    best: tuple[float, float] | None = None
    for a, b in candidates:
        if not (np.isfinite(a) and np.isfinite(b) and a > 0.0):
            continue
        residual = np.abs(a * x + b - y)
        inlier_count = int((residual <= tol).sum())
        if inlier_count < 2:
            continue
        score = float(np.minimum(residual, tol).sum())
        key = (inlier_count, -score)
        if best_key is None or key > best_key:
            best_key = key
            best = (a, b)

    if best is None:
        raise CameraFluxError(
            "Depth calibration failed: no positive inverse-depth scale fits the actor joints. "
            "The depth map and pose may disagree; try another frame or disable --depth-scene."
        )

    a, b = best

    # Huber IRLS refinement on the initial RANSAC inliers so gross outliers
    # cannot bias the metric scale.
    initial_inliers = np.abs(a * x + b - y) <= tol
    if int(initial_inliers.sum()) < 2:
        initial_inliers = np.ones(n, dtype=bool)
    x_fit = x[initial_inliers]
    y_fit = y[initial_inliers]
    fit_design = np.column_stack([x_fit, np.ones_like(x_fit)])
    for _ in range(20):
        residual = y_fit - (a * x_fit + b)
        mad = float(np.median(np.abs(residual - np.median(residual))))
        delta = max(1.345 * 1.4826 * mad, 0.5 * tol, 1e-5)
        abs_r = np.abs(residual)
        weights = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        weighted_design = fit_design * weights[:, None]
        weighted_y = y_fit * weights
        try:
            coef, *_ = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(coef).all():
            break
        a_new, b_new = float(coef[0]), float(coef[1])
        if not (a_new > 0.0):
            break
        converged = abs(a_new - a) <= 1e-12 * max(1.0, abs(a)) and abs(b_new - b) <= 1e-12 * max(1.0, abs(b))
        a, b = a_new, b_new
        if converged:
            break

    if not (np.isfinite(a) and np.isfinite(b) and a > 0.0):
        raise CameraFluxError(
            "Depth calibration failed: the fitted inverse-depth scale is not positive. "
            "The depth map and pose may disagree; try another frame or disable --depth-scene."
        )

    final_residual = np.abs(a * x + b - y)
    inliers = final_residual <= tol
    inlier_count = int(inliers.sum())
    if inlier_count < 2:
        raise CameraFluxError(
            "Depth calibration failed: fewer than two actor joints agree with the fitted depth scale. "
            "Try another frame or disable --depth-scene."
        )

    x_in, y_in = x[inliers], y[inliers]
    predicted = a * x_in + b
    ss_res = float(np.sum((y_in - predicted) ** 2))
    ss_tot = float(np.sum((y_in - float(np.mean(y_in))) ** 2))
    if ss_tot <= 1e-18:
        r2 = 1.0 if ss_res <= 1e-18 else 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot
    confidence = float(np.clip(r2, 0.0, 1.0) * (inlier_count / float(n)))

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        inv_metric = a * inv + b
        depth = np.full(inv.shape, MAX_DEPTH_M, dtype=np.float64)
        positive = inv_metric > (1.0 / MAX_DEPTH_M)
        depth[positive] = 1.0 / inv_metric[positive]
    depth = np.clip(depth, MIN_DEPTH_M, MAX_DEPTH_M)
    depth = np.nan_to_num(depth, nan=MAX_DEPTH_M, posinf=MAX_DEPTH_M, neginf=MIN_DEPTH_M)
    return depth, confidence


def backproject_background(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    rotation: np.ndarray,
    position: np.ndarray,
    *,
    actor_box: Sequence[float] | None = None,
    stride: int = 4,
) -> np.ndarray:
    """Back-project strided background pixels to right-handed Y-up world metres.

    ``rotation`` is ``world_from_camera`` and ``position`` is the camera centre
    in world space.  Pixels inside ``actor_box`` (``x0, y0, x1, y1`` in clip
    pixels), expanded by a 15% margin on every side, are ignored.
    """
    depth = _as_float64("Metric depth", depth_m)
    if depth.ndim != 2 or depth.size == 0:
        raise CameraFluxError(f"Metric depth must be a non-empty 2D array, got shape {depth.shape}.")
    k = _valid_intrinsics(intrinsics)
    r = _valid_rotation(rotation)
    pos = _as_float64("Camera position", position)
    if pos.shape != (3,):
        raise CameraFluxError(f"Camera position must have shape (3,), got {pos.shape}.")
    _require_finite("Camera position", pos, "Regenerate the camera trajectory.")
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or int(stride) < 1:
        raise CameraFluxError(f"stride must be a positive integer, got {stride!r}.")
    stride = int(stride)

    h, w = depth.shape
    vs = np.arange(0, h, stride, dtype=np.int64)
    us = np.arange(0, w, stride, dtype=np.int64)
    uu, vv = np.meshgrid(us, vs)
    mask = np.ones(uu.shape, dtype=bool)

    if actor_box is not None:
        box = _as_float64("Actor box", actor_box)
        if box.shape != (4,):
            raise CameraFluxError(f"Actor box must have four values (x0, y0, x1, y1), got shape {box.shape}.")
        _require_finite("Actor box", box, "Regenerate the actor track.")
        x0, y0, x1, y1 = (float(v) for v in box)
        if x1 > x0 and y1 > y0:
            margin_x = ACTOR_BOX_MARGIN * (x1 - x0)
            margin_y = ACTOR_BOX_MARGIN * (y1 - y0)
            inside = (
                (uu >= x0 - margin_x)
                & (uu <= x1 + margin_x)
                & (vv >= y0 - margin_y)
                & (vv <= y1 + margin_y)
            )
            mask &= ~inside

    z = depth[vv, uu]
    mask &= np.isfinite(z) & (z > 0.0)
    if not bool(mask.any()):
        return np.empty((0, 3), dtype=np.float64)

    u = uu[mask].astype(np.float64)
    v = vv[mask].astype(np.float64)
    z = z[mask].astype(np.float64)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    x_cam = (u - cx) / fx * z
    y_cam = (v - cy) / fy * z
    cam_points = np.column_stack([x_cam, y_cam, z])
    return cam_points @ r.T + pos


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        if fallback is not None:
            return np.asarray(fallback, dtype=np.float64)
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return arr / norm


def _plane_surface_from_inliers(
    inlier_points: np.ndarray,
    normal: np.ndarray,
    confidence: float,
    reference: np.ndarray,
    counts: dict[str, int],
) -> Surface | None:
    """Build a valid oriented-box ``Surface`` from plane inliers, or ``None`` to skip."""
    normal = _unit(normal, fallback=np.array([0.0, 1.0, 0.0], dtype=np.float64))
    abs_ny = abs(float(normal[1]))

    if abs_ny > HORIZONTAL_NORMAL_Y:
        if normal[1] < 0.0:
            normal = -normal
        plane_y = float(np.median(inlier_points[:, 1]))
        if plane_y <= FLOOR_MAX_Y_M + 1e-3:
            kind = "floor"
        elif STEP_MIN_Y_M - 1e-3 <= plane_y <= STEP_MAX_Y_M + 1e-3:
            kind = "step"
        else:
            return None

        local_y = normal
        # Dominant horizontal direction from the inliers, then orthogonalised.
        centered = inlier_points - np.mean(inlier_points, axis=0)
        horizontal = np.column_stack([centered[:, 0], centered[:, 2]])
        try:
            _, _, vt = np.linalg.svd(horizontal, full_matrices=False)
            axis_x = np.array([vt[0, 0], 0.0, vt[0, 1]], dtype=np.float64)
        except np.linalg.LinAlgError:
            axis_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        local_x = axis_x - float(axis_x @ local_y) * local_y
        if float(np.linalg.norm(local_x)) < 1e-6:
            local_x = np.array([1.0, 0.0, 0.0], dtype=np.float64) - local_y[0] * local_y
        local_x = _unit(local_x, fallback=np.array([1.0, 0.0, 0.0], dtype=np.float64))
        local_z = np.cross(local_x, local_y)
        local_z = _unit(local_z, fallback=np.array([0.0, 0.0, 1.0], dtype=np.float64))
        # Re-orthogonalise in case of tiny numerical drift.
        local_x = _unit(np.cross(local_y, local_z), fallback=local_x)
        rotation = np.column_stack([local_x, local_y, local_z])

        proj_x = inlier_points @ local_x
        proj_y = inlier_points @ local_y
        proj_z = inlier_points @ local_z
        cx = 0.5 * (float(proj_x.min()) + float(proj_x.max()))
        cy = 0.5 * (float(proj_y.min()) + float(proj_y.max()))
        cz = 0.5 * (float(proj_z.min()) + float(proj_z.max()))
        center = cx * local_x + cy * local_y + cz * local_z
        size = np.array(
            [
                max(float(proj_x.max() - proj_x.min()), MIN_PLANE_EXTENT_M),
                HORIZONTAL_THICKNESS_M,
                max(float(proj_z.max() - proj_z.min()), MIN_PLANE_EXTENT_M),
            ],
            dtype=np.float64,
        )
    elif abs_ny < VERTICAL_NORMAL_Y:
        centroid = np.mean(inlier_points, axis=0)
        if float((reference - centroid) @ normal) < 0.0:
            normal = -normal
        elif abs(float((reference - centroid) @ normal)) < 1e-6:
            dominant = int(np.argmax(np.abs(normal)))
            if normal[dominant] < 0.0:
                normal = -normal

        local_z = normal
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        local_y = up - float(up @ local_z) * local_z
        if float(np.linalg.norm(local_y)) < 1e-6:
            local_y = np.array([1.0, 0.0, 0.0], dtype=np.float64) - local_z[0] * local_z
        local_y = _unit(local_y, fallback=up)
        local_x = _unit(np.cross(local_y, local_z), fallback=np.array([1.0, 0.0, 0.0], dtype=np.float64))
        local_y = _unit(np.cross(local_z, local_x), fallback=local_y)
        rotation = np.column_stack([local_x, local_y, local_z])

        proj_x = inlier_points @ local_x
        proj_y = inlier_points @ local_y
        proj_z = inlier_points @ local_z
        cx = 0.5 * (float(proj_x.min()) + float(proj_x.max()))
        cy = 0.5 * (float(proj_y.min()) + float(proj_y.max()))
        cz = 0.5 * (float(proj_z.min()) + float(proj_z.max()))
        center = cx * local_x + cy * local_y + cz * local_z
        height = max(float(proj_y.max() - proj_y.min()), MIN_PLANE_EXTENT_M)
        top = float(inlier_points[:, 1].max())
        kind = "fence" if (height <= FENCE_MAX_HEIGHT_M and top <= FENCE_MAX_TOP_M) else "wall"
        size = np.array(
            [
                max(float(proj_x.max() - proj_x.min()), MIN_PLANE_EXTENT_M),
                height,
                VERTICAL_THICKNESS_M,
            ],
            dtype=np.float64,
        )
    else:
        return None

    # Enforce right-handed orthonormal rotation even after floating-point drift.
    rotation = np.column_stack(
        [
            _unit(rotation[:, 0]),
            _unit(rotation[:, 1]),
            _unit(rotation[:, 2]),
        ]
    )
    if float(np.linalg.det(rotation)) < 0.0:
        rotation[:, 0] = -rotation[:, 0]
    normal = _unit(normal)
    confidence = float(np.clip(confidence, 0.01, 0.99))

    counts[kind] = counts.get(kind, 0) + 1
    surface_id = f"depth_{kind}_{counts[kind]}"
    try:
        return Surface(
            id=surface_id,
            kind=kind,
            center=center,
            normal=normal,
            size=size,
            rotation=rotation,
            confidence=confidence,
        )
    except ValueError:
        return None


def extract_planes_ransac(
    points_world: np.ndarray,
    *,
    seed: int = 0,
    max_planes: int = 6,
    distance_thresh_m: float = 0.06,
    min_inliers: int = 80,
) -> list[Surface]:
    """Extract deterministic dominant horizontal/vertical planes with seeded RANSAC."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise CameraFluxError(f"seed must be a non-negative integer, got {seed!r}.")
    seed_int = int(seed)
    pts = _as_float64("World points", points_world)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise CameraFluxError(f"World points must have shape (N, 3), got {pts.shape}.")
    if pts.shape[0] == 0:
        return []
    finite_mask = np.isfinite(pts).all(axis=1)
    pts = pts[finite_mask]
    if pts.shape[0] < 3:
        return []

    try:
        max_planes_int = int(max_planes)
        min_inliers_int = int(min_inliers)
        thresh = float(distance_thresh_m)
    except (TypeError, ValueError) as exc:
        raise CameraFluxError(f"Invalid RANSAC parameters: {exc}.") from exc
    if not np.isfinite(thresh) or thresh <= 0.0:
        raise CameraFluxError("distance_thresh_m must be a positive finite number.")
    if max_planes_int <= 0 or min_inliers_int < 3 or pts.shape[0] < min_inliers_int:
        return []

    # Deterministic reference point for outward-facing vertical planes.
    reference = np.mean(pts, axis=0)
    rng = np.random.default_rng(seed_int)
    used = np.zeros(pts.shape[0], dtype=bool)
    surfaces: list[Surface] = []
    counts: dict[str, int] = {}
    iterations = 300

    for _ in range(max_planes_int):
        remaining_indices = np.flatnonzero(~used)
        if remaining_indices.size < min_inliers_int:
            break
        remaining = pts[remaining_indices]
        if remaining.shape[0] < 3:
            break

        best_key: tuple[int, float] | None = None
        best_plane: tuple[np.ndarray, float] | None = None
        for _iteration in range(iterations):
            pick = rng.choice(remaining.shape[0], size=3, replace=False)
            p0, p1, p2 = remaining[pick]
            normal = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(normal))
            if norm < 1e-8:
                continue
            normal = normal / norm
            abs_ny = abs(float(normal[1]))
            if not (abs_ny > HORIZONTAL_NORMAL_Y or abs_ny < VERTICAL_NORMAL_Y):
                continue
            offset = float(normal @ p0)
            distances = np.abs(remaining @ normal - offset)
            inlier_mask = distances <= thresh
            count = int(inlier_mask.sum())
            if count < min_inliers_int:
                continue
            score = float(np.minimum(distances[inlier_mask], thresh).mean())
            key = (count, -score)
            if best_key is None or key > best_key:
                best_key = key
                best_plane = (normal, offset)

        if best_plane is None:
            break
        normal, offset = best_plane

        # Refine the plane with SVD on its inliers (two passes).
        for _pass in range(2):
            distances = np.abs(remaining @ normal - offset)
            inlier_pts = remaining[distances <= thresh]
            if inlier_pts.shape[0] < 3:
                break
            centroid = np.mean(inlier_pts, axis=0)
            centered = inlier_pts - centroid
            try:
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
            except np.linalg.LinAlgError:
                break
            new_normal = vt[-1]
            norm = float(np.linalg.norm(new_normal))
            if norm < 1e-9:
                break
            new_normal = new_normal / norm
            if float(new_normal @ normal) < 0.0:
                new_normal = -new_normal
            normal = new_normal
            offset = float(normal @ centroid)

        abs_ny = abs(float(normal[1]))
        if not (abs_ny > HORIZONTAL_NORMAL_Y or abs_ny < VERTICAL_NORMAL_Y):
            # Refinement moved away from an accepted orientation; skip its inliers.
            global_inliers = (~used) & (np.abs(pts @ normal - offset) <= thresh)
            used[global_inliers] = True
            continue

        global_distances = np.abs(pts @ normal - offset)
        inlier_global = (~used) & (global_distances <= thresh)
        inlier_count = int(inlier_global.sum())
        if inlier_count < min_inliers_int:
            break
        inlier_pts = pts[inlier_global]
        inlier_distances = global_distances[inlier_global]

        rms = float(np.sqrt(np.mean(inlier_distances ** 2)))
        quality = float(np.clip(1.0 - rms / thresh, 0.0, 1.0))
        support = min(1.0, inlier_count / float(max(4 * min_inliers_int, 1)))
        confidence = float(np.clip(0.35 + 0.4 * quality + 0.25 * support, 0.05, 0.99))

        surface = _plane_surface_from_inliers(inlier_pts, normal, confidence, reference, counts)
        used[inlier_global] = True
        if surface is not None:
            surfaces.append(surface)

    return surfaces


def _surface_aabb(surface: Surface) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(surface.center, dtype=np.float64)
    rotation = np.asarray(surface.rotation, dtype=np.float64)
    half_extent = np.abs(rotation) @ (np.asarray(surface.size, dtype=np.float64) * 0.5)
    return center - half_extent, center + half_extent


def _aabb_distance(
    min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray
) -> float:
    gaps = np.maximum(0.0, np.maximum(min_a - max_b, min_b - max_a))
    return float(np.linalg.norm(gaps))


def _actor_bounds(motion: Motion) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        positions = joint_positions(motion)
    except (TypeError, ValueError):
        return None
    if positions.size == 0:
        return None
    points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] == 0:
        return None
    return points.min(axis=0), points.max(axis=0)


def _surfaces_overlap(a: Surface, b: Surface) -> bool:
    """Whether two same-kind surfaces represent the same physical plane."""
    if a.kind != b.kind:
        return False
    na = _unit(np.asarray(a.normal, dtype=np.float64))
    nb = _unit(np.asarray(b.normal, dtype=np.float64))
    if float(na @ nb) < 0.85:
        return False
    ca = np.asarray(a.center, dtype=np.float64)
    cb = np.asarray(b.center, dtype=np.float64)
    a_horizontal = abs(float(na[1])) >= 0.7
    b_horizontal = abs(float(nb[1])) >= 0.7
    if a_horizontal != b_horizontal:
        return False
    if a_horizontal:
        top_a = float(ca[1] + 0.5 * float(np.asarray(a.size)[1]) * float(na[1]))
        top_b = float(cb[1] + 0.5 * float(np.asarray(b.size)[1]) * float(nb[1]))
        if abs(top_a - top_b) > 0.15:
            return False
        horizontal_distance = float(np.hypot(ca[0] - cb[0], ca[2] - cb[2]))
        return horizontal_distance <= 1.0
    offset = abs(float((cb - ca) @ na))
    if offset > 0.25:
        return False
    delta = cb - ca
    tangent = delta - na * float(delta @ na)
    return float(np.linalg.norm(tangent)) <= 1.2


def merge_depth_surfaces(
    base_scene: Scene | None,
    depth_surfaces: Sequence[Surface],
    *,
    motion: Motion,
) -> Scene:
    """Merge depth-extracted planes into ``base_scene`` without altering contact geometry."""
    base_surfaces = list(base_scene.surfaces) if base_scene is not None else []
    contacts: list[SceneContact] = list(base_scene.contacts) if base_scene is not None else []
    actor_bounds = _actor_bounds(motion)

    kept: list[Surface] = list(base_surfaces)
    used_ids = {surface.id for surface in kept}
    counters: dict[str, int] = {}

    for raw in depth_surfaces:
        if not isinstance(raw, Surface):
            continue
        if actor_bounds is not None:
            actor_min, actor_max = actor_bounds
            surf_min, surf_max = _surface_aabb(raw)
            if _aabb_distance(surf_min, surf_max, actor_min, actor_max) > MAX_TRAJECTORY_DISTANCE_M + 1e-9:
                continue
        if any(_surfaces_overlap(raw, existing) for existing in kept):
            continue

        kind = raw.kind
        number = counters.get(kind, 0) + 1
        candidate_id = f"depth_{kind}_{number}"
        while candidate_id in used_ids:
            number += 1
            candidate_id = f"depth_{kind}_{number}"
        counters[kind] = number
        used_ids.add(candidate_id)

        kept.append(
            Surface(
                id=candidate_id,
                kind=kind,
                center=np.array(raw.center, dtype=np.float64).copy(),
                normal=np.array(raw.normal, dtype=np.float64).copy(),
                size=np.array(raw.size, dtype=np.float64).copy(),
                rotation=np.array(raw.rotation, dtype=np.float64).copy(),
                confidence=float(raw.confidence),
            )
        )

    return Scene(surfaces=kept, contacts=contacts)


def _damaged_depth_weights_error(path: Path, exc: BaseException | str) -> CameraFluxError:
    return CameraFluxError(
        f"Failed to load Depth Anything V2 Small weights: {path} appears incomplete or damaged ({exc}). "
        f"Delete {path} and re-download depth-anything/Depth-Anything-V2-Small-hf into "
        f"{path if path.is_dir() else path.parent}, or run without --depth-scene."
    )


def _unreadable_depth_weights_error(path: Path, exc: OSError) -> CameraFluxError:
    return CameraFluxError(
        f"Failed to load Depth Anything V2 Small weights: cannot read {path} "
        f"({type(exc).__name__}: {exc}). Close any program using this file or check its permissions "
        "and try again."
    )


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _parse_json_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {raw!r}")
    return value


def _load_json_strict(text: str) -> object:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        parse_float=_parse_json_float,
    )


def _validate_json_config(path: Path) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise _unreadable_depth_weights_error(path, exc) from exc
    except UnicodeDecodeError as exc:
        raise _damaged_depth_weights_error(path, f"{type(exc).__name__}: {exc}") from exc
    try:
        parsed = _load_json_strict(text)
    except (
        json.JSONDecodeError,
        ValueError,
        TypeError,
        IndexError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise _damaged_depth_weights_error(path, f"{type(exc).__name__}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise _damaged_depth_weights_error(
            path, f"JSON root must be an object, got {type(parsed).__name__}"
        )


def _validate_safetensors_file(path: Path) -> None:
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                raise ValueError("file is shorter than the 8-byte safetensors header length")
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or 8 + header_len > file_size:
                raise ValueError(f"invalid header length {header_len} for file size {file_size}")
            header_bytes = fh.read(header_len)
            if len(header_bytes) < header_len:
                raise ValueError("header is truncated")
    except OSError as exc:
        raise _unreadable_depth_weights_error(path, exc) from exc
    except (ValueError, struct.error, OverflowError) as exc:
        raise _damaged_depth_weights_error(path, f"{type(exc).__name__}: {exc}") from exc

    try:
        header = _load_json_strict(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("header is not a JSON object")
        max_end = 0
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"tensor {key!r} header is not an object")
            offsets = entry.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"invalid data_offsets for tensor {key!r}")
            start, end = offsets
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
            ):
                raise ValueError(f"invalid data_offsets for tensor {key!r}")
            if start < 0 or end < start:
                raise ValueError(f"invalid data_offsets for tensor {key!r}")
            if end > max_end:
                max_end = end
        if 8 + header_len + max_end > file_size:
            raise ValueError(
                f"tensor data is truncated (expected at least {8 + header_len + max_end} bytes, got {file_size})"
            )
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        RecursionError,
        OSError,
    ) as exc:
        raise _damaged_depth_weights_error(path, f"{type(exc).__name__}: {exc}") from exc


def _validate_depth_weight_files(model_dir: Path) -> None:
    for name in DEPTH_REQUIRED_FILES:
        path = model_dir / name
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise _unreadable_depth_weights_error(path, exc) from exc
        if size <= 0:
            raise _damaged_depth_weights_error(path, "file is empty")
        if name.endswith(".json"):
            _validate_json_config(path)
        elif name.endswith(".safetensors"):
            _validate_safetensors_file(path)


def _check_depth_weights(weights_dir: Path) -> Path:
    model_dir = Path(weights_dir) / DEPTH_MODEL_DIR
    missing = [name for name in DEPTH_REQUIRED_FILES if not (model_dir / name).is_file()]
    if missing:
        raise CameraFluxError(
            f"Optional Depth Anything V2 Small weights are missing in {model_dir} "
            f"(missing: {', '.join(missing)}). Download depth-anything/Depth-Anything-V2-Small-hf "
            f"(Apache-2.0, ~95 MB) into {model_dir}, or run without --depth-scene."
        )
    _validate_depth_weight_files(model_dir)
    return model_dir


def _release_resources(torch_module: object | None, model: object | None, processor: object | None, device: object | None) -> None:
    """Collect released depth objects, then empty the CUDA cache; never raises."""
    if model is not None:
        try:
            del model
        except Exception:
            pass
    if processor is not None:
        try:
            del processor
        except Exception:
            pass
    try:
        gc.collect()
    except Exception:
        pass
    if torch_module is not None:
        try:
            device_type = getattr(device, "type", device if isinstance(device, str) else None)
            if device_type == "cuda":
                torch_module.cuda.empty_cache()
        except Exception:
            pass


def _read_sampled_rgb_frames(video_path: Path, indices: Sequence[int]) -> list[np.ndarray]:
    path = Path(video_path)
    if not path.is_file():
        raise CameraFluxError(f"Video file not found for depth scene estimation: {path}.")
    wanted = sorted({int(i) for i in indices})
    if not wanted:
        return []
    if wanted[0] < 0:
        raise CameraFluxError("Depth scene frame indices must be non-negative.")

    try:
        cap = cv2.VideoCapture(str(path), getattr(cv2, "CAP_FFMPEG", 0))
    except cv2.error as exc:
        raise CameraFluxError(
            f"Cannot open video file for depth scene estimation: {path} ({exc}). "
            "The file may not be a valid video or may use an unsupported codec."
        ) from exc
    frames: list[np.ndarray] = []
    try:
        is_opened = getattr(cap, "isOpened", None)
        if callable(is_opened) and not is_opened():
            raise CameraFluxError(
                f"Cannot open video file for depth scene estimation: {path}. "
                "The file may not be a valid video or may use an unsupported codec."
            )
        last = wanted[-1]
        next_wanted = 0
        for frame_index in range(last + 1):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise CameraFluxError(
                    f"Video ended early at frame {frame_index} while reading {path} for depth scene estimation."
                )
            if frame_index == wanted[next_wanted]:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                next_wanted += 1
                if next_wanted >= len(wanted):
                    break
    except cv2.error as exc:
        raise CameraFluxError(
            f"Failed to decode video frames from {path} for depth scene estimation ({exc}). "
            "The file may be damaged or use an unsupported codec."
        ) from exc
    finally:
        try:
            cap.release()
        except Exception:
            pass
    return frames


def _predicted_inverse_depth(outputs: object) -> np.ndarray:
    depth = getattr(outputs, "predicted_depth", None)
    if depth is None and isinstance(outputs, dict):
        depth = outputs.get("predicted_depth")
    if depth is None:
        try:
            depth = outputs["predicted_depth"]  # type: ignore[index]
        except (TypeError, KeyError, IndexError):
            depth = None
    if depth is None:
        raise CameraFluxError("Depth Anything V2 Small returned no predicted_depth output.")
    if hasattr(depth, "detach"):
        depth = depth.detach().float().cpu().numpy()
    array = np.asarray(depth, dtype=np.float64)
    if array.ndim == 4:
        array = array[0, 0]
    elif array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise CameraFluxError(f"Depth Anything V2 Small returned an unexpected depth shape {array.shape}.")
    return array


def _visible_joint_mask(evidence: Evidence | None, frame_index: int, joints_count: int) -> np.ndarray | None:
    if evidence is None or joints_count <= 0:
        return None
    try:
        keypoints = np.asarray(evidence.keypoints, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if keypoints.ndim != 3 or keypoints.shape[0] <= frame_index or keypoints.shape[1] < joints_count:
        return None
    row = keypoints[frame_index, :joints_count]
    mask = np.isfinite(row).all(axis=1) & (row[:, 2] >= 0.5)
    if int(mask.sum()) < 4:
        return None
    return mask


def _actor_box_for_frame(
    evidence: Evidence | None,
    frame_index: int,
    joints_cam: np.ndarray,
    intrinsics: np.ndarray,
    joints_count: int,
) -> list[float] | None:
    if evidence is not None:
        try:
            keypoints = np.asarray(evidence.keypoints, dtype=np.float64)
        except (TypeError, ValueError):
            keypoints = None
        if (
            keypoints is not None
            and keypoints.ndim == 3
            and keypoints.shape[0] > frame_index
            and keypoints.shape[1] >= joints_count
            and joints_count > 0
        ):
            row = keypoints[frame_index, :joints_count]
            mask = np.isfinite(row).all(axis=1) & (row[:, 2] >= 0.5)
            if bool(mask.any()):
                xs = row[mask, 0]
                ys = row[mask, 1]
                return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    if joints_count <= 0:
        return None
    k = _valid_intrinsics(intrinsics)
    z = joints_cam[:, 2]
    valid = z > MIN_CAMERA_Z_M
    if not bool(valid.any()):
        return None
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * joints_cam[valid, 0] / z[valid] + cx
        v = fy * joints_cam[valid, 1] / z[valid] + cy
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        return None
    return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]


def _clip_frame_count(motion: Motion, evidence: Evidence | None, camera: Camera) -> int:
    frames = len(motion.rotations)
    if frames > 0:
        return frames
    if evidence is not None:
        try:
            count = len(evidence.keypoints)
        except TypeError:
            count = 0
        if count > 0:
            return count
    return max(1, int(camera.frame_count))


def estimate_depth_surfaces(
    video_path: Path,
    motion: Motion,
    camera: Camera,
    evidence: Evidence,
    *,
    weights_dir: Path,
    base_scene: Scene | None = None,
    sample_count: int = 8,
) -> Scene:
    """Estimate static scene surfaces from monocular depth on sampled frames.

    Loads ``DepthAnythingForDepthEstimation`` strictly offline from
    ``weights_dir / "depth-anything-v2-small"``, calibrates metric depth per
    sampled frame, back-projects background pixels, extracts planes with
    deterministic RANSAC, and merges them into ``base_scene``.  Model/GPU
    resources are always released in ``finally``.
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)) or int(sample_count) < 1:
        raise CameraFluxError(f"sample_count must be a positive integer, got {sample_count!r}.")
    sample_count = int(sample_count)

    model_dir = Path(weights_dir) / DEPTH_MODEL_DIR
    torch_module = None
    model = None
    processor = None
    device = None
    dtype = None
    inputs = None
    pixel_values = None
    outputs = None
    try:
        model_dir = _check_depth_weights(weights_dir)
        try:
            import torch as torch_module
        except ImportError as exc:
            raise CameraFluxError(
                "Optional depth scene estimation needs PyTorch, which is installed with camera-flux."
            ) from exc
        try:
            import transformers as transformers_module
            image_processor_cls = getattr(transformers_module, "AutoImageProcessor")
            depth_model_cls = getattr(transformers_module, "DepthAnythingForDepthEstimation")
        except (ImportError, AttributeError) as exc:
            raise CameraFluxError(
                "Optional depth scene estimation needs transformers (DepthAnythingForDepthEstimation). "
                "Install the requirements or run without --depth-scene."
            ) from exc

        device = torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")
        dtype = torch_module.float32

        try:
            processor = image_processor_cls.from_pretrained(str(model_dir), local_files_only=True)
            model = depth_model_cls.from_pretrained(str(model_dir), local_files_only=True)
            model.to(device)
            model.eval()
        except Exception as exc:
            if isinstance(exc, CameraFluxError):
                raise
            if is_oom_error(exc):
                raise CameraFluxError(
                    "Not enough memory while loading Depth Anything V2 Small. "
                    "Close other programs or run without --depth-scene."
                ) from exc
            if (
                isinstance(
                    exc,
                    (
                        OSError,
                        ValueError,
                        RuntimeError,
                        EOFError,
                        KeyError,
                        TypeError,
                        IndexError,
                        OverflowError,
                        RecursionError,
                    ),
                )
                or type(exc).__name__ in ("SafetensorError", "JSONDecodeError")
            ):
                raise _damaged_depth_weights_error(model_dir, exc) from exc
            raise

        total_frames = _clip_frame_count(motion, evidence, camera)
        count = min(sample_count, total_frames)
        frame_indices = np.unique(
            np.rint(np.linspace(0, total_frames - 1, num=count)).astype(np.int64)
        ).tolist()
        frames = _read_sampled_rgb_frames(Path(video_path), frame_indices)
        if len(frames) != len(frame_indices):
            raise CameraFluxError(
                f"Expected {len(frame_indices)} sampled frame(s) for depth scene estimation, got {len(frames)}."
            )

        world_positions = joint_positions(motion) if len(motion.rotations) else None
        intrinsics = _valid_intrinsics(camera.intrinsics)
        point_clouds: list[np.ndarray] = []

        with torch_module.inference_mode():
            for frame_index, frame in zip(frame_indices, frames):
                inputs = processor(images=frame, return_tensors="pt")
                try:
                    pixel_values = inputs["pixel_values"]
                except (TypeError, KeyError):
                    pixel_values = inputs.pixel_values
                if hasattr(pixel_values, "to"):
                    pixel_values = pixel_values.to(device=device, dtype=dtype)
                else:
                    pixel_values = torch_module.as_tensor(pixel_values, device=device, dtype=dtype)

                outputs = model(pixel_values=pixel_values)
                inv_depth = _predicted_inverse_depth(outputs)
                inputs = None
                pixel_values = None
                outputs = None
                frame_h, frame_w = frame.shape[:2]
                if inv_depth.shape != (frame_h, frame_w):
                    inv_depth = cv2.resize(
                        inv_depth, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR
                    ).astype(np.float64)

                rotation = np.asarray(camera.rotation_at(frame_index), dtype=np.float64)
                position = np.asarray(camera.position_at(frame_index), dtype=np.float64)
                if world_positions is not None and len(world_positions):
                    source_index = min(int(frame_index), len(world_positions) - 1)
                    joints_world = np.asarray(world_positions[source_index], dtype=np.float64)
                    joints_cam = (joints_world - position) @ rotation
                else:
                    joints_cam = np.empty((0, 3), dtype=np.float64)

                mask = _visible_joint_mask(evidence, frame_index, len(joints_cam))
                visible_joints = joints_cam[mask] if mask is not None else joints_cam
                depth_m, _confidence = calibrate_metric_depth(
                    inv_depth, visible_joints, intrinsics, min_points=4
                )
                actor_box = _actor_box_for_frame(
                    evidence, frame_index, joints_cam, intrinsics, len(joints_cam)
                )
                points = backproject_background(
                    depth_m,
                    intrinsics,
                    rotation,
                    position,
                    actor_box=actor_box,
                    stride=4,
                )
                if len(points):
                    point_clouds.append(points)

        if point_clouds:
            points_all = np.concatenate(point_clouds, axis=0)
            if points_all.shape[0] > MAX_POINTS_FOR_RANSAC:
                rng = np.random.default_rng(0)
                keep = rng.choice(points_all.shape[0], size=MAX_POINTS_FOR_RANSAC, replace=False)
                keep.sort()
                points_all = points_all[keep]
            depth_surfaces = extract_planes_ransac(points_all)
        else:
            depth_surfaces = []

        return merge_depth_surfaces(base_scene, depth_surfaces, motion=motion)
    except Exception as exc:
        if isinstance(exc, CameraFluxError):
            raise
        if is_oom_error(exc):
            raise CameraFluxError(
                "Not enough memory while running Depth Anything V2 Small. "
                "Close other programs or run without --depth-scene."
            ) from exc
        raise
    finally:
        inputs = None
        pixel_values = None
        outputs = None
        model = None
        processor = None
        _release_resources(torch_module, model, processor, device)

"""Conversion from GEM-X / SOMA-X outputs into camera_flux shared types."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from camera_flux.types import Motion, default_intrinsics


def build_intrinsics(width: int, height: int, focal_px: float | None = None) -> np.ndarray:
    """Single camera matrix handed to every GEM-X stage and returned in ``Camera``."""
    if focal_px is None:
        return default_intrinsics(width, height)
    focal = float(focal_px)
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError(f"focal_px must be finite and positive, got {focal_px!r}")
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors to proper SO(3) matrices.

    Avoids ``soma.geometry.transforms.rotvec_to_matrix`` (broken in py-soma-x 0.3.3).
    """
    vec = np.asarray(rotvec, dtype=np.float64)
    shape = vec.shape[:-1]
    mats = Rotation.from_rotvec(vec.reshape(-1, 3)).as_matrix()
    return mats.reshape(*shape, 3, 3)


def build_motion(
    *,
    fps: float,
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
    joint_names: np.ndarray,
    parents: np.ndarray,
    rest_positions: np.ndarray,
    rest_orientations: np.ndarray,
) -> Motion:
    """Assemble a ``Motion`` from SOMA public 77-joint axis-angle parameters.

    ``global_orient`` is ``(T, 3)`` for Hips, ``body_pose`` is ``(T, 76, 3)`` or
    ``(T, 228)`` for the remaining 76 joints, and ``transl`` is ``(T, 3)`` world
    Hips position in metres.
    """
    g = np.asarray(global_orient, dtype=np.float64)
    b = np.asarray(body_pose, dtype=np.float64)
    t = np.asarray(transl, dtype=np.float64)
    if b.ndim == 2 and b.shape[1] == 76 * 3:
        b = b.reshape(b.shape[0], 76, 3)
    if g.ndim != 2 or g.shape[1] != 3:
        raise ValueError(f"global_orient must have shape (T, 3), got {g.shape}")
    if b.ndim != 3 or b.shape != (g.shape[0], 76, 3):
        raise ValueError(f"body_pose must have shape (T, 76, 3), got {b.shape}")
    if t.shape != (g.shape[0], 3):
        raise ValueError(f"transl must have shape (T, 3), got {t.shape}")

    rot_all = np.concatenate([g[:, None, :], b], axis=1)
    return Motion(
        fps=float(fps),
        joint_names=np.asarray(joint_names, dtype=str),
        parents=np.asarray(parents, dtype=np.int64),
        rest_positions=np.asarray(rest_positions, dtype=np.float64),
        rest_orientations=np.asarray(rest_orientations, dtype=np.float64),
        rotations=rotvec_to_matrix(rot_all),
        root_positions=t,
    )


def extract_soma_rig(
    soma_adapter,
    identity_coeffs,
    scale_params,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(joint_names, parents, rest_positions, rest_orientations)`` for 77 public joints.

    Uses the actor's sequence-mean identity and scale (matching
    ``SomaFixedGs1BodyAdapter``'s two-phase evaluation) and skips SOMA's virtual
    ``Root`` joint at index 0.
    """
    import torch

    with torch.inference_mode():
        ident = torch.as_tensor(identity_coeffs, dtype=torch.float32)
        scale = torch.as_tensor(scale_params, dtype=torch.float32)
        if ident.ndim == 3:
            ident = ident.mean(dim=1, keepdim=True)
        elif ident.ndim == 2:
            ident = ident[:, None, :]
        if scale.ndim == 3:
            scale = scale.mean(dim=1, keepdim=True)
        elif scale.ndim == 2:
            scale = scale[:, None, :]

        device = soma_adapter.runtime_config.device
        zero_out = soma_adapter(
            global_orient=torch.zeros(1, 1, 3, dtype=torch.float32, device=device),
            body_pose=torch.zeros(1, 1, 76, 3, dtype=torch.float32, device=device),
            identity_coeffs=ident.to(device),
            scale_params=scale.to(device),
            transl=torch.zeros(1, 1, 3, dtype=torch.float32, device=device),
            return_joints_only=True,
        )
        rt = soma_adapter.runtime
        names = np.array([str(n) for n in rt.public_joint_names[1:]], dtype=str)
        parents = np.array([int(p) - 1 for p in rt.output_joint_parent_ids.tolist()[1:]], dtype=np.int64)
        rest_positions = zero_out["joints"][0, 0].detach().cpu().numpy().astype(np.float64)
        ref = rt.get_reference_pose(version="0.2.0").detach().cpu().numpy().astype(np.float64)
        if ref.ndim == 3 and ref.shape[-2:] == (4, 4):
            ref = ref[:, :3, :3]
        rest_orientations = ref[1:]  # skip virtual Root (identity)
    return names, parents, rest_positions, rest_orientations


def _project_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def fit_fixed_world_from_camera(
    global_orient_cam: np.ndarray,
    global_orient_world: np.ndarray,
    *,
    r_w2c: np.ndarray | None = None,
    frame_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute one constant gravity-aligned ``world_from_camera`` rotation (3, 3).

    Extracts the mean camera-space gravity ("up") direction from the frame-wise
    ``R_world @ R_cam.T`` pairs, eliminating GEM-X's accumulated yaw drift while
    keeping world space right-handed, ``+Y`` up, and camera forward near ``+Z``.
    With a turning camera, ``r_w2c`` ``(T, 3, 3)`` (camera 0 to camera t) brings every
    sample into the first camera, and the result is the rotation of that camera.
    When ``frame_mask`` is given, only selected frames contribute to the mean.
    """
    r_c = rotvec_to_matrix(global_orient_cam)
    r_w = rotvec_to_matrix(global_orient_world)
    if r_c.shape != r_w.shape or r_c.ndim != 3 or r_c.shape[1:] != (3, 3):
        raise ValueError(f"Expected matching (T, 3) axis-angle arrays, got {r_c.shape} and {r_w.shape}")

    r_c2w = r_w @ np.swapaxes(r_c, -1, -2)
    if r_w2c is not None:
        r_c2w = r_c2w @ np.asarray(r_w2c, dtype=np.float64)

    if frame_mask is not None:
        mask = np.asarray(frame_mask, dtype=bool)
        if mask.shape != (len(r_c),):
            raise ValueError(f"frame_mask must have shape ({len(r_c)},), got {mask.shape}")
        if mask.any():
            r_c2w = r_c2w[mask]

    # World +Y expressed in camera coordinates for each frame.
    up_cam_samples = r_c2w[:, 1, :]  # row 1 of R_c2w is R_c2w.T @ [0, 1, 0]
    up_cam = up_cam_samples.mean(axis=0)
    up_norm = np.linalg.norm(up_cam)
    if up_norm < 1e-6:
        raise ValueError("Cannot determine gravity direction from camera/world orientations")
    y_axis = up_cam / up_norm

    # Keep camera optical axis (+Z in OpenCV) projected onto the horizontal plane as world +Z.
    fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_axis = fwd - np.dot(fwd, y_axis) * y_axis
    z_norm = np.linalg.norm(z_axis)
    if z_norm < 1e-6:
        # Degenerate straight-up/down camera: fall back to chordal mean of R_c2w.
        return _project_so3(r_c2w.mean(axis=0))
    z_axis /= z_norm
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=0)


def smooth_depth_preserve_rays(
    transl_cam: np.ndarray,
    fps: float,
    *,
    sigma_seconds: float = 0.12,
) -> np.ndarray:
    """Smooth camera-space depth Z while scaling (X, Y) so 2D projections stay exact."""
    t_cam = np.asarray(transl_cam, dtype=np.float64).copy()
    if t_cam.ndim != 2 or t_cam.shape[1] != 3:
        raise ValueError(f"Expected transl_cam of shape (T, 3), got {t_cam.shape}")
    sigma_frames = float(sigma_seconds) * float(fps)
    if len(t_cam) < 3 or sigma_frames <= 0.0:
        return t_cam
    z_raw = np.maximum(t_cam[:, 2], 1e-6)
    z_smooth = gaussian_filter1d(z_raw, sigma=sigma_frames, mode="nearest")
    scale = z_smooth / z_raw
    t_cam[:, 0] *= scale
    t_cam[:, 1] *= scale
    t_cam[:, 2] = z_smooth
    return t_cam

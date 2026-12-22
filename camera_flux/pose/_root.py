"""Camera orientation and position over time, the same code for static and moving cameras.

A static camera is the special case ``R_w2c = identity`` with one camera position.
All operations are linear in clip length ``T``.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ._convert import fit_fixed_world_from_camera

CAMERA_PATH_SIGMA_SECONDS = 0.1


def world_from_camera_rotations(
    global_orient_cam: np.ndarray,
    global_orient_world: np.ndarray,
    r_w2c: np.ndarray,
    *,
    frame_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Gravity-aligned ``world_from_camera`` rotation of every frame, ``(T, 3, 3)``.

    ``r_w2c`` turns camera-0 coordinates into camera-t coordinates.
    """
    r_w2c = np.asarray(r_w2c, dtype=np.float64)
    first = fit_fixed_world_from_camera(
        global_orient_cam, global_orient_world, r_w2c=r_w2c, frame_mask=frame_mask
    )
    return first @ np.swapaxes(r_w2c, -1, -2)


def camera_path(
    delta: np.ndarray,
    contact_any: np.ndarray,
    fit_mask: np.ndarray,
    fps: float,
    *,
    moving: bool,
) -> np.ndarray:
    """Camera position ``(T, 3)`` from ``delta`` = planted root minus camera-relative root.

    Only frames with a foot on the floor say where the camera is. A static camera gets
    one position (their median); a moving one a slow path through them, bridged in flight.
    """
    delta = np.asarray(delta, dtype=np.float64)
    contact = np.asarray(contact_any, dtype=bool)
    fit = np.asarray(fit_mask, dtype=bool)
    use = fit & contact
    for fallback in (contact, fit, np.ones_like(fit)):
        if use.any():
            break
        use = fallback
    if not moving:
        return np.broadcast_to(np.median(delta[use], axis=0), delta.shape).copy()
    frames = np.arange(len(delta))
    path = np.stack([np.interp(frames, frames[use], delta[use, c]) for c in range(3)], axis=1)
    return gaussian_filter1d(
        path, sigma=CAMERA_PATH_SIGMA_SECONDS * fps, axis=0, mode="nearest"
    )


def mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """The one rotation closest to all of them, used for the exported static camera."""
    return Rotation.from_matrix(rotations).mean().as_matrix()

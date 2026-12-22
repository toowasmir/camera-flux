"""Two-bone leg IK, shared by the soft landing (edit.py) and the filler (fill/)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation that brings the unit vector ``a`` onto ``b``."""
    cross = np.cross(a, b)
    sine = float(np.linalg.norm(cross))
    if sine < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(cross / sine * np.arctan2(sine, float(a @ b))).as_matrix()


def solve_leg(upper: float, lower: float, origin: np.ndarray, target: np.ndarray, reference: np.ndarray,
              thigh: np.ndarray, shin: np.ndarray, forward: np.ndarray, stiffen: float):
    """World rotations of thigh and shin that put the hip at ``origin`` and the ankle at ``target``.

    ``reference`` is (hip, knee, ankle) of the pose with the world rotations ``thigh`` and ``shin``:
    the knee stays on the side where it is there, and the bones keep their twist. ``stiffen``
    (metres) pulls the knee ``forward``, so that a nearly straight leg never bends backwards.
    A target out of reach is not reached; the leg is never stretched.
    """
    hip, knee, ankle = reference
    old_axis = unit(ankle - hip)
    axis = unit(target - origin)
    distance = np.clip(np.linalg.norm(target - origin), abs(upper - lower) + 1e-6, upper + lower - 1e-6)
    bend = knee - hip
    bend = bend - old_axis * (bend @ old_axis)
    pole = turn(old_axis, axis) @ bend + stiffen * (forward - axis * (forward @ axis))
    pole = unit(pole - axis * (pole @ axis))
    along = (upper**2 - lower**2 + distance**2) / (2 * distance)
    new_knee = origin + along * axis + np.sqrt(max(upper**2 - along**2, 0.0)) * pole
    new_ankle = origin + distance * axis
    return (turn(unit(knee - hip), unit(new_knee - origin)) @ thigh,
            turn(unit(ankle - knee), unit(new_ankle - new_knee)) @ shin)

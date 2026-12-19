"""Shared test data."""

import numpy as np
import pytest

from camera_flux.types import Motion


def random_rotations(rng: np.random.Generator, shape: tuple) -> np.ndarray:
    q = rng.normal(size=shape + (4,))
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    return np.stack(rows, axis=-1).reshape(shape + (3, 3))


@pytest.fixture
def motion() -> Motion:
    """A small asymmetric skeleton with random rotations and non-trivial joint axes."""
    rng = np.random.default_rng(7)
    names = ["Hips", "Spine1", "Head", "HeadEnd", "LeftArm", "LeftHand", "RightLeg", "RightFoot"]
    rest = [[0, 1, 0], [0, 1.3, 0.02], [0, 1.6, 0], [0, 1.8, 0], [0.2, 1.45, 0], [0.7, 1.45, 0.03],
            [-0.1, 0.95, 0], [-0.12, 0.1, 0.05]]
    frames = 12
    return Motion(
        fps=25.0,
        joint_names=np.array(names),
        parents=np.array([-1, 0, 1, 2, 1, 4, 0, 6]),
        rest_positions=np.array(rest, dtype=np.float64),
        rest_orientations=random_rotations(rng, (len(names),)),
        rotations=random_rotations(rng, (frames, len(names))),
        root_positions=np.array([0, 1, 0]) + rng.normal(scale=0.3, size=(frames, 3)),
    )

import dataclasses

import numpy as np
import pytest

from camera_flux.types import ActorTrack, Motion, default_intrinsics, joint_positions


def test_identity_rotations_give_the_rest_pose(motion):
    still = dataclasses.replace(
        motion,
        rotations=np.broadcast_to(np.eye(3), motion.rotations.shape),
        root_positions=np.broadcast_to(motion.rest_positions[0], motion.root_positions.shape),
    )
    np.testing.assert_allclose(joint_positions(still)[3], motion.rest_positions, atol=1e-12)


def test_parent_rotation_moves_children():
    quarter_turn_z = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    bone = Motion(30, np.array(["a", "b"]), np.array([-1, 0]), np.array([[0.0, 0, 0], [1, 0, 0]]),
                  np.stack([np.eye(3)] * 2), np.stack([quarter_turn_z, np.eye(3)])[None], np.zeros((1, 3)))
    np.testing.assert_allclose(joint_positions(bone)[0, 1], [0, 1, 0], atol=1e-12)


def test_save_and_load(motion, tmp_path):
    motion.save(tmp_path / "motion.npz")
    loaded = Motion.load(tmp_path / "motion.npz")
    assert loaded.fps == motion.fps and list(loaded.joint_names) == list(motion.joint_names)
    np.testing.assert_array_equal(joint_positions(loaded), joint_positions(motion))


@pytest.mark.parametrize("change", [
    {"parents": np.array([-1, 2, 1, 2, 1, 4, 0, 6])},
    {"root_positions": np.zeros((3, 3))},
    {"fps": 0},
])
def test_bad_motion_is_rejected(motion, change):
    with pytest.raises(ValueError):
        dataclasses.replace(motion, **change)


def test_reflections_and_nan_are_rejected(motion):
    mirrored = motion.rotations.copy()
    mirrored[0, 0] = np.diag([1, 1, -1])
    with pytest.raises(ValueError, match="not rotations"):
        dataclasses.replace(motion, rotations=mirrored)
    with pytest.raises(ValueError, match="NaN"):
        ActorTrack(np.full((2, 4), np.nan), np.ones(2, bool))


def test_default_focal_length_is_the_diagonal():
    assert default_intrinsics(300, 400)[0, 0] == 500


def test_evidence_must_fit_the_motion():
    import pytest

    from camera_flux.types import Evidence

    good = Evidence(np.zeros((4, 77, 3)), np.tile(np.eye(3), (4, 1, 1)), np.zeros((4, 3)))
    assert good.keypoints.shape == (4, 77, 3)
    with pytest.raises(ValueError, match="camera_positions"):
        Evidence(np.zeros((4, 77, 3)), np.tile(np.eye(3), (4, 1, 1)), np.zeros((3, 3)))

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


def test_camera_static_and_moving_save_load(tmp_path):
    from camera_flux.types import Camera

    K = default_intrinsics(640, 480)
    static = Camera(K, np.eye(3), np.array([0.0, 1.5, -3.0]))
    assert not static.is_moving
    assert static.frame_count == 1
    np.testing.assert_array_equal(static.position_at(5), static.position)
    static.save(tmp_path / "static.npz")
    reloaded = Camera.load(tmp_path / "static.npz")
    assert not reloaded.is_moving
    np.testing.assert_allclose(reloaded.position, static.position)

    rots = np.tile(np.eye(3), (4, 1, 1))
    poss = np.array([[0.0, 1.5, -3.0], [0.1, 1.5, -3.0], [0.2, 1.5, -3.0], [0.3, 1.5, -3.0]])
    moving = Camera(K, rots[0], poss[0], rotations=rots, positions=poss)
    assert moving.is_moving
    assert moving.frame_count == 4
    np.testing.assert_allclose(moving.position_at(2), poss[2])
    np.testing.assert_allclose(moving.position_at(99), poss[-1])
    moving.save(tmp_path / "moving.npz")
    reloaded_m = Camera.load(tmp_path / "moving.npz")
    assert reloaded_m.is_moving
    np.testing.assert_allclose(reloaded_m.positions, poss)

    with pytest.raises(ValueError, match="both be set"):
        Camera(K, np.eye(3), np.zeros(3), rotations=rots)
    with pytest.raises(ValueError, match="positions"):
        Camera(K, np.eye(3), np.zeros(3), rotations=rots, positions=poss[:2])


def test_scene_surface_and_contact_validation():
    from camera_flux.types import Scene, SceneContact, Surface

    floor = Surface("floor", "floor", np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([4.0, 0.05, 4.0]), np.eye(3))
    fence = Surface("fence_1", "fence", np.array([0.0, 0.55, 1.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([2.0, 1.1, 0.12]), np.eye(3), confidence=0.85)
    c = SceneContact("RightHand", 10, 25, "fence_1", np.array([0.2, 1.1, 1.0]), np.array([0.0, 1.0, 0.0]))
    scene = Scene([floor, fence], [c])
    assert scene.surface("fence_1") is fence
    assert scene.surface("missing") is None

    with pytest.raises(ValueError, match="unknown surface"):
        Scene([floor], [c])
    with pytest.raises(ValueError, match="unique"):
        Scene([floor, floor], [])
    with pytest.raises(ValueError, match="unit vector"):
        Surface("bad", "wall", np.zeros(3), np.array([0.0, 2.0, 0.0]), np.ones(3), np.eye(3))
    with pytest.raises(ValueError, match="span"):
        SceneContact("LeftFoot", 10, 10, "floor", np.zeros(3), np.array([0.0, 1.0, 0.0]))

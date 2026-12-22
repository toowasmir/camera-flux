"""Edits on a small synthetic skeleton with legs, arms and one jump."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from camera_flux.edit import JumpHeight, Mirror, SoftLanding, Speed, Trim, apply_edits, find_flights
from camera_flux.types import CameraFluxError, Motion, joint_positions

FPS = 25.0
JOINTS = [("Hips", -1, (0, 0, 0))]
for side, x in (("Left", 0.1), ("Right", -0.1)):
    root = len(JOINTS)
    JOINTS += [
        (side + "Leg", 0, (x, -0.08, 0)),
        (side + "Shin", root, (x, -0.49, 0)),
        (side + "Foot", root + 1, (x, -0.88, 0)),
        (side + "ToeBase", root + 2, (x, -0.93, 0.12)),
        (side + "ToeEnd", root + 3, (x, -0.94, 0.18)),
        (side + "Hand", 0, (x * 6, 0.4, 0)),
    ]
NAMES = [j[0] for j in JOINTS]


def make_motion(frames=60, jump=(20, 30), height=0.6):
    """Standing with slightly bent knees; between ``jump`` frames the body flies."""
    rest = np.array([j[2] for j in JOINTS], float)
    rot = np.tile(np.eye(3), (frames, len(JOINTS), 1, 1))
    for side in ("Left", "Right"):
        leg, shin, foot = (NAMES.index(side + p) for p in ("Leg", "Shin", "Foot"))
        rot[:, leg] = Rotation.from_euler("x", -15, degrees=True).as_matrix()
        rot[:, shin] = Rotation.from_euler("x", 30, degrees=True).as_matrix()
        rot[:, foot] = Rotation.from_euler("x", -15, degrees=True).as_matrix()
    root = np.zeros((frames, 3))
    root[:, 1] = 0.915
    if jump:
        a, b = jump
        t = np.linspace(0, 1, b - a + 1)
        root[a : b + 1, 1] += 4 * height * t * (1 - t)
    return Motion(FPS, np.array(NAMES), np.array([j[1] for j in JOINTS]), rest,
                  np.tile(np.eye(3), (len(JOINTS), 1, 1)), rot, root)


def ids(*names):
    return [NAMES.index(n) for n in names]


FEET = ids("LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd")


def test_finds_the_jump():
    (flight,) = find_flights(make_motion())
    assert 19 <= flight.takeoff <= 22 and 28 <= flight.landing <= 31
    assert find_flights(make_motion(jump=None)) == []


def test_trim_and_input_unchanged():
    motion = make_motion()
    before = motion.rotations.copy()
    out = apply_edits(motion, [Trim(10, 40)])
    assert len(out.rotations) == 30
    np.testing.assert_allclose(joint_positions(out), joint_positions(motion)[10:40], atol=1e-9)
    np.testing.assert_array_equal(motion.rotations, before)


def test_speed_whole_and_span():
    motion = make_motion()
    out = apply_edits(motion, [Speed(2.0)])
    assert len(out.rotations) == 31
    np.testing.assert_allclose(out.root_positions[10], motion.root_positions[20], atol=0.05)
    slow = apply_edits(motion, [Speed(0.5, 20, 30)])
    assert 68 <= len(slow.rotations) <= 72
    np.testing.assert_allclose(slow.root_positions[:12], motion.root_positions[:12], atol=1e-9)
    assert slow.root_positions[:, 1].max() == pytest.approx(motion.root_positions[:, 1].max(), abs=0.02)
    # smooth at the borders: the step grows gradually from 0.5 to 1 frame, not at once
    walk = make_motion(jump=None)
    walk.root_positions[:, 0] = np.arange(60)
    steps = np.diff(apply_edits(walk, [Speed(0.5, 20, 30)]).root_positions[:, 0])
    assert steps.min() == pytest.approx(0.5, abs=0.02) and steps.max() == pytest.approx(1, abs=0.02)
    assert np.abs(np.diff(steps[:-1])).max() < 0.2


def test_speed_slerps_rotations():
    motion = make_motion(frames=11, jump=None)
    motion.rotations[:, 0] = Rotation.from_euler("y", (np.arange(11) * 10)[:, None], degrees=True).as_matrix()
    out = apply_edits(motion, [Speed(0.5)])
    angles = Rotation.from_matrix(out.rotations[:, 0]).as_euler("yxz", degrees=True)[:, 0]
    np.testing.assert_allclose(angles, np.arange(21) * 5, atol=1e-6)


def test_mirror_matches_joint_positions():
    motion = make_motion()
    motion.rest_positions[NAMES.index("LeftHand"), 0] = 0.63  # not quite symmetric, like the real skeleton
    rng = np.random.default_rng(1)
    motion.rotations[:] = Rotation.from_rotvec(rng.normal(0, 0.4, (len(motion.rotations) * len(NAMES), 3))).as_matrix(
    ).reshape(motion.rotations.shape)
    motion.root_positions[:, 0] = np.linspace(0, 1, len(motion.rotations))
    out = apply_edits(motion, [Mirror()])
    other = [NAMES.index(n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")) for n in NAMES]
    np.testing.assert_allclose(
        joint_positions(out), joint_positions(motion)[:, other] * [-1, 1, 1], atol=1e-9
    )
    back = apply_edits(out, [Mirror()])
    np.testing.assert_allclose(back.rotations, motion.rotations, atol=1e-12)


@pytest.mark.parametrize("factor", [0.5, 1.5])
def test_jump_height(factor):
    motion = make_motion()
    out = apply_edits(motion, [JumpHeight(factor)])
    (flight,) = find_flights(motion)
    a, b = flight.takeoff, flight.landing
    np.testing.assert_array_equal(out.root_positions[: a + 1], motion.root_positions[: a + 1])
    np.testing.assert_array_equal(out.root_positions[b:], motion.root_positions[b:])
    rise = lambda m: m.root_positions[25, 1] - m.root_positions[a, 1]
    assert rise(out) == pytest.approx(factor * rise(motion), rel=0.05)
    assert joint_positions(out)[:, FEET, 1].min() >= joint_positions(motion)[:, FEET, 1].min() - 1e-9


def test_soft_landing_keeps_the_feet():
    motion = make_motion()
    out = apply_edits(motion, [SoftLanding(1.0)])
    before, after = joint_positions(motion), joint_positions(out)
    np.testing.assert_allclose(after[:, FEET], before[:, FEET], atol=1e-6)  # no sliding, no sinking
    drop = before[:, 0, 1] - after[:, 0, 1]
    landing = find_flights(motion)[0].landing
    assert drop[: landing + 1].max() == 0 and 0.15 < drop.max() < 0.23
    assert drop[-1] == 0 and np.abs(np.diff(drop)).max() < 0.06
    for side in ("Left", "Right"):
        hip, knee, ankle = ids(side + "Leg", side + "Shin", side + "Foot")
        forward = after[:, knee, 2] - (after[:, hip, 2] + after[:, ankle, 2]) / 2
        assert forward.min() > 0  # the knee never flips backwards
        np.testing.assert_allclose(
            np.linalg.norm(after[:, knee] - after[:, hip], axis=1), 0.41, atol=1e-6
        )


def test_soft_landing_with_straight_legs():
    motion = make_motion()
    motion.rotations[:] = np.eye(3)
    motion.root_positions[:, 1] += 0.03
    out = apply_edits(motion, [SoftLanding(0.8)])
    after = joint_positions(out)
    hip, knee, ankle = ids("LeftLeg", "LeftShin", "LeftFoot")
    assert (after[:, knee, 2] - (after[:, hip, 2] + after[:, ankle, 2]) / 2).min() >= -1e-9
    np.testing.assert_allclose(after[:, FEET], joint_positions(motion)[:, FEET], atol=1e-6)


@pytest.mark.parametrize("edit", [Trim(5, 500), Speed(9.0), Speed(1.0, 3, None), JumpHeight(3), SoftLanding(2)])
def test_rejects_impossible_edits(edit):
    with pytest.raises(CameraFluxError):
        apply_edits(make_motion(), [edit])


def test_a_lowered_small_jump_keeps_its_soft_landing():
    motion = make_motion(height=0.2)
    assert find_flights(motion)
    lowered = apply_edits(motion, [JumpHeight(0.5)])
    assert not find_flights(lowered)  # the lowered jump alone would not be found again
    both = apply_edits(motion, [JumpHeight(0.5), SoftLanding(1.0)])
    assert (lowered.root_positions[:, 1] - both.root_positions[:, 1]).max() > 0.15

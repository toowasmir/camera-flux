"""Edits on a small synthetic skeleton with legs, arms and one jump."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from camera_flux.edit import (
    InPlace,
    JumpHeight,
    Loop,
    Mirror,
    Smooth,
    SoftLanding,
    Speed,
    Style,
    Trim,
    _world_rotations,
    apply_edits,
    find_flights,
)
from camera_flux.motion_ops import loop_seam_error
from camera_flux.quality import measure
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


BODY_JOINTS = [
    ("Hips", -1, (0.0, 0.0, 0.0)),
    ("Spine1", 0, (0.0, 0.12, 0.0)),
    ("Spine2", 1, (0.0, 0.24, 0.0)),
    ("Chest", 2, (0.0, 0.36, 0.0)),
    ("Neck1", 3, (0.0, 0.50, 0.0)),
    ("Neck2", 4, (0.0, 0.56, 0.0)),
    ("Head", 5, (0.0, 0.62, 0.0)),
    ("HeadEnd", 6, (0.0, 0.80, 0.0)),
    ("LeftArm", 3, (0.18, 0.44, 0.0)),
    ("LeftForeArm", 8, (0.44, 0.44, 0.0)),
    ("LeftHand", 9, (0.68, 0.44, 0.0)),
    ("RightArm", 3, (-0.18, 0.44, 0.0)),
    ("RightForeArm", 11, (-0.44, 0.44, 0.0)),
    ("RightHand", 12, (-0.68, 0.44, 0.0)),
    ("LeftLeg", 0, (0.1, -0.05, 0.0)),
    ("LeftShin", 14, (0.1, -0.48, 0.0)),
    ("LeftFoot", 15, (0.1, -0.90, 0.0)),
    ("LeftToeBase", 16, (0.1, -0.95, 0.12)),
    ("RightLeg", 0, (-0.1, -0.05, 0.0)),
    ("RightShin", 18, (-0.1, -0.48, 0.0)),
    ("RightFoot", 19, (-0.1, -0.90, 0.0)),
    ("RightToeBase", 20, (-0.1, -0.95, 0.12)),
]
BODY_NAMES = [j[0] for j in BODY_JOINTS]
BODY_FEET = [BODY_NAMES.index(n) for n in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")]


def _sole_heights(motion, foot_ids=None):
    ids = BODY_FEET if foot_ids is None else foot_ids
    floor = float(motion.rest_positions[:, 1].min())
    offsets = motion.rest_positions[ids, 1] - floor
    return (joint_positions(motion)[:, ids, 1] - offsets).min(axis=1)


def make_body_motion(frames=60, travel=(0.0, 0.0), y_bounce=0.0, amplitude=0.25):
    rest = np.array([j[2] for j in BODY_JOINTS], float)
    parents = np.array([j[1] for j in BODY_JOINTS])
    names = np.array(BODY_NAMES)
    rot = np.tile(np.eye(3), (frames, len(BODY_JOINTS), 1, 1))
    root = np.zeros((frames, 3))
    root[:, 1] = 0.95
    t = np.arange(frames, dtype=float)
    u = t / max(frames - 1, 1)
    root[:, 0] = travel[0] * u
    root[:, 2] = travel[1] * u
    if y_bounce:
        root[:, 1] += y_bounce * np.sin(np.pi * u)
    if amplitude:
        phase = np.linspace(0.0, 2.4 * np.pi, frames)
        for side in ("Left", "Right"):
            leg = BODY_NAMES.index(side + "Leg")
            shin = BODY_NAMES.index(side + "Shin")
            arm = BODY_NAMES.index(side + "Arm")
            sign = 1.0 if side == "Left" else -1.0
            rot[:, leg] = Rotation.from_euler("x", amplitude * np.sin(phase)[:, None]).as_matrix()
            rot[:, shin] = Rotation.from_euler("x", -0.8 * amplitude * np.sin(phase)[:, None]).as_matrix()
            rot[:, arm] = Rotation.from_euler(
                "z", sign * amplitude * 0.9 * np.sin(phase + 0.3)[:, None]
            ).as_matrix()
    return Motion(25.0, names, parents, rest, np.tile(np.eye(3), (len(BODY_JOINTS), 1, 1)), rot, root)


def _body(name):
    return BODY_NAMES.index(name)


def test_style_neutral_is_exact_noop():
    motion = make_body_motion(frames=15)
    before_rot, before_root = motion.rotations.copy(), motion.root_positions.copy()
    out = apply_edits(motion, [Style()])
    np.testing.assert_array_equal(out.rotations, before_rot)
    np.testing.assert_array_equal(out.root_positions, before_root)
    np.testing.assert_array_equal(motion.rotations, before_rot)
    np.testing.assert_array_equal(motion.root_positions, before_root)
    neutral = apply_edits(motion, [Style(1.0, 0.0, 0.0, 0.0)])
    np.testing.assert_array_equal(neutral.rotations, before_rot)


def test_style_energy_scales_pose_and_bounce():
    motion = make_body_motion(frames=30, amplitude=0.3)
    motion.root_positions[:, 1] += 0.025 * np.sin(np.linspace(0, 2 * np.pi, 30))
    arm = _body("LeftArm")
    original = Rotation.from_matrix(motion.rotations[:, arm])
    mean = original.mean()
    base_peak = np.linalg.norm((mean.inv() * original).as_rotvec(), axis=1).max()

    high = apply_edits(motion, [Style(energy=1.5)])
    low = apply_edits(motion, [Style(energy=0.5)])
    for out, factor in ((high, 1.5), (low, 0.5)):
        moved = Rotation.from_matrix(out.rotations[:, arm])
        peak = np.linalg.norm((mean.inv() * moved).as_rotvec(), axis=1).max()
        assert peak == pytest.approx(factor * base_peak, rel=1e-3)
        np.testing.assert_allclose(out.rotations @ np.swapaxes(out.rotations, -1, -2), np.broadcast_to(np.eye(3), out.rotations.shape), atol=1e-6)
        positions = joint_positions(out)
        assert positions[:, BODY_FEET, 1].min() >= -1e-6
        assert np.isfinite(out.rotations).all()
    bounce = lambda m: m.root_positions[:, 1].max() - m.root_positions[:, 1].min()
    assert bounce(high) > bounce(motion) > bounce(low)


def test_style_energy_never_flips_a_limb():
    motion = make_body_motion(frames=12, amplitude=0.0)
    arm = _body("LeftArm")
    motion.rotations[4, arm] = Rotation.from_euler("x", 2.6).as_matrix()
    out = apply_edits(motion, [Style(energy=1.5)])
    original = Rotation.from_matrix(motion.rotations[:, arm])
    mean = original.mean()
    after = Rotation.from_matrix(out.rotations[:, arm])
    peak = np.linalg.norm((mean.inv() * after).as_rotvec(), axis=1).max()
    assert peak <= 1.4 + 1e-6
    np.testing.assert_allclose(out.rotations @ np.swapaxes(out.rotations, -1, -2), np.broadcast_to(np.eye(3), out.rotations.shape), atol=1e-6)


def test_style_lean_head_and_arm_directions():
    motion = make_body_motion(frames=8, amplitude=0.0)
    base = joint_positions(motion)

    leaned = joint_positions(apply_edits(motion, [Style(lean=0.3)]))
    assert (leaned[:, _body("Head"), 2] - leaned[:, _body("Hips"), 2]).mean() > (
        base[:, _body("Head"), 2] - base[:, _body("Hips"), 2]
    ).mean() + 0.02
    back = joint_positions(apply_edits(motion, [Style(lean=-0.3)]))
    assert (back[:, _body("Head"), 2] - back[:, _body("Hips"), 2]).mean() < (
        base[:, _body("Head"), 2] - base[:, _body("Hips"), 2]
    ).mean() - 0.02

    nodded = joint_positions(apply_edits(motion, [Style(head_pitch=0.3)]))
    assert (nodded[:, _body("HeadEnd"), 2] - nodded[:, _body("Head"), 2]).mean() > (
        base[:, _body("HeadEnd"), 2] - base[:, _body("Head"), 2]
    ).mean() + 0.01
    tilted_back = joint_positions(apply_edits(motion, [Style(head_pitch=-0.3)]))
    assert (tilted_back[:, _body("HeadEnd"), 2] - tilted_back[:, _body("Head"), 2]).mean() < (
        base[:, _body("HeadEnd"), 2] - base[:, _body("Head"), 2]
    ).mean() - 0.01

    arms_down = make_body_motion(frames=8, amplitude=0.0)
    arms_down.rotations[:, _body("LeftArm")] = Rotation.from_euler("z", -70.0, degrees=True).as_matrix()
    arms_down.rotations[:, _body("RightArm")] = Rotation.from_euler("z", 70.0, degrees=True).as_matrix()
    calm = joint_positions(arms_down)
    wide = joint_positions(apply_edits(arms_down, [Style(arm_spread=0.3)]))
    tight = joint_positions(apply_edits(arms_down, [Style(arm_spread=-0.3)]))
    for hand in ("LeftHand", "RightHand"):
        h = _body(hand)
        assert abs(wide[:, h, 0]).mean() > abs(calm[:, h, 0]).mean() > abs(tight[:, h, 0]).mean()
        assert wide[:, h, 1].mean() > calm[:, h, 1].mean() > tight[:, h, 1].mean()


def test_style_works_on_simple_skeleton_without_spine_arms_or_neck():
    motion = make_motion(frames=20, jump=None)
    out = apply_edits(motion, [Style(1.2, 0.2, 0.2, 0.2)])
    assert out.rotations.shape == motion.rotations.shape
    assert np.isfinite(out.rotations).all()
    np.testing.assert_allclose(out.rotations @ np.swapaxes(out.rotations, -1, -2), np.broadcast_to(np.eye(3), out.rotations.shape), atol=1e-6)


@pytest.mark.parametrize(
    "edit",
    [
        Style(energy=0.4),
        Style(energy=1.6),
        Style(energy=True),
        Style(lean=0.5),
        Style(lean=-0.41),
        Style(arm_spread=0.5),
        Style(head_pitch=-0.5),
        Style(energy=float("nan")),
        Style(lean=float("inf")),
        InPlace("xy"),
        InPlace("x"),
    ],
)
def test_rejects_bad_style_and_inplace(edit):
    with pytest.raises(CameraFluxError):
        apply_edits(make_body_motion(frames=12), [edit])


def test_in_place_xz_z_and_xyz():
    motion = make_body_motion(frames=40, travel=(2.0, 1.0), y_bounce=0.15)
    original_y = motion.root_positions[:, 1].copy()
    original_rot = motion.rotations.copy()

    xz = apply_edits(motion, [InPlace("xz")])
    np.testing.assert_allclose(xz.root_positions[:, 0], motion.root_positions[0, 0], atol=1e-12)
    np.testing.assert_allclose(xz.root_positions[:, 2], motion.root_positions[0, 2], atol=1e-12)
    np.testing.assert_allclose(xz.root_positions[:, 1], original_y, atol=1e-12)
    np.testing.assert_array_equal(xz.rotations, original_rot)

    z = apply_edits(motion, [InPlace("z")])
    direction = np.array([2.0, 1.0]) / np.hypot(2.0, 1.0)
    displacement = z.root_positions[:, [0, 2]] - z.root_positions[0, [0, 2]]
    assert np.abs(displacement @ direction).max() < 1e-9
    np.testing.assert_allclose(z.root_positions[:, 1], original_y, atol=1e-12)
    np.testing.assert_array_equal(z.rotations, original_rot)

    sway = make_body_motion(frames=30, travel=(0.0, 1.5), amplitude=0.1)
    sway.root_positions[:, 0] = 0.2 * np.sin(np.linspace(0, 3 * np.pi, 30))
    lateral_before = sway.root_positions[:, 0].copy()
    forward = apply_edits(sway, [InPlace("z")])
    np.testing.assert_allclose(forward.root_positions[:, 2], sway.root_positions[0, 2], atol=1e-9)
    np.testing.assert_allclose(forward.root_positions[:, 0], lateral_before, atol=1e-9)

    xyz_motion = make_body_motion(frames=20, travel=(1.0, -0.5), y_bounce=0.1)
    xyz = apply_edits(xyz_motion, [InPlace("xyz")])
    expected = np.tile(xyz_motion.root_positions[0], (len(xyz_motion.rotations), 1))
    np.testing.assert_allclose(xyz.root_positions, expected, atol=1e-12)
    np.testing.assert_array_equal(xyz.rotations, xyz_motion.rotations)


def test_loop_closes_in_place_seam_without_pops():
    motion = make_body_motion(frames=50, travel=(0.05, -0.04), y_bounce=0.0, amplitude=0.4)
    motion.root_positions[:, 1] += np.linspace(0.0, 0.03, 50)
    before = loop_seam_error(motion)
    assert before["rot_gap_max_deg"] > 3.0
    assert before["root_y_gap_cm"] > 0.5
    out = apply_edits(motion, [Loop(blend_frames=8)])
    assert len(out.rotations) == len(motion.rotations)
    after = loop_seam_error(out)
    assert after["rot_gap_max_deg"] < 1e-4
    assert after["joint_gap_max_cm"] < 1e-3
    assert after["joint_gap_mean_cm"] < 1e-3
    assert after["root_y_gap_cm"] < 1e-4
    assert after["root_xz_gap_cm"] < 1e-4
    np.testing.assert_allclose(out.rotations @ np.swapaxes(out.rotations, -1, -2), np.broadcast_to(np.eye(3), out.rotations.shape), atol=1e-6)
    positions = joint_positions(out)
    assert positions[:, BODY_FEET, 1].min() >= -1e-6
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=2).max(axis=1)
    assert steps.max() < 0.15  # no mid-clip pop


def test_loop_preserves_travelling_velocity_across_seam():
    motion = make_body_motion(frames=60, travel=(3.0, 0.6), y_bounce=0.0, amplitude=0.4)
    motion.root_positions[:, 1] += np.linspace(0.0, 0.02, 60)
    out = apply_edits(motion, [Loop(10)])
    error = loop_seam_error(out)
    assert error["rot_gap_max_deg"] < 1e-4
    assert error["joint_gap_max_cm"] < 1e-3
    assert error["root_y_gap_cm"] < 1e-4
    assert error["root_xz_gap_cm"] > 250.0  # forward travel is kept, not snapped back
    first_step = out.root_positions[1, [0, 2]] - out.root_positions[0, [0, 2]]
    last_step = out.root_positions[-1, [0, 2]] - out.root_positions[-2, [0, 2]]
    np.testing.assert_allclose(last_step, first_step, atol=1e-2)


def test_loop_rejects_short_clip_and_bad_blend_frames():
    with pytest.raises(CameraFluxError, match="too short to loop"):
        apply_edits(make_body_motion(frames=3), [Loop()])
    for blend in (1, 0, -2, 11, 40, True, 2.0):
        with pytest.raises(CameraFluxError):
            apply_edits(make_body_motion(frames=20), [Loop(blend)])


def test_edit_order_trim_speed_inplace_loop():
    motion = make_body_motion(frames=60, travel=(2.0, 0.5), y_bounce=0.05, amplitude=0.3)
    motion.root_positions[:, 1] += 0.01
    out = apply_edits(motion, [Loop(), Trim(5, 55), Speed(0.5), InPlace("xz")])
    assert len(out.rotations) > 60
    error = loop_seam_error(out)
    assert error["rot_gap_max_deg"] < 1e-4
    assert error["joint_gap_max_cm"] < 1e-3
    assert error["root_y_gap_cm"] < 1e-4
    assert error["root_xz_gap_cm"] < 1e-4
    assert np.isfinite(out.rotations).all()
    np.testing.assert_allclose(out.rotations @ np.swapaxes(out.rotations, -1, -2), np.broadcast_to(np.eye(3), out.rotations.shape), atol=1e-6)


def test_style_low_energy_on_jumping_clip_does_not_float_grounded_feet():
    motion = make_motion(frames=60, jump=(18, 34), height=0.65)
    # Add mid-air knee tuck so mean leg rotation differs from standing leg rotation.
    tuck_window = slice(19, 34)
    for side in ("Left", "Right"):
        leg, shin = ids(side + "Leg", side + "Shin")
        motion.rotations[tuck_window, leg] = Rotation.from_euler("x", -55.0, degrees=True).as_matrix()
        motion.rotations[tuck_window, shin] = Rotation.from_euler("x", 95.0, degrees=True).as_matrix()

    low = apply_edits(motion, [Style(energy=0.6)])
    high = apply_edits(motion, [Style(energy=1.4)])
    low_pos = joint_positions(low)
    high_pos = joint_positions(high)

    grounded_idx = list(range(0, 16)) + list(range(37, 60))
    orig_ground_foot = _sole_heights(motion, FEET)[grounded_idx]
    low_ground_foot = _sole_heights(low, FEET)[grounded_idx]
    high_ground_foot = _sole_heights(high, FEET)[grounded_idx]

    # Grounded standing frames stay planted at y ~ 0 (never floated into mid-air).
    np.testing.assert_allclose(low_ground_foot, orig_ground_foot, atol=5e-3)
    np.testing.assert_allclose(high_ground_foot, orig_ground_foot, atol=5e-3)
    assert low_pos[:, FEET, 1].min() >= -1e-6
    assert high_pos[:, FEET, 1].min() >= -1e-6

    # Jump apex still scales down for energy < 1 and up for energy > 1.
    assert low.root_positions[:, 1].max() < motion.root_positions[:, 1].max() < high.root_positions[:, 1].max()
    for out in (low, high):
        np.testing.assert_allclose(
            out.rotations @ np.swapaxes(out.rotations, -1, -2),
            np.broadcast_to(np.eye(3), out.rotations.shape),
            atol=1e-9,
        )
        np.testing.assert_allclose(np.linalg.det(out.rotations), 1.0, atol=1e-9)


def test_loop_travelling_with_stationary_or_noisy_frame0_keeps_velocity_and_sway():
    motion = make_body_motion(frames=60, travel=(3.0, 0.0), y_bounce=0.0, amplitude=0.25)
    t = np.arange(60, dtype=float)
    # Periodic lateral Z sway + stationary/noisy frame 0 in forward X.
    sway = 0.12 * np.sin(2.0 * np.pi * t / 59.0)
    motion.root_positions[:, 2] = sway
    motion.root_positions[1, 0] = motion.root_positions[0, 0]  # stationary frame 0 -> 1

    out = apply_edits(motion, [Loop(blend_frames=10)])
    error = loop_seam_error(out)
    assert error["rot_gap_max_deg"] < 1e-4
    assert error["joint_gap_max_cm"] < 1e-3
    assert error["root_y_gap_cm"] < 1e-4
    # Total forward stride displacement is preserved exactly.
    assert out.root_positions[-1, 0] == pytest.approx(motion.root_positions[-1, 0], abs=1e-9)
    # Exit velocity does not slam to zero despite frame 0->1 being stationary.
    robust_entry_vx = (out.root_positions[3, 0] - out.root_positions[0, 0]) / 3.0
    exit_vx = out.root_positions[-1, 0] - out.root_positions[-2, 0]
    assert exit_vx == pytest.approx(robust_entry_vx, abs=5e-3)
    assert exit_vx > 0.025
    # Lateral sway in the final quarter is preserved, not flattened to zero.
    assert np.ptp(out.root_positions[-15:, 2]) > 0.08
    # Smooth C2 horizontal velocity profile with no sudden mid-window spike.
    accel_xz = np.linalg.norm(np.diff(out.root_positions[:, [0, 2]], n=2, axis=0), axis=1)
    assert accel_xz[45:].max() < 0.025

    # Also test non-periodic sway phase at the seam: exit lateral velocity matches entry smoothly.
    non_periodic = make_body_motion(frames=60, travel=(2.5, 0.0), amplitude=0.2)
    non_periodic.root_positions[:, 2] = 0.10 * np.sin(2.5 * np.pi * t / 59.0)
    looped_np = apply_edits(non_periodic, [Loop(blend_frames=12)])
    entry_vz = (looped_np.root_positions[3, 2] - looped_np.root_positions[0, 2]) / 3.0
    exit_vz = looped_np.root_positions[-1, 2] - looped_np.root_positions[-2, 2]
    assert exit_vz == pytest.approx(entry_vz, abs=5e-3)
    assert np.ptp(looped_np.root_positions[-15:, 2]) > 0.04


def test_short_clips_and_strict_trim_speed_type_checks():
    # 1-frame, 2-frame, and 4-frame clips across deterministic CPU edits.
    one = make_body_motion(frames=1, travel=(0.0, 0.0), amplitude=0.1)
    for edits in (
        [Trim(0, 1)],
        [Speed(0.5)],
        [Mirror()],
        [JumpHeight(1.2)],
        [SoftLanding(0.5)],
        [InPlace("xz")],
        [InPlace("z")],
        [InPlace("xyz")],
        [Style(1.2, 0.1, -0.1, 0.1)],
    ):
        res = apply_edits(one, edits)
        assert len(res.rotations) >= 1
        assert np.isfinite(res.rotations).all() and np.isfinite(res.root_positions).all()
        np.testing.assert_allclose(
            res.rotations @ np.swapaxes(res.rotations, -1, -2),
            np.broadcast_to(np.eye(3), res.rotations.shape),
            atol=1e-9,
        )

    two = make_body_motion(frames=2, travel=(0.2, 0.1), amplitude=0.2)
    res2 = apply_edits(two, [Speed(2.0), InPlace("z"), Style(0.8, -0.1, 0.1, -0.1)])
    assert len(res2.rotations) >= 1
    assert np.isfinite(res2.rotations).all()

    four = make_body_motion(frames=4, travel=(0.4, 0.1), amplitude=0.2)
    res4 = apply_edits(four, [Loop()])
    assert len(res4.rotations) == 4
    assert loop_seam_error(res4)["rot_gap_max_deg"] < 1e-4

    # Booleans, floats, and None in Trim / Speed frame indices must raise CameraFluxError.
    base = make_body_motion(frames=20)
    for bad_edit in (
        Trim(False, True),
        Trim(0, True),
        Trim(1.5, 5),
        Trim(1, 5.5),
        Trim(None, 5),
        Speed(1.0, False, True),
        Speed(1.0, 1.5, 8),
        Speed(1.0, 1, 8.5),
        "not_an_edit",
    ):
        with pytest.raises(CameraFluxError):
            apply_edits(base, [bad_edit])


@pytest.mark.parametrize(
    "edit",
    [
        Speed(10**400),
        JumpHeight(10**400),
        SoftLanding(10**400),
        Style(energy=10**400),
        Style(lean=10**400),
    ],
)
def test_huge_integers_in_edit_fields_raise_camera_flux_error(edit):
    with pytest.raises(CameraFluxError):
        apply_edits(make_body_motion(frames=20), [edit])


def test_style_low_energy_keeps_every_grounded_frame_planted():
    motion = make_body_motion(frames=80, amplitude=0.38)
    before_sole = _sole_heights(motion)
    motion.root_positions[:, 1] -= before_sole  # every frame starts with its sole on the floor, legs varying
    before = _sole_heights(motion)
    np.testing.assert_allclose(before, 0.0, atol=1e-9)
    assert np.ptp(joint_positions(motion)[:, BODY_FEET, 1]) > 0.05  # leg poses really vary while grounded

    out = apply_edits(motion, [Style(energy=0.5)])
    grounded_feet = _sole_heights(out)
    # Not just the single lowest frame: every originally grounded frame stays seated on the floor.
    np.testing.assert_allclose(grounded_feet, 0.0, atol=2e-3)
    assert grounded_feet.min() >= -1e-6


def test_loop_blend_two_splits_seam_correction_across_both_seam_frames():
    motion = make_body_motion(frames=20, travel=(0.12, 0.0), y_bounce=0.0, amplitude=0.2)
    out = apply_edits(motion, [Loop(blend_frames=2)])
    error = loop_seam_error(out)
    assert error["rot_gap_max_deg"] < 1e-4
    assert error["root_y_gap_cm"] < 1e-4
    assert error["joint_gap_max_cm"] < 1e-3

    x = out.root_positions[:, 0]
    last_step = x[-1] - x[-2]
    previous_step = x[-2] - x[-3]
    natural_step = 0.12 / 19.0
    full_snap_step = natural_step - 0.12
    # The -12 cm closure is split ~half onto each of the two seam frames, not snapped on the last one.
    assert last_step == pytest.approx(previous_step, abs=1e-9)
    assert last_step == pytest.approx(0.5 * full_snap_step, abs=0.01)
    assert abs(last_step) < abs(full_snap_step) * 0.6


def test_loop_blend_two_travelling_closes_velocity_across_seam():
    motion = make_body_motion(frames=20, travel=(0.6, 0.0), y_bounce=0.0, amplitude=0.0)
    t = np.arange(20, dtype=float)
    motion.root_positions[:, 2] = 0.12 * np.sin(2.5 * np.pi * t / 19.0)
    out = apply_edits(motion, [Loop(2)])
    error = loop_seam_error(out)
    assert error["rot_gap_max_deg"] < 1e-4
    assert error["joint_gap_max_cm"] < 1e-3
    assert error["root_y_gap_cm"] < 1e-4
    entry = (out.root_positions[2, [0, 2]] - out.root_positions[0, [0, 2]]) / 2.0
    exit_step = out.root_positions[-1, [0, 2]] - out.root_positions[-2, [0, 2]]
    np.testing.assert_allclose(exit_step, entry, atol=1e-6)
    assert out.root_positions[-1, 0] == pytest.approx(motion.root_positions[-1, 0], abs=1e-9)
    assert joint_positions(out)[:, BODY_FEET, 1].min() >= -1e-6


def test_loop_blend_two_at_four_frame_minimum_matches_entry_velocity():
    motion = make_body_motion(frames=4, travel=(0.6, 0.0), y_bounce=0.0, amplitude=0.0)
    motion.root_positions[:, 2] = [0.0, 0.06, 0.08, 0.02]
    out = apply_edits(motion, [Loop()])  # auto blend is 2 at the 4-frame minimum
    error = loop_seam_error(out)
    assert error["rot_gap_max_deg"] < 1e-4
    assert error["joint_gap_max_cm"] < 1e-3
    assert error["root_y_gap_cm"] < 1e-4
    entry_step = out.root_positions[1, [0, 2]] - out.root_positions[0, [0, 2]]
    exit_step = out.root_positions[-1, [0, 2]] - out.root_positions[-2, [0, 2]]
    np.testing.assert_allclose(exit_step, entry_step, atol=1e-9)


def _jump_arc_motion(arc, frames=80):
    motion = make_body_motion(frames=frames, amplitude=0.38)
    before = joint_positions(motion)
    motion.root_positions[:, 1] -= before[:, BODY_FEET, 1].min(axis=1)
    a, b = 28, 52
    t = np.linspace(0.0, 1.0, b - a + 1)
    motion.root_positions[a : b + 1, 1] += arc * np.sin(np.pi * t)
    return motion, a, b


def _walking_gait(swing_deg, knee_deg, frames=60):
    motion = make_body_motion(frames=frames, amplitude=0.0)
    rot = motion.rotations.copy()
    phase = 2.0 * np.pi * np.arange(frames, dtype=float) / frames * 2.0
    for side, offset in (("Left", 0.0), ("Right", np.pi)):
        leg, shin = _body(side + "Leg"), _body(side + "Shin")
        swing = np.deg2rad(swing_deg) * np.sin(phase + offset)
        knee = np.deg2rad(knee_deg) * (0.5 + 0.5 * np.sin(phase + offset + np.pi / 2.0))
        rot[:, leg] = Rotation.from_euler("x", swing[:, None]).as_matrix()
        rot[:, shin] = Rotation.from_euler("x", -knee[:, None]).as_matrix()
    root = motion.root_positions.copy()
    root[:, 1] = 0.95 + 0.03 * np.sin(phase)
    gait = Motion(
        motion.fps, motion.joint_names, motion.parents, motion.rest_positions,
        motion.rest_orientations, rot, root,
    )
    root[:, 1] -= joint_positions(gait)[:, BODY_FEET, 1].min(axis=1).min()
    return Motion(
        motion.fps, motion.joint_names, motion.parents, motion.rest_positions,
        motion.rest_orientations, rot, root,
    )


def test_style_energy_on_mixed_jump_clip_keeps_every_grounded_frame_pinned():
    motion, a, b = _jump_arc_motion(0.35)
    original = _sole_heights(motion)
    grounded = original <= 1e-3
    assert original[a] < 1e-6 and original[b] < 1e-6
    assert original[a + 2 : b - 1].max() > 0.05 and grounded.sum() > 40
    original_y = motion.root_positions[:, 1]
    original_steps = np.diff(original_y)
    original_d2 = np.diff(original_y, 2)

    for energy in (0.5, 1.5):
        out = apply_edits(motion, [Style(energy=energy)])
        feet_after = _sole_heights(out)
        assert feet_after.min() >= -1e-6
        np.testing.assert_allclose(feet_after[grounded], 0.0, atol=5e-3)
        assert abs(feet_after[a]) < 5e-3 and abs(feet_after[b]) < 5e-3

        # Takeoff and landing root motion scales smoothly with energy instead of popping at a boundary.
        y = out.root_positions[:, 1]
        steps = np.diff(y)
        take = slice(a, a + 3)
        land = slice(b - 3, b + 1)
        np.testing.assert_allclose(steps[take], energy * original_steps[take], atol=6e-3)
        np.testing.assert_allclose(steps[land], energy * original_steps[land], atol=6e-3)
        d2 = np.diff(y, 2)
        for window in (slice(a - 2, a + 3), slice(b - 3, b + 2)):
            assert np.abs(d2[window]).max() <= energy * np.abs(original_d2[window]).max() + 0.012


@pytest.mark.parametrize("arc", [0.08, 0.12])
def test_style_shallow_jump_arc_keeps_root_curvature_near_original(arc):
    motion, a, b = _jump_arc_motion(arc)
    original = _sole_heights(motion)
    grounded = original <= 1e-3
    original_d2 = float(np.abs(np.diff(motion.root_positions[:, 1], 2)).max())
    for energy in (0.5, 1.5):
        out = apply_edits(motion, [Style(energy=energy)])
        feet_after = _sole_heights(out)
        assert feet_after.min() >= -1e-6
        np.testing.assert_allclose(feet_after[grounded], 0.0, atol=5e-3)
        root_d2 = float(np.abs(np.diff(out.root_positions[:, 1], 2)).max())
        assert root_d2 <= energy * original_d2 + 0.006


@pytest.mark.parametrize("swing,knee", [(35.0, 60.0), (25.0, 40.0)])
def test_style_energy_on_walking_gait_has_no_boundary_pops(swing, knee):
    gait = _walking_gait(swing, knee)
    original = _sole_heights(gait)
    contact = original < 1e-3
    original_foot_step = float(np.abs(np.diff(original)).max())
    original_root = gait.root_positions[:, 1]
    original_root_step = float(np.abs(np.diff(original_root)).max())
    original_root_d2 = float(np.abs(np.diff(original_root, 2)).max())
    original_root_range = float(np.ptp(original_root))
    for energy in (0.5, 1.5):
        out = apply_edits(gait, [Style(energy=energy)])
        feet_after = _sole_heights(out)
        assert feet_after.min() >= -1e-6
        np.testing.assert_allclose(feet_after[contact], np.maximum(energy * original[contact], 0.0), atol=5e-3)
        # Foot steps scale with energy instead of snapping at grounded/air band boundaries.
        assert np.abs(np.diff(feet_after)).max() <= energy * original_foot_step + 2e-3
        y = out.root_positions[:, 1]
        root_step = float(np.abs(np.diff(y)).max())
        root_d2 = float(np.abs(np.diff(y, 2)).max())
        root_range = float(np.ptp(y))
        # Root vertical motion tracks the energy-scaled original curve; no leg-length spikes.
        assert root_step == pytest.approx(energy * original_root_step, rel=0.05, abs=5e-4)
        assert root_d2 == pytest.approx(energy * original_root_d2, rel=0.15, abs=5e-4)
        assert root_range == pytest.approx(energy * original_root_range, rel=0.05, abs=1e-3)
        assert root_step < 0.02 and root_d2 < 0.01


@pytest.mark.parametrize(
    "pitches",
    [
        [-30.0] * 6,
        [-30.0, -30.0, -30.0, 0.0, 0.0, 0.0],
    ],
)
def test_style_energies_keep_pitched_foot_soles_on_floor(pitches):
    motion = make_body_motion(frames=len(pitches), amplitude=0.0)
    for i, pitch in enumerate(pitches):
        matrix = Rotation.from_euler("x", pitch, degrees=True).as_matrix()
        motion.rotations[i, _body("LeftFoot")] = matrix
        motion.rotations[i, _body("RightFoot")] = matrix
    original = _sole_heights(motion)
    np.testing.assert_allclose(original, 0.0, atol=1e-9)
    for energy in (0.5, 1.5):
        out = apply_edits(motion, [Style(energy=energy)])
        sole = _sole_heights(out)
        assert sole.min() >= -1e-6
        np.testing.assert_allclose(sole, 0.0, atol=3e-3)
        root_steps = np.abs(np.diff(out.root_positions[:, 1]))
        assert root_steps.max() < 5e-3
        np.testing.assert_allclose(
            out.rotations @ np.swapaxes(out.rotations, -1, -2),
            np.broadcast_to(np.eye(3), out.rotations.shape),
            atol=1e-9,
        )


def _bounce_motion():
    motion = make_body_motion(frames=30, amplitude=0.3)
    motion.root_positions[:, 1] += 0.025 * np.sin(np.linspace(0, 2 * np.pi, 30))
    return motion


def _airborne_motion():
    motion = make_body_motion(frames=20, amplitude=0.25)
    motion.root_positions[:, 1] = 1.25
    return motion


def _apply_yaw(motion, rotation):
    rotations = motion.rotations.copy()
    rotations[:, 0] = rotation @ rotations[:, 0]
    return Motion(
        motion.fps, motion.joint_names, motion.parents, motion.rest_positions, motion.rest_orientations,
        rotations, motion.root_positions @ rotation.T,
    )


def _step_metrics(motion):
    positions = joint_positions(motion)
    relative = np.swapaxes(motion.rotations[:-1], -1, -2) @ motion.rotations[1:]
    rot_step = np.degrees(
        np.linalg.norm(
            Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(relative.shape[0], relative.shape[1], 3),
            axis=-1,
        )
    ).max()
    joint_step = float(np.linalg.norm(np.diff(positions, axis=0), axis=2).max())
    knees = [_body("LeftShin"), _body("RightShin")]
    knee_step = float(np.linalg.norm(np.diff(positions[:, knees], axis=0), axis=2).max())
    world = _world_rotations(motion.rotations, motion.parents)
    feet = [_body("LeftFoot"), _body("RightFoot")]
    foot_rel = np.swapaxes(world[:-1][:, feet], -1, -2) @ world[1:][:, feet]
    foot_world_step = np.degrees(
        np.linalg.norm(
            Rotation.from_matrix(foot_rel.reshape(-1, 3, 3)).as_rotvec().reshape(foot_rel.shape[0], 2, 3),
            axis=-1,
        )
    ).max()
    return float(rot_step), joint_step, knee_step, float(foot_world_step)


def _large_knee_flips(motion):
    flips = 0
    for side in ("Left", "Right"):
        angles = np.degrees(Rotation.from_matrix(motion.rotations[:, _body(side + "Shin")]).as_euler("xyz"))[:, 0]
        changes = np.diff(angles)
        flips += int(np.sum((np.sign(angles[:-1]) * np.sign(angles[1:]) < 0) & (np.abs(changes) > 10.0)))
    return flips


@pytest.mark.parametrize(
    "kind,energy,max_rot,max_joint,max_knee",
    [
        ("bounce", 0.5, 4.0, 0.03, 0.03),
        ("bounce", 1.5, 8.0, 0.08, 0.06),
        ("walk35", 0.5, 6.0, 0.10, 0.05),
        ("walk35", 1.5, 14.0, 0.17, 0.09),
        ("walk25", 0.5, 5.0, 0.07, 0.04),
        ("walk25", 1.5, 10.0, 0.13, 0.07),
        ("airborne", 0.5, 4.0, 0.04, 0.03),
        ("airborne", 1.5, 9.0, 0.09, 0.06),
        ("jump", 0.5, 5.0, 0.04, 0.04),
        ("jump", 1.5, 8.0, 0.09, 0.09),
    ],
)
def test_style_keeps_joint_steps_and_knee_side_stable(kind, energy, max_rot, max_joint, max_knee):
    if kind == "bounce":
        motion = _bounce_motion()
    elif kind == "walk35":
        motion = _walking_gait(35.0, 60.0)
    elif kind == "walk25":
        motion = _walking_gait(25.0, 40.0)
    elif kind == "airborne":
        motion = _airborne_motion()
    else:
        motion, _, _ = _jump_arc_motion(0.35)
    original = _sole_heights(motion)
    out = apply_edits(motion, [Style(energy=energy)])
    rot_step, joint_step, knee_step, _ = _step_metrics(out)
    assert rot_step <= max_rot
    assert joint_step <= max_joint
    assert knee_step <= max_knee
    assert _large_knee_flips(out) == 0
    sole = _sole_heights(out)
    np.testing.assert_allclose(sole, energy * np.maximum(original, 0.0), atol=2e-3)
    assert sole.min() >= -1e-6


@pytest.mark.parametrize(
    "swing,knee,energy,max_foot_step",
    [
        (35.0, 60.0, 0.5, 4.82),
        (25.0, 40.0, 0.5, 3.345),
        (35.0, 60.0, 1.5, 14.46),
        (25.0, 40.0, 1.5, 10.03),
    ],
)
def test_style_foot_orientation_steps_stay_smooth(swing, knee, energy, max_foot_step):
    motion = _walking_gait(swing, knee)
    _, _, _, orig_foot_step = _step_metrics(motion)
    _, _, _, foot_step = _step_metrics(apply_edits(motion, [Style(energy=energy)]))
    assert foot_step <= max_foot_step
    assert foot_step <= energy * orig_foot_step + 1e-3


@pytest.mark.parametrize("degrees", [33.0, 45.0, 90.0, 180.0])
@pytest.mark.parametrize("energy", [0.5, 1.5])
def test_style_yawed_root_keeps_sole_scaling_exact(degrees, energy):
    rotation = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
    motion = _apply_yaw(_walking_gait(35.0, 60.0), rotation)
    original = _sole_heights(motion)
    out = apply_edits(motion, [Style(energy=energy)])
    sole = _sole_heights(out)
    np.testing.assert_allclose(sole, energy * np.maximum(original, 0.0), atol=2e-3)
    assert sole.min() >= -1e-6
    upright = apply_edits(_walking_gait(35.0, 60.0), [Style(energy=energy)])
    np.testing.assert_allclose(out.root_positions[:, 1], upright.root_positions[:, 1], atol=2e-3)


@pytest.mark.parametrize("energy", [0.5, 1.5])
def test_style_all_airborne_clip_scales_sole_heights(energy):
    t_pose = make_body_motion(frames=8, amplitude=0.0)
    t_pose.root_positions[:, 1] = 1.30
    out = apply_edits(t_pose, [Style(energy=energy)])
    np.testing.assert_allclose(_sole_heights(out), np.full(8, energy * 0.35), atol=2e-3)
    assert np.abs(np.diff(out.root_positions[:, 1])).max() < 1e-9

    swaying = _airborne_motion()
    original = _sole_heights(swaying)
    assert original.min() > 0.29
    out = apply_edits(swaying, [Style(energy=energy)])
    sole = _sole_heights(out)
    np.testing.assert_allclose(sole, energy * original, atol=2e-3)
    assert sole.min() >= -1e-6
    assert np.abs(np.diff(out.root_positions[:, 1])).max() < 1e-9


def _scaled_only_positions(motion, energy):
    rots = motion.rotations.astype(np.float64).copy()
    skip = ("Thumb", "Index", "Middle", "Ring", "Pinky", "Toe")
    for j, name in enumerate(motion.joint_names):
        if j == 0 or any(key in str(name) for key in skip):
            continue
        r = Rotation.from_matrix(rots[:, j])
        mean = r.mean()
        vec = (mean.inv() * r).as_rotvec() * energy
        norm = np.linalg.norm(vec, axis=1)
        over = norm > 1.4
        if over.any():
            vec[over] *= (1.4 / norm[over])[:, None]
        rots[:, j] = (mean * Rotation.from_rotvec(vec)).as_matrix()
    return joint_positions(
        Motion(
            motion.fps, motion.joint_names, motion.parents, motion.rest_positions,
            motion.rest_orientations, rots, motion.root_positions.copy(),
        )
    )


def test_style_preserves_horizontal_stride_and_foot_placement():
    cases = [
        (_walking_gait(35.0, 60.0), 1.5, 0.11, 0.18, True),
        (_walking_gait(35.0, 60.0), 0.5, 0.045, 0.08, False),
        (_walking_gait(25.0, 40.0), 1.5, 0.085, 0.14, True),
        (_bounce_motion(), 0.5, 0.015, 0.03, False),
        (_bounce_motion(), 1.5, 0.045, 0.09, False),
    ]
    for motion, energy, max_mean_dz, max_peak_dz, check_stride_dir in cases:
        out = apply_edits(motion, [Style(energy=energy)])
        pos = joint_positions(out)
        ref = _scaled_only_positions(motion, energy)
        for side in ("Left", "Right"):
            foot = _body(side + "Foot")
            z_out = pos[:, foot, 2] - pos[:, 0, 2]
            z_ref = ref[:, foot, 2] - ref[:, 0, 2]
            dz = np.abs(z_out - z_ref)
            assert float(dz.mean()) <= max_mean_dz
            assert float(dz.max()) <= max_peak_dz
            if check_stride_dir:
                assert int((dz > 0.20).sum()) == 0
                assert int((z_out > 0.0).sum()) >= 30
                assert int((z_out < 0.0).sum()) >= 15


def test_style_keeps_flat_planted_feet_level():
    # Moving hip/knee clip with world-flat feet (foot_local = knee - hip).
    flat = make_body_motion(frames=40, amplitude=0.0)
    phase = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    hip_a = np.deg2rad(25.0) * np.sin(phase)
    knee_a = np.deg2rad(40.0) * (0.5 + 0.5 * np.cos(phase))
    for side in ("Left", "Right"):
        flat.rotations[:, _body(side + "Leg")] = Rotation.from_euler("x", hip_a[:, None]).as_matrix()
        flat.rotations[:, _body(side + "Shin")] = Rotation.from_euler("x", (-knee_a)[:, None]).as_matrix()
        flat.rotations[:, _body(side + "Foot")] = Rotation.from_euler("x", (knee_a - hip_a)[:, None]).as_matrix()
    flat.root_positions[:, 1] -= _sole_heights(flat)

    # Pure knee squats (0..60 deg and 0..40 deg) with flat feet.
    clips = [flat]
    for peak in (60.0, 40.0):
        squat = make_body_motion(frames=30, amplitude=0.0)
        k = np.deg2rad(peak) * (0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * np.pi, 30, endpoint=False)))
        for side in ("Left", "Right"):
            squat.rotations[:, _body(side + "Leg")] = Rotation.from_euler("x", (0.5 * k)[:, None]).as_matrix()
            squat.rotations[:, _body(side + "Shin")] = Rotation.from_euler("x", (-k)[:, None]).as_matrix()
            squat.rotations[:, _body(side + "Foot")] = Rotation.from_euler("x", (0.5 * k)[:, None]).as_matrix()
        squat.root_positions[:, 1] -= _sole_heights(squat)
        clips.append(squat)

    # 3D non-planar flat-foot clip (hip abduction + yaw + flexion, world-flat feet).
    non_planar_flat = make_body_motion(frames=40, amplitude=0.0)
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        rz = Rotation.from_euler("z", sgn * 15.0, degrees=True).as_matrix()
        ry = Rotation.from_euler("y", sgn * 10.0, degrees=True).as_matrix()
        r_hip = rz @ ry @ Rotation.from_euler("x", (0.8 * hip_a)[:, None]).as_matrix()
        r_knee = Rotation.from_euler("x", (-0.85 * knee_a)[:, None]).as_matrix()
        non_planar_flat.rotations[:, _body(side + "Leg")] = r_hip
        non_planar_flat.rotations[:, _body(side + "Shin")] = r_knee
        non_planar_flat.rotations[:, _body(side + "Foot")] = np.swapaxes(r_hip @ r_knee, -1, -2)
    non_planar_flat.root_positions[:, 1] -= _sole_heights(non_planar_flat)
    clips.append(non_planar_flat)

    for clip in clips:
        for energy in (0.5, 1.5):
            out = apply_edits(clip, [Style(energy=energy)])
            sole = _sole_heights(out)
            np.testing.assert_allclose(sole, 0.0, atol=1e-3)
            world = _world_rotations(out.rotations, out.parents)
            for side in ("Left", "Right"):
                angles = np.degrees(Rotation.from_matrix(world[:, _body(side + "Foot")]).as_euler("xyz"))
                assert np.abs(angles).max() < 0.05


def test_style_non_planar_and_abducted_clips_keep_smooth_root():
    # (A) Small 0.5 deg hip Y rotation on walking gait.
    walk_y = _walking_gait(35.0, 60.0)
    ry = Rotation.from_euler("y", 0.5, degrees=True).as_matrix()
    for side in ("Left", "Right"):
        walk_y.rotations[:, _body(side + "Leg")] = ry @ walk_y.rotations[:, _body(side + "Leg")]
    walk_y.root_positions[:, 1] -= _sole_heights(walk_y).min()

    # (B) 25 deg hip Z abduction on walking gait.
    walk_abd = _walking_gait(35.0, 60.0)
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        rz = Rotation.from_euler("z", sgn * 25.0, degrees=True).as_matrix()
        walk_abd.rotations[:, _body(side + "Leg")] = rz @ walk_abd.rotations[:, _body(side + "Leg")]
    walk_abd.root_positions[:, 1] -= _sole_heights(walk_abd).min()

    # (C) 8 deg hip abduction on bounce motion.
    bounce_abd = _bounce_motion()
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        rz = Rotation.from_euler("z", sgn * 8.0, degrees=True).as_matrix()
        bounce_abd.rotations[:, _body(side + "Leg")] = rz @ bounce_abd.rotations[:, _body(side + "Leg")]
    bounce_abd.root_positions[:, 1] -= _sole_heights(bounce_abd).min()

    for clip in (walk_y, walk_abd, bounce_abd):
        orig_sole = _sole_heights(clip)
        orig_y = clip.root_positions[:, 1]
        orig_step = float(np.abs(np.diff(orig_y)).max())
        orig_d2 = float(np.abs(np.diff(orig_y, 2)).max())
        orig_range = float(np.ptp(orig_y))
        for energy in (0.5, 1.5):
            out = apply_edits(clip, [Style(energy=energy)])
            y = out.root_positions[:, 1]
            assert float(np.abs(np.diff(y)).max()) == pytest.approx(energy * orig_step, rel=0.05, abs=5e-4)
            assert float(np.abs(np.diff(y, 2)).max()) == pytest.approx(energy * orig_d2, rel=0.15, abs=5e-4)
            assert float(np.ptp(y)) == pytest.approx(energy * orig_range, rel=0.05, abs=1e-3)
            sole = _sole_heights(out)
            np.testing.assert_allclose(sole, energy * np.maximum(orig_sole, 0.0), atol=2e-3)
            assert sole.min() >= -1e-6
            assert np.isfinite(out.rotations).all()
            np.testing.assert_allclose(
                out.rotations @ np.swapaxes(out.rotations, -1, -2),
                np.broadcast_to(np.eye(3), out.rotations.shape),
                atol=1e-9,
            )


def _knee_sagittal_offset(motion, side, hip_id, knee_id, ankle_id):
    pos = joint_positions(motion)
    world = _world_rotations(motion.rotations, motion.parents)
    mid = 0.5 * (pos[:, hip_id] + pos[:, ankle_id])
    return ((pos[:, knee_id] - mid) * world[:, 0, :, 2]).sum(axis=1)


def test_style_preserves_geometric_knee_bend_side():
    # Walking gaits bend strictly <= 0 in root-local sagittal Z on both legs.
    walk_yaw = _apply_yaw(_walking_gait(35.0, 60.0), Rotation.from_euler("y", 90.0, degrees=True).as_matrix())
    walk_abd = _walking_gait(35.0, 60.0)
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        rz = Rotation.from_euler("z", sgn * 25.0, degrees=True).as_matrix()
        walk_abd.rotations[:, _body(side + "Leg")] = rz @ walk_abd.rotations[:, _body(side + "Leg")]
    walk_abd.root_positions[:, 1] -= _sole_heights(walk_abd).min()

    for clip in (_walking_gait(35.0, 60.0), _walking_gait(25.0, 40.0), walk_yaw, walk_abd):
        for side in ("Left", "Right"):
            h, k, a = _body(side + "Leg"), _body(side + "Shin"), _body(side + "Foot")
            assert _knee_sagittal_offset(clip, side, h, k, a).max() <= 1e-6
        for energy in (0.5, 1.5):
            out = apply_edits(clip, [Style(energy=energy)])
            for side in ("Left", "Right"):
                h, k, a = _body(side + "Leg"), _body(side + "Shin"), _body(side + "Foot")
                assert _knee_sagittal_offset(out, side, h, k, a).max() <= 1e-4

    # Forward-bending knees (make_motion) stay strictly >= 0 in root-local sagittal Z.
    fwd = make_motion(frames=40, jump=(12, 24), height=0.5)
    for energy in (0.5, 1.5):
        out = apply_edits(fwd, [Style(energy=energy)])
        for side in ("Left", "Right"):
            h, k, a = ids(side + "Leg", side + "Shin", side + "Foot")
            assert _knee_sagittal_offset(out, side, h, k, a).min() >= -1e-4


def test_style_straight_t_pose_keeps_exact_root_and_straight_legs():
    # Grounded straight T-pose, all-airborne T-pose, and pitched-foot T-pose must never drop root or bend knees.
    grounded = make_body_motion(frames=20, amplitude=0.0)
    airborne = make_body_motion(frames=8, amplitude=0.0)
    airborne.root_positions[:, 1] = 1.30
    pitched = make_body_motion(frames=10, amplitude=0.0)
    foot_rot = Rotation.from_euler("x", -30.0, degrees=True).as_matrix()
    pitched.rotations[:, _body("LeftFoot")] = foot_rot
    pitched.rotations[:, _body("RightFoot")] = foot_rot

    for clip, base_y, y0 in ((grounded, 0.95, 0.95), (airborne, 0.95, 1.30), (pitched, 0.95, 0.95)):
        for energy in (0.5, 1.5):
            out = apply_edits(clip, [Style(energy=energy)])
            expected_y = base_y + energy * (y0 - base_y)
            np.testing.assert_allclose(out.root_positions[:, 1], expected_y, atol=1e-4)
            np.testing.assert_allclose(out.rotations, clip.rotations, atol=1e-5)
            for side in ("Left", "Right"):
                h, k, a = _body(side + "Leg"), _body(side + "Shin"), _body(side + "Foot")
                assert np.abs(_knee_sagittal_offset(out, side, h, k, a)).max() < 1e-4


def test_style_alternating_clips_preserve_hip_signs_and_knee_crossing():
    # Bounce and airborne sway oscillate symmetrically; neither energy should trap hip flexion or knee on one side.
    for clip, max_k_mean, max_k_peak in (
        (_bounce_motion(), 0.055, 0.135),
        (_airborne_motion(), 0.038, 0.075),
    ):
        for energy in (0.5, 1.5):
            out = apply_edits(clip, [Style(energy=energy)])
            pos_out = joint_positions(out)
            pos_ref = _scaled_only_positions(clip, energy)
            for side in ("Left", "Right"):
                h, k, a = _body(side + "Leg"), _body(side + "Shin"), _body(side + "Foot")
                hip_x = np.degrees(Rotation.from_matrix(out.rotations[:, h]).as_euler("xyz"))[:, 0]
                assert hip_x.min() < -5.0 and hip_x.max() > 5.0
                kz = _knee_sagittal_offset(out, side, h, k, a)
                assert kz.min() < -0.02 and kz.max() > 0.004
                k_dev = np.linalg.norm((pos_out[:, k] - pos_out[:, 0]) - (pos_ref[:, k] - pos_ref[:, 0]), axis=1)
                assert float(k_dev.mean()) <= max_k_mean
                assert float(k_dev.max()) <= max_k_peak

    # Walking gait at energy=0.5 keeps both positive and negative hip flexion close to scaled-only.
    walk25 = _walking_gait(25.0, 40.0)
    out25 = apply_edits(walk25, [Style(energy=0.5)])
    for side in ("Left", "Right"):
        hip_x = np.degrees(Rotation.from_matrix(out25.rotations[:, _body(side + "Leg")]).as_euler("xyz"))[:, 0]
        assert hip_x.min() < -10.0 and hip_x.max() > 10.0


def test_style_long_clip_performance_and_accuracy():
    import time

    clip = make_body_motion(frames=300, amplitude=0.3)
    clip.root_positions[:, 1] += 0.025 * np.sin(np.linspace(0, 2 * np.pi, 300))
    original_sole = _sole_heights(clip)
    t0 = time.perf_counter()
    out = apply_edits(clip, [Style(energy=1.5)])
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    np.testing.assert_allclose(_sole_heights(out), 1.5 * np.maximum(original_sole, 0.0), atol=2e-3)
    np.testing.assert_allclose(
        out.rotations @ np.swapaxes(out.rotations, -1, -2),
        np.broadcast_to(np.eye(3), out.rotations.shape),
        atol=1e-9,
    )


def test_style_knee_side_guard_tolerates_single_outlier_frame():
    # 40-frame forward-bend gait with one noisy frame (frame 20 LeftShin flipped) keeps dominant side protection.
    gait = _walking_gait(30.0, 50.0, frames=40)
    for side in ("Left", "Right"):
        leg, shin = _body(side + "Leg"), _body(side + "Shin")
        gait.rotations[:, leg] = np.swapaxes(gait.rotations[:, leg], -1, -2)
        gait.rotations[:, shin] = np.swapaxes(gait.rotations[:, shin], -1, -2)
    gait.root_positions[:, 1] -= _sole_heights(gait).min()
    gait.rotations[20, _body("LeftShin")] = np.swapaxes(gait.rotations[20, _body("LeftShin")], -1, -2)

    h, k, a = _body("LeftLeg"), _body("LeftShin"), _body("LeftFoot")
    orig_kz = _knee_sagittal_offset(gait, "Left", h, k, a)
    assert orig_kz[20] < -0.05 and (orig_kz > 0.0).sum() == 39

    for energy in (0.5, 1.5):
        out = apply_edits(gait, [Style(energy=energy)])
        kz = _knee_sagittal_offset(out, "Left", h, k, a)
        assert kz.min() >= -1e-4





def _jittered_body_motion(seed=7, frames=60, amplitude=0.2):
    rng = np.random.default_rng(seed)
    base = make_body_motion(frames=frames, amplitude=amplitude)
    base.root_positions[:, 1] -= _sole_heights(base).min()
    rots = base.rotations.copy()
    for j in range(len(base.joint_names)):
        rots[:, j] = rots[:, j] @ Rotation.from_rotvec(rng.normal(0.0, 0.05, (frames, 3))).as_matrix()
    for k, j, deg in (
        (12, _body("LeftArm"), 70.0),
        (25, _body("LeftLeg"), 45.0),
        (40, _body("RightShin"), 55.0),
        (52, _body("LeftForeArm"), 70.0),
    ):
        rots[k, j] = Rotation.from_euler("x", deg, degrees=True).as_matrix() @ rots[k, j]
    root = base.root_positions.copy()
    root[:, 0] += rng.normal(0.0, 0.004, frames)
    root[:, 1] += rng.normal(0.0, 0.001, frames)
    root[:, 2] += rng.normal(0.0, 0.004, frames)
    roofed = Motion(
        base.fps, base.joint_names, base.parents, base.rest_positions,
        base.rest_orientations, rots, root,
    )
    root = roofed.root_positions.copy()
    root[:, 1] -= _sole_heights(roofed).min()
    return Motion(
        base.fps, base.joint_names, base.parents, base.rest_positions,
        base.rest_orientations, rots, root,
    )


def test_smooth_defaults_and_zero_is_exact_noop():
    assert Smooth().amount == 0.5 and Smooth().preserve_contacts is True
    motion = make_body_motion(frames=20, amplitude=0.25)
    before_rot, before_root = motion.rotations.copy(), motion.root_positions.copy()
    for edit in (Smooth(0.0), Smooth(0.0, preserve_contacts=False)):
        out = apply_edits(motion, [edit])
        np.testing.assert_array_equal(out.rotations, before_rot)
        np.testing.assert_array_equal(out.root_positions, before_root)
        assert out is motion
    np.testing.assert_array_equal(motion.rotations, before_rot)
    np.testing.assert_array_equal(motion.root_positions, before_root)


def test_smooth_reduces_jitter_and_spikes_while_keeping_feet_planted():
    jittery = _jittered_body_motion()
    before = measure(jittery)
    before_rot, before_root = jittery.rotations.copy(), jittery.root_positions.copy()
    out = apply_edits(jittery, [Smooth(0.6)])
    after = measure(out)

    assert after.pop_deg_s2 < before.pop_deg_s2 * 0.4
    assert after.jerk_m_s3 < before.jerk_m_s3 * 0.4
    assert after.total > before.total + 5.0
    assert np.isfinite(out.rotations).all() and np.isfinite(out.root_positions).all()
    assert np.abs(out.rotations @ np.swapaxes(out.rotations, -1, -2) - np.eye(3)).max() < 1e-9
    assert np.abs(np.linalg.det(out.rotations) - 1.0).max() < 1e-9

    original_low = _sole_heights(jittery)
    smoothed_low = _sole_heights(out)
    assert smoothed_low.min() >= -1e-6
    grounded = original_low <= 0.02
    assert grounded.any()
    np.testing.assert_allclose(smoothed_low[grounded], np.maximum(original_low[grounded], 0.0), atol=3e-3)
    np.testing.assert_array_equal(jittery.rotations, before_rot)
    np.testing.assert_array_equal(jittery.root_positions, before_root)
    np.testing.assert_allclose(out.root_positions[0], jittery.root_positions[0], atol=1e-12)
    np.testing.assert_allclose(out.root_positions[-1], jittery.root_positions[-1], atol=1e-12)


def test_smooth_preserves_fast_turn_and_suppresses_single_frame_spike():
    frames = 30
    turn = make_body_motion(frames=frames, amplitude=0.0)
    turn.root_positions[:, 1] -= _sole_heights(turn).min()
    u = np.linspace(0.0, 1.0, frames)
    ease = u * u * (3.0 - 2.0 * u)
    rots = turn.rotations.copy()
    rots[:, 0] = Rotation.from_euler("y", (ease * 180.0)[:, None], degrees=True).as_matrix()
    eased = Motion(
        turn.fps, turn.joint_names, turn.parents, turn.rest_positions,
        turn.rest_orientations, rots, turn.root_positions.copy(),
    )
    out = apply_edits(eased, [Smooth(1.0)])
    original_angles = Rotation.from_matrix(eased.rotations[:, 0]).as_euler("yxz", degrees=True)[:, 0]
    smooth_angles = Rotation.from_matrix(out.rotations[:, 0]).as_euler("yxz", degrees=True)[:, 0]
    assert abs(abs(smooth_angles[-1]) - 180.0) < 1e-6
    assert np.abs(smooth_angles - original_angles).max() < 8.0

    rots2 = turn.rotations.copy()
    rots2[:, 0] = Rotation.from_euler("y", (u * 180.0)[:, None], degrees=True).as_matrix()
    constant = Motion(
        turn.fps, turn.joint_names, turn.parents, turn.rest_positions,
        turn.rest_orientations, rots2, turn.root_positions.copy(),
    )
    out2 = apply_edits(constant, [Smooth(1.0)])
    angles2 = Rotation.from_matrix(out2.rotations[:, 0]).as_euler("yxz", degrees=True)[:, 0]
    assert np.abs(angles2 - u * 180.0).max() < 0.05

    static = make_body_motion(frames=frames, amplitude=0.0)
    static.root_positions[:, 1] -= _sole_heights(static).min()
    spiky_rots = static.rotations.copy()
    arm = _body("LeftArm")
    spiky_rots[15, arm] = Rotation.from_euler("x", 80.0, degrees=True).as_matrix()
    spiky = Motion(
        static.fps, static.joint_names, static.parents, static.rest_positions,
        static.rest_orientations, spiky_rots, static.root_positions.copy(),
    )
    damped = apply_edits(spiky, [Smooth(0.6)])
    arm_angles = Rotation.from_matrix(damped.rotations[:, arm]).as_euler("xyz", degrees=True)[:, 0]
    assert np.abs(arm_angles).max() < 30.0  # 80-degree pop suppressed strongly
    assert np.abs(arm_angles).max() > 1.0  # still keeps a smoothed hint of the motion
    assert np.abs(np.linalg.det(damped.rotations) - 1.0).max() < 1e-9


def test_smooth_preserve_contacts_false_lets_grounded_feet_move():
    jittery = _jittered_body_motion(seed=3)
    grounded = _sole_heights(jittery) <= 0.02
    kept = apply_edits(jittery, [Smooth(0.6, preserve_contacts=True)])
    freed = apply_edits(jittery, [Smooth(0.6, preserve_contacts=False)])
    assert _sole_heights(kept).min() >= -1e-6
    np.testing.assert_allclose(
        _sole_heights(kept)[grounded], np.maximum(_sole_heights(jittery)[grounded], 0.0), atol=3e-3
    )
    assert np.abs(_sole_heights(freed)[grounded] - _sole_heights(jittery)[grounded]).max() > 1e-4


def test_smooth_works_for_short_clips_and_validates_fields():
    for frames in (1, 2, 3, 4):
        motion = make_body_motion(frames=frames, amplitude=0.2)
        for amount in (0.0, 0.5, 1.0):
            out = apply_edits(motion, [Smooth(amount)])
            assert len(out.rotations) == frames
            assert np.isfinite(out.rotations).all() and np.isfinite(out.root_positions).all()
            np.testing.assert_allclose(
                out.rotations @ np.swapaxes(out.rotations, -1, -2),
                np.broadcast_to(np.eye(3), out.rotations.shape),
                atol=1e-9,
            )

    base = make_body_motion(frames=20, amplitude=0.2)
    bad_edits = [
        Smooth(1.1),
        Smooth(-0.1),
        Smooth(True),
        Smooth(float("nan")),
        Smooth(float("inf")),
        Smooth(10**400),
        Smooth(0.5, 1),
        Smooth(0.5, "yes"),
        Smooth(0.5, np.bool_(True)),
    ]
    for edit in bad_edits:
        with pytest.raises(CameraFluxError):
            apply_edits(base, [edit])


def test_smooth_runs_before_mirror_edit():
    motion = make_body_motion(frames=20, amplitude=0.3)
    smoothed = apply_edits(motion, [Smooth(0.6)])
    expected = apply_edits(smoothed, [Mirror()])
    actual = apply_edits(motion, [Mirror(), Smooth(0.6)])
    np.testing.assert_allclose(actual.rotations, expected.rotations, atol=1e-12)
    np.testing.assert_allclose(actual.root_positions, expected.root_positions, atol=1e-12)

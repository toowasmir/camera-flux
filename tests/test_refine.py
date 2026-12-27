"""refine(): synthetic motions with known truth, disturbed, must come back nearer to the truth."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from camera_flux.leg_ik import solve_leg
from camera_flux.types import Evidence, Motion, Scene, SceneContact, Surface, default_intrinsics, joint_positions

from camera_flux import likeness, quality
from camera_flux.refine import refine

FPS = 30.0
WIDTH, HEIGHT = 1280, 720
K = default_intrinsics(WIDTH, HEIGHT)
FACING = np.diag([1.0, -1.0, -1.0])  # a camera that looks along -Z

_JOINTS = [("Hips", None, (0, 1.0, 0)), ("Spine1", "Hips", (0, 1.1, 0)), ("Spine2", "Spine1", (0, 1.22, 0)),
           ("Chest", "Spine2", (0, 1.34, 0)), ("Neck1", "Chest", (0, 1.5, 0)), ("Neck2", "Neck1", (0, 1.55, 0)),
           ("Head", "Neck2", (0, 1.6, 0)), ("HeadEnd", "Head", (0, 1.78, 0.02))]
for _s, _x in (("Left", 1), ("Right", -1)):
    _JOINTS += [(_s + "Shoulder", "Chest", (.06 * _x, 1.45, 0)), (_s + "Arm", _s + "Shoulder", (.18 * _x, 1.45, 0)),
                (_s + "ForeArm", _s + "Arm", (.47 * _x, 1.45, -.01)), (_s + "Hand", _s + "ForeArm", (.73 * _x, 1.45, 0)),
                (_s + "HandIndex1", _s + "Hand", (.82 * _x, 1.45, 0)), (_s + "Leg", "Hips", (.1 * _x, .95, 0)),
                (_s + "Shin", _s + "Leg", (.1 * _x, .52, .01)), (_s + "Foot", _s + "Shin", (.1 * _x, .09, 0)),
                (_s + "ToeBase", _s + "Foot", (.1 * _x, .03, .13)), (_s + "ToeEnd", _s + "ToeBase", (.1 * _x, 0.0, .2))]
NAMES = np.array([j[0] for j in _JOINTS])
PARENTS = np.array([-1 if p is None else list(NAMES).index(p) for _, p, _ in _JOINTS])
REST = np.array([j[2] for j in _JOINTS], float)


def j(name):
    return list(NAMES).index(name)


LEGS = [i for i, n in enumerate(NAMES) if any(k in n for k in ("Leg", "Shin", "Foot", "Toe"))]
ARMS = [i for i, n in enumerate(NAMES) if any(k in n for k in ("Arm", "Hand"))]


def euler(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def make(root, ankles, turn=None):
    """A motion with the given hips path and ankle paths (T, 2, 3), arms swinging."""
    count = len(root)
    rot = np.tile(np.eye(3), (count, len(NAMES), 1, 1))
    time = np.arange(count) / FPS
    turn = np.zeros(count) if turn is None else turn
    for t in range(count):
        rot[t, 0] = euler("y", turn[t])
        swing = 25 * np.sin(2 * np.pi * time[t])
        for side, sign, index in (("Left", 1, 0), ("Right", -1, 1)):
            rot[t, j(side + "Arm")] = euler("x", sign * swing) @ euler("z", -75 * sign)
            rot[t, j(side + "ForeArm")] = euler("y", -30 * sign)
            leg, shin, foot = j(side + "Leg"), j(side + "Shin"), j(side + "Foot")
            hip = root[t] + rot[t, 0] @ (REST[leg] - REST[0])
            reference = np.stack([hip, hip + rot[t, 0] @ (REST[shin] - REST[leg]),
                                  hip + rot[t, 0] @ (REST[foot] - REST[leg])])
            upper, lower = np.linalg.norm(REST[shin] - REST[leg]), np.linalg.norm(REST[foot] - REST[shin])
            thigh, calf = solve_leg(upper, lower, hip, ankles[t, index], reference, rot[t, 0], rot[t, 0],
                                    rot[t, 0] @ np.array([0, 0, 1.0]), 0.05)
            rot[t, leg] = rot[t, 0].T @ thigh
            rot[t, shin] = thigh.T @ calf
            rot[t, foot] = calf.T @ rot[t, 0]  # the sole stays flat
    return Motion(FPS, NAMES, PARENTS, REST, np.tile(np.eye(3), (len(NAMES), 1, 1)), rot, root)


def standing(count):
    root = np.tile([0.0, 0.97, 0], (count, 1))
    ankles = np.tile([[0.1, 0.09, 0], [-0.1, 0.09, 0]], (count, 1, 1))
    return root, ankles


def walk(count=60):
    time = np.arange(count) / FPS
    root, ankles = standing(count)
    root[:, 0] = -1.5 + 1.0 * time
    root[:, 1] = 0.94 + 0.01 * np.cos(4 * np.pi * time)
    for side, offset in ((0, 0.0), (1, 0.5)):
        phase = time + offset  # half of each second on the floor, half swinging 1 m on
        step, part = np.floor(phase), phase - np.floor(phase)
        s = np.clip((part - 0.5) * 2, 0, 1)
        ankles[:, side, 0] = -1.5 - offset + 0.25 + step + s * s * (3 - 2 * s)
        ankles[:, side, 1] = 0.09 + 0.08 * np.sin(np.pi * s)
    turn = np.full(count, 90.0)
    ankles[:, :, 2] = [-0.1, 0.1]
    return make(root, ankles, turn)


def jump(count=60):
    root, ankles = standing(count)
    time = np.arange(count) / FPS
    air = np.clip((time - 0.6) / 0.8, 0, 1)
    height = 0.5 * 4 * air * (1 - air)
    root[:, 1] += height
    ankles[:, :, 1] += height[:, None]
    return make(root, ankles)


def crouch(count=60):
    root, ankles = standing(count)
    root[:, 1] -= 0.35 * np.sin(np.pi * np.arange(count) / count) ** 2
    return make(root, ankles)


def turning(count=60):
    root, ankles = standing(count)
    return make(root, ankles, 40 * np.sin(2 * np.pi * np.arange(count) / count))


MOTIONS = {"walk": walk, "jump": jump, "crouch": crouch, "turning": turning}


def film(truth, moving=False, noise_px=1.0, outliers=0.0, seed=1):
    rng = np.random.default_rng(seed)
    count = len(truth.rotations)
    rotations = np.tile(FACING, (count, 1, 1))
    positions = np.tile([0.0, 1.3, 4.5], (count, 1))
    if moving:
        s = np.linspace(0, 1, count)
        rotations = euler("y", -12 + 24 * s[:, None]) @ FACING
        positions[:, 0] = -0.8 + 1.6 * s
    evidence = Evidence(np.zeros((count, len(NAMES), 3)), rotations, positions)
    uv = likeness.project(truth, evidence, K) + rng.normal(0, noise_px, (count, len(NAMES), 2))
    wild = rng.random((count, len(NAMES))) < outliers
    uv[wild] += rng.normal(0, 150, (int(wild.sum()), 2))
    evidence.keypoints[..., :2] = uv
    evidence.keypoints[..., 2] = 0.9
    return evidence


def disturb(truth, kind, seed=2):
    rng = np.random.default_rng(seed)
    count = len(truth.rotations)
    rot, root = truth.rotations.copy(), truth.root_positions.copy()
    if kind == "offset":
        root += [0.08, 0.0, 0.0]
    elif kind == "joints":  # turned about the viewing axis: depth errors cannot be seen
        for name in ("LeftArm", "RightForeArm"):
            chain = [j(name)]
            while PARENTS[chain[0]] >= 0:
                chain.insert(0, int(PARENTS[chain[0]]))
            parent = np.tile(np.eye(3), (count, 1, 1))
            for i in chain[:-1]:
                parent = parent @ rot[:, i]
            rot[:, j(name)] = np.swapaxes(parent, 1, 2) @ euler("z", 15) @ parent @ rot[:, j(name)]
    elif kind == "slide":
        root[:, 0] += 0.12 * np.sin(2 * np.pi * np.arange(count) / count)
    elif kind == "noise":
        root += rng.normal(0, 0.008, root.shape)
        for i in range(len(NAMES)):
            rot[:, i] = rot[:, i] @ Rotation.from_rotvec(rng.normal(0, 0.025, (count, 3))).as_matrix()
    return replace(truth, rotations=rot, root_positions=root)


def quick(motion, evidence):
    return refine(motion, evidence, K, rounds=2)


def stretch_rise(before, after):
    """The largest rise of the mean error over any 0.3 s."""
    change = np.nan_to_num(after.error - before.error)
    return float(np.convolve(change, np.ones(9) / 9, "valid").max())


def error(motion, truth, joints=slice(None)):
    """Mean distance of the joints from the truth, metres."""
    return float(np.linalg.norm(joint_positions(motion) - joint_positions(truth), axis=2)[:, joints].mean())


@pytest.mark.parametrize("name, kind", [("walk", "offset"), ("walk", "noise"), ("jump", "joints"), ("jump", "slide"),
                                        ("crouch", "noise"), ("crouch", "joints"), ("turning", "slide"),
                                        ("turning", "offset")])
def test_comes_back_to_the_truth(name, kind):
    truth = MOTIONS[name]()
    start = disturb(truth, kind)
    result = quick(start, film(truth))
    assert result.rounds >= 1
    assert result.after.total > result.before.total
    # only two arms are wrong there: they must get much better, the whole body not worse
    joints = [j(n) for n in ("LeftForeArm", "LeftHand", "RightHand")] if kind == "joints" else slice(None)
    assert error(result.motion, truth, joints) < 0.6 * error(start, truth, joints)
    assert error(result.motion, truth) < error(start, truth)
    assert quality.measure(result.motion).total >= quality.measure(start).total - 1


@pytest.mark.parametrize("name", ["walk", "turning"])
def test_a_good_motion_stays_good(name):
    truth = MOTIONS[name]()
    result = quick(truth, film(truth, noise_px=3.0))
    assert error(result.motion, truth) < 0.015


@pytest.mark.parametrize("name", ["walk", "jump", "turning"])
def test_moving_camera(name):
    truth = MOTIONS[name]()
    start = disturb(truth, "offset")
    result = quick(start, film(truth, moving=True))
    assert error(result.motion, truth) < 0.6 * error(start, truth)


def test_a_foot_under_the_floor_comes_up():
    truth = walk()
    start = replace(truth, root_positions=truth.root_positions - [0, 0.04, 0])
    result = quick(start, film(truth))
    assert quality.measure(result.motion).sinking_cm < 0.3


def test_outlier_keypoints_are_ignored():
    truth = walk()
    start = disturb(truth, "offset")
    result = quick(start, film(truth, outliers=0.08))
    assert error(result.motion, truth) < 0.5 * error(start, truth)


def test_hidden_legs_and_fingers_keep_their_rotations():
    truth = walk()
    start = disturb(truth, "joints")
    start = replace(start, root_positions=start.root_positions + [0.06, 0, 0])
    evidence = film(truth)
    evidence.keypoints[:, LEGS, 2] = 0.1
    result = quick(start, evidence)
    hidden = [i for i in LEGS] + [j("LeftHandIndex1"), j("RightHandIndex1")]
    np.testing.assert_array_equal(result.motion.rotations[:, hidden], start.rotations[:, hidden])
    np.testing.assert_array_equal(result.motion.rest_positions, start.rest_positions)
    assert result.motion.fps == start.fps and len(result.motion.rotations) == len(start.rotations)
    assert error(result.motion, truth) < error(start, truth)


def test_frames_without_the_actor_do_not_change_and_there_is_no_step():
    truth = walk()
    start = disturb(truth, "offset")
    evidence = film(truth)
    evidence.keypoints[20:40, :, 2] = 0.0
    result = quick(start, evidence)
    np.testing.assert_array_equal(result.motion.rotations[20:40], start.rotations[20:40])
    np.testing.assert_array_equal(result.motion.root_positions[20:40], start.root_positions[20:40])
    change = result.motion.root_positions - start.root_positions
    assert np.abs(change[:, 0]).max() > 0.05
    assert np.linalg.norm(np.diff(change, axis=0), axis=1).max() < 0.03


def test_nothing_seen_returns_the_input_itself():
    start = walk(40)
    evidence = film(start)
    evidence.keypoints[..., 2] = 0.0
    result = quick(start, evidence)
    assert result.motion is start and result.rounds == 0


def test_jump_keeps_its_height():
    truth = jump()
    result = quick(disturb(truth, "offset"), film(truth))
    assert joint_positions(result.motion)[:, j("LeftFoot"), 1].max() == pytest.approx(0.59, abs=0.04)


def test_planted_feet_stand_still():
    truth = crouch()
    result = quick(disturb(truth, "slide"), film(truth))
    feet = joint_positions(result.motion)[:, [j("LeftToeBase"), j("RightToeBase")]]
    assert np.ptp(feet, axis=0).max() < 0.03
    assert abs(feet[..., 1].mean() - REST[j("LeftToeBase"), 1] + REST[:, 1].min()) < 0.015


def test_knees_and_elbows_do_not_bend_backwards():
    truth = turning()
    evidence = film(truth)
    knee = [j("LeftShin"), j("RightShin")]
    evidence.keypoints[:, knee, 0] += 25  # pulls the knees sideways
    result = quick(disturb(truth, "offset"), evidence)
    for name, child, sign in (("Shin", "Foot", 1), ("ForeArm", "Hand", -1)):
        for side in ("Left", "Right"):
            bone = REST[j(side + child)] - REST[j(side + name)]
            forward = (result.motion.rotations[:, j(side + name)] @ bone)[:, 2]
            assert (sign * forward).max() < 0.02


def test_deterministic_and_windows_leave_no_seam(monkeypatch):
    truth = walk(90)
    start = disturb(truth, "offset")
    evidence = film(truth)
    first = quick(start, evidence)
    np.testing.assert_array_equal(first.motion.rotations, quick(start, evidence).motion.rotations)
    import camera_flux.refine._solve as module

    monkeypatch.setattr(module, "WINDOW", 60)
    monkeypatch.setattr(module, "OVERLAP", 20)
    windowed = quick(start, evidence)
    change = windowed.motion.root_positions - start.root_positions
    assert np.linalg.norm(np.diff(change, axis=0), axis=1).max() < 0.02
    assert error(windowed.motion, truth) < 0.5 * error(start, truth)


def test_unseen_feet_under_the_floor_do_not_lift_the_seen_body():
    low = walk()
    low = replace(low, root_positions=low.root_positions - [0, 0.13, 0])
    truth = replace(low, root_positions=low.root_positions + [0.08, 0, 0])
    evidence = film(truth)
    evidence.keypoints[:, LEGS, 2] = 0.1
    result = quick(low, evidence)
    assert np.abs(result.motion.root_positions[:, 1] - low.root_positions[:, 1]).max() < 0.03
    assert error(result.motion, truth) < 0.5 * error(low, truth)


@pytest.mark.parametrize("moving", [False, True])
def test_a_foot_that_glides_in_the_picture_is_not_pinned(moving):
    root, ankles = standing(60)
    glide = 0.35 * np.arange(60) / FPS
    root[:, 0] += glide
    ankles[:, :, 0] += glide[:, None]
    truth = make(root, ankles)
    start = disturb(truth, "offset")
    result = quick(start, film(truth, moving=moving))
    travel = np.ptp(joint_positions(result.motion)[:, j("LeftToeBase"), 0])
    assert travel > 0.9 * np.ptp(joint_positions(truth)[:, j("LeftToeBase"), 0])
    assert np.linalg.norm(joint_positions(result.motion) - joint_positions(truth), axis=2).max() < 0.08


@pytest.mark.parametrize("frames", [[30], range(5, 60, 10), range(20, 28)])
def test_short_dropouts_are_bridged(frames):
    truth = walk()
    start = disturb(truth, "offset")
    evidence = film(truth)
    evidence.keypoints[list(frames), :, 2] = 0.2
    result = quick(start, evidence)
    change = result.motion.root_positions - start.root_positions
    assert result.rounds >= 1
    assert change[5:-5, 0].max() < -0.03  # 0 where a dropout used to take the correction away
    assert error(result.motion, truth) < 0.4 * error(start, truth)


def test_a_stretch_that_gets_worse_goes_back_to_the_input(monkeypatch):
    import camera_flux.refine as module

    truth = walk()
    start = disturb(truth, "offset")
    wrong = truth.root_positions.copy()
    wrong[20:35] += [0, 0.25, 0]  # good on the whole, bad in one stretch
    monkeypatch.setattr(module, "_fit", lambda *args: replace(truth, root_positions=wrong))
    evidence = film(truth)
    result = quick(start, evidence)
    assert result.rounds >= 1
    np.testing.assert_allclose(result.motion.root_positions[20:35], start.root_positions[20:35])
    np.testing.assert_allclose(result.motion.root_positions[50:], truth.root_positions[50:], atol=1e-9)
    assert stretch_rise(result.before, result.after) <= 1.0
    assert np.linalg.norm(np.diff(result.motion.root_positions - start.root_positions, axis=0), axis=1).max() < 0.03


def test_implausible_keypoints_do_not_drag_the_legs_along():
    truth = walk()
    start = disturb(truth, "offset")
    evidence = film(truth)
    evidence.keypoints[:20, LEGS, 0] += 120
    result = quick(start, evidence)
    assert error(result.motion, truth, LEGS) < error(start, truth, LEGS)


def hand_on_fence(count=60):
    """A standing actor with a still right hand on a fence, starting with a drifting hand."""
    root, ankles = standing(count)
    truth = make(root, ankles)
    rotations = truth.rotations.copy()
    rotations[:, j("RightArm")] = np.eye(3)
    rotations[:, j("RightForeArm")] = np.eye(3)
    truth = replace(truth, rotations=rotations)
    hand = joint_positions(truth)[:, j("RightHand")]
    point = hand[15:45].mean(0)
    normal = np.array([0.0, 0.0, 1.0])
    fence = Surface("fence_1", "fence", point, normal, np.array([1.5, 1.2, 0.1]), np.eye(3))
    scene = Scene([fence], [SceneContact("RightHand", 15, 45, "fence_1", point, normal)])
    evidence = film(truth, noise_px=1.0)
    for name in ("RightArm", "RightForeArm"):  # arm keypoint flicker must not freeze the arm
        evidence.keypoints[15:45, j(name), 2] = 0.1
    rotations = truth.rotations.copy()
    time = np.arange(count) / FPS
    for t in range(count):
        rotations[t, j("RightArm")] = euler("y", 10 * np.sin(2 * np.pi * time[t] * 1.1) + 5) @ rotations[t, j("RightArm")]
        rotations[t, j("RightForeArm")] = (
            euler("x", 12 * np.sin(2 * np.pi * time[t] * 1.3) + 5) @ rotations[t, j("RightForeArm")])
    return replace(truth, rotations=rotations), evidence, scene, point, truth


def test_hand_on_fence_contact_pulls_the_hand_and_stops_slide():
    start, evidence, scene, point, _ = hand_on_fence()
    result = refine(start, evidence, K, rounds=2, scene=scene)
    span = slice(15, 45)

    def gap(motion):
        return np.linalg.norm(joint_positions(motion)[span, j("RightHand")] - point, axis=1).mean()

    def slide(motion):
        return np.linalg.norm(np.diff(joint_positions(motion)[span, j("RightHand")], axis=0), axis=1).mean()

    assert result.rounds >= 1
    assert gap(result.motion) < 0.4 * gap(start)
    assert slide(result.motion) < 0.5 * slide(start)
    assert result.after.total >= result.before.total - 0.5
    q = quality.measure(result.motion, scene=scene)
    assert q.total >= quality.measure(start, scene=scene).total - 1
    assert q.total > 95 and q.pop_deg_s2 < 2000


def test_contact_gate_covers_boundaries_and_one_frame_contacts():
    from camera_flux.refine._feet import _contact_gate

    span = np.zeros(20, dtype=bool)
    span[5:12] = True
    gate = _contact_gate(span)
    assert np.all(gate[5:12] == 1.0)
    assert gate[4] < 1.0 and gate[12] < 1.0
    assert np.all(np.diff(gate[:5]) >= 0) and np.all(np.diff(gate[11:]) <= 0)
    one = np.zeros(10, dtype=bool)
    one[4] = True
    assert _contact_gate(one)[4] == 1.0
    assert np.all(_contact_gate(one)[[3, 5]] < 1.0)

    start, evidence, scene, point, truth = hand_on_fence()
    for name in ("RightShoulder", "RightArm", "RightForeArm", "RightHand"):
        evidence.keypoints[15, j(name), 2] = 0.05
        evidence.keypoints[44, j(name), 2] = 0.05
    result = refine(start, evidence, K, rounds=2, scene=scene)
    after = joint_positions(result.motion)[:, j("RightHand")]
    assert np.linalg.norm(after[15] - point) < 0.01
    assert np.linalg.norm(after[44] - point) < 0.01

    evidence = film(truth, noise_px=1.0)
    one_frame = Scene(scene.surfaces, [SceneContact("RightHand", 30, 31, "fence_1", point, np.array([0.0, 0.0, 1.0]))])
    for name in ("RightShoulder", "RightArm", "RightForeArm", "RightHand"):
        evidence.keypoints[30, j(name), 2] = 0.05
    start_gap = np.linalg.norm(joint_positions(start)[30, j("RightHand")] - point)
    one_result = refine(start, evidence, K, rounds=2, scene=one_frame)
    assert one_result.rounds >= 1
    after_one = joint_positions(one_result.motion)[30, j("RightHand")]
    assert np.linalg.norm(after_one - point) < 0.5 * start_gap


def elevated_step(count=60):
    root, ankles = standing(count)
    ankles[:, 0, 1] = 0.4  # left sole 31 cm above the floor
    truth = make(root, ankles)
    foot = joint_positions(truth)[:, j("LeftFoot")]
    floor = float(REST[:, 1].min())
    top = float(foot[15:45, 1].mean() - (REST[j("LeftFoot"), 1] - floor))
    point = np.array([foot[15:45, 0].mean(), top, foot[15:45, 2].mean()])
    normal = np.array([0.0, 1.0, 0.0])
    step = Surface("step_1", "step", point - [0.0, 0.15, 0.0], normal, np.array([1.0, 0.3, 1.0]), np.eye(3))
    scene = Scene([step], [SceneContact("LeftFoot", 15, 45, "step_1", point, normal)])
    evidence = film(truth, noise_px=1.0)
    rotations = truth.rotations.copy()
    time = np.arange(count) / FPS
    for t in range(count):
        rotations[t, j("LeftLeg")] = euler("x", 6 * np.sin(2 * np.pi * time[t] * 1.2) + 3) @ rotations[t, j("LeftLeg")]
        rotations[t, j("LeftShin")] = euler("y", 5 * np.sin(2 * np.pi * time[t] * 1.5)) @ rotations[t, j("LeftShin")]
    return truth, replace(truth, rotations=rotations), evidence, scene, point, normal


def test_elevated_foot_contact_is_not_pulled_to_the_floor():
    truth, start, evidence, scene, point, normal = elevated_step()
    result = refine(start, evidence, K, rounds=2, scene=scene)
    span = slice(15, 45)
    before = joint_positions(start)[span, j("LeftFoot")]
    after = joint_positions(result.motion)[span, j("LeftFoot")]
    assert result.rounds >= 1
    assert after[:, 1].mean() > 0.30  # still on the elevated step, not y = 0
    assert abs(after[:, 1].mean() - 0.4) < 0.06
    slide_before = np.linalg.norm(np.diff(before, axis=0), axis=1).mean()
    slide_after = np.linalg.norm(np.diff(after, axis=0), axis=1).mean()
    assert slide_after < 0.5 * slide_before
    q = quality.measure(result.motion, scene=scene)
    assert q.total >= quality.measure(start, scene=scene).total - 1
    assert q.sinking_cm < 1


def test_elevated_foot_contact_keeps_foot_pitch_and_plane_height():
    truth, start, evidence, scene, point, normal = elevated_step()
    result = refine(start, evidence, K, rounds=2, scene=scene)
    floor = float(REST[:, 1].min())
    target = point + [0.0, REST[j("LeftFoot"), 1] - floor, 0.0]
    toe_target = point + [0.0, REST[j("LeftToeBase"), 1] - floor, 0.0]
    span = slice(15, 45)

    def metrics(motion):
        pos = joint_positions(motion)
        foot, toe = pos[span, j("LeftFoot")], pos[span, j("LeftToeBase")]
        gap = np.linalg.norm(foot - target, axis=1).mean()
        plane = np.abs((toe - toe_target) @ normal).mean()
        vec = toe - foot
        pitch = np.degrees(np.arctan2(vec[:, 1], np.linalg.norm(vec[:, [0, 2]], axis=1))).mean()
        return gap, plane, pitch

    foot_before, toe_before, pitch_before = metrics(start)
    foot_after, toe_after, pitch_after = metrics(result.motion)
    truth_pitch = metrics(truth)[2]
    assert result.rounds >= 1
    assert foot_after < 0.5 * foot_before
    assert toe_after < 0.5 * toe_before
    assert abs(pitch_after - truth_pitch) < abs(pitch_before - truth_pitch)
    assert abs(pitch_after - truth_pitch) < 1.0


def test_elevated_foot_contact_opens_leg_gate_with_low_leg_keypoints():
    truth, start, evidence, scene, point, normal = elevated_step()
    for name in ("LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase"):
        evidence.keypoints[15:45, j(name), 2] = 0.05
    result = refine(start, evidence, K, rounds=2, scene=scene)
    floor = float(REST[:, 1].min())
    target = point + [0.0, REST[j("LeftFoot"), 1] - floor, 0.0]
    span = slice(15, 45)

    def gap(motion):
        return np.linalg.norm(joint_positions(motion)[span, j("LeftFoot")] - target, axis=1).mean()

    assert result.rounds >= 1
    assert gap(result.motion) < 0.35 * gap(start)
    after = joint_positions(result.motion)[span, j("LeftFoot")]
    assert after[:, 1].mean() > 0.30


def test_contact_fallback_rejects_lower_likeness_even_when_drift_drops(monkeypatch):
    import camera_flux.refine as module
    from camera_flux.refine import _contact_drift

    start, evidence, scene, _point, truth = hand_on_fence()
    rotations = truth.rotations.copy()
    rotations[:, j("LeftLeg")] = euler("x", 2.0) @ rotations[:, j("LeftLeg")]
    candidate = replace(truth, rotations=rotations)
    before = likeness.measure(start, evidence, K)
    cand_like = likeness.measure(candidate, evidence, K)
    assert before.total - 0.5 < cand_like.total < before.total
    assert _contact_drift(candidate, scene) < _contact_drift(start, scene) - 0.01
    guarded = module._guard(start, candidate, evidence, K, before.error)
    assert _contact_drift(guarded, scene) < _contact_drift(start, scene) - 0.01
    monkeypatch.setattr(module, "_fit", lambda *args: candidate)
    result = refine(start, evidence, K, rounds=1, scene=scene)
    assert result.rounds == 0 and result.motion is start


def test_scene_none_is_identical_to_the_default_call():
    truth = walk()
    start = disturb(truth, "offset")
    evidence = film(truth)
    default = refine(start, evidence, K, rounds=2)
    explicit = refine(start, evidence, K, rounds=2, scene=None)
    np.testing.assert_array_equal(default.motion.rotations, explicit.motion.rotations)
    np.testing.assert_array_equal(default.motion.root_positions, explicit.motion.root_positions)
    assert default.before.total == explicit.before.total
    assert default.after.total == explicit.after.total
    assert default.rounds == explicit.rounds

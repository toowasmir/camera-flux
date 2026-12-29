"""Scene detection: synthetic motions with known surfaces and contacts."""

from __future__ import annotations

import numpy as np
import pytest

from camera_flux.fill import Contact
from camera_flux.leg_ik import solve_leg
from camera_flux.scene import detect_scene, scene_contact_error
from camera_flux.types import Motion, Scene, SceneContact, Surface, joint_positions

FPS = 30.0
_JOINTS = [
    ("Hips", None, (0.0, 1.0, 0.0)),
    ("LeftLeg", "Hips", (0.1, 0.95, 0.0)),
    ("LeftShin", "LeftLeg", (0.1, 0.52, 0.0)),
    ("LeftFoot", "LeftShin", (0.1, 0.0, 0.0)),
    ("RightLeg", "Hips", (-0.1, 0.95, 0.0)),
    ("RightShin", "RightLeg", (-0.1, 0.52, 0.0)),
    ("RightFoot", "RightShin", (-0.1, 0.0, 0.0)),
    ("LeftArm", "Hips", (0.18, 1.45, 0.0)),
    ("LeftForeArm", "LeftArm", (0.50, 1.45, 0.0)),
    ("LeftHand", "LeftForeArm", (0.95, 1.45, 0.0)),
    ("RightArm", "Hips", (-0.18, 1.45, 0.0)),
    ("RightForeArm", "RightArm", (-0.50, 1.45, 0.0)),
    ("RightHand", "RightForeArm", (-0.95, 1.45, 0.0)),
]
NAMES = np.array([j[0] for j in _JOINTS])
PARENTS = np.array([-1 if p is None else [x[0] for x in _JOINTS].index(p) for _, p, _ in _JOINTS])
REST = np.array([j[2] for j in _JOINTS], dtype=np.float64)
IDENTITY = np.tile(np.eye(3), (len(NAMES), 1, 1))


def j(name: str) -> int:
    return list(NAMES).index(name)


def make_motion(root: np.ndarray, ankles: np.ndarray, hands: np.ndarray) -> Motion:
    """A motion whose feet and hands follow the given world-space targets (two-bone IK)."""
    root = np.asarray(root, dtype=np.float64)
    ankles = np.asarray(ankles, dtype=np.float64)
    hands = np.asarray(hands, dtype=np.float64)
    count = len(root)
    rotations = np.tile(np.eye(3), (count, len(NAMES), 1, 1))
    forward = np.array([0.0, 0.0, 1.0])
    eye = np.eye(3)
    for t in range(count):
        for side, index in (("Left", 0), ("Right", 1)):
            leg, shin, foot = j(side + "Leg"), j(side + "Shin"), j(side + "Foot")
            hip = root[t] + (REST[leg] - REST[0])
            reference = np.stack([hip, hip + (REST[shin] - REST[leg]), hip + (REST[foot] - REST[leg])])
            upper = float(np.linalg.norm(REST[shin] - REST[leg]))
            lower = float(np.linalg.norm(REST[foot] - REST[shin]))
            thigh, calf = solve_leg(upper, lower, hip, ankles[t, index], reference, eye, eye, forward, 0.05)
            rotations[t, leg] = thigh
            rotations[t, shin] = thigh.T @ calf
            rotations[t, foot] = calf.T

            arm, forearm, hand = j(side + "Arm"), j(side + "ForeArm"), j(side + "Hand")
            shoulder = root[t] + (REST[arm] - REST[0])
            reference = np.stack([shoulder, shoulder + (REST[forearm] - REST[arm]),
                                  shoulder + (REST[hand] - REST[arm])])
            upper = float(np.linalg.norm(REST[forearm] - REST[arm]))
            lower = float(np.linalg.norm(REST[hand] - REST[forearm]))
            thigh, calf = solve_leg(upper, lower, shoulder, hands[t, index], reference, eye, eye, forward, 0.05)
            rotations[t, arm] = thigh
            rotations[t, forearm] = thigh.T @ calf
            rotations[t, hand] = calf.T
    return Motion(FPS, NAMES, PARENTS, REST, IDENTITY.copy(), rotations, root)


def planted_feet(root: np.ndarray) -> np.ndarray:
    """Ankles on the floor at y = 0, under the hips (x offsets ±0.1)."""
    count = len(root)
    ankles = np.zeros((count, 2, 3))
    ankles[:, 0, 0] = root[:, 0] + 0.1
    ankles[:, 1, 0] = root[:, 0] - 0.1
    ankles[:, 0, 2] = root[:, 2]
    ankles[:, 1, 2] = root[:, 2]
    return ankles


def hanging_hands(root: np.ndarray) -> np.ndarray:
    """Relaxed arms at the sides (hands below the hips, close to the body)."""
    count = len(root)
    hands = np.zeros((count, 2, 3))
    hands[:, 0] = root + np.array([0.23, -0.25, 0.0])
    hands[:, 1] = root + np.array([-0.23, -0.25, 0.0])
    return hands


def swinging_hands(root: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Arms swinging freely (never stationary for long)."""
    count = len(root)
    hands = np.zeros((count, 2, 3))
    phase = 2.0 * np.pi * 1.0 * time
    for index, side, sign in ((0, "Left", 1.0), (1, "Right", -1.0)):
        shoulder = root + (REST[j(side + "Arm")] - REST[0])
        hands[:, index] = shoulder + np.stack([
            np.full(count, 0.15 * sign),
            -0.35 + 0.05 * np.cos(phase),
            0.20 * np.sin(phase) * sign,
        ], axis=1)
    return hands


def walk_motion(count: int = 90) -> Motion:
    time = np.arange(count) / FPS
    root = np.zeros((count, 3))
    root[:, 0] = -1.5 + 0.8 * time
    root[:, 1] = 1.0
    ankles = np.zeros((count, 2, 3))
    for side, offset in ((0, 0.0), (1, 0.5)):
        phase = time + offset
        step = np.floor(phase)
        part = phase - step
        s = np.clip((part - 0.5) * 2.0, 0.0, 1.0)
        smooth = s * s * (3.0 - 2.0 * s)
        ankles[:, side, 0] = -1.5 - 0.4 * offset + 0.2 + 0.8 * step + 0.8 * smooth
        ankles[:, side, 1] = 0.10 * np.sin(np.pi * s)
        ankles[:, side, 2] = 0.1 if side == 0 else -0.1
    return make_motion(root, ankles, swinging_hands(root, time))


def dance_motion(count: int = 90) -> Motion:
    time = np.arange(count) / FPS
    root = np.tile([0.0, 1.0, 0.0], (count, 1))
    return make_motion(root, planted_feet(root), swinging_hands(root, time))


def jump_motion(count: int = 60) -> Motion:
    time = np.arange(count) / FPS
    air = np.clip((time - 0.6) / 0.8, 0.0, 1.0)
    height = 0.5 * 4.0 * air * (1.0 - air)
    root = np.tile([0.0, 1.0, 0.0], (count, 1))
    root[:, 1] += height
    ankles = planted_feet(root)
    ankles[:, :, 1] += height[:, None]
    return make_motion(root, ankles, hanging_hands(root))


def fence_vault_motion(count: int = 60) -> Motion:
    time = np.arange(count) / FPS
    root = np.zeros((count, 3))
    root[:, 0] = -1.2 + 1.2 * time
    u = np.clip((time - 0.70) / 0.60, 0.0, 1.0)
    bump = 0.25 * np.sin(np.pi * u) ** 2
    root[:, 1] = 1.0 + bump

    ankles = np.zeros((count, 2, 3))
    tuck_u = np.clip((time - 0.80) / 0.40, 0.0, 1.0)
    tuck = np.sin(np.pi * tuck_u) ** 2
    for side, sign in ((0, 1.0), (1, -1.0)):
        ankles[:, side, 0] = root[:, 0] + 0.1 * sign
        ankles[:, side, 1] = (root[:, 1] - 1.0) + 0.90 * tuck
        ankles[:, side, 2] = 0.10 * sign * tuck

    hands = swinging_hands(root, time)
    plant = (time >= 0.80) & (time <= 1.40)
    hands[plant, 1] = np.array([0.0, 1.08, 0.0])
    return make_motion(root, ankles, hands)


def wall_push_motion(count: int = 45) -> Motion:
    time = np.arange(count) / FPS
    root = np.zeros((count, 3))
    root[:, 0] = np.interp(time, [0.0, 0.5, 0.85, 1.45], [1.0, 0.4, 0.4, 1.0])
    root[:, 1] = 1.0
    ankles = planted_feet(root)
    plant = (time >= 0.5) & (time <= 0.80)
    ankles[plant, 1] = np.array([0.0, 0.95, 0.0])
    return make_motion(root, ankles, swinging_hands(root, time))


def step_motion(count: int = 70) -> Motion:
    root = np.zeros((count, 3))
    for i in range(count):
        if i <= 10:
            root[i, 1] = 1.0
        elif i < 25:
            s = (i - 10) / 15.0
            root[i, 1] = 1.0 + 0.8 * (s * s * (3.0 - 2.0 * s))
        else:
            root[i, 1] = 1.8
    ankles = planted_feet(root)
    ankles[:, :, 1] = root[:, 1:2] - 1.0
    return make_motion(root, ankles, hanging_hands(root))


def prop_rest_motion(count: int = 90) -> Motion:
    time = np.arange(count) / FPS
    root = np.zeros((count, 3))
    root[:, 2] = -0.10 + 0.30 * (time / 3.0)  # body moves/leans around the planted hand
    root[:, 1] = 0.98
    hands = swinging_hands(root, time)
    plant = (time >= 0.5) & (time <= 2.5)
    hands[plant, 1] = np.array([0.0, 0.85, 0.35])
    return make_motion(root, planted_feet(root), hands)


def prop_held_motion(count: int = 90) -> Motion:
    """Both hands move together in free space holding something (must NOT emit a fixed prop)."""
    time = np.arange(count) / FPS
    root = np.zeros((count, 3))
    root[:, 0] = -0.5 + 0.5 * time
    root[:, 1] = 1.0
    ankles = planted_feet(root)
    hands = np.zeros((count, 2, 3))
    hands[:, 0] = root + np.array([0.15, 0.05, 0.35])
    hands[:, 1] = root + np.array([-0.15, 0.05, 0.35])
    return make_motion(root, ankles, hands)


def frozen_hands_motion(hand_y: float, count: int = 90) -> Motion:
    """A dancer freezes raised hands in place while the whole body stands still."""
    time = np.arange(count) / FPS
    root = np.tile([0.0, 1.0, 0.0], (count, 1))
    hands = swinging_hands(root, time)
    frozen = (time >= 0.5) & (time <= 1.2)
    hands[frozen, 0] = root[frozen] + np.array([0.35, hand_y - 1.0, 0.35])
    hands[frozen, 1] = root[frozen] + np.array([-0.35, hand_y - 1.0, 0.35])
    return make_motion(root, planted_feet(root), hands)


def test_plain_floor_walk_emits_only_floor():
    motion = walk_motion()
    scene = detect_scene(motion)
    assert [s.id for s in scene.surfaces] == ["floor"]
    floor = scene.surface("floor")
    assert floor is not None and floor.kind == "floor"
    assert floor.normal == pytest.approx([0.0, 1.0, 0.0])
    assert floor.size[0] >= 4.0 and floor.size[2] >= 4.0
    assert floor.center[1] + floor.size[1] / 2.0 == pytest.approx(0.0, abs=1e-9)
    assert scene.contacts, "a walk must have floor contacts"
    assert all(c.surface_id == "floor" for c in scene.contacts)
    assert all(c.joint in ("LeftFoot", "RightFoot") for c in scene.contacts)
    assert any(c.joint == "RightFoot" for c in scene.contacts)
    assert any(c.joint == "LeftFoot" for c in scene.contacts)


def test_plain_floor_dance_and_jump_emit_only_floor():
    for motion in (dance_motion(), jump_motion()):
        scene = detect_scene(motion)
        assert [s.id for s in scene.surfaces] == ["floor"], [s.id for s in scene.surfaces]
        assert all(c.surface_id == "floor" for c in scene.contacts)


def test_one_frame_glitch_does_not_break_a_floor_contact():
    count = 90
    root = np.tile([0.0, 1.0, 0.0], (count, 1))
    base = dance_motion(count)
    positions = joint_positions(base)
    ankles = np.zeros((count, 2, 3))
    hands = np.zeros((count, 2, 3))
    for side, foot_name, hand_name in ((0, "LeftFoot", "LeftHand"), (1, "RightFoot", "RightHand")):
        ankles[:, side] = positions[:, j(foot_name)]
        hands[:, side] = positions[:, j(hand_name)]
    mid = count // 2
    ankles[mid, 0, 1] += 0.03  # one-frame glitch while planted
    glitched = make_motion(root, ankles, hands)
    scene = detect_scene(glitched)
    left = [c for c in scene.contacts if c.joint == "LeftFoot" and c.surface_id == "floor"]
    assert len(left) == 1
    assert left[0].start <= mid < left[0].end
    assert left[0].end - left[0].start >= count - 4


def test_fence_vault_detects_fence_and_right_hand_contact():
    motion = fence_vault_motion()
    scene = detect_scene(motion)
    fence = scene.surface("fence_1")
    assert fence is not None and fence.kind == "fence"
    top = fence.center[1] + fence.size[1] / 2.0
    assert top == pytest.approx(1.08, abs=0.05)
    assert fence.normal == pytest.approx([0.0, 1.0, 0.0])
    assert fence.size[0] >= 1.8 and fence.size[2] == pytest.approx(0.12)
    assert np.linalg.det(fence.rotation) == pytest.approx(1.0, abs=1e-6)
    assert fence.rotation[:, 1] == pytest.approx([0.0, 1.0, 0.0])
    hand_contacts = [c for c in scene.contacts if c.joint == "RightHand" and c.surface_id == "fence_1"]
    assert hand_contacts, [(c.joint, c.surface_id) for c in scene.contacts]
    contact = hand_contacts[0]
    assert contact.point[1] == pytest.approx(1.08, abs=0.05)
    assert contact.normal == pytest.approx([0.0, 1.0, 0.0])
    assert contact.source == "auto"
    # Feet rise above y = 1.0 m during the vault (the motion itself must match the test brief).
    positions = joint_positions(motion)
    assert positions[:, [j("LeftFoot"), j("RightFoot")], 1].max() > 1.0


def test_occluded_legs_with_planted_hand_detects_fence():
    count = 60
    root = np.tile([0.0, 1.0, 0.0], (count, 1))
    hands = hanging_hands(root)
    hands[:, 1] = root + np.array([-0.30, -0.05, 0.30])  # right hand planted at rail height
    motion = make_motion(root, planted_feet(root), hands)
    positions = joint_positions(motion)
    from camera_flux.types import Evidence
    keypoints = np.zeros((count, len(NAMES), 3))
    keypoints[..., :2] = positions[:, :, [0, 2]] * 100.0
    keypoints[..., 2] = 0.9
    for name in ("LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"):
        keypoints[:, j(name), 2] = 0.1
    camera_rotations = np.tile(np.eye(3), (count, 1, 1))
    camera_positions = np.tile([0.0, 1.0, 4.0], (count, 1))
    evidence = Evidence(keypoints, camera_rotations, camera_positions)
    intrinsics = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    scene = detect_scene(motion, evidence, intrinsics)
    fence = scene.surface("fence_1")
    assert fence is not None and fence.kind == "fence"
    contacts = [c for c in scene.contacts if c.joint == "RightHand" and c.surface_id == "fence_1"]
    assert contacts
    assert not any(c.joint in ("LeftFoot", "RightFoot") for c in scene.contacts)


def test_step_ledge_climb_detects_step():
    motion = step_motion()
    scene = detect_scene(motion)
    ids = [s.id for s in scene.surfaces]
    assert ids == ["floor", "step_1"], ids
    step = scene.surface("step_1")
    assert step is not None and step.kind == "step"
    top = step.center[1] + step.size[1] / 2.0
    assert top == pytest.approx(0.80, abs=0.05)
    assert step.center[1] == pytest.approx(top / 2.0, abs=0.02)
    assert step.size[1] == pytest.approx(top, abs=0.02)
    assert step.normal == pytest.approx([0.0, 1.0, 0.0])
    step_contacts = [c for c in scene.contacts if c.surface_id == "step_1"]
    assert {c.joint for c in step_contacts} == {"LeftFoot", "RightFoot"}
    assert all(c.point[1] == pytest.approx(top, abs=0.05) for c in step_contacts)
    assert all(c.source == "auto" for c in step_contacts)


def test_wall_push_off_detects_vertical_wall_with_normal_toward_actor():
    motion = wall_push_motion()
    scene = detect_scene(motion)
    wall = scene.surface("wall_1")
    assert wall is not None and wall.kind == "wall"
    assert wall.normal[1] == pytest.approx(0.0, abs=1e-6)
    assert np.linalg.norm(wall.normal) == pytest.approx(1.0, abs=1e-6)
    assert wall.normal[0] > 0.9, "wall normal must point from the wall toward the actor's hips (+X)"
    assert np.linalg.det(wall.rotation) == pytest.approx(1.0, abs=1e-6)
    assert wall.rotation[:, 1] == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    assert wall.rotation[:, 2] == pytest.approx(wall.normal, abs=1e-6)
    top = wall.center[1] + wall.size[1] / 2.0
    assert top >= 2.0
    assert wall.center[1] == pytest.approx(top / 2.0, abs=1e-6)
    foot_contacts = [c for c in scene.contacts if c.surface_id == "wall_1"]
    assert foot_contacts and any(c.joint in ("LeftFoot", "RightFoot") for c in foot_contacts)


def test_resting_hand_detects_prop():
    motion = prop_rest_motion()
    scene = detect_scene(motion)
    ids = [s.id for s in scene.surfaces]
    assert ids == ["floor", "prop_1"], ids
    prop = scene.surface("prop_1")
    assert prop is not None and prop.kind == "prop"
    contacts = [c for c in scene.contacts if c.surface_id == "prop_1"]
    assert len(contacts) == 1 and contacts[0].joint == "RightHand"
    assert contacts[0].source == "auto"
    assert contacts[0].point[1] == pytest.approx(0.85, abs=0.03)


def test_two_hands_moving_together_do_not_emit_fixed_prop():
    motion = prop_held_motion()
    scene = detect_scene(motion)
    assert [s.id for s in scene.surfaces] == ["floor"]
    assert scene.contacts == []


def test_frozen_free_air_dance_hands_emit_no_obstacles():
    for height in (1.5, 1.2):  # high (wall range) and rail/prop range
        motion = frozen_hands_motion(height)
        scene = detect_scene(motion)
        assert [s.id for s in scene.surfaces] == ["floor"], [s.id for s in scene.surfaces]
        assert all(c.surface_id == "floor" for c in scene.contacts)


def test_bridge_does_not_absorb_leading_or_trailing_false_runs():
    from camera_flux.scene.detect import _bridge

    mask = np.array([False, False, True, False, True, False, False, False])
    bridged = _bridge(mask, 4)
    assert bridged.tolist() == [False, False, True, True, True, False, False, False]
    assert not _bridge(np.zeros(8, dtype=bool), 4).any()


def test_empty_and_tiny_motions_return_valid_scene():
    empty = Motion(FPS, NAMES, PARENTS, REST, IDENTITY.copy(),
                   np.zeros((0, len(NAMES), 3, 3)), np.zeros((0, 3)))
    scene = detect_scene(empty)
    assert [s.id for s in scene.surfaces] == ["floor"]
    assert scene.contacts == []
    floor = scene.surface("floor")
    assert floor.center == pytest.approx([0.0, -0.025, 0.0])
    assert floor.size == pytest.approx([4.0, 0.05, 4.0])

    for count in (1, 2):
        root = np.tile([0.0, 1.0, 0.0], (count, 1))
        motion = make_motion(root, planted_feet(root), hanging_hands(root))
        scene = detect_scene(motion)
        assert [s.id for s in scene.surfaces] == ["floor"]
        assert isinstance(scene.contacts, list)
        # Contact diagnostics stay safe on tiny clips too.
        assert scene_contact_error(motion, scene)["all_gap_mean_cm"] == 0.0

    one_root = np.tile([0.0, 1.0, 0.0], (1, 1))
    one = make_motion(one_root, planted_feet(one_root), hanging_hands(one_root))
    scene = detect_scene(one, ai_contacts=[Contact("RightFoot", 0, 1, None)])
    assert [s.id for s in scene.surfaces] == ["floor"]
    assert len(scene.contacts) == 1
    assert scene.contacts[0].joint == "RightFoot" and scene.contacts[0].source == "ai"
    hand_scene = detect_scene(one, ai_contacts=[Contact("LeftHand", 0, 1, None)])
    assert [s.id for s in hand_scene.surfaces] == ["floor", "prop_1"]
    assert hand_scene.contacts[0].joint == "LeftHand" and hand_scene.contacts[0].source == "ai"


def test_all_zero_evidence_does_not_trigger_fence_or_nan_crash():
    from camera_flux.types import Evidence

    motion = prop_rest_motion()
    count = len(motion.rotations)
    zero = Evidence(
        np.zeros((count, len(NAMES), 3)),
        np.tile(np.eye(3), (count, 1, 1)),
        np.tile([0.0, 1.0, 4.0], (count, 1)),
    )
    intrinsics = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])

    without_k = detect_scene(motion, zero)
    assert not any(s.kind == "fence" for s in without_k.surfaces)
    assert any(s.kind == "prop" for s in without_k.surfaces)
    with_k = detect_scene(motion, zero, intrinsics)
    assert not any(s.kind == "fence" for s in with_k.surfaces)
    assert [s.id for s in with_k.surfaces] == ["floor"]

    positions = joint_positions(motion)
    keypoints = np.zeros((count, len(NAMES), 3))
    keypoints[..., :2] = positions[:, :, [0, 2]] * 100.0
    keypoints[..., 2] = 0.9
    for name in ("LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"):
        keypoints[:, j(name), 2] = 0.1
    rotations = np.tile(np.eye(3), (count, 1, 1))
    camera_positions = np.tile([0.0, 1.0, 4.0], (count, 1))
    bad_variants = []
    for mutate in ("keypoints", "rotations", "positions"):
        kp, rot, pos = keypoints.copy(), rotations.copy(), camera_positions.copy()
        bad = Evidence(kp, rot, pos)
        if mutate == "keypoints":
            bad.keypoints[5, j("RightHand"), 0] = np.nan
        elif mutate == "rotations":
            bad.camera_rotations[5, 0, 0] = np.nan
        else:
            bad.camera_positions[5, 0] = np.nan
        bad_variants.append(bad)
    for bad in bad_variants:
        scene = detect_scene(motion, bad, intrinsics)
        assert not any(s.kind == "fence" for s in scene.surfaces)
        assert any(s.kind == "prop" for s in scene.surfaces)


def test_ai_contacts_merge_without_duplicating():
    # Standing actor with a short stationary LeftHand window (auto misses it) and planted feet.
    count = 60
    time = np.arange(count) / FPS
    root = np.tile([0.0, 1.0, 0.0], (count, 1))
    hands = hanging_hands(root)
    # Left hand moves except for a short 3-frame stationary window (shorter than auto minimum).
    hands[:, 0] = root + np.stack([
        np.full(count, 0.35), np.full(count, 0.10), 0.30 + 0.25 * np.sin(2.0 * np.pi * time)
    ], axis=1)
    hands[10:13, 0] = hands[10, 0]
    motion = make_motion(root, planted_feet(root), hands)

    ai = [
        Contact("RightFoot", 10, 25, None),  # overlaps the auto floor contact
        Contact("LeftHand", 10, 13, None),  # new short contact auto cannot detect
        Contact("Unknown", 0, 10, None),  # invalid joint: ignored
        Contact("LeftFoot", 50, 50, None),  # invalid span: ignored
        Contact("LeftFoot", -5, 70, None),  # out of range: ignored
    ]
    scene = detect_scene(motion, ai_contacts=ai)

    right = [c for c in scene.contacts if c.joint == "RightFoot" and c.surface_id == "floor"]
    assert len(right) == 1
    assert right[0].source == "ai"
    assert right[0].start == 0 and right[0].end == count

    left_hand = [c for c in scene.contacts if c.joint == "LeftHand"]
    assert len(left_hand) == 1
    assert left_hand[0].source == "ai"
    assert left_hand[0].start == 10 and left_hand[0].end == 13
    assert left_hand[0].surface_id == "prop_1"
    # The AI contact is anchored to the motion over its span.
    positions = joint_positions(motion)
    expected = positions[10:13, j("LeftHand")].mean(axis=0)
    assert left_hand[0].point == pytest.approx(expected, abs=0.02)
    assert all(c.joint != "Unknown" for c in scene.contacts)
    assert not any(c.joint == "LeftFoot" and c.end > 65 for c in scene.contacts)


def test_contact_error_reports_exact_offset_and_sliding_contacts():
    # Exact floor contact: feet planted at y = 0, no slide.
    count = 60
    root = np.tile([0.0, 1.0, 0.0], (count, 1))
    exact_motion = make_motion(root, planted_feet(root), hanging_hands(root))
    floor = Surface("floor", "floor", np.array([0.0, -0.025, 0.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([4.0, 0.05, 4.0]), np.eye(3))
    exact_scene = Scene([floor], [SceneContact("RightFoot", 10, 40, "floor",
                                              np.array([-0.1, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))])
    error = scene_contact_error(exact_motion, exact_scene)
    assert error["all_gap_mean_cm"] == pytest.approx(0.0, abs=0.05)
    assert error["all_gap_max_cm"] == pytest.approx(0.0, abs=0.05)
    assert error["all_slide_mean_cm_s"] == pytest.approx(0.0, abs=0.1)
    assert error["non_floor_gap_mean_cm"] == 0.0
    assert error["non_floor_gap_max_cm"] == 0.0
    assert error["non_floor_slide_mean_cm_s"] == 0.0
    assert error["non_floor_contact_count"] == 0.0

    # Offset floor contact: lift the actor 5 cm -> 5 cm gap.
    lifted_root = root.copy()
    lifted_root[:, 1] += 0.05
    lifted_ankles = planted_feet(root)
    lifted_ankles[:, :, 1] += 0.05
    lifted_motion = make_motion(lifted_root, lifted_ankles, hanging_hands(lifted_root))
    error = scene_contact_error(lifted_motion, exact_scene)
    assert error["all_gap_mean_cm"] == pytest.approx(5.0, abs=0.15)
    assert error["all_gap_max_cm"] == pytest.approx(5.0, abs=0.15)

    # Sliding contact: move the actor 0.5 m/s sideways along the floor.
    slide_root = root.copy()
    slide_root[:, 0] = 0.5 * np.arange(count) / FPS
    slide_ankles = planted_feet(slide_root)
    slide_motion = make_motion(slide_root, slide_ankles, hanging_hands(slide_root))
    error = scene_contact_error(slide_motion, exact_scene)
    assert error["all_gap_mean_cm"] == pytest.approx(0.0, abs=0.1)
    assert error["all_slide_mean_cm_s"] == pytest.approx(50.0, abs=1.5)

    # Non-floor step contact: standing on a 0.80 m box is exact, 5 cm below is a 5 cm gap.
    step = Surface("step_1", "step", np.array([0.0, 0.40, 0.0]), np.array([0.0, 1.0, 0.0]),
                   np.array([1.0, 0.80, 1.0]), np.eye(3))
    step_scene = Scene([floor, step], [SceneContact("RightFoot", 10, 40, "step_1",
                                                    np.array([-0.1, 0.80, 0.0]), np.array([0.0, 1.0, 0.0]))])
    step_root = np.tile([0.0, 1.8, 0.0], (count, 1))
    step_ankles = planted_feet(step_root)
    step_ankles[:, :, 1] = 0.80
    step_motion = make_motion(step_root, step_ankles, hanging_hands(step_root))
    error = scene_contact_error(step_motion, step_scene)
    assert error["all_gap_mean_cm"] == pytest.approx(0.0, abs=0.1)
    assert error["non_floor_gap_mean_cm"] == pytest.approx(0.0, abs=0.1)
    assert error["non_floor_contact_count"] == 1.0

    low_ankles = step_ankles.copy()
    low_ankles[:, :, 1] -= 0.05
    low_root = step_root.copy()
    low_root[:, 1] -= 0.05
    low_motion = make_motion(low_root, low_ankles, hanging_hands(low_root))
    error = scene_contact_error(low_motion, step_scene)
    assert error["non_floor_gap_mean_cm"] == pytest.approx(5.0, abs=0.15)
    assert error["non_floor_gap_max_cm"] == pytest.approx(5.0, abs=0.15)

def bank_landing_motion(count: int = 78) -> Motion:
    """Jump from the ground and land briefly on a raised bank, feet offset from the hips."""
    time = np.arange(count) / FPS
    root = np.zeros((count, 3), dtype=np.float64)
    root[:, 1] = 1.0
    ankles = planted_feet(root)
    ankles[:, :, 1] = 0.0
    flight = np.arange(30, 55)
    root[flight, 1] = 1.0 + 0.9 * np.sin(np.pi * np.linspace(0.0, 1.0, len(flight)))
    ankles[flight, 0, 1] = root[flight, 1] - 0.55 + 0.20 * np.sin(np.linspace(0.0, 3.0 * np.pi, len(flight)))
    ankles[flight, 1, 1] = root[flight, 1] - 0.50 + 0.20 * np.cos(np.linspace(0.0, 3.0 * np.pi, len(flight)))
    root[55:, 1] = 1.65
    # On the bank: left foot rests frames 55..63, right foot rests 70..77, both at y = 0.65.
    ankles[55:, :, 1] = 0.65
    ankles[55:63, 0, 0] = -0.25
    ankles[55:63, 0, 2] = 0.0
    ankles[63:70, 0, 0] = np.linspace(-0.25, -0.10, 7)
    ankles[70:, 0, 0] = -0.10
    ankles[:55, 1, 0] = -0.10
    ankles[55:70, 1, 0] = np.linspace(0.10, 0.35, 15)  # right foot in the air before its landing
    ankles[55:70, 1, 1] = 0.78 + 0.04 * np.sin(np.linspace(0.0, np.pi, 15))
    ankles[70:, 1, 0] = 0.25
    ankles[70:, 1, 2] = 0.0
    hands = swinging_hands(root, time)
    return make_motion(root, ankles, hands)


def test_bank_landing_with_brief_foot_contacts_detects_step():
    scene = detect_scene(bank_landing_motion())
    ids = [s.id for s in scene.surfaces]
    assert "step_1" in ids, ids
    step = scene.surface("step_1")
    top = step.center[1] + step.size[1] / 2.0
    assert top == pytest.approx(0.65, abs=0.06)
    step_contacts = [c for c in scene.contacts if c.surface_id == "step_1"]
    assert {c.joint for c in step_contacts} == {"LeftFoot", "RightFoot"}
    assert not any(s.kind == "wall" for s in scene.surfaces)

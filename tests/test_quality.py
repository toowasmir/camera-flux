import json

import numpy as np
import pytest

from camera_flux import quality
from camera_flux.export import write_bvh
from camera_flux.types import Motion, Scene, SceneContact, Surface, joint_positions

NAMES = ["Hips", "Head", "LeftLeg", "LeftFoot", "RightLeg", "RightFoot"]
PARENTS = [-1, 0, 0, 2, 0, 4]
REST = np.array([[0, 1, 0], [0, 1.6, 0], [.1, .95, 0], [.1, 0, 0], [-.1, .95, 0], [-.1, 0, 0]], float)


def motion(root: np.ndarray, rotations: np.ndarray | None = None) -> Motion:
    identity = np.tile(np.eye(3), (len(NAMES), 1, 1))
    if rotations is None:
        rotations = np.tile(identity, (len(root), 1, 1, 1))
    return Motion(30.0, np.array(NAMES), np.array(PARENTS), REST, identity, rotations, root)


def still(frames: int = 120) -> np.ndarray:
    return np.tile(REST[0], (frames, 1))


def test_a_still_actor_on_the_floor_is_clean():
    assert quality.measure(motion(still())).total == pytest.approx(100)


def test_floating_and_sinking():
    up, down = still(), still()
    up[:, 1] += 0.35
    down[:, 1] -= 0.1
    floating = quality.measure(motion(up))
    assert floating.floating_cm == pytest.approx(35) and floating.total < 50
    assert quality.measure(motion(down)).sinking_cm == pytest.approx(10)


def test_a_jump_is_not_floating():
    root = still()
    t = np.arange(21) / 30
    root[50:71, 1] += 4.0 * t * (t[-1] - t)  # 0.7 s in the air, about half a metre high
    jump = quality.measure(motion(root))
    assert jump.floating_cm == 0 and jump.total > 90


def test_sliding_feet():
    root = still()
    root[:, 0] = np.arange(len(root)) / 30  # 1 m/s without a step
    slide = quality.measure(motion(root))
    assert slide.slide_cm_s == pytest.approx(100) and slide.total <= 80


def test_pops_and_jitter_only_count_in_their_span():
    rng = np.random.default_rng(0)
    root = still()
    root[60:, 1] += rng.normal(scale=0.01, size=60).clip(0)
    rotations = np.tile(np.eye(3), (120, len(NAMES), 1, 1))
    angle = np.radians(20)
    rotations[80:120:3, 2] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    shaky = motion(root, rotations)
    first, second = quality.measure(shaky, (0, 50)), quality.measure(shaky, (60, 120))
    assert first.total == pytest.approx(100)
    assert second.pop_deg_s2 > 5000 and second.jerk_m_s3 > 500 and second.total < 80


def test_very_short_motion():
    assert quality.measure(motion(still(1))).total == pytest.approx(100)


def step_scene(start: int, end: int, top: float = 0.8, contacts: bool = True) -> Scene:
    floor = Surface("floor", "floor", np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([4.0, 0.05, 4.0]),
                    np.eye(3))
    step = Surface("step_1", "step", np.array([0.0, top - 0.15, 0.0]), np.array([0.0, 1.0, 0.0]),
                   np.array([1.0, 0.3, 1.0]), np.eye(3))
    spans = [] if not contacts else [
        SceneContact("LeftFoot", start, end, "step_1", np.array([0.1, top, 0.0]), np.array([0.0, 1.0, 0.0])),
        SceneContact("RightFoot", start, end, "step_1", np.array([-0.1, top, 0.0]), np.array([0.0, 1.0, 0.0])),
    ]
    return Scene([floor, step], spans)


def test_scene_none_and_span_are_unchanged():
    m = motion(still())
    plain = quality.measure(m)
    assert quality.measure(m, scene=None) == plain
    assert quality.measure(m, (10, 80), scene=None) == quality.measure(m, (10, 80))
    empty = Scene([], [])
    assert quality.measure(m, scene=empty) == plain


def test_standing_on_a_step_is_not_floating():
    root = still()  # 120 frames = 4 s
    root[:, 1] += 0.8
    m = motion(root)
    scene = step_scene(0, 45)  # 1.5 s on the step, then the motion ends above it
    on_step = quality.measure(m, (0, 45), scene=scene)
    plain = quality.measure(m, (0, 45))
    assert plain.floating_cm == pytest.approx(80, abs=1)
    assert on_step.floating_cm < 1
    assert on_step.sinking_cm == pytest.approx(0)
    assert on_step.total > plain.total
    assert on_step.total > 95


def test_mid_air_above_a_step_is_still_floating():
    root = still()
    root[:, 1] += 0.8 + 0.15  # 15 cm above the step top
    m = motion(root)
    scene = step_scene(0, 120)
    air = quality.measure(m, scene=scene)
    assert air.floating_cm == pytest.approx(15, abs=1)
    assert air.total < 80
    # without an active contact the same height is 95 cm above the floor
    no_contact = quality.measure(m, scene=step_scene(0, 120, contacts=False))
    assert no_contact.floating_cm == pytest.approx(95, abs=1)
    assert no_contact.total < air.total


def test_scene_does_not_hide_sinking_under_the_floor():
    root = still()
    root[:, 1] -= 0.1
    m = motion(root)
    q = quality.measure(m, (0, 45), scene=step_scene(0, 45))
    assert q.sinking_cm == pytest.approx(10, abs=0.5)
    assert q.floating_cm < 1


def test_command_reads_our_bvh(tmp_path, capsys):
    rng = np.random.default_rng(1)
    angles = rng.uniform(-0.5, 0.5, (10, len(NAMES)))
    rotations = np.tile(np.eye(3), (10, len(NAMES), 1, 1))
    rotations[..., 0, 0] = rotations[..., 1, 1] = np.cos(angles)
    rotations[..., 1, 0] = np.sin(angles)
    rotations[..., 0, 1] = -np.sin(angles)
    original = motion(still(10), rotations)
    write_bvh(original, tmp_path / "motion.bvh")
    read = quality.read_bvh(tmp_path / "motion.bvh")
    assert list(read.joint_names) == NAMES and read.fps == pytest.approx(30)
    np.testing.assert_allclose(joint_positions(read), joint_positions(original), atol=1e-5)
    assert quality.main([str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["total"] <= 100
    (tmp_path / "bad.bvh").write_text("not a BVH")
    assert quality.main([str(tmp_path / "bad.bvh")]) == 1
    assert "Cannot read" in capsys.readouterr().err

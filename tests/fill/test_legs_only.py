"""Where the upper body was seen, only the legs are taken from a variant."""

import numpy as np
import pytest

import camera_flux.fill as fill
from camera_flux.fill import fill_hidden
from camera_flux.types import Motion, joint_positions
from tests.fill.test_fill import NAMES, PARENTS, REST

LEGS = [n for n in NAMES if n.endswith(("Leg", "Shin", "Foot"))]
UPPER = [n for n in NAMES if n not in LEGS]
FEET = [NAMES.index("LeftFoot"), NAMES.index("RightFoot")]


def crouched(frames: int, degrees: float, x: float = 0.0, fps: float = 30.0) -> Motion:
    """Ankles under the hips, on the floor; the knees point forwards."""
    a = np.radians(degrees)
    c = np.arcsin(0.45 * np.sin(a) / 0.5)  # the shin leans back as far as the thigh reaches forward

    def rx(angle):
        return np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])

    rotations = np.tile(np.eye(3), (frames, len(NAMES), 1, 1))
    for side in ("Left", "Right"):
        for part, angle in (("Leg", -a), ("Shin", a + c), ("Foot", -c)):
            rotations[:, NAMES.index(side + part)] = rx(angle)
    root = np.tile(REST[0], (frames, 1))
    root[:, 0] += x
    root[:, 1] -= 0.95 - 0.45 * np.cos(a) - 0.5 * np.cos(c)
    return Motion(fps, np.array(NAMES), np.array(PARENTS), REST, np.tile(np.eye(3), (len(NAMES), 1, 1)),
                  rotations, root)


class Standing:
    """Every variant stands up (16 cm higher) and ``aside`` metres to the side."""

    def __init__(self, aside: float = 0.0):
        self.aside = aside

    def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants):
        tall = crouched(len(root), 0, self.aside)
        return np.repeat(tall.rotations[None], variants, 0), np.repeat(tall.root_positions[None], variants, 0)

    def close(self):
        pass


def run(monkeypatch, tmp_path, conf_of, aside=0.0, degrees=35):
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: Standing(aside))
    monkeypatch.setattr(fill, "_score", lambda *args: 0.0)  # always take the variant
    motion = crouched(120, degrees)
    conf = np.ones((120, len(NAMES)))
    conf_of(conf)
    result = fill_hidden(motion, conf, tmp_path)
    assert result.spans
    return motion, result.motion


def legs_hidden(conf):
    conf[30:90, [NAMES.index(n) for n in LEGS]] = 0.1


def all_hidden(conf):
    conf[30:90] = 0.1


@pytest.mark.parametrize("aside", [0.0, 0.3])
def test_a_seen_upper_body_stays_and_the_feet_stay_planted(monkeypatch, tmp_path, aside):
    motion, out = run(monkeypatch, tmp_path, legs_hidden, aside)
    before, after = joint_positions(motion), joint_positions(out)
    upper = [NAMES.index(n) for n in UPPER]
    assert np.linalg.norm(after[:, upper] - before[:, upper], axis=2).max() < 0.01
    np.testing.assert_allclose(out.root_positions, motion.root_positions, atol=1e-6)
    feet = after[30:90][:, FEET]
    assert np.abs(feet[..., 1]).max() < 0.01  # on the floor, neither lifted nor sunk
    assert np.linalg.norm(np.diff(feet, axis=0), axis=2).max() < 0.005  # no sliding
    assert np.abs(feet[..., 0] - before[30:90][:, FEET, 0]).max() < 0.02  # below the body
    knees = after[30:90][:, [NAMES.index("LeftShin"), NAMES.index("RightShin")]]
    assert (knees[..., 2] > feet[..., 2] - 1e-3).all()  # no knee turned backwards


def test_a_leg_is_never_stretched(monkeypatch, tmp_path):
    motion, out = run(monkeypatch, tmp_path, legs_hidden, aside=0.0, degrees=0)
    after = joint_positions(out)
    for side in ("Left", "Right"):
        hip, knee, foot = (after[:, NAMES.index(side + p)] for p in ("Leg", "Shin", "Foot"))
        np.testing.assert_allclose(np.linalg.norm(knee - hip, axis=1), 0.45, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(foot - knee, axis=1), 0.5, atol=1e-6)
        assert foot[:, 1].min() > -0.01


def test_an_unseen_upper_body_is_replaced_as_before(monkeypatch, tmp_path):
    motion, out = run(monkeypatch, tmp_path, all_hidden)
    assert out.root_positions[60, 1] == pytest.approx(1.0)
    assert joint_positions(out)[60, NAMES.index("Head"), 1] == pytest.approx(1.6)


def test_nothing_pops_where_the_upper_body_gets_lost(monkeypatch, tmp_path):
    def partly(conf):
        legs_hidden(conf)
        conf[55:90] = 0.1

    motion, out = run(monkeypatch, tmp_path, partly)
    np.testing.assert_array_equal(out.root_positions[30:54], motion.root_positions[30:54])
    assert out.root_positions[75, 1] == pytest.approx(1.0)
    assert np.linalg.norm(np.diff(joint_positions(out)[30:89], axis=0), axis=2).max() < 0.05


def test_a_planted_foot_does_not_drift_with_the_hips(monkeypatch, tmp_path):
    motion = crouched(120, 35)
    motion.root_positions[:, 0] += 0.1 * np.clip((np.arange(120) - 45) / 30, 0, 1)  # the hips sway 10 cm
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: Standing())
    monkeypatch.setattr(fill, "_score", lambda *args: 0.0)
    conf = np.ones((120, len(NAMES)))
    legs_hidden(conf)
    out = fill_hidden(motion, conf, tmp_path).motion
    feet = joint_positions(out)[40:80][:, FEET]
    assert np.linalg.norm(np.diff(feet, axis=0), axis=2).max() < 0.001


class Echo:
    """Every variant is what ``change`` makes of the input."""

    def __init__(self, change=lambda rotations, root: None):
        self.change = change

    def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants):
        rotations, root = rotations.copy(), root.copy()
        self.change(rotations, root)
        return np.repeat(rotations[None], variants, 0), np.repeat(root[None], variants, 0)

    def close(self):
        pass


def test_straight_legs_and_an_identical_variant_give_the_input_back(monkeypatch, tmp_path):
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: Echo())
    monkeypatch.setattr(fill, "_score", lambda *args: 0.0)
    motion = crouched(120, 0)
    conf = np.ones((120, len(NAMES)))
    legs_hidden(conf)
    result = fill_hidden(motion, conf, tmp_path)
    assert result.spans == [(30, 90)]
    np.testing.assert_allclose(joint_positions(result.motion), joint_positions(motion), atol=2e-3)
    np.testing.assert_allclose(result.motion.rotations, motion.rotations, atol=0.01)


def with_arms() -> Motion:
    """A standing figure with whole arms, which hang a little bent."""
    names, parents, rest = ["Hips", "Head"], [-1, 0], [[0, 1.0, 0], [0, 1.6, 0]]
    for side, x in (("Left", 1), ("Right", -1)):
        for part, parent, at in (("Shoulder", "Hips", [0.05, 1.45, 0]), ("Arm", "Shoulder", [0.2, 1.45, 0]),
                                 ("ForeArm", "Arm", [0.22, 1.17, -0.03]), ("Hand", "ForeArm", [0.22, 0.9, 0])):
            parents.append(names.index(parent if parent == "Hips" else side + parent))
            names.append(side + part)
            rest.append([x * at[0], at[1], at[2]])
        for part, parent, at in (("Leg", "Hips", [0.1, 0.95, 0]), ("Shin", "Leg", [0.1, 0.5, 0]),
                                 ("Foot", "Shin", [0.1, 0.0, 0])):
            parents.append(names.index(parent if parent == "Hips" else side + parent))
            names.append(side + part)
            rest.append([x * at[0], at[1], at[2]])
    rest = np.array(rest, float)
    identity = np.eye(3)
    return Motion(30.0, np.array(names), np.array(parents), rest, np.tile(identity, (len(names), 1, 1)),
                  np.tile(identity, (120, len(names), 1, 1)), np.tile(rest[0], (120, 1)))


def test_a_hidden_hand_reaches_its_contact_under_a_seen_upper_body(monkeypatch, tmp_path):
    motion = with_arms()
    names = list(motion.joint_names)

    def change(rotations, root):
        root[:, 1] += 0.1  # the variant's body is elsewhere: its arm alone misses on the input's
        rotations[:, names.index("LeftArm")] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]

    monkeypatch.setattr(fill._model, "load", lambda weights_dir: Echo(change))
    monkeypatch.setattr(fill, "_score", lambda *args: 0.0)
    conf = np.ones((120, len(names)))
    conf[30:90, [i for i, n in enumerate(names) if n.endswith(("Leg", "Shin", "Foot"))]] = 0.1
    conf[30:90, names.index("LeftHand")] = 0.1
    goal = np.array([0.25, 1.15, 0.3])
    out = fill_hidden(motion, conf, tmp_path, contacts=[fill.Contact("LeftHand", 50, 70, goal)]).motion
    before, after = joint_positions(motion), joint_positions(out)
    hand = names.index("LeftHand")
    np.testing.assert_allclose(after[50:70, hand], np.tile(goal, (20, 1)), atol=5e-3)
    for joint in (hand, names.index("LeftForeArm")):
        assert np.linalg.norm(np.diff(after[:, joint], axis=0), axis=1).max() < 0.1  # no pop
    for a, b in (("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand")):
        length = np.linalg.norm(after[:, names.index(a)] - after[:, names.index(b)], axis=1)
        np.testing.assert_allclose(length, np.linalg.norm(before[0, names.index(a)] - before[0, names.index(b)]))
    untouched = [names.index(n) for n in ("Head", "RightArm", "RightForeArm", "RightHand")]
    np.testing.assert_allclose(after[:, untouched], before[:, untouched], atol=1e-6)
    np.testing.assert_allclose(after[:40, hand], before[:40, hand], atol=1e-6)

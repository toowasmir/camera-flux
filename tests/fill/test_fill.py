"""The filler around the model. The model is faked."""

import numpy as np
import pytest

import camera_flux.fill as fill
from camera_flux.fill import Contact, fill_hidden, hidden_spans
from camera_flux.types import CameraFluxError, Motion, joint_positions

NAMES = ["Hips", "Head", "LeftForeArm", "LeftHand", "LeftHandIndex1", "RightForeArm", "RightHand",
         "LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"]
PARENTS = [-1, 0, 0, 2, 3, 0, 5, 0, 7, 8, 0, 10, 11]
REST = np.array([[0, 1, 0], [0, 1.6, 0], [.4, 1.4, 0], [.6, 1.4, 0], [.7, 1.4, 0], [-.4, 1.4, 0], [-.6, 1.4, 0],
                 [.1, .95, 0], [.1, .5, 0], [.1, .05, 0], [-.1, .95, 0], [-.1, .5, 0], [-.1, 0, 0]], float)
REST[9, 1] = 0.0


def standing(frames: int, fps: float = 30.0, floating: slice = slice(0, 0)) -> Motion:
    identity = np.eye(3)
    root = np.tile(REST[0], (frames, 1))
    root[floating, 1] += 0.3
    return Motion(fps, np.array(NAMES), np.array(PARENTS), REST, np.tile(identity, (len(NAMES), 1, 1)),
                  np.tile(identity, (frames, len(NAMES), 1, 1)), root)


def confidence(motion: Motion, *spans, whole: bool = False) -> np.ndarray:
    """Legs unseen in the spans; with ``whole`` the upper body too."""
    out = np.ones(motion.rotations.shape[:2])
    for start, end in spans:
        out[start:end, 0 if whole else 7:] = 0.1
    return out


class FakeModel:
    """Every variant puts the actor on the floor; variant k turns the head by k degrees more."""

    def __init__(self, height: float = 1.0):
        self.calls, self.height, self.closed = [], height, False

    def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants):
        self.calls.append(dict(frames=len(root), keyframes=keyframes, effectors=effectors, seed=seed))
        new_root = np.repeat(root[None], variants, 0).copy()
        new_root[..., 1] = self.height
        new_rotations = np.repeat(rotations[None], variants, 0).copy()
        angle = np.radians(5)
        new_rotations[:, :, 8] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
        return new_rotations, new_root

    def close(self):
        self.closed = True


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: fake)
    return fake


@pytest.fixture
def no_model(monkeypatch):
    def load(weights_dir):
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(fill._model, "load", load)


def test_nothing_hidden_returns_the_input(no_model, tmp_path):
    motion = standing(90)
    for conf in (None, confidence(motion), confidence(motion, (10, 17)), confidence(motion, (0, 90))):
        result = fill_hidden(motion, conf, tmp_path)
        assert result.motion is motion and result.spans == []


def test_spans_have_hysteresis_and_a_minimum_length():
    motion = standing(100)
    conf = confidence(motion, (10, 40), (60, 65))
    conf[40:50, 7:] = 0.65  # not surely seen again: still the same span
    conf[80:95, 7:] = 0.65  # never really lost
    assert hidden_spans(conf, NAMES, 30) == [(10, 50)]


@pytest.mark.parametrize("fps", [25.0, 30.0, 60.0])
def test_fills_spans_at_start_middle_and_end_and_keeps_seen_frames(model, tmp_path, fps):
    frames = int(12 * fps)
    spans = [(0, int(2 * fps)), (int(5 * fps), int(7 * fps)), (int(10 * fps), frames)]
    motion = standing(frames, fps)
    for start, end in spans:
        motion.root_positions[start:end, 1] += 0.3
    result = fill_hidden(motion, confidence(motion, *spans, whole=True), tmp_path, seed=3)
    assert result.spans == spans and model.closed
    assert result.motion.rotations.shape == motion.rotations.shape and result.motion.fps == fps
    seen = confidence(motion, *spans, whole=True)[:, 9] > 0.5
    np.testing.assert_array_equal(result.motion.rotations[seen], motion.rotations[seen])
    np.testing.assert_array_equal(result.motion.root_positions[seen], motion.root_positions[seen])
    for start, end in spans:
        assert result.motion.root_positions[(start + end) // 2, 1] == pytest.approx(1.0)
    assert all(call["frames"] <= 300 for call in model.calls)


@pytest.mark.parametrize("fps", [12.0, 23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0, 120.0])
def test_model_frames_of_a_span_are_exactly_those_that_touch_it(fps):
    frames = 301
    count = round(frames / fps * 30)
    position = np.minimum(np.arange(count) * fps / 30, frames - 1)
    for start, end in [(0, 37), (1, 38), (7, 50), (25, 100), (50, 125), (100, frames - 1), (200, frames)]:
        touches = (position > start - 1 + 1e-6) & (position < end - 1e-6)
        first, last = fill._model_range(start, end, fps, count)
        np.testing.assert_array_equal(np.flatnonzero(touches), np.arange(first, last), err_msg=f"{start} {end}")


def test_blend_stays_inside_the_hidden_side():
    weight = fill._blend_weight((10, 40), 100, 30)
    assert 0 < weight[0] < 0.1 and weight[15] == 1 and weight[-1] == pytest.approx(weight[0])
    assert fill._blend_weight((0, 30), 100, 30)[0] == 1  # nothing seen before the clip


def test_keyframes_are_seen_frames_and_hands_are_held_in_hidden_ones(model, tmp_path):
    motion = standing(90, floating=slice(20, 70))
    fill_hidden(motion, confidence(motion, (20, 70)), tmp_path)
    call = model.calls[0]
    assert {19, 70} <= set(call["keyframes"]) and not set(call["keyframes"]) & set(range(20, 70))
    assert list(call["effectors"]) == list(range(20, 70, 8))
    assert all(list(v) == ["LeftHand", "RightHand"] for v in call["effectors"].values())


def test_hands_that_were_not_seen_are_not_held(model, tmp_path):
    motion = standing(90, floating=slice(20, 70))
    conf = confidence(motion, (20, 70))
    conf[20:70, NAMES.index("RightHand")] = 0.1  # one hand: only the other is held
    conf[44:70, NAMES.index("LeftHand")] = 0.1  # then the whole actor is behind a wall
    fill_hidden(motion, conf, tmp_path, contacts=[Contact("RightFoot", 60, 68, np.array([0.0, 0.0, 0.0]))])
    effectors = model.calls[0]["effectors"]
    assert {f: sorted(v) for f, v in effectors.items()} == {
        20: ["LeftHand"], 28: ["LeftHand"], 36: ["LeftHand"], 60: ["RightFoot"], 64: ["RightFoot"], 67: ["RightFoot"]}


@pytest.mark.parametrize("fps", [24.0, 25.0, 50.0])
def test_hands_unseen_for_exactly_the_span_are_never_held(model, tmp_path, fps):
    for start in range(int(fps), int(fps) + 10):
        motion = standing(int(5 * fps), fps)
        end = start + int(2 * fps)
        motion.root_positions[start:end, 1] += 0.3
        conf = confidence(motion, (start, end))
        conf[start:end, :] = 0.1
        model.calls.clear()
        fill_hidden(motion, conf, tmp_path)
        assert model.calls[0]["effectors"] == {}, start


def test_contact_pins_a_joint_in_hidden_frames(model, tmp_path):
    motion = standing(90, floating=slice(20, 70))
    target = np.array([0.5, 1.2, 0.3])
    fill_hidden(motion, confidence(motion, (20, 70)), tmp_path,
                contacts=[Contact("LeftFoot", 0, 40, target), Contact("RightFoot", 30, 50, None)])
    effectors = model.calls[0]["effectors"]
    left = [f for f, v in effectors.items() if "LeftFoot" in v]
    assert min(left) >= 20 and max(left) == 39
    np.testing.assert_array_equal(effectors[39]["LeftFoot"], target)
    np.testing.assert_allclose(effectors[30]["RightFoot"], joint_positions(motion)[30, 12])


def test_keeps_the_input_when_every_variant_is_far_worse(monkeypatch, tmp_path):
    fake = FakeModel(height=1.5)
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: fake)
    motion = standing(90)
    result = fill_hidden(motion, confidence(motion, (20, 70), whole=True), tmp_path)
    assert result.motion is motion and result.spans == [] and fake.closed


@pytest.mark.parametrize("below, taken", [(2.0, True), (5.0, True), (8.0, False)])
def test_a_variant_a_little_below_the_input_still_replaces_the_guess(model, monkeypatch, tmp_path, below, taken):
    motion = standing(90)
    monkeypatch.setattr(fill, "_score", lambda candidate, *rest: 80.0 if candidate is motion else 80.0 - below)
    result = fill_hidden(motion, confidence(motion, (20, 70)), tmp_path)
    assert (result.spans == [(20, 70)]) is taken and (result.motion is not motion) is taken


def test_a_variant_that_misses_a_contact_still_loses(model, tmp_path):
    motion = standing(90)  # the input's foot is on the contact; every variant lifts it
    model.height = 1.3
    contact = Contact("LeftFoot", 30, 60, joint_positions(motion)[30, NAMES.index("LeftFoot")])
    result = fill_hidden(motion, confidence(motion, (20, 70)), tmp_path, contacts=[contact])
    assert result.motion is motion and result.spans == []


def test_long_clip_is_filled_in_windows(model, tmp_path):
    spans = [(100, 190), (900, 990), (1100, 1500)]  # the last one is too long to invent
    motion = standing(1600)
    for start, end in spans:
        motion.root_positions[start:end, 1] += 0.3
    result = fill_hidden(motion, confidence(motion, *spans, whole=True), tmp_path, seed=5)
    assert result.spans == spans[:2]
    assert [c["frames"] for c in model.calls] == [300, 300]
    assert [c["seed"] for c in model.calls] == [5, 6]


def test_missing_weights_say_what_to_do(tmp_path):
    motion = standing(90)
    with pytest.raises(CameraFluxError, match="Download"):
        fill_hidden(motion, confidence(motion, (20, 70)), tmp_path)

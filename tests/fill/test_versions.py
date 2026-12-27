"""make_versions: several versions of each span. The model is faked."""

from dataclasses import replace

import numpy as np
import pytest

import camera_flux.fill as fill
from camera_flux.fill import Contact, fill_hidden, make_versions
from camera_flux.types import CameraFluxError, joint_positions
from tests.fill.test_fill import NAMES, confidence, standing


class Varied:
    """Variant k stands ``heights[k]`` metres high."""

    def __init__(self, heights=(1.0, 1.01, 1.2, 1.4, 1.6, 1.61, 1.8, 2.0)):
        self.heights, self.calls, self.closed = heights, [], False

    def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants):
        self.calls.append(dict(hidden=hidden.copy(), keyframes=keyframes, effectors=effectors, seed=seed))
        new_root = np.repeat(root[None], variants, 0).copy()
        for k in range(variants):
            new_root[k, :, 1] = self.heights[k % len(self.heights)]
        return np.repeat(rotations[None], variants, 0).copy(), new_root

    def close(self):
        self.closed = True


@pytest.fixture
def model(monkeypatch):
    fake = Varied()
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: fake)
    return fake


@pytest.fixture
def by_height(monkeypatch):
    """The nearer 1 m, the better. The input (30 cm too high) scores like that too."""
    monkeypatch.setattr(fill, "_score", lambda candidate, original, span, *rest:
                        100 - 10 * abs(candidate.root_positions[sum(span) // 2, 1] - 1.0))


def lifted():
    motion = standing(120, floating=slice(30, 90))
    return motion, confidence(motion, (30, 90), whole=True)


def test_read_motion_first_then_the_best_versions_that_differ(model, by_height, tmp_path):
    motion, conf = lifted()
    [span] = make_versions(motion, conf, tmp_path, seed=7)
    assert (span.start, span.end, span.chosen) == (30, 90, 1) and model.closed
    read, *made = span.versions
    assert read.kind == "read" and [v.kind for v in made] == ["ai"] * 4
    np.testing.assert_array_equal(read.rotations, motion.rotations[30:90])
    np.testing.assert_array_equal(read.root_positions, motion.root_positions[30:90])
    assert read.score == pytest.approx(97)
    # 1.01 and 1.61 m are too like 1.0 and 1.6 m
    assert [round(float(v.root_positions[30, 1]), 2) for v in made] == [1.0, 1.2, 1.4, 1.6]
    assert [v.score for v in made] == sorted((v.score for v in made), reverse=True)
    assert {v.seed for v in made} == {7}
    # already blended: the border lies between the input and the model
    assert 1.0 < made[0].root_positions[0, 1] < 1.3


def test_fewer_than_keep_is_fine(model, tmp_path):
    model.heights = (1.0,)
    motion, conf = lifted()
    [span] = make_versions(motion, conf, tmp_path)
    assert len(span.versions) == 2
    assert len(make_versions(motion, conf, tmp_path, keep=1)[0].versions) == 2


def test_fill_hidden_applies_the_chosen_versions(model, tmp_path):
    motion, conf = lifted()
    [span] = make_versions(motion, conf, tmp_path)
    result = fill_hidden(motion, conf, tmp_path)
    np.testing.assert_array_equal(result.motion.root_positions[30:90], span.versions[span.chosen].root_positions)
    np.testing.assert_array_equal(result.motion.rotations[30:90], span.versions[span.chosen].rotations)


def test_a_far_worse_model_leaves_the_read_motion_chosen(model, monkeypatch, tmp_path):
    motion, conf = lifted()
    monkeypatch.setattr(fill, "_score", lambda candidate, *rest: 90.0 if candidate is motion else 10.0)
    [span] = make_versions(motion, conf, tmp_path)
    assert span.chosen == 0 and len(span.versions) > 1


def test_nothing_hidden_gives_no_versions(monkeypatch, tmp_path):
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: pytest.fail("loaded"))
    motion = standing(90)
    assert make_versions(motion, confidence(motion), tmp_path) == []
    assert make_versions(motion, None, tmp_path) == []
    assert make_versions(motion, confidence(motion), tmp_path, spans=[]) == []


@pytest.mark.parametrize("span", [(40, 70), (0, 30), (90, 120)])
def test_given_spans_are_made_again_although_seen(model, tmp_path, span):
    motion = standing(120, floating=slice(0, 120))
    [out] = make_versions(motion, confidence(motion), tmp_path, spans=[span], whole_body=True)
    assert (out.start, out.end) == span
    call = model.calls[0]
    np.testing.assert_array_equal(np.flatnonzero(call["hidden"]), np.arange(*span))
    assert not set(call["keyframes"]) & set(range(*span))
    assert call["effectors"] == {}  # the whole body: no hand holds on to what was read
    assert out.versions[out.chosen].root_positions[15, 1] == pytest.approx(1.0)


def test_legs_only_keeps_the_seen_upper_body(model, tmp_path):
    motion = standing(120, floating=slice(0, 120))
    head = NAMES.index("Head")
    for conf in (confidence(motion), None):
        [out] = make_versions(motion, conf, tmp_path, spans=[(40, 80)])
        for version in out.versions:
            np.testing.assert_allclose(version.root_positions, motion.root_positions[40:80])
            np.testing.assert_allclose(version.rotations[:, head], motion.rotations[40:80, head])


def test_contacts_are_used_in_a_given_span(model, tmp_path):
    motion = standing(120)
    make_versions(motion, confidence(motion), tmp_path, spans=[(40, 80)], whole_body=True,
                  contacts=[Contact("LeftFoot", 50, 60, None)])
    frames = [f for f, v in model.calls[0]["effectors"].items() if "LeftFoot" in v]
    assert frames and set(frames) <= set(range(50, 60))


@pytest.mark.parametrize("frames, fps, span, message", [
    (120, 30.0, (0, 120), "whole video"),
    (600, 30.0, (10, 280), "8 seconds"),
    (120, 30.0, (10, 15), "0.3 seconds"),
    (120, 30.0, (100, 130), "outside"),
    (120, 30.0, (-5, 30), "outside"),
    (600, 60.0, (0, 599), "8 seconds"),
])
def test_impossible_spans(monkeypatch, tmp_path, frames, fps, span, message):
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: pytest.fail("loaded"))
    motion = standing(frames, fps)
    with pytest.raises(CameraFluxError, match=message):
        make_versions(motion, confidence(motion), tmp_path, spans=[span])


@pytest.mark.parametrize("fps, span", [(24.0, (1, 193)), (30.0, (100, 340)), (60.0, (1, 481)), (12.0, (5, 101))])
def test_exactly_eight_seconds_are_possible(model, tmp_path, fps, span):
    motion = standing(int(20 * fps), fps)
    [out] = make_versions(motion, confidence(motion), tmp_path, spans=[span], whole_body=True)
    assert (out.start, out.end) == span


def test_overlapping_given_spans_become_one(model, tmp_path):
    motion = standing(200)
    out = make_versions(motion, confidence(motion), tmp_path, spans=[(80, 110), (50, 90), (150, 170)])
    assert [(s.start, s.end) for s in out] == [(50, 110), (150, 170)]


@pytest.mark.parametrize("depth", [0.01, 0.05])
@pytest.mark.parametrize("span", [(60, 120), (0, 60), (120, 180)])
def test_feet_under_the_floor_make_no_pop_at_the_borders(monkeypatch, tmp_path, depth, span):
    """The model gives the input back; only the lift of the soles to the floor changes anything."""
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: Varied(heights=(1.0 - depth,)))
    motion = standing(180)
    motion.root_positions[:, 1] -= depth
    [out] = make_versions(motion, confidence(motion), tmp_path, spans=[span])
    rotations, root = motion.rotations.copy(), motion.root_positions.copy()
    rotations[slice(*span)] = out.versions[1].rotations
    root[slice(*span)] = out.versions[1].root_positions
    positions = joint_positions(replace(motion, rotations=rotations, root_positions=root))
    # a knee moves far for a small lift of the foot: it has to come in over several frames
    assert np.linalg.norm(np.diff(positions, axis=0), axis=2).max() < (0.025 if depth == 0.01 else 0.05)
    feet = positions[:, [NAMES.index("LeftFoot"), NAMES.index("RightFoot")], 1]
    ramp = 6
    inner = slice(span[0] + (ramp if span[0] else 0), span[1] - (ramp if span[1] < 180 else 0))
    assert feet[inner].min() > -0.005  # no sole visibly through the floor, the clip's ends included
    assert feet[slice(*span)].min() > -depth - 0.005  # and nowhere deeper than the input

"""Confidence says how well a joint was seen, also where the detector gave no box."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from camera_flux.pose._detect import _stitch_lost_actor_tracks
from camera_flux.pose.pipeline import _clip_confidence

SIZE = (640, 480)


def _keypoints(lefts, conf=0.9):
    """A person 80 px wide and 200 px high whose left edge is ``lefts[t]``."""
    kp = np.zeros((len(lefts), 77, 3), dtype=np.float32)
    kp[:, :, 0] = np.linspace(0, 80, 77)[None] + np.asarray(lefts)[:, None]
    kp[:, :, 1] = np.linspace(100, 300, 77)[None]
    kp[:, :, 2] = conf
    return kp


def _confidence(kp, observed, others=None):
    n = len(kp)
    return _clip_confidence(kp, observed, np.arange(n, dtype=float), others, 77, SIZE)


def _lost(n, start, end):
    observed = np.ones(n, dtype=bool)
    observed[start:end] = False
    return observed


def test_good_keypoints_without_a_box_keep_their_confidence():
    kp = _keypoints(200 + 3 * np.arange(60))
    conf = _confidence(kp, _lost(60, 10, 40))
    assert np.allclose(conf, 0.9)
    # ... also when the actor is only ever seen after the gap.
    assert np.allclose(_confidence(kp, _lost(60, 0, 40)), 0.9)


def test_keypoints_that_jump_to_somebody_else_count_as_unseen():
    lefts = np.r_[np.full(20, 100.0), np.full(20, 450.0), np.full(20, 100.0)]
    conf = _confidence(_keypoints(lefts), _lost(60, 15, 45))
    assert np.allclose(conf[:20], 0.9) and np.allclose(conf[40:], 0.9)
    assert not conf[20:40].any()


def test_keypoints_on_a_person_who_is_not_the_actor_count_as_unseen():
    """A bystander stands exactly where the actor was lost."""
    kp = _keypoints(np.full(40, 200.0))
    stranger = np.array([[195.0, 95.0, 285.0, 305.0]])
    others = [stranger if t >= 19 else np.empty((0, 4)) for t in range(40)]
    conf = _confidence(kp, _lost(40, 20, 40), others)
    assert np.allclose(conf[:20], 0.9)
    assert not conf[20:].any()


def test_poor_keypoints_stay_poor():
    conf = _confidence(_keypoints(np.full(30, 200.0), conf=0.2), _lost(30, 10, 20))
    assert np.allclose(conf[:10], 0.2) and not conf[10:20].any()


def _stitch(n, primary, tracks):
    """``tracks`` maps ID -> {frame: box}."""
    per_sample = [[] for _ in range(n)]
    for tid, obs in tracks.items():
        for t, box in obs.items():
            per_sample[t].append((np.array(box, np.float32), tid, 0.9))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        accepted, _ = _stitch_lost_actor_tracks(
            per_sample, list(range(n)), primary_id=primary, fps=30.0
        )
    return accepted, [str(w.message) for w in caught]


def test_second_track_that_hands_over_in_one_frame_is_joined():
    """Boxes of the re-encoded fence clip: the new track starts on the last frame of the old."""
    early = {1: [135, 133, 321, 286], 2: [127, 142, 325, 470]}
    second = {3: [128, 142, 324, 470], 4: [136, 134, 326, 286]}
    walk = np.linspace([136, 133, 327, 287], [158, 131, 345, 285], 13)
    jumping = np.linspace([141, 131, 365, 350], [293, 145, 466, 481], 22)
    middle = {5 + i: box for i, box in enumerate(walk)}
    middle |= {18 + i: box for i, box in enumerate(jumping)}
    middle |= {40: [293, 135, 454, 351], 41: [257, 102, 469, 434]}
    after = {41: [275, 87, 417, 282]}
    after |= {42 + i: [278 - i, 57, 502 + i, 280] for i in range(48)}

    accepted, warned = _stitch(90, 3, {0: early, 1: second, 2: middle, 3: after})

    assert all(t in accepted for t in range(1, 90))
    # The first frames were joined across a long absence before the gap was filled; boxes
    # alone cannot tell this from a stranger, so the user is asked to look.
    assert warned == [
        "Another person may have been taken for the actor. Check the result from 0.0 s to 1.4 s."
    ]


def test_bystander_standing_where_the_actor_was_lost_is_not_joined():
    box = [200, 100, 300, 300]
    actor = {t: box for t in range(30)}
    actor_back = {t: [600, 100, 700, 300] for t in range(90, 120)}
    stranger = {t: box for t in range(29, 120)}
    accepted, _ = _stitch(120, 1, {1: actor, 2: stranger, 3: actor_back})
    assert not set(range(30, 90)) & set(accepted)


@pytest.mark.parametrize("shared", [1, 2, 8])
def test_stranger_adopted_over_an_unverified_join_is_said(shared):
    """The actor is lost at frame 29 for good; a bystander crosses there, walks off and is renamed."""

    def walking(t):
        x = 200 + 3 * max(0, t - 28)
        return [x, 100, x + 100, 300]

    actor = {t: [200, 100, 300, 300] for t in range(29)}
    stranger = {t: walking(t) for t in range(29 - shared, 60)}
    renamed = {t: walking(t) for t in range(60, 120)}
    _, warned = _stitch(120, 1, {1: actor, 2: stranger, 3: renamed})
    assert (
        "Another person may have been taken for the actor. Check the result from 1.0 s to 4.0 s."
        in warned
    )

"""The 2D keypoints kept with a result, on the clip's timeline."""

from __future__ import annotations

import numpy as np

from camera_flux.pose.pipeline import _clip_confidence, _clip_keypoints

SIZE = (640, 480)


def _keypoints(lefts, conf=0.9):
    kp = np.zeros((len(lefts), 77, 3), dtype=np.float32)
    kp[:, :, 0] = np.linspace(0, 80, 77)[None] + np.asarray(lefts)[:, None]
    kp[:, :, 1] = np.linspace(100, 300, 77)[None]
    kp[:, :, 2] = conf
    return kp


def test_confidence_is_the_clip_confidence_and_positions_are_linear():
    kp = _keypoints(200 + 4 * np.arange(10))
    observed = np.ones(10, dtype=bool)
    sample_pos = np.arange(0, 9, 0.5)
    out = _clip_keypoints(kp, observed, sample_pos, None, 77, SIZE)
    assert out.shape == (len(sample_pos), 77, 3)
    assert np.array_equal(out[:, :, 2], _clip_confidence(kp, observed, sample_pos, None, 77, SIZE))
    assert np.allclose(out[:, 0, 0], 200 + 4 * sample_pos)
    assert np.allclose(out[:, :, 1], kp[0, :, 1])


def test_positions_are_not_mixed_with_a_frame_that_cannot_be_used():
    """Frames 4..6 are on somebody else: their positions must not leak into the neighbours."""
    lefts = np.r_[np.full(4, 100.0), np.full(3, 450.0), np.full(3, 100.0)]
    observed = np.ones(10, dtype=bool)
    observed[4:7] = False
    sample_pos = np.array([3.0, 3.5, 4.0, 5.0, 6.5, 7.0])
    out = _clip_keypoints(_keypoints(lefts), observed, sample_pos, None, 77, SIZE)
    assert np.allclose(out[[0, 1, 4, 5], 0, 0], 100.0)
    assert not out[[2, 3], :, 2].any()
    assert np.allclose(out[1, :, 2], 0.45)


def test_a_joint_outside_the_picture_does_not_pull_its_neighbour():
    kp = _keypoints(np.full(4, 200.0))
    kp[2, 5, 0] = 900.0
    out = _clip_keypoints(kp, np.ones(4, dtype=bool), np.array([1.5, 2.0]), None, 77, SIZE)
    assert np.isclose(out[0, 5, 0], kp[1, 5, 0]) and out[1, 5, 2] == 0


def test_keypoints_that_do_not_fit_the_skeleton_give_none():
    assert _clip_keypoints(np.zeros((4, 17, 3)), np.ones(4, bool), np.arange(4.0), None, 77, SIZE) is None

"""Likeness compares a motion with what the picture showed."""

from __future__ import annotations

import numpy as np
import pytest

from camera_flux.likeness import measure, project
from camera_flux.types import Evidence, Motion, joint_positions

# name, parent, T-pose position
_BODY = [("Hips", None, (0, 1.0, 0)), ("Chest", "Hips", (0, 1.3, 0)), ("Head", "Chest", (0, 1.65, 0))]
for _side, _x in (("Left", 1), ("Right", -1)):
    _BODY += [(_side + "Arm", "Chest", (.2 * _x, 1.45, 0)), (_side + "ForeArm", _side + "Arm", (.5 * _x, 1.45, 0)),
              (_side + "Hand", _side + "ForeArm", (.75 * _x, 1.45, 0)),
              (_side + "Leg", "Hips", (.1 * _x, .95, 0)), (_side + "Shin", _side + "Leg", (.1 * _x, .5, 0)),
              (_side + "Foot", _side + "Shin", (.1 * _x, .05, 0))]
    _BODY += [(f"{_side}HandIndex{i}", _side + "Hand", ((.8 + .02 * i) * _x, 1.45, 0)) for i in range(1, 16)]
NAMES = [b[0] for b in _BODY]
PARENTS = np.array([-1 if b[1] is None else NAMES.index(b[1]) for b in _BODY])
REST = np.array([b[2] for b in _BODY], float)
K = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])


def _motion(root):
    frames, joints = len(root), len(NAMES)
    return Motion(30, np.array(NAMES), PARENTS, REST, np.tile(np.eye(3), (joints, 1, 1)),
                  np.tile(np.eye(3), (frames, joints, 1, 1)), root)


def _walk(frames=270):
    root = np.tile([0.0, 1.0, 0.0], (frames, 1))
    root[:, 0] = np.linspace(-1, 1, frames)
    return root


def _evidence(motion, noise=0.0, conf=0.9):
    """What a camera 5 m in front of the actor, 1 m up, would show."""
    frames = len(motion.rotations)
    rotations = np.tile(np.diag([1.0, -1, -1]), (frames, 1, 1))
    positions = np.tile([0.0, 1.0, 5.0], (frames, 1))
    empty = np.zeros((frames, len(NAMES), 3))
    pixels = project(motion, Evidence(empty, rotations, positions), K)
    keypoints = np.full_like(empty, conf)
    keypoints[:, :, :2] = pixels + np.random.default_rng(0).normal(0, noise, pixels.shape)
    return Evidence(keypoints, rotations, positions)


def test_projection_uses_the_camera_of_each_frame():
    motion = _motion(_walk(2))
    evidence = _evidence(motion)
    hips = project(motion, evidence, K)[:, 0]
    assert np.allclose(hips, [[440, 360], [840, 360]])
    evidence.camera_positions[1, 0] = 1.0
    assert np.allclose(project(motion, evidence, K)[1, 0], [640, 360])


def test_a_perfect_fit_scores_100():
    motion = _motion(_walk())
    result = measure(motion, _evidence(motion), K)
    assert result.total == pytest.approx(100)
    assert np.allclose(result.error, 0) and result.coverage == 1.0 and result.worst == []


def test_keypoint_noise_still_scores_high():
    motion = _motion(_walk())
    assert measure(motion, _evidence(motion, noise=5.0), K).total > 85  # about 1.5 % of the height


def test_hips_and_head_lifted_by_17_cm_for_a_second_are_found():
    root = _walk()
    evidence = _evidence(_motion(root), noise=3.0)
    lifted = root.copy()
    lifted[120:150, 1] += 0.17
    good, bad = measure(_motion(root), evidence, K), measure(_motion(lifted), evidence, K)
    span = measure(_motion(lifted), evidence, K, span=(120, 150))
    assert good.total - span.total > 50
    assert good.total - bad.total > 5
    assert bad.worst == [(120, 150)] == span.worst
    assert np.isnan(span.error[:120]).all() and np.isnan(span.error[150:]).all()


def test_the_height_that_errors_are_measured_against_does_not_shrink_with_the_pose():
    motion = _motion(_walk(3))
    evidence = _evidence(motion)
    evidence.keypoints[:, :, 1] += 17.0
    error = measure(motion, evidence, K).error
    low = _motion(_walk(3))
    low.rotations[:, NAMES.index("Chest")] = np.diag([1.0, -1, -1])  # folded over
    folded = _evidence(low)
    folded.keypoints[:, :, 1] += 17.0
    assert np.allclose(measure(low, folded, K).error, error, rtol=0.05)


def test_one_wild_keypoint_hardly_counts():
    motion = _motion(_walk())
    evidence = _evidence(motion)
    evidence.keypoints[:, NAMES.index("LeftHand"), :2] += 900
    assert measure(motion, evidence, K).total > 85


def test_fingers_do_not_dominate():
    motion = _motion(_walk())
    evidence = _evidence(motion)
    fingers = [i for i, n in enumerate(NAMES) if "Index" in n]
    evidence.keypoints[:, fingers, :2] += 60
    assert measure(motion, evidence, K).total > 90


def test_unseen_joints_do_not_count_and_coverage_says_so():
    motion = _motion(_walk())
    evidence = _evidence(motion)
    legs = [i for i, n in enumerate(NAMES) if n.endswith(("Leg", "Shin", "Foot"))]
    evidence.keypoints[:, legs, :2] += 80
    evidence.keypoints[:, legs, 2] = 0.0
    evidence.keypoints[:30, :, 2] = 0.0
    result = measure(motion, evidence, K)
    assert result.total == pytest.approx(100)
    assert np.isnan(result.error[:30]).all() and np.isfinite(result.error[30:]).all()
    assert result.coverage == pytest.approx(9 / 15 * 240 / 270)


def test_nothing_seen_scores_nothing():
    motion = _motion(_walk(5))
    result = measure(motion, _evidence(motion, conf=0.0), K)
    assert result.total == 0 and result.coverage == 0 and result.worst == []


def test_a_body_behind_the_camera_fits_nothing():
    root = _walk()
    evidence = _evidence(_motion(root))
    # mirrored through the camera centre, a plain projection would look almost right
    behind = _motion(root * [-1, 1, 1] + [0, 0, 10])
    assert np.isnan(project(behind, evidence, K)).all()
    result = measure(behind, evidence, K)
    assert result.total < 10 and np.isfinite(result.error).all()

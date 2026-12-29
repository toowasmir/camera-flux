"""Clip composition and loop seam diagnostics on the CPU."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from camera_flux.motion_ops import extend_motion, guide_motion, join_motions, loop_seam_error
from camera_flux.types import CameraFluxError, Motion, joint_positions
from tests.test_edit import BODY_FEET, BODY_NAMES, _body, make_body_motion


def _assert_valid(motion: Motion):
    assert np.isfinite(motion.rotations).all()
    assert np.isfinite(motion.root_positions).all()
    np.testing.assert_allclose(motion.rotations @ np.swapaxes(motion.rotations, -1, -2), np.broadcast_to(np.eye(3), motion.rotations.shape), atol=1e-6)


def _heading(rotation: np.ndarray) -> np.ndarray:
    forward = rotation @ np.array([0.0, 0.0, 1.0])
    xz = forward[[0, 2]]
    return xz / max(float(np.linalg.norm(xz)), 1e-12)


def _mini_motion(rotations, root, names=("Hips", "Head"), parents=(-1, 0)):
    names = np.array(names)
    rest = np.zeros((len(names), 3), float)
    rest[1] = [0.0, 1.0, 0.0]
    return Motion(25.0, names, np.array(parents), rest, np.tile(np.eye(3), (len(names), 1, 1)),
                  np.asarray(rotations, float), np.asarray(root, float))


def test_loop_seam_error_metrics():
    frames = 2
    rotations = np.tile(np.eye(3), (frames, 2, 1, 1))
    rotations[1, 0] = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()
    root = np.zeros((frames, 3))
    root[1] = [0.1, 0.05, 0.2]
    motion = _mini_motion(rotations, root)
    error = loop_seam_error(motion)
    assert set(error) == {
        "joint_gap_mean_cm",
        "joint_gap_max_cm",
        "root_y_gap_cm",
        "root_xz_gap_cm",
        "rot_gap_max_deg",
    }
    assert error["root_y_gap_cm"] == pytest.approx(5.0)
    assert error["root_xz_gap_cm"] == pytest.approx(np.hypot(0.1, 0.2) * 100.0)
    assert error["rot_gap_max_deg"] == pytest.approx(90.0, abs=1e-6)
    assert error["joint_gap_max_cm"] >= 0.0
    ones = _mini_motion(np.tile(np.eye(3), (1, 2, 1, 1)), np.zeros((1, 3)))
    assert all(value == 0.0 for value in loop_seam_error(ones).values())


def test_extend_after_only_is_smooth_and_keeps_original():
    motion = make_body_motion(frames=30, travel=(1.5, 0.3), amplitude=0.0)
    out = extend_motion(motion, after_s=1.0)
    assert len(out.rotations) == 30 + 25
    assert out.fps == motion.fps
    np.testing.assert_array_equal(out.rotations[:30], motion.rotations)
    np.testing.assert_array_equal(out.root_positions[:30], motion.root_positions)
    _assert_valid(out)
    assert joint_positions(out)[:, BODY_FEET, 1].min() >= -1e-6
    # continues in the walking direction and slows smoothly to rest
    assert out.root_positions[30:, 0].min() > motion.root_positions[-1, 0]
    original_step = motion.root_positions[-1, 0] - motion.root_positions[-2, 0]
    join_step = out.root_positions[30, 0] - out.root_positions[29, 0]
    assert 0.0 < join_step <= original_step * 1.01
    steps = np.diff(out.root_positions[29:, 0])
    assert steps.min() >= -1e-9
    assert steps[-1] == pytest.approx(0.0, abs=1e-9)
    assert steps[0] > steps[len(steps) // 2] > steps[-1]
    gap = np.linalg.norm(
        joint_positions(out)[30] - joint_positions(out)[29], axis=1
    ).max()
    original_gap = np.linalg.norm(np.diff(joint_positions(motion), axis=0), axis=2).max()
    assert gap <= original_gap * 1.05


def test_extend_before_only_and_both_sides():
    motion = make_body_motion(frames=30, travel=(1.5, 0.0), amplitude=0.0)
    before = extend_motion(motion, before_s=1.0)
    assert len(before.rotations) == 25 + 30
    np.testing.assert_array_equal(before.rotations[25:], motion.rotations)
    np.testing.assert_array_equal(before.root_positions[25:], motion.root_positions)
    _assert_valid(before)
    assert before.root_positions[:25, 0].max() < motion.root_positions[0, 0]
    # prefix moves forward into frame 0 without a jump
    steps = np.diff(before.root_positions[:26, 0])
    assert steps.min() >= -1e-9
    assert steps[-1] <= (motion.root_positions[1, 0] - motion.root_positions[0, 0]) * 1.01
    assert joint_positions(before)[:, BODY_FEET, 1].min() >= -1e-6

    both = extend_motion(motion, before_s=0.25, after_s=0.25)
    assert len(both.rotations) == 6 + 30 + 6
    np.testing.assert_array_equal(both.rotations[6:36], motion.rotations)
    np.testing.assert_array_equal(both.root_positions[6:36], motion.root_positions)
    _assert_valid(both)
    assert joint_positions(both)[:, BODY_FEET, 1].min() >= -1e-6


def test_extend_zero_is_noop_and_bounds_are_strict(tmp_path):
    motion = make_body_motion(frames=12, travel=(0.5, 0.0), amplitude=0.0)
    zero = extend_motion(motion, before_s=0.0, after_s=0.0)
    assert zero is motion
    np.testing.assert_array_equal(zero.rotations, motion.rotations)

    full = extend_motion(motion, before_s=0.0, after_s=8.0)
    assert len(full.rotations) == 12 + 200
    _assert_valid(full)

    for kwargs in (
        {"before_s": -0.1},
        {"after_s": 8.1},
        {"before_s": float("nan")},
        {"after_s": float("inf")},
        {"before_s": True},
        {"after_s": False},
        {"before_s": "1.0"},
    ):
        with pytest.raises(CameraFluxError):
            extend_motion(motion, **kwargs)

    # No Kimodo weights in this empty directory: the CPU path is used.
    fallback = extend_motion(motion, after_s=0.4, weights_dir=tmp_path / "missing")
    cpu = extend_motion(motion, after_s=0.4)
    np.testing.assert_allclose(fallback.rotations, cpu.rotations)
    np.testing.assert_allclose(fallback.root_positions, cpu.root_positions)


def test_join_two_clips_with_transition_and_heading_alignment():
    first = make_body_motion(frames=30, travel=(1.0, 0.2), amplitude=0.0)
    second = make_body_motion(frames=20, travel=(0.8, -0.1), amplitude=0.0)
    second.rotations[:, 0] = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()

    joined = join_motions([first, second], transition_s=0.35, align_heading=True)
    n_bridge = max(2, round(0.35 * 25))
    assert len(joined.rotations) == 30 + n_bridge + 20
    assert joined.fps == 25.0
    _assert_valid(joined)
    np.testing.assert_array_equal(joined.joint_names, first.joint_names)
    np.testing.assert_array_equal(joined.parents, first.parents)
    assert joint_positions(joined)[:, BODY_FEET, 1].min() >= -1e-6

    start_second = 30 + n_bridge
    # The second clip's first frame starts where the first clip ended, horizontally.
    np.testing.assert_allclose(
        joined.root_positions[start_second, [0, 2]],
        first.root_positions[-1, [0, 2]],
        atol=1e-6,
    )
    # Heading is aligned with where the first clip ended.
    np.testing.assert_allclose(
        _heading(joined.rotations[start_second, 0]),
        _heading(first.rotations[-1, 0]),
        atol=1e-6,
    )
    # Root XZ continuity around both joins (no long jump).
    positions = joined.root_positions[:, [0, 2]]
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert steps.max() < 0.15
    # Motion continues smoothly into the second clip.
    second_step = joined.root_positions[start_second + 1, [0, 2]] - joined.root_positions[start_second, [0, 2]]
    exit_step = joined.root_positions[start_second, [0, 2]] - joined.root_positions[start_second - 1, [0, 2]]
    np.testing.assert_allclose(exit_step, second_step, atol=0.05)


def test_join_without_transition_and_without_heading_alignment():
    first = make_body_motion(frames=20, travel=(1.0, 0.0), amplitude=0.0)
    second = make_body_motion(frames=15, travel=(0.5, 0.0), amplitude=0.0)
    second.rotations[:, 0] = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()

    no_transition = join_motions([first, second], transition_s=0.0, align_heading=False)
    assert len(no_transition.rotations) == 35
    np.testing.assert_allclose(
        no_transition.root_positions[20, [0, 2]],
        first.root_positions[-1, [0, 2]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _heading(no_transition.rotations[20, 0]),
        _heading(second.rotations[0, 0]),
        atol=1e-6,
    )
    aligned = join_motions([first, second], transition_s=0.0, align_heading=True)
    np.testing.assert_allclose(
        _heading(aligned.rotations[20, 0]),
        _heading(first.rotations[-1, 0]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        aligned.root_positions[20, [0, 2]],
        first.root_positions[-1, [0, 2]],
        atol=1e-6,
    )
    _assert_valid(no_transition)
    _assert_valid(aligned)


def test_join_three_clips_resamples_fps_and_aligns_each():
    first = make_body_motion(frames=25, travel=(0.5, 0.0), amplitude=0.0)
    second = replace(make_body_motion(frames=30, travel=(0.6, 0.2), amplitude=0.0), fps=30.0)
    third = make_body_motion(frames=20, travel=(0.4, -0.2), amplitude=0.0)
    second.rotations[:, 0] = Rotation.from_euler("y", 45.0, degrees=True).as_matrix()
    third.rotations[:, 0] = Rotation.from_euler("y", -30.0, degrees=True).as_matrix()

    joined = join_motions([first, second, third], transition_s=0.2)
    n_bridge = max(2, round(0.2 * 25))
    # second is resampled from 30 fps to 25 fps: round(30 / 30 * 25) = 25 frames
    assert len(joined.rotations) == 25 + n_bridge + 25 + n_bridge + 20
    assert joined.fps == 25.0
    _assert_valid(joined)
    assert joint_positions(joined)[:, BODY_FEET, 1].min() >= -1e-6

    second_start = 25 + n_bridge
    third_start = 25 + n_bridge + 25 + n_bridge
    # Each clip continues from the XZ position where the previous one ended.
    np.testing.assert_allclose(
        joined.root_positions[second_start, [0, 2]],
        first.root_positions[-1, [0, 2]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        joined.root_positions[third_start, [0, 2]],
        joined.root_positions[third_start - n_bridge - 1, [0, 2]],
        atol=1e-6,
    )
    direction = _heading(first.rotations[-1, 0])
    for index in (second_start, third_start):
        np.testing.assert_allclose(_heading(joined.rotations[index, 0]), direction, atol=1e-5)


def test_join_validation_errors():
    first = make_body_motion(frames=10, amplitude=0.0)
    second = make_body_motion(frames=10, amplitude=0.0)
    with pytest.raises(CameraFluxError):
        join_motions([first])
    with pytest.raises(CameraFluxError):
        join_motions([])
    for bad in (-0.1, 3.1, float("nan"), float("inf"), True, "0.2"):
        with pytest.raises(CameraFluxError):
            join_motions([first, second], transition_s=bad)

    other_names = replace(second, joint_names=np.array([f"X{n}" for n in BODY_NAMES]))
    with pytest.raises(CameraFluxError):
        join_motions([first, other_names])
    other_parents = first.parents.copy()
    other_parents[_body("LeftLeg")] = 1
    other_skeleton = replace(second, parents=other_parents)
    with pytest.raises(CameraFluxError):
        join_motions([first, other_skeleton])
    with pytest.raises(CameraFluxError):
        join_motions([first, second], seed=True)
    with pytest.raises(CameraFluxError):
        join_motions([first, second], align_heading="yes")
    with pytest.raises(CameraFluxError):
        join_motions([first, "not_a_motion"])
    with pytest.raises(CameraFluxError):
        extend_motion(first, after_s=0.5, seed=True)


def test_cpu_extend_damps_angular_velocity_and_stops_planted_foot_slide():
    # Moving clip with planted feet in world space on the final two frames while hips shift & arms swing.
    motion = make_body_motion(frames=20, travel=(0.0, 0.0), amplitude=0.0)
    motion.root_positions[:] = [0.0, 0.95, 0.0]
    # Shift hips slightly by 2 mm on final frame (foot speed = 0.002 * 25 = 0.05 m/s < 0.15 m/s => planted!).
    motion.root_positions[-1, 0] = 0.002
    for t in range(20):
        motion.rotations[t, _body("LeftArm")] = Rotation.from_euler("z", 0.04 * t).as_matrix()
        motion.rotations[t, _body("Spine1")] = Rotation.from_euler("x", 0.02 * t).as_matrix()

    out = extend_motion(motion, after_s=1.0)
    _assert_valid(out)
    # Planted foot prevents root sliding on ice despite non-zero hip step on frame 18->19.
    expected_xz = np.broadcast_to(motion.root_positions[-1, [0, 2]], (25, 2))
    np.testing.assert_allclose(out.root_positions[20:, [0, 2]], expected_xz, atol=1e-9)
    # Swinging arm settles smoothly from boundary angular velocity instead of freezing immediately at frame 19.
    arm = _body("LeftArm")
    boundary_step = np.linalg.norm(
        Rotation.from_matrix(motion.rotations[-2, arm].T @ motion.rotations[-1, arm]).as_rotvec()
    )
    first_ext_step = np.linalg.norm(
        Rotation.from_matrix(out.rotations[19, arm].T @ out.rotations[20, arm]).as_rotvec()
    )
    final_ext_step = np.linalg.norm(
        Rotation.from_matrix(out.rotations[-2, arm].T @ out.rotations[-1, arm]).as_rotvec()
    )
    assert 0.2 * boundary_step < first_ext_step <= boundary_step * 1.01
    assert final_ext_step == pytest.approx(0.0, abs=1e-7)

    # Even on an unplanted fast-moving clip extended by 8 full seconds, CPU root travel settles rapidly (< 0.25 m).
    fast = make_body_motion(frames=20, travel=(1.0, 0.0), amplitude=0.0)
    long_ext = extend_motion(fast, after_s=8.0)
    _assert_valid(long_ext)
    total_slide = float(long_ext.root_positions[-1, 0] - fast.root_positions[-1, 0])
    slide_by_03s = float(long_ext.root_positions[20 + 8, 0] - fast.root_positions[-1, 0])
    assert 0.0 < total_slide < 0.28
    assert slide_by_03s > 0.80 * total_slide


def test_kimodo_windowing_handles_long_clips_and_eliminates_seam_snap(monkeypatch, tmp_path):
    import camera_flux.motion_ops as ops
    from camera_flux.fill import _model

    calls = []
    closed = []

    class FakeKimodo:
        def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants):
            assert len(rotations) <= _model.MAX_FRAMES
            assert len(keyframes) >= 2
            calls.append((len(rotations), int(hidden.sum()), list(keyframes), seed))
            # Simulate Kimodo's soft-keyframe residual (+4.5 cm root shift and +6 deg joint offset).
            bias_rot = Rotation.from_euler("x", 6.0, degrees=True).as_matrix()
            out_rot = rotations.copy()
            out_rot[:, 1:] = bias_rot @ out_rot[:, 1:]
            out_root = root.copy() + np.array([0.035, 0.015, -0.025])
            return out_rot[None], out_root[None]

        def close(self):
            closed.append(True)

    monkeypatch.setattr(ops, "_kimodo_ready", lambda motion, weights_dir: weights_dir is not None)
    monkeypatch.setattr(_model, "load", lambda folder: FakeKimodo())

    # 1. Long 20-second clip (500 frames @ 25 fps => 600 frames @ 30 fps > MAX_FRAMES=300) extended 8s on BOTH ends.
    long_clip = make_body_motion(frames=500, travel=(8.0, 1.5), amplitude=0.2)
    long_clip.root_positions[:, 1] += 0.005  # keep synthetic input clip toes above y = 0
    ext = extend_motion(long_clip, before_s=8.0, after_s=8.0, weights_dir=tmp_path, seed=7)
    ext_cpu = extend_motion(long_clip, before_s=8.0, after_s=8.0, weights_dir=None, seed=7)
    assert len(calls) == 2  # separate windowed prefix and suffix calls, both <= 300 model frames
    assert len(closed) == 1
    assert len(ext.rotations) == 200 + 500 + 200
    assert not np.allclose(ext.rotations[:200], ext_cpu.rotations[:200])
    assert not np.allclose(ext.rotations[700:], ext_cpu.rotations[700:])
    _assert_valid(ext)
    np.testing.assert_array_equal(ext.rotations[200:700], long_clip.rotations)
    np.testing.assert_array_equal(ext.root_positions[200:700], long_clip.root_positions)

    pos_ext = joint_positions(ext)
    seam_before_cm = float(np.linalg.norm(pos_ext[200] - pos_ext[199], axis=1).max() * 100.0)
    seam_after_cm = float(np.linalg.norm(pos_ext[700] - pos_ext[699], axis=1).max() * 100.0)
    # Without C2 seam matching these would snap by > 5 cm; with C2 seam matching they match natural 1-frame motion.
    assert seam_before_cm < 2.5
    assert seam_after_cm < 2.5
    assert pos_ext[:, BODY_FEET, 1].min() >= -1e-6

    # 2. Joining three long 12-second clips (300 frames each => 900+ frames total >> MAX_FRAMES=300).
    calls.clear()
    closed.clear()
    c1 = make_body_motion(frames=300, travel=(4.0, 0.0), amplitude=0.2)
    c2 = make_body_motion(frames=300, travel=(3.5, 1.0), amplitude=0.2)
    c3 = make_body_motion(frames=300, travel=(3.0, -0.5), amplitude=0.2)
    for c in (c1, c2, c3):
        c.root_positions[:, 1] += 0.005
    joined = join_motions([c1, c2, c3], transition_s=0.4, weights_dir=tmp_path, seed=10)
    joined_cpu = join_motions([c1, c2, c3], transition_s=0.4, weights_dir=None, seed=10)
    assert len(calls) == 2  # both bridges used Kimodo via local boundary windows
    assert len(closed) == 2
    assert not np.allclose(joined.rotations, joined_cpu.rotations)
    _assert_valid(joined)

    n_br = round(0.4 * 25)
    pos_j = joint_positions(joined)
    for seam_a, seam_b in ((300, 300 + n_br), (300 + n_br + 300, 300 + n_br + 300 + n_br)):
        step_enter_cm = float(np.linalg.norm(pos_j[seam_a] - pos_j[seam_a - 1], axis=1).max() * 100.0)
        step_exit_cm = float(np.linalg.norm(pos_j[seam_b] - pos_j[seam_b - 1], axis=1).max() * 100.0)
        assert step_enter_cm < 3.0
        assert step_exit_cm < 3.0
    assert pos_j[:, BODY_FEET, 1].min() >= -1e-6


def test_short_clips_and_vertical_pitch_heading_alignment():
    one_a = make_body_motion(frames=1, amplitude=0.0)
    one_b = make_body_motion(frames=1, amplitude=0.0)
    # Pitch root 90 deg so local +Z points straight up (+Y): _heading_yaw fallback must handle cleanly.
    one_b.rotations[0, 0] = Rotation.from_euler("x", -90.0, degrees=True).as_matrix()

    ext1 = extend_motion(one_a, before_s=0.2, after_s=0.2)
    assert len(ext1.rotations) == 5 + 1 + 5
    _assert_valid(ext1)

    joined1 = join_motions([one_a, one_b], transition_s=0.2, align_heading=True)
    assert len(joined1.rotations) == 1 + 5 + 1
    _assert_valid(joined1)


def test_huge_integer_numeric_arguments_raise_camera_flux_error():
    motion = make_body_motion(frames=10, amplitude=0.0)
    for kwargs in ({"before_s": 10**400}, {"after_s": 10**400}):
        with pytest.raises(CameraFluxError):
            extend_motion(motion, **kwargs)
    with pytest.raises(CameraFluxError):
        join_motions([motion, motion], transition_s=10**400)


def test_join_rejects_mismatched_skeleton_geometry():
    first = make_body_motion(frames=10, amplitude=0.0)
    root = int(np.flatnonzero(first.parents < 0)[0])
    rest = first.rest_positions.copy()

    bad_orientations = first.rest_orientations.copy()
    bad_orientations[_body("LeftLeg")] = Rotation.from_euler("x", 30.0, degrees=True).as_matrix()
    with pytest.raises(CameraFluxError):
        join_motions([first, replace(first, rest_orientations=bad_orientations)])

    doubled = rest[root] + 2.0 * (rest - rest[root])
    with pytest.raises(CameraFluxError):
        join_motions([first, replace(first, rest_positions=doubled)])

    long_foot = rest.copy()
    long_foot[_body("LeftFoot"), 1] -= 0.2
    with pytest.raises(CameraFluxError):
        join_motions([first, replace(first, rest_positions=long_foot)])


def test_join_accepts_small_realistic_rest_variance_and_scales_root():
    first = make_body_motion(frames=20, travel=(0.5, 0.0), amplitude=0.0)
    second = make_body_motion(frames=20, travel=(0.4, 0.0), amplitude=0.0)
    root = int(np.flatnonzero(first.parents < 0)[0])
    scale = 1.012
    rest = first.rest_positions[root] + scale * (first.rest_positions - first.rest_positions[root])
    assert 0.01 < float(np.abs(rest - first.rest_positions).max()) < 0.03  # ~2 cm estimation noise
    second_scaled = replace(second, rest_positions=rest, root_positions=second.root_positions * scale)

    joined = join_motions([first, second_scaled], transition_s=0.2)
    _assert_valid(joined)
    n_bridge = max(2, round(0.2 * first.fps))
    assert len(joined.rotations) == 20 + n_bridge + 20
    start_second = 20 + n_bridge
    # The clip's root height is scaled back onto the reference rig so its feet stay grounded.
    np.testing.assert_allclose(joined.root_positions[start_second, 1], first.root_positions[-1, 1], atol=1e-6)
    assert joint_positions(joined)[:, BODY_FEET, 1].min() >= -1e-6


def test_join_scaled_bent_leg_clip_stays_grounded_inside_bridge():
    first = make_body_motion(frames=25, travel=(0.8, 0.0), amplitude=0.35)
    second = make_body_motion(frames=25, travel=(0.8, 0.0), amplitude=0.35)
    for clip in (first, second):
        clip.root_positions[:, 1] -= joint_positions(clip)[:, BODY_FEET, 1].min(axis=1)
    root = int(np.flatnonzero(first.parents < 0)[0])
    scale = 1.10  # within the 15% compatibility tolerance
    rest = first.rest_positions[root] + scale * (first.rest_positions - first.rest_positions[root])
    second_scaled = replace(second, rest_positions=rest, root_positions=second.root_positions * scale)

    joined = join_motions([first, second_scaled], transition_s=0.35, align_heading=True)
    _assert_valid(joined)
    n_bridge = max(2, round(0.35 * first.fps))
    positions = joint_positions(joined)
    assert positions[:, BODY_FEET, 1].min() >= -1e-6
    assert positions[25 : 25 + n_bridge, BODY_FEET, 1].min() >= -1e-6


def _guided_motion(frames=50):
    motion = make_body_motion(frames=frames, travel=(0.6, 0.2), amplitude=0.0)
    motion.root_positions[:, 1] += 0.01
    return motion


def test_guide_motion_empty_constraints_is_exact_noop_and_one_frame_ok():
    one = make_body_motion(frames=1, amplitude=0.0)
    before_rot = one.rotations.copy()
    before_root = one.root_positions.copy()
    out = guide_motion(one)
    assert out is one
    np.testing.assert_array_equal(out.rotations, before_rot)
    np.testing.assert_array_equal(out.root_positions, before_root)
    # A constraint needs at least two frames to edit.
    with pytest.raises(CameraFluxError):
        guide_motion(one, pin_frames=[0])


def test_guide_motion_validation_errors():
    motion = _guided_motion(60)
    with pytest.raises(CameraFluxError):
        guide_motion("not a motion")
    with pytest.raises(CameraFluxError):
        guide_motion(motion, seed=True)
    with pytest.raises(CameraFluxError):
        guide_motion(motion, seed=1.5)
    with pytest.raises(CameraFluxError):
        guide_motion(motion, seed=float("nan"))
    with pytest.raises(CameraFluxError):
        guide_motion(motion, seed=10**400)

    for bad_pin in ([True], [1.0], [10**400], [-1], [60], "0", [0, 60], 5):
        with pytest.raises(CameraFluxError):
            guide_motion(motion, pin_frames=bad_pin)
    with pytest.raises(CameraFluxError):
        guide_motion(motion, pin_frames=[5], edit_span=(10, 30))

    for bad_span in ((0, 0), (-1, 5), (5, 61), (10, 9), (0, 201), (True, 5), (0, 10**400), (0,), 5, "0,5"):
        with pytest.raises(CameraFluxError):
            guide_motion(motion, waypoints={0: [0.0, 0.0]}, edit_span=bad_span)
    # Exactly 8 seconds at 25 fps is allowed; longer spans are rejected.
    long_motion = _guided_motion(210)
    eight = guide_motion(long_motion, waypoints={100: [0.0, 0.0]}, edit_span=(0, 200))
    _assert_valid(eight)
    with pytest.raises(CameraFluxError):
        guide_motion(long_motion, waypoints={100: [0.0, 0.0]}, edit_span=(0, 201))

    for bad_eff in (
        {True: {"LeftHand": [0, 0, 0]}},
        {1.0: {"LeftHand": [0, 0, 0]}},
        {60: {"LeftHand": [0, 0, 0]}},
        {10**400: {"LeftHand": [0, 0, 0]}},
        {10: {"LeftElbow": [0, 0, 0]}},
        {10: {"LeftHand": [0, 0]}},
        {10: {"LeftHand": [0, 0, 0, 0]}},
        {10: {"LeftHand": [0, float("nan"), 0]}},
        {10: {"LeftHand": [0, float("inf"), 0]}},
        {10: {"LeftHand": [True, 0, 0]}},
        {10: {"LeftHand": [0, 10**400, 0]}},
        {10: {"LeftHand": "000"}},
        {10: [0, 0, 0]},
        "bad",
    ):
        with pytest.raises(CameraFluxError):
            guide_motion(motion, effectors=bad_eff)
    with pytest.raises(CameraFluxError):
        guide_motion(motion, effectors={5: {"LeftHand": [0, 0, 0]}}, edit_span=(10, 30))

    for bad_wp in (
        {True: [0.0, 0.0]},
        {1.0: [0.0, 0.0]},
        {60: [0.0, 0.0]},
        {10**400: [0.0, 0.0]},
        {10: [0.0]},
        {10: [0.0, 0.0, 0.0]},
        {10: [0.0, float("nan")]},
        {10: [float("inf"), 0.0]},
        {10: [False, 0.0]},
        {10: [10**400, 0.0]},
        {10: "00"},
        "bad",
    ):
        with pytest.raises(CameraFluxError):
            guide_motion(motion, waypoints=bad_wp)
    with pytest.raises(CameraFluxError):
        guide_motion(motion, waypoints={5: [0.0, 0.0]}, edit_span=(10, 30))


def test_guide_motion_cpu_waypoints_and_exact_anchors():
    motion = _guided_motion(60)
    before_rot = motion.rotations.copy()
    before_root = motion.root_positions.copy()
    target = np.array([1.7, -0.8])
    out = guide_motion(
        motion,
        waypoints={30: target},
        pin_frames=[20],
        edit_span=(10, 45),
    )
    _assert_valid(out)
    # Root XZ hits the waypoint closely, while pins and outside frames stay bit-identical.
    np.testing.assert_allclose(out.root_positions[30, [0, 2]], target, atol=0.01)
    np.testing.assert_array_equal(out.rotations[20], motion.rotations[20])
    np.testing.assert_array_equal(out.root_positions[20], motion.root_positions[20])
    np.testing.assert_array_equal(out.rotations[:10], motion.rotations[:10])
    np.testing.assert_array_equal(out.root_positions[:10], motion.root_positions[:10])
    np.testing.assert_array_equal(out.rotations[45:], motion.rotations[45:])
    np.testing.assert_array_equal(out.root_positions[45:], motion.root_positions[45:])
    # No input mutation.
    np.testing.assert_array_equal(motion.rotations, before_rot)
    np.testing.assert_array_equal(motion.root_positions, before_root)
    # Root path is smooth (C2 cubic spline inside the span, zero seam delta).
    assert np.allclose(out.root_positions[9, [0, 2]], motion.root_positions[9, [0, 2]], atol=1e-9)
    assert np.allclose(out.root_positions[45, [0, 2]], motion.root_positions[45, [0, 2]], atol=1e-9)
    steps = np.linalg.norm(np.diff(out.root_positions[:, [0, 2]], axis=0), axis=1)
    assert steps.max() < 0.3
    assert joint_positions(out)[:, BODY_FEET, 1].min() >= -1e-6

    # Whole-clip waypoint edit (no edit_span) also reaches the target.
    whole = guide_motion(motion, waypoints={25: [0.9, 0.1]})
    np.testing.assert_allclose(whole.root_positions[25, [0, 2]], [0.9, 0.1], atol=0.01)
    _assert_valid(whole)


@pytest.mark.parametrize(
    ("joint", "target"),
    [
        ("LeftHand", [0.35, 1.15, 0.25]),
        ("RightHand", [-0.35, 1.15, 0.25]),
        ("LeftFoot", [0.2, 0.25, 0.3]),
        ("RightFoot", [-0.2, 0.25, 0.3]),
    ],
)
def test_guide_motion_cpu_effectors_reach_and_stay_smooth(joint, target):
    motion = make_body_motion(frames=50, travel=(0.0, 0.0), amplitude=0.0)
    motion.root_positions[:, 1] += 0.01
    before_rot = motion.rotations.copy()
    before_root = motion.root_positions.copy()
    before_pos = joint_positions(motion)
    joint_id = _body(joint)
    target = np.asarray(target, dtype=float)
    out = guide_motion(
        motion,
        effectors={20: {joint: target}},
        pin_frames=[12],
        edit_span=(5, 35),
    )
    _assert_valid(out)
    after_pos = joint_positions(out)
    error = float(np.linalg.norm(after_pos[20, joint_id] - target))
    before_error = float(np.linalg.norm(before_pos[20, joint_id] - target))
    assert error < 0.03
    assert error < before_error * 0.2
    # Pin, outside-span frames and input stay exact.
    np.testing.assert_array_equal(out.rotations[12], motion.rotations[12])
    np.testing.assert_array_equal(out.root_positions[12], motion.root_positions[12])
    np.testing.assert_array_equal(out.rotations[:5], motion.rotations[:5])
    np.testing.assert_array_equal(out.root_positions[:5], motion.root_positions[:5])
    np.testing.assert_array_equal(out.rotations[35:], motion.rotations[35:])
    np.testing.assert_array_equal(out.root_positions[35:], motion.root_positions[35:])
    np.testing.assert_array_equal(motion.rotations, before_rot)
    np.testing.assert_array_equal(motion.root_positions, before_root)
    # Smooth bell transition and floor non-penetration.
    steps = np.linalg.norm(np.diff(after_pos[:, joint_id], axis=0), axis=1)
    assert steps.max() < 0.15
    assert after_pos[:, BODY_FEET, 1].min() >= -1e-6
    # Exact SO(3) with determinant +1.
    ortho = out.rotations @ np.swapaxes(out.rotations, -1, -2)
    np.testing.assert_allclose(ortho, np.broadcast_to(np.eye(3), ortho.shape), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(out.rotations), 1.0, atol=1e-6)


def test_guide_motion_cpu_multiple_effectors_and_unreachable_target():
    motion = make_body_motion(frames=45, travel=(0.0, 0.0), amplitude=0.0)
    motion.root_positions[:, 1] += 0.01
    left_target = np.array([0.35, 1.15, 0.25])
    right_target = np.array([-0.35, 1.15, 0.25])
    out = guide_motion(
        motion,
        effectors={15: {"LeftHand": left_target}, 25: {"RightHand": right_target}},
        edit_span=(5, 40),
    )
    _assert_valid(out)
    pos = joint_positions(out)
    assert np.linalg.norm(pos[15, _body("LeftHand")] - left_target) < 0.03
    assert np.linalg.norm(pos[25, _body("RightHand")] - right_target) < 0.03
    # Same limb at two separate frames keeps both targets.
    two = guide_motion(
        motion,
        effectors={12: {"LeftHand": [0.45, 1.2, 0.1]}, 28: {"LeftHand": [0.3, 1.55, 0.25]}},
        edit_span=(5, 40),
    )
    _assert_valid(two)
    pos_two = joint_positions(two)
    assert np.linalg.norm(pos_two[12, _body("LeftHand")] - [0.45, 1.2, 0.1]) < 0.03
    assert np.linalg.norm(pos_two[28, _body("LeftHand")] - [0.3, 1.55, 0.25]) < 0.03
    # An unreachable target still moves the hand closer without stretching or popping.
    far = np.array([4.0, 2.0, 0.0])
    before = joint_positions(motion)[18, _body("LeftHand")]
    stretched = guide_motion(motion, effectors={18: {"LeftHand": far}}, edit_span=(5, 35))
    _assert_valid(stretched)
    after = joint_positions(stretched)[18, _body("LeftHand")]
    assert np.linalg.norm(after - far) < np.linalg.norm(before - far)
    for joint_a, joint_b in (("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand")):
        a, b = _body(joint_a), _body(joint_b)
        length_before = np.linalg.norm(motion.rest_positions[a] - motion.rest_positions[b])
        length_after = np.linalg.norm(joint_positions(stretched)[:, a] - joint_positions(stretched)[:, b], axis=1)
        np.testing.assert_allclose(length_after, length_before, atol=1e-6)


def test_guide_motion_mocked_kimodo_args_seams_and_close(monkeypatch, tmp_path):
    import camera_flux.motion_ops as ops
    from camera_flux.fill import _model

    calls = []
    closed = []

    class FakeKimodo:
        def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants,
                     waypoints=None):
            assert len(rotations) <= _model.MAX_FRAMES
            calls.append(
                {
                    "frames": len(rotations),
                    "hidden": int(hidden.sum()),
                    "keyframes": list(keyframes),
                    "effectors": {k: {j: np.array(v) for j, v in d.items()} for k, d in effectors.items()},
                    "waypoints": {k: np.array(v) for k, v in (waypoints or {}).items()},
                    "seed": seed,
                    "variants": variants,
                }
            )
            bias = Rotation.from_euler("x", 6.0, degrees=True).as_matrix()
            out_rot = rotations.copy()
            out_rot[:, 1:] = bias @ out_rot[:, 1:]
            out_root = root.copy() + np.array([0.035, 0.015, -0.025])
            return out_rot[None], out_root[None]

        def close(self):
            closed.append(True)

    monkeypatch.setattr(ops, "_kimodo_ready", lambda motion, weights_dir: weights_dir is not None)
    monkeypatch.setattr(_model, "load", lambda folder: FakeKimodo())

    motion = _guided_motion(60)
    before_rot = motion.rotations.copy()
    before_root = motion.root_positions.copy()
    hand_target = np.array([0.35, 1.15, 0.25])
    waypoint = np.array([2.0, 1.5])
    out = guide_motion(
        motion,
        pin_frames=[20],
        effectors={25: {"LeftHand": hand_target}},
        waypoints={22: waypoint},
        edit_span=(10, 40),
        weights_dir=tmp_path,
        seed=7,
    )
    _assert_valid(out)
    assert len(calls) == 1 and len(closed) == 1
    call = calls[0]
    # 30-frame span at 25 fps -> 36 model frames, with context before/after.
    assert call["hidden"] == 36
    assert call["frames"] <= _model.MAX_FRAMES
    assert call["seed"] == 7 and call["variants"] == 1
    # Boundary context and the mapped pin frame are keyframes.
    keyframes = call["keyframes"]
    assert keyframes[0] == 0 and keyframes[-1] == call["frames"] - 1
    assert 10 in keyframes and 11 in keyframes  # context frames adjacent to the hidden span
    assert 48 in keyframes and 49 in keyframes  # first context frames after the span
    # Pin at clip frame 20 -> 30-fps local frame round(10 * 30 / 25) = 12 after 12 context frames.
    assert 24 in keyframes
    # Effector and waypoint frames map to the 30-fps window; targets keep world coordinates.
    assert list(call["effectors"]) == [30]
    np.testing.assert_allclose(call["effectors"][30]["LeftHand"], hand_target)
    assert list(call["waypoints"]) == [26]
    np.testing.assert_allclose(call["waypoints"][26], waypoint)

    # Outside frames stay bit-identical and both edit-span seams match the original exactly.
    np.testing.assert_array_equal(out.rotations[:10], motion.rotations[:10])
    np.testing.assert_array_equal(out.root_positions[:10], motion.root_positions[:10])
    np.testing.assert_array_equal(out.rotations[40:], motion.rotations[40:])
    np.testing.assert_array_equal(out.root_positions[40:], motion.root_positions[40:])
    np.testing.assert_array_equal(out.rotations[10], motion.rotations[10])
    np.testing.assert_array_equal(out.rotations[39], motion.rotations[39])
    np.testing.assert_array_equal(out.root_positions[10], motion.root_positions[10])
    np.testing.assert_array_equal(out.root_positions[39], motion.root_positions[39])
    pos_out = joint_positions(out)
    pos_orig = joint_positions(motion)
    np.testing.assert_allclose(pos_out[10], pos_orig[10], atol=1e-9)
    np.testing.assert_allclose(pos_out[39], pos_orig[39], atol=1e-9)
    np.testing.assert_allclose(pos_out[11] - pos_out[10], pos_orig[11] - pos_orig[10], atol=0.25)
    np.testing.assert_allclose(pos_out[40] - pos_out[39], pos_orig[40] - pos_orig[39], atol=0.25)
    assert pos_out[:, BODY_FEET, 1].min() >= -1e-6
    # The Kimodo branch differs from the CPU fallback inside the span.
    cpu = guide_motion(
        motion,
        pin_frames=[20],
        effectors={25: {"LeftHand": hand_target}},
        waypoints={22: waypoint},
        edit_span=(10, 40),
    )
    assert not np.allclose(out.rotations[10:40], cpu.rotations[10:40])
    # Input is never mutated.
    np.testing.assert_array_equal(motion.rotations, before_rot)
    np.testing.assert_array_equal(motion.root_positions, before_root)

    # The model is closed even when generate fails, and the CPU fallback is returned.
    closed.clear()

    class FailingKimodo:
        def generate(self, *args, **kwargs):
            raise RuntimeError("simulated failure")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(_model, "load", lambda folder: FailingKimodo())
    fallback = guide_motion(
        motion,
        pin_frames=[20],
        effectors={25: {"LeftHand": hand_target}},
        waypoints={22: waypoint},
        edit_span=(10, 40),
        weights_dir=tmp_path,
        seed=7,
    )
    assert len(closed) == 1
    _assert_valid(fallback)
    np.testing.assert_allclose(fallback.rotations, cpu.rotations)
    np.testing.assert_allclose(fallback.root_positions, cpu.root_positions)


def test_model_generate_waypoints_scaled_and_constrain_root_2d(tmp_path):
    torch = pytest.importorskip("torch")
    from camera_flux._vendor.kimodo import skeleton
    from camera_flux._vendor.kimodo.motion_rep import MotionRep
    from camera_flux.fill import _model

    class FakeNetwork:
        def __init__(self, folder):
            for part, size in (("global_root", 5), ("local_root", 4), ("body", MotionRep.dim - 5)):
                (folder / part).mkdir(parents=True, exist_ok=True)
                np.save(folder / part / "mean.npy", np.zeros(size, np.float32))
                np.save(folder / part / "std.npy", np.ones(size, np.float32))
            self.motion_rep = MotionRep(folder)

        def generate(self, observed, mask, heading, *, generator):
            self.observed, self.mask = observed, mask
            noise = torch.randn(observed.shape, generator=generator)
            return torch.where(mask, observed, noise)

    model = _model.Model.__new__(_model.Model)
    folder = tmp_path / "kimodo"
    model.device, model.model = "cpu", FakeNetwork(folder)
    names = list(skeleton.NAMES)
    rest = skeleton.neutral_joints().numpy() * 1.1
    frames = 20
    rotations = np.tile(np.eye(3), (frames, len(names), 1, 1))
    root = np.tile([2.0, 1.1, -3.0], (frames, 1))
    waypoint_frame = 5
    target = np.array([2.4, -2.8])
    out_rot, out_root = model.generate(
        names, rest, rotations, root, np.zeros(frames, bool), [], {},
        seed=1, variants=1, waypoints={waypoint_frame: target},
    )
    assert out_rot.shape == (1, frames, len(names), 3, 3)
    assert out_root.shape == (1, frames, 3)
    observed = model.model.observed[0]
    mask = model.model.mask[0]
    assert mask[waypoint_frame, 0] and mask[waypoint_frame, 2]
    assert int(mask[waypoint_frame].sum()) == 2
    # The actor is 10% taller than the model, so model coordinates use scale 1 / 1.1;
    # origin is the first frame's root on the ground [2.0, 0, -3.0].
    expected = (target - np.array([2.0, -3.0])) / 1.1
    np.testing.assert_allclose(
        observed[waypoint_frame, [0, 2]].numpy(), expected, atol=1e-4
    )
    # Existing callers without waypoints remain unchanged.
    legacy_rot, legacy_root = model.generate(
        names, rest, rotations, root, np.zeros(frames, bool), [], {}, seed=1, variants=1
    )
    assert legacy_rot.shape == out_rot.shape and legacy_root.shape == out_root.shape

    rep = MotionRep(folder)
    obs = torch.zeros(4, rep.dim)
    msk = torch.zeros(4, rep.dim, dtype=torch.bool)
    rep.constrain_root_2d(obs, msk, [1, 3], torch.tensor([[0.5, -0.25], [1.0, 2.0]]))
    assert msk[1, [0, 2]].all() and msk[3, [0, 2]].all()
    assert int(msk.sum()) == 4
    np.testing.assert_allclose(obs[1, [0, 2]].numpy(), [0.5, -0.25])
    np.testing.assert_allclose(obs[3, [0, 2]].numpy(), [1.0, 2.0])
    assert float(obs[0].abs().max()) == 0.0 and float(obs[2].abs().max()) == 0.0

    # A keyframe (pin) wins over a waypoint or effector placed on the same frame.
    hand_target = np.array([2.4, 1.5, -2.8])
    model.generate(
        names, rest, rotations, root, np.zeros(frames, bool), [waypoint_frame],
        {waypoint_frame: {"LeftHand": hand_target}}, seed=1, variants=1,
        waypoints={waypoint_frame: target},
    )
    observed = model.model.observed[0]
    mask = model.model.mask[0]
    assert not np.allclose(observed[waypoint_frame, [0, 2]].numpy(), expected, atol=1e-3)
    hand = skeleton.NAMES.index("LeftHand")
    local_hand = observed[waypoint_frame, 5 + 3 * hand:8 + 3 * hand].numpy()
    scaled_target = (hand_target - [2.0, 0.0, -3.0]) / 1.1
    assert not np.allclose(local_hand, scaled_target, atol=1e-3)
    assert mask[waypoint_frame].sum() > 2


@pytest.mark.parametrize(("fps", "frames"), [(60.0, 20), (120.0, 40), (60.0, 21), (120.0, 43)])
def test_guide_motion_kimodo_identity_has_no_drift_above_30_fps(monkeypatch, tmp_path, fps, frames):
    import camera_flux.motion_ops as ops
    from camera_flux.fill import _model

    class IdentityKimodo:
        def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants,
                     waypoints=None):
            return rotations[None].copy(), root[None].copy()

        def close(self):
            pass

    monkeypatch.setattr(ops, "_kimodo_ready", lambda motion, weights_dir: weights_dir is not None)
    monkeypatch.setattr(_model, "load", lambda folder: IdentityKimodo())

    motion = replace(
        make_body_motion(frames=frames, travel=(0.6, 0.3), amplitude=0.0), fps=fps
    )
    motion.root_positions[:, 1] += 0.01
    out = guide_motion(
        motion,
        waypoints={frames // 2: [1.0, -0.4]},
        weights_dir=tmp_path,
    )
    _assert_valid(out)
    pos_out = joint_positions(out)
    pos_orig = joint_positions(motion)
    drift_cm = float(np.linalg.norm(pos_out - pos_orig, axis=2).max() * 100.0)
    assert drift_cm < 1e-6
    # The last frame-to-frame step stays exact (no clamped/resampled exit frame).
    exit_out = pos_out[-1] - pos_out[-2]
    exit_orig = pos_orig[-1] - pos_orig[-2]
    np.testing.assert_allclose(exit_out, exit_orig, atol=1e-9)
    np.testing.assert_allclose(out.root_positions, motion.root_positions, atol=1e-9)

    # Partial spans also keep exact interior timing and natural seams at 60/120 fps.
    start, end = 1, frames - 1
    partial = guide_motion(
        motion,
        pin_frames=[frames // 2],
        edit_span=(start, end),
        weights_dir=tmp_path,
    )
    _assert_valid(partial)
    partial_pos = joint_positions(partial)
    assert float(np.linalg.norm(partial_pos - pos_orig, axis=2).max() * 100.0) < 1e-6
    np.testing.assert_array_equal(partial.rotations[:start], motion.rotations[:start])
    np.testing.assert_array_equal(partial.rotations[end:], motion.rotations[end:])
    np.testing.assert_allclose(partial_pos[end] - partial_pos[end - 1],
                               pos_orig[end] - pos_orig[end - 1], atol=1e-9)


def test_guide_motion_short_span_and_t2_route_to_cpu_with_constraints(monkeypatch, tmp_path):
    import camera_flux.motion_ops as ops
    from camera_flux.fill import _model

    monkeypatch.setattr(ops, "_kimodo_ready", lambda motion, weights_dir: True)

    def forbidden_load(folder):
        raise AssertionError("Kimodo must be skipped for span_length <= 2")

    monkeypatch.setattr(_model, "load", forbidden_load)

    motion = make_body_motion(frames=2, travel=(0.0, 0.0), amplitude=0.0)
    motion.root_positions[:, 1] += 0.01
    before_rot = motion.rotations.copy()
    before_root = motion.root_positions.copy()

    waypoints = guide_motion(
        motion,
        waypoints={0: [0.4, -0.3], 1: [0.7, 0.2]},
        weights_dir=tmp_path,
    )
    _assert_valid(waypoints)
    np.testing.assert_allclose(waypoints.root_positions[0, [0, 2]], [0.4, -0.3], atol=0.01)
    np.testing.assert_allclose(waypoints.root_positions[1, [0, 2]], [0.7, 0.2], atol=0.01)
    np.testing.assert_array_equal(motion.rotations, before_rot)
    np.testing.assert_array_equal(motion.root_positions, before_root)

    hand_target = np.array([0.35, 1.15, 0.25])
    effector = guide_motion(
        motion,
        effectors={1: {"LeftHand": hand_target}},
        weights_dir=tmp_path,
    )
    _assert_valid(effector)
    pos = joint_positions(effector)
    assert np.linalg.norm(pos[1, _body("LeftHand")] - hand_target) < 0.03
    assert np.linalg.norm(pos[0, _body("LeftHand")] - hand_target) < 1.0
    np.testing.assert_array_equal(motion.rotations, before_rot)


def test_guide_motion_mocked_kimodo_whole_clip_edges_keep_constraints(monkeypatch, tmp_path):
    import camera_flux.motion_ops as ops
    from camera_flux.fill import _model

    calls = []

    class ApplyingKimodo:
        def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants,
                     waypoints=None):
            calls.append({
                "frames": len(rotations),
                "hidden": int(hidden.sum()),
                "keyframes": list(keyframes),
                "effectors": {k: dict(v) for k, v in effectors.items()},
                "waypoints": {int(k): np.array(v) for k, v in (waypoints or {}).items()},
            })
            out_rot = rotations.copy()
            out_root = root.copy()
            for frame, target in (waypoints or {}).items():
                out_root[int(frame), [0, 2]] = np.asarray(target, float)
            for frame in effectors:
                out_rot[int(frame), 0] = Rotation.from_euler("y", 45.0, degrees=True).as_matrix()
            return out_rot[None], out_root[None]

        def close(self):
            pass

    monkeypatch.setattr(ops, "_kimodo_ready", lambda motion, weights_dir: weights_dir is not None)
    monkeypatch.setattr(_model, "load", lambda folder: ApplyingKimodo())

    motion = replace(make_body_motion(frames=30, travel=(0.4, 0.1), amplitude=0.0), fps=30.0)
    motion.root_positions[:, 1] += 0.01
    wp0 = np.array([0.9, 0.7])
    wp1 = np.array([-0.5, 1.2])
    out = guide_motion(
        motion,
        waypoints={0: wp0, 29: wp1},
        effectors={0: {"LeftHand": [0.35, 1.15, 0.25]}, 29: {"RightHand": [-0.35, 1.15, 0.25]}},
        weights_dir=tmp_path,
    )
    _assert_valid(out)
    assert len(calls) == 1
    call = calls[0]
    assert call["hidden"] == 30
    assert sorted(call["waypoints"]) == [0, 29]
    assert sorted(call["effectors"]) == [0, 29]
    np.testing.assert_allclose(call["waypoints"][0], wp0)
    np.testing.assert_allclose(call["waypoints"][29], wp1)
    np.testing.assert_allclose(out.root_positions[0, [0, 2]], wp0, atol=1e-9)
    np.testing.assert_allclose(out.root_positions[29, [0, 2]], wp1, atol=1e-9)
    expected_rot = Rotation.from_euler("y", 45.0, degrees=True).as_matrix()
    np.testing.assert_allclose(out.rotations[0, 0], expected_rot, atol=1e-9)
    np.testing.assert_allclose(out.rotations[29, 0], expected_rot, atol=1e-9)

    # A constrained clip edge is also not seam-locked when only the other side has outside frames.
    calls.clear()
    out_left = guide_motion(
        motion,
        waypoints={0: wp0},
        edit_span=(0, 26),
        weights_dir=tmp_path,
    )
    _assert_valid(out_left)
    np.testing.assert_allclose(out_left.root_positions[0, [0, 2]], wp0, atol=1e-9)
    np.testing.assert_array_equal(out_left.rotations[26:], motion.rotations[26:])
    np.testing.assert_array_equal(out_left.rotations[25], motion.rotations[25])

    calls.clear()
    out_right = guide_motion(
        motion,
        waypoints={29: wp1},
        edit_span=(4, 30),
        weights_dir=tmp_path,
    )
    _assert_valid(out_right)
    np.testing.assert_allclose(out_right.root_positions[29, [0, 2]], wp1, atol=1e-9)
    np.testing.assert_array_equal(out_right.rotations[:4], motion.rotations[:4])
    np.testing.assert_array_equal(out_right.rotations[4], motion.rotations[4])


def test_guide_motion_cpu_waypoint_near_whole_clip_edge_is_smooth():
    motion = make_body_motion(frames=30, travel=(0.4, 0.1), amplitude=0.0)
    motion.root_positions[:, 1] += 0.01
    target = np.array([0.8, 0.4])
    out = guide_motion(motion, waypoints={1: target})
    _assert_valid(out)
    delta = out.root_positions[:, [0, 2]] - motion.root_positions[:, [0, 2]]
    # A waypoint near frame 0 shifts the clip edge smoothly instead of snapping in one frame.
    np.testing.assert_allclose(out.root_positions[1, [0, 2]], target, atol=0.01)
    assert np.linalg.norm(delta[0] - delta[-1]) < 1e-9
    assert np.linalg.norm(delta[1] - delta[0]) < 0.35
    # Multiple waypoints and a pin still interpolate smoothly to both clip edges.
    out2 = guide_motion(motion, waypoints={5: [0.6, 0.2], 20: [0.2, 0.9]})
    _assert_valid(out2)
    np.testing.assert_allclose(out2.root_positions[5, [0, 2]], [0.6, 0.2], atol=0.01)
    np.testing.assert_allclose(out2.root_positions[20, [0, 2]], [0.2, 0.9], atol=0.01)
    steps = np.linalg.norm(np.diff(out2.root_positions[:, [0, 2]], axis=0), axis=1)
    assert steps.max() < 0.35


def test_guide_motion_pin_wins_over_effector_and_waypoint_on_same_frame(monkeypatch, tmp_path):
    import camera_flux.motion_ops as ops
    from camera_flux.fill import _model

    motion = make_body_motion(frames=30, travel=(0.0, 0.0), amplitude=0.0)
    motion.root_positions[:, 1] += 0.01
    hand_target = [0.35, 1.15, 0.25]
    cpu = guide_motion(
        motion,
        pin_frames=[10],
        waypoints={10: [2.0, -1.5]},
        effectors={10: {"LeftHand": hand_target}},
    )
    _assert_valid(cpu)
    np.testing.assert_array_equal(cpu.rotations[10], motion.rotations[10])
    np.testing.assert_array_equal(cpu.root_positions[10], motion.root_positions[10])
    np.testing.assert_allclose(cpu.root_positions, motion.root_positions, atol=1e-9)
    assert np.linalg.norm(joint_positions(cpu)[10, _body("LeftHand")] - hand_target) > 0.1

    calls = []

    class RecordingKimodo:
        def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants,
                     waypoints=None):
            calls.append({
                "keyframes": list(keyframes),
                "effectors": dict(effectors),
                "waypoints": waypoints,
            })
            return rotations[None].copy(), root[None].copy()

        def close(self):
            pass

    monkeypatch.setattr(ops, "_kimodo_ready", lambda m, weights_dir: weights_dir is not None)
    monkeypatch.setattr(_model, "load", lambda folder: RecordingKimodo())
    kimodo = guide_motion(
        motion,
        pin_frames=[10],
        waypoints={10: [2.0, -1.5]},
        effectors={10: {"LeftHand": hand_target}},
        edit_span=(5, 25),
        weights_dir=tmp_path,
    )
    _assert_valid(kimodo)
    assert len(calls) == 1
    call = calls[0]
    assert call["effectors"] == {}
    assert call["waypoints"] is None
    assert call["keyframes"]
    np.testing.assert_array_equal(kimodo.rotations[10], motion.rotations[10])
    np.testing.assert_array_equal(kimodo.root_positions[10], motion.root_positions[10])



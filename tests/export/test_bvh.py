"""Unit tests for write_bvh (no Blender required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from camera_flux.export import _io, write_bvh
from camera_flux.types import CameraFluxError, Motion, joint_positions
from tests.export.helpers import bvh_fk, geodesic_deg, make_soma77_motion, parse_bvh, rot_x, rot_y, rot_z


def test_bvh_round_trip_matches_joint_positions(tmp_path: Path, motion: Motion) -> None:
    out = tmp_path / "motion.bvh"
    write_bvh(motion, out)

    parsed = parse_bvh(out)
    assert parsed.frame_count == len(motion.rotations)
    assert [j.name for j in parsed.joints] == motion.joint_names.tolist()
    assert parsed.joints[0].channels == [
        "Xposition",
        "Yposition",
        "Zposition",
        "Zrotation",
        "Yrotation",
        "Xrotation",
    ]
    for j in parsed.joints[1:]:
        assert j.channels == ["Zrotation", "Yrotation", "Xrotation"]

    # Root offset equals rest_positions[0]; child offsets equal rest[j] - rest[parent].
    np.testing.assert_allclose(parsed.joints[0].offset, motion.rest_positions[0], atol=1e-6)
    for j_idx in range(1, len(motion.parents)):
        expected_off = motion.rest_positions[j_idx] - motion.rest_positions[motion.parents[j_idx]]
        np.testing.assert_allclose(parsed.joints[j_idx].offset, expected_off, atol=1e-6)

    got_pos, got_rot = bvh_fk(parsed)
    expected_pos = joint_positions(motion)
    pos_err = float(np.linalg.norm(got_pos - expected_pos, axis=-1).max())
    assert pos_err < 1e-5, f"max position error {pos_err:.6f} m"

    # Root position channels equal motion.root_positions directly.
    np.testing.assert_allclose(parsed.motion_data[:, :3], motion.root_positions, atol=1e-6)

    # Check world rotation of root matches directly (raw R_bp convention).
    assert geodesic_deg(got_rot[:, 0], motion.rotations[:, 0]) < 1e-4


def test_bvh_round_trip_77_joints(tmp_path: Path) -> None:
    motion = make_soma77_motion(fps=30.0, frames=25, seed=99)
    out = tmp_path / "soma77.bvh"
    write_bvh(motion, out)

    parsed = parse_bvh(out)
    assert len(parsed.joints) == 77
    got_pos, _ = bvh_fk(parsed)
    expected_pos = joint_positions(motion)
    pos_err_mm = float(np.linalg.norm(got_pos - expected_pos, axis=-1).max()) * 1000.0
    assert pos_err_mm < 0.01, f"max 77-joint position error {pos_err_mm:.6f} mm"


def test_bvh_gimbal_lock_exact_and_continuous(tmp_path: Path) -> None:
    # Exact +90 and -90 Y gimbal lock plus smooth sweep crossing +90 deg.
    ys = np.concatenate([np.linspace(80.0, 100.0, 21), np.array([90.0, -90.0, -90.0])])
    zs = np.linspace(10.0, 56.0, len(ys))
    xs = np.linspace(-20.0, 26.0, len(ys))

    mats = np.array([rot_z(z) @ rot_y(y) @ rot_x(x) for z, y, x in zip(zs, ys, xs)], dtype=np.float64)
    motion = Motion(
        fps=30.0,
        joint_names=np.array(["Hips", "Child"]),
        parents=np.array([-1, 0]),
        rest_positions=np.array([[0.0, 1.0, 0.0], [0.0, 1.5, 0.0]], dtype=np.float64),
        rest_orientations=np.tile(np.eye(3), (2, 1, 1)),
        rotations=np.stack([mats, mats], axis=1),
        root_positions=np.zeros((len(ys), 3), dtype=np.float64),
    )

    out = tmp_path / "gimbal.bvh"
    write_bvh(motion, out)
    parsed = parse_bvh(out)
    got_pos, got_rot = bvh_fk(parsed)
    expected_pos = joint_positions(motion)

    assert np.linalg.norm(got_pos - expected_pos, axis=-1).max() < 1e-5
    assert geodesic_deg(got_rot[:, 0], mats) < 1e-4

    # During the smooth sweep crossing +90 deg (frames 0..20), no angle jump > 20 deg.
    sweep_angles = parsed.motion_data[:21, 3:6]
    max_step = float(np.abs(np.diff(sweep_angles, axis=0)).max())
    assert max_step < 20.0, f"discontinuous gimbal sweep step: {max_step:.2f} deg"


def test_bvh_continuous_curves_no_360_jumps(tmp_path: Path) -> None:
    # Smooth rotation from 150 deg to 210 deg across +/-180 deg wrap boundary.
    angles = np.linspace(150.0, 210.0, 13)
    mats = np.array([rot_z(a) @ rot_y(15.0) @ rot_x(a - 10.0) for a in angles], dtype=np.float64)
    motion = Motion(
        fps=24.0,
        joint_names=np.array(["Hips", "Head"]),
        parents=np.array([-1, 0]),
        rest_positions=np.array([[0.0, 1.0, 0.0], [0.0, 1.6, 0.0]], dtype=np.float64),
        rest_orientations=np.tile(np.eye(3), (2, 1, 1)),
        rotations=np.stack([mats, np.tile(np.eye(3), (len(angles), 1, 1))], axis=1),
        root_positions=np.zeros((len(angles), 3), dtype=np.float64),
    )

    out = tmp_path / "wrap.bvh"
    write_bvh(motion, out)
    parsed = parse_bvh(out)
    euler_cols = parsed.motion_data[:, 3:6]
    max_jump = float(np.abs(np.diff(euler_cols, axis=0)).max())
    assert max_jump < 10.0, f"unexpected Euler wrap jump: {max_jump:.2f} deg"


@pytest.mark.parametrize("fps", [23.976, 29.97, 59.94, 24.0, 25.0, 30.0])
def test_bvh_frame_time_precision(tmp_path: Path, motion: Motion, fps: float) -> None:
    m = Motion(
        fps=fps,
        joint_names=motion.joint_names,
        parents=motion.parents,
        rest_positions=motion.rest_positions,
        rest_orientations=motion.rest_orientations,
        rotations=motion.rotations,
        root_positions=motion.root_positions,
    )
    out = tmp_path / "fps.bvh"
    write_bvh(m, out)
    parsed = parse_bvh(out)
    decimals = len(parsed.frame_time_str.split(".", 1)[1])
    assert decimals >= 10
    assert abs((1.0 / parsed.frame_time) - fps) < 1e-6


def test_bvh_end_sites_and_nonzero_bones(tmp_path: Path, motion: Motion) -> None:
    out = tmp_path / "leaves.bvh"
    write_bvh(motion, out)
    parsed = parse_bvh(out)

    parents_set = set(int(p) for p in motion.parents if p >= 0)
    for idx, joint in enumerate(parsed.joints):
        if idx > 0:
            assert np.linalg.norm(joint.offset) > 1e-6
        if idx not in parents_set:
            assert joint.end_site_offset is not None, f"leaf {joint.name} missing End Site"
            assert np.linalg.norm(joint.end_site_offset) > 1e-6
        else:
            assert joint.end_site_offset is None


def test_bvh_rejects_zero_length_bone(tmp_path: Path) -> None:
    motion = Motion(
        fps=30.0,
        joint_names=np.array(["Hips", "ZeroChild"]),
        parents=np.array([-1, 0]),
        rest_positions=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        rest_orientations=np.tile(np.eye(3), (2, 1, 1)),
        rotations=np.tile(np.eye(3), (2, 2, 1, 1)),
        root_positions=np.zeros((2, 3), dtype=np.float64),
    )
    out = tmp_path / "bad.bvh"
    with pytest.raises(CameraFluxError, match="zero-length"):
        write_bvh(motion, out)
    assert not out.exists()


def test_bvh_atomic_write_leaves_no_partial_file(tmp_path: Path, motion: Motion, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "atomic.bvh"

    def boom(src, dst):
        raise OSError("simulated disk error")

    monkeypatch.setattr(_io.os, "replace", boom)
    with pytest.raises(CameraFluxError, match="simulated disk error"):
        write_bvh(motion, out)

    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_bvh_turkish_and_space_path(tmp_path: Path, motion: Motion) -> None:
    out = tmp_path / "Türkçe klasör şekli ığİ" / "çıktı animasyon.bvh"
    write_bvh(motion, out)
    assert out.is_file()
    parsed = parse_bvh(out)
    assert parsed.frame_count == len(motion.rotations)

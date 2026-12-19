import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from camera_flux.pose._frames import LazyResampledFrames
from camera_flux.pose._timeline import (
    resample_boxes,
    resample_indices,
    resample_positions,
    resample_rotations,
    source_sample_positions,
    target_frame_count,
)
from camera_flux.types import Clip


def test_resample_indices_25_to_30_and_60_to_30():
    idx_25 = resample_indices(25, 25.0, 30.0)
    assert idx_25[0] == 0
    assert idx_25[-1] == 24
    assert np.all(np.diff(idx_25) >= 0)
    assert len(idx_25) == target_frame_count(25, 25.0, 30.0)

    idx_60 = resample_indices(61, 60.0, 30.0)
    assert len(idx_60) == 31
    assert np.array_equal(idx_60, np.arange(0, 61, 2))

    idx_30 = resample_indices(10, 30.0, 30.0)
    assert np.array_equal(idx_30, np.arange(10))


def test_resample_positions_linear():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    sample_pos = np.array([0.0, 0.5, 1.25, 2.0])
    out = resample_positions(pts, sample_pos)
    assert np.allclose(out[0], pts[0])
    assert np.allclose(out[1], [0.5, 1.0, 1.5])
    assert np.allclose(out[2], [1.5, 2.0, 2.5])
    assert np.allclose(out[3], pts[2])


def test_resample_rotations_slerp_geodesic():
    r0 = np.eye(3)
    r1 = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()
    mats = np.stack([r0, r1], axis=0)[:, None, :, :]  # (2, 1, 3, 3)
    out = resample_rotations(mats, np.array([0.0, 0.5, 1.0]))
    assert out.shape == (3, 1, 3, 3)
    expected_mid = Rotation.from_euler("y", 45.0, degrees=True).as_matrix()
    assert np.allclose(out[0, 0], r0, atol=1e-6)
    assert np.allclose(out[1, 0], expected_mid, atol=1e-6)
    assert np.allclose(out[2, 0], r1, atol=1e-6)
    assert np.allclose(out @ np.swapaxes(out, -1, -2), np.eye(3), atol=1e-6)
    assert (np.linalg.det(out) > 0).all()


def test_resample_single_frame_roundtrip():
    idx = resample_indices(1, 25.0, 30.0)
    assert np.array_equal(idx, np.array([0]))
    pos = source_sample_positions(1, 25.0, 1, 30.0)
    assert np.array_equal(pos, np.array([0.0]))
    rot = np.eye(3)[None, None, :, :]
    assert np.allclose(resample_rotations(rot, pos), rot)
    assert np.allclose(resample_positions(np.array([[1.0, 2.0, 3.0]]), pos), [[1.0, 2.0, 3.0]])


def test_resample_boxes_respects_visibility():
    boxes = np.array(
        [
            [0.0, 0.0, 10.0, 20.0],
            [10.0, 0.0, 20.0, 20.0],
            [999.0, 999.0, 1000.0, 1000.0],  # invisible garbage placeholder
            [30.0, 0.0, 40.0, 20.0],
        ],
        dtype=np.float32,
    )
    visible = np.array([True, True, False, True])
    out_b, out_v = resample_boxes(boxes, visible, np.array([0.5, 1.25, 1.75, 2.4]))
    # Between 0 and 1 (both visible): linear blend.
    assert out_v[0] is np.True_
    assert np.allclose(out_b[0], [5.0, 0.0, 15.0, 20.0])
    # 1.25 is closer to visible frame 1 -> keeps frame 1 box, never blends 999.
    assert out_v[1] is np.True_
    assert np.allclose(out_b[1], boxes[1])
    # 1.75 is closer to invisible frame 2 -> marked invisible.
    assert out_v[2] is np.False_
    # 2.4 is closer to invisible frame 2 -> marked invisible.
    assert out_v[3] is np.False_


def test_lazy_resampled_frames_streams_once_and_seeks():
    clip = Clip(
        path=pytest.importorskip("pathlib").Path("dummy.mp4"),
        width=4,
        height=2,
        fps=25.0,
        frame_count=5,
        source_path=pytest.importorskip("pathlib").Path("dummy.mp4"),
        source_width=4,
        source_height=2,
    )
    calls = []

    def fake_iter():
        calls.append("start")
        for i in range(5):
            yield np.full((2, 4, 3), i, dtype=np.uint8)

    with LazyResampledFrames(clip, frame_iter_factory=fake_iter, dst_fps=30.0) as frames:
        assert len(frames) == target_frame_count(5, 25.0, 30.0)
        # Forward sequential pass opens the iterator only once.
        seen = [int(f[0, 0, 0]) for f in frames]
        assert calls == ["start"]
        expected = resample_indices(5, 25.0, 30.0).tolist()
        assert seen == expected
        # Slicing forward from index 0 restarts once.
        batch = frames[0:3]
        assert [int(f[0, 0, 0]) for f in batch] == expected[0:3]
        assert len(calls) == 2
        # Negative index works.
        assert int(frames[-1][0, 0, 0]) == expected[-1]

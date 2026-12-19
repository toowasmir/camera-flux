from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from camera_flux.pose._convert import (
    fit_fixed_world_from_camera,
    smooth_depth_preserve_rays,
)
from camera_flux.pose._detect import detect_track_strided


def test_fit_fixed_world_from_camera_removes_yaw_drift():
    rng = np.random.default_rng(42)
    t_count = 30
    # True constant gravity-aligned world_from_camera (slight 6-deg tilt, Z-flip like OpenCV->world).
    r_true = Rotation.from_euler("x", 6.0, degrees=True).as_matrix() @ np.diag([-1.0, -1.0, 1.0])
    # Random body orientations in camera space.
    r_cam = Rotation.random(t_count, random_state=rng).as_matrix()
    # World orientations suffer +/- 15 deg yaw drift around +Y!
    yaw_angles = np.linspace(-15.0, 15.0, t_count)[:, None]
    yaw_drift = Rotation.from_euler("y", yaw_angles, degrees=True).as_matrix()
    r_world = yaw_drift @ r_true[None] @ r_cam

    g_cam = Rotation.from_matrix(r_cam).as_rotvec()
    g_wld = Rotation.from_matrix(r_world).as_rotvec()

    r_est = fit_fixed_world_from_camera(g_cam, g_wld)
    assert np.allclose(r_est @ r_est.T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(r_est), 1.0, atol=1e-10)
    # Gravity direction (+Y in world, expressed in camera space) matches r_true closely.
    assert np.allclose(r_est[1], r_true[1], atol=1e-3)


def test_smooth_depth_preserve_rays_keeps_2d_projection():
    rng = np.random.default_rng(0)
    t_count = 60
    z_true = np.full(t_count, 3.5)
    z_noisy = z_true + rng.normal(0.0, 0.12, size=t_count)
    x_ray = np.linspace(-0.2, 0.2, t_count)
    y_ray = np.linspace(-0.05, 0.05, t_count)
    transl = np.stack([x_ray * z_noisy, y_ray * z_noisy, z_noisy], axis=-1)

    smoothed = smooth_depth_preserve_rays(transl, fps=30.0, sigma_seconds=0.15)
    # Depth jitter drops substantially.
    assert np.std(smoothed[:, 2] - z_true) < np.std(z_noisy - z_true) * 0.5
    # 2D normalized rays (x/z, y/z) stay bit-identical to input.
    assert np.allclose(smoothed[:, 0] / smoothed[:, 2], transl[:, 0] / transl[:, 2], atol=1e-12)
    assert np.allclose(smoothed[:, 1] / smoothed[:, 2], transl[:, 1] / transl[:, 2], atol=1e-12)


def test_detect_track_strided_calls_every_nth_frame_and_interpolates():
    frame_count = 11
    frames = [np.zeros((100, 80, 3), dtype=np.uint8) for _ in range(frame_count)]
    calls = []

    class FakeDet:
        def detect(self, bgr):
            # Read frame index encoded in red channel (index 2 after RGB->BGR).
            idx = int(bgr[0, 0, 2])
            calls.append(idx)
            x0 = 10.0 + idx * 2.0
            return np.array([[x0, 20.0, x0 + 20.0, 80.0]], dtype=np.float32), np.array([0.9], dtype=np.float32)

    for i, f in enumerate(frames):
        f[0, 0, 0] = i

    res = detect_track_strided(frames, FakeDet(), stride=4)
    assert calls == [0, 4, 8, 10]
    assert res.boxes_xyxy.shape == (frame_count, 4)
    assert res.observed_primary.all()
    # Intermediate frames linearly interpolate tracked sample boxes exactly.
    assert np.allclose(res.boxes_xyxy[2], 0.5 * (res.boxes_xyxy[0] + res.boxes_xyxy[4]), atol=1e-4)
    assert np.allclose(res.boxes_xyxy[9], 0.5 * (res.boxes_xyxy[8] + res.boxes_xyxy[10]), atol=1e-4)
    assert np.isclose(res.boxes_xyxy[2, 0], 14.0, atol=0.5)
    assert np.isclose(res.boxes_xyxy[9, 0], 28.0, atol=0.5)
    assert res.selection_sources[0] == "primary_track"
    assert res.selection_sources[2] == "primary_interpolated"


def test_detect_track_strided_no_person_raises():
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(5)]

    class EmptyDet:
        def detect(self, _bgr):
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    with pytest.raises(ValueError, match="No person track"):
        detect_track_strided(frames, EmptyDet(), stride=2)


def test_lost_actor_leaves_and_returns_is_stitched():
    frame_count = 90
    frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(frame_count)]
    for i, f in enumerate(frames):
        f[0, 0, 0] = i

    class ReappearDet:
        def detect(self, bgr):
            idx = int(bgr[0, 0, 2])
            if idx < 25 or idx >= 65:
                # 40-frame absence forces ByteTrack (track_buffer=30) to issue a new ID.
                x0 = 200.0 if idx < 25 else 215.0
                return (
                    np.array([[x0, 100.0, x0 + 100.0, 320.0]], dtype=np.float32),
                    np.array([0.95], dtype=np.float32),
                )
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    with pytest.warns(UserWarning, match=r"2\.17s-2\.97s \(frames 65-89\)"):
        res = detect_track_strided(frames, ReappearDet(), stride=1, fps=30.0)

    assert res.observed_primary[:25].all()
    assert not res.observed_primary[25:65].any()
    assert res.observed_primary[65:].all()
    assert res.valid_span == (0, 89)
    assert np.all(res.boxes_xyxy[65:, 0] >= 200.0)


def test_lost_actor_longer_segment_after_gap_joins_earlier():
    # Reproduction 1: 30 fps, 300 frames; actor 0-59, gone 60-119, back 120-299.
    frame_count = 300
    frames = [np.zeros((480, 1200, 3), dtype=np.uint8) for _ in range(frame_count)]
    for i, f in enumerate(frames):
        f[0, 0, 0] = i % 256
        f[0, 1, 0] = i // 256

    class LaterPrimaryDet:
        def detect(self, bgr):
            idx = int(bgr[0, 0, 2]) + 256 * int(bgr[0, 1, 2])
            if idx < 60 or idx >= 120:
                return (
                    np.array([[300.0, 100.0, 400.0, 300.0]], dtype=np.float32),
                    np.array([0.95], dtype=np.float32),
                )
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    with pytest.warns(UserWarning, match=r"0\.00s-1\.97s \(frames 0-59\).*before"):
        res = detect_track_strided(frames, LaterPrimaryDet(), stride=1, fps=30.0)

    assert int(res.observed_primary.sum()) == 240
    assert res.observed_primary[:60].all()
    assert not res.observed_primary[60:120].any()
    assert res.observed_primary[120:].all()
    assert res.valid_span == (0, 299)


def test_unjoined_too_far_emits_combined_warning():
    # Reproduction 2: actor at x=300 in 0-179, back at x=900 in 240-299, height 200.
    frame_count = 300
    frames = [np.zeros((480, 1200, 3), dtype=np.uint8) for _ in range(frame_count)]
    for i, f in enumerate(frames):
        f[0, 0, 0] = i % 256
        f[0, 1, 0] = i // 256

    class FarReturnDet:
        def detect(self, bgr):
            idx = int(bgr[0, 0, 2]) + 256 * int(bgr[0, 1, 2])
            if idx < 180:
                return (
                    np.array([[250.0, 100.0, 350.0, 300.0]], dtype=np.float32),
                    np.array([0.95], dtype=np.float32),
                )
            if idx >= 240:
                return (
                    np.array([[850.0, 100.0, 950.0, 300.0]], dtype=np.float32),
                    np.array([0.95], dtype=np.float32),
                )
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    with pytest.warns(UserWarning, match=r"8\.00s-9\.97s \(frames 240-299\).*too far"):
        res = detect_track_strided(frames, FarReturnDet(), stride=1, fps=30.0)

    assert int(res.observed_primary.sum()) == 180
    assert res.observed_primary[:180].all()
    assert not res.observed_primary[180:].any()


def test_unjoined_overlap_after_gap_bystander_warns_and_ignores_short_or_covered():
    import warnings

    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    # Primary actor: frames 0-49 (ID 1).
    # Bystander near exit: frames 60-90 (ID 2) -> gets joined during gap.
    # Real return: frames 80-139 (ID 3) -> overlaps ID 2 (already joined) -> must warn!
    # Tiny detection during gap: frames 52-54 (ID 4, 3 frames) -> must be ignored.
    # Passer-by strictly while primary is visible: frames 10-30 (ID 5) -> must be ignored.
    n = 140
    per_sample: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(50):
        per_sample[t].append((np.array([200, 100, 300, 300], dtype=np.float32), 1, 0.9))
    for t in range(60, 91):
        per_sample[t].append((np.array([205, 100, 305, 300], dtype=np.float32), 2, 0.9))
    for t in range(80, 140):
        per_sample[t].append((np.array([210, 100, 310, 300], dtype=np.float32), 3, 0.9))
    for t in range(52, 55):
        per_sample[t].append((np.array([700, 100, 800, 300], dtype=np.float32), 4, 0.9))
    for t in range(10, 31):
        per_sample[t].append((np.array([900, 100, 980, 300], dtype=np.float32), 5, 0.9))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        accepted, ids = _stitch_lost_actor_tracks(per_sample, list(range(n)), primary_id=1, fps=30.0)

    assert ids == [1, 2]
    assert 80 in accepted and 100 not in accepted
    msgs = [str(w.message) for w in caught]
    unjoined_msgs = [m for m in msgs if "unjoined track" in m]
    assert len(unjoined_msgs) == 1
    assert "ID 3" in unjoined_msgs[0]
    assert "overlaps in time with an already joined segment" in unjoined_msgs[0]
    assert "ID 4" not in unjoined_msgs[0]
    assert "ID 5" not in unjoined_msgs[0]


def test_passerby_during_joined_segment_does_not_warn_repro_a_and_b():
    import warnings

    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    # Repro A: 300 frames @ 30 fps; actor x=300 in 0-59 (joined) and 120-299 (primary),
    # passer-by at x=900 in 20-49 (covered by joined segment).
    n = 300
    per_a: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(60):
        per_a[t].append((np.array([250, 100, 350, 300], dtype=np.float32), 1, 0.9))
    for t in range(120, 300):
        per_a[t].append((np.array([250, 100, 350, 300], dtype=np.float32), 2, 0.9))
    for t in range(20, 50):
        per_a[t].append((np.array([850, 100, 950, 300], dtype=np.float32), 3, 0.9))

    with warnings.catch_warnings(record=True) as caught_a:
        warnings.simplefilter("always")
        accepted_a, ids_a = _stitch_lost_actor_tracks(per_a, list(range(n)), primary_id=2, fps=30.0)
    assert ids_a == [2, 1]
    assert len(accepted_a) == 240
    assert not [str(w.message) for w in caught_a if "unjoined track" in str(w.message)]

    # Repro B: 300 frames @ 30 fps; actor x=300 in 0-179 (primary) and 240-299 (joined),
    # passer-by at x=900 in 250-289 (covered by joined segment).
    per_b: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(180):
        per_b[t].append((np.array([250, 100, 350, 300], dtype=np.float32), 1, 0.9))
    for t in range(240, 300):
        per_b[t].append((np.array([250, 100, 350, 300], dtype=np.float32), 2, 0.9))
    for t in range(250, 290):
        per_b[t].append((np.array([850, 100, 950, 300], dtype=np.float32), 3, 0.9))

    with warnings.catch_warnings(record=True) as caught_b:
        warnings.simplefilter("always")
        accepted_b, ids_b = _stitch_lost_actor_tracks(per_b, list(range(n)), primary_id=1, fps=30.0)
    assert ids_b == [1, 2]
    assert len(accepted_b) == 240
    assert not [str(w.message) for w in caught_b if "unjoined track" in str(w.message)]


def test_completely_overlapped_return_during_joined_bystander_still_warns():
    import warnings

    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    # Primary actor 0-49 (ID 1); bystander 60-110 (ID 2) joined during gap;
    # real return 70-95 (ID 3) completely inside ID 2 and matching primary edge.
    n = 120
    per_sample: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(50):
        per_sample[t].append((np.array([200, 100, 300, 300], dtype=np.float32), 1, 0.9))
    for t in range(60, 111):
        per_sample[t].append((np.array([205, 100, 305, 300], dtype=np.float32), 2, 0.9))
    for t in range(70, 96):
        per_sample[t].append((np.array([210, 100, 310, 300], dtype=np.float32), 3, 0.9))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, ids = _stitch_lost_actor_tracks(per_sample, list(range(n)), primary_id=1, fps=30.0)

    assert ids == [1, 2]
    unjoined_msgs = [str(w.message) for w in caught if "unjoined track" in str(w.message)]
    assert len(unjoined_msgs) == 1
    assert "ID 3" in unjoined_msgs[0]
    assert "overlaps in time with an already joined segment" in unjoined_msgs[0]


def test_nearest_sample_searchsorted_matches_argmin_ties():
    from camera_flux.pose._detect import _nearest_sample_indices

    idx_arr = np.array([0, 4, 10, 11, 19], dtype=np.int64)
    all_t = np.arange(25, dtype=np.float64)
    expected = np.argmin(np.abs(all_t[:, None] - idx_arr[None, :]), axis=1)
    actual = _nearest_sample_indices(all_t, idx_arr)
    assert np.array_equal(actual, expected)


def test_overlapping_second_person_is_never_joined():
    frame_count = 90
    frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(frame_count)]
    for i, f in enumerate(frames):
        f[0, 0, 0] = i

    class TwoPeopleDet:
        def detect(self, bgr):
            idx = int(bgr[0, 0, 2])
            boxes, scores = [], []
            if idx < 50:
                # Primary actor (larger area: 120x260) on the left.
                boxes.append([100.0, 100.0, 220.0, 360.0])
                scores.append(0.95)
            if idx >= 20:
                # Second person overlaps frames 20..49 and stays afterwards.
                boxes.append([250.0, 120.0, 340.0, 360.0])
                scores.append(0.95)
            return (
                np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                np.asarray(scores, dtype=np.float32),
            )

    with pytest.warns(UserWarning, match=r"overlaps in time with an already joined segment"):
        res = detect_track_strided(frames, TwoPeopleDet(), stride=1, fps=30.0)
    assert res.observed_primary[:50].all()
    assert not res.observed_primary[50:].any()

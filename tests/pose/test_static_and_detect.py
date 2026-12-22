import re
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


def test_lost_actor_leaves_and_returns_is_stitched(caplog):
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

    caplog.set_level("INFO")
    res = detect_track_strided(frames, ReappearDet(), stride=1, fps=30.0)
    assert re.search(r"2\.17s-2\.97s \(frames 65-89\)", caplog.text)

    assert res.observed_primary[:25].all()
    assert not res.observed_primary[25:65].any()
    assert res.observed_primary[65:].all()
    assert res.valid_span == (0, 89)
    assert np.all(res.boxes_xyxy[65:, 0] >= 200.0)


def test_lost_actor_longer_segment_after_gap_joins_earlier(caplog):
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

    caplog.set_level("INFO")
    res = detect_track_strided(frames, LaterPrimaryDet(), stride=1, fps=30.0)
    assert re.search(r"0\.00s-1\.97s \(frames 0-59\).*before", caplog.text)

    assert int(res.observed_primary.sum()) == 240
    assert res.observed_primary[:60].all()
    assert not res.observed_primary[60:120].any()
    assert res.observed_primary[120:].all()
    assert res.valid_span == (0, 299)


def test_unjoined_too_far_emits_combined_warning(caplog):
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

    caplog.set_level("INFO")
    res = detect_track_strided(frames, FarReturnDet(), stride=1, fps=30.0)
    assert re.search(r"8\.00s-9\.97s \(frames 240-299\).*too far", caplog.text)

    assert int(res.observed_primary.sum()) == 180
    assert res.observed_primary[:180].all()
    assert not res.observed_primary[180:].any()


def test_unjoined_overlap_after_gap_bystander_warns_and_ignores_short_or_covered(caplog):
    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    # Primary actor: frames 0-49 (ID 1).
    # Bystander near exit: frames 60-90 (ID 2) -> gets joined during gap.
    # Real return overlapping bystander nearby (IoU ~0.25, NOT duplicate): frames 80-139 (ID 3) -> must warn!
    # Tiny detection during gap: frames 52-54 (ID 4, 3 frames) -> must be ignored.
    # Passer-by strictly while primary is visible: frames 10-30 (ID 5) -> must be ignored.
    n = 140
    per_sample: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(50):
        per_sample[t].append((np.array([200, 100, 300, 300], dtype=np.float32), 1, 0.9))
    for t in range(60, 91):
        per_sample[t].append((np.array([205, 100, 305, 300], dtype=np.float32), 2, 0.9))
    for t in range(80, 140):
        per_sample[t].append((np.array([265, 100, 365, 300], dtype=np.float32), 3, 0.9))
    for t in range(52, 55):
        per_sample[t].append((np.array([700, 100, 800, 300], dtype=np.float32), 4, 0.9))
    for t in range(10, 31):
        per_sample[t].append((np.array([900, 100, 980, 300], dtype=np.float32), 5, 0.9))

    caplog.set_level("INFO")
    caplog.clear()
    accepted, ids = _stitch_lost_actor_tracks(per_sample, list(range(n)), primary_id=1, fps=30.0)
    caught = caplog.records[:]

    assert ids == [1, 2]
    assert 80 in accepted and 100 not in accepted
    msgs = [r.getMessage() for r in caught]
    unjoined_msgs = [m for m in msgs if "unjoined track" in m]
    assert len(unjoined_msgs) == 1
    assert "ID 3" in unjoined_msgs[0]
    assert "overlaps in time with an already joined segment" in unjoined_msgs[0]
    assert "ID 4" not in unjoined_msgs[0]
    assert "ID 5" not in unjoined_msgs[0]


def test_passerby_during_joined_segment_does_not_warn_repro_a_and_b(caplog):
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

    caplog.set_level("INFO")
    caplog.clear()
    accepted_a, ids_a = _stitch_lost_actor_tracks(per_a, list(range(n)), primary_id=2, fps=30.0)
    caught_a = caplog.records[:]
    assert ids_a == [2, 1]
    assert len(accepted_a) == 240
    assert not [r.getMessage() for r in caught_a if "unjoined track" in r.getMessage()]

    # Repro B: 300 frames @ 30 fps; actor x=300 in 0-179 (primary) and 240-299 (joined),
    # passer-by at x=900 in 250-289 (covered by joined segment).
    per_b: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(180):
        per_b[t].append((np.array([250, 100, 350, 300], dtype=np.float32), 1, 0.9))
    for t in range(240, 300):
        per_b[t].append((np.array([250, 100, 350, 300], dtype=np.float32), 2, 0.9))
    for t in range(250, 290):
        per_b[t].append((np.array([850, 100, 950, 300], dtype=np.float32), 3, 0.9))

    caplog.set_level("INFO")
    caplog.clear()
    accepted_b, ids_b = _stitch_lost_actor_tracks(per_b, list(range(n)), primary_id=1, fps=30.0)
    caught_b = caplog.records[:]
    assert ids_b == [1, 2]
    assert len(accepted_b) == 240
    assert not [r.getMessage() for r in caught_b if "unjoined track" in r.getMessage()]


def test_completely_overlapped_return_during_joined_bystander_still_warns(caplog):
    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    # Primary actor 0-49 (ID 1); bystander 60-110 (ID 2) joined during gap;
    # nearby return 70-95 (ID 3) inside ID 2 with IoU ~0.25 (not duplicate) matching primary edge.
    n = 120
    per_sample: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(50):
        per_sample[t].append((np.array([200, 100, 300, 300], dtype=np.float32), 1, 0.9))
    for t in range(60, 111):
        per_sample[t].append((np.array([205, 100, 305, 300], dtype=np.float32), 2, 0.9))
    for t in range(70, 96):
        per_sample[t].append((np.array([265, 100, 365, 300], dtype=np.float32), 3, 0.9))

    caplog.set_level("INFO")
    caplog.clear()
    _, ids = _stitch_lost_actor_tracks(per_sample, list(range(n)), primary_id=1, fps=30.0)
    caught = caplog.records[:]

    assert ids == [1, 2]
    unjoined_msgs = [r.getMessage() for r in caught if "unjoined track" in r.getMessage()]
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


def test_duplicate_overlapping_track_fills_only_missing_frames(caplog):
    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    # Mirrors cit: primary ID 2 covers 5..14 and 33..89; duplicate ID 3 covers 6..41.
    n = 90
    per_sample: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    primary_box = np.array([250, 100, 370, 340], dtype=np.float32)
    dup_box = np.array([255, 104, 375, 342], dtype=np.float32)  # high IoU > 0.85
    for t in list(range(5, 15)) + list(range(33, 90)):
        per_sample[t].append((primary_box, 2, 0.9))
    for t in range(6, 42):
        per_sample[t].append((dup_box, 3, 0.9))

    caplog.set_level("INFO")
    caplog.clear()
    accepted, ids = _stitch_lost_actor_tracks(per_sample, list(range(n)), primary_id=2, fps=30.0)
    caught = caplog.records[:]

    assert ids == [2, 3]
    assert all(t in accepted for t in range(5, 90))
    # Existing primary detections must NOT be overwritten.
    assert np.array_equal(accepted[10], primary_box)
    assert np.array_equal(accepted[35], primary_box)
    # Missing frames MUST use duplicate track boxes.
    assert np.array_equal(accepted[20], dup_box)
    merged = [r.getMessage() for r in caught if "second track of the actor" in r.getMessage()]
    assert len(merged) == 1
    assert "filled 18 frame(s)" in merged[0]


def test_two_people_crossing_side_by_side_or_gap_bystander_never_merged():
    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    # 1. Crossing: A moves left->right (missing 28..35), B moves right->left.
    n = 60
    per_cross: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(n):
        xa = 100.0 + t * 8.0
        xb = 500.0 - t * 8.0
        if not (28 <= t <= 35):
            per_cross[t].append((np.array([xa, 100, xa + 80, 300], np.float32), 1, 0.9))
        per_cross[t].append((np.array([xb, 100, xb + 80, 300], np.float32), 2, 0.9))
    acc_c, ids_c = _stitch_lost_actor_tracks(per_cross, list(range(n)), primary_id=1, fps=30.0)
    assert ids_c == [1] and 30 not in acc_c

    # 2. Side by side with IoU ~0.30 (width 100, shifted 54 -> overlap 46 / 154 = 0.299).
    per_side: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in range(n):
        if not (20 <= t <= 35):
            per_side[t].append((np.array([200, 100, 300, 300], np.float32), 1, 0.9))
        per_side[t].append((np.array([254, 100, 354, 300], np.float32), 2, 0.9))
    acc_s, ids_s = _stitch_lost_actor_tracks(per_side, list(range(n)), primary_id=1, fps=30.0)
    assert ids_s == [1] and 25 not in acc_s

    # 3. Bystander walking strictly through an internal gap (0 common frames).
    per_gap: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    for t in list(range(0, 15)) + list(range(45, 60)):
        per_gap[t].append((np.array([300, 100, 400, 300], np.float32), 1, 0.9))
    for t in range(16, 44):
        x = 50.0 + (t - 16) * 20.0
        per_gap[t].append((np.array([x, 100, x + 100, 300], np.float32), 2, 0.9))
    acc_g, ids_g = _stitch_lost_actor_tracks(per_gap, list(range(n)), primary_id=1, fps=30.0)
    assert ids_g == [1] and 30 not in acc_g


def test_contained_upper_vs_full_body_duplicate_is_merged(caplog):
    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    # Mirrors real cit k=6 and k=41: primary ID 2 sees upper body above fence,
    # duplicate ID 3 sees full body including legs behind slats.
    n = 50
    per_sample: list[list[tuple[np.ndarray, int, float]]] = [[] for _ in range(n)]
    b2_k6 = np.array([137.5, 132.6, 329.6, 287.0], np.float32)
    b3_k6 = np.array([131.3, 143.0, 329.6, 482.3], np.float32)
    b2_k41 = np.array([267.2, 99.4, 438.7, 282.5], np.float32)
    b3_k41 = np.array([269.9, 99.0, 458.3, 483.5], np.float32)
    for t in range(6, 18):
        per_sample[t].append((b2_k6, 2, 0.9))
    per_sample[40].append((b2_k41, 2, 0.9))
    per_sample[41].append((b2_k41, 2, 0.9))
    for t in range(42, 50):
        per_sample[t].append((b2_k41, 2, 0.9))
    per_sample[6].append((b3_k6, 3, 0.9))
    per_sample[41].append((b3_k41, 3, 0.9))
    walk = {t: b3_k6 + (b3_k41 - b3_k6) * np.float32((t - 6) / 35) for t in range(18, 40)}
    for t, box in walk.items():
        per_sample[t].append((box, 3, 0.9))

    caplog.set_level("INFO")
    caplog.clear()
    acc, ids = _stitch_lost_actor_tracks(per_sample, list(range(n)), primary_id=2, fps=30.0)
    caught = caplog.records[:]

    assert ids == [2, 3]
    assert np.array_equal(acc[6], b2_k6)
    assert np.array_equal(acc[41], b2_k41)
    assert np.array_equal(acc[25], walk[25])
    assert all(t in acc for t in range(6, 50))
    assert any("second track of the actor" in r.getMessage() for r in caught)


def _tracks(n, actor, other):
    """``actor``/``other`` map frame -> left edge of a 100 x 200 box."""
    per_sample = [[] for _ in range(n)]
    for tid, obs in ((1, actor), (2, other)):
        for t, x in obs.items():
            per_sample[t].append((np.array([x, 100, x + 100, 300], np.float32), tid, 0.9))
    return per_sample


def _filled(per_sample, actor):
    from camera_flux.pose._detect import _stitch_lost_actor_tracks

    accepted, _ = _stitch_lost_actor_tracks(
        per_sample, list(range(len(per_sample))), primary_id=1, fps=30.0
    )
    return sorted(set(accepted) - set(actor))


def test_bystander_overlapping_briefly_then_walking_off_is_not_adopted():
    actor = {t: 200 for t in range(30)} | {t: 200 for t in range(90, 120)}
    bystander = {t: 200 + 8 * max(0, t - 29) for t in range(28, 90)}
    assert _filled(_tracks(120, actor, bystander), actor) == []
    # The same when the actor never comes back.
    actor = {t: 200 for t in range(30)}
    assert _filled(_tracks(90, actor, bystander), actor) == []


def test_second_track_that_jumps_away_is_cut_at_the_jump():
    actor = {t: 200 for t in range(30)}
    other = {t: 200 for t in range(5, 45)} | {t: 800 for t in range(45, 70)}
    assert _filled(_tracks(70, actor, other), actor) == list(range(30, 45))
    # With only a moment in common nothing is filled: the far end is not confirmed.
    other = {t: 200 for t in range(28, 45)} | {t: 800 for t in range(45, 70)}
    assert _filled(_tracks(70, actor, other), actor) == []


def test_second_track_does_not_bridge_frames_it_did_not_see():
    actor = {t: 200 for t in range(30)}
    other = {t: 200 for t in range(10, 30)} | {t: 200 for t in range(60, 70)}
    assert _filled(_tracks(70, actor, other), actor) == []


def test_overlapping_second_person_is_never_joined(caplog):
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

    caplog.set_level("INFO")
    res = detect_track_strided(frames, TwoPeopleDet(), stride=1, fps=30.0)
    assert re.search(r"overlaps in time with an already joined segment", caplog.text)
    assert res.observed_primary[:50].all()
    assert not res.observed_primary[50:].any()

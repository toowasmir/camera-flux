import numpy as np
import pytest

from camera_flux.pose._floor import (
    LEFT_FOOT_JOINTS,
    RIGHT_FOOT_JOINTS,
    contact_mask_from_logits,
    estimate_floor_height,
    remove_floor_drift,
)


def _make_synthetic_walk_with_drift_and_jump(fps: float = 30.0, seconds: float = 12.0):
    """Build (T, 77, 3) joints with slow floor drift, a 0.45 m jump, and a false contact."""
    t_count = int(round(fps * seconds))
    times = np.arange(t_count, dtype=np.float64) / fps
    # Slow drift: starts at +0.18 m, sinks smoothly to +0.02 m with gentle wave.
    drift = 0.18 - 0.16 * (times / seconds) + 0.02 * np.sin(2.0 * np.pi * times / 6.0)

    jp = np.zeros((t_count, 77, 3), dtype=np.float64)
    jp[:, 0, 1] = 1.0 + drift  # hips
    # True height of soles above the true floor (0 while planted).
    sole_above_floor = np.zeros(t_count, dtype=np.float64)
    jump_start = int(round(5.0 * fps))
    jump_end = int(round(5.7 * fps))
    jump_u = np.linspace(0.0, 1.0, jump_end - jump_start)
    sole_above_floor[jump_start:jump_end] = 0.45 * np.sin(np.pi * jump_u)

    contact = np.ones((t_count, 2), dtype=bool)
    contact[jump_start:jump_end, :] = False
    # Inject a brief false-contact outlier right at the peak of the jump.
    mid_jump = (jump_start + jump_end) // 2
    contact[mid_jump, 0] = True

    for j in LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS:
        offset = 0.0 if j in (71, 76) else 0.04
        jp[:, j, 1] = sole_above_floor + drift + offset
    root = jp[:, 0, :].copy()
    return jp, root, contact, drift, sole_above_floor, (jump_start, jump_end)


def test_remove_floor_drift_preserves_jump_and_tracks_slow_drift():
    fps = 30.0
    jp, root, contact, drift, sole_above_floor, (js, je) = (
        _make_synthetic_walk_with_drift_and_jump(fps=fps)
    )
    jp_corr, root_corr, floor = remove_floor_drift(jp, root, contact, fps, sigma_seconds=0.5)

    # Estimated floor closely tracks true slow drift everywhere, including across the jump.
    assert np.max(np.abs(floor - drift)) < 0.025
    # Root Y moved by exact same amount as joint Y.
    assert np.allclose(root_corr[:, 1], jp_corr[:, 0, 1])

    # Planted soles stay within 2 cm of y = 0 (excluding the injected false contact frame).
    planted_mask = contact.any(axis=1)
    planted_mask[js:je] = False
    planted_sole_y = jp_corr[planted_mask][:, LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS, 1].min(axis=-1)
    assert np.percentile(np.abs(planted_sole_y), 95) < 0.02

    # Real jump peak survives (> 0.42 m out of 0.45 m true peak).
    jump_peak = jp_corr[js:je, LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS, 1].min(axis=-1).max()
    assert jump_peak > 0.42


def test_floor_height_without_any_contact_is_constant():
    jp = np.zeros((20, 77, 3), dtype=np.float64)
    jp[:, :, 1] = np.linspace(0.5, 1.0, 20)[:, None]
    no_contact = np.zeros((20, 2), dtype=bool)
    floor = estimate_floor_height(jp, no_contact, fps=30.0)
    assert np.allclose(floor, 0.5)


def test_contact_mask_from_logits():
    logits = np.array(
        [
            [-1.0, 0.5, -0.2, -0.1, 1.0, 1.0],
            [-1.0, -0.5, 0.2, -0.1, -1.0, -1.0],
            [-1.0, -0.5, -0.2, -0.1, 2.0, 2.0],
        ]
    )
    mask = contact_mask_from_logits(logits)
    assert mask.tolist() == [[True, False], [False, True], [False, False]]


def test_floor_height_bridges_long_gap_linearly():
    fps = 30.0
    t_count = 360  # 12 s: 3 s contact at 0.0 m, 6 s gap, 3 s contact at 0.30 m
    jp = np.zeros((t_count, 77, 3), dtype=np.float64)
    contact = np.zeros((t_count, 2), dtype=bool)
    contact[:90, :] = True
    contact[270:, :] = True
    for j in LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS:
        jp[:90, j, 1] = 0.0
        jp[90:270, j, 1] = 0.8  # lifted / sitting / long jump
        jp[270:, j, 1] = 0.30

    floor = estimate_floor_height(jp, contact, fps=fps, sigma_seconds=0.35)
    assert np.allclose(floor[:90], 0.0, atol=1e-4)
    assert np.allclose(floor[270:], 0.30, atol=1e-4)
    # Gap must be strictly linear with zero step (constant first derivative).
    gap_curve = floor[89:271]
    expected_line = np.linspace(0.0, 0.30, len(gap_curve))
    assert np.allclose(gap_curve, expected_line, atol=1e-4)
    assert np.max(np.abs(np.diff(gap_curve, n=2))) < 1e-6


def test_floor_height_10min_linear_memory():
    import time
    import tracemalloc

    t_count = 18000  # 10 min at 30 fps
    drift = np.linspace(0.20, 0.02, t_count, dtype=np.float64)
    jp = np.zeros((t_count, 77, 3), dtype=np.float64)
    jp[:, LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS, 1] = drift[:, None]
    contact = np.ones((t_count, 2), dtype=bool)

    tracemalloc.start()
    t0 = time.perf_counter()
    floor = estimate_floor_height(jp, contact, fps=30.0, sigma_seconds=0.35)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 200 * 1024 * 1024, f"peak memory {peak / 1024**2:.1f} MiB exceeded 200 MiB"
    assert elapsed < 5.0, f"took {elapsed:.2f}s"
    assert np.allclose(floor, drift, atol=1e-3)


def test_abrupt_step_up_after_jump_is_not_flattened_as_floor_drift():
    """Landing on a raised bank (~0.48 m) must stay elevated, not be pulled to the floor."""
    fps = 30.0
    t_count = 95  # about 3.2 s, like a jump clip that ends on the raised bank
    jp = np.zeros((t_count, 77, 3), dtype=np.float64)
    contact = np.zeros((t_count, 2), dtype=bool)
    jump_start, jump_end = 55, 78
    platform = 0.48

    contact[:jump_start, :] = True
    contact[jump_end:, :] = True
    for j in LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS:
        offset = 0.0 if j in (71, 76) else 0.04
        jp[:jump_start, j, 1] = offset
        jp[jump_start:jump_end, j, 1] = 0.8 + offset
        jp[jump_end:, j, 1] = platform + offset
    root = jp[:, 0, :].copy()

    jp_corr, root_corr, floor = remove_floor_drift(
        jp, root, contact, fps, sigma_seconds=0.2, sole_clearance_m=0.008
    )

    assert np.max(np.abs(floor[:jump_start])) < 0.01
    assert floor[jump_end:].max() < 0.12  # only slow drift allowed, not the 0.48 m bank
    landing_sole = jp_corr[jump_end:, LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS, 1].min(axis=-1)
    assert np.median(landing_sole) > 0.36
    assert np.allclose(root_corr[:, 1], jp_corr[:, 0, 1])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 0.0, -0.1])
def test_floor_rejects_non_finite_or_non_positive_params(bad):
    jp = np.zeros((4, 77, 3), dtype=np.float64)
    contact = np.ones((4, 2), dtype=bool)
    with pytest.raises(ValueError):
        estimate_floor_height(jp, contact, fps=30.0, max_rise_m_s=bad)
    with pytest.raises(ValueError):
        estimate_floor_height(jp, contact, fps=bad)

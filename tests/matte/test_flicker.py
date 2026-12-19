"""Unit tests for optical-flow flicker reduction (0C-matte section 5)."""

import numpy as np

from camera_flux.matte.flicker import FlickerConfig, FlickerFilter
from camera_flux.matte.trimap import TRIMAP_BG, TRIMAP_FG, TRIMAP_UNKNOWN, make_trimap


def _make_moving_frame(center_x: float, center_y: float, height: int = 200, width: int = 240):
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    dist = np.hypot(xx - center_x, yy - center_y)
    gt_alpha = np.clip((45.0 - dist) / 10.0 + 0.5, 0.0, 1.0).astype(np.float32)

    # Textured background and foreground so optical flow has clear structure to track.
    fg = np.stack([
        0.20 + 0.10 * np.sin((xx - center_x) / 6.0),
        0.55 + 0.10 * np.cos((yy - center_y) / 7.0),
        0.30 + 0.08 * np.sin((xx - center_x + yy - center_y) / 9.0),
    ], axis=-1).astype(np.float32)
    bg = np.stack([
        0.75 + 0.05 * np.sin(xx / 15.0),
        0.75 + 0.05 * np.cos(yy / 15.0),
        np.full((height, width), 0.80, dtype=np.float32),
    ], axis=-1).astype(np.float32)

    rgb = np.clip(np.round((gt_alpha[..., None] * fg + (1.0 - gt_alpha[..., None]) * bg) * 255.0), 0, 255).astype(np.uint8)
    mask = (gt_alpha > 0.5).astype(np.uint8)
    trimap, _ = make_trimap(mask)
    return rgb, gt_alpha, trimap


def test_flicker_moving_clip_does_not_raise_error():
    """Verify flow direction (t -> t-1) works on a moving clip without increasing alpha error."""
    flt = FlickerFilter(FlickerConfig(beta=0.5, sigma=0.08))
    rng = np.random.default_rng(123)

    raw_errors = []
    smooth_errors = []

    for t in range(10):
        cx = 70.0 + t * 8.0  # 8 px/frame horizontal motion
        rgb, gt_alpha, trimap = _make_moving_frame(cx, 100.0)
        unk = trimap == TRIMAP_UNKNOWN

        # Add small temporal jitter inside unknown band only.
        noisy_alpha = gt_alpha.copy()
        jitter = rng.normal(0.0, 0.04, size=gt_alpha.shape).astype(np.float32)
        noisy_alpha[unk] = np.clip(gt_alpha[unk] + jitter[unk], 0.0, 1.0)

        smoothed = flt.apply(rgb, noisy_alpha, trimap)

        # Sure-FG and sure-BG must stay untouched.
        assert np.all(smoothed[trimap == TRIMAP_FG] == noisy_alpha[trimap == TRIMAP_FG])
        assert np.all(smoothed[trimap == TRIMAP_BG] == noisy_alpha[trimap == TRIMAP_BG])

        if t >= 1:
            raw_errors.append(float(np.mean(np.abs(noisy_alpha[unk] - gt_alpha[unk]))))
            smooth_errors.append(float(np.mean(np.abs(smoothed[unk] - gt_alpha[unk]))))

    mean_raw = float(np.mean(raw_errors))
    mean_smooth = float(np.mean(smooth_errors))
    print(f"flicker moving-clip unknown-band MAE vs GT: raw={mean_raw:.5f}, smoothed={mean_smooth:.5f}")
    assert mean_smooth <= mean_raw


def test_flicker_noisy_static_clip_lowers_frame_diff():
    flt = FlickerFilter(FlickerConfig(beta=0.5, sigma=0.08))
    rgb, gt_alpha, trimap = _make_moving_frame(120.0, 100.0)
    unk = trimap == TRIMAP_UNKNOWN
    rng = np.random.default_rng(7)

    raw_frames = []
    smooth_frames = []
    for _ in range(12):
        noisy = gt_alpha.copy()
        noisy[unk] = np.clip(gt_alpha[unk] + rng.normal(0.0, 0.025, size=gt_alpha.shape).astype(np.float32)[unk], 0.0, 1.0)
        smoothed = flt.apply(rgb, noisy, trimap)
        raw_frames.append(noisy)
        smooth_frames.append(smoothed)

    raw_mad = float(np.mean([np.mean(np.abs(raw_frames[t][unk] - raw_frames[t - 1][unk])) for t in range(1, len(raw_frames))]))
    smooth_mad = float(np.mean([np.mean(np.abs(smooth_frames[t][unk] - smooth_frames[t - 1][unk])) for t in range(1, len(smooth_frames))]))
    print(f"flicker static-clip unknown-band MAD: raw={raw_mad:.5f}, smoothed={smooth_mad:.5f} (reduction={(1 - smooth_mad / raw_mad) * 100:.1f}%)")
    assert smooth_mad < raw_mad * 0.7


def test_flicker_resets_on_empty_mask_and_cut():
    flt = FlickerFilter()
    rgb, gt_alpha, trimap = _make_moving_frame(120.0, 100.0)
    _ = flt.apply(rgb, gt_alpha, trimap)

    # Empty mask resets state -> next frame returns unblended alpha.
    empty_tri = np.zeros_like(trimap)
    empty_alpha = np.zeros_like(gt_alpha)
    _ = flt.apply(rgb, empty_alpha, empty_tri)
    assert flt._prev_alpha is None

    # Re-seed with all-1 unknown band, then trigger a hard scene cut.
    _ = flt.apply(rgb, gt_alpha, trimap)
    inverted_rgb = 255 - rgb
    modified = np.clip(gt_alpha * 0.5, 0.0, 1.0)
    out = flt.apply(inverted_rgb, modified, trimap)
    assert np.allclose(out, modified)

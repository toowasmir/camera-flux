"""Unit tests for the guided-filter edge refiner and lazy ViTMatte loader."""

import sys

import cv2
import numpy as np
import pytest

from camera_flux.matte.refiners import GuidedRefiner, check_vitmatte_weights
from camera_flux.matte.trimap import TRIMAP_BG, TRIMAP_FG, TRIMAP_UNKNOWN, make_trimap
from camera_flux.types import CameraFluxError


def _synthetic_soft_portrait(height: int = 360, width: int = 360, noise_std: float = 0.0):
    """Build a synthetic RGB composite with a known soft alpha (soft edge + fine hair strands)."""
    yy, xx = np.mgrid[:height, :width].astype(np.float32)

    # Soft circular torso/head alpha with feathered boundary.
    dist = np.hypot(xx - 180.0, yy - 180.0)
    alpha = np.clip((90.0 - dist) / 14.0 + 0.5, 0.0, 1.0)

    # Add wispy semi-transparent hair-like strands radiating into the background.
    for angle in np.linspace(-2.6, -0.5, 11):
        ca, sa = np.cos(angle), np.sin(angle)
        dx = xx - 180.0
        dy = yy - 180.0
        along = dx * ca + dy * sa
        perp = np.abs(-dx * sa + dy * ca - 6.0 * np.sin(along / 22.0))
        in_len = (along >= 70.0) & (along <= 118.0)
        taper = np.clip(1.0 - (along - 70.0) / 48.0, 0.0, 1.0)
        strand = np.where(in_len, np.exp(-(perp**2) / (2.0 * 1.8**2)) * (0.35 + 0.65 * taper), 0.0)
        alpha = np.maximum(alpha, strand)

    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)

    # Rich foreground (dark brown hair / warm clothing) over a plain light cool wall.
    fg = np.empty((height, width, 3), dtype=np.float32)
    fg[..., 0] = 0.22 + 0.08 * np.sin(xx / 35.0)
    fg[..., 1] = 0.14 + 0.05 * np.cos(yy / 40.0)
    fg[..., 2] = 0.10

    bg = np.empty((height, width, 3), dtype=np.float32)
    bg[..., 0] = 0.78 + 0.03 * (yy / height)
    bg[..., 1] = 0.82
    bg[..., 2] = 0.86

    comp = alpha[..., None] * fg + (1.0 - alpha[..., None]) * bg
    if noise_std > 0:
        rng = np.random.default_rng(42)
        comp = comp + rng.normal(0.0, noise_std, size=comp.shape).astype(np.float32)
    rgb = np.clip(np.round(comp * 255.0), 0, 255).astype(np.uint8)

    # Simulate a coarse SAM-like hard binary mask quantized on a lower grid.
    small = cv2.resize((alpha > 0.5).astype(np.uint8), (width // 8, height // 8), interpolation=cv2.INTER_AREA)
    hard_mask = cv2.resize((small > 0).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return rgb, hard_mask, alpha


def test_guided_filter_beats_hard_mask_on_soft_alpha():
    rgb, hard_mask, gt_alpha = _synthetic_soft_portrait()
    trimap, radii = make_trimap(hard_mask)
    assert radii is not None

    refiner = GuidedRefiner()
    pred = refiner.refine(rgb, hard_mask, trimap, band_radius=radii.r_out)

    assert pred.dtype == np.float32
    assert pred.shape == gt_alpha.shape
    assert np.isfinite(pred).all()
    assert pred.min() >= 0.0 and pred.max() <= 1.0

    # Must leave sure-FG and sure-BG untouched.
    assert np.all(pred[trimap == TRIMAP_FG] == 1.0)
    assert np.all(pred[trimap == TRIMAP_BG] == 0.0)

    unk = trimap == TRIMAP_UNKNOWN
    hard_mae = float(np.mean(np.abs(hard_mask.astype(np.float32)[unk] - gt_alpha[unk])))
    guided_mae = float(np.mean(np.abs(pred[unk] - gt_alpha[unk])))
    print(f"guided_filter clean unknown-band MAE: hard={hard_mae:.4f}, guided={guided_mae:.4f}")
    assert guided_mae < hard_mae * 0.5


def test_guided_filter_beats_hard_mask_with_sensor_noise():
    rgb, hard_mask, gt_alpha = _synthetic_soft_portrait(noise_std=0.015)
    trimap, radii = make_trimap(hard_mask)
    assert radii is not None

    pred = GuidedRefiner().refine(rgb, hard_mask, trimap, band_radius=radii.r_out)
    unk = trimap == TRIMAP_UNKNOWN
    hard_mae = float(np.mean(np.abs(hard_mask.astype(np.float32)[unk] - gt_alpha[unk])))
    guided_mae = float(np.mean(np.abs(pred[unk] - gt_alpha[unk])))
    print(f"guided_filter noisy unknown-band MAE: hard={hard_mae:.4f}, guided={guided_mae:.4f}")
    assert guided_mae < hard_mae * 0.6


def test_guided_does_not_import_vitmatte():
    sys.modules.pop("transformers.models.vitmatte.modeling_vitmatte", None)
    rgb, hard_mask, _ = _synthetic_soft_portrait(height=160, width=160)
    trimap, radii = make_trimap(hard_mask)
    _ = GuidedRefiner().refine(rgb, hard_mask, trimap, band_radius=radii.r_out if radii else None)
    assert "transformers.models.vitmatte.modeling_vitmatte" not in sys.modules


def test_missing_vitmatte_weights_raises(tmp_path):
    with pytest.raises(CameraFluxError, match="ViTMatte-S"):
        check_vitmatte_weights(tmp_path)

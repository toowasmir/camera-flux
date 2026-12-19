"""Trimap generation from a binary actor mask (0C-matte section 4)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

TRIMAP_BG = 0
TRIMAP_UNKNOWN = 128
TRIMAP_FG = 255


@dataclass(frozen=True)
class TrimapConfig:
    """Trimap radii and motion widening, tuned on a real dance clip.

    Adjusted from the starting fractions in docs/research/0C-matte.md section 4.1
    to avoid wide halos on low-contrast clothing and hair. All values live here.
    """

    # Minimum radii (inner lower bound = 8 px from SAM 2's 256x256 logit grid on 1080p)
    min_r_in: int = 8
    min_r_out: int = 10
    min_r_out_hair: int = 16

    # Fractions of actor bounding-box height H (tuned on test_dance.mp4 to avoid wide halos)
    inner_frac: float = 0.008
    outer_frac: float = 0.014
    hair_outer_frac: float = 0.024

    # Upper region treated as head/hair band (fraction of H below bbox y_min)
    hair_region_frac: float = 0.25
    hair_feather_px: int = 12

    # Fast-motion band widening
    motion_speed_threshold: float = 4.0  # px/frame
    motion_out_gain: float = 0.35
    motion_out_max_frac: float = 0.02
    motion_in_gain: float = 0.15
    motion_in_max_frac: float = 0.01


@dataclass(frozen=True)
class TrimapRadii:
    """Computed morphological radii for one frame."""

    r_in: int
    r_out: int
    r_out_hair: int


def compute_trimap_radii(
    actor_height: int,
    *,
    speed_px: float = 0.0,
    config: TrimapConfig = TrimapConfig(),
) -> TrimapRadii:
    """Compute erosion and dilation radii from actor height and motion speed."""
    h = max(1, int(actor_height))
    r_in = max(config.min_r_in, round(config.inner_frac * h))
    r_out = max(config.min_r_out, round(config.outer_frac * h))
    r_out_hair = max(config.min_r_out_hair, round(config.hair_outer_frac * h))

    v = max(0.0, float(speed_px))
    if v > config.motion_speed_threshold:
        delta_out = min(round(config.motion_out_max_frac * h), round(config.motion_out_gain * v))
        delta_in = min(round(config.motion_in_max_frac * h), round(config.motion_in_gain * v))
        r_in += delta_in
        r_out += delta_out
        r_out_hair += delta_out

    return TrimapRadii(r_in=int(r_in), r_out=int(r_out), r_out_hair=int(r_out_hair))


def make_trimap(
    mask: np.ndarray,
    *,
    speed_px: float = 0.0,
    config: TrimapConfig = TrimapConfig(),
) -> tuple[np.ndarray, TrimapRadii | None]:
    """Build a uint8 trimap in {0, 128, 255} from a binary actor mask.

    Returns ``(trimap, radii)``. For an empty mask, returns all zeros and ``None``.
    """
    mask_bool = np.asarray(mask) > 0
    h_img, w_img = mask_bool.shape
    if not mask_bool.any():
        return np.zeros((h_img, w_img), dtype=np.uint8), None

    ys = np.flatnonzero(mask_bool.any(axis=1))
    xs = np.flatnonzero(mask_bool.any(axis=0))
    y_min, y_max = int(ys[0]), int(ys[-1])
    x_min, x_max = int(xs[0]), int(xs[-1])
    actor_h = y_max - y_min + 1

    radii = compute_trimap_radii(actor_h, speed_px=speed_px, config=config)

    # Work on a padded ROI around the actor bbox for speed on 1080p/4K frames.
    pad = radii.r_out_hair + max(0, config.hair_feather_px) + 2
    ry0 = max(0, y_min - pad)
    ry1 = min(h_img, y_max + 1 + pad)
    rx0 = max(0, x_min - pad)
    rx1 = min(w_img, x_max + 1 + pad)

    roi = mask_bool[ry0:ry1, rx0:rx1].astype(np.uint8)
    roi_h = ry1 - ry0

    # Erosion uses full-frame border touching semantics for the sides that lie on the image edge.
    sure_fg_roi = _erode_with_border_replicate_roi(
        roi,
        radii.r_in,
        edge_top=(ry0 == 0),
        edge_bottom=(ry1 == h_img),
        edge_left=(rx0 == 0),
        edge_right=(rx1 == w_img),
    )

    # Outer dilation with wider radius in the upper head/hair band and smooth vertical feathering.
    hair_end_y = y_min + config.hair_region_frac * actor_h

    dist_to_fg = cv2.distanceTransform((1 - roi).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    rows = np.arange(ry0, ry1, dtype=np.float32)
    feather = float(max(0, config.hair_feather_px))
    if feather > 0:
        t = np.clip((rows - hair_end_y) / feather, 0.0, 1.0)
        r_row = radii.r_out_hair * (1.0 - t) + radii.r_out * t
    else:
        r_row = np.where(rows <= hair_end_y, float(radii.r_out_hair), float(radii.r_out)).astype(np.float32)

    fg_plus_unknown = dist_to_fg <= r_row[:, None]

    trimap = np.zeros((h_img, w_img), dtype=np.uint8)
    roi_trimap = np.zeros((roi_h, rx1 - rx0), dtype=np.uint8)
    roi_trimap[fg_plus_unknown] = TRIMAP_UNKNOWN

    # If erosion wiped out sure_fg on a very thin/small actor, leave the interior as unknown (128).
    if sure_fg_roi.any():
        roi_trimap[sure_fg_roi > 0] = TRIMAP_FG

    trimap[ry0:ry1, rx0:rx1] = roi_trimap
    return trimap, radii


def _erode_with_border_replicate_roi(
    roi_u8: np.ndarray,
    radius: int,
    *,
    edge_top: bool,
    edge_bottom: bool,
    edge_left: bool,
    edge_right: bool,
) -> np.ndarray:
    """Erode an ROI, replicating only outer image edges that actually contain foreground."""
    if radius <= 0:
        return roi_u8.copy()

    touch_top = edge_top and bool(roi_u8[0, :].any())
    touch_bottom = edge_bottom and bool(roi_u8[-1, :].any())
    touch_left = edge_left and bool(roi_u8[:, 0].any())
    touch_right = edge_right and bool(roi_u8[:, -1].any())

    padded = roi_u8
    padded = cv2.copyMakeBorder(
        padded, radius, 0, 0, 0,
        cv2.BORDER_REPLICATE if touch_top else cv2.BORDER_CONSTANT,
        value=0,
    )
    padded = cv2.copyMakeBorder(
        padded, 0, radius, 0, 0,
        cv2.BORDER_REPLICATE if touch_bottom else cv2.BORDER_CONSTANT,
        value=0,
    )
    padded = cv2.copyMakeBorder(
        padded, 0, 0, radius, 0,
        cv2.BORDER_REPLICATE if touch_left else cv2.BORDER_CONSTANT,
        value=0,
    )
    padded = cv2.copyMakeBorder(
        padded, 0, 0, 0, radius,
        cv2.BORDER_REPLICATE if touch_right else cv2.BORDER_CONSTANT,
        value=0,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    eroded = cv2.erode(padded, kernel)
    h, w = roi_u8.shape
    return eroded[radius : radius + h, radius : radius + w]

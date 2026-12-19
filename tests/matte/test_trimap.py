"""Unit tests for trimap generation (0C-matte section 4.2)."""

import numpy as np

from camera_flux.matte.trimap import (
    TRIMAP_BG,
    TRIMAP_FG,
    TRIMAP_UNKNOWN,
    TrimapConfig,
    compute_trimap_radii,
    make_trimap,
)


def test_solid_rectangle_radii_and_values():
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[50:250, 100:200] = 1
    trimap, radii = make_trimap(mask)

    assert radii is not None
    assert radii.r_in >= 8
    assert radii.r_out > radii.r_in
    assert trimap.dtype == np.uint8
    assert set(np.unique(trimap).tolist()) == {TRIMAP_BG, TRIMAP_UNKNOWN, TRIMAP_FG}
    assert trimap[150, 150] == TRIMAP_FG
    assert trimap[0, 0] == TRIMAP_BG


def test_solid_circle_values():
    yy, xx = np.ogrid[:300, :300]
    mask = ((yy - 150) ** 2 + (xx - 150) ** 2 <= 60**2).astype(np.uint8)
    trimap, radii = make_trimap(mask)

    assert radii is not None
    assert radii.r_in >= 8
    assert radii.r_out > radii.r_in
    assert set(np.unique(trimap).tolist()) <= {TRIMAP_BG, TRIMAP_UNKNOWN, TRIMAP_FG}
    assert trimap[150, 150] == TRIMAP_FG


def test_mask_touching_bottom_border_stays_fg():
    mask = np.zeros((200, 200), dtype=np.uint8)
    # Cropped actor legs touching the bottom edge from x=60 to x=140.
    mask[60:200, 60:140] = 1
    trimap, radii = make_trimap(mask)

    assert radii is not None
    # Interior along the bottom edge must stay sure-FG (255), not eroded to 128.
    assert np.all(trimap[199, 80:120] == TRIMAP_FG)
    # Background outside the mask stays BG (0) far from the edge.
    assert trimap[199, 0] == TRIMAP_BG


def test_empty_mask_returns_zeros():
    mask = np.zeros((100, 120), dtype=np.uint8)
    trimap, radii = make_trimap(mask)

    assert radii is None
    assert trimap.shape == mask.shape
    assert trimap.dtype == np.uint8
    assert not trimap.any()


def test_very_thin_actor_has_unknown_interior():
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[50:150, 98:104] = 1  # 6 px wide, thinner than 2 * min_r_in (16 px)
    trimap, radii = make_trimap(mask)

    assert radii is not None
    assert not (trimap == TRIMAP_FG).any()
    assert np.all(trimap[50:150, 98:104] == TRIMAP_UNKNOWN)
    assert set(np.unique(trimap).tolist()) == {TRIMAP_BG, TRIMAP_UNKNOWN}


def test_high_speed_widens_band():
    static = compute_trimap_radii(800, speed_px=0.0)
    fast = compute_trimap_radii(800, speed_px=20.0)

    assert fast.r_out > static.r_out
    assert fast.r_in > static.r_in
    assert fast.r_out_hair > static.r_out_hair

    mask = np.zeros((900, 400), dtype=np.uint8)
    mask[50:850, 150:250] = 1
    tri_static, r_s = make_trimap(mask, speed_px=0.0)
    tri_fast, r_f = make_trimap(mask, speed_px=20.0)
    assert r_f.r_out > r_s.r_out
    assert (tri_fast == TRIMAP_UNKNOWN).sum() > (tri_static == TRIMAP_UNKNOWN).sum()


def test_upper_head_roi_has_wider_outer_band():
    cfg = TrimapConfig()
    mask = np.zeros((900, 400), dtype=np.uint8)
    mask[100:900, 160:240] = 1
    trimap, radii = make_trimap(mask, config=cfg)

    assert radii is not None
    assert radii.r_out_hair > radii.r_out

    # Measure outer unknown extension strictly right of the rectangle (x >= 240).
    head_row = 120   # well inside upper 25% of actor height (y in [100, 300])
    body_row = 600   # well below head band + feather
    head_ext = int(np.sum(trimap[head_row, 240:] == TRIMAP_UNKNOWN))
    body_ext = int(np.sum(trimap[body_row, 240:] == TRIMAP_UNKNOWN))
    assert head_ext == radii.r_out_hair
    assert body_ext == radii.r_out
    assert head_ext > body_ext

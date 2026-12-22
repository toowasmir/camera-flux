import tracemalloc

import numpy as np
import pytest

from camera_flux.pose._floor import LEFT_FOOT_JOINTS, RIGHT_FOOT_JOINTS
from camera_flux.pose._jump import (
    blend_contact_and_flight,
    filter_airborne_contacts,
    refine_cam_root_to_kp2d,
)


def _make_skeleton_local() -> np.ndarray:
    local = np.zeros((77, 3), dtype=np.float64)
    local[:, 1] = -0.3
    local[0] = [0.0, 0.0, 0.0]         # Hips
    local[1] = [0.0, 0.35, 0.0]        # Spine
    local[3] = [0.0, 0.55, 0.0]        # Chest
    local[6] = [0.0, 0.72, 0.0]        # Head
    local[14] = [0.35, 0.30, 0.05]     # LeftHand
    local[42] = [-0.35, 0.30, -0.05]   # RightHand
    for j in LEFT_FOOT_JOINTS:
        local[j] = [0.10, -0.90, 0.05]
    for j in RIGHT_FOOT_JOINTS:
        local[j] = [-0.10, -0.90, -0.05]
    return local


def _project_cv(pts_cam: np.ndarray, intr: np.ndarray) -> np.ndarray:
    uv = np.einsum("ij,tkj->tki", intr, pts_cam)
    return uv[..., :2] / np.maximum(uv[..., 2:3], 1e-6)


def test_synthetic_jump_recovers_height_within_3cm_and_lands_on_floor():
    t_count = 90
    w, h = 768, 576
    intr = np.array([[960.0, 0.0, w / 2.0], [0.0, 960.0, h / 2.0], [0.0, 0.0, 1.0]])
    local = _make_skeleton_local()

    # Camera space is +Y down; actor walks slightly right at z = 4.0 m and jumps 0.60 m UP (-Y).
    t_true = np.zeros((t_count, 3), dtype=np.float64)
    t_true[:, 0] = np.linspace(-0.4, 0.4, t_count)
    t_true[:, 2] = 4.0
    jump_u = np.linspace(0.0, 1.0, 30)
    jump_h = np.zeros(t_count, dtype=np.float64)
    jump_h[30:60] = 0.60 * np.sin(np.pi * jump_u)
    t_true[:, 1] = -jump_h  # camera space +Y down

    # Biased initial camera-space root (too low by 0.28 m and lagging sideways by 0.18 m in flight).
    t_init = t_true.copy()
    t_init[30:60, 1] += 0.28 * np.sin(np.pi * jump_u)
    t_init[30:60, 0] -= 0.18 * np.sin(np.pi * jump_u)

    pts_true = t_true[:, None, :] + local[None, :, :]
    # Flip local Y for camera space (+Y down) so feet are at +0.90 m, head at -0.72 m.
    local_cam = local.copy()
    local_cam[:, 1] *= -1.0
    pts_true_cam = t_true[:, None, :] + local_cam[None, :, :]
    pts_init_cam = t_init[:, None, :] + local_cam[None, :, :]

    uv_obs = _project_cv(pts_true_cam, intr)
    kp = np.concatenate([uv_obs, np.full((t_count, 77, 1), 0.95)], axis=-1)

    off = refine_cam_root_to_kp2d(pts_init_cam, kp, intr, w, h, smooth_sigma_frames=0.0)
    t_refined = t_init + off

    # World space (+Y up) with hips resting at 0.90 m on floor.
    contact_any = np.ones(t_count, dtype=bool)
    contact_any[30:60] = False
    t_contact_w = np.stack([t_init[:, 0], 0.90 - t_init[:, 1], t_init[:, 2]], axis=-1)
    t_img_w = np.stack([t_refined[:, 0], 0.90 - t_refined[:, 1], t_refined[:, 2]], axis=-1)
    t_out, alpha = blend_contact_and_flight(t_contact_w, t_img_w, contact_any)

    true_hips_y = 0.90 + jump_h
    assert np.isclose(t_out[45, 1], true_hips_y[45], atol=0.03)
    assert np.max(np.abs(t_out[34:56, 1] - true_hips_y[34:56])) < 0.03
    assert np.allclose(t_out[:10, 1], 0.90, atol=1e-4)
    assert np.allclose(t_out[-10:, 1], 0.90, atol=1e-4)
    assert alpha[45] > 0.99


def test_always_in_contact_motion_is_unchanged():
    t_count = 60
    tc = np.stack([np.linspace(0.0, 1.0, t_count), np.full(t_count, 0.92), np.full(t_count, 3.0)], axis=-1)
    ti = tc + np.array([0.2, 0.4, 0.1])
    contact_any = np.ones(t_count, dtype=bool)
    out, alpha = blend_contact_and_flight(tc, ti, contact_any)
    assert np.all(alpha == 0.0)
    assert np.array_equal(out, tc)


def test_hidden_legs_and_bad_keypoints_stay_robust():
    t_count = 30
    w, h = 768, 576
    intr = np.array([[960.0, 0.0, w / 2.0], [0.0, 960.0, h / 2.0], [0.0, 0.0, 1.0]])
    local_cam = _make_skeleton_local()
    local_cam[:, 1] *= -1.0

    t_true = np.tile([0.1, -0.35, 4.0], (t_count, 1))
    t_init = np.tile([0.0, 0.0, 4.0], (t_count, 1))
    pts_true = t_true[:, None, :] + local_cam[None, :, :]
    pts_init = t_init[:, None, :] + local_cam[None, :, :]

    uv = _project_cv(pts_true, intr)
    conf = np.full((t_count, 77, 1), 0.95)
    # Hide legs completely (conf = 0 + NaN coords).
    uv[:, 67:, :] = np.nan
    conf[:, 67:, :] = 0.0
    # Inject gross outlier shift (+300 px) on 10 upper-body keypoints.
    uv[:, 15:25, 0] += 300.0
    kp = np.concatenate([uv, conf], axis=-1)

    off = refine_cam_root_to_kp2d(pts_init, kp, intr, w, h, smooth_sigma_frames=0.0)
    t_ref = t_init + off
    assert np.allclose(t_ref[:, 1], t_true[:, 1], atol=0.03)
    assert np.allclose(t_ref[:, 0], t_true[:, 0], atol=0.03)


def test_no_keypoints_returns_zeros():
    pts = np.tile([0.0, 0.0, 3.0], (20, 77, 1))
    intr = np.array([[900.0, 0.0, 384.0], [0.0, 900.0, 288.0], [0.0, 0.0, 1.0]])
    assert np.all(refine_cam_root_to_kp2d(pts, None, intr, 768, 576) == 0.0)
    empty_kp = np.zeros((20, 77, 3), dtype=np.float64)
    assert np.all(refine_cam_root_to_kp2d(pts, empty_kp, intr, 768, 576) == 0.0)


def test_filter_airborne_contacts_drops_high_false_contacts():
    t_count = 60
    jp = np.zeros((t_count, 77, 3), dtype=np.float64)
    fc = np.ones((t_count, 2), dtype=bool)
    # Real ground contacts on 0..19 and 40..59; false airborne contacts on 20..39 (+0.25 m).
    jp[20:40, LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS, 1] = 0.25
    cleaned = filter_airborne_contacts(fc, jp, max_height_m=0.10)
    assert cleaned[:20].all()
    assert cleaned[40:].all()
    assert not cleaned[20:40].any()


def test_jump_refinement_linear_memory_10min():
    t_count = 18000
    pts = np.zeros((t_count, 77, 3), dtype=np.float64)
    pts[:, :, 2] = 4.0
    intr = np.array([[900.0, 0.0, 384.0], [0.0, 900.0, 288.0], [0.0, 0.0, 1.0]])
    kp = np.zeros((t_count, 77, 3), dtype=np.float64)
    kp[:, :10, :2] = [384.0, 288.0]
    kp[:, :10, 2] = 0.9
    contact_any = np.ones(t_count, dtype=bool)
    contact_any[9000:9040] = False

    tracemalloc.start()
    off = refine_cam_root_to_kp2d(pts, kp, intr, 768, 576)
    blended, _ = blend_contact_and_flight(pts[:, 0, :], pts[:, 0, :] + off, contact_any)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert blended.shape == (t_count, 3)
    assert peak < 200 * 1024 * 1024, f"peak memory {peak / 1024**2:.1f} MiB exceeded 200 MiB"


def _feet_at(heights):
    joints = np.zeros((len(heights), 77, 3))
    joints[:, :, 1] = np.asarray(heights)[:, None]
    return joints


@pytest.mark.parametrize(
    "heights",
    [
        np.r_[np.zeros(60), np.full(100, 0.34)],  # steps onto a box and stays
        np.r_[np.full(100, 0.34), np.zeros(60)],  # steps down
        np.r_[np.zeros(30), np.full(120, 0.34), np.zeros(30)],  # long stay, then down
        np.linspace(0.0, 1.0, 900),  # slow vertical drift
    ],
)
def test_raised_floor_stays_a_contact(heights):
    contact = np.ones((len(heights), 2), dtype=bool)
    kept = filter_airborne_contacts(contact, _feet_at(heights))
    assert kept.all()


def test_false_contacts_of_a_jump_are_cleared():
    heights = np.zeros(120)
    heights[45:75] = 0.5
    kept = filter_airborne_contacts(np.ones((120, 2), dtype=bool), _feet_at(heights))
    assert not kept[45:75].any()
    assert kept[:45].all() and kept[75:].all()


def test_long_wall_run_with_a_few_false_contacts_is_cleared():
    heights = np.zeros(150)
    heights[30:110] = 0.7
    contact = np.ones((150, 2), dtype=bool)
    contact[30:110] = False
    contact[54:60] = contact[87:92] = True  # feet against the wall
    kept = filter_airborne_contacts(contact, _feet_at(heights))
    assert not kept[30:110].any()
    assert kept[:30].all() and kept[110:].all()

import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from camera_flux.pose._floor import LEFT_FOOT_JOINTS, RIGHT_FOOT_JOINTS, remove_floor_drift
from camera_flux.pose._jump import blend_contact_and_flight
from camera_flux.pose._limbs import (
    LEFT_LEG_JOINTS,
    RIGHT_ARM_JOINTS,
    smooth_uncertain_joint_rotations,
    warn_hidden_limbs,
)


def _max_step_deg(rots_j: np.ndarray) -> float:
    d = np.swapaxes(rots_j[:-1], -1, -2) @ rots_j[1:]
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(d).as_rotvec(), axis=-1)).max())


def test_confident_fast_limb_is_bit_identical():
    t_count = 30
    rots = np.broadcast_to(np.eye(3), (t_count, 77, 3, 3)).copy()
    # Fast real kick (~35 deg/frame) on confident right arm / left leg.
    angles = np.linspace(0.0, 1.5, t_count)
    rots[:, 68] = Rotation.from_euler("x", angles[:, None]).as_matrix()
    rots[:, 40] = Rotation.from_euler("z", np.linspace(0.0, 2.0, t_count)[:, None]).as_matrix()
    kp_conf = np.full((t_count, 77), 0.92, dtype=np.float64)

    out, count = smooth_uncertain_joint_rotations(rots, kp_conf)
    assert count == 0
    assert np.array_equal(out, rots)


def test_hidden_limb_span_is_smoothed_continuously():
    t_count = 40
    rots = np.broadcast_to(np.eye(3), (t_count, 77, 3, 3)).copy()
    kp_conf = np.full((t_count, 77), 0.95, dtype=np.float64)

    # Confident smooth baseline on frames 0..14 and 25..39; huge pop spike during hidden 15..24.
    base_ang = np.linspace(0.0, 0.4, t_count)
    rots[:, 68] = Rotation.from_euler("x", base_ang[:, None]).as_matrix()
    pop_ang = base_ang.copy()
    pop_ang[18:22] += 1.2  # ~69 deg pop inside occluded window
    rots[:, 68] = Rotation.from_euler("x", pop_ang[:, None]).as_matrix()
    kp_conf[15:25, list(LEFT_LEG_JOINTS)] = 0.05

    before_max = _max_step_deg(rots[:, 68])
    out, count = smooth_uncertain_joint_rotations(rots, kp_conf, conf_low=0.45, sigma_frames=2.0)
    after_max = _max_step_deg(out[:, 68])

    assert count > 0
    assert after_max < before_max * 0.6
    # Confident frames stay bit-identical.
    assert np.array_equal(out[:15, 68], rots[:15, 68])
    assert np.array_equal(out[25:, 68], rots[25:, 68])
    # Output matrices remain valid SO(3) rotations.
    r = out[:, 68]
    assert np.allclose(r @ np.swapaxes(r, -1, -2), np.eye(3), atol=1e-6)
    assert np.allclose(np.linalg.det(r), 1.0, atol=1e-6)


def test_warn_hidden_limbs_groups_spans_and_ignores_short_blips():
    fps = 30.0
    kp_conf = np.full((120, 77), 0.90, dtype=np.float64)
    # Two long hidden leg spans: 0.0-1.4s and 2.5-3.0s.
    kp_conf[:42, list(LEFT_LEG_JOINTS)] = 0.1
    kp_conf[:42, [72, 73, 74, 75, 76]] = 0.1
    kp_conf[75:90, list(LEFT_LEG_JOINTS)] = 0.1
    kp_conf[75:90, [72, 73, 74, 75, 76]] = 0.1
    # Short arm blip (4 frames = 0.13s < 0.3s) -> must NOT warn.
    kp_conf[50:54, list(RIGHT_ARM_JOINTS)] = 0.05

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        msgs = warn_hidden_limbs(kp_conf, fps, conf_thresh=0.35, min_seconds=0.3)

    assert len(msgs) == 1
    assert "Legs were hidden from 0.0 s to 1.4 s, 2.5 s to 3.0 s" in msgs[0]
    assert "Arms" not in msgs[0]
    assert len(caught) == 1


def test_landing_returns_sole_to_floor_immediately():
    t_count = 60
    jp = np.zeros((t_count, 77, 3), dtype=np.float64)
    root = np.zeros((t_count, 3), dtype=np.float64)
    root[:, 1] = 0.90
    contact = np.ones((t_count, 2), dtype=bool)
    contact[20:35, :] = False
    lift = np.zeros(t_count, dtype=np.float64)
    lift[20:35] = 0.45 * np.sin(np.pi * np.linspace(0.0, 1.0, 15))
    jp[:, 0, 1] = root[:, 1] + lift
    for j in LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS:
        jp[:, j, 1] = lift

    jp_c, root_c, _ = remove_floor_drift(jp, root, contact, fps=30.0, sole_clearance_m=0.008)
    t_img = root_c.copy()
    t_img[:, 1] += 0.06  # image-space estimate sits slightly higher on ground
    t_out, _ = blend_contact_and_flight(root_c, t_img, contact.any(axis=1))
    jp_out = jp_c + (t_out - root_c)[:, None, :]

    # By 4 frames after landing (frames 39..55), sole sits within 1 cm of clearance (no persistent hover).
    post_landing_min_y = jp_out[39:55, LEFT_FOOT_JOINTS + RIGHT_FOOT_JOINTS, 1].min(axis=1)
    assert np.allclose(post_landing_min_y, 0.008, atol=0.01)

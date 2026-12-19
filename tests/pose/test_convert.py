import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from camera_flux.pose._convert import (
    build_intrinsics,
    build_motion,
    derive_static_camera,
    extract_soma_rig,
    rotvec_to_matrix,
)
from camera_flux.types import default_intrinsics, joint_positions


def _soma_weights_dir() -> Path:
    env = os.environ.get("CAMERA_FLUX_WEIGHTS_DIR")
    if env:
        return Path(env) / "soma-x"
    return Path(__file__).resolve().parents[2] / "weights" / "soma-x"


def test_build_intrinsics_default_and_override():
    k_default = build_intrinsics(1080, 1920)
    assert np.allclose(k_default, default_intrinsics(1080, 1920))

    k_custom = build_intrinsics(1080, 1920, focal_px=1500.0)
    expected = np.array([[1500.0, 0.0, 540.0], [0.0, 1500.0, 960.0], [0.0, 0.0, 1.0]])
    assert np.allclose(k_custom, expected)

    with pytest.raises(ValueError):
        build_intrinsics(1080, 1920, focal_px=0.0)
    with pytest.raises(ValueError):
        build_intrinsics(1080, 1920, focal_px=float("nan"))


def test_rotvec_to_matrix_avoids_soma_033_bug():
    # SOMA 0.3.3 rotvec_to_matrix broke at pi/2 (det=0.759) and tiny angles (det=2.0).
    vecs = np.array(
        [
            [0.0, 0.0, 0.0],
            [5e-7, 0.0, 0.0],
            [np.pi / 2, 0.0, 0.0],
            [0.3, -0.7, 1.1],
        ]
    )
    mats = rotvec_to_matrix(vecs)
    assert mats.shape == (4, 3, 3)
    assert np.allclose(mats @ np.swapaxes(mats, -1, -2), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(mats), 1.0, atol=1e-12)
    assert np.allclose(mats[2], Rotation.from_euler("x", 90.0, degrees=True).as_matrix(), atol=1e-12)


def test_build_motion_accepts_flat_and_shaped_body_pose():
    rng = np.random.default_rng(0)
    t_count = 4
    g = rng.normal(0.0, 0.3, size=(t_count, 3))
    b = rng.normal(0.0, 0.2, size=(t_count, 76, 3))
    transl = rng.normal(0.0, 1.0, size=(t_count, 3))
    names = np.array([f"J{i}" for i in range(77)])
    parents = np.array([-1] + list(range(76)), dtype=np.int64)
    rest_pos = np.zeros((77, 3))
    rest_ori = np.broadcast_to(np.eye(3), (77, 3, 3)).copy()

    m1 = build_motion(
        fps=30.0,
        global_orient=g,
        body_pose=b,
        transl=transl,
        joint_names=names,
        parents=parents,
        rest_positions=rest_pos,
        rest_orientations=rest_ori,
    )
    m2 = build_motion(
        fps=30.0,
        global_orient=g,
        body_pose=b.reshape(t_count, 76 * 3),
        transl=transl,
        joint_names=names,
        parents=parents,
        rest_positions=rest_pos,
        rest_orientations=rest_ori,
    )
    assert np.allclose(m1.rotations, m2.rotations)
    assert np.allclose(m1.root_positions, transl)


def test_derive_static_camera_exact_rigid():
    rng = np.random.default_rng(7)
    r_true = Rotation.from_euler("xyz", [12.0, -35.0, 180.0], degrees=True).as_matrix()
    p_true = np.array([0.4, 1.3, -2.8])
    cam = rng.normal(0.0, 1.0, size=(6, 77, 3)) + np.array([0.0, 0.0, 3.5])
    wld = np.einsum("ij,tkj->tki", r_true, cam) + p_true[None, None, :]
    k = default_intrinsics(1080, 1920)

    camera, stats = derive_static_camera(cam, wld, k)
    assert np.allclose(camera.rotation, r_true, atol=1e-9)
    assert np.allclose(camera.position, p_true, atol=1e-9)
    assert np.allclose(camera.intrinsics, k)
    assert stats["joint_rms_mm"] < 1e-6
    assert stats["rotation_max_deg"] < 1e-6
    assert stats["position_max_mm"] < 1e-6


def test_derive_static_camera_reports_motion_spread():
    rng = np.random.default_rng(1)
    r0 = np.eye(3)
    r1 = Rotation.from_euler("y", 10.0, degrees=True).as_matrix()
    cam = rng.normal(0.0, 0.5, size=(2, 77, 3))
    wld = np.empty_like(cam)
    wld[0] = cam[0] @ r0.T
    wld[1] = cam[1] @ r1.T + np.array([0.2, 0.0, 0.0])

    _, stats = derive_static_camera(cam, wld, default_intrinsics(640, 480))
    assert np.isclose(stats["rotation_mean_deg"], 5.0, atol=0.1)
    assert np.isclose(stats["position_mean_mm"], 100.0, atol=1.0)
    assert stats["joint_rms_mm"] > 10.0


def test_motion_matches_soma_fk():
    soma_dir = _soma_weights_dir()
    needed = ("SOMA_neutral.npz", "SOMA_template_rig.usda", "SOMA_procedural_transforms.json")
    if not all((soma_dir / name).is_file() for name in needed):
        pytest.skip(f"SOMA-X rig files not present in {soma_dir}")

    import torch
    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig

    adapter = SomaFixedGs1BodyAdapter(
        SomaRuntimeConfig(
            data_root=soma_dir,
            device="cpu",
            lod="xlo",
            mode="warp",
            apply_correctives=False,
            enable_procedural_transforms=True,
            procedural_reference="runtime",
        )
    )
    gen = torch.Generator().manual_seed(123)
    t_count = 4
    identity = torch.randn(1, 128, generator=gen) * 1.2
    local56 = torch.exp(torch.randn(1, 56, generator=gen) * 0.08)
    scale57 = torch.cat([torch.ones(1, 1), local56], dim=-1)
    global_orient = torch.randn(1, t_count, 3, generator=gen) * 0.7
    body_pose = torch.randn(1, t_count, 76, 3, generator=gen) * 0.35
    transl = torch.randn(1, t_count, 3, generator=gen) * 1.5

    with torch.inference_mode():
        out = adapter(
            global_orient=global_orient,
            body_pose=body_pose,
            identity_coeffs=identity,
            scale_params=scale57,
            transl=transl,
            return_joints_only=True,
        )
        soma_joints = out["joints"][0].cpu().numpy()
        soma_transforms = out["transforms"][0].cpu().numpy()

    # Virtual Root (index 0) must be identity with no offset or rotation.
    assert np.allclose(soma_transforms[:, 0], np.eye(4), atol=1e-6)

    names, parents, rest_pos, rest_ori = extract_soma_rig(adapter, identity, scale57)
    motion = build_motion(
        fps=30.0,
        global_orient=global_orient[0].numpy(),
        body_pose=body_pose[0].numpy(),
        transl=transl[0].numpy(),
        joint_names=names,
        parents=parents,
        rest_positions=rest_pos,
        rest_orientations=rest_ori,
    )
    max_err_mm = np.linalg.norm(joint_positions(motion) - soma_joints, axis=-1).max() * 1000.0
    assert max_err_mm < 0.1
    assert np.allclose(motion.root_positions, soma_joints[:, 0], atol=1e-6)

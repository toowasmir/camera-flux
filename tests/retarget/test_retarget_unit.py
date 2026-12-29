"""Unit tests for camera_flux.retarget (no Blender required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from camera_flux.export import write_bvh
from camera_flux.retarget import (
    EXPORT_PRESETS,
    RetargetReport,
    auto_map_bones,
    apply_to_character,
    compute_retarget_data,
    load_custom_bone_map,
    main as retarget_main,
    normalize_bone_name,
    parse_motion_bvh,
    select_armature,
    validate_mapping,
    write_bone_map_template,
    _format_missing_bones_error,
    _is_same_file,
    _missing_required,
    _optional_bone_warnings,
    _orthonormalize,
    _rodrigues,
    _rot_to_rotvec,
    _unique_file_path,
)
from camera_flux.types import CameraFluxError, Motion
from tests.export.helpers import rot_x, rot_y, rot_z


def _bone(name: str, parent: str | None, head: tuple[float, float, float], roll_mat: np.ndarray | None = None) -> dict:
    r = np.eye(3, dtype=np.float64) if roll_mat is None else roll_mat
    ml = np.eye(4, dtype=np.float64)
    ml[:3, :3] = r
    ml[:3, 3] = head
    return {
        "name": name,
        "parent": parent,
        "head_world": list(head),
        "tail_world": [head[0] + 0.1, head[1], head[2]],  # intentionally odd tail!
        "matrix_local": ml.tolist(),
        "matrix_world_3x3": r.tolist(),
        "constraints": [],
    }


def _make_rig(
    naming: str,
    *,
    num_spines: int = 3,
    scale: float = 1.0,
    a_pose_deg: float = 0.0,
    swap_lr: str | None = None,
) -> dict:
    """Build a synthetic armature dict in Blender Z-up space (character faces -Y)."""
    bones: list[dict] = []

    def pt(x: float, y: float, z: float) -> tuple[float, float, float]:
        return (x * scale, y * scale, z * scale)

    if naming == "mixamo":
        p = "mixamorig:"
        hips_n = f"{p}Hips"
        spine_ns = [f"{p}Spine"] + [f"{p}Spine{i}" for i in range(1, num_spines)]
        neck_ns = [f"{p}Neck"]
        head_n = f"{p}Head"
        def s(side: str, part: str) -> str:
            return f"{p}{side}{part}"
        clav = {sd: s(sd, "Shoulder") for sd in ("Left", "Right")}
        uarm = {sd: s(sd, "Arm") for sd in ("Left", "Right")}
        farm = {sd: s(sd, "ForeArm") for sd in ("Left", "Right")}
        hand = {sd: s(sd, "Hand") for sd in ("Left", "Right")}
        thigh = {sd: s(sd, "UpLeg") for sd in ("Left", "Right")}
        shin = {sd: s(sd, "Leg") for sd in ("Left", "Right")}
        foot = {sd: s(sd, "Foot") for sd in ("Left", "Right")}
        toe = {sd: s(sd, "ToeBase") for sd in ("Left", "Right")}
        idx_f = {sd: [s(sd, f"HandIndex{k}") for k in (1, 2, 3)] for sd in ("Left", "Right")}
    elif naming == "unreal":
        hips_n = "pelvis"
        spine_ns = [f"spine_0{i+1}" for i in range(num_spines)]
        neck_ns = ["neck_01"]
        head_n = "head"
        clav = {"Left": "clavicle_l", "Right": "clavicle_r"}
        uarm = {"Left": "upperarm_l", "Right": "upperarm_r"}
        farm = {"Left": "lowerarm_l", "Right": "lowerarm_r"}
        hand = {"Left": "hand_l", "Right": "hand_r"}
        thigh = {"Left": "thigh_l", "Right": "thigh_r"}
        shin = {"Left": "calf_l", "Right": "calf_r"}
        foot = {"Left": "foot_l", "Right": "foot_r"}
        toe = {"Left": "ball_l", "Right": "ball_r"}
        idx_f = {"Left": ["index_01_l", "index_02_l", "index_03_l"], "Right": ["index_01_r", "index_02_r", "index_03_r"]}
    elif naming == "unity":
        hips_n = "Hips"
        spine_ns = ["Spine", "Chest", "UpperChest"][:num_spines]
        if num_spines > 3:
            spine_ns = [f"Spine{i+1}" for i in range(num_spines - 1)] + ["Chest"]
        neck_ns = ["Neck"]
        head_n = "Head"
        clav = {"Left": "LeftShoulder", "Right": "RightShoulder"}
        uarm = {"Left": "LeftUpperArm", "Right": "RightUpperArm"}
        farm = {"Left": "LeftLowerArm", "Right": "RightLowerArm"}
        hand = {"Left": "LeftHand", "Right": "RightHand"}
        thigh = {"Left": "LeftUpperLeg", "Right": "RightUpperLeg"}
        shin = {"Left": "LeftLowerLeg", "Right": "RightLowerLeg"}
        foot = {"Left": "LeftFoot", "Right": "LeftFoot".replace("Left", "Right")}
        toe = {"Left": "LeftToes", "Right": "RightToes"}
        idx_f = {
            "Left": ["LeftIndexProximal", "LeftIndexIntermediate", "LeftIndexDistal"],
            "Right": ["RightIndexProximal", "RightIndexIntermediate", "RightIndexDistal"],
        }
    elif naming == "vrm":
        hips_n = "J_Bip_C_Hips"
        spine_ns = ["J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest"][:num_spines]
        neck_ns = ["J_Bip_C_Neck"]
        head_n = "J_Bip_C_Head"
        clav = {"Left": "J_Bip_L_Shoulder", "Right": "J_Bip_R_Shoulder"}
        uarm = {"Left": "J_Bip_L_UpperArm", "Right": "J_Bip_R_UpperArm"}
        farm = {"Left": "J_Bip_L_LowerArm", "Right": "J_Bip_R_LowerArm"}
        hand = {"Left": "J_Bip_L_Hand", "Right": "J_Bip_R_Hand"}
        thigh = {"Left": "J_Bip_L_UpperLeg", "Right": "J_Bip_R_UpperLeg"}
        shin = {"Left": "J_Bip_L_LowerLeg", "Right": "J_Bip_R_LowerLeg"}
        foot = {"Left": "J_Bip_L_Foot", "Right": "J_Bip_R_Foot"}
        toe = {"Left": "J_Bip_L_ToeBase", "Right": "J_Bip_R_ToeBase"}
        idx_f = {"Left": ["J_Bip_L_Index1", "J_Bip_L_Index2", "J_Bip_L_Index3"], "Right": ["J_Bip_R_Index1", "J_Bip_R_Index2", "J_Bip_R_Index3"]}
    elif naming == "rigify":
        hips_n = "DEF-spine"
        spine_ns = [f"DEF-spine.00{i+1}" for i in range(num_spines)]
        neck_ns = [f"DEF-spine.00{num_spines + 1}"]
        head_n = f"DEF-spine.00{num_spines + 2}"
        clav = {"Left": "DEF-shoulder.L", "Right": "DEF-shoulder.R"}
        uarm = {"Left": "DEF-upper_arm.L", "Right": "DEF-upper_arm.R"}
        farm = {"Left": "DEF-forearm.L", "Right": "DEF-forearm.R"}
        hand = {"Left": "DEF-hand.L", "Right": "DEF-hand.R"}
        thigh = {"Left": "DEF-thigh.L", "Right": "DEF-thigh.R"}
        shin = {"Left": "DEF-shin.L", "Right": "DEF-shin.R"}
        foot = {"Left": "DEF-foot.L", "Right": "DEF-foot.R"}
        toe = {"Left": "DEF-toe.L", "Right": "DEF-toe.R"}
        idx_f = {"Left": ["DEF-f_index.01.L", "DEF-f_index.02.L", "DEF-f_index.03.L"], "Right": ["DEF-f_index.01.R", "DEF-f_index.02.R", "DEF-f_index.03.R"]}
    else:
        raise ValueError(naming)

    bones.append(_bone(hips_n, None, pt(0.0, 0.0, 1.0)))
    parent = hips_n
    for i, sp in enumerate(spine_ns):
        z = 1.0 + 0.45 * (i + 1) / len(spine_ns)
        bones.append(_bone(sp, parent, pt(0.0, 0.0, z)))
        parent = sp
    top_spine = parent
    for i, nk in enumerate(neck_ns):
        bones.append(_bone(nk, parent, pt(0.0, 0.0, 1.52 + 0.05 * i)))
        parent = nk
    bones.append(_bone(head_n, parent, pt(0.0, 0.0, 1.62)))

    if naming == "rigify":
        # Add twist segment and control/org noise bones that auto-mapping must skip.
        bones.append(_bone("DEF-upper_arm.L.001", top_spine, pt(0.3, 0.0, 1.45)))
        bones.append(_bone("ORG-spine", None, pt(0.0, 0.0, 1.0)))
        bones.append(_bone("MCH-thigh_ik.L", None, pt(0.1, 0.0, 0.9)))
    if naming == "unreal":
        bones.append(_bone("upperarm_twist_01_l", top_spine, pt(0.3, 0.0, 1.45)))

    drop = float(np.tan(np.radians(a_pose_deg)))
    for sd, sgn in (("Left", 1.0), ("Right", -1.0)):
        # Optionally swap left/right bone positions to test validation.
        eff_sgn = -sgn if swap_lr == "both" else sgn
        leg_sgn = -sgn if swap_lr in ("both", "legs") else sgn

        bones.append(_bone(clav[sd], top_spine, pt(0.05 * eff_sgn, 0.0, 1.45)))
        bones.append(_bone(uarm[sd], clav[sd], pt(0.18 * eff_sgn, 0.0, 1.45)))
        bones.append(_bone(farm[sd], uarm[sd], pt(0.45 * eff_sgn, 0.0, 1.45 - 0.27 * drop)))
        bones.append(_bone(hand[sd], farm[sd], pt(0.70 * eff_sgn, 0.0, 1.45 - 0.52 * drop)))
        prev_f = hand[sd]
        for k, fn in enumerate(idx_f[sd]):
            bones.append(_bone(fn, prev_f, pt((0.76 + 0.03 * k) * eff_sgn, 0.0, 1.45 - (0.58 + 0.03 * k) * drop)))
            prev_f = fn

        bones.append(_bone(thigh[sd], hips_n, pt(0.10 * leg_sgn, 0.0, 0.90)))
        bones.append(_bone(shin[sd], thigh[sd], pt(0.10 * leg_sgn, -0.02, 0.48)))
        bones.append(_bone(foot[sd], shin[sd], pt(0.10 * leg_sgn, 0.01, 0.08)))
        bones.append(_bone(toe[sd], foot[sd], pt(0.10 * leg_sgn, -0.13, 0.01)))

    return {
        "name": "TestRig",
        "matrix_world": np.eye(4).tolist(),
        "bound_meshes": ["Body"],
        "mesh_z_bounds": [0.0, 1.8 * scale],
        "bone_low_verts": {},
        "bones": bones,
    }


def _make_soma_bvh(
    tmp_path: Path,
    frames: int = 8,
    *,
    bounce: bool = False,
    root_yaw: bool = False,
) -> Path:
    names = [
        "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
        "RightLeg", "RightShin", "RightFoot", "RightToeBase",
    ]
    parents = [-1, 0, 1, 2, 3, 4, 5, 3, 7, 8, 9, 3, 11, 12, 13, 0, 15, 16, 17, 0, 19, 20, 21]
    rest = [
        [0.0, 0.95, 0.0],
        [0.0, 1.07, 0.0], [0.0, 1.19, 0.0], [0.0, 1.32, 0.0],
        [0.0, 1.50, 0.0], [0.0, 1.56, 0.0], [0.0, 1.62, 0.0],
        [0.05, 1.44, 0.0], [0.18, 1.44, 0.0], [0.45, 1.44, 0.0], [0.70, 1.44, 0.0],
        [-0.05, 1.44, 0.0], [-0.18, 1.44, 0.0], [-0.45, 1.44, 0.0], [-0.70, 1.44, 0.0],
        [0.10, 0.90, 0.0], [0.10, 0.48, 0.02], [0.10, 0.08, -0.01], [0.10, 0.01, 0.13],
        [-0.10, 0.90, 0.0], [-0.10, 0.48, 0.02], [-0.10, 0.08, -0.01], [-0.10, 0.01, 0.13],
    ]
    rots = np.tile(np.eye(3), (frames, len(names), 1, 1))
    root_pos = np.tile(np.array([0.0, 0.95, 0.0]), (frames, 1))
    for t in range(frames):
        # Torso bend split across Spine1/Spine2/Chest
        bend = rot_x(24.0 * t / max(1, frames - 1)) @ rot_z(15.0 * t / max(1, frames - 1))
        rots[t, 1] = bend
        rots[t, 8] = rot_z(30.0) @ rot_y(15.0)
        root_pos[t, 0] = 0.05 * t
        root_pos[t, 2] = 0.03 * t
        if bounce:
            root_pos[t, 1] = 0.95 + 0.30 * np.sin(np.pi * t / max(1, frames - 1))
        if root_yaw:
            rots[t, 0] = rot_y(45.0 * t / max(1, frames - 1))
    m = Motion(
        fps=30.0,
        joint_names=np.array(names),
        parents=np.array(parents, dtype=np.int64),
        rest_positions=np.array(rest, dtype=np.float64),
        rest_orientations=np.tile(np.eye(3), (len(names), 1, 1)),
        rotations=rots,
        root_positions=root_pos,
    )
    out = tmp_path / "source.bvh"
    write_bvh(m, out)
    return out


@pytest.mark.parametrize("naming", ["mixamo", "unreal", "unity", "vrm", "rigify"])
def test_auto_map_all_conventions(naming: str) -> None:
    rig = _make_rig(naming, num_spines=3)
    mapping, spine_chain, neck_chain = auto_map_bones(rig["bones"])
    assert _missing_required(mapping, spine_chain) == []
    assert len(spine_chain) == 3
    assert len(neck_chain) == 1
    assert "left_index1" in mapping and "right_index3" in mapping
    if naming == "mixamo":
        assert mapping["left_thigh"] == "mixamorig:LeftUpLeg"
        assert mapping["left_shin"] == "mixamorig:LeftLeg"
    if naming == "unreal":
        assert mapping["left_thigh"] == "thigh_l"
        assert mapping["left_shin"] == "calf_l"
        assert "twist" not in mapping["left_upper_arm"].lower()
    if naming == "rigify":
        assert all(nm.startswith("DEF-") for nm in mapping.values())
        assert mapping["left_upper_arm"] == "DEF-upper_arm.L"
    left, fwd, up = validate_mapping(rig["bones"], mapping, spine_chain, neck_chain)
    np.testing.assert_allclose(left, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(fwd, [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-6)


@pytest.mark.parametrize("raw,expected", [
    ("mixamorig1:LeftUpLeg", ("upleg", "L")),
    ("DEF-upper_arm.L", ("upperarm", "L")),
    ("J_Bip_R_LowerLeg", ("lowerleg", "R")),
    ("Bip001 L_Forearm", ("forearm", "L")),
    ("thigh_r", ("thigh", "R")),
    ("pelvis", ("pelvis", None)),
])
def test_normalize_bone_name(raw: str, expected: tuple[str, str | None]) -> None:
    assert normalize_bone_name(raw) == expected


@pytest.mark.parametrize("swap", ["legs", "both"])
def test_swapped_left_right_raises(swap: str) -> None:
    rig = _make_rig("mixamo", swap_lr=swap)
    mapping, spine_chain, neck_chain = auto_map_bones(rig["bones"])
    with pytest.raises(CameraFluxError, match="swapped"):
        validate_mapping(rig["bones"], mapping, spine_chain, neck_chain)


@pytest.mark.parametrize("num_spines", [3, 5])
def test_spine_distribution_matches_chest_and_pelvis(tmp_path: Path, num_spines: int) -> None:
    bvh_path = _make_soma_bvh(tmp_path)
    src = parse_motion_bvh(bvh_path)
    rig = _make_rig("unreal", num_spines=num_spines)
    mapping, spine_chain, neck_chain = auto_map_bones(rig["bones"])
    assert len(spine_chain) == num_spines
    left, fwd, up = validate_mapping(rig["bones"], mapping, spine_chain, neck_chain)
    anim_bones, hips_bone, quats, hips_loc, scale, _, _, _, _, _ = compute_retarget_data(
        src, rig, mapping, spine_chain, neck_chain, left, fwd, up, keep_heading=True
    )
    assert abs(scale - 1.0) < 1e-2

    # Reconstruct top spine (chest) world rotation by multiplying local quats along hips->spine_chain.
    def q_to_r(q: np.ndarray) -> np.ndarray:
        w, x, y, z = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)

    ai = {n: i for i, n in enumerate(anim_bones)}
    sidx = {n: i for i, n in enumerate(src.names)}
    for t in range(len(quats)):
        r = q_to_r(quats[t, ai[hips_bone]])
        for sp in spine_chain:
            r = r @ q_to_r(quats[t, ai[sp]])
        expected = src.world_rot[t, sidx["Chest"]]
        ang = float(np.degrees(np.linalg.norm(_rot_to_rotvec(r.T @ expected))))
        assert ang < 0.05, f"spine={num_spines} frame={t} chest error={ang:.4f} deg"


@pytest.mark.parametrize("height_scale", [2.0, 0.5])
def test_character_height_scaling(tmp_path: Path, height_scale: float) -> None:
    bvh_path = _make_soma_bvh(tmp_path)
    src = parse_motion_bvh(bvh_path)
    rig = _make_rig("unity", scale=height_scale)
    mapping, spine_chain, neck_chain = auto_map_bones(rig["bones"])
    left, fwd, up = validate_mapping(rig["bones"], mapping, spine_chain, neck_chain)
    _, _, _, hips_loc, scale, _, _, _, _, _ = compute_retarget_data(
        src, rig, mapping, spine_chain, neck_chain, left, fwd, up, keep_heading=True
    )
    assert abs(scale - height_scale) < 0.05
    # Verify hips horizontal displacement equals source displacement * scale.
    src_dx = src.world_pos[:, 0, 0] - src.world_pos[0, 0, 0]
    got_dx = hips_loc[:, 0] - hips_loc[0, 0]
    np.testing.assert_allclose(got_dx, scale * src_dx, atol=1e-4)


def test_missing_bones_writes_template_and_custom_map_loads(tmp_path: Path) -> None:
    bones = [
        _bone("torso_a", None, (0.0, 0.0, 1.0)),
        _bone("torso_b", "torso_a", (0.0, 0.0, 1.3)),
        _bone("noggin", "torso_b", (0.0, 0.0, 1.6)),
    ]
    mapping, spine_chain, _ = auto_map_bones(bones)
    missing = _missing_required(mapping, spine_chain)
    assert missing
    tpl = tmp_path / "bones.json"
    write_bone_map_template(tpl, mapping, missing, bones)
    data = json.loads(tpl.read_text(encoding="utf-8"))
    assert data["_found_bones"] == ["torso_a", "torso_b", "noggin"]
    assert data["_missing_required"] == missing

    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps({"Hips": "torso_a", "Spine1": "torso_b", "Head": "noggin"}), encoding="utf-8")
    cm, csp, _ = load_custom_bone_map(custom, bones)
    assert cm["hips"] == "torso_a"
    assert csp == ["torso_b"]

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"Hips": "does_not_exist"}), encoding="utf-8")
    with pytest.raises(CameraFluxError, match="does not exist"):
        load_custom_bone_map(bad, bones)


def test_select_armature_picks_bound_and_flags_ambiguous() -> None:
    good = _make_rig("mixamo")
    empty = {"name": "PropRig", "bound_meshes": [], "bones": [_bone("prop", None, (0, 0, 0))]}
    chosen, _, _, _ = select_armature([empty, good], None)
    assert chosen["name"] == "TestRig"

    second = _make_rig("unreal")
    second["name"] = "HeroTwo"
    with pytest.raises(CameraFluxError, match="TestRig.*HeroTwo|HeroTwo.*TestRig"):
        select_armature([good, second], None)


def test_heading_alignment_backwards_sideways_and_lying_down(tmp_path: Path) -> None:
    # Frame 0: lying down (90 deg pitch around X); frames 1..3: standing turned 120 deg around vertical Y.
    bvh_path = _make_soma_bvh(tmp_path, frames=4)
    src = parse_motion_bvh(bvh_path)
    src_idx = {n: i for i, n in enumerate(src.names)}
    r_lying = rot_x(90.0)
    r_yaw = rot_z(120.0)  # Blender Z-up vertical axis

    def _apply_global(t: int, r: np.ndarray) -> None:
        pivot = src.world_pos[t, 0].copy()
        src.world_pos[t] = (src.world_pos[t] - pivot) @ r.T + pivot
        src.world_rot[t] = np.einsum("ij,njk->nik", r, src.world_rot[t])

    _apply_global(0, r_lying)
    for t in range(1, 4):
        _apply_global(t, r_yaw)

    rig = _make_rig("mixamo")
    mapping, spine_chain, neck_chain = auto_map_bones(rig["bones"])
    left, fwd, up = validate_mapping(rig["bones"], mapping, spine_chain, neck_chain)

    _, _, _, _, _, _, _, _, warnings, q_align = compute_retarget_data(
        src, rig, mapping, spine_chain, neck_chain, left, fwd, up, keep_heading=False
    )
    assert any("frame 2" in w.lower() for w in warnings), f"expected frame 2 warning, got {warnings}"

    # Verify frame 2 (index 1) thigh line aligns with character left within 1 deg.
    l_leg, r_leg = src_idx["LeftLeg"], src_idx["RightLeg"]
    hip_line = (src.world_pos[1, l_leg] - src.world_pos[1, r_leg]) @ q_align.T
    hip_xy = np.array([hip_line[0], hip_line[1], 0.0])
    hip_xy /= np.linalg.norm(hip_xy)
    ang = float(np.degrees(np.arccos(np.clip(np.dot(hip_xy, left), -1.0, 1.0))))
    assert ang < 1.0

    # keep_heading=True leaves video heading untouched and emits no warning.
    _, _, _, _, _, _, _, _, warn_keep, q_keep = compute_retarget_data(
        src, rig, mapping, spine_chain, neck_chain, left, fwd, up, keep_heading=True
    )
    assert warn_keep == []
    np.testing.assert_allclose(q_keep, np.eye(3), atol=1e-6)


def test_in_place_zeros_horizontal_root_keeps_bounce_and_rotations(tmp_path: Path) -> None:
    bvh_path = _make_soma_bvh(tmp_path, frames=12, bounce=True, root_yaw=True)
    src = parse_motion_bvh(bvh_path)
    rig = _make_rig("mixamo")
    mapping, spine_chain, neck_chain = auto_map_bones(rig["bones"])
    left, fwd, up = validate_mapping(rig["bones"], mapping, spine_chain, neck_chain)
    args = (src, rig, mapping, spine_chain, neck_chain, left, fwd, up)

    out_norm = compute_retarget_data(*args)
    out_ip = compute_retarget_data(*args, in_place=True)
    assert out_ip[0] == out_norm[0]
    assert out_ip[1] == out_norm[1]
    # All bone rotations (including hips facing yaw) are identical.
    np.testing.assert_allclose(out_ip[2], out_norm[2], atol=1e-12)
    hips_norm, hips_ip = out_norm[3], out_ip[3]

    # Horizontal (Blender XY) root travel is removed in-place.
    assert float(np.ptp(hips_ip[:, 0])) < 1e-7
    assert float(np.ptp(hips_ip[:, 1])) < 1e-7
    assert float(np.ptp(hips_norm[:, 0])) > 0.05
    assert float(np.ptp(hips_norm[:, 1])) > 0.05

    # Vertical bounce/jump trajectory is preserved and non-trivial.
    np.testing.assert_allclose(hips_ip[:, 2], hips_norm[:, 2], atol=1e-7)
    assert float(np.ptp(hips_ip[:, 2])) > 0.1

    # Root facing rotation is preserved (hips yaw changes over time).
    anim_bones, hips_bone = out_ip[0], out_ip[1]
    hi = anim_bones.index(hips_bone)
    assert float(np.max(np.abs(out_ip[2][:, hi] - out_ip[2][0, hi]))) > 0.01


def test_invalid_preset_raises(tmp_path: Path) -> None:
    assert EXPORT_PRESETS == ("blender", "unity", "unreal")
    with pytest.raises(CameraFluxError, match="preset"):
        apply_to_character(
            tmp_path / "motion.bvh",
            tmp_path / "hero.fbx",
            tmp_path / "out.fbx",
            tmp_path / "blender.exe",
            preset="gltf",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "flags,expected_preset,expected_in_place",
    [
        (["--preset", "unity", "--in-place"], "unity", True),
        (["--preset", "unreal"], "unreal", False),
        (["--preset", "blender"], "blender", False),
        ([], "blender", False),
    ],
)
def test_cli_preset_and_in_place_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    expected_preset: str,
    expected_in_place: bool,
) -> None:
    fake_blender = tmp_path / "blender.exe"
    fake_blender.write_bytes(b"fake")
    monkeypatch.setattr("camera_flux.retarget.find_blender", lambda explicit=None: fake_blender)
    captured: dict = {}

    def _fake_apply(m, c, o, b, **kw):
        captured.update(kw)
        return RetargetReport(
            pairs=[], unmapped=[], scale=1.0, armature_name="A", action_name="m",
            preset=kw.get("preset", "blender"), in_place=kw.get("in_place", False),
        )

    monkeypatch.setattr("camera_flux.retarget.apply_to_character", _fake_apply)
    rc = retarget_main([str(tmp_path / "motion.bvh"), str(tmp_path / "hero.fbx"), *flags])
    assert rc == 0
    assert captured["preset"] == expected_preset
    assert captured["in_place"] is expected_in_place


def test_retarget_report_defaults_and_preset_formatting() -> None:
    rep = RetargetReport(pairs=[], unmapped=[], scale=1.0, armature_name="A", action_name="m")
    assert rep.preset == "blender"
    assert rep.in_place is False
    default_txt = rep.format_short()
    assert "preset" not in default_txt.lower()
    assert "in-place" not in default_txt.lower()

    rep2 = RetargetReport(
        pairs=[], unmapped=[], scale=1.0, armature_name="A", action_name="m",
        preset="unity", in_place=True,
    )
    txt = rep2.format_short()
    assert "unity" in txt.lower()
    assert "in-place" in txt.lower()


def test_retarget_report_short_format() -> None:
    rep = RetargetReport(
        pairs=[("Hips", "mixamorig:Hips"), ("LeftArm", "mixamorig:LeftArm")],
        unmapped=["Eye.L", "Eye.R"],
        scale=1.1,
        warnings=["Muted constraints on animated deform bones (1): DEF-thigh.L"],
        floor_shift_m=-0.02,
        armature_name="Armature",
        action_name="jump",
    )
    txt = rep.format_short()
    assert "Retargeted 2 bones" in txt
    assert "scale=1.100" in txt
    assert "Muted constraints" in txt


def test_refuses_overwriting_character_same_case_and_default_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bvh_path = _make_soma_bvh(tmp_path)
    char = tmp_path / "hero.fbx"
    char.write_bytes(b"ORIG")
    fake_blender = tmp_path / "blender.exe"
    fake_blender.write_bytes(b"fake")

    # Exact same path
    with pytest.raises(CameraFluxError, match="same"):
        apply_to_character(bvh_path, char, char, fake_blender)
    # Different case on Windows
    upper = tmp_path / "HERO.FBX"
    if _is_same_file(char, upper):
        with pytest.raises(CameraFluxError, match="same"):
            apply_to_character(bvh_path, char, upper, fake_blender)
    # Hardlink to same file
    link = tmp_path / "hero_link.fbx"
    try:
        link.hardlink_to(char)
    except OSError:
        pass
    else:
        with pytest.raises(CameraFluxError, match="same"):
            apply_to_character(bvh_path, char, link, fake_blender)

    # Default output appends _motion and (2) when already present.
    assert _unique_file_path(tmp_path / "hero_motion.fbx") == tmp_path / "hero_motion.fbx"
    (tmp_path / "hero_motion.fbx").write_bytes(b"EXISTING")
    assert _unique_file_path(tmp_path / "hero_motion.fbx") == tmp_path / "hero_motion (2).fbx"

    # CLI default output never overwrites hero.fbx inside the motion folder.
    captured: list[Path] = []
    monkeypatch.setattr("camera_flux.retarget.find_blender", lambda explicit=None: fake_blender)

    def _fake_apply(m, c, o, b, **kw):
        captured.append(Path(o))
        return RetargetReport(pairs=[], unmapped=[], scale=1.0, armature_name="A", action_name="m")

    monkeypatch.setattr("camera_flux.retarget.apply_to_character", _fake_apply)
    assert retarget_main([str(bvh_path), str(char)]) == 0
    assert captured == [tmp_path / "hero_motion (2).fbx"]


def test_unique_bones_json_and_friendly_missing_error(tmp_path: Path) -> None:
    existing = tmp_path / "bones.json"
    existing.write_text('{"user": "filled"}', encoding="utf-8")
    nxt = _unique_file_path(existing)
    assert nxt == tmp_path / "bones (2).json"
    assert existing.read_text(encoding="utf-8") == '{"user": "filled"}'

    msg = _format_missing_bones_error("Arm", ["hips", "left_upper_arm"], [_bone("b1", None, (0, 0, 0))], nxt)
    assert "hips" in msg and "left upper arm" in msg and "b1" in msg
    # --bones hint comes as a separate last sentence.
    sentences = [s.strip() for s in msg.split(". ") if s.strip()]
    assert "--bones" in sentences[-1]
    assert "--bones" not in ". ".join(sentences[:-1])


def test_biped_no_sep_and_trailing_numbers() -> None:
    bones = [
        _bone("Hips_01", None, (0, 0, 1.0)),
        _bone("Spine1", "Hips_01", (0, 0, 1.2)),
        _bone("Chest", "Spine1", (0, 0, 1.4)),
        _bone("Head_01", "Chest", (0, 0, 1.6)),
        _bone("Bip001 L Clavicle", "Chest", (0.05, 0, 1.45)),
        _bone("Bip001 L UpperArm", "Bip001 L Clavicle", (0.18, 0, 1.45)),
        _bone("Bip001 L Forearm", "Bip001 L UpperArm", (0.45, 0, 1.45)),
        _bone("Bip001 L Hand", "Bip001 L Forearm", (0.7, 0, 1.45)),
        _bone("Bip001 L Finger0", "Bip001 L Hand", (0.72, -0.02, 1.44)),
        _bone("Bip001 L Finger01", "Bip001 L Finger0", (0.75, -0.03, 1.43)),
        _bone("Bip001 L Finger1", "Bip001 L Hand", (0.78, 0, 1.45)),
        _bone("Bip001 L Finger11", "Bip001 L Finger1", (0.81, 0, 1.45)),
        _bone("Bip001 L Finger4", "Bip001 L Hand", (0.77, 0.04, 1.45)),
        _bone("Bip001 R Clavicle", "Chest", (-0.05, 0, 1.45)),
        _bone("Bip001 R UpperArm", "Bip001 R Clavicle", (-0.18, 0, 1.45)),
        _bone("Bip001 R Forearm", "Bip001 R UpperArm", (-0.45, 0, 1.45)),
        _bone("Bip001 R Hand", "Bip001 R Forearm", (-0.7, 0, 1.45)),
        _bone("Bip001 L Thigh", "Hips_01", (0.1, 0, 0.9)),
        _bone("Bip001 L Calf", "Bip001 L Thigh", (0.1, 0, 0.5)),
        _bone("Bip001 L Foot", "Bip001 L Calf", (0.1, 0, 0.08)),
        _bone("Bip001 L Toe0", "Bip001 L Foot", (0.1, -0.12, 0.01)),
        _bone("Bip001 R Thigh", "Hips_01", (-0.1, 0, 0.9)),
        _bone("Bip001 R Calf", "Bip001 R Thigh", (-0.1, 0, 0.5)),
        _bone("Bip001 R Foot", "Bip001 R Calf", (-0.1, 0, 0.08)),
        _bone("Bip001 R Toe0", "Bip001 R Foot", (-0.1, -0.12, 0.01)),
    ]
    mapping, spine_chain, _ = auto_map_bones(bones)
    assert mapping["hips"] == "Hips_01"
    assert mapping["head"] == "Head_01"
    assert mapping["left_toe"] == "Bip001 L Toe0"
    assert mapping["left_thumb1"] == "Bip001 L Finger0"
    assert mapping["left_thumb2"] == "Bip001 L Finger01"
    assert mapping["left_index1"] == "Bip001 L Finger1"
    assert mapping["left_index2"] == "Bip001 L Finger11"
    assert mapping["left_pinky1"] == "Bip001 L Finger4"
    assert normalize_bone_name("mixamorigHips") == ("hips", None)
    assert normalize_bone_name("mixamorigLeftUpLeg") == ("upleg", "L")
    assert _missing_required(mapping, spine_chain) == []

    # Ambiguous trailing numbers must NOT silently match.
    ambig = bones + [_bone("Head_02", "Chest", (0, 0, 1.65))]
    # Remove Head_01 and add Head_02 + Head_03 -> neither should be picked!
    ambig = [b for b in ambig if b["name"] != "Head_01"] + [_bone("Head_03", "Chest", (0, 0, 1.68))]
    amap, _, _ = auto_map_bones(ambig)
    assert "head" not in amap

    # Optional bone warnings are short plain sentences.
    warns = _optional_bone_warnings({"hips": "Hips"})
    assert len(warns) == 3
    assert all(w.endswith(".") for w in warns)


def test_retarget_report_simplify_default_and_validation(tmp_path: Path) -> None:
    rep = RetargetReport(pairs=[], unmapped=[], scale=1.0, armature_name="A", action_name="m")
    assert rep.simplify == 0.0
    assert "simplify" not in rep.format_short().lower()
    rep2 = RetargetReport(
        pairs=[], unmapped=[], scale=1.0, armature_name="A", action_name="m", simplify=0.5
    )
    assert rep2.simplify == 0.5
    assert "simplify" in rep2.format_short().lower()

    for bad in (True, np.bool_(True), -0.1, 1.1, float("nan"), float("inf"), 10**400, "0.5", None):
        with pytest.raises(CameraFluxError, match="simplify"):
            apply_to_character(
                tmp_path / "motion.bvh",
                tmp_path / "hero.fbx",
                tmp_path / "out.fbx",
                tmp_path / "blender.exe",
                simplify=bad,  # type: ignore[arg-type]
            )


def test_cli_simplify_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_blender = tmp_path / "blender.exe"
    fake_blender.write_bytes(b"fake")
    monkeypatch.setattr("camera_flux.retarget.find_blender", lambda explicit=None: fake_blender)
    captured: dict = {}

    def _fake_apply(m, c, o, b, **kw):
        captured.update(kw)
        return RetargetReport(
            pairs=[], unmapped=[], scale=1.0, armature_name="A", action_name="m",
            simplify=kw.get("simplify", 0.0),
        )

    monkeypatch.setattr("camera_flux.retarget.apply_to_character", _fake_apply)
    rc = retarget_main([str(tmp_path / "motion.bvh"), str(tmp_path / "hero.fbx"), "--simplify", "0.4"])
    assert rc == 0
    assert captured["simplify"] == pytest.approx(0.4)
    assert captured["preset"] == "blender"


def test_cli_invalid_simplify_returns_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_blender = tmp_path / "blender.exe"
    fake_blender.write_bytes(b"fake")
    monkeypatch.setattr("camera_flux.retarget.find_blender", lambda explicit=None: fake_blender)
    rc = retarget_main([str(tmp_path / "motion.bvh"), str(tmp_path / "hero.fbx"), "--simplify", "2.0"])
    assert rc == 1

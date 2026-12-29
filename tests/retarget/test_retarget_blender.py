"""Blender integration tests for camera_flux.retarget (synthetic rigs built by code)."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from camera_flux.export import find_blender, write_bvh
from camera_flux.retarget import apply_to_character, parse_motion_bvh
from camera_flux.types import CameraFluxError, Motion
from tests.export.helpers import rot_x, rot_y, rot_z

pytestmark = pytest.mark.blender

_BUILD_CHAR_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Matrix, Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

arm_data = bpy.data.armatures.new(cfg.get("arm_name", "Armature"))
arm_obj = bpy.data.objects.new(cfg.get("arm_name", "Armature"), arm_data)
scene.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode="EDIT")

bones_cfg = cfg["bones"]
eb_map = {}
arm_scale = float(cfg.get("arm_scale", 1.0))
for b in bones_cfg:
    eb = arm_data.edit_bones.new(b["name"])
    # Store unscaled edit coords when arm_obj.scale = arm_scale so world coords match spec.
    eb.head = Vector([v / arm_scale for v in b["head"]])
    eb.tail = Vector([v / arm_scale for v in b["tail"]])
    eb.roll = math.radians(float(b.get("roll_deg", 0.0)))
    eb_map[b["name"]] = eb
for b in bones_cfg:
    if b.get("parent"):
        eb_map[b["name"]].parent = eb_map[b["parent"]]

bpy.ops.object.mode_set(mode="OBJECT")
arm_obj.scale = (arm_scale, arm_scale, arm_scale)
if cfg.get("arm_rot_deg"):
    arm_obj.rotation_euler = tuple(math.radians(a) for a in cfg["arm_rot_deg"])
bpy.context.view_layer.update()

# Build a simple box mesh skinned to bones (including feet at z=0 so sole contact is measurable).
if cfg.get("with_mesh", True):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.9 * float(cfg.get("height_scale", 1.0))))
    mesh_obj = bpy.context.active_object
    mesh_obj.name = "HeroMesh"
    hs = float(cfg.get("height_scale", 1.0))
    mesh_obj.scale = (0.3 * hs, 0.2 * hs, 1.8 * hs)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # Assign lowest vertices to left/right foot bones so sole clearance is exact.
    foot_l = cfg.get("foot_l")
    foot_r = cfg.get("foot_r")
    hips_n = cfg["hips"]
    vg_hips = mesh_obj.vertex_groups.new(name=hips_n)
    vg_fl = mesh_obj.vertex_groups.new(name=foot_l) if foot_l else None
    vg_fr = mesh_obj.vertex_groups.new(name=foot_r) if foot_r else None
    for v in mesh_obj.data.vertices:
        if v.co.z < 0.05 * hs and vg_fl and vg_fr:
            if v.co.x >= 0.0:
                vg_fl.add([v.index], 1.0, "REPLACE")
            else:
                vg_fr.add([v.index], 1.0, "REPLACE")
        else:
            vg_hips.add([v.index], 1.0, "REPLACE")
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mesh_obj.parent = arm_obj

# Optional external (not packed) texture on the mesh.
if cfg.get("texture_path"):
    img = bpy.data.images.new("Skin", 8, 8)
    img.filepath_raw = cfg["texture_path"]
    img.file_format = "PNG"
    img.save()
    mat = bpy.data.materials.new("SkinMat")
    mat.use_nodes = True
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(cfg["texture_path"])
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bpy.data.objects["HeroMesh"].data.materials.append(mat)

# Optional constraint to test constraint muting/reporting (e.g. Rigify-style DEF bone).
if cfg.get("add_constraint_on"):
    target_bone = cfg["add_constraint_on"]
    pb = arm_obj.pose.bones[target_bone]
    c = pb.constraints.new(type="COPY_ROTATION")
    c.target = arm_obj
    c.subtarget = cfg["hips"]

# Optional posed character, old action, NLA track, driver, shape key, hiding, and non-Object mode.
if cfg.get("pose_dirty"):
    pb_h = arm_obj.pose.bones[cfg["hips"]]
    pb_h.location = (0.3, -0.2, 0.4)
    pb_h.rotation_mode = "QUATERNION"
    pb_h.rotation_quaternion = (0.8, 0.6, 0.0, 0.0)
    pb_h.scale = (1.5, 1.5, 1.5)
    pb_h.keyframe_insert(data_path="location", frame=1)
    ad = arm_obj.animation_data
    if ad and ad.action:
        track = ad.nla_tracks.new()
        track.strips.new("OldStrip", 1, ad.action)
    drv = arm_obj.pose.bones[cfg["hips"]].driver_add("location", 0).driver
    drv.expression = "0.5"
    if cfg.get("with_mesh", True):
        m = bpy.data.objects["HeroMesh"]
        m.shape_key_add(name="Basis")
        sk = m.shape_key_add(name="Smile")
        sk.value = 0.25

if cfg.get("hide_all"):
    col = bpy.data.collections.new("HiddenRig")
    bpy.context.scene.collection.children.link(col)
    for o in list(bpy.context.scene.objects):
        if o.type in ("ARMATURE", "MESH"):
            for old_c in list(o.users_collection):
                old_c.objects.unlink(o)
            col.objects.link(o)
            o.hide_viewport = True
            o.hide_select = True
            o.hide_set(True)
    col.hide_viewport = True
    bpy.context.view_layer.layer_collection.children["HiddenRig"].hide_viewport = True

if cfg.get("save_mode"):
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.hide_viewport = False
    arm_obj.hide_set(False)
    bpy.ops.object.mode_set(mode=cfg["save_mode"])

out_path = Path(cfg["out_path"])
out_path.parent.mkdir(parents=True, exist_ok=True)
ext = out_path.suffix.lower()
if ext == ".fbx":
    bpy.ops.export_scene.fbx(filepath=str(out_path), use_selection=False, add_leaf_bones=False, bake_anim=False)
elif ext in (".glb", ".gltf"):
    bpy.ops.export_scene.gltf(filepath=str(out_path), export_format="GLB" if ext == ".glb" else "GLTF_SEPARATE")
elif ext == ".blend":
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
else:
    raise ValueError(f"Unsupported test char ext: {ext}")
"""

_INSPECT_RETARGET_SCRIPT = r"""
import json, sys
from pathlib import Path
import bpy
from mathutils import Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.wm.fbx_import(filepath=cfg["fbx_path"])

arm = [o for o in scene.objects if o.type == "ARMATURE"][0]
meshes = [o for o in scene.objects if o.type == "MESH"]
act = arm.animation_data.action if arm.animation_data else None
xs = []
key_counts = []
if act is not None:
    if hasattr(act, "layers"):
        for l in act.layers:
            for st in l.strips:
                for bag in st.channelbags:
                    for fc in bag.fcurves:
                        xs.extend(float(kp.co.x) for kp in fc.keyframe_points)
                        key_counts.append(len(fc.keyframe_points))
    elif hasattr(act, "fcurves"):
        for fc in act.fcurves:
            xs.extend(float(kp.co.x) for kp in fc.keyframe_points)
            key_counts.append(len(fc.keyframe_points))

bone_names = [b.name for b in arm.data.bones]
rest_heads = {b.name: list(arm.matrix_world @ b.head_local) for b in arm.data.bones}
frames = int(cfg["frames"])
track_bones = cfg["track_bones"]
anim_heads = []
mesh_min_z = []

for fr in range(1, frames + 1):
    scene.frame_set(fr)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = arm.evaluated_get(deps)
    anim_heads.append({bn: list(ev.matrix_world @ ev.pose.bones[bn].head) for bn in track_bones})
    mz = None
    if meshes:
        mz = float("inf")
        for m in meshes:
            mev = m.evaluated_get(deps)
            md = mev.to_mesh()
            mmw = mev.matrix_world
            for v in md.vertices:
                z = (mmw @ v.co).z
                if z < mz:
                    mz = z
            mev.to_mesh_clear()
    mesh_min_z.append(mz)

out = {
    "bone_names": bone_names,
    "rest_heads": rest_heads,
    "mesh_count": len(meshes),
    "action_name": act.name if act else None,
    "key_range": [min(xs), max(xs)] if xs else None,
    "key_counts": key_counts,
    "fps": float(scene.render.fps) / float(scene.render.fps_base),
    "anim_heads": anim_heads,
    "mesh_min_z": mesh_min_z,
}
Path(cfg["out_json"]).write_text(json.dumps(out), encoding="utf-8")
"""


def _blender_exe() -> Path:
    exe = find_blender()
    assert exe is not None, "Blender 4.5+ is required for @pytest.mark.blender tests"
    return exe


def _run_py(blender: Path, script_path: Path, cfg: dict, tmp_path: Path, name: str) -> None:
    cfg_path = tmp_path / f"{name}.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    proc = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--offline-mode", "--python-exit-code", "1", "--python", str(script_path), "--", str(cfg_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Blender script failed ({name}):\n{proc.stderr}\n{proc.stdout}"


def _build_char_bones(
    naming: str,
    *,
    num_spines: int = 3,
    height_scale: float = 1.0,
    a_pose_deg: float = 0.0,
    roll_deg: float = 0.0,
    odd_tails: bool = False,
) -> tuple[list[dict], dict[str, str]]:
    """Return ``(bones_cfg, slot_to_name)`` for a synthetic Blender Z-up character."""
    def p(x: float, y: float, z: float) -> list[float]:
        return [x * height_scale, y * height_scale, z * height_scale]

    def tail(head: list[float], default_off: tuple[float, float, float]) -> list[float]:
        if odd_tails:
            return [head[0] + 0.1 * height_scale, head[1], head[2]]
        return [head[0] + default_off[0] * height_scale, head[1] + default_off[1] * height_scale, head[2] + default_off[2] * height_scale]

    if naming == "mixamo":
        names = {
            "hips": "mixamorig:Hips",
            "spines": ["mixamorig:Spine"] + [f"mixamorig:Spine{i}" for i in range(1, num_spines)],
            "neck": "mixamorig:Neck", "head": "mixamorig:Head",
            "left_clav": "mixamorig:LeftShoulder", "right_clav": "mixamorig:RightShoulder",
            "left_uarm": "mixamorig:LeftArm", "right_uarm": "mixamorig:RightArm",
            "left_farm": "mixamorig:LeftForeArm", "right_farm": "mixamorig:RightForeArm",
            "left_hand": "mixamorig:LeftHand", "right_hand": "mixamorig:RightHand",
            "left_thigh": "mixamorig:LeftUpLeg", "right_thigh": "mixamorig:RightUpLeg",
            "left_shin": "mixamorig:LeftLeg", "right_shin": "mixamorig:RightLeg",
            "left_foot": "mixamorig:LeftFoot", "right_foot": "mixamorig:RightFoot",
            "left_toe": "mixamorig:LeftToeBase", "right_toe": "mixamorig:RightToeBase",
        }
    elif naming == "unreal":
        names = {
            "hips": "pelvis",
            "spines": [f"spine_0{i+1}" for i in range(num_spines)],
            "neck": "neck_01", "head": "head",
            "left_clav": "clavicle_l", "right_clav": "clavicle_r",
            "left_uarm": "upperarm_l", "right_uarm": "upperarm_r",
            "left_farm": "lowerarm_l", "right_farm": "lowerarm_r",
            "left_hand": "hand_l", "right_hand": "hand_r",
            "left_thigh": "thigh_l", "right_thigh": "thigh_r",
            "left_shin": "calf_l", "right_shin": "calf_r",
            "left_foot": "foot_l", "right_foot": "foot_r",
            "left_toe": "ball_l", "right_toe": "ball_r",
        }
    else:
        raise ValueError(naming)

    bones: list[dict] = []
    def add(nm: str, parent: str | None, head: list[float], toff: tuple[float, float, float]) -> None:
        bones.append({"name": nm, "parent": parent, "head": head, "tail": tail(head, toff), "roll_deg": roll_deg})

    add(names["hips"], None, p(0, 0, 1.0), (0, 0, 0.12))
    par = names["hips"]
    for i, sp in enumerate(names["spines"]):
        z = 1.0 + 0.45 * (i + 1) / len(names["spines"])
        add(sp, par, p(0, 0, z), (0, 0, 0.1))
        par = sp
    top_sp = par
    add(names["neck"], top_sp, p(0, 0, 1.52), (0, 0, 0.08))
    add(names["head"], names["neck"], p(0, 0, 1.62), (0, 0, 0.18))

    drop = math.tan(math.radians(a_pose_deg))
    for sd, sgn in (("left", 1.0), ("right", -1.0)):
        add(names[f"{sd}_clav"], top_sp, p(0.05 * sgn, 0, 1.45), (0.12 * sgn, 0, 0))
        add(names[f"{sd}_uarm"], names[f"{sd}_clav"], p(0.18 * sgn, 0, 1.45), (0.25 * sgn, 0, -0.25 * drop))
        add(names[f"{sd}_farm"], names[f"{sd}_uarm"], p(0.45 * sgn, 0, 1.45 - 0.27 * drop), (0.25 * sgn, 0, -0.25 * drop))
        add(names[f"{sd}_hand"], names[f"{sd}_farm"], p(0.70 * sgn, 0, 1.45 - 0.52 * drop), (0.1 * sgn, 0, -0.1 * drop))
        add(names[f"{sd}_thigh"], names["hips"], p(0.10 * sgn, 0, 0.90), (0, 0, -0.4))
        add(names[f"{sd}_shin"], names[f"{sd}_thigh"], p(0.10 * sgn, -0.02, 0.48), (0, 0, -0.4))
        add(names[f"{sd}_foot"], names[f"{sd}_shin"], p(0.10 * sgn, 0.01, 0.08), (0, -0.12, -0.06))
        add(names[f"{sd}_toe"], names[f"{sd}_foot"], p(0.10 * sgn, -0.13, 0.01), (0, -0.08, 0))

    flat_map = {k: v for k, v in names.items() if isinstance(v, str)}
    return bones, flat_map


def _make_dance_or_jump_bvh(tmp_path: Path, *, folder_name: str = "clip_test", jump: bool = False, frames: int = 16) -> Path:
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
        [0.10, 0.90, 0.0], [0.10, 0.48, 0.02], [0.10, 0.08, -0.01], [0.10, 0.0, 0.13],
        [-0.10, 0.90, 0.0], [-0.10, 0.48, 0.02], [-0.10, 0.08, -0.01], [-0.10, 0.0, 0.13],
    ]
    rots = np.tile(np.eye(3), (frames, len(names), 1, 1))
    root_pos = np.tile(np.array([0.0, 0.95, 0.0]), (frames, 1))

    for t in range(frames):
        phase = t / max(1, frames - 1)
        rots[t, 1] = rot_x(12.0 * math.sin(phase * math.pi))
        rots[t, 8] = rot_z(35.0 * math.sin(phase * math.pi)) @ rot_y(15.0 * phase)
        rots[t, 9] = rot_y(-45.0 * math.sin(phase * math.pi))
        rots[t, 12] = rot_z(-25.0 * math.cos(phase * math.pi))
        rots[t, 13] = rot_y(30.0 * phase)
        if jump:
            # First 4 and last 4 frames stand on the floor; middle frames jump +0.45 m.
            if 4 <= t < frames - 4:
                jp = (t - 4) / max(1, frames - 9)
                root_pos[t, 1] = 0.95 + 0.45 * math.sin(jp * math.pi)
            root_pos[t, 2] = 0.08 * t
        else:
            rots[t, 15] = rot_x(-20.0 * math.sin(phase * math.pi))
            rots[t, 16] = rot_x(30.0 * math.sin(phase * math.pi))
            root_pos[t, 0] = 0.04 * t
            root_pos[t, 2] = 0.03 * t

    m = Motion(
        fps=25.0,
        joint_names=np.array(names),
        parents=np.array(parents, dtype=np.int64),
        rest_positions=np.array(rest, dtype=np.float64),
        rest_orientations=np.tile(np.eye(3), (len(names), 1, 1)),
        rotations=rots,
        root_positions=root_pos,
    )
    out = tmp_path / folder_name / "motion.bvh"
    write_bvh(m, out)
    return out


def _assert_accuracy(
    tmp_path: Path,
    blender: Path,
    bvh_path: Path,
    out_fbx: Path,
    cmap: dict[str, str],
    expected_scale: float,
    *,
    expect_mesh: bool = True,
    expect_action: str | None = None,
    check_floor: bool = True,
) -> dict:
    inspect_script = tmp_path / "inspect_rt.py"
    inspect_script.write_text(_INSPECT_RETARGET_SCRIPT, encoding="utf-8")
    out_json = tmp_path / f"res_{out_fbx.stem}.json"
    src = parse_motion_bvh(bvh_path)
    sidx = {n: i for i, n in enumerate(src.names)}
    frames = src.world_pos.shape[0]

    track = [
        cmap["hips"],
        cmap["left_uarm"], cmap["left_farm"], cmap["left_hand"],
        cmap["right_uarm"], cmap["right_farm"], cmap["right_hand"],
        cmap["left_thigh"], cmap["left_shin"], cmap["left_foot"],
        cmap["right_thigh"], cmap["right_shin"], cmap["right_foot"],
    ]
    _run_py(
        blender,
        inspect_script,
        {"fbx_path": str(out_fbx), "frames": frames, "track_bones": track, "out_json": str(out_json)},
        tmp_path,
        f"ins_{out_fbx.stem}",
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["key_range"] == [1.0, float(frames)]
    assert abs(data["fps"] - src.fps) < 1e-3
    assert (data["mesh_count"] > 0) == expect_mesh
    if expect_action is not None:
        assert data["action_name"] == expect_action

    # Limb direction error < 1 deg on every frame.
    pairs = [
        ("LeftArm", "LeftForeArm", cmap["left_uarm"], cmap["left_farm"]),
        ("LeftForeArm", "LeftHand", cmap["left_farm"], cmap["left_hand"]),
        ("RightArm", "RightForeArm", cmap["right_uarm"], cmap["right_farm"]),
        ("RightForeArm", "RightHand", cmap["right_farm"], cmap["right_hand"]),
        ("LeftLeg", "LeftShin", cmap["left_thigh"], cmap["left_shin"]),
        ("LeftShin", "LeftFoot", cmap["left_shin"], cmap["left_foot"]),
        ("RightLeg", "RightShin", cmap["right_thigh"], cmap["right_shin"]),
        ("RightShin", "RightFoot", cmap["right_shin"], cmap["right_foot"]),
    ]
    max_deg = 0.0
    for t in range(frames):
        heads = data["anim_heads"][t]
        for sp, sc_n, cp, cc in pairs:
            ds = src.world_pos[t, sidx[sc_n]] - src.world_pos[t, sidx[sp]]
            ds /= np.linalg.norm(ds)
            dc = np.array(heads[cc]) - np.array(heads[cp])
            dc /= np.linalg.norm(dc)
            deg = math.degrees(math.acos(float(np.clip(np.dot(ds, dc), -1.0, 1.0))))
            max_deg = max(max_deg, deg)
    assert max_deg < 1.0, f"max limb error {max_deg:.3f} deg"

    # Hips path error < 5 mm (relative to turned source when keep_heading=False).
    hips_arr = np.array([data["anim_heads"][t][cmap["hips"]] for t in range(frames)])
    src_hips = src.world_pos[:, sidx["Hips"]]
    hips_err_mm = float(np.linalg.norm((hips_arr - hips_arr[0]) - expected_scale * (src_hips - src_hips[0]), axis=-1).max()) * 1000.0
    assert hips_err_mm < 5.0, f"hips path error {hips_err_mm:.3f} mm"

    if check_floor and expect_mesh:
        min_z = min(data["mesh_min_z"])
        assert abs(min_z) < 0.01, f"lowest mesh sole {min_z * 100:.2f} cm from floor"

    return data


@pytest.mark.parametrize("label,naming,ext,arm_scale,a_pose,roll,odd_tails,spines,hscale", [
    ("mixamo_001_tpose", "mixamo", ".fbx", 0.01, 0.0, 0.0, False, 3, 1.0),
    ("unreal_apose_roll", "unreal", ".fbx", 1.0, 32.0, 37.0, False, 5, 1.0),
    ("gltf_odd_tails", "mixamo", ".glb", 1.0, 20.0, 15.0, True, 3, 1.0),
    ("tall_2x", "unreal", ".fbx", 1.0, 15.0, 0.0, False, 3, 2.0),
    ("short_05x", "unreal", ".fbx", 1.0, 15.0, 0.0, False, 3, 0.5),
])
def test_retarget_synthetic_characters(
    tmp_path: Path,
    label: str,
    naming: str,
    ext: str,
    arm_scale: float,
    a_pose: float,
    roll: float,
    odd_tails: bool,
    spines: int,
    hscale: float,
) -> None:
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")

    bones_cfg, cmap = _build_char_bones(
        naming,
        num_spines=spines,
        height_scale=hscale,
        a_pose_deg=a_pose,
        roll_deg=roll,
        odd_tails=odd_tails,
    )
    char_path = tmp_path / f"{label}{ext}"
    _run_py(
        blender,
        build_script,
        {
            "bones": bones_cfg,
            "arm_scale": arm_scale,
            "height_scale": hscale,
            "hips": cmap["hips"],
            "foot_l": cmap["left_foot"],
            "foot_r": cmap["right_foot"],
            "out_path": str(char_path),
        },
        tmp_path,
        f"build_{label}",
    )

    bvh_path = _make_dance_or_jump_bvh(tmp_path, folder_name=f"video_{label}")
    out_fbx = tmp_path / f"{label}_out.fbx"
    report = apply_to_character(bvh_path, char_path, out_fbx, blender)
    assert abs(report.scale - hscale) < 0.05
    data = _assert_accuracy(
        tmp_path, blender, bvh_path, out_fbx, cmap, report.scale,
        expect_action=f"video_{label}",
    )
    # Original bone names must be preserved unchanged.
    assert set(data["bone_names"]) == {b["name"] for b in bones_cfg}


def test_retarget_jump_no_mesh_turkish_and_constraints(tmp_path: Path) -> None:
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")
    bones_cfg, cmap = _build_char_bones("mixamo", height_scale=1.2, a_pose_deg=10.0)

    # 1. Jump clip: feet leave floor and land cleanly on z = 0.
    char_fbx = tmp_path / "jumper.fbx"
    _run_py(
        blender, build_script,
        {"bones": bones_cfg, "height_scale": 1.2, "hips": cmap["hips"], "foot_l": cmap["left_foot"], "foot_r": cmap["right_foot"], "out_path": str(char_fbx)},
        tmp_path, "build_jumper",
    )
    jump_bvh = _make_dance_or_jump_bvh(tmp_path, folder_name="jump_clip", jump=True)
    turkish_out = tmp_path / "Türkçe klasör şğİ" / "zıplama çıktısı.fbx"
    report = apply_to_character(jump_bvh, char_fbx, turkish_out, blender)
    data = _assert_accuracy(tmp_path, blender, jump_bvh, turkish_out, cmap, report.scale, expect_action="jump_clip")
    zs = data["mesh_min_z"]
    assert abs(min(zs[:4])) < 0.01
    assert max(zs) > 0.45 * report.scale * 0.85  # peak jump scales with leg length
    assert abs(min(zs[-4:])) < 0.01

    # 2. --no-mesh exports animation only.
    nomesh_out = tmp_path / "nomesh.fbx"
    apply_to_character(jump_bvh, char_fbx, nomesh_out, blender, with_mesh=False)
    _assert_accuracy(tmp_path, blender, jump_bvh, nomesh_out, cmap, report.scale, expect_mesh=False, check_floor=False)

    # 3. .blend character with constraint on deform bone -> mutes & reports warning.
    char_blend = tmp_path / "constrained.blend"
    _run_py(
        blender, build_script,
        {
            "bones": bones_cfg, "height_scale": 1.2, "hips": cmap["hips"],
            "foot_l": cmap["left_foot"], "foot_r": cmap["right_foot"],
            "add_constraint_on": cmap["left_thigh"],
            "out_path": str(char_blend),
        },
        tmp_path, "build_blend",
    )
    blend_out = tmp_path / "from_blend.fbx"
    rep_blend = apply_to_character(jump_bvh, char_blend, blend_out, blender)
    assert any("constraint" in w.lower() for w in rep_blend.warnings)
    _assert_accuracy(tmp_path, blender, jump_bvh, blend_out, cmap, rep_blend.scale)


def _make_turned_jump_bvh(tmp_path: Path, yaw_deg: float, frames: int = 12) -> Path:
    """Build a jump clip turned around vertical Y by ``yaw_deg``, jumping forward."""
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
        [0.10, 0.90, 0.0], [0.10, 0.48, 0.02], [0.10, 0.08, -0.01], [0.10, 0.0, 0.13],
        [-0.10, 0.90, 0.0], [-0.10, 0.48, 0.02], [-0.10, 0.08, -0.01], [-0.10, 0.0, 0.13],
    ]
    r_yaw = rot_y(yaw_deg)
    rots = np.tile(np.eye(3), (frames, len(names), 1, 1))
    root_pos = np.zeros((frames, 3), dtype=np.float64)
    for t in range(frames):
        phase = t / max(1, frames - 1)
        rots[t, 0] = r_yaw
        rots[t, 8] = rot_z(35.0 * math.sin(phase * math.pi))
        rots[t, 9] = rot_y(-40.0 * math.sin(phase * math.pi))
        # Actor jumps forward along its own facing (+Z rotated by r_yaw).
        fwd = r_yaw @ np.array([0.0, 0.0, 0.12 * t])
        y_jump = 0.0
        if 3 <= t < frames - 3:
            y_jump = 0.40 * math.sin((t - 3) / max(1, frames - 7) * math.pi)
        root_pos[t] = np.array([0.8 + fwd[0], 0.95 + y_jump, -0.5 + fwd[2]])

    m = Motion(
        fps=25.0,
        joint_names=np.array(names),
        parents=np.array(parents, dtype=np.int64),
        rest_positions=np.array(rest, dtype=np.float64),
        rest_orientations=np.tile(np.eye(3), (len(names), 1, 1)),
        rotations=rots,
        root_positions=root_pos,
    )
    out = tmp_path / "turned_jump" / "motion.bvh"
    write_bvh(m, out)
    return out


@pytest.mark.parametrize("char_rot_z,expected_fwd", [(0.0, [0.0, -1.0, 0.0]), (180.0, [0.0, 1.0, 0.0])])
def test_retarget_heading_turns_jump_and_keep_heading(
    tmp_path: Path, char_rot_z: float, expected_fwd: list[float]
) -> None:
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")
    inspect_script = tmp_path / "inspect_rt.py"
    inspect_script.write_text(_INSPECT_RETARGET_SCRIPT, encoding="utf-8")

    bones_cfg, cmap = _build_char_bones("mixamo")
    char_path = tmp_path / f"char_{int(char_rot_z)}.fbx"
    _run_py(
        blender,
        build_script,
        {
            "bones": bones_cfg,
            "arm_rot_deg": [0.0, 0.0, char_rot_z],
            "hips": cmap["hips"],
            "foot_l": cmap["left_foot"],
            "foot_r": cmap["right_foot"],
            "out_path": str(char_path),
        },
        tmp_path,
        f"build_h_{int(char_rot_z)}",
    )

    bvh_path = _make_turned_jump_bvh(tmp_path, yaw_deg=125.0)
    src = parse_motion_bvh(bvh_path)
    sidx = {n: i for i, n in enumerate(src.names)}
    frames = src.world_pos.shape[0]
    track = [
        cmap["hips"],
        cmap["left_uarm"], cmap["left_farm"], cmap["left_hand"],
        cmap["right_uarm"], cmap["right_farm"], cmap["right_hand"],
        cmap["left_thigh"], cmap["left_shin"], cmap["left_foot"],
        cmap["right_thigh"], cmap["right_shin"], cmap["right_foot"],
    ]

    # 1. Default (keep_heading=False): frame 1 faces character forward and jumps forward.
    out_fwd = tmp_path / f"fwd_{int(char_rot_z)}.fbx"
    rep = apply_to_character(bvh_path, char_path, out_fwd, blender, keep_heading=False)
    res_fwd = tmp_path / f"res_fwd_{int(char_rot_z)}.json"
    _run_py(
        blender, inspect_script,
        {"fbx_path": str(out_fwd), "frames": frames, "track_bones": track, "out_json": str(res_fwd)},
        tmp_path, f"ins_fwd_{int(char_rot_z)}",
    )
    data = json.loads(res_fwd.read_text(encoding="utf-8"))

    # Heading from thigh line and world up on frame 1 (within 1 deg of expected_fwd).
    f0 = data["anim_heads"][0]
    hip_line = np.array(f0[cmap["left_thigh"]]) - np.array(f0[cmap["right_thigh"]])
    hip_xy = np.array([hip_line[0], hip_line[1], 0.0])
    hip_xy /= np.linalg.norm(hip_xy)
    got_fwd = np.cross(hip_xy, np.array([0.0, 0.0, 1.0]))
    got_fwd /= np.linalg.norm(got_fwd)
    fwd_err_deg = math.degrees(math.acos(float(np.clip(np.dot(got_fwd, expected_fwd), -1.0, 1.0))))
    assert fwd_err_deg < 1.0, f"heading error {fwd_err_deg:.3f} deg"

    # Hips start above character rest origin (x/y = 0, 0).
    assert abs(f0[cmap["hips"]][0]) < 1e-3 and abs(f0[cmap["hips"]][1]) < 1e-3

    # Jump displacement moves along character's forward direction!
    disp = np.array(data["anim_heads"][-1][cmap["hips"]]) - np.array(f0[cmap["hips"]])
    disp_xy = np.array([disp[0], disp[1], 0.0])
    disp_xy /= np.linalg.norm(disp_xy)
    disp_err_deg = math.degrees(math.acos(float(np.clip(np.dot(disp_xy, expected_fwd), -1.0, 1.0))))
    assert disp_err_deg < 1.0, f"jump direction error {disp_err_deg:.3f} deg"

    # Limb direction error relative to the turned source stays < 1 deg.
    exp_f = np.array(expected_fwd, dtype=np.float64)
    exp_l = np.cross(np.array([0.0, 0.0, 1.0]), exp_f)
    q_char = np.column_stack([exp_l, -exp_f, np.array([0.0, 0.0, 1.0])])
    sl_v = src.world_pos[0, sidx["LeftLeg"]] - src.world_pos[0, sidx["RightLeg"]]
    sl_xy = np.array([sl_v[0], sl_v[1], 0.0])
    sl_xy /= np.linalg.norm(sl_xy)
    sf_xy = np.cross(sl_xy, np.array([0.0, 0.0, 1.0]))
    q_src = np.column_stack([sl_xy, -sf_xy, np.array([0.0, 0.0, 1.0])])
    q_turn = q_char @ q_src.T
    for t in range(frames):
        heads = data["anim_heads"][t]
        for sp, sc_n, cp, cc in [
            ("LeftArm", "LeftForeArm", cmap["left_uarm"], cmap["left_farm"]),
            ("LeftForeArm", "LeftHand", cmap["left_farm"], cmap["left_hand"]),
        ]:
            ds = q_turn @ (src.world_pos[t, sidx[sc_n]] - src.world_pos[t, sidx[sp]])
            ds /= np.linalg.norm(ds)
            dc = np.array(heads[cc]) - np.array(heads[cp])
            dc /= np.linalg.norm(dc)
            assert math.degrees(math.acos(float(np.clip(np.dot(ds, dc), -1.0, 1.0)))) < 1.0

    # 2. keep_heading=True preserves the video's turned heading (differs from expected_fwd by ~125 deg).
    out_keep = tmp_path / f"keep_{int(char_rot_z)}.fbx"
    apply_to_character(bvh_path, char_path, out_keep, blender, keep_heading=True)
    res_keep = tmp_path / f"res_keep_{int(char_rot_z)}.json"
    _run_py(
        blender, inspect_script,
        {"fbx_path": str(out_keep), "frames": frames, "track_bones": track, "out_json": str(res_keep)},
        tmp_path, f"ins_keep_{int(char_rot_z)}",
    )
    dk = json.loads(res_keep.read_text(encoding="utf-8"))
    fk = dk["anim_heads"][0]
    kh_line = np.array(fk[cmap["left_thigh"]]) - np.array(fk[cmap["right_thigh"]])
    kh_xy = np.array([kh_line[0], kh_line[1], 0.0])
    kh_xy /= np.linalg.norm(kh_xy)
    got_keep_fwd = np.cross(kh_xy, np.array([0.0, 0.0, 1.0]))
    exp_keep_fwd = q_char @ sf_xy
    assert math.degrees(math.acos(float(np.clip(np.dot(got_keep_fwd, exp_keep_fwd), -1.0, 1.0)))) < 1.0


def test_retarget_missing_bones_writes_template_and_custom_map(tmp_path: Path) -> None:
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")
    bones_cfg, cmap = _build_char_bones("mixamo")

    # Rename all bones to opaque custom names so auto-mapping fails cleanly.
    rename = {b["name"]: f"CustomBone_{i:02d}" for i, b in enumerate(bones_cfg)}
    for b in bones_cfg:
        b["name"] = rename[b["name"]]
        if b["parent"]:
            b["parent"] = rename[b["parent"]]
    char_glb = tmp_path / "opaque.glb"
    _run_py(
        blender, build_script,
        {"bones": bones_cfg, "hips": rename[cmap["hips"]], "foot_l": rename[cmap["left_foot"]], "foot_r": rename[cmap["right_foot"]], "out_path": str(char_glb)},
        tmp_path, "build_opaque",
    )

    bvh_path = _make_dance_or_jump_bvh(tmp_path, folder_name="opaque_clip")
    out_fbx = tmp_path / "opaque_out.fbx"
    with pytest.raises(CameraFluxError, match="bones.json"):
        apply_to_character(bvh_path, char_glb, out_fbx, blender)
    tpl = tmp_path / "bones.json"
    assert tpl.is_file()

    # Complete the custom map and succeed.
    custom_map = {
        "Hips": rename["mixamorig:Hips"],
        "Spine1": rename["mixamorig:Spine"],
        "Spine2": rename["mixamorig:Spine1"],
        "Chest": rename["mixamorig:Spine2"],
        "Neck1": rename["mixamorig:Neck"],
        "Head": rename["mixamorig:Head"],
        "LeftShoulder": rename["mixamorig:LeftShoulder"],
        "LeftArm": rename["mixamorig:LeftArm"],
        "LeftForeArm": rename["mixamorig:LeftForeArm"],
        "LeftHand": rename["mixamorig:LeftHand"],
        "RightShoulder": rename["mixamorig:RightShoulder"],
        "RightArm": rename["mixamorig:RightArm"],
        "RightForeArm": rename["mixamorig:RightForeArm"],
        "RightHand": rename["mixamorig:RightHand"],
        "LeftLeg": rename["mixamorig:LeftUpLeg"],
        "LeftShin": rename["mixamorig:LeftLeg"],
        "LeftFoot": rename["mixamorig:LeftFoot"],
        "LeftToeBase": rename["mixamorig:LeftToeBase"],
        "RightLeg": rename["mixamorig:RightUpLeg"],
        "RightShin": rename["mixamorig:RightLeg"],
        "RightFoot": rename["mixamorig:RightFoot"],
        "RightToeBase": rename["mixamorig:RightToeBase"],
    }
    map_path = tmp_path / "filled.json"
    map_path.write_text(json.dumps(custom_map), encoding="utf-8")
    renamed_cmap = {k: rename[v] for k, v in cmap.items()}
    report = apply_to_character(bvh_path, char_glb, out_fbx, blender, bone_map=map_path)
    _assert_accuracy(tmp_path, blender, bvh_path, out_fbx, renamed_cmap, report.scale, expect_action="opaque_clip")

    # Running missing-bones again must NOT overwrite existing bones.json -> creates bones (2).json.
    tpl.write_text('{"keep": true}', encoding="utf-8")
    with pytest.raises(CameraFluxError, match="bones \\(2\\)\\.json"):
        apply_to_character(bvh_path, char_glb, out_fbx, blender)
    assert tpl.read_text(encoding="utf-8") == '{"keep": true}'
    assert (tmp_path / "bones (2).json").is_file()


def test_retarget_blend_hidden_posed_and_pose_mode(tmp_path: Path) -> None:
    """Hidden/posed/Pose-mode .blend files must export cleanly with armature, mesh, and animation."""
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")
    bones_cfg, cmap = _build_char_bones("mixamo")
    bvh_path = _make_dance_or_jump_bvh(tmp_path, folder_name="blend_modes")

    for tag, extra in [
        ("hidden", {"hide_all": True}),
        ("posed", {"pose_dirty": True}),
        ("pose_mode", {"save_mode": "POSE"}),
    ]:
        char_blend = tmp_path / f"{tag}.blend"
        _run_py(
            blender, build_script,
            {
                "bones": bones_cfg, "hips": cmap["hips"],
                "foot_l": cmap["left_foot"], "foot_r": cmap["right_foot"],
                "out_path": str(char_blend),
                **extra,
            },
            tmp_path, f"build_{tag}",
        )
        out_fbx = tmp_path / f"{tag}_out.fbx"
        rep = apply_to_character(bvh_path, char_blend, out_fbx, blender)
        _assert_accuracy(tmp_path, blender, bvh_path, out_fbx, cmap, rep.scale, expect_action="blend_modes")


def test_retarget_external_texture_is_embedded_and_nothing_else_is_written(tmp_path: Path) -> None:
    """A same-named file beside the output must survive; only the FBX appears there."""
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")
    bones_cfg, cmap = _build_char_bones("mixamo")
    bvh_path = _make_dance_or_jump_bvh(tmp_path, folder_name="tex_clip")
    (tmp_path / "char").mkdir()
    texture = tmp_path / "char" / "skin.png"
    char_blend = tmp_path / "char" / "hero.blend"
    _run_py(
        blender, build_script,
        {
            "bones": bones_cfg, "hips": cmap["hips"],
            "foot_l": cmap["left_foot"], "foot_r": cmap["right_foot"],
            "texture_path": str(texture), "out_path": str(char_blend),
        },
        tmp_path, "build_tex",
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "skin.png").write_bytes(b"MINE")
    out_fbx = out_dir / "hero.fbx"

    apply_to_character(bvh_path, char_blend, out_fbx, blender)

    assert (out_dir / "skin.png").read_bytes() == b"MINE"
    assert sorted(p.name for p in out_dir.iterdir()) == ["hero.fbx", "skin.png"]
    assert texture.read_bytes() in out_fbx.read_bytes()


@pytest.mark.parametrize("preset", ["blender", "unity", "unreal"])
def test_retarget_export_presets_reimport_cleanly(tmp_path: Path, preset: str) -> None:
    """Every engine export preset writes an FBX that re-imports with armature, mesh, and keys."""
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")
    inspect_script = tmp_path / "inspect_rt.py"
    inspect_script.write_text(_INSPECT_RETARGET_SCRIPT, encoding="utf-8")
    bones_cfg, cmap = _build_char_bones("mixamo")

    char_path = tmp_path / f"char_{preset}.fbx"
    _run_py(
        blender,
        build_script,
        {
            "bones": bones_cfg,
            "hips": cmap["hips"],
            "foot_l": cmap["left_foot"],
            "foot_r": cmap["right_foot"],
            "out_path": str(char_path),
        },
        tmp_path,
        f"build_preset_{preset}",
    )

    bvh_path = _make_dance_or_jump_bvh(tmp_path, folder_name=f"preset_{preset}")
    src = parse_motion_bvh(bvh_path)
    frames = src.world_pos.shape[0]
    out_fbx = tmp_path / f"out_{preset}.fbx"
    report = apply_to_character(bvh_path, char_path, out_fbx, blender, preset=preset)
    assert report.preset == preset
    assert report.in_place is False
    if preset != "blender":
        assert preset in report.format_short().lower()

    out_json = tmp_path / f"res_preset_{preset}.json"
    track = [cmap["hips"], cmap["left_uarm"], cmap["left_foot"], cmap["right_foot"]]
    _run_py(
        blender,
        inspect_script,
        {
            "fbx_path": str(out_fbx),
            "frames": frames,
            "track_bones": track,
            "out_json": str(out_json),
        },
        tmp_path,
        f"ins_preset_{preset}",
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mesh_count"] > 0
    assert data["key_range"] == [1.0, float(frames)]
    assert data["action_name"] == f"preset_{preset}"
    assert len(data["bone_names"]) == len(bones_cfg)
    assert abs(data["fps"] - src.fps) < 1e-3
    hips = np.array([data["anim_heads"][t][cmap["hips"]] for t in range(frames)])
    assert float(np.linalg.norm(hips[-1] - hips[0])) > 0.05
    # Mesh and armature are present and animated (limb vertices move relative to frame 0).
    f0 = np.array(data["anim_heads"][0][cmap["left_uarm"]])
    f_last = np.array(data["anim_heads"][-1][cmap["left_uarm"]])
    assert float(np.linalg.norm(f_last - f0)) > 0.01


def test_retarget_in_place_zeros_horizontal_travel_keeps_jump(tmp_path: Path) -> None:
    """in_place=True removes horizontal root travel while keeping vertical jump and rotations."""
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")
    inspect_script = tmp_path / "inspect_rt.py"
    inspect_script.write_text(_INSPECT_RETARGET_SCRIPT, encoding="utf-8")
    bones_cfg, cmap = _build_char_bones("mixamo")

    char_path = tmp_path / "jumper.fbx"
    _run_py(
        blender,
        build_script,
        {
            "bones": bones_cfg,
            "hips": cmap["hips"],
            "foot_l": cmap["left_foot"],
            "foot_r": cmap["right_foot"],
            "out_path": str(char_path),
        },
        tmp_path,
        "build_in_place",
    )
    jump_bvh = _make_dance_or_jump_bvh(tmp_path, folder_name="in_place_jump", jump=True)
    src = parse_motion_bvh(jump_bvh)
    frames = src.world_pos.shape[0]
    track = [cmap["hips"], cmap["left_uarm"], cmap["left_thigh"], cmap["right_uarm"]]

    out_normal = tmp_path / "normal.fbx"
    rep_normal = apply_to_character(jump_bvh, char_path, out_normal, blender)
    assert rep_normal.in_place is False

    out_ip = tmp_path / "in_place.fbx"
    rep_ip = apply_to_character(jump_bvh, char_path, out_ip, blender, in_place=True)
    assert rep_ip.in_place is True
    assert "in-place" in rep_ip.format_short().lower()

    def _inspect(fbx: Path, label: str) -> dict:
        out_json = tmp_path / f"res_{label}.json"
        _run_py(
            blender,
            inspect_script,
            {
                "fbx_path": str(fbx),
                "frames": frames,
                "track_bones": track,
                "out_json": str(out_json),
            },
            tmp_path,
            f"ins_{label}",
        )
        return json.loads(out_json.read_text(encoding="utf-8"))

    dn = _inspect(out_normal, "in_place_normal")
    di = _inspect(out_ip, "in_place_true")

    hips_n = np.array([dn["anim_heads"][t][cmap["hips"]] for t in range(frames)])
    hips_i = np.array([di["anim_heads"][t][cmap["hips"]] for t in range(frames)])

    horiz_i = np.linalg.norm(hips_i[:, :2] - hips_i[0, :2], axis=1)
    assert float(horiz_i.max()) < 1e-3, f"in-place horizontal travel {horiz_i.max():.4f} m"
    horiz_n = np.linalg.norm(hips_n[:, :2] - hips_n[0, :2], axis=1)
    assert float(horiz_n.max()) > 0.2, "normal export should carry horizontal root travel"

    # Vertical bounce/jump is preserved and matches the non-in-place export.
    vert_i = hips_i[:, 2] - hips_i[0, 2]
    vert_n = hips_n[:, 2] - hips_n[0, 2]
    assert float(vert_i.max()) > 0.3
    np.testing.assert_allclose(vert_i, vert_n, atol=2e-3)

    # Bone rotations (relative offsets from hips) are preserved in-place.
    for bone in (cmap["left_uarm"], cmap["left_thigh"], cmap["right_uarm"]):
        vn = np.array([np.array(dn["anim_heads"][t][bone]) - hips_n[t] for t in range(frames)])
        vi = np.array([np.array(di["anim_heads"][t][bone]) - hips_i[t] for t in range(frames)])
        np.testing.assert_allclose(vi, vn, atol=3e-3)


def test_retarget_corrupt_blend_gives_clean_message(tmp_path: Path) -> None:
    blender = _blender_exe()
    corrupt = tmp_path / "broken.blend"
    corrupt.write_bytes(b"NOT_A_REAL_BLEND_FILE")
    bvh_path = _make_dance_or_jump_bvh(tmp_path, folder_name="broken_clip")
    out_fbx = tmp_path / "broken_out.fbx"
    with pytest.raises(CameraFluxError) as exc_info:
        apply_to_character(bvh_path, corrupt, out_fbx, blender)
    msg = str(exc_info.value)
    assert "broken.blend" in msg
    assert "Traceback" not in msg
    assert not out_fbx.exists()


def test_retarget_simplify_reduces_keys_and_preserves_motion(tmp_path: Path) -> None:
    blender = _blender_exe()
    build_script = tmp_path / "build_char.py"
    build_script.write_text(_BUILD_CHAR_SCRIPT, encoding="utf-8")
    inspect_script = tmp_path / "inspect_rt.py"
    inspect_script.write_text(_INSPECT_RETARGET_SCRIPT, encoding="utf-8")
    bones_cfg, cmap = _build_char_bones("mixamo")
    char_path = tmp_path / "simplify_hero.fbx"
    _run_py(
        blender,
        build_script,
        {
            "bones": bones_cfg,
            "hips": cmap["hips"],
            "foot_l": cmap["left_foot"],
            "foot_r": cmap["right_foot"],
            "out_path": str(char_path),
        },
        tmp_path,
        "build_simplify_hero",
    )
    frames = 40
    bvh_path = _make_dance_or_jump_bvh(tmp_path, folder_name="shrunk_clip", frames=frames)
    track = [
        cmap["hips"],
        cmap["left_uarm"],
        cmap["left_farm"],
        cmap["left_foot"],
        cmap["left_thigh"],
        cmap["right_foot"],
    ]
    results: dict[float, dict] = {}
    for simplify in (0.0, 0.6):
        out_fbx = tmp_path / f"retarget_simplify_{simplify}.fbx"
        report = apply_to_character(bvh_path, char_path, out_fbx, blender, simplify=simplify)
        assert report.simplify == pytest.approx(simplify)
        if simplify > 0:
            assert "keyframe reduction" in report.format_short().lower()
        else:
            assert "keyframe reduction" not in report.format_short().lower()
        out_json = tmp_path / f"res_simplify_{simplify}.json"
        _run_py(
            blender,
            inspect_script,
            {
                "fbx_path": str(out_fbx),
                "frames": frames,
                "track_bones": track,
                "out_json": str(out_json),
            },
            tmp_path,
            f"ins_simplify_{simplify}",
        )
        results[simplify] = json.loads(out_json.read_text(encoding="utf-8"))

    default = results[0.0]
    simple = results[0.6]
    assert default["key_range"] == [1.0, float(frames)]
    assert simple["key_range"] == [1.0, float(frames)]
    assert default["key_counts"] and min(default["key_counts"]) == frames
    assert sum(simple["key_counts"]) < 0.5 * sum(default["key_counts"])
    max_err_m = max(
        float(
            np.linalg.norm(
                np.array(simple["anim_heads"][t][bone]) - np.array(default["anim_heads"][t][bone])
            )
        )
        for t in range(frames)
        for bone in track
    )
    print(
        f"\n[retarget simplify] default keys={sum(default['key_counts'])} "
        f"simplified keys={sum(simple['key_counts'])} max_err={max_err_m * 1000:.2f} mm"
    )
    assert max_err_m < 0.02

"""Blender-side character inspection and FBX retargeting script.

Runs inside Blender's bundled Python (GPL-compatible boundary; only ``blender/``
scripts import ``bpy`` or ``mathutils``).

Usage:
    blender --background --factory-startup --offline-mode --disable-autoexec \\
        --python-exit-code 1 --python blender/retarget.py -- <job.json>
"""

from __future__ import annotations

import array
import json
import math
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

_SUPPORTED_GLTF = {".glb", ".gltf", ".vrm"}


def _fps_to_blender(target_fps: float) -> tuple[int, float]:
    if not math.isfinite(target_fps) or target_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {target_fps!r}")
    for nominal in (24, 30, 48, 60, 120):
        ntsc = nominal * 1000.0 / 1001.0
        if abs(target_fps - ntsc) < 1e-3:
            return nominal, 1.001
    nearest = round(target_fps)
    if nearest >= 1 and abs(target_fps - nearest) < 1e-6:
        return int(nearest), 1.0
    fps_int = max(1, int(math.ceil(target_fps)))
    return fps_int, float(fps_int) / target_fps


class _LoadError(Exception):
    """User-facing character load error separated from full traceback."""


def _unhide_collection_tree(layer_col) -> None:
    layer_col.exclude = False
    layer_col.hide_viewport = False
    if hasattr(layer_col, "collection"):
        layer_col.collection.hide_viewport = False
        layer_col.collection.hide_select = False
    for child in layer_col.children:
        _unhide_collection_tree(child)


def _unhide_all_for_mode_switch() -> None:
    """Ensure collections and objects are visible/selectable before switching modes or exporting."""
    view_layer = bpy.context.view_layer
    _unhide_collection_tree(view_layer.layer_collection)
    for obj in bpy.context.scene.objects:
        if obj.type in {"ARMATURE", "MESH"}:
            obj.hide_viewport = False
            obj.hide_select = False
            try:
                obj.hide_set(False)
            except RuntimeError:
                pass


def _ensure_object_mode() -> None:
    """Exit Pose, Edit, Sculpt, etc. mode cleanly so selection and export work."""
    active = bpy.context.view_layer.objects.active
    if active is None:
        return
    if active.mode == "OBJECT":
        return
    _unhide_all_for_mode_switch()
    try:
        bpy.ops.object.mode_set(mode="OBJECT")
    except RuntimeError:
        # Fallback: clear active object only if mode_set cannot run on it.
        bpy.context.view_layer.objects.active = None


def _load_character(char_path: Path) -> None:
    ext = char_path.suffix.lower()
    try:
        if ext == ".blend":
            bpy.ops.wm.open_mainfile(filepath=str(char_path), use_scripts=False)
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            if ext == ".fbx":
                bpy.ops.import_scene.fbx(filepath=str(char_path))
            elif ext in _SUPPORTED_GLTF:
                bpy.ops.import_scene.gltf(filepath=str(char_path))
            else:
                raise _LoadError(
                    f"Unsupported character format {ext!r}. Use .fbx, .glb, .gltf, .vrm, or .blend."
                )
    except _LoadError:
        raise
    except Exception as exc:
        if ext == ".blend":
            raise _LoadError(
                f"Could not open {char_path.name}. The file may be damaged or saved with a newer version of Blender."
            ) from exc
        raise _LoadError(
            f"Could not load {char_path.name}. The file may be damaged or in an unsupported variant of {ext}."
        ) from exc

    _unhide_all_for_mode_switch()
    _ensure_object_mode()


def _bound_meshes_for(armature_obj: bpy.types.Object) -> list[bpy.types.Object]:
    meshes: list[bpy.types.Object] = []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        has_mod = any(mod.type == "ARMATURE" and mod.object == armature_obj for mod in obj.modifiers)
        is_child = obj.parent == armature_obj and obj.parent_type in {"ARMATURE", "OBJECT"}
        if has_mod or is_child:
            meshes.append(obj)
    return meshes


def _mesh_sole_points(meshes: list[bpy.types.Object], bone_names: list[str]) -> tuple[list[float], dict[str, list[list[float]]]]:
    """Return global mesh Z bounds and per-bone lowest world-space sample vertices."""
    global_z_min = float("inf")
    global_z_max = float("-inf")
    bone_set = set(bone_names)
    # Keep up to 12 lowest vertices per vertex group matching a bone name.
    per_bone_low: dict[str, list[tuple[float, float, float]]] = {}

    for mesh_obj in meshes:
        mesh = mesh_obj.data
        mw = mesh_obj.matrix_world
        vg_names = {vg.index: vg.name for vg in mesh_obj.vertex_groups if vg.name in bone_set}
        for vert in mesh.vertices:
            wp = mw @ vert.co
            z = float(wp.z)
            if z < global_z_min:
                global_z_min = z
            if z > global_z_max:
                global_z_max = z
            if not vg_names:
                continue
            # Assign vertex to its strongest bone group.
            best_g = None
            best_w = 0.25
            for g in vert.groups:
                if g.group in vg_names and g.weight > best_w:
                    best_w = g.weight
                    best_g = vg_names[g.group]
            if best_g is None:
                continue
            pt = (float(wp.x), float(wp.y), z)
            bucket = per_bone_low.setdefault(best_g, [])
            if len(bucket) < 12:
                bucket.append(pt)
                bucket.sort(key=lambda p: p[2])
            elif z < bucket[-1][2]:
                bucket[-1] = pt
                bucket.sort(key=lambda p: p[2])

    z_bounds = [global_z_min, global_z_max] if math.isfinite(global_z_min) else []
    low_dict = {k: [list(p) for p in v] for k, v in per_bone_low.items()}
    return z_bounds, low_dict


def _extract_armature_info(armature_obj: bpy.types.Object) -> dict:
    mw = armature_obj.matrix_world
    meshes = _bound_meshes_for(armature_obj)
    bone_names = [b.name for b in armature_obj.data.bones]
    bones = []
    for b in armature_obj.data.bones:
        pbone = armature_obj.pose.bones.get(b.name)
        active_constraints = (
            [c.type for c in pbone.constraints if not c.mute]
            if pbone is not None
            else []
        )
        m_local = b.matrix_local
        m_world = mw @ m_local
        bones.append(
            {
                "name": b.name,
                "parent": b.parent.name if b.parent else None,
                "head_world": [float(v) for v in (mw @ b.head_local)],
                "tail_world": [float(v) for v in (mw @ b.tail_local)],
                "matrix_local": [[float(v) for v in row] for row in m_local],
                "matrix_world_3x3": [[float(m_world[r][c]) for c in range(3)] for r in range(3)],
                "constraints": active_constraints,
            }
        )
    z_bounds, foot_low_verts = _mesh_sole_points(meshes, bone_names)
    return {
        "name": armature_obj.name,
        "matrix_world": [[float(v) for v in row] for row in mw],
        "bound_meshes": [m.name for m in meshes],
        "mesh_z_bounds": z_bounds,
        "bone_low_verts": foot_low_verts,
        "bones": bones,
    }


def _cmd_inspect(job: dict) -> None:
    char_path = Path(job["character_path"])
    out_json = Path(job["out_json"])
    sentinel_path = Path(job["sentinel_path"])

    _load_character(char_path)
    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    info = {
        "armatures": [_extract_armature_info(arm) for arm in armatures],
        "all_meshes": [o.name for o in bpy.context.scene.objects if o.type == "MESH"],
    }
    out_json.write_text(json.dumps(info), encoding="utf-8")
    sentinel_path.write_text("OK\n", encoding="utf-8")


def _iter_action_fcurves(action: bpy.types.Action):
    if hasattr(action, "layers"):
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    yield from bag.fcurves
    elif hasattr(action, "fcurves"):
        yield from action.fcurves


def _douglas_peucker_indices(xs: list[float], ys: list[float], tol: float) -> list[int]:
    """Return indices kept by error-bounded Douglas-Peucker curve decimation."""
    n = len(xs)
    if n <= 2:
        return list(range(n))
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        x0, x1 = xs[i], xs[j]
        y0, y1 = ys[i], ys[j]
        dx = x1 - x0
        best = -1.0
        best_k = -1
        if dx == 0.0:
            mid = 0.5 * (y0 + y1)
            for k in range(i + 1, j):
                dev = abs(ys[k] - mid)
                if dev > best:
                    best, best_k = dev, k
        else:
            slope = (y1 - y0) / dx
            for k in range(i + 1, j):
                dev = abs(ys[k] - (y0 + slope * (xs[k] - x0)))
                if dev > best:
                    best, best_k = dev, k
        if best > tol and best_k >= 0:
            keep[best_k] = True
            stack.append((i, best_k))
            stack.append((best_k, j))
    return [idx for idx, flag in enumerate(keep) if flag]


def _fcurve_tolerance(data_path: str, simplify: float) -> float:
    path = data_path.lower()
    if "quaternion" in path:
        return simplify * 0.005
    if "rotation" in path:
        return simplify * 0.015
    if "location" in path:
        return simplify * 0.01
    return simplify * 0.01


def _set_auto_clamped(fcurve) -> None:
    for kp in fcurve.keyframe_points:
        kp.interpolation = "BEZIER"
        kp.handle_left_type = "AUTO_CLAMPED"
        kp.handle_right_type = "AUTO_CLAMPED"
    fcurve.update()


def _rebuild_fcurve(fcurve, points: list[tuple[float, float]], keep: list[int]) -> None:
    co = [0.0] * (2 * len(keep))
    for out_idx, k in enumerate(keep):
        co[2 * out_idx] = points[k][0]
        co[2 * out_idx + 1] = points[k][1]
    fcurve.keyframe_points.clear()
    fcurve.keyframe_points.add(len(keep))
    fcurve.keyframe_points.foreach_set("co", co)
    _set_auto_clamped(fcurve)


def _decimate_action(action: bpy.types.Action, simplify: float) -> None:
    """Decimate every F-curve of ``action`` with error-bounded Douglas-Peucker."""
    if simplify <= 0.0:
        return
    for fcurve in _iter_action_fcurves(action):
        points = sorted(
            ((float(kp.co.x), float(kp.co.y)) for kp in fcurve.keyframe_points),
            key=lambda item: item[0],
        )
        if len(points) <= 2:
            if points:
                _set_auto_clamped(fcurve)
            continue
        tol = _fcurve_tolerance(fcurve.data_path, simplify)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        selected = sorted(set(_douglas_peucker_indices(xs, ys, tol)))
        if len(selected) >= len(points):
            _rebuild_fcurve(fcurve, points, selected)
            continue
        # Bezier AUTO_CLAMPED handles can bulge between kept keys; capture the original
        # curve and re-add any dropped key needed to keep curve deviation within tol.
        samples: list[float] = []
        for i in range(len(points) - 1):
            samples.append(points[i][0])
            samples.append(0.5 * (points[i][0] + points[i + 1][0]))
        samples.append(points[-1][0])
        samples = sorted(set(samples))
        reference = [float(fcurve.evaluate(x)) for x in samples]
        while True:
            _rebuild_fcurve(fcurve, points, selected)
            worst_dev = 0.0
            worst_x = samples[0]
            for sample_x, ref_y in zip(samples, reference):
                dev = abs(float(fcurve.evaluate(sample_x)) - ref_y)
                if dev > worst_dev:
                    worst_dev = dev
                    worst_x = sample_x
            if worst_dev <= tol or len(selected) >= len(points):
                break
            chosen = set(selected)
            nearest = None
            best_dist = None
            for idx, (px, _py) in enumerate(points):
                if idx in chosen:
                    continue
                dist = abs(px - worst_x)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    nearest = idx
            if nearest is None:
                break
            selected = sorted(chosen | {nearest})


def _install_export_simplify(simplify: float):
    """Make Blender's FBX exporter bake only our Douglas-Peucker-selected samples."""
    try:
        import io_scene_fbx.fbx_utils as fbx_utils
        import numpy as np
    except Exception:
        return None
    cls = fbx_utils.AnimationCurveNodeWrapper
    original = cls.simplify
    rot_tol_deg = math.degrees(simplify * 0.015)
    loc_tol = simplify * 0.01

    def simplify_method(self, fac, step, force_keep=False):
        if self._frame_times_array is None:
            return
        if not any("BBone#" in str(key) for key in self.elem_keys):
            # Keyframe reduction applies to the armature action only.
            self._frame_write_mask_array[:] = True
            return
        times = np.asarray(self._frame_times_array, dtype=np.float64)
        values = np.asarray(self._frame_values_array, dtype=np.float64)
        masks = np.zeros_like(values, dtype=bool)
        group = self.fbx_group[0] if self.fbx_group else ""
        if group == "Lcl Rotation":
            tol = rot_tol_deg
        elif group == "Lcl Translation":
            tol = loc_tol
        else:
            tol = loc_tol * 0.5
        xs = times.tolist()
        for row in range(values.shape[0]):
            ys = values[row].tolist()
            keep = _douglas_peucker_indices(xs, ys, tol)
            if keep:
                masks[row, keep] = True
                masks[row, 0] = True
                masks[row, -1] = True
        self._frame_write_mask_array[:] = masks
        if self.force_keying or (force_keep and not self):
            are_keyed = [True] * values.shape[0]
        else:
            are_keyed = np.any(masks, axis=1)
        if self.force_startend_keying:
            for is_keyed, row_mask in zip(are_keyed, masks):
                if is_keyed:
                    row_mask[0] = True
                    row_mask[-1] = True

    cls.simplify = simplify_method
    return cls, original


def _find_fcurve(action: bpy.types.Action, data_path: str, array_index: int):
    if hasattr(action, "layers"):
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    fc = bag.fcurves.find(data_path, index=array_index)
                    if fc is not None:
                        return fc
    elif hasattr(action, "fcurves"):
        return action.fcurves.find(data_path, index=array_index)
    return None


def _write_curve_keys(action: bpy.types.Action, pbone: bpy.types.PoseBone, prop: str, idx: int, frames: list[float], values: list[float]) -> None:
    data_path = pbone.path_from_id(prop)
    fc = _find_fcurve(action, data_path, idx)
    if fc is None:
        return
    n = len(frames)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(n)
    co = [0.0] * (2 * n)
    co[0::2] = frames
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    fc.update()


def _write_keys(
    armature_obj: bpy.types.Object,
    action: bpy.types.Action,
    animated_bones: list[str],
    hips_bone_name: str,
    raw,
    frame_count: int,
    *,
    first_frame: int,
    rest_frame: int | None = None,
    keep_rotation_mode: bool = False,
) -> None:
    """Key the packed motion on the armature's active ``action`` (also used by the Blender add-on).

    ``raw``: quats (frame_count, len(animated_bones), 4) w, x, y, z, then hips_loc (frame_count, 3).
    ``keep_rotation_mode`` leaves Euler and axis-angle bones in their mode, so that other actions still play.
    """
    q_count = frame_count * len(animated_bones) * 4
    rest = [] if rest_frame is None else [float(rest_frame)]
    frames = rest + [float(first_frame + t) for t in range(frame_count)]

    # Insert one key first so Blender 4.4+/5.x layered action slots/channelbags are initialized.
    for b_idx, bname in enumerate(animated_bones):
        pbone = armature_obj.pose.bones[bname]
        mode = pbone.rotation_mode if keep_rotation_mode else "QUATERNION"
        pbone.rotation_mode = mode
        quats = [(1.0, 0.0, 0.0, 0.0)] * len(rest)
        stride = len(animated_bones) * 4
        quats += [tuple(raw[t * stride + b_idx * 4 + c] for c in range(4)) for t in range(frame_count)]
        if mode == "QUATERNION":
            prop, rows = "rotation_quaternion", quats
        elif mode == "AXIS_ANGLE":
            prop = "rotation_axis_angle"
            rows = [(angle, *axis) for axis, angle in (Quaternion(q).to_axis_angle() for q in quats)]
        else:
            prop, rows, previous = "rotation_euler", [], None
            for q in quats:
                previous = Quaternion(q).to_euler(mode, previous) if previous else Quaternion(q).to_euler(mode)
                rows.append(tuple(previous))
        keyed = [(prop, rows)]
        if bname == hips_bone_name:
            hips = [(0.0, 0.0, 0.0)] * len(rest)
            hips += [tuple(raw[q_count + t * 3 + c] for c in range(3)) for t in range(frame_count)]
            keyed.append(("location", hips))
        # Populate all frames in bulk via foreach_set (no scale keyframes!).
        for name, values in keyed:
            setattr(pbone, name, values[0])
            pbone.keyframe_insert(data_path=name, frame=frames[0])
            for c_idx in range(len(values[0])):
                _write_curve_keys(action, pbone, name, c_idx, frames, [float(v[c_idx]) for v in values])


def _cmd_apply(job: dict) -> None:
    char_path = Path(job["character_path"])
    fbx_path = Path(job["fbx_path"])
    keys_path = Path(job["keys_path"])
    sentinel_path = Path(job["sentinel_path"])

    armature_name = str(job["armature_name"])
    action_name = str(job["action_name"])
    target_fps = float(job["fps"])
    frame_count = int(job["frame_count"])
    with_mesh = bool(job["with_mesh"])
    preset = str(job.get("preset", "blender"))
    if preset not in {"blender", "unity", "unreal"}:
        raise RuntimeError(f"Unknown export preset {preset!r}; expected 'blender', 'unity', or 'unreal'.")
    simplify = float(job.get("simplify", 0.0))
    if not math.isfinite(simplify) or not 0.0 <= simplify <= 1.0:
        raise RuntimeError(f"simplify must be a finite number from 0.0 to 1.0, got {simplify!r}")
    animated_bones: list[str] = list(job["animated_bones"])
    hips_bone_name: str = str(job["hips_bone"])

    _load_character(char_path)
    scene = bpy.context.scene
    armature_obj = scene.objects.get(armature_name)
    if armature_obj is None or armature_obj.type != "ARMATURE":
        raise RuntimeError(f"Armature {armature_name!r} not found in {char_path}.")

    # Mute constraints on animated deform bones so control rigs / IK do not override keys.
    muted_constraints: list[str] = []
    for bname in animated_bones:
        pbone = armature_obj.pose.bones.get(bname)
        if pbone is None:
            continue
        for c in pbone.constraints:
            if not c.mute:
                c.mute = True
                muted_constraints.append(bname)

    # Read packed float32 binary:
    #   quats: (frame_count, len(animated_bones), 4) w, x, y, z
    #   hips_loc: (frame_count, 3)
    raw = array.array("f")
    raw.frombytes(keys_path.read_bytes())
    n_bones = len(animated_bones)
    q_count = frame_count * n_bones * 4
    expected_floats = q_count + frame_count * 3
    if len(raw) != expected_floats:
        raise RuntimeError(f"Packed key data size mismatch: got {len(raw)}, expected {expected_floats}.")

    # Reset every pose bone to its rest pose so a posed .blend never leaks offsets/scale/rotation.
    for pbone in armature_obj.pose.bones:
        pbone.location = (0.0, 0.0, 0.0)
        pbone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pbone.rotation_euler = (0.0, 0.0, 0.0)
        pbone.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
        pbone.scale = (1.0, 1.0, 1.0)

    # Clear old actions, NLA tracks, and bone drivers for export (mesh shape keys stay intact).
    if armature_obj.animation_data is None:
        armature_obj.animation_data_create()
    anim_data = armature_obj.animation_data
    for track in list(anim_data.nla_tracks):
        anim_data.nla_tracks.remove(track)
    for drv in list(anim_data.drivers):
        if drv.data_path.startswith("pose.bones["):
            anim_data.drivers.remove(drv)
    anim_data.action = None

    scene.name = action_name
    action = bpy.data.actions.new(name=action_name)
    anim_data.action = action

    # Frame -1 holds the rest pose; the clip sits on frames 0..N-1.
    _write_keys(armature_obj, action, animated_bones, hips_bone_name, raw, frame_count, first_frame=0, rest_frame=-1)
    _decimate_action(action, simplify)

    fps_int, fps_base = _fps_to_blender(target_fps)
    scene.render.fps = fps_int
    scene.render.fps_base = fps_base

    # Clip sits on frames 0..N-1 (time 0 in FBX -> frames 1..N under default Blender import).
    # Stand on rest-pose frame -1 so the exported bind pose equals the original rest pose.
    scene.frame_start = 0
    scene.frame_end = frame_count - 1
    scene.frame_set(-1)

    bound_meshes = _bound_meshes_for(armature_obj)
    _unhide_all_for_mode_switch()
    _ensure_object_mode()
    bpy.ops.object.select_all(action="DESELECT")
    armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj
    if with_mesh:
        for mesh_obj in bound_meshes:
            mesh_obj.select_set(True)

    fbx_path.parent.mkdir(parents=True, exist_ok=True)
    # COPY is what allows embedding. It may also write the textures beside the FBX, so export
    # into an empty folder and take only the FBX out of it.
    with tempfile.TemporaryDirectory(prefix="camera_flux_fbx_") as export_dir:
        exported = Path(export_dir) / fbx_path.name
        export_kwargs: dict = {
            "filepath": str(exported),
            "use_selection": True,
            "object_types": {"ARMATURE", "MESH"} if with_mesh else {"ARMATURE"},
            "add_leaf_bones": False,
            "bake_anim": True,
            "bake_anim_use_all_actions": False,
            "bake_anim_use_nla_strips": False,
            "bake_anim_use_all_bones": True,
            "bake_anim_force_startend_keying": True,
            "bake_anim_step": 1.0,
            "bake_anim_simplify_factor": 1.0 if simplify > 0.0 else 0.0,
            "path_mode": "COPY",
            "embed_textures": True,
        }
        if preset == "unity":
            # Unity Humanoid-ready FBX settings.
            export_kwargs.update(
                axis_forward="-Z",
                axis_up="Y",
                apply_scale_options="FBX_SCALE_ALL",
                bake_space_transform=True,
                add_leaf_bones=False,
                mesh_smooth_type="OFF",
                path_mode="COPY",
                embed_textures=True,
            )
        elif preset == "unreal":
            # Unreal Engine Mannequin / IK Rig-ready FBX settings.
            export_kwargs.update(
                axis_forward="-Y",
                axis_up="Z",
                primary_bone_axis="Y",
                secondary_bone_axis="X",
                mesh_smooth_type="FACE",
                armature_nodetype="NULL",
                add_leaf_bones=False,
                path_mode="COPY",
                embed_textures=True,
            )
        patch = _install_export_simplify(simplify) if simplify > 0.0 else None
        try:
            bpy.ops.export_scene.fbx(**export_kwargs)
        finally:
            if patch is not None:
                patch_cls, original_simplify = patch
                patch_cls.simplify = original_simplify
        shutil.move(exported, fbx_path)

    if not fbx_path.is_file() or fbx_path.stat().st_size == 0:
        raise RuntimeError(f"Blender reported success but FBX file is missing or empty: {fbx_path}")

    # Verify the written FBX actually contains the armature, meshes (when requested), and animation.
    expect_meshes = bool(with_mesh and bound_meshes)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.fbx_import(filepath=str(fbx_path))
    re_arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    re_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not re_arms:
        raise RuntimeError("Exported FBX contains no armature.")
    if expect_meshes and not re_meshes:
        raise RuntimeError("Exported FBX contains no mesh.")
    if frame_count >= 2:
        act = re_arms[0].animation_data.action if re_arms[0].animation_data else None
        has_keys = False
        if act is not None:
            if hasattr(act, "layers"):
                for layer in act.layers:
                    for strip in layer.strips:
                        for bag in strip.channelbags:
                            if any(len(fc.keyframe_points) >= 2 for fc in bag.fcurves):
                                has_keys = True
                                break
            elif hasattr(act, "fcurves"):
                has_keys = any(len(fc.keyframe_points) >= 2 for fc in act.fcurves)
        if not has_keys:
            raise RuntimeError("Exported FBX contains no animation keyframes.")

    meta_path = job.get("meta_json")
    if meta_path:
        Path(meta_path).write_text(
            json.dumps({"muted_constraints": sorted(set(muted_constraints)), "preset": preset, "simplify": simplify}),
            encoding="utf-8",
        )
    sentinel_path.write_text("OK\n", encoding="utf-8")


def main() -> None:
    if "--" not in sys.argv:
        raise ValueError("Missing '-- <job.json>' argument separator.")
    after = sys.argv[sys.argv.index("--") + 1 :]
    if len(after) != 1:
        raise ValueError(f"Expected 1 job JSON path after '--', got {len(after)}.")
    job = json.loads(Path(after[0]).read_text(encoding="utf-8"))
    mode = job.get("mode")
    if mode == "inspect":
        _cmd_inspect(job)
    elif mode == "apply":
        _cmd_apply(job)
    else:
        raise ValueError(f"Unknown retarget job mode: {mode!r}")


if __name__ == "__main__":
    try:
        main()
    except _LoadError as exc:
        print(f"CAMERA_FLUX_ERROR: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

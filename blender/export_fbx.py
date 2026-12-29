"""Blender-side FBX export script (invoked in background mode by camera_flux.export).

This script runs inside Blender's bundled Python and is the only file in the
repository that imports ``bpy`` or ``mathutils``. Keep it GPL-compatible and
free of third-party host dependencies.

Usage:
    blender --background --factory-startup --python-exit-code 1 \\
        --python blender/export_fbx.py -- <job.json>
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

# Canonical Y-up (+Y up, +Z forward, +X right) -> Blender Z-up (+Z up, -Y forward, +X right).
# Matches bpy.ops.import_anim.bvh defaults (axis_forward='-Z', axis_up='Y').
_BLENDER_FROM_WORLD = Matrix(
    (
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
    )
)

# OpenCV camera (+X right, +Y down, +Z forward) from Blender camera (+X right, +Y up, -Z forward).
_OPENCV_FROM_BLENDER_CAM = Matrix.Diagonal((1.0, -1.0, -1.0))

_SENSOR_WIDTH_MM = 36.0


def _fps_to_blender(target_fps: float) -> tuple[int, float]:
    """Return exact ``(scene.render.fps, scene.render.fps_base)`` for ``target_fps``."""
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


def _iter_action_fcurves(action: bpy.types.Action):
    """Yield F-curves from either Blender 4.4+/5.x layered actions or legacy actions."""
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


def _shift_action_frames(action: bpy.types.Action, delta: float) -> None:
    """Shift all keyframe times (and Bezier handles) in ``action`` by ``delta`` frames."""
    for fcurve in _iter_action_fcurves(action):
        for kp in fcurve.keyframe_points:
            kp.co.x += delta
            kp.handle_left.x += delta
            kp.handle_right.x += delta
        fcurve.update()


def _key_zero_pose(armature_obj: bpy.types.Object, frame: int) -> None:
    """Key the exact rest (zero) pose on ``frame`` for every pose bone."""
    bpy.context.scene.frame_set(frame)
    for pbone in armature_obj.pose.bones:
        pbone.location = (0.0, 0.0, 0.0)
        pbone.scale = (1.0, 1.0, 1.0)
        pbone.keyframe_insert(data_path="location", frame=frame)
        pbone.keyframe_insert(data_path="scale", frame=frame)
        if pbone.rotation_mode == "QUATERNION":
            pbone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pbone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        elif pbone.rotation_mode == "AXIS_ANGLE":
            pbone.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
            pbone.keyframe_insert(data_path="rotation_axis_angle", frame=frame)
        else:
            pbone.rotation_euler = (0.0, 0.0, 0.0)
            pbone.keyframe_insert(data_path="rotation_euler", frame=frame)


def _camera_matrix_blender(rot_wc, pos_w) -> Matrix:
    """Convert a world_from_camera pose (OpenCV, Y-up world) to a Blender camera matrix."""
    if isinstance(rot_wc, Matrix):
        r_wc = rot_wc.to_3x3()
    else:
        r_wc = Matrix([list(map(float, row)) for row in rot_wc])
    if isinstance(pos_w, Vector):
        t_w = pos_w.copy()
    else:
        t_w = Vector(tuple(float(v) for v in pos_w))
    r_bc = _BLENDER_FROM_WORLD @ r_wc @ _OPENCV_FROM_BLENDER_CAM
    t_b = _BLENDER_FROM_WORLD @ t_w
    mat_4x4 = r_bc.to_4x4()
    mat_4x4.translation = t_b
    return mat_4x4


def _create_camera(
    scene: bpy.types.Scene,
    camera_cfg: dict,
    *,
    frame_offset: int = 0,
) -> bpy.types.Object:
    """Build a Blender camera from OpenCV intrinsics and a static or per-frame world pose.

    When ``camera_cfg`` has ``"moving": true`` with ``rotations``/``positions``, the camera
    is keyframed on frames ``frame_offset .. frame_offset + T - 1`` using quaternion
    shortest-path sign continuity. With ``frame_offset=0`` (FBX export) frame ``-1`` also
    holds frame 0's pose, matching the shifted armature action.
    """
    k = camera_cfg["intrinsics"]
    fx = float(k[0][0])
    fy = float(k[1][1])
    cx = float(k[0][2])
    cy = float(k[1][2])
    if fx <= 0.0 or fy <= 0.0 or cx <= 0.0 or cy <= 0.0:
        raise ValueError(f"Invalid camera intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}")

    res_x = max(1, int(round(2.0 * cx)))
    res_y = max(1, int(round(2.0 * cy)))
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.type = "PERSP"
    cam_data.sensor_width = _SENSOR_WIDTH_MM
    cam_data.sensor_height = _SENSOR_WIDTH_MM

    if res_x >= res_y:
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.lens = fx * _SENSOR_WIDTH_MM / res_x
        cam_data.shift_x = (0.5 * res_x - cx) / res_x
        cam_data.shift_y = (cy - 0.5 * res_y) / res_x
    else:
        cam_data.sensor_fit = "VERTICAL"
        cam_data.lens = fy * _SENSOR_WIDTH_MM / res_y
        cam_data.shift_x = (0.5 * res_x - cx) / res_y
        cam_data.shift_y = (cy - 0.5 * res_y) / res_y

    cam_obj = bpy.data.objects.new("Camera", cam_data)
    rotations = camera_cfg.get("rotations")
    positions = camera_cfg.get("positions")
    moving = bool(camera_cfg.get("moving")) and bool(rotations) and bool(positions)

    if not moving:
        # Static camera: exact same behavior as 0.4 (no animation data).
        cam_obj.matrix_world = _camera_matrix_blender(camera_cfg["rotation"], camera_cfg["position"])
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj
        return cam_obj

    if len(rotations) != len(positions):
        raise ValueError(
            f"Moving camera has {len(rotations)} rotations and {len(positions)} positions; "
            "they must have the same length."
        )

    cam_obj.rotation_mode = "QUATERNION"
    prev_quat = None
    first_loc = None
    first_quat = None
    for index, (rotation, position) in enumerate(zip(rotations, positions)):
        mat = _camera_matrix_blender(rotation, position)
        loc, quat, _scale = mat.decompose()
        if prev_quat is not None:
            dot = (
                prev_quat.w * quat.w
                + prev_quat.x * quat.x
                + prev_quat.y * quat.y
                + prev_quat.z * quat.z
            )
            if dot < 0.0:
                quat = Quaternion((-quat.w, -quat.x, -quat.y, -quat.z))
        prev_quat = quat
        if first_loc is None:
            first_loc, first_quat = loc, quat
        frame = index + frame_offset
        cam_obj.location = loc
        cam_obj.rotation_quaternion = quat
        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    if frame_offset == 0 and first_loc is not None:
        # Pre-roll pose matching _key_zero_pose(armature_obj, -1) for the FBX export.
        cam_obj.location = first_loc
        cam_obj.rotation_quaternion = first_quat
        cam_obj.keyframe_insert(data_path="location", frame=-1)
        cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=-1)

    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    # Leave the camera evaluated at its first pose (frame offset), not the last keyed frame.
    cam_obj.location = first_loc
    cam_obj.rotation_quaternion = first_quat
    scene.frame_set(frame_offset)
    bpy.context.view_layer.update()
    return cam_obj


def _parse_job_path(argv: list[str]) -> Path:
    if "--" not in argv:
        raise ValueError("Missing '-- <job.json>' argument separator.")
    after = argv[argv.index("--") + 1 :]
    if len(after) != 1:
        raise ValueError(f"Expected exactly 1 job JSON path after '--', got {len(after)}.")
    return Path(after[0])


def main() -> None:
    job_path = _parse_job_path(sys.argv)
    job = json.loads(job_path.read_text(encoding="utf-8"))

    bvh_path = Path(job["bvh_path"])
    fbx_path = Path(job["fbx_path"])
    sentinel_path = Path(job["sentinel_path"])
    frame_count = int(job["frame_count"])
    target_fps = float(job["fps"])
    simplify = float(job.get("simplify", 0.0))

    if frame_count < 1:
        raise ValueError(f"frame_count must be >= 1, got {frame_count}")
    if not math.isfinite(simplify) or not 0.0 <= simplify <= 1.0:
        raise ValueError(f"simplify must be a finite number from 0.0 to 1.0, got {simplify!r}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    fps_int, fps_base = _fps_to_blender(target_fps)
    scene.render.fps = fps_int
    scene.render.fps_base = fps_base

    bpy.ops.import_anim.bvh(
        filepath=str(bvh_path),
        use_fps_scale=False,
        update_scene_fps=False,
    )

    armatures = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        raise RuntimeError(f"Expected 1 imported armature, found {len(armatures)}.")
    armature_obj = armatures[0]

    # Shift the imported BVH action (frames 1..F) to 0..F-1 so the FBX animation
    # starts at time 0 (expected by Unity/Unreal, and landing on frames 1..F under
    # Blender's default anim_offset=1.0). Key the T-pose rest pose at frame -1
    # and stand on it during export with clean bake settings so it stays unbaked.
    anim_data = armature_obj.animation_data
    if anim_data is None or anim_data.action is None:
        raise RuntimeError("Imported BVH armature has no animation action.")
    _shift_action_frames(anim_data.action, -1.0)
    _key_zero_pose(armature_obj, -1)
    _decimate_action(armature_obj.animation_data.action, simplify)
    scene.frame_start = 0
    scene.frame_end = frame_count - 1
    _create_camera(scene, job["camera"])
    scene.frame_set(-1)

    fbx_path.parent.mkdir(parents=True, exist_ok=True)
    patch = _install_export_simplify(simplify) if simplify > 0.0 else None
    try:
        bpy.ops.export_scene.fbx(
            filepath=str(fbx_path),
            use_selection=False,
            add_leaf_bones=False,
            bake_anim=True,
            bake_anim_use_all_actions=False,
            bake_anim_use_nla_strips=False,
            bake_anim_use_all_bones=True,
            bake_anim_force_startend_keying=True,
            bake_anim_step=1.0,
            bake_anim_simplify_factor=1.0 if simplify > 0.0 else 0.0,
        )
    finally:
        if patch is not None:
            cls, original = patch
            cls.simplify = original

    if not fbx_path.is_file() or fbx_path.stat().st_size == 0:
        raise RuntimeError(f"Blender reported success but FBX file is missing or empty: {fbx_path}")

    sentinel_path.write_text("OK\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

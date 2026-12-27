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

    if frame_count < 1:
        raise ValueError(f"frame_count must be >= 1, got {frame_count}")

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
    scene.frame_start = 0
    scene.frame_end = frame_count - 1
    _create_camera(scene, job["camera"])
    scene.frame_set(-1)

    fbx_path.parent.mkdir(parents=True, exist_ok=True)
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
        bake_anim_simplify_factor=0.0,
    )

    if not fbx_path.is_file() or fbx_path.stat().st_size == 0:
        raise RuntimeError(f"Blender reported success but FBX file is missing or empty: {fbx_path}")

    sentinel_path.write_text("OK\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

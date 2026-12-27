"""Put the motion of a result folder on the active armature, inside the open file."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

from ._shared import blender_retarget
from ._shared import retarget_core as core
from .importer import set_timeline, wants_settings
from .results import locate, read_motion


def apply_to_armature(context, folder: str, *, edited: bool = False, bone_map: str = "",
                      keep_heading: bool = False, settings: str = "AUTO") -> tuple[str, list[str]]:
    """Returns ``(summary, warnings)``. Nothing is changed when this raises ``CameraFluxError``."""
    obj = context.view_layer.objects.active
    if obj is None or obj.type != "ARMATURE":
        raise core.CameraFluxError("Select your character's armature first.")
    if obj.library or obj.data.library:
        raise core.CameraFluxError("This armature is linked from another file. Make it local or open that file.")
    animation = obj.animation_data
    if animation is not None and (animation.use_tweak_mode or animation.is_property_readonly("action")):
        raise core.CameraFluxError(
            f"{obj.name!r} is in NLA tweak mode. Leave it (Tab in the NLA editor), then try again."
        )
    result = locate(folder, edited=edited)
    motion = read_motion(result.bvh)
    context.view_layer.update()

    info = blender_retarget._extract_armature_info(obj)
    try:
        armature, mapping, spine, neck = core.select_armature([info], Path(bone_map) if bone_map.strip() else None)
    except (ValueError, RecursionError, OverflowError) as exc:
        if not bone_map.strip():
            raise
        raise core.CameraFluxError('The bone map cannot be read. It must be UTF-8 JSON like {"Hips": "pelvis"}.') from exc
    missing = core._missing_required(mapping, spine)
    if missing:
        names = ", ".join(core._SLOT_LABELS.get(slot, slot) for slot in missing)
        raise core.CameraFluxError(f"Could not find these bones on {obj.name!r}: {names}. A bone map (JSON) can name them.")
    left, forward, up = core.validate_mapping(armature["bones"], mapping, spine, neck)
    bones, hips, quats, hips_loc, scale, _floor, _pairs, _unmapped, heading_warnings, _ = core.compute_retarget_data(
        motion, armature, mapping, spine, neck, left, forward, up, keep_heading=keep_heading
    )
    frames = motion.world_pos.shape[0]
    warnings = list(heading_warnings) + core._optional_bone_warnings(mapping)
    apply_settings = wants_settings(context.scene, settings)

    animation = obj.animation_data or obj.animation_data_create()
    if animation.action is not None:
        animation.action.use_fake_user = True  # keep it when the file is saved
        warnings.append(f"The action {animation.action.name!r} was replaced; it is kept in the file.")
    tracks = [t for t in animation.nla_tracks if not t.mute]
    for track in tracks:
        track.mute = True
    if tracks:
        warnings.append(f"Muted {len(tracks)} NLA track(s) so that only the new motion plays.")
    if any(d.data_path.startswith("pose.bones[") for d in animation.drivers):
        warnings.append("This armature has bone drivers; they can override parts of the motion.")
    muted = 0
    for name in bones:
        for constraint in obj.pose.bones[name].constraints:
            if not constraint.mute:
                constraint.mute = True
                muted += 1
    if muted:
        warnings.append(f"Switched off {muted} bone constraint(s) so the new motion drives the bones.")
    if obj.data.pose_position == "REST":
        warnings.append("The armature is set to Rest Position; switch to Pose Position to see the motion.")

    # The motion assumes that the bones it does not key stand in their rest pose.
    rest_pose = Matrix.Identity(4)
    if any(abs(v) > 1e-4 for b in obj.pose.bones for row in b.matrix_basis - rest_pose for v in row):
        warnings.append("The armature's pose was reset to the rest pose (Undo brings it back).")
    for pose_bone in obj.pose.bones:
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pose_bone.rotation_euler = (0.0, 0.0, 0.0)
        pose_bone.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)

    action = bpy.data.actions.new(name=result.folder.name or "motion")
    action.use_fake_user = True
    animation.action = action
    raw = np.concatenate([quats.astype(np.float32).ravel(), hips_loc.astype(np.float32).ravel()]).tolist()
    blender_retarget._write_keys(obj, action, bones, hips, raw, frames, first_frame=1, keep_rotation_mode=True)

    if apply_settings:
        set_timeline(context.scene, motion.fps, frames)
    else:
        warnings.append(f"Scene range and frame rate were not changed (motion: frames 1-{frames} at {motion.fps:.3f} fps).")
        context.scene.frame_set(context.scene.frame_current)
    return f"Motion put on {obj.name!r}: {len(bones)} bones, {frames} frames, scale {scale:.2f}.", warnings


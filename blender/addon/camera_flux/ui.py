"""Panel, operators and preferences in the "camera-flux" tab of the 3D view sidebar."""

from __future__ import annotations

import textwrap

import bpy

from . import apply, importer
from ._shared.retarget_core import CameraFluxError
from .job import Job

_job: Job | None = None
_messages: list[tuple[str, str]] = []  # (icon, text) shown in the panel


def _path(value: str) -> str:
    return bpy.path.abspath(value) if value.strip() else ""


def _show(operator, warnings: list[str], done: str) -> None:
    _messages[:] = [("CHECKMARK", done)] + [("ERROR", w) for w in warnings]
    for text in warnings:
        operator.report({"WARNING"}, text)
    operator.report({"INFO"}, done)


def _fail(operator, error: Exception) -> set[str]:
    _messages[:] = [("CANCEL", str(error))]
    operator.report({"ERROR"}, str(error))
    return {"CANCELLED"}


class CameraFluxPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    camera_flux_folder: bpy.props.StringProperty(
        name="camera-flux folder", subtype="DIR_PATH",
        description="Only needed to make motion from a video here. The add-on runs main.py from this folder",
    )

    def draw(self, context):
        self.layout.prop(self, "camera_flux_folder")


class CameraFluxSettings(bpy.types.PropertyGroup):
    result_folder: bpy.props.StringProperty(name="Folder", subtype="DIR_PATH",
                                            description="A folder in camera-flux/output")
    video: bpy.props.StringProperty(name="Video", subtype="FILE_PATH",
                                    description="The original video, shown behind the camera")
    video_start: bpy.props.FloatProperty(name="Video start (s)", min=0.0,
                                         description="The start time that was given to camera-flux, if any")
    edited: bpy.props.BoolProperty(name="Use the edited motion", description="motion_edited instead of motion")
    cutout: bpy.props.BoolProperty(name="Actor cut-out plane", description="A plane showing the video with the mask as alpha")
    scene_settings: bpy.props.EnumProperty(
        name="Scene",
        description="Set frame range, frame rate, render size and active camera to those of the motion",
        items=(("AUTO", "Only if empty", "Only when the scene has no objects"), ("YES", "Yes", ""), ("NO", "No", "")),
    )
    bone_map: bpy.props.StringProperty(name="Bones", subtype="FILE_PATH",
                                       description="Optional JSON, as for the command line --bones")
    keep_heading: bpy.props.BoolProperty(name="Keep the video's heading")
    source_video: bpy.props.StringProperty(name="Video", subtype="FILE_PATH",
                                           description="Make motion from this video")


class CAMERAFLUX_OT_import(bpy.types.Operator):
    bl_idname = "camera_flux.import_result"
    bl_label = "Import result"
    bl_description = "Import skeleton, camera and video into a new collection"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        s = context.window_manager.camera_flux
        try:
            warnings = importer.import_result(
                context, _path(s.result_folder), edited=s.edited, video=_path(s.video),
                video_start=s.video_start, settings=s.scene_settings, cutout=s.cutout,
            )
        except (CameraFluxError, OSError) as exc:
            return _fail(self, exc)
        _show(self, warnings, "Result imported.")
        return {"FINISHED"}


class CAMERAFLUX_OT_apply(bpy.types.Operator):
    bl_idname = "camera_flux.apply_motion"
    bl_label = "Put on active armature"
    bl_description = "Make a new action on your armature from the motion in the result folder"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "POSE"}

    def execute(self, context):
        s = context.window_manager.camera_flux
        try:
            done, warnings = apply.apply_to_armature(
                context, _path(s.result_folder), edited=s.edited, bone_map=_path(s.bone_map),
                keep_heading=s.keep_heading, settings=s.scene_settings,
            )
        except (CameraFluxError, OSError) as exc:
            return _fail(self, exc)
        _show(self, warnings, done)
        return {"FINISHED"}


class CAMERAFLUX_OT_make(bpy.types.Operator):
    bl_idname = "camera_flux.make"
    bl_label = "Make from video"
    bl_description = "Run your camera-flux on this PC in the background, then import the result"

    @classmethod
    def poll(cls, context):
        return _job is None or _job.state != "running"

    def execute(self, context):
        global _job
        s = context.window_manager.camera_flux
        folder = context.preferences.addons[__package__].preferences.camera_flux_folder
        try:
            _job = Job(_path(folder), _path(s.source_video), blender=bpy.app.binary_path)
        except (CameraFluxError, OSError) as exc:
            return _fail(self, exc)
        _messages.clear()
        if not bpy.app.timers.is_registered(_tick):
            bpy.app.timers.register(_tick, first_interval=0.5, persistent=True)
        return {"FINISHED"}


class CAMERAFLUX_OT_cancel(bpy.types.Operator):
    bl_idname = "camera_flux.cancel"
    bl_label = "Cancel"
    bl_description = "Stop camera-flux"

    def execute(self, context):
        if _job is not None:
            _job.cancel()
            _messages[:] = [("CANCEL", "Cancelled.")]
        return {"FINISHED"}


def _redraw() -> None:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _import_job_result(job: Job) -> None:
    s = bpy.context.window_manager.camera_flux
    s.result_folder, s.video, s.video_start, s.edited = str(job.output), str(job.video), 0.0, False
    windows = bpy.context.window_manager.windows
    override = {"window": windows[0]} if windows else {}
    try:
        with bpy.context.temp_override(**override):
            bpy.ops.camera_flux.import_result("EXEC_DEFAULT", True)  # True: one undo step
    except RuntimeError as exc:  # poll failed (edit mode), or the operator reported an error
        _messages[:] = [("ERROR", f"The motion is ready but was not imported. Press Import result. ({str(exc).strip()})")]
    _messages.extend(("ERROR", w) for w in job.warnings)


def _tick() -> float | None:
    if _job is None or _job.state != "running":
        return None
    state = _job.poll()
    if state == "done":
        _import_job_result(_job)
    elif state == "failed":
        _messages[:] = [("CANCEL", _job.error)]
    _redraw()
    return 0.5 if state == "running" else None


class CAMERAFLUX_PT_panel(bpy.types.Panel):
    bl_label = "camera-flux"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "camera-flux"

    def draw(self, context):
        layout = self.layout
        s = context.window_manager.camera_flux

        box = layout.box()
        box.label(text="Import a result")
        for name in ("result_folder", "video", "video_start", "edited", "cutout", "scene_settings"):
            box.prop(s, name)
        box.operator(CAMERAFLUX_OT_import.bl_idname, icon="IMPORT")

        box = layout.box()
        box.label(text="On your character")
        box.prop(s, "bone_map")
        box.prop(s, "keep_heading")
        box.operator(CAMERAFLUX_OT_apply.bl_idname, icon="ARMATURE_DATA")

        box = layout.box()
        box.label(text="Make from a video")
        box.prop(context.preferences.addons[__package__].preferences, "camera_flux_folder", text="Program")
        box.prop(s, "source_video")
        if _job is not None and _job.state == "running":
            box.label(text=_job.describe(), icon="TIME")
            box.operator(CAMERAFLUX_OT_cancel.bl_idname, icon="CANCEL")
        else:
            box.operator(CAMERAFLUX_OT_make.bl_idname, icon="PLAY")

        width = max(24, int(context.region.width / 8)) if context.region else 40
        for icon, text in _messages:
            column = layout.column(align=True)
            for i, line in enumerate(textwrap.wrap(text, width)):
                column.label(text=line, icon=icon if i == 0 else "BLANK1")


_CLASSES = (
    CameraFluxPreferences,
    CameraFluxSettings,
    CAMERAFLUX_OT_import,
    CAMERAFLUX_OT_apply,
    CAMERAFLUX_OT_make,
    CAMERAFLUX_OT_cancel,
    CAMERAFLUX_PT_panel,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.camera_flux = bpy.props.PointerProperty(type=CameraFluxSettings)


def unregister() -> None:
    global _job
    if _job is not None:
        _job.cancel()
        _job = None
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _messages.clear()
    del bpy.types.WindowManager.camera_flux
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

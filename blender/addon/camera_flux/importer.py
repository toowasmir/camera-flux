"""Import a result folder into the open file."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from ._shared import export_fbx
from ._shared.retarget_core import CameraFluxError
from .results import locate, read_motion


def _scene_settings(scene) -> list[tuple[object, str]]:
    render = scene.render
    return [(render, n) for n in ("fps", "fps_base", "resolution_x", "resolution_y", "resolution_percentage",
                                  "pixel_aspect_x", "pixel_aspect_y")] + [(scene, "frame_start"), (scene, "frame_end"),
                                                                          (scene, "camera"),
                                                                          (scene.unit_settings, "scale_length")]


_DATA = ("objects", "armatures", "cameras", "actions", "meshes", "materials", "images", "movieclips", "collections")


def _datablocks() -> set:
    return {block for kind in _DATA for block in getattr(bpy.data, kind)}


def _check_numbers(blocks: set, name: str) -> None:
    """The fbx file has its own copy of the motion, so what arrived is checked too."""
    arrays = [np.array(o.matrix_world) for o in blocks if isinstance(o, bpy.types.Object)]
    arrays += [np.array([b.head_local for b in a.bones]) for a in blocks if isinstance(a, bpy.types.Armature)]
    for action in (a for a in blocks if isinstance(a, bpy.types.Action)):
        for layer in action.layers:
            for strip in layer.strips:
                for curve in (c for bag in strip.channelbags for c in bag.fcurves):
                    values = np.empty(2 * len(curve.keyframe_points), dtype=np.float32)
                    curve.keyframe_points.foreach_get("co", values)
                    arrays.append(values)
    if not all(np.all(np.abs(a) <= 1e8) for a in arrays):  # NaN fails too; 1e8 allows centimetres
        raise CameraFluxError(f"{name} is damaged: it holds values that are not usable numbers.")


def set_timeline(scene, fps: float, frames: int) -> None:
    scene.render.fps, scene.render.fps_base = export_fbx._fps_to_blender(fps)
    scene.frame_start, scene.frame_end = 1, frames
    scene.frame_set(1)


def wants_settings(scene, choice: str) -> bool:
    return choice == "YES" or (choice == "AUTO" and len(scene.objects) == 0)


def _load_video(video: str, warnings: list[str]):
    if not video.strip():
        warnings.append("No video chosen, so the camera has no background. Choose the original video and import again.")
        return None
    path = Path(video)
    if not path.is_file():
        raise CameraFluxError(f"Video file not found: {path}")
    try:
        clip = bpy.data.movieclips.load(str(path), check_existing=False)
    except RuntimeError as exc:
        raise CameraFluxError(f"Blender cannot read this video: {path.name}") from exc
    if clip.frame_duration < 1:  # Blender "loads" any file; an unreadable one has no frames
        bpy.data.movieclips.remove(clip)
        raise CameraFluxError(f"Blender cannot read this video: {path.name}")
    return clip


def _movie_node(tree, path: Path, frames: int, offset: int, data: bool):
    image = bpy.data.images.load(str(path), check_existing=False)
    if data:
        image.colorspace_settings.name = "Non-Color"
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.extension = "CLIP"
    user = node.image_user
    user.frame_start, user.frame_duration, user.frame_offset = 1, frames, offset
    user.use_auto_refresh = True
    return node


def _cutout_plane(collection, camera, cfg: dict, depth: float, video: Path, mask: Path, frames: int, offset: int):
    """A plane in front of the camera that shows the video only where the mask is white."""
    k = cfg["intrinsics"]
    fx, fy, cx, cy = k[0][0], k[1][1], k[0][2], k[1][2]
    width, height = 2 * cx, 2 * cy
    pixels = ((0, height), (width, height), (width, 0), (0, 0))  # bottom left, then counter-clockwise
    corners = [((u - cx) / fx * depth, -(v - cy) / fy * depth, -depth) for u, v in pixels]
    mesh = bpy.data.meshes.new("Actor cut-out")
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    uvs = mesh.uv_layers.new()
    for loop, uv in zip(uvs.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop.uv = uv

    material = bpy.data.materials.new("Actor cut-out")
    material.use_nodes = True
    material.surface_render_method = "BLENDED"
    tree = material.node_tree
    tree.nodes.clear()
    colour = _movie_node(tree, video, frames, offset, data=False)
    alpha = _movie_node(tree, mask, frames, 0, data=True)  # the mask follows the motion's own timeline
    emission = tree.nodes.new("ShaderNodeEmission")
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    mix = tree.nodes.new("ShaderNodeMixShader")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(colour.outputs["Color"], emission.inputs["Color"])
    tree.links.new(alpha.outputs["Color"], mix.inputs[0])
    tree.links.new(transparent.outputs[0], mix.inputs[1])
    tree.links.new(emission.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs["Surface"])
    mesh.materials.append(material)

    plane = bpy.data.objects.new("Actor cut-out", mesh)
    collection.objects.link(plane)
    plane.parent = camera
    return plane


def import_result(context, folder: str, *, edited: bool = False, video: str = "", video_start: float = 0.0,
                  settings: str = "AUTO", cutout: bool = False) -> list[str]:
    """Everything goes into one new collection. Returns warnings for the user."""
    result = locate(folder, edited=edited)
    motion = read_motion(result.bvh)
    frames = motion.world_pos.shape[0]
    cfg = result.camera
    fps = cfg["fps"] if cfg else motion.fps
    warnings: list[str] = []
    existing = _datablocks()
    clip = _load_video(video, warnings)
    offset = int(round(video_start * fps))
    if clip is not None and clip.fps > 0 and abs(clip.fps - fps) > 0.01:
        warnings.append(f"The video has {clip.fps:.3f} frames per second and the motion {fps:.3f}; they will drift apart.")
    if edited:
        warnings.append("An edited motion may no longer match the video and the mask in time.")

    scene, view_layer = context.scene, context.view_layer
    apply_settings = wants_settings(scene, settings)
    saved = [(owner, name, getattr(owner, name)) for owner, name in _scene_settings(scene)]
    current = scene.frame_current
    selected, active = list(context.selected_objects), view_layer.objects.active
    collection = bpy.data.collections.new(f"camera-flux {result.folder.name}")
    scene.collection.children.link(collection)
    completed = False
    try:
        # The fbx importer scales by the scene's unit scale; the bvh importer and the camera do not.
        scene.unit_settings.scale_length = 1.0
        try:
            if result.motion.suffix == ".fbx":
                bpy.ops.import_scene.fbx(filepath=str(result.motion))
            else:
                bpy.ops.import_anim.bvh(filepath=str(result.motion), use_fps_scale=False,
                                        update_scene_fps=False, update_scene_duration=False)
        except RuntimeError as exc:
            raise CameraFluxError(f"Blender could not import {result.motion.name}. The file may be damaged.") from exc
        view_layer.update()
        _check_numbers(_datablocks() - existing, result.motion.name)
        cameras = [o for o in bpy.data.objects if o not in existing and o.type == "CAMERA"]
        if cfg:
            for obj in cameras:
                data = obj.data
                bpy.data.objects.remove(obj)
                bpy.data.cameras.remove(data)
            camera = export_fbx._create_camera(scene, cfg)
        elif cameras:
            camera = cameras[0]
            warnings.append("There is no camera.json; the camera of the fbx file is used.")
        else:
            camera = None
            warnings.append("There is no camera.json, so no camera was made.")

        for obj in [o for o in bpy.data.objects if o not in existing]:
            for old in list(obj.users_collection):
                old.objects.unlink(obj)
            collection.objects.link(obj)
        view_layer.update()

        if camera is not None and clip is not None:
            clip.frame_start = 1 - offset
            data = camera.data
            data.show_background_images = True
            background = data.background_images.new()
            background.source = "MOVIE_CLIP"
            background.clip = clip
            background.alpha = 1.0
            background.frame_method = "FIT"
            background.display_depth = "BACK"
        if cutout:
            if not (cfg and clip and result.mask):
                warnings.append("The cut-out plane needs camera.json, mask.mp4 and a video, so it was not made.")
            else:
                forward = camera.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
                hips = motion.world_pos[:, motion.names.index("Hips")]
                depths = sorted((Vector(p) - camera.matrix_world.translation).dot(forward) for p in hips)
                depth = max(depths[len(depths) // 2], 0.5)
                _cutout_plane(collection, camera, cfg, depth, Path(video), result.mask, frames, offset)
        completed = True
    finally:
        for owner, name, value in saved:
            setattr(owner, name, value)
        scene.frame_set(current)
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        view_layer.objects.active = active
        if not completed:
            bpy.data.batch_remove(_datablocks() - existing)

    if apply_settings:
        set_timeline(scene, fps, frames)
        if cfg:
            scene.render.resolution_x = round(2 * cfg["intrinsics"][0][2])
            scene.render.resolution_y = round(2 * cfg["intrinsics"][1][2])
            scene.render.resolution_percentage = 100
            scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
        if camera is not None:
            scene.camera = camera
    else:
        warnings.append(f"Scene settings were not changed (motion: frames 1-{frames} at {fps:.3f} fps).")
    return warnings

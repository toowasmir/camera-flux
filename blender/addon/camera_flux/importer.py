"""Import a result folder into the open file."""

from __future__ import annotations

import re
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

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
        for curve in export_fbx._iter_action_fcurves(action):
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


_SCENE_COLORS = {
    "floor": (0.42, 0.44, 0.47, 0.16),  # subtle studio grey
    "fence": (0.72, 0.52, 0.28, 0.22),  # muted amber
    "wall": (0.38, 0.46, 0.58, 0.20),  # muted slate
    "step": (0.48, 0.56, 0.52, 0.22),  # muted sage/slate
    "prop": (0.56, 0.48, 0.60, 0.22),  # muted mauve/slate
}

_BOX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (3, 0, 4, 7), (1, 2, 6, 5))


_MAX_NAME_BYTES = 63  # Blender datablock name limit (63 UTF-8 bytes)
_NAME_SEPARATORS = re.compile(r"[^\w.-]+", re.UNICODE)


def _truncate_name(text: str, limit: int = _MAX_NAME_BYTES) -> str:
    out = []
    size = 0
    for char in text:
        width = len(char.encode("utf-8"))
        if size + width > limit:
            break
        out.append(char)
        size += width
    return "".join(out)


def _surface_name(surface_id: str, used: set[str] | None = None) -> str:
    """Safe readable Blender name for any printable id, unique when ``used`` is given.

    ``floor`` -> ``Scene_Floor``, ``fence_1`` -> ``Scene_Fence_1``,
    ``wall:front/1`` -> ``Scene_Wall_Front_1``. Long ids are truncated to Blender's
    63-byte datablock name limit and collisions get a numeric suffix.
    """
    cleaned = _NAME_SEPARATORS.sub("_", surface_id.strip())
    words = []
    for part in cleaned.split("_"):
        if not part:
            continue
        if part[0].isalpha():
            part = part[0].upper() + part[1:]
        words.append(part)
    name = _truncate_name("Scene_" + "_".join(words) if words else "Scene_Surface")
    if used is None:
        return name
    candidate = name
    index = 2
    while candidate in used:
        suffix = f"_{index}"
        candidate = _truncate_name(name, _MAX_NAME_BYTES - len(suffix.encode("utf-8"))) + suffix
        index += 1
    used.add(candidate)
    return candidate


def _scene_material(kind: str, cache: dict) -> bpy.types.Material:
    if kind in cache:
        return cache[kind]
    colour = _SCENE_COLORS.get(kind, (0.45, 0.48, 0.52, 0.20))
    material = bpy.data.materials.new(f"Scene_{kind.title()}_Mat")
    material.use_nodes = True
    material.diffuse_color = colour
    material.surface_render_method = "BLENDED"
    tree = material.node_tree
    if tree is not None:
        bsdf = tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = colour
            bsdf.inputs["Alpha"].default_value = colour[3]
    cache[kind] = material
    return material


def _scene_proxy(collection, cfg: dict):
    """Create proxy boxes for detected scene surfaces in a ``Scene`` sub-collection."""
    surfaces = cfg.get("surfaces") or []
    scene_collection = bpy.data.collections.new("Scene")
    collection.children.link(scene_collection)
    materials: dict = {}
    used_names: set[str] = {obj.name for obj in bpy.data.objects}
    to_blender = export_fbx._BLENDER_FROM_WORLD
    for surface in surfaces:
        sx, sy, sz = (float(v) for v in surface["size"])
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        corners = [
            (-hx, -hy, -hz),
            (hx, -hy, -hz),
            (hx, hy, -hz),
            (-hx, hy, -hz),
            (-hx, -hy, hz),
            (hx, -hy, hz),
            (hx, hy, hz),
            (-hx, hy, hz),
        ]
        name = _surface_name(surface["id"], used_names)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(corners, [], list(_BOX_FACES))
        mesh.materials.append(_scene_material(surface["kind"], materials))
        mesh.update()

        obj = bpy.data.objects.new(name, mesh)
        obj.display_type = "WIRE"
        rot_wl = Matrix([[float(v) for v in row] for row in surface["rotation"]])
        center_w = Vector(tuple(float(v) for v in surface["center"]))
        matrix = (to_blender @ rot_wl).to_4x4()
        matrix.translation = to_blender @ center_w
        scene_collection.objects.link(obj)
        obj.matrix_world = matrix
    return scene_collection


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


def _cutout_depth(cfg: dict, camera, hips) -> float:
    """Median hip depth in front of each frame's own camera pose (world metres)."""
    rotations = cfg.get("rotations")
    positions = cfg.get("positions")
    moving = bool(cfg.get("moving")) and bool(rotations) and bool(positions)
    depths = []
    for i, hip in enumerate(hips):
        if moving:
            index = min(i, len(rotations) - 1)
            matrix = export_fbx._camera_matrix_blender(rotations[index], positions[index])
        else:
            matrix = camera.matrix_world
        forward = matrix.to_3x3() @ Vector((0.0, 0.0, -1.0))
        depths.append((Vector(hip) - matrix.translation).dot(forward))
    depths.sort()
    return max(depths[len(depths) // 2], 0.5)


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
            if cfg.get("moving") and cfg.get("rotations") and cfg.get("positions"):
                camera = export_fbx._create_camera(scene, cfg, frame_offset=1)
            else:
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
        if result.scene is not None:
            _scene_proxy(collection, result.scene)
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
                hips = motion.world_pos[:, motion.names.index("Hips")]
                depth = _cutout_depth(cfg, camera, hips)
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

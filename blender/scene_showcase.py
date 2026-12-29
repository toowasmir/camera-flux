"""Blender-side PBR showcase scene builder and renderer.

Runs inside Blender's bundled Python (4.5 / 5.3) in background mode and is
invoked by ``camera_flux.scene.showcase.render_showcase``. Uses only the
standard library, ``bpy`` and ``mathutils``. All asset files are local paths
supplied in the job JSON; this script never opens network connections.

Usage:
    blender --background --factory-startup --offline-mode --python-exit-code 1 \
        --python blender/scene_showcase.py -- <job.json>
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
from pathlib import Path

try:
    import bpy
    from mathutils import Matrix, Vector
except ImportError:  # pragma: no cover - only hit when importing pure helpers in host tests
    bpy = None
    Matrix = None
    Vector = None

# Canonical Y-up world metres (x, y, z) -> Blender Z-up (x, -z, y).
# Matches blender/addon/camera_flux/importer.py and blender/export_fbx.py.
_BLENDER_FROM_WORLD = (
    Matrix(
        (
            (1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            (0.0, 1.0, 0.0),
        )
    )
    if Matrix is not None
    else None
)

_MAX_NAME_BYTES = 63  # Blender datablock name limit (63 UTF-8 bytes)

_BOX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (3, 0, 4, 7), (1, 2, 6, 5))

_STYLES = {
    "studio": {
        "horizon": (0.17, 0.18, 0.22),
        "zenith": (0.018, 0.02, 0.03),
        "world_strength": 0.45,
        "hdri_strength": 0.65,
        "floor": ((0.22, 0.23, 0.26), 0.44),
        "wall": ((0.31, 0.32, 0.35), 0.58),
        "step": ((0.26, 0.27, 0.30), 0.5),
        "fence": ((0.10, 0.11, 0.14), 0.32),
        "prop": ((0.55, 0.34, 0.22), 0.48),
        "hero": ((0.58, 0.45, 0.37), 0.38),
        "camera_offset": (1.85, -3.75, 0.35),
        "camera_lens": 42.0,
        "orbit_deg": 14.0,
        "env_rotation": 0.6,
        "skyline": ((0.025, 0.03, 0.05), 0.85),
    },
    "rooftop": {
        "horizon": (0.36, 0.18, 0.10),
        "zenith": (0.012, 0.022, 0.07),
        "world_strength": 0.62,
        "hdri_strength": 0.75,
        "floor": ((0.16, 0.16, 0.17), 0.56),
        "wall": ((0.22, 0.215, 0.21), 0.72),
        "step": ((0.19, 0.19, 0.20), 0.62),
        "fence": ((0.075, 0.085, 0.11), 0.30),
        "prop": ((0.35, 0.25, 0.18), 0.55),
        "hero": ((0.42, 0.46, 0.54), 0.36),
        "camera_offset": (2.25, -4.05, 0.12),
        "camera_lens": 38.0,
        "orbit_deg": 16.0,
        "env_rotation": 2.1,
        "skyline": ((0.025, 0.035, 0.07), 0.8),
    },
    "outdoor": {
        "horizon": (0.62, 0.72, 0.86),
        "zenith": (0.14, 0.30, 0.60),
        "world_strength": 0.9,
        "hdri_strength": 0.65,
        "floor": ((0.30, 0.29, 0.26), 0.74),
        "wall": ((0.43, 0.41, 0.36), 0.8),
        "step": ((0.37, 0.35, 0.31), 0.72),
        "fence": ((0.28, 0.21, 0.14), 0.46),
        "prop": ((0.33, 0.42, 0.30), 0.62),
        "hero": ((0.62, 0.52, 0.42), 0.4),
        "camera_offset": (2.75, -4.75, 0.42),
        "camera_lens": 36.0,
        "orbit_deg": 12.0,
        "env_rotation": 3.4,
        "skyline": ((0.18, 0.24, 0.16), 0.9),
    },
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _rgba(rgb, alpha=1.0):
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha))


def _scale_rgb(rgb, factor):
    return (
        max(0.0, min(1.0, float(rgb[0]) * factor)),
        max(0.0, min(1.0, float(rgb[1]) * factor)),
        max(0.0, min(1.0, float(rgb[2]) * factor)),
    )


def _set_attr(target, name, value):
    try:
        setattr(target, name, value)
        return True
    except Exception:
        return False


def _input(node, *names):
    for name in names:
        socket = node.inputs.get(name)
        if socket is not None:
            return socket
    return None


def _output(node, *names):
    for name in names:
        socket = node.outputs.get(name)
        if socket is not None:
            return socket
    return None


def _set_input(node, value, *names):
    socket = _input(node, *names)
    if socket is not None:
        socket.default_value = value
        return socket
    return None


def _link(links, from_socket, to_socket):
    if from_socket is None or to_socket is None:
        return False
    links.new(from_socket, to_socket)
    return True


def _new_material(name):
    material = bpy.data.materials.new(name)
    _set_attr(material, "use_nodes", True)
    if material.node_tree is None:
        material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    return material, tree.nodes, tree.links


def _load_image(path, key, assets_used, warnings, *, non_color=False):
    if not path:
        return None
    image_path = Path(path)
    if not image_path.is_file():
        warnings.append(f"Asset file not found for {key}: {image_path}; using procedural material.")
        return None
    try:
        image = bpy.data.images.load(str(image_path), check_existing=True)
    except Exception as exc:
        warnings.append(f"Could not load {key} texture ({image_path.name}): {exc}; using procedural material.")
        return None
    if non_color:
        try:
            image.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    if key not in assets_used:
        assets_used.append(key)
    return image


def _make_image_node(nodes, links, image, coord_socket, scale):
    mapping = nodes.new("ShaderNodeMapping")
    _set_input(mapping, (scale, scale, scale), "Scale")
    _link(links, coord_socket, _input(mapping, "Vector"))
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    _set_attr(texture, "projection", "BOX")
    _set_attr(texture, "projection_blend", 0.3)
    _link(links, _output(mapping, "Vector"), _input(texture, "Vector"))
    return texture


def _make_pbr_material(
    name,
    base_color,
    roughness,
    *,
    metallic=0.0,
    noise_scale=6.0,
    bump_strength=0.16,
    rim_color=None,
    rim_strength=0.08,
    coat_weight=0.0,
    sheen=0.0,
    coord_name="Object",
    texture_scale=0.5,
    diffuse_image=None,
    rough_image=None,
):
    """Build a procedural PBR material with optional image textures."""
    material, nodes, links = _new_material(name)
    material.diffuse_color = _rgba(base_color)

    output = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    _set_input(bsdf, _rgba(base_color), "Base Color")
    _set_input(bsdf, float(roughness), "Roughness")
    _set_input(bsdf, float(metallic), "Metallic")
    _set_input(bsdf, 0.5, "Specular IOR Level")
    if coat_weight > 0.0:
        _set_input(bsdf, float(coat_weight), "Coat Weight")
        _set_input(bsdf, 0.12, "Coat Roughness")
    if sheen > 0.0:
        _set_input(bsdf, float(sheen), "Sheen Weight")
        _set_input(bsdf, 0.45, "Sheen Roughness")

    texcoord = nodes.new("ShaderNodeTexCoord")
    coord_socket = _output(texcoord, coord_name) or _output(texcoord, "Object")

    # Base colour variation (Noise -> ColorRamp -> Base Color) unless an image overrides it.
    noise_base = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_base, float(noise_scale), "Scale")
    _set_input(noise_base, 7.0, "Detail")
    _set_input(noise_base, 0.58, "Roughness")
    _link(links, coord_socket, _input(noise_base, "Vector"))
    ramp = nodes.new("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    elements[0].position = 0.32
    elements[0].color = _rgba(_scale_rgb(base_color, 0.72))
    elements[1].position = 0.7
    elements[1].color = _rgba(_scale_rgb(base_color, 1.22))
    _link(links, _output(noise_base, "Factor", "Fac"), _input(ramp, "Factor", "Fac"))

    if diffuse_image is not None:
        texture = _make_image_node(nodes, links, diffuse_image, coord_socket, texture_scale)
        _link(links, _output(texture, "Color"), _input(bsdf, "Base Color"))
    else:
        _link(links, _output(ramp, "Color"), _input(bsdf, "Base Color"))

    # Roughness variation.
    if rough_image is not None:
        texture_r = _make_image_node(nodes, links, rough_image, coord_socket, texture_scale)
        _link(links, _output(texture_r, "Color"), _input(bsdf, "Roughness"))
    else:
        noise_rough = nodes.new("ShaderNodeTexNoise")
        _set_input(noise_rough, float(noise_scale * 1.7), "Scale")
        _set_input(noise_rough, 4.0, "Detail")
        _set_input(noise_rough, 0.55, "Roughness")
        _link(links, coord_socket, _input(noise_rough, "Vector"))
        remap = nodes.new("ShaderNodeMapRange")
        _set_input(remap, 0.25, "From Min")
        _set_input(remap, 0.75, "From Max")
        _set_input(remap, max(0.02, roughness - 0.13), "To Min")
        _set_input(remap, min(1.0, roughness + 0.13), "To Max")
        _link(links, _output(noise_rough, "Factor", "Fac"), _input(remap, "Value"))
        _link(links, _output(remap, "Result"), _input(bsdf, "Roughness"))

    # Bump detail.
    noise_bump = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_bump, float(noise_scale * 4.0), "Scale")
    _set_input(noise_bump, 6.0, "Detail")
    _set_input(noise_bump, 0.62, "Roughness")
    _link(links, coord_socket, _input(noise_bump, "Vector"))
    bump = nodes.new("ShaderNodeBump")
    _set_input(bump, float(bump_strength), "Strength")
    _set_input(bump, 0.025, "Distance")
    _link(links, _output(noise_bump, "Factor", "Fac"), _input(bump, "Height"))
    _link(links, _output(bump, "Normal"), _input(bsdf, "Normal"))

    # Rim lighting using Layer Weight -> ColorRamp -> Emission.
    if rim_strength > 0.0:
        layer = nodes.new("ShaderNodeLayerWeight")
        _set_input(layer, 0.35, "Blend")
        rim_ramp = nodes.new("ShaderNodeValToRGB")
        rim_ramp.color_ramp.elements[0].position = 0.52
        rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        rim_ramp.color_ramp.elements[1].position = 0.95
        rim_color = rim_color if rim_color is not None else _scale_rgb(base_color, 1.6)
        rim_ramp.color_ramp.elements[1].color = _rgba(rim_color)
        _link(links, _output(layer, "Facing"), _input(rim_ramp, "Factor", "Fac"))
        _link(links, _output(rim_ramp, "Color"), _input(bsdf, "Emission Color"))
        _set_input(bsdf, float(rim_strength), "Emission Strength")

    return material


# ---------------------------------------------------------------------------
# World and lighting
# ---------------------------------------------------------------------------


def _build_world(scene, cfg, env_path, assets_used, warnings):
    world = bpy.data.worlds.new("ShowcaseWorld")
    _set_attr(world, "use_nodes", True)
    scene.world = world
    tree = world.node_tree
    nodes, links = tree.nodes, tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputWorld")
    background = nodes.new("ShaderNodeBackground")
    links.new(background.outputs["Background"], output.inputs["Surface"])

    env_image = _load_image(env_path, "env", assets_used, warnings) if env_path else None
    if env_image is not None:
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = env_image
        mapping = nodes.new("ShaderNodeMapping")
        _set_input(mapping, (0.0, 0.0, float(cfg.get("env_rotation", 0.0))), "Rotation")
        texcoord = nodes.new("ShaderNodeTexCoord")
        _link(links, _output(texcoord, "Generated"), _input(mapping, "Vector"))
        _link(links, _output(mapping, "Vector"), _input(env, "Vector"))
        _link(links, _output(env, "Color"), _input(background, "Color"))
        _set_input(background, float(cfg.get("hdri_strength", 0.7)), "Strength")
        return world

    if cfg.get("sky"):
        sky = nodes.new("ShaderNodeTexSky")
        sky_ok = False
        for sky_type in ("MULTIPLE_SCATTERING", "NISHITA", "HOSEK_WILKIE"):
            if _set_attr(sky, "sky_type", sky_type):
                sky_ok = True
                break
        if sky_ok:
            _set_attr(sky, "sun_elevation", math.radians(38.0))
            _set_attr(sky, "sun_rotation", math.radians(55.0))
            _set_attr(sky, "sun_intensity", 0.85)
            _set_attr(sky, "air_density", 1.0)
            _set_attr(sky, "dust_density", 0.35)
            _set_attr(sky, "ozone_density", 1.0)
            _set_attr(sky, "altitude", 0.0)
            _link(links, _output(sky, "Color"), _input(background, "Color"))
            _set_input(background, float(cfg.get("world_strength", 0.6)), "Strength")
            return world

    # Procedural horizon -> zenith gradient sky.
    texcoord = nodes.new("ShaderNodeTexCoord")
    separate = nodes.new("ShaderNodeSeparateXYZ")
    _link(links, _output(texcoord, "Generated"), _input(separate, "Vector"))
    remap = nodes.new("ShaderNodeMapRange")
    _set_input(remap, -0.15, "From Min")
    _set_input(remap, 0.85, "From Max")
    _set_input(remap, 0.0, "To Min")
    _set_input(remap, 1.0, "To Max")
    _link(links, _output(separate, "Z"), _input(remap, "Value"))
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = _rgba(cfg["horizon"])
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = _rgba(cfg["zenith"])
    _link(links, _output(remap, "Result"), _input(ramp, "Factor", "Fac"))
    _link(links, _output(ramp, "Color"), _input(background, "Color"))
    _set_input(background, float(cfg.get("world_strength", 0.5)), "Strength")
    return world


def _add_area_light(scene, name, location, target, color, energy, size):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = float(energy)
    data.color = _rgba(color)[:3]
    data.size = float(size)
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = Vector(location)
    direction = Vector(target) - obj.location
    if direction.length > 1e-6:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    return obj


def _add_sun_light(scene, name, location, target, color, energy, angle_deg=4.0):
    data = bpy.data.lights.new(name, type="SUN")
    data.energy = float(energy)
    data.color = _rgba(color)[:3]
    _set_attr(data, "angle", math.radians(angle_deg))
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = Vector(location)
    direction = Vector(target) - obj.location
    if direction.length > 1e-6:
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    return obj


def _build_lights(scene, style, base_target):
    target = Vector(base_target)
    if style == "studio":
        _add_area_light(scene, "Key_Softbox", target + Vector((2.6, -3.2, 2.6)), target,
                        (1.0, 0.94, 0.86), 620.0, 3.0)
        _add_area_light(scene, "Fill_Softbox", target + Vector((-3.3, -1.9, 1.4)), target,
                        (0.72, 0.82, 1.0), 260.0, 3.6)
        _add_area_light(scene, "Rim_Strip", target + Vector((-0.8, 2.35, 2.6)), target,
                        (1.0, 0.86, 0.68), 800.0, 2.0)
        _add_area_light(scene, "Top_Softbox", target + Vector((0.0, -0.4, 3.9)), target,
                        (0.95, 0.97, 1.0), 240.0, 2.6)
    elif style == "rooftop":
        _add_area_light(scene, "Key_Cool", target + Vector((2.8, -3.4, 3.0)), target,
                        (0.60, 0.74, 1.0), 620.0, 2.8)
        _add_area_light(scene, "Rim_Warm", target + Vector((-1.4, 2.1, 2.2)), target,
                        (1.0, 0.55, 0.24), 900.0, 1.8)
        _add_area_light(scene, "Fill_Cool", target + Vector((-3.2, -2.2, 1.3)), target,
                        (0.42, 0.52, 0.92), 230.0, 3.4)
    else:
        _add_sun_light(scene, "Sun_Key", target + Vector((-2.8, -3.6, 5.4)), target,
                       (1.0, 0.92, 0.78), 4.4, 3.5)
        _add_area_light(scene, "Sky_Fill", target + Vector((2.2, -2.6, 2.6)), target,
                        (0.68, 0.80, 1.0), 190.0, 4.0)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _box_mesh(name, size):
    sx, sy, sz = (float(v) for v in size)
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
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], list(_BOX_FACES))
    mesh.update()
    return mesh


def _add_box(collection, name, center, size, material, *, bevel=0.015, rotation=None):
    mesh = _box_mesh(name, size)
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    matrix = Matrix.Identity(4)
    if rotation is not None:
        matrix = rotation.to_4x4()
    matrix.translation = Vector(center)
    obj.matrix_world = matrix
    if bevel and bevel > 0.0:
        modifier = obj.modifiers.new("Bevel", "BEVEL")
        modifier.width = float(min(bevel, min(size) * 0.18))
        modifier.segments = 2
        _set_attr(modifier, "limit_method", "ANGLE")
    return obj


def _truncate_name(text, limit=_MAX_NAME_BYTES):
    """Truncate ``text`` without splitting a UTF-8 character (Blender's 63-byte limit)."""
    out = []
    size = 0
    for char in text:
        width = len(char.encode("utf-8"))
        if size + width > limit:
            break
        out.append(char)
        size += width
    return "".join(out)


def _surface_names(surface_id, used=None):
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(surface_id).strip())
    words = []
    for part in cleaned.split("_"):
        if not part:
            continue
        if part[0].isalpha():
            part = part[0].upper() + part[1:]
        words.append(part)
    base = _truncate_name("Scene_" + "_".join(words) if words else "Scene_Surface")
    candidate = base
    if used is not None:
        index = 2
        while candidate in used:
            suffix = f"_{index}"
            candidate = _truncate_name(base, _MAX_NAME_BYTES - len(suffix.encode("utf-8"))) + suffix
            index += 1
        used.add(candidate)
    return candidate


def _ensure_mesh_material_slots(mesh_data, hero_material):
    """Fill empty material slots with ``hero_material`` without disturbing real slots."""
    slots = mesh_data.materials
    if len(slots) == 0:
        slots.append(hero_material)
        return True
    changed = False
    for index in range(len(slots)):
        if slots[index] is None:
            slots[index] = hero_material
            changed = True
    return changed


def _build_surfaces(scene, surfaces, materials, warnings):
    collection = bpy.data.collections.new("SceneSurfaces")
    scene.collection.children.link(collection)
    used_names = {obj.name for obj in bpy.data.objects}
    kinds_seen = set()
    for surface in surfaces:
        try:
            sid = str(surface["id"])
            kind = str(surface["kind"])
            size = [float(v) for v in surface["size"]]
            center = Vector(tuple(float(v) for v in surface["center"]))
            rotation_rows = [[float(v) for v in row] for row in surface["rotation"]]
        except Exception as exc:
            warnings.append(f"Skipped unreadable scene surface: {exc}")
            continue
        if kind not in materials or len(size) != 3 or len(center) != 3:
            warnings.append(f"Skipped scene surface {sid!r}: unknown kind or size.")
            continue
        name = _surface_names(sid, used_names)
        mesh = _box_mesh(name, size)
        mesh.materials.append(materials[kind])
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        rotation = Matrix(rotation_rows)
        matrix = (_BLENDER_FROM_WORLD @ rotation).to_4x4()
        matrix.translation = _BLENDER_FROM_WORLD @ center
        obj.matrix_world = matrix
        modifier = obj.modifiers.new("Bevel", "BEVEL")
        modifier.width = float(min(0.02, max(0.004, min(size) * 0.05)))
        modifier.segments = 2
        _set_attr(modifier, "limit_method", "ANGLE")
        kinds_seen.add(kind)
    return kinds_seen


def _build_stage_dressing(scene, style, cfg, materials, extra_materials, kinds_seen):
    """Add a styled backdrop floor/wall/props where scene.json did not define them."""
    collection = bpy.data.collections.new("ShowcaseStage")
    scene.collection.children.link(collection)
    floor_mat = materials["floor"]
    wall_mat = materials["wall"]
    step_mat = materials["step"]
    fence_mat = materials["fence"]
    prop_mat = materials["prop"]

    if "floor" not in kinds_seen:
        if style == "studio":
            _add_box(collection, "Stage_Floor", (0.0, 0.0, -0.06), (18.0, 18.0, 0.12), floor_mat)
        elif style == "rooftop":
            _add_box(collection, "Stage_Floor", (0.0, 0.5, -0.08), (10.0, 9.0, 0.16), floor_mat)
        else:
            _add_box(collection, "Stage_Floor", (0.0, 1.0, -0.08), (28.0, 28.0, 0.16), floor_mat)

    if "wall" not in kinds_seen:
        if style == "studio":
            _add_box(collection, "Stage_Backdrop", (0.0, 3.35, 2.7), (13.0, 0.28, 5.4), wall_mat, bevel=0.02)
        elif style == "rooftop":
            _add_box(collection, "Stage_Parapet_Back", (0.0, 3.05, 0.55), (8.4, 0.24, 1.10), wall_mat)
            _add_box(collection, "Stage_Parapet_Left", (-4.1, 0.6, 0.55), (0.24, 5.2, 1.10), wall_mat)
            _add_box(collection, "Stage_Parapet_Right", (4.1, 0.6, 0.55), (0.24, 5.2, 1.10), wall_mat)
        else:
            _add_box(collection, "Stage_StoneWall", (0.0, 4.4, 0.45), (8.5, 0.45, 0.90), wall_mat)

    if style == "rooftop":
        # Dark city skyline silhouettes against the dusk sky.
        skyline_mat = extra_materials["skyline"]
        skyline = [
            (-11.0, 17.0, 2.6, 6.4),
            (-7.2, 20.0, 3.0, 9.4),
            (-3.4, 18.0, 2.2, 5.8),
            (0.6, 21.0, 3.4, 11.0),
            (4.8, 18.5, 2.5, 7.2),
            (8.8, 16.5, 2.8, 5.4),
            (12.5, 20.0, 2.4, 8.2),
        ]
        for index, (x, y, width, height) in enumerate(skyline):
            _add_box(collection, f"Skyline_{index}", (x, y, height * 0.5 - 0.1),
                     (width, width * 0.8, height), skyline_mat, bevel=0.03)
        if "fence" not in kinds_seen:
            _add_box(collection, "Stage_RoofRail_Top", (0.0, 3.05, 1.35), (8.4, 0.07, 0.07), fence_mat, bevel=0.005)
            _add_box(collection, "Stage_RoofRail_Mid", (0.0, 3.05, 1.02), (8.4, 0.05, 0.05), fence_mat, bevel=0.004)
            for i, x in enumerate((-3.8, -1.9, 0.0, 1.9, 3.8)):
                _add_box(collection, f"Stage_RoofPost_{i}", (x, 3.05, 0.90), (0.07, 0.07, 1.0), fence_mat, bevel=0.004)
    elif style == "outdoor":
        skyline_mat = extra_materials["skyline"]
        hills = [
            (-16.0, 22.0, 10.0, 3.4),
            (-5.0, 24.0, 12.0, 4.4),
            (7.5, 23.0, 11.0, 3.8),
            (18.0, 21.0, 9.0, 2.8),
        ]
        for index, (x, y, width, height) in enumerate(hills):
            _add_box(collection, f"Hills_{index}", (x, y, height * 0.5 - 0.15),
                     (width, 4.0, height), skyline_mat, bevel=0.15)
        if "fence" not in kinds_seen:
            _add_box(collection, "Stage_WoodRail_Top", (0.0, 3.6, 1.05), (7.0, 0.09, 0.09), fence_mat)
            _add_box(collection, "Stage_WoodRail_Low", (0.0, 3.6, 0.60), (7.0, 0.07, 0.07), fence_mat)
            for i, x in enumerate((-3.3, -1.65, 0.0, 1.65, 3.3)):
                _add_box(collection, f"Stage_WoodPost_{i}", (x, 3.6, 0.55), (0.10, 0.10, 1.1), fence_mat)

    if "prop" not in kinds_seen:
        if style == "studio":
            _add_box(collection, "Stage_Prop_Block", (2.7, 1.4, 0.28), (0.55, 0.55, 0.56), prop_mat, rotation=Matrix.Rotation(math.radians(18.0), 3, "Z"))
        elif style == "rooftop":
            _add_box(collection, "Stage_AC_Unit", (-2.7, 2.15, 0.36), (1.15, 0.75, 0.72), prop_mat)
        else:
            _add_box(collection, "Stage_Crate", (-2.5, 1.9, 0.34), (0.68, 0.68, 0.68), prop_mat, rotation=Matrix.Rotation(math.radians(-14.0), 3, "Z"))
    if "step" not in kinds_seen and style in ("outdoor", "rooftop"):
        _add_box(collection, "Stage_Step", (2.4, 1.6, 0.16), (1.3, 0.85, 0.32), step_mat)


# ---------------------------------------------------------------------------
# Character import and stylized SOMA capsules
# ---------------------------------------------------------------------------


def _remove_object(obj):
    data = obj.data if hasattr(obj, "data") else None
    try:
        bpy.data.objects.remove(obj, do_unlink=True)
    except Exception:
        return
    if data is not None and getattr(data, "users", 0) == 0:
        try:
            if isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
            elif isinstance(data, bpy.types.Light):
                bpy.data.lights.remove(data)
        except Exception:
            pass


def _import_character(scene, fbx_path, warnings):
    scene.unit_settings.scale_length = 1.0
    before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    except Exception as exc:
        raise RuntimeError(f"Could not import FBX {fbx_path}: {exc}") from exc
    imported = [obj for obj in bpy.data.objects if obj not in before]
    to_remove = [obj for obj in imported if obj.type in {"CAMERA", "LIGHT"}]
    for obj in to_remove:
        if obj in imported:
            imported.remove(obj)
        _remove_object(obj)
    armatures = [obj for obj in imported if obj.type == "ARMATURE"]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    return imported, armatures, meshes


def _capsule_points(head, tail, radius, segments, cap_steps):
    axis = tail - head
    length = axis.length
    if length < 1e-5 or radius <= 0.0:
        return [], []
    unit = axis / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(unit.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    side_a = unit.cross(ref).normalized()
    side_b = unit.cross(side_a).normalized()

    rings = []  # (center_offset_along_unit, ring_radius)
    for k in range(1, cap_steps + 1):
        theta = -0.5 * math.pi + (0.5 * math.pi) * (k / cap_steps)
        rings.append((radius * math.sin(theta), radius * math.cos(theta)))
    rings.append((length, radius))
    for k in range(1, cap_steps):
        theta = (0.5 * math.pi) * (k / cap_steps)
        rings.append((length + radius * math.sin(theta), radius * math.cos(theta)))

    vertices = []
    faces = []
    for offset, ring_radius in rings:
        center = head + unit * offset
        for s in range(segments):
            angle = 2.0 * math.pi * s / segments
            point = center + (side_a * math.cos(angle) + side_b * math.sin(angle)) * ring_radius
            vertices.append(tuple(point))
    for ring_index in range(len(rings) - 1):
        base_a = ring_index * segments
        base_b = (ring_index + 1) * segments
        for s in range(segments):
            nxt = (s + 1) % segments
            faces.append((base_a + s, base_a + nxt, base_b + nxt, base_b + s))
    start_pole = len(vertices)
    vertices.append(tuple(head - unit * radius))
    end_pole = len(vertices)
    vertices.append(tuple(tail + unit * radius))
    first_ring = 0
    last_ring = (len(rings) - 1) * segments
    for s in range(segments):
        nxt = (s + 1) % segments
        faces.append((start_pole, first_ring + nxt, first_ring + s))
        faces.append((end_pole, last_ring + s, last_ring + nxt))
    return vertices, faces


def _bone_radius(name):
    n = name.lower()
    if any(token in n for token in ("thumb", "index", "middle", "ring", "pinky", "meta", "prox", "dist", "tip")):
        return 0.014
    if "head" in n:
        return 0.105
    if "hips" in n or "pelvis" in n:
        return 0.115
    if "spine" in n or "chest" in n or "neck" in n:
        return 0.085
    if "shoulder" in n or "clavicle" in n:
        return 0.06
    if "forearm" in n or "lowerarm" in n or "arm" in n:
        return 0.045
    if "hand" in n or "wrist" in n:
        return 0.036
    if "upleg" in n or "thigh" in n or "leg" in n or "shin" in n or "calf" in n:
        return 0.065
    if "foot" in n or "ankle" in n:
        return 0.045
    if "toe" in n or "ball" in n:
        return 0.03
    return 0.05


def _build_bone_capsules(scene, armature_obj, hero_material):
    """Create one smooth stylized capsule mesh skinned to the armature bones."""
    armature = armature_obj.data
    world_scale = armature_obj.matrix_world.to_scale()
    scale = (abs(world_scale.x) + abs(world_scale.y) + abs(world_scale.z)) / 3.0
    if not math.isfinite(scale) or scale < 1e-6:
        scale = 1.0

    all_vertices = []
    all_faces = []
    group_vertices = {}  # bone name -> [vertex indices]
    for bone in armature.bones:
        if bone.name.lower().endswith("end"):
            continue
        head = bone.head_local.copy()
        tail = bone.tail_local.copy()
        if (tail - head).length < 1e-4:
            child_tails = [child.head_local.copy() for child in bone.children if (child.head_local - head).length > 1e-4]
            if child_tails:
                tail = max(child_tails, key=lambda point: (point - head).length)
            elif bone.parent is not None:
                direction = head - bone.parent.head_local
                tail = head + (direction.normalized() * 0.09 if direction.length > 1e-5 else Vector((0.0, 0.0, 0.09)))
            else:
                tail = head + Vector((0.0, 0.0, 0.09))
        radius = _bone_radius(bone.name) / scale
        segments = 8 if radius * scale < 0.03 else 12
        cap_steps = 2 if radius * scale < 0.03 else 3
        vertices, faces = _capsule_points(head, tail, radius, segments, cap_steps)
        if not vertices:
            continue
        offset = len(all_vertices)
        all_vertices.extend(vertices)
        all_faces.extend(tuple(index + offset for index in face) for face in faces)
        group_vertices.setdefault(bone.name, []).extend(range(offset, offset + len(vertices)))

    if not all_vertices:
        return None

    mesh = bpy.data.meshes.new("SOMA_Body")
    mesh.from_pydata(all_vertices, [], all_faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    mesh.materials.append(hero_material)
    obj = bpy.data.objects.new("SOMA_Body", mesh)
    scene.collection.objects.link(obj)
    for bone_name, indices in group_vertices.items():
        group = obj.vertex_groups.new(name=bone_name)
        group.add(indices, 1.0, "REPLACE")
    obj.parent = armature_obj
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Identity(4)
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature_obj
    return obj


def _prepare_character(scene, fbx_path, style, cfg, hero_material, warnings):
    imported, armatures, meshes = _import_character(scene, fbx_path, warnings)
    armature = None
    if armatures:
        armature = sorted(armatures, key=lambda obj: len(obj.data.bones), reverse=True)[0]
    if not meshes:
        if armature is not None:
            capsule = _build_bone_capsules(scene, armature, hero_material)
            if capsule is not None:
                meshes.append(capsule)
        else:
            warnings.append("The FBX contains no character mesh or armature; rendering the scene only.")
    else:
        for mesh_obj in meshes:
            slots = getattr(mesh_obj.data, "materials", None)
            if slots is not None:
                _ensure_mesh_material_slots(mesh_obj.data, hero_material)
    if not imported and armature is None:
        warnings.append("No character objects were imported from the FBX.")
    return imported, armature, meshes


# ---------------------------------------------------------------------------
# Animation, tracking camera, rendering
# ---------------------------------------------------------------------------


def _action_frame_range(scene, armature):
    ranges = []
    preferred = [armature] if armature is not None else []
    for obj in preferred + [o for o in scene.objects if o is not armature]:
        animation = getattr(obj, "animation_data", None)
        action = getattr(animation, "action", None) if animation is not None else None
        if action is None:
            continue
        try:
            frame_range = action.frame_range
            start, end = float(frame_range[0]), float(frame_range[1])
        except Exception:
            continue
        if math.isfinite(start) and math.isfinite(end) and end >= start:
            ranges.append((start, end))
    if not ranges:
        return 1, 24
    start = min(item[0] for item in ranges)
    end = max(item[1] for item in ranges)
    first = int(round(start))
    last = int(round(end))
    if last < first:
        last = first
    return first, last


def _find_hips_bone(armature):
    if armature is None or armature.pose is None:
        return None
    bones = armature.pose.bones
    for name in ("Hips", "hips", "Hip", "hip", "Pelvis", "pelvis", "Root", "root"):
        if name in bones:
            return name
    for bone in bones:
        lowered = bone.name.lower()
        if "hips" in lowered or "pelvis" in lowered:
            return bone.name
    roots = [bone for bone in bones if bone.parent is None]
    if roots:
        return roots[0].name
    return bones[0].name if len(bones) else None


def _sample_targets(scene, armature, meshes, first_frame, last_frame, warnings):
    hips_name = _find_hips_bone(armature)
    raw = {}
    if armature is not None and hips_name is not None:
        for frame in range(first_frame, last_frame + 1):
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated_armature = armature.evaluated_get(depsgraph)
            pose_bone = evaluated_armature.pose.bones.get(hips_name)
            if pose_bone is None:
                continue
            raw[frame] = evaluated_armature.matrix_world @ pose_bone.head
    if not raw and meshes:
        centers = []
        for mesh_obj in meshes:
            try:
                for corner in mesh_obj.bound_box:
                    centers.append(mesh_obj.matrix_world @ Vector(corner))
            except Exception:
                continue
        if centers:
            center = sum(centers, Vector((0.0, 0.0, 0.0))) / len(centers)
            for frame in range(first_frame, last_frame + 1):
                raw[frame] = center.copy()
    if not raw:
        warnings.append("No animated actor found; using a fixed tracking target.")
        for frame in range(first_frame, last_frame + 1):
            raw[frame] = Vector((0.0, 0.0, 1.0))

    frames = sorted(raw)
    if len(frames) == 1:
        return {frame: raw[frame].copy() for frame in frames}

    # Forward then backward exponential smoothing for a steady tracking move.
    alpha = 0.3
    smoothed = {}
    previous = raw[frames[0]].copy()
    smoothed[frames[0]] = previous.copy()
    for frame in frames[1:]:
        previous = previous.lerp(raw[frame], alpha)
        smoothed[frame] = previous.copy()
    previous = smoothed[frames[-1]].copy()
    for frame in reversed(frames[:-1]):
        previous = previous.lerp(smoothed[frame], alpha)
        smoothed[frame] = previous.copy()
    return smoothed


def _add_tracking_camera(scene, style, cfg, targets, first_frame, last_frame):
    camera_data = bpy.data.cameras.new("ShowcaseCamera")
    camera_data.lens = float(cfg["camera_lens"])
    camera_data.sensor_width = 36.0
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.dof.use_dof = False
    camera = bpy.data.objects.new("ShowcaseCamera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.rotation_mode = "QUATERNION"

    offset = Vector(cfg["camera_offset"])
    orbit = math.radians(float(cfg.get("orbit_deg", 14.0)))
    frame_keys = sorted(targets)
    if not frame_keys:
        frame_keys = [first_frame]
        targets = {first_frame: Vector((0.0, 0.0, 1.0))}
    span = max(1, last_frame - first_frame)
    previous_quat = None
    for frame in range(first_frame, last_frame + 1):
        # Clamp requested frames outside the keyed range to the nearest target.
        nearest = min(frame_keys, key=lambda key: (abs(key - frame), key))
        target = targets[nearest] + Vector((0.0, 0.0, 0.14))
        t = (frame - first_frame) / span
        angle = orbit * (t - 0.5)
        rotation = Matrix.Rotation(angle, 4, "Z")
        current_offset = rotation @ offset
        current_offset.z += 0.10 * math.sin(t * math.pi)
        location = target + current_offset
        direction = target - location
        quaternion = direction.to_track_quat("-Z", "Y")
        if previous_quat is not None and previous_quat.dot(quaternion) < 0.0:
            quaternion.negate()
        previous_quat = quaternion.copy()
        camera.location = location
        camera.rotation_quaternion = quaternion
        camera.keyframe_insert(data_path="location", frame=frame)
        camera.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    # Leave the camera at its first frame pose.
    scene.frame_set(first_frame)
    return camera


def _hero_frames(requested, first_frame, last_frame):
    if requested is not None:
        frames = []
        for value in requested:
            frame = int(value)
            if frame not in frames:
                frames.append(frame)
        if frames:
            return frames
    if last_frame <= first_frame:
        return [first_frame]
    middle = int(round((first_frame + last_frame) / 2.0))
    candidates = [first_frame, middle, last_frame]
    frames = []
    for frame in candidates:
        if frame not in frames:
            frames.append(frame)
    return frames


def _configure_workbench(scene):
    try:
        shading = scene.display.shading
        _set_attr(shading, "light", "STUDIO")
        _set_attr(shading, "color_type", "MATERIAL")
        _set_attr(shading, "show_shadows", True)
        _set_attr(shading, "show_cavity", True)
        _set_attr(shading, "show_object_outline", False)
        _set_attr(scene.display, "render_aa", "8")
    except Exception:
        pass


def _configure_engine(scene, warnings):
    chosen = None
    for candidate in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"):
        try:
            scene.render.engine = candidate
            chosen = candidate
            break
        except Exception:
            continue
    if chosen is None:
        raise RuntimeError("No usable Blender render engine (EEVEE or Workbench) is available.")
    if chosen == "BLENDER_WORKBENCH":
        warnings.append("EEVEE was unavailable; rendered with the Blender Workbench fallback.")
        _configure_workbench(scene)
    else:
        eevee = getattr(scene, "eevee", None)
        if eevee is not None:
            _set_attr(eevee, "taa_render_samples", 24)
            _set_attr(eevee, "use_shadows", True)
            _set_attr(eevee, "use_raytracing", True)
            _set_attr(eevee, "use_fast_gi", True)
    for transform in ("AgX", "Filmic", "Standard"):
        if _set_attr(scene.view_settings, "view_transform", transform):
            break
    for look in ("AgX - Medium High Contrast", "AgX - Base Contrast", "Medium High Contrast", "None"):
        if _set_attr(scene.view_settings, "look", look):
            break
    _set_attr(scene.view_settings, "exposure", 0.15)
    return chosen


def _configure_still_format(scene):
    image_settings = scene.render.image_settings
    if hasattr(image_settings, "media_type"):
        _set_attr(image_settings, "media_type", "IMAGE")
    _set_attr(image_settings, "file_format", "PNG")
    _set_attr(image_settings, "color_mode", "RGB")
    _set_attr(image_settings, "color_depth", "8")
    _set_attr(image_settings, "compression", 15)


def _render_still(scene, output_path, warnings):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        try:
            output_path.unlink()
        except OSError:
            pass
    _configure_still_format(scene)
    scene.render.filepath = str(output_path)
    try:
        bpy.ops.render.render(write_still=True)
    except Exception as first_error:
        if scene.render.engine != "BLENDER_WORKBENCH":
            warnings.append(f"EEVEE render failed ({first_error}); retried with Workbench fallback.")
            scene.render.engine = "BLENDER_WORKBENCH"
            _configure_workbench(scene)
            _configure_still_format(scene)
            scene.render.filepath = str(output_path)
            bpy.ops.render.render(write_still=True)
        else:
            raise
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Blender did not write a hero image to {output_path}.")
    return output_path


def _render_video(scene, output_path, first_frame, last_frame, warnings):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_settings = scene.render.image_settings
    try:
        if hasattr(image_settings, "media_type"):
            _set_attr(image_settings, "media_type", "VIDEO")
        _set_attr(image_settings, "file_format", "FFMPEG")
    except Exception as exc:
        raise RuntimeError(f"Blender video output is not available: {exc}") from exc
    ffmpeg = scene.render.ffmpeg
    for attr, value in (
        ("format", "MPEG4"),
        ("codec", "H264"),
        ("constant_rate_factor", "MEDIUM"),
        ("ffmpeg_preset", "GOOD"),
        ("audio_codec", "NONE"),
    ):
        _set_attr(ffmpeg, attr, value)
    scene.frame_start = first_frame
    scene.frame_end = last_frame
    scene.render.filepath = str(output_path)
    _set_attr(scene.render, "use_file_extension", True)
    try:
        bpy.ops.render.render(animation=True)
    except Exception as first_error:
        if scene.render.engine != "BLENDER_WORKBENCH":
            warnings.append(f"EEVEE video render failed ({first_error}); retried with Workbench fallback.")
            scene.render.engine = "BLENDER_WORKBENCH"
            _configure_workbench(scene)
            try:
                if hasattr(image_settings, "media_type"):
                    _set_attr(image_settings, "media_type", "VIDEO")
                _set_attr(image_settings, "file_format", "FFMPEG")
            except Exception:
                pass
            scene.render.filepath = str(output_path)
            bpy.ops.render.render(animation=True)
        else:
            raise
    if not output_path.is_file() or output_path.stat().st_size == 0:
        # Some Blender versions append the frame range to animation filenames.
        candidates = sorted(output_path.parent.glob(output_path.stem + "*.mp4"))
        if candidates:
            try:
                os.replace(candidates[0], output_path)
            except OSError:
                pass
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Blender did not write a video to {output_path}.")
    _configure_still_format(scene)
    return output_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_job(argv):
    if "--" not in argv:
        raise RuntimeError("Missing '-- <job.json>' argument separator.")
    after = argv[argv.index("--") + 1 :]
    if len(after) != 1:
        raise RuntimeError(f"Expected exactly 1 job JSON path after '--', got {len(after)}.")
    return json.loads(Path(after[0]).read_text(encoding="utf-8"))


def _build_scene_materials(style, cfg, asset_paths, assets_used, warnings):
    texture_scale = 0.5
    materials = {}
    floor_diff = _load_image(asset_paths.get("floor_diff"), "floor_diff", assets_used, warnings)
    floor_rough = _load_image(asset_paths.get("floor_rough"), "floor_rough", assets_used, warnings, non_color=True)
    wall_diff = _load_image(asset_paths.get("wall_diff"), "wall_diff", assets_used, warnings)
    wall_rough = _load_image(asset_paths.get("wall_rough"), "wall_rough", assets_used, warnings, non_color=True)
    step_diff = _load_image(asset_paths.get("step_diff"), "step_diff", assets_used, warnings)
    step_rough = _load_image(asset_paths.get("step_rough"), "step_rough", assets_used, warnings, non_color=True)

    def surface(kind, diffuse=None, rough=None, *, noise_scale=5.0, bump=0.16, metallic=0.0, rim=0.05):
        color, roughness = cfg[kind]
        return _make_pbr_material(
            f"Showcase_{kind.title()}",
            color,
            roughness,
            metallic=metallic,
            noise_scale=noise_scale,
            bump_strength=bump,
            rim_strength=rim,
            coord_name="Object",
            texture_scale=texture_scale,
            diffuse_image=diffuse,
            rough_image=rough,
        )

    materials["floor"] = surface("floor", floor_diff, floor_rough, noise_scale=4.5, bump=0.2, rim=0.04)
    materials["wall"] = surface("wall", wall_diff, wall_rough, noise_scale=5.5, bump=0.16, rim=0.04)
    materials["step"] = surface("step", step_diff, step_rough, noise_scale=6.5, bump=0.18, rim=0.04)
    fence_color, fence_rough = cfg["fence"]
    materials["fence"] = _make_pbr_material(
        "Showcase_Fence", fence_color, fence_rough, metallic=0.72, noise_scale=8.0,
        bump_strength=0.1, rim_strength=0.1, coord_name="Object",
    )
    prop_color, prop_rough = cfg["prop"]
    materials["prop"] = _make_pbr_material(
        "Showcase_Prop", prop_color, prop_rough, metallic=0.05, noise_scale=9.0,
        bump_strength=0.12, rim_strength=0.06, coord_name="Object",
    )
    hero_color, hero_rough = cfg["hero"]
    hero = _make_pbr_material(
        "Showcase_Hero", hero_color, hero_rough, metallic=0.0, noise_scale=16.0,
        bump_strength=0.07, rim_color=_scale_rgb(hero_color, 1.8), rim_strength=0.24,
        coat_weight=0.35, sheen=0.15, coord_name="Generated",
    )
    skyline_color, skyline_rough = cfg["skyline"]
    skyline = _make_pbr_material(
        "Showcase_Skyline", skyline_color, skyline_rough, noise_scale=3.0,
        bump_strength=0.04, rim_strength=0.02, coord_name="Object",
    )
    return materials, hero, {"skyline": skyline}


def main():
    job = _parse_job(sys.argv)
    style = str(job["style"])
    if style not in _STYLES:
        raise RuntimeError(f"Unknown showcase style {style!r}.")
    cfg = dict(_STYLES[style])
    if style == "outdoor":
        cfg["sky"] = True

    fbx_path = Path(job["fbx_path"]).resolve()
    if not fbx_path.is_file():
        raise RuntimeError(f"FBX file not found: {fbx_path}")
    blend_path = Path(job["blend_path"]).resolve()
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    images_dir = Path(job["images_dir"]).resolve()
    images_dir.mkdir(parents=True, exist_ok=True)
    video_path = Path(job["video_path"]).resolve() if job.get("video_path") else None
    result_path = Path(job["result_path"]).resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel_path = Path(job["sentinel_path"]).resolve()
    sentinel_path.parent.mkdir(parents=True, exist_ok=True)

    assets = job.get("assets") or {}
    asset_paths = {str(key): str(value) for key, value in assets.items() if value}
    assets_used = []
    warnings = []

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    resolution = job.get("resolution") or [768, 432]
    width, height = int(resolution[0]), int(resolution[1])
    if width < 16 or height < 16:
        raise RuntimeError(f"Invalid showcase resolution {width}x{height}.")
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.film_transparent = False
    _configure_engine(scene, warnings)

    materials, hero_material, extra_materials = _build_scene_materials(
        style, cfg, asset_paths, assets_used, warnings
    )
    env_image_loaded = False
    env_path = asset_paths.get("env")
    _build_world(scene, cfg, env_path, assets_used, warnings)
    if env_path and "env" in assets_used:
        env_image_loaded = True
    if not env_image_loaded:
        assets_used[:] = [key for key in assets_used if key != "env"]

    surfaces = job.get("surfaces") or []
    kinds_seen = _build_surfaces(scene, surfaces, materials, warnings)
    _build_stage_dressing(scene, style, cfg, materials, extra_materials, kinds_seen)

    _imported, armature, meshes = _prepare_character(scene, fbx_path, style, cfg, hero_material, warnings)
    bpy.context.view_layer.update()

    first_frame, last_frame = _action_frame_range(scene, armature)
    scene.frame_start = first_frame
    scene.frame_end = last_frame

    targets = _sample_targets(scene, armature, meshes, first_frame, last_frame, warnings)
    base_target = targets[min(targets)] + Vector((0.0, 0.0, 0.14))
    _build_lights(scene, style, base_target)
    _add_tracking_camera(scene, style, cfg, targets, first_frame, last_frame)

    _configure_still_format(scene)
    scene.frame_set(first_frame)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), check_existing=False)
    if not blend_path.is_file() or blend_path.stat().st_size == 0:
        raise RuntimeError(f"Blender did not save the showcase .blend file: {blend_path}")

    requested_frames = job.get("frames")
    hero_frames = _hero_frames(requested_frames, first_frame, last_frame)
    rendered_frames = []
    rendered_images = []
    for frame in hero_frames:
        scene.frame_set(frame)
        output_path = images_dir / f"showcase_hero_{frame:04d}.png"
        _render_still(scene, output_path, warnings)
        rendered_frames.append(int(frame))
        rendered_images.append(str(output_path))

    final_video_path = None
    if bool(job.get("render_video")):
        if video_path is None:
            raise RuntimeError("render_video is true but no video_path was given.")
        _render_video(scene, video_path, first_frame, last_frame, warnings)
        final_video_path = str(video_path)

    result = {
        "rendered_frames": rendered_frames,
        "images": rendered_images,
        "video_path": final_video_path,
        "blend_path": str(blend_path),
        "style": style,
        "assets_used": [key for key in assets_used],
        "warnings": warnings,
        "engine": scene.render.engine,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    result_path.write_text(text + "\n", encoding="utf-8")
    sentinel_path.write_text("OK\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CAMERA_FLUX_ERROR: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

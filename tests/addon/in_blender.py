"""Runs inside Blender with the installed add-on: ``blender ... --python in_blender.py -- job.json``."""

import json
import sys
import time
from pathlib import Path

import addon_utils
import bpy
import numpy as np

MODULE = "bl_ext.user_default.camera_flux"
job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
result = Path(job["result"])


def heads(obj, frames):
    """World joint positions (T, B, 3) with bones in name order."""
    out = []
    for frame in range(1, frames + 1):
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        out.append([list(obj.matrix_world @ obj.pose.bones[n].head) for n in sorted(b.name for b in obj.pose.bones)])
    return np.array(out)


def fresh(empty=True):
    bpy.ops.wm.read_factory_settings(use_empty=empty)
    addon_utils.enable(MODULE, default_set=True)
    return bpy.context.window_manager.camera_flux


def the(collection_type):
    found = [o for o in bpy.data.objects if o.type == collection_type]
    assert len(found) == 1, (collection_type, found)
    return found[0]


def fails(operator):
    try:
        return operator() == {"CANCELLED"}
    except RuntimeError:  # an ERROR report becomes this when called from Python
        return True


def datablocks():
    return {n: len(getattr(bpy.data, n)) for n in ("objects", "armatures", "cameras", "actions", "meshes", "materials",
                                                   "images", "movieclips", "collections")}


def refused(operator, *words):
    """The operator fails with a plain message, not a traceback."""
    ui = sys.modules[MODULE + ".ui"]
    ui._messages.clear()
    assert fails(operator)
    assert ui._messages and ui._messages[0][0] == "CANCEL", "a traceback instead of a message"
    for word in words:
        assert word in ui._messages[0][1], ui._messages


def units():
    """Skeleton and camera fit together at every unit scale, from motion.fbx and from motion.bvh."""
    for folder in (result, Path(job["bvh_only"])):
        for scale, system in ((0.01, "METRIC"), (1.0, "METRIC"), (100.0, "METRIC"), (0.01, "IMPERIAL"), (1.0, "NONE")):
            s = fresh()
            unit = bpy.context.scene.unit_settings
            unit.system, unit.scale_length = system, scale
            s.result_folder = str(folder)
            assert bpy.ops.camera_flux.import_result() == {"FINISHED"}
            assert (unit.system, round(unit.scale_length, 4)) == (system, scale)
            motion = sys.modules[MODULE + ".results"].read_motion(folder / "motion.bvh")
            armature = the("ARMATURE")
            for frame in (1, job["frames"]):
                bpy.context.scene.frame_set(frame)
                bpy.context.view_layer.update()
                for name, expected in zip(motion.names, motion.world_pos[frame - 1]):
                    got = np.array(armature.matrix_world @ armature.pose.bones[name].head)
                    assert np.abs(got - expected).max() < 1e-4, (folder.name, scale, system, name, got, expected)
            camera = np.array(the("CAMERA").matrix_world.translation)
            assert np.abs(camera - (0.0, 4.0, 1.0)).max() < 1e-4, camera


def nothing_left():
    s = fresh()
    importer = sys.modules[MODULE + ".importer"]

    # A motion.fbx with NaN, beside a good motion.bvh.
    bpy.ops.import_anim.bvh(filepath=str(result / "motion.bvh"), use_fps_scale=False, update_scene_fps=False)
    action = the("ARMATURE").animation_data.action
    bags = [bag for layer in action.layers for strip in layer.strips for bag in strip.channelbags]
    bags[0].fcurves[0].keyframe_points[2].co.y = float("nan")
    bpy.ops.export_scene.fbx(filepath=job["nan_fbx"], add_leaf_bones=False, bake_anim_simplify_factor=0.0)
    s = fresh()
    s.result_folder, s.video = str(Path(job["nan_fbx"]).parent), job["video"]
    before = datablocks()
    refused(bpy.ops.camera_flux.import_result, "damaged")
    assert datablocks() == before, (before, datablocks())

    # A failure after the fbx is already in the file.
    importer = sys.modules[MODULE + ".importer"]

    def broken(*args):
        raise importer.CameraFluxError("camera broke")

    original, importer.export_fbx._create_camera = importer.export_fbx._create_camera, broken
    s.result_folder, s.cutout = str(result), True
    before = datablocks()
    refused(bpy.ops.camera_flux.import_result, "camera broke")
    importer.export_fbx._create_camera = original
    assert datablocks() == before, (before, datablocks())


def apply_refusals():
    s = fresh()
    bpy.ops.wm.open_mainfile(filepath=job["character"])
    addon_utils.enable(MODULE, default_set=True)
    s = bpy.context.window_manager.camera_flux
    s.result_folder = str(result)
    armature = the("ARMATURE")
    bpy.context.view_layer.objects.active = armature
    bone = armature.pose.bones["Head"]

    def state():
        adt = armature.animation_data
        return (tuple(round(v, 4) for v in bone.rotation_quaternion), len(bpy.data.actions),
                adt and (adt.action and adt.action.name, [t.mute for t in adt.nla_tracks], adt.use_tweak_mode),
                bpy.context.scene.frame_end)

    for name, content in (("latin.json", b'{"Hips": "H\xfcfte"}'), ("deep.json", b"[" * 100_000),
                          ("number.json", b'{"Hips": ' + b"1" * 10_000 + b"}")):
        path = result / name
        path.write_bytes(content)
        s.bone_map = str(path)
        before = state()
        refused(bpy.ops.camera_flux.apply_motion, "bone map")
        assert state() == before
    s.bone_map = ""

    bone.rotation_mode = "QUATERNION"
    bone.rotation_quaternion = (0.9, 0.1, 0.0, 0.0)  # posed by hand, not keyed
    old = bpy.data.actions.new("mine")
    adt = armature.animation_data_create()
    track = adt.nla_tracks.new()
    strip = track.strips.new("strip", 1, bpy.data.actions.new("in the strip"))
    adt.action = old
    adt.action = None
    track.select = strip.select = True
    adt.nla_tracks.active = track
    adt.use_tweak_mode = True
    assert adt.use_tweak_mode, "could not enter tweak mode"
    before = state()
    refused(bpy.ops.camera_flux.apply_motion, "tweak mode")
    assert state() == before, (before, state())

    adt.use_tweak_mode = False
    adt.action = old
    bone.rotation_quaternion = (0.9, 0.1, 0.0, 0.0)
    assert bpy.ops.camera_flux.apply_motion() == {"FINISHED"}
    told = " ".join(text for _, text in sys.modules[MODULE + ".ui"]._messages)
    assert "pose was reset" in told and "'mine'" in told, told
    assert bpy.data.actions["mine"].use_fake_user


def import_result():
    s = fresh()
    s.result_folder, s.video, s.cutout = str(result), job["video"], True
    bpy.context.scene.frame_end = 99
    assert bpy.ops.camera_flux.import_result() == {"FINISHED"}
    scene = bpy.context.scene
    frames = job["frames"]
    assert (scene.frame_start, scene.frame_end, scene.render.fps) == (1, frames, 25)
    assert (scene.render.resolution_x, scene.render.resolution_y) == (160, 120)
    camera, armature = the("CAMERA"), the("ARMATURE")
    assert scene.camera == camera
    collection = bpy.data.collections["camera-flux " + result.name]
    assert set(collection.objects) == set(bpy.data.objects)
    background = camera.data.background_images[0]
    assert background.clip.frame_start == 1 and camera.data.show_background_images
    assert tuple(armature.animation_data.action.frame_range) == (1.0, float(frames))
    np.save(job["out"] + ".npy", heads(armature, frames))

    # Render: the cut-out plane shows the video of the same frame, only where the mask is white.
    armature.hide_render = True
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.device = "CPU"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    for frame in (1, 5, frames):
        scene.frame_set(frame)
        scene.render.filepath = f"{job['out']}_{frame}.png"
        bpy.ops.render.render(write_still=True)

    # Start offset: scene frame 1 shows video frame 3.
    s = fresh()
    s.result_folder, s.video, s.video_start = str(result), job["video"], 0.08
    assert bpy.ops.camera_flux.import_result() == {"FINISHED"}
    assert the("CAMERA").data.background_images[0].clip.frame_start == -1


def user_scene_is_kept():
    s = fresh(empty=False)  # cube, camera, light
    s.result_folder = str(result)
    scene = bpy.context.scene

    def state():
        return (sorted(o.name for o in bpy.data.objects), sorted(c.name for c in bpy.data.collections), scene.frame_start,
                scene.frame_end, scene.render.fps, scene.render.resolution_x, scene.camera.name)

    before = state()
    bpy.ops.ed.undo_push(message="before")
    assert bpy.ops.camera_flux.import_result("EXEC_DEFAULT", True) == {"FINISHED"}
    after = state()
    assert after[2:] == before[2:], (before, after)  # settings untouched, AUTO in a scene that is not empty
    assert set(before[0]) < set(after[0]) and len(after[1]) == len(before[1]) + 1
    bpy.ops.ed.undo()
    scene = bpy.context.scene
    assert state() == before, (before, state())

    # A file that is not a video is refused before anything changes.
    s = bpy.context.window_manager.camera_flux
    s.result_folder, s.video = str(result), str(result / "camera.json")
    count = (len(bpy.data.objects), len(bpy.data.collections))
    assert fails(bpy.ops.camera_flux.import_result)
    assert (len(bpy.data.objects), len(bpy.data.collections)) == count
    s.video = ""

    # A broken motion leaves nothing behind.
    s = bpy.context.window_manager.camera_flux
    s.result_folder = job["broken"]
    count = (len(bpy.data.objects), len(bpy.data.collections))
    assert fails(bpy.ops.camera_flux.import_result)
    assert (len(bpy.data.objects), len(bpy.data.collections)) == count


def make_character():
    """The motion's own skeleton, turned and moved, without animation: any armature with these names will do."""
    fresh()
    bpy.ops.import_anim.bvh(filepath=str(result / "motion.bvh"), use_fps_scale=False, update_scene_fps=False)
    armature = the("ARMATURE")
    armature.animation_data_clear()
    for bone in armature.pose.bones:
        bone.location, bone.rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
    armature.rotation_euler = (0, 0, 0.7)
    armature.location = (1.0, 0.5, 0.0)
    armature.scale = (1.2, 1.2, 1.2)
    bpy.ops.wm.save_as_mainfile(filepath=job["character"])


def apply_to_armature():
    fresh()
    bpy.ops.wm.open_mainfile(filepath=job["character"])
    addon_utils.enable(MODULE, default_set=True)
    s = bpy.context.window_manager.camera_flux
    s.result_folder = str(result)
    armature = the("ARMATURE")
    bpy.context.view_layer.objects.active = armature
    old = bpy.data.actions.new("mine")
    armature.animation_data_create().action = old
    euler = armature.pose.bones["Spine1"]
    euler.rotation_mode = "XYZ"
    rest = [list(b.head_local) for b in armature.data.bones]
    assert bpy.ops.camera_flux.apply_motion() == {"FINISHED"}
    assert armature.animation_data.action != old and bpy.data.actions["mine"].use_fake_user
    assert euler.rotation_mode == "XYZ"
    assert [list(b.head_local) for b in armature.data.bones] == rest
    ours = heads(armature, job["frames"])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=job["reference"])
    reference = heads(the("ARMATURE"), job["frames"])
    difference = np.linalg.norm(ours - reference, axis=-1).max()
    print("APPLY_DIFFERENCE_M", difference)
    assert difference < 0.002, difference

    # Missing bones are named and nothing changes.
    s = fresh()
    s.result_folder = str(result)
    data = bpy.data.armatures.new("a")
    lonely = bpy.data.objects.new("a", data)
    bpy.context.scene.collection.objects.link(lonely)
    bpy.context.view_layer.objects.active = lonely
    bpy.ops.object.mode_set(mode="EDIT")
    bone = data.edit_bones.new("Hips")
    bone.head, bone.tail = (0, 0, 1), (0, 0, 1.2)
    bpy.ops.object.mode_set(mode="OBJECT")
    assert fails(bpy.ops.camera_flux.apply_motion)
    assert lonely.animation_data is None
    ui = sys.modules[MODULE + ".ui"]
    assert "left upper arm" in ui._messages[0][1], ui._messages


def make_from_video():
    s = fresh()
    ui = sys.modules[MODULE + ".ui"]
    preferences = bpy.context.preferences.addons[MODULE].preferences

    def run(name):
        s.source_video = str(Path(job["fake"]) / name)
        assert bpy.ops.camera_flux.make() == {"FINISHED"}
        end = time.monotonic() + 60
        while ui._tick() is not None:  # background mode has no event loop for timers
            assert time.monotonic() < end
            time.sleep(0.05)
        return ui._job

    s.source_video = job["video"]
    assert fails(bpy.ops.camera_flux.make) and "preferences" in ui._messages[0][1]
    preferences.camera_flux_folder = job["fake"]
    assert run("licence.mp4").state == "failed" and "Start camera-flux once" in ui._messages[0][1]
    assert not bpy.data.objects
    assert run("ok.mp4").state == "done", ui._messages
    assert the("ARMATURE") and the("CAMERA").data.background_images[0].clip
    assert s.result_folder == str(Path(job["fake"]) / "output" / "ok")

    # Disabling the add-on stops the child.
    s.source_video = str(Path(job["fake"]) / "slow.mp4")
    bpy.ops.camera_flux.make()
    process = ui._job.process
    addon_utils.disable(MODULE, default_set=True)
    assert process.poll() is not None


{f.__name__: f for f in (import_result, units, nothing_left, apply_refusals, user_scene_is_kept, make_character, apply_to_armature, make_from_video)}[
    job["scenario"]]()
Path(job["out"] + ".ok").write_text("OK")

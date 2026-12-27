"""The installed add-on in Blender, with temporary user folders: the user's own settings are never touched."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_flux.export import find_blender, write_fbx
from camera_flux.retarget import apply_to_character
from camera_flux.types import Camera
from tests.addon import helpers

pytestmark = pytest.mark.blender
SCRIPT = Path(__file__).with_name("in_blender.py")


@pytest.fixture(scope="module")
def blender(addon_zip, tmp_path_factory):
    exe = find_blender()
    if exe is None:
        pytest.skip("Blender 4.5 or newer is not installed")
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(tmp_path_factory.mktemp("blender user")))

    def command(*args):
        proc = subprocess.run([str(exe), *args], env=env, capture_output=True, text=True, errors="replace")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return proc.stdout + proc.stderr

    assert "Success" in command("--command", "extension", "validate", str(addon_zip))
    command("--command", "extension", "install-file", "-r", "user_default", str(addon_zip))

    def run(scenario, folder: Path, **job):
        job.update(scenario=scenario, out=str(folder / scenario))
        path = folder / f"{scenario}.json"
        path.write_text(json.dumps(job), encoding="utf-8")
        log = command("--background", "--factory-startup", "--offline-mode", "--python-exit-code", "1",
                      "--python", str(SCRIPT), "--", str(path))
        assert Path(job["out"] + ".ok").is_file(), log
        return log

    run.exe = exe
    return run


def add_fbx(folder: Path, blender) -> None:
    """A real motion.fbx, as every real result has one."""
    data = json.loads((folder / "camera.json").read_text(encoding="utf-8"))
    camera = Camera(*(np.array(data[k], dtype=np.float64) for k in ("intrinsics", "rotation", "position")))
    write_fbx(helpers.make_motion(), camera, folder / "motion.fbx", blender.exe)


@pytest.fixture
def clip(tmp_path, blender):
    """A result folder and its "original video": every frame has its own grey value."""
    result = helpers.make_result(tmp_path / "clip")
    add_fbx(result, blender)
    video = tmp_path / "video.mp4"
    w, h = helpers.SIZE
    helpers.write_video(video, [np.full((h, w, 3), 30 + 28 * i, np.uint8) for i in range(helpers.FRAMES)], "mp4v")
    return {"result": str(result), "video": str(video), "frames": helpers.FRAMES}


def test_import(blender, clip, tmp_path):
    blender("import_result", tmp_path, **clip)
    for frame in (1, 5, helpers.FRAMES):
        image = cv2.imread(str(tmp_path / f"import_result_{frame}.png"), cv2.IMREAD_UNCHANGED)
        left, right = image[60, 40], image[60, 120]
        assert left[3] >= 250 and right[3] <= 5, (left, right)  # the mask is the alpha
        assert abs(int(left[0]) - (30 + 28 * (frame - 1))) <= 8, (frame, left)  # video frame = Blender frame


def test_import_moving_camera_and_scene(blender, tmp_path):
    result = helpers.make_result(tmp_path / "moving-scene", moving=True, scene=True)
    blender("moving_scene", tmp_path, result=str(result), frames=helpers.FRAMES)


def test_import_scene_unusual_and_long_ids(blender, tmp_path):
    folder = helpers.make_result(tmp_path / "scene-ids")
    scene = helpers.scene_data()
    scene["surfaces"][1]["id"] = "fence 1"
    scene["surfaces"][2]["id"] = "wall:front/1"
    scene["surfaces"][3]["id"] = "x" * 120
    scene["surfaces"][4]["id"] = "x" * 119 + "y"
    extra = dict(scene["surfaces"][4])
    extra["id"] = "ş" * 120
    scene["surfaces"].append(extra)
    (folder / "scene.json").write_text(json.dumps(scene, ensure_ascii=False), encoding="utf-8")
    blender("scene_ids", tmp_path, result=str(folder), frames=helpers.FRAMES)


def test_import_moving_camera_cutout_depth(blender, tmp_path):
    result = helpers.make_result(tmp_path / "moving-cutout", moving=True)
    video = tmp_path / "video.mp4"
    w, h = helpers.SIZE
    helpers.write_video(video, [np.full((h, w, 3), 80, np.uint8)] * helpers.FRAMES, "mp4v")
    blender(
        "moving_cutout",
        tmp_path,
        result=str(result),
        video=str(video),
        frames=helpers.FRAMES,
    )


def test_user_scene_and_undo(blender, clip, tmp_path):
    broken = helpers.make_result(tmp_path / "broken")
    (broken / "motion.fbx").write_bytes(b"not an fbx")
    blender("user_scene_is_kept", tmp_path, broken=str(broken), **clip)


def test_apply_equals_the_command_line(blender, clip, tmp_path):
    character, reference = tmp_path / "character.blend", tmp_path / "reference.fbx"
    blender("make_character", tmp_path, character=str(character), **clip)
    motion = tmp_path / "clip" / "motion.bvh"
    apply_to_character(motion, character, reference, blender.exe, with_mesh=False)
    blender("apply_to_armature", tmp_path, character=str(character), reference=str(reference), **clip)


def test_make_from_video(blender, clip, tmp_path):
    fake = helpers.make_fake_camera_flux(tmp_path / "camera flux")
    for name in ("licence", "ok", "slow"):
        shutil.copy(clip["video"], fake / f"{name}.mp4")
    blender("make_from_video", tmp_path, fake=str(fake), **clip)


def test_every_unit_scale(blender, clip, tmp_path):
    blender("units", tmp_path, bvh_only=str(helpers.make_result(tmp_path / "bvh only")), **clip)


def test_a_failed_import_leaves_nothing(blender, clip, tmp_path):
    nan = helpers.make_result(tmp_path / "nan")
    blender("nothing_left", tmp_path, nan_fbx=str(nan / "motion.fbx"), **clip)


def test_apply_refuses_before_changing(blender, clip, tmp_path):
    character = tmp_path / "character.blend"
    blender("make_character", tmp_path, character=str(character), **clip)
    blender("apply_refusals", tmp_path, character=str(character), **clip)

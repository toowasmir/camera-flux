import json

import pytest

from tests.addon.helpers import make_result


def test_bvh_when_there_is_no_fbx(addon, tmp_path):
    result = addon("results").locate(make_result(tmp_path / "clip"))
    assert result.motion.name == "motion.bvh" and result.mask.name == "mask.mp4"
    assert result.camera["fps"] == 25.0


def test_fbx_and_edited(addon, tmp_path):
    folder = make_result(tmp_path / "clip")
    (folder / "motion.fbx").write_bytes(b"x")
    assert addon("results").locate(folder).motion.name == "motion.fbx"
    (folder / "motion_edited.bvh").write_text("x")
    edited = addon("results").locate(folder, edited=True)
    assert edited.bvh.name == "motion_edited.bvh" and edited.motion == edited.bvh


@pytest.mark.parametrize("folder, message", [("", "Choose a result folder"), ("nowhere", "not found"), (".", "no motion.bvh")])
def test_expected_errors(addon, tmp_path, folder, message):
    results = addon("results")
    with pytest.raises(results.CameraFluxError, match=message):
        results.locate(tmp_path / folder if folder else folder)


def test_damaged_camera_json(addon, tmp_path):
    folder = make_result(tmp_path / "clip")
    (folder / "camera.json").write_text('{"fps": 25}')
    results = addon("results")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.locate(folder)


def test_damaged_motion(addon, tmp_path):
    path = tmp_path / "motion.bvh"
    path.write_text("HIERARCHY\nMOTION\nFrames: many\n")
    results = addon("results")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.read_motion(path)


def _camera(**change):
    data = {"fps": 25, "intrinsics": [[200, 0, 80], [0, 200, 60], [0, 0, 1]], "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "position": [0, 1, -4]}
    return json.dumps(data | change)


@pytest.mark.parametrize("text", [
    _camera(position=[0, float("nan"), 0]), _camera(fps=float("inf")), _camera(position=[1e308, 0, 0]),
    _camera(intrinsics=[[200, 0, 1e9], [0, 200, 60], [0, 0, 1]]), _camera(rotation=[[9, 0, 0], [0, 1, 0], [0, 0, 1]]),
    _camera(fps=10 ** 400), "[" * 100_000, '{"fps": ' + "1" * 10_000 + "}", "[1]",
], ids=["nan", "inf", "far", "huge-picture", "rotation", "huge-int", "deep", "long-int", "list"])
def test_impossible_camera_values(addon, tmp_path, text):
    folder = make_result(tmp_path / "clip")
    (folder / "camera.json").write_text(text)
    results = addon("results")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.locate(folder)


@pytest.mark.parametrize("old, new", [
    ("ROOT Hips", "ROOT Pelvis"), ("JOINT LeftShin", "JOINT Knee"), ("Frame Time: 0.04", "Frame Time: nan"),
    ("Frame Time: 0.04", "Frame Time: inf"), ("\nMOTION", "\n}\n}\nMOTION"), (None, "nan"), (None, "1e30"),
])
def test_unusable_motion(addon, tmp_path, old, new):
    path = make_result(tmp_path / "clip") / "motion.bvh"
    text = path.read_text()
    if old is None:  # the first number of the first frame: the root position
        lines = text.rstrip().split("\n")
        lines[-1] = " ".join([new, *lines[-1].split()[1:]])
        text = "\n".join(lines)
    else:
        assert old in text
        text = text.replace(old, new, 1)
    path.write_text(text)
    results = addon("results")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.read_motion(path)

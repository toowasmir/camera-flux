import json

import pytest

from tests.addon.helpers import make_result, moving_camera_data, scene_data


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


def test_moving_camera_is_read(addon, tmp_path):
    folder = make_result(tmp_path / "clip", moving=True)
    results = addon("results")
    camera = results.locate(folder).camera
    assert camera["moving"] is True
    assert len(camera["rotations"]) == 8 and len(camera["positions"]) == 8
    assert len(camera["rotations"][0]) == 3 and len(camera["positions"][0]) == 3
    assert camera["rotation"] == camera["rotations"][0]
    assert camera["position"] == camera["positions"][0]


def _moving_camera(**change):
    data = moving_camera_data()
    data.update(change)
    return json.dumps(data)


@pytest.mark.parametrize("text", [
    _camera(fps=True),
    _camera(fps="25"),
    _camera(position=[True, 1, -4]),
    _camera(position=["0", 1, -4]),
    _camera(intrinsics=[[True, 0, 80], [0, 200, 60], [0, 0, 1]]),
    _camera(intrinsics=[[200, 0, 80], [0, "200", 60], [0, 0, 1]]),
    _camera(rotation=[[True, 0, 0], [0, 1, 0], [0, 0, 1]]),
    _camera(rotation=[["1", 0, 0], [0, 1, 0], [0, 0, 1]]),
    _moving_camera(moving="false"),
    _moving_camera(moving=1),
    _moving_camera(moving=None),
    _moving_camera(rotations=[[[True, 0, 0], [0, 1, 0], [0, 0, 1]]] * 8),
    _moving_camera(rotations=[[["1", 0, 0], [0, 1, 0], [0, 0, 1]]] * 8),
    _moving_camera(positions=[[0.0, True, -4.0]] * 8),
    _moving_camera(positions=[[0.0, "1", -4.0]] * 8),
], ids=[
    "fps-bool", "fps-string", "position-bool", "position-string", "intrinsics-bool", "intrinsics-string",
    "rotation-bool", "rotation-string", "moving-string", "moving-int", "moving-null",
    "moving-rotation-bool", "moving-rotation-string", "moving-position-bool", "moving-position-string",
])
def test_camera_rejects_booleans_and_numeric_strings(addon, tmp_path, text):
    folder = make_result(tmp_path / "clip")
    (folder / "camera.json").write_text(text)
    results = addon("results")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.locate(folder)


def _drop(key):
    data = moving_camera_data()
    del data[key]
    return json.dumps(data)


@pytest.mark.parametrize("text", [
    _drop("rotations"),
    _drop("positions"),
    _moving_camera(rotations=[]),
    _moving_camera(positions=[[0.0, 1.0, -4.0]]),
    _moving_camera(rotations=[[[1, 0, 0], [0, 1, 0]], [0, 0, 1]]),
    _moving_camera(rotations=[[[1, 0, 0], [0, 1, 0], [0, 0, 2]]] * 8),
    _moving_camera(rotations=[[[float("nan"), 0, 0], [0, 1, 0], [0, 0, 1]]] * 8),
    _moving_camera(positions=[[0.0, float("inf"), -4.0]] * 8),
    _moving_camera(positions=[[1e9, 0.0, 0.0]] * 8),
    _moving_camera(positions=[[0.0, 1.0]] * 8),
    _moving_camera(rotations="nope"),
    _moving_camera(positions="nope"),
], ids=[
    "missing-rotations", "missing-positions", "empty-rotations", "position-count", "matrix-shape",
    "rotation-entry", "rotation-nan", "position-inf", "position-far", "position-shape",
    "rotations-type", "positions-type",
])
def test_damaged_moving_camera(addon, tmp_path, text):
    folder = make_result(tmp_path / "clip")
    (folder / "camera.json").write_text(text)
    results = addon("results")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.locate(folder)


def test_static_camera_without_moving_field_is_unchanged(addon, tmp_path):
    folder = make_result(tmp_path / "clip")
    results = addon("results")
    camera = results.locate(folder).camera
    assert "moving" not in camera
    assert "rotations" not in camera and "positions" not in camera


def test_scene_is_optional_and_loaded_when_present(addon, tmp_path):
    results = addon("results")
    without = results.locate(make_result(tmp_path / "plain"))
    assert without.scene is None

    folder = make_result(tmp_path / "with-scene", scene=True)
    with_scene = results.locate(folder)
    assert with_scene.scene is not None
    assert len(with_scene.scene["surfaces"]) == 5
    assert [s["kind"] for s in with_scene.scene["surfaces"]] == ["floor", "fence", "wall", "step", "prop"]
    assert with_scene.scene["surfaces"][0]["center"] == [0.0, 0.0, 0.0]
    assert with_scene.scene["contacts"][0]["joint"] == "LeftFoot"


def _scene(**change):
    data = scene_data()
    data.update(change)
    return json.dumps(data)


def _scene_surface(index, **change):
    data = scene_data()
    data["surfaces"][index].update(change)
    return json.dumps(data)


def _scene_contact(**change):
    data = scene_data()
    data["contacts"][0].update(change)
    return json.dumps(data)


@pytest.mark.parametrize("text", [
    "{",
    "[" * 100_000,
    "[1]",
    json.dumps({"schema_version": 2, "surfaces": [], "contacts": []}),
    json.dumps({"schema_version": True, "surfaces": [], "contacts": []}),
    json.dumps({"surfaces": [], "contacts": []}),
    _scene(surfaces="nope"),
    _scene(contacts="nope"),
    _scene(surfaces=[1]),
    _scene_surface(0, id=""),
    _scene_surface(0, id="   "),
    _scene_surface(0, id=7),
    _scene_surface(1, id="floor"),  # duplicate id
    _scene_surface(0, kind="ceiling"),
    _scene_surface(0, center=[0, 0]),
    _scene_surface(0, center=[0, float("nan"), 0]),
    _scene_surface(0, center=[1e9, 0, 0]),
    _scene_surface(0, normal=[0, 1]),
    _scene_surface(0, normal=[0, float("inf"), 0]),
    _scene_surface(0, size=[1, 0, 1]),
    _scene_surface(0, size=[1, -2, 1]),
    _scene_surface(0, size=[1, 2]),
    _scene_surface(0, rotation=[[1, 0, 0], [0, 1, 0]]),
    _scene_surface(0, rotation=[[1, 0, 0], [0, 1, 0], [0, 0, float("nan")]]),
    _scene_surface(0, rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 5]]),
    _scene_surface(0, confidence=2.0),
    _scene_surface(0, confidence=True),
    _scene_surface(0, confidence="1.0"),
    _scene_surface(0, center=[True, 0, 0]),
    _scene_surface(0, center=["0", 0, 0]),
    _scene_surface(0, normal=[0, 2, 0]),
    _scene_surface(0, normal=[0, 0, 0]),
    _scene_surface(0, size=[True, 1, 1]),
    _scene_surface(0, size=["1", 1, 1]),
    _scene_surface(0, rotation=[[0.9, 0, 0], [0, 1, 0], [0, 0, 1]]),
    _scene_surface(0, rotation=[[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    _scene_surface(0, id="bad\x00id"),
    _scene_surface(0, id="bad\nid"),
    _scene_surface(0, id=" floor"),
    _scene_surface(0, id="floor "),
    _scene_surface(0, id="a" * 121),
    _scene(conventions="nope"),
    _scene(conventions={f"k{i}": i for i in range(33)}),
    _scene_contact(joint="", ),
    _scene_contact(joint="Hips"),
    _scene_contact(joint="LeftElbow"),
    _scene_contact(surface_id="ghost"),
    _scene_contact(surface_id=" floor"),
    _scene_contact(start=4, end=4),
    _scene_contact(start=4.5, end=8),
    _scene_contact(start=0, end=4.5),
    _scene_contact(start=-1.0, end=4),
    _scene_contact(start="0", end=4),
    _scene_contact(start=True),
    _scene_contact(point=[0, 0]),
    _scene_contact(point=[0, True, 0]),
    _scene_contact(point=[0, "0", 0]),
    _scene_contact(normal=[0, float("nan"), 0]),
    _scene_contact(normal=[0, 2, 0]),
    _scene_contact(source="robot"),
], ids=[
    "truncated", "deep", "list-root", "schema-2", "schema-bool", "schema-missing", "surfaces-type",
    "contacts-type", "surface-type", "empty-id", "space-id", "id-type", "duplicate-id", "bad-kind",
    "center-shape", "center-nan", "center-far", "normal-shape", "normal-inf", "size-zero", "size-negative",
    "size-shape", "rotation-shape", "rotation-nan", "rotation-entry", "confidence", "confidence-bool",
    "confidence-string", "center-bool", "center-string", "normal-not-unit", "normal-zero",
    "size-bool", "size-string", "rotation-not-orthonormal", "rotation-reflected", "id-null",
    "id-newline", "id-leading-space", "id-trailing-space", "id-too-long", "conventions-type",
    "conventions-size", "contact-joint", "contact-joint-hips", "contact-joint-elbow",
    "contact-surface", "contact-surface-space", "contact-span", "contact-fractional-start",
    "contact-fractional-end", "contact-negative-float", "contact-string", "contact-bool",
    "contact-point", "contact-point-bool", "contact-point-string", "contact-normal",
    "contact-normal-not-unit", "contact-source",
])
def test_damaged_scene_rejected(addon, tmp_path, text):
    folder = make_result(tmp_path / "clip")
    (folder / "scene.json").write_text(text)
    results = addon("results")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.locate(folder)
    path = tmp_path / "scene.json"
    path.write_text(text)
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.read_scene(path)


def test_scene_accepts_printable_ids_long_ids_and_conventions(addon, tmp_path):
    results = addon("results")
    data = scene_data()
    long_id = "a" * 120
    data["surfaces"][1]["id"] = "fence 1"
    data["surfaces"][2]["id"] = "wall:front/1"
    data["surfaces"][3]["id"] = long_id
    data["contacts"][0]["surface_id"] = "fence 1"
    conventions = {"units": "metres", "up": [0, 1, 0], "handedness": "right-handed"}
    data["conventions"] = conventions
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    parsed = results.read_scene(path)
    assert [s["id"] for s in parsed["surfaces"]] == [
        "floor", "fence 1", "wall:front/1", long_id, "prop_1",
    ]
    assert parsed["contacts"][0]["surface_id"] == "fence 1"
    assert parsed["conventions"] == conventions


def test_scene_accepts_utf8_bom(addon, tmp_path):
    results = addon("results")
    folder = make_result(tmp_path / "clip", scene=True)
    path = folder / "scene.json"
    data = scene_data()
    data["surfaces"][1]["id"] = "duvar_ş"
    text = json.dumps(data, ensure_ascii=False, indent=2)
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))

    located = results.locate(folder)
    assert located.scene is not None
    assert located.scene["surfaces"][1]["id"] == "duvar_ş"
    assert located.scene["conventions"]["units"] == "metres"
    direct = results.read_scene(path)
    assert direct["schema_version"] == 1


def test_scene_accepts_whole_float_contact_frames(addon, tmp_path):
    results = addon("results")
    data = scene_data()
    data["contacts"][0]["start"] = 0.0
    data["contacts"][0]["end"] = 4.0
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    parsed = results.read_scene(path)
    contact = parsed["contacts"][0]
    assert contact["start"] == 0 and isinstance(contact["start"], int)
    assert contact["end"] == 4 and isinstance(contact["end"], int)


def test_scene_rejects_out_of_range_integral_contact_frame(addon, tmp_path):
    results = addon("results")
    data = scene_data()
    data["contacts"][0]["end"] = 10_000_001.0
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.read_scene(path)


def test_scene_rejects_oversized_lists(addon, tmp_path):
    import copy

    results = addon("results")
    scene = scene_data()
    too_many_surfaces = copy.deepcopy(scene)
    template = scene["surfaces"][0]
    too_many_surfaces["surfaces"] = [dict(template, id=f"floor_{i}") for i in range(257)]
    too_many_surfaces["contacts"] = []
    path = tmp_path / "surfaces.json"
    path.write_text(json.dumps(too_many_surfaces), encoding="utf-8")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.read_scene(path)

    too_many_contacts = copy.deepcopy(scene)
    too_many_contacts["contacts"] = [dict(scene["contacts"][0]) for _ in range(4097)]
    path = tmp_path / "contacts.json"
    path.write_text(json.dumps(too_many_contacts), encoding="utf-8")
    with pytest.raises(results.CameraFluxError, match="damaged"):
        results.read_scene(path)

    # Exactly at the caps is still accepted.
    at_caps = copy.deepcopy(scene)
    at_caps["surfaces"] = [dict(template, id=f"floor_{i}") for i in range(256)]
    at_caps["contacts"] = []
    path = tmp_path / "caps.json"
    path.write_text(json.dumps(at_caps), encoding="utf-8")
    assert len(results.read_scene(path)["surfaces"]) == 256

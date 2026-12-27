"""Strict scene.json serialization tests."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from camera_flux.scene import (
    read_scene_json,
    scene_from_dict,
    scene_to_dict,
    write_scene_json,
)
from camera_flux.types import CameraFluxError, Scene, SceneContact, Surface


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def sample_scene() -> Scene:
    surfaces = [
        Surface("floor", "floor", np.array([0.0, -0.025, 0.0]), np.array([0.0, 1.0, 0.0]),
                np.array([6.0, 0.05, 5.0]), np.eye(3), 1.0),
        Surface("step_1", "step", np.array([0.5, 0.4, -0.2]), np.array([0.0, 1.0, 0.0]),
                np.array([1.2, 0.8, 1.1]), np.eye(3), 0.9),
        Surface("wall_1", "wall", np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]),
                np.array([2.0, 2.0, 0.12]), rotation_y(math.pi / 2), 0.85),
        Surface("fence_1", "fence", np.array([0.0, 0.54, 0.0]), np.array([0.0, 1.0, 0.0]),
                np.array([1.8, 1.08, 0.12]), np.eye(3), 0.85),
        Surface("prop_1", "prop", np.array([-0.5, 0.45, 0.3]), np.array([0.0, 1.0, 0.0]),
                np.array([0.6, 0.9, 0.6]), rotation_y(0.4), 0.8),
    ]
    contacts = [
        SceneContact("RightFoot", 0, 12, "floor", np.array([-0.1, 0.0, 0.0]),
                     np.array([0.0, 1.0, 0.0]), "auto"),
        SceneContact("LeftFoot", 10, 30, "step_1", np.array([0.5, 0.8, -0.2]),
                     np.array([0.0, 1.0, 0.0]), "auto"),
        SceneContact("RightHand", 20, 35, "fence_1", np.array([0.0, 1.08, 0.0]),
                     np.array([0.0, 1.0, 0.0]), "ai"),
        SceneContact("LeftHand", 15, 22, "wall_1", np.array([1.0, 1.4, 0.1]),
                     np.array([1.0, 0.0, 0.0]), "manual"),
        SceneContact("RightHand", 40, 55, "prop_1", np.array([-0.5, 0.9, 0.3]),
                     np.array([0.0, 1.0, 0.0]), "auto"),
    ]
    return Scene(surfaces, contacts)


def assert_scenes_equal(a: Scene, b: Scene) -> None:
    assert [s.id for s in a.surfaces] == [s.id for s in b.surfaces]
    for left, right in zip(a.surfaces, b.surfaces):
        assert left.kind == right.kind
        assert left.center == pytest.approx(right.center)
        assert left.normal == pytest.approx(right.normal)
        assert left.size == pytest.approx(right.size)
        assert left.rotation == pytest.approx(right.rotation)
        assert left.confidence == pytest.approx(right.confidence)
    assert len(a.contacts) == len(b.contacts)
    for left, right in zip(a.contacts, b.contacts):
        assert (left.joint, left.start, left.end, left.surface_id, left.source) == (
            right.joint, right.start, right.end, right.surface_id, right.source)
        assert left.point == pytest.approx(right.point)
        assert left.normal == pytest.approx(right.normal)


def test_scene_to_dict_shape():
    data = scene_to_dict(sample_scene())
    assert data["schema_version"] == 1
    assert isinstance(data["conventions"], dict) and data["conventions"]
    assert len(data["surfaces"]) == 5 and len(data["contacts"]) == 5
    assert set(data["surfaces"][0]) == {"id", "kind", "center", "normal", "size", "rotation", "confidence"}
    assert set(data["contacts"][0]) == {"joint", "start", "end", "surface_id", "point", "normal", "source"}
    json.dumps(data, allow_nan=False)


def test_roundtrip_json_with_unicode_windows_path(tmp_path):
    scene = sample_scene()
    path = tmp_path / "sahne_ü_ç_ğ_scene.json"
    write_scene_json(scene, path)
    assert path.is_file()
    # No temp files left behind.
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    loaded = read_scene_json(path)
    assert_scenes_equal(scene, loaded)
    # Overwriting an existing file is atomic and keeps it readable.
    write_scene_json(scene, path)
    assert_scenes_equal(scene, read_scene_json(path))


def test_scene_from_dict_roundtrip():
    scene = sample_scene()
    data = scene_to_dict(scene)
    assert_scenes_equal(scene, scene_from_dict(copy.deepcopy(data)))


def _valid_data() -> dict:
    return scene_to_dict(sample_scene())


def test_read_scene_json_rejects_missing_and_corrupt_files(tmp_path):
    missing = tmp_path / "missing_scene.json"
    with pytest.raises(CameraFluxError):
        read_scene_json(missing)

    folder = tmp_path / "scene_folder.json"
    folder.mkdir()
    with pytest.raises(CameraFluxError):
        read_scene_json(folder)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(CameraFluxError):
        read_scene_json(bad_json)

    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(CameraFluxError):
        read_scene_json(binary)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(schema_version=2),
        lambda d: d.update(schema_version="1"),
        lambda d: d.update(schema_version=True),
        lambda d: d.pop("surfaces"),
        lambda d: d.update(surfaces={}),
        lambda d: d.update(contacts={}),
        lambda d: d["surfaces"][0].update(kind="ramp"),
        lambda d: d["surfaces"][1].update(id="floor"),  # duplicate id
        lambda d: d["surfaces"][0].update(id="bad\nid"),
        lambda d: d["surfaces"][0].update(id=""),
        lambda d: d["surfaces"][0].update(center=[float("nan"), 0.0, 0.0]),
        lambda d: d["surfaces"][0].update(center=[float("inf"), 0.0, 0.0]),
        lambda d: d["surfaces"][0].update(center=[0.0, 0.0]),
        lambda d: d["surfaces"][0].update(normal=[0.0, 2.0, 0.0]),
        lambda d: d["surfaces"][0].update(size=[4.0, 0.0, 4.0]),
        lambda d: d["surfaces"][0].update(size=[4.0, -0.05, 4.0]),
        lambda d: d["surfaces"][0].update(rotation=[[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        lambda d: d["surfaces"][0].update(rotation=[[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        lambda d: d["surfaces"][0].update(confidence=1.5),
        lambda d: d["contacts"][0].update(surface_id="ghost"),
        lambda d: d["contacts"][0].update(joint="Tail"),
        lambda d: d["contacts"][0].update(source="guess"),
        lambda d: d["contacts"][0].update(start=20, end=10),
        lambda d: d["contacts"][0].update(start=-1),
        lambda d: d["contacts"][0].update(start=True),
        lambda d: d["contacts"][0].update(end=12.5),
        lambda d: d["contacts"][0].update(point=[0.0, float("nan"), 0.0]),
        lambda d: d["contacts"][0].update(normal=[0.0, 0.5, 0.0]),
        lambda d: d["contacts"][0].update(joint="bad\x00joint"),
        lambda d: d["surfaces"][0].update(extra=1),
        lambda d: d["contacts"][0].pop("source"),
    ],
)
def test_scene_from_dict_rejects_damaged_data(mutate):
    data = _valid_data()
    mutate(data)
    with pytest.raises(CameraFluxError) as caught:
        scene_from_dict(data)
    assert str(caught.value).strip()


def test_scene_from_dict_rejects_nan_and_oversized_lists():
    # json.loads accepts NaN by default; scene_from_dict must still reject it.
    data = json.loads(json.dumps(_valid_data()).replace("0.0", "NaN", 1))
    with pytest.raises(CameraFluxError):
        scene_from_dict(data)

    big = _valid_data()
    big["surfaces"] = [copy.deepcopy(big["surfaces"][0]) for _ in range(300)]
    with pytest.raises(CameraFluxError):
        scene_from_dict(big)

    big_contacts = _valid_data()
    big_contacts["contacts"] = [copy.deepcopy(big_contacts["contacts"][0]) for _ in range(3000)]
    with pytest.raises(CameraFluxError):
        scene_from_dict(big_contacts)


def test_read_scene_json_rejects_raw_nan_and_unknown_schema(tmp_path):
    path = tmp_path / "scene.json"
    text = json.dumps(_valid_data())
    path.write_text(text.replace('"confidence": 1.0', '"confidence": NaN', 1), encoding="utf-8")
    with pytest.raises(CameraFluxError):
        read_scene_json(path)

    data = _valid_data()
    data["schema_version"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CameraFluxError):
        read_scene_json(path)


def test_scene_from_dict_rejects_huge_integers():
    data = _valid_data()
    data["surfaces"][0]["center"][0] = 10 ** 400
    with pytest.raises(CameraFluxError):
        scene_from_dict(data)

    data = _valid_data()
    data["contacts"][0]["start"] = 10 ** 400
    with pytest.raises(CameraFluxError):
        scene_from_dict(data)


def test_read_scene_json_rejects_huge_integer_literal(tmp_path):
    path = tmp_path / "huge_int.json"
    raw = (
        '{"schema_version":1,"conventions":{},"surfaces":[{"id":"floor","kind":"floor",'
        '"center":[' + "9" * 5000 + ',0,0],"normal":[0,1,0],"size":[4,0.05,4],'
        '"rotation":[[1,0,0],[0,1,0],[0,0,1]],"confidence":1}],"contacts":[]}'
    )
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(CameraFluxError):
        read_scene_json(path)


def test_write_scene_json_rejects_invalid_ids_without_writing(tmp_path):
    floor = Surface("floor", "floor", np.array([0.0, -0.025, 0.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([4.0, 0.05, 4.0]), np.eye(3))
    for bad_id in ("bad\nid", "\ud800"):
        bad = Surface(bad_id, "prop", np.array([0.0, 0.5, 0.0]), np.array([0.0, 1.0, 0.0]),
                      np.array([0.4, 0.5, 0.4]), np.eye(3))
        scene = Scene([floor, bad], [])
        path = tmp_path / f"invalid_{len(bad_id)}.json"
        with pytest.raises(CameraFluxError):
            write_scene_json(scene, path)
        assert not path.exists()
        # No temp files left behind either.
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith("invalid_")] == []

"""Projects: saving, choosing, making a part again, edits, export. No GPU, no Blender."""

import io
import json
import os
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import camera_flux.export
import camera_flux.fill as fill
import camera_flux.likeness as likeness
import camera_flux.project as project_module
from camera_flux.edit import InPlace, Loop, Mirror, Speed, Trim
from camera_flux.fill import Contact, make_versions
from camera_flux.project import (Project, choose, create, export, likeness_detail, main, redo, set_edits, summarize,
                                 undo_edits)
from camera_flux.types import (ActorTrack, Camera, CameraFluxError, Clip, Evidence, Motion, PoseResult,
                               Scene, SceneContact, Surface, default_intrinsics)
from tests.fill.test_fill import NAMES, PARENTS, REST

FPS, FRAMES = 30.0, 120
TOES = [("LeftToeBase", 9, [.1, 0, .1]), ("LeftToeEnd", 13, [.1, 0, .18]),
        ("RightToeBase", 12, [-.1, 0, .1]), ("RightToeEnd", 15, [-.1, 0, .18]), ("RightHandIndex1", 6, [-.7, 1.4, 0])]


def pose_result() -> PoseResult:
    names = NAMES + [t[0] for t in TOES]
    parents = PARENTS + [t[1] for t in TOES]
    rest = np.vstack([REST, [t[2] for t in TOES]])
    root = np.tile(rest[0], (FRAMES, 1))
    root[30:60, 1] += 0.3  # floating: the legs were not seen there
    motion = Motion(FPS, np.array(names), np.array(parents), rest, np.tile(np.eye(3), (len(names), 1, 1)),
                    np.tile(np.eye(3), (FRAMES, len(names), 1, 1)), root)
    conf = np.ones((FRAMES, len(names)))
    conf[30:60] = 0.1
    keypoints = np.ones((FRAMES, len(names), 3))
    evidence = Evidence(keypoints, np.tile(np.eye(3), (FRAMES, 1, 1)), np.zeros((FRAMES, 3)))
    track = ActorTrack(np.tile([1.0, 2.0, 30.0, 40.0], (FRAMES, 1)), np.ones(FRAMES, bool))
    camera = Camera(default_intrinsics(640, 360), np.diag([1.0, -1.0, -1.0]), np.array([0.0, 1.0, 4.0]))
    return PoseResult(motion, track, camera, conf, evidence)


class Fake:
    """Variant k stands at 1 + 0.1 k metres; every call shifts x by the seed."""

    seeds: list = []

    def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants):
        Fake.seeds.append(seed)
        new_root = np.repeat(root[None], variants, 0).copy()
        for k in range(variants):
            new_root[k, :, 1] = 1.0 + 0.1 * k
        new_root[:, :, 0] = 0.01 * (seed % 50)
        return np.repeat(rotations[None], variants, 0).copy(), new_root

    def close(self):
        pass


@pytest.fixture(autouse=True)
def model(monkeypatch):
    Fake.seeds = []
    monkeypatch.setattr(fill._model, "load", lambda weights_dir: Fake())
    monkeypatch.setattr(camera_flux.export, "find_blender", lambda explicit=None: None)
    monkeypatch.setattr(camera_flux.export, "write_fbx",
                        lambda motion, camera, path, blender: Path(path).write_text(f"fbx {len(motion.rotations)}"))


def make(folder: Path, **extra) -> Project:
    pose = pose_result()
    clip = Clip(folder / "work.avi", 640, 360, FPS, FRAMES, folder / "somewhere" / "my video.mp4", 1280, 720)
    layers = make_versions(pose.motion, pose.confidence, folder)
    return create(folder, clip, pose, layers=layers, start=2.5, **extra)


@pytest.fixture
def saved(tmp_path):
    project = make(tmp_path, summary="jumps", notes=["a note"], edits=[Speed(2.0, 10, 20), Mirror()],
                   contacts=[Contact("LeftHand", 3, 9, np.array([0.1, 1.0, 0.2])), Contact("RightFoot", 0, 5, None)])
    project.scores = {"quality": 88.5}
    project.save()
    return project


def same(a: Project, b: Project):
    for name in ("name", "width", "height", "fps", "frame_count", "start", "duration", "edits", "undo_stack",
                 "summary", "notes", "scores", "next_seed"):
        assert getattr(a, name) == getattr(b, name), name
    for part in ("motion", "track", "camera", "evidence"):
        x, y = (getattr(p.pose, part) for p in (a, b))
        for key, value in vars(x).items():
            np.testing.assert_array_equal(value, getattr(y, key), err_msg=f"{part}.{key}")
    np.testing.assert_array_equal(a.pose.confidence, b.pose.confidence)
    assert [(s.start, s.end, s.chosen) for s in a.layers] == [(s.start, s.end, s.chosen) for s in b.layers]
    for x, y in zip(a.layers, b.layers):
        assert [(v.kind, v.seed, v.score) for v in x.versions] == [(v.kind, v.seed, v.score) for v in y.versions]
        for v, w in zip(x.versions, y.versions):
            np.testing.assert_array_equal(v.rotations, w.rotations)
            np.testing.assert_array_equal(v.root_positions, w.root_positions)
    assert [(c.joint, c.start, c.end) for c in a.contacts] == [(c.joint, c.start, c.end) for c in b.contacts]


def test_save_and_load(saved, tmp_path):
    loaded = Project.load(tmp_path)
    same(saved, loaded)
    assert loaded.name == "my video.mp4" and loaded.duration == 4.0 and loaded.start == 2.5
    np.testing.assert_array_equal(loaded.contacts[0].position, [0.1, 1.0, 0.2])
    assert loaded.contacts[1].position is None
    loaded.pose.confidence = loaded.pose.evidence = None
    loaded.layers, loaded.edits, loaded.contacts = [], [], []
    loaded.save()
    again = Project.load(tmp_path)
    assert again.pose.confidence is None and again.pose.evidence is None and again.layers == []
    assert len(list((tmp_path / ".project").glob("*.npz"))) == 1


def test_a_moved_folder_still_loads_and_holds_no_path(saved, tmp_path):
    text = (tmp_path / ".project" / "project.json").read_text(encoding="utf-8")
    with zipfile.ZipFile(next((tmp_path / ".project").glob("*.npz"))) as archive:
        numbers = b"".join(archive.read(n) for n in archive.namelist())
    for part in ("somewhere", "work.avi", tmp_path.name):
        assert part not in text and part.encode() not in numbers and part.encode("utf-32-le") not in numbers
    shutil.copytree(tmp_path / ".project", tmp_path / "moved" / ".project")
    same(saved, Project.load(tmp_path / "moved"))


def _moving_camera(frames: int = FRAMES) -> tuple[np.ndarray, np.ndarray]:
    angle = np.linspace(0.0, 0.5, frames)
    c, s = np.cos(angle), np.sin(angle)
    rotations = np.zeros((frames, 3, 3), dtype=np.float64)
    rotations[:, 0, 0] = c
    rotations[:, 0, 2] = s
    rotations[:, 1, 1] = 1.0
    rotations[:, 2, 0] = -s
    rotations[:, 2, 2] = c
    positions = np.stack([0.1 * np.sin(angle), np.full(frames, 1.2), 3.0 + 0.4 * angle], axis=-1)
    return rotations, positions


def _scene() -> Scene:
    floor = Surface("floor", "floor", np.array([0.0, -0.025, 0.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([4.0, 0.05, 4.0]), np.eye(3), 1.0)
    fence = Surface("fence_1", "fence", np.array([0.0, 0.55, 1.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([1.8, 1.1, 0.12]), np.eye(3), 0.85)
    contact = SceneContact("RightHand", 10, 20, "fence_1", np.array([0.0, 1.1, 1.0]),
                           np.array([0.0, 1.0, 0.0]), "auto")
    return Scene([floor, fence], [contact])


def _moving_pose() -> PoseResult:
    pose = pose_result()
    rotations, positions = _moving_camera()
    camera = Camera(pose.camera.intrinsics, rotations[0], positions[0], rotations=rotations, positions=positions)
    return PoseResult(pose.motion, pose.track, camera, pose.confidence, pose.evidence)


def test_moving_camera_is_saved_and_loaded(tmp_path):
    pose = _moving_pose()
    rotations, positions = _moving_camera()
    clip = Clip(tmp_path / "work.avi", 640, 360, FPS, FRAMES, tmp_path / "v.mp4", 640, 360)
    project = create(tmp_path, clip, pose)
    assert project.pose.camera.is_moving
    project.save()
    loaded = Project.load(tmp_path)
    assert loaded.pose.camera.is_moving
    np.testing.assert_allclose(loaded.pose.camera.rotations, rotations)
    np.testing.assert_allclose(loaded.pose.camera.positions, positions)
    np.testing.assert_allclose(loaded.pose.camera.rotation, rotations[0])
    np.testing.assert_allclose(loaded.pose.camera.position, positions[0])
    assert loaded.scene is None
    assert "scene" not in json.loads(settings(tmp_path).read_text(encoding="utf-8"))


def test_scene_is_saved_and_loaded(tmp_path):
    scene = _scene()
    project = make(tmp_path, scene=scene)
    project.save()
    loaded = Project.load(tmp_path)
    assert loaded.scene is not None
    assert [s.id for s in loaded.scene.surfaces] == ["floor", "fence_1"]
    fence = loaded.scene.surface("fence_1")
    np.testing.assert_allclose(fence.center, scene.surface("fence_1").center)
    np.testing.assert_allclose(fence.size, scene.surface("fence_1").size)
    assert [(c.joint, c.start, c.end, c.surface_id, c.source) for c in loaded.scene.contacts] == [
        ("RightHand", 10, 20, "fence_1", "auto")]
    np.testing.assert_allclose(loaded.scene.contacts[0].point, [0.0, 1.1, 1.0])
    assert "scene" in json.loads(settings(tmp_path).read_text(encoding="utf-8"))


def test_format_1_project_without_scene_or_moving_camera_still_loads(saved, tmp_path):
    data = json.loads(settings(tmp_path).read_text(encoding="utf-8"))
    assert "scene" not in data
    with zipfile.ZipFile(next((tmp_path / ".project").glob("*.npz"))) as archive:
        names = archive.namelist()
    assert "camera.rotations.npy" not in names and "camera.positions.npy" not in names
    loaded = Project.load(tmp_path)
    assert loaded.scene is None and not loaded.pose.camera.is_moving
    same(saved, loaded)


def test_rescore_uses_the_project_scene(monkeypatch, tmp_path):
    calls = []
    real = project_module.quality.measure

    def spy(motion, *args, **kwargs):
        calls.append(kwargs.get("scene"))
        return real(motion, *args, **kwargs)

    monkeypatch.setattr(project_module.quality, "measure", spy)
    scene = _scene()
    project = make(tmp_path, scene=scene)
    assert calls and calls[-1] is scene
    choose(project, 0, 0)
    assert calls[-1] is scene


def test_export_writes_scene_json_and_preview_scene(tmp_path):
    project = make(tmp_path, scene=_scene())
    with_preview(tmp_path)
    written = export(project, None)
    scene_path = tmp_path / "scene.json"
    assert scene_path in written and scene_path.is_file()
    written_scene = json.loads(scene_path.read_text(encoding="utf-8"))
    assert [s["id"] for s in written_scene["surfaces"]] == ["floor", "fence_1"]
    preview = json.loads((tmp_path / ".preview" / "preview.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in preview["scene"]] == ["floor", "fence_1"]
    assert set(preview["scene"][0]) == {"id", "kind", "center", "size", "rotation"}
    # A stale scene.json is written again; a matching one is left untouched.
    scene_path.write_text("{}", encoding="utf-8")
    assert scene_path in export(project, None)
    assert scene_path not in export(project, None)


@pytest.mark.parametrize("edit", [Trim(0, 60), Speed(2.0)])
def test_export_edited_moving_camera_uses_a_static_camera(tmp_path, monkeypatch, edit):
    pose = _moving_pose()
    clip = Clip(tmp_path / "work.avi", 640, 360, FPS, FRAMES, tmp_path / "v.mp4", 640, 360)
    project = create(tmp_path, clip, pose, edits=[edit])
    assert len(project.edited().rotations) != FRAMES
    seen = []

    def fake_write_fbx(motion, camera, path, blender):
        seen.append((motion, camera))
        Path(path).write_bytes(b"fbx")

    monkeypatch.setattr(camera_flux.export, "write_fbx", fake_write_fbx)
    export(project, Path("blender"))
    by_frames = {len(motion.rotations): (motion, camera) for motion, camera in seen}
    assert by_frames[FRAMES][1].is_moving
    edited_motion, edited_camera = next((m, c) for n, (m, c) in by_frames.items() if n != FRAMES)
    assert not edited_camera.is_moving
    assert edited_camera.rotations is None and edited_camera.positions is None
    np.testing.assert_allclose(edited_camera.rotation, pose.camera.rotation)
    np.testing.assert_allclose(edited_camera.position, pose.camera.position)


def test_export_removes_stale_scene_json_without_a_scene(tmp_path):
    project = make(tmp_path, scene=_scene())
    export(project, None)
    scene_path = tmp_path / "scene.json"
    assert scene_path.is_file()
    project.scene = None
    written = export(project, None)
    assert not scene_path.exists()
    assert scene_path not in written


def test_motion_takes_the_chosen_versions(saved):
    [layer] = saved.layers
    assert saved.motion().root_positions[45, 1] == pytest.approx(1.0)
    choose(saved, 0, 0)
    np.testing.assert_array_equal(saved.motion().root_positions, saved.pose.motion.root_positions)
    choose(saved, 0, 2)
    np.testing.assert_array_equal(saved.motion().root_positions[30:60], layer.versions[2].root_positions)
    np.testing.assert_array_equal(saved.pose.motion.root_positions[45, 1], 1.3)  # the read motion is never changed
    for layer_index, version in ((1, 0), (-1, 0), (0, 9), (0, -1)):
        with pytest.raises(CameraFluxError, match="There is no"):
            choose(saved, layer_index, version)


def test_edits(saved):
    set_edits(saved, [{"type": "trim", "start": 0, "end": 60}])
    assert saved.edits == [Trim(0, 60)] and len(saved.edited().rotations) == 60
    set_edits(saved, {"summary": "from plan.json", "edits": [{"type": "mirror"}], "contacts": [], "notes": []})
    assert saved.edits == [Mirror()]
    set_edits(saved, [])
    assert saved.edited() is None
    for bad in ([{"type": "delete"}], [{"type": "trim", "start": 0, "end": 999}], {"no": 1}, "mirror", [{"type": "mirror"}] * 2):
        with pytest.raises(CameraFluxError):
            set_edits(saved, bad)
        assert saved.edits == []
    assert saved.undo_stack == [[Speed(2.0, 10, 20), Mirror()], [Trim(0, 60)], [Mirror()]]


def test_undo_edits_pushes_only_real_changes(saved):
    assert saved.undo_stack == [] and summarize(saved)["undo_depth"] == 0
    start = list(saved.edits)
    assert undo_edits(saved) is False and saved.edits == start
    set_edits(saved, [{"type": "mirror"}])  # already Mirror + Speed: different list, so this is a change
    assert len(saved.undo_stack) == 1 and saved.undo_stack[0] == start
    set_edits(saved, [{"type": "mirror"}])  # no-op: same edits, no history entry
    assert len(saved.undo_stack) == 1
    for bad in ([{"type": "delete"}], [{"type": "trim", "start": 0, "end": 999}]):
        with pytest.raises(CameraFluxError):
            set_edits(saved, bad)
        assert len(saved.undo_stack) == 1 and saved.edits == [Mirror()]
    assert undo_edits(saved) is True
    assert saved.edits == start and saved.undo_stack == []
    assert undo_edits(saved) is False


def test_undo_stack_keeps_at_most_twenty_entries(saved):
    changes = [[Speed(1.0 + 0.01 * i)] for i in range(1, 26)]
    for edits in changes:
        set_edits(saved, [{"type": "speed", "factor": edits[0].factor, "start": None, "end": None}])
    assert len(saved.undo_stack) == 20 and saved.undo_stack[0] == changes[4]
    assert summarize(saved)["undo_depth"] == 20
    undone = []
    while undo_edits(saved):
        undone.append(saved.edits)
    assert len(undone) == 20 and undone[0] == changes[23] and undone[-1] == changes[4]


def test_project_undo_edits_method(saved):
    before = list(saved.edits)
    set_edits(saved, [])
    assert saved.undo_edits() is True and saved.edits == before
    assert saved.undo_edits() is False


def test_undo_stack_is_saved_and_loaded(saved, tmp_path):
    set_edits(saved, [{"type": "loop", "blend_frames": None}, {"type": "in_place", "axes": "xz"}])
    set_edits(saved, [])
    saved.save()
    data = json.loads(settings(tmp_path).read_text(encoding="utf-8"))
    assert data["undo_stack"] == [
        [{"type": "speed", "factor": 2.0, "start": 10, "end": 20}, {"type": "mirror"}],
        [{"type": "loop", "blend_frames": None}, {"type": "in_place", "axes": "xz"}],
    ]
    loaded = Project.load(tmp_path)
    same(saved, loaded)
    assert loaded.undo_stack == [
        [Speed(2.0, 10, 20), Mirror()], [Loop(), InPlace("xz")]
    ]
    assert summarize(loaded)["undo_depth"] == 2
    assert undo_edits(loaded) is True and loaded.edits == [Loop(), InPlace("xz")]
    assert undo_edits(loaded) is True and loaded.edits == [Speed(2.0, 10, 20), Mirror()]


def test_file_without_undo_stack_loads_with_empty_history(saved, tmp_path):
    before = list(saved.edits)
    data = json.loads(settings(tmp_path).read_text(encoding="utf-8"))
    del data["undo_stack"]
    settings(tmp_path).write_text(json.dumps(data), encoding="utf-8")
    loaded = Project.load(tmp_path)
    assert loaded.edits == before and loaded.undo_stack == []
    assert summarize(loaded)["undo_depth"] == 0
    assert undo_edits(loaded) is False


def test_hostile_undo_stack_is_refused(saved, tmp_path):
    data = json.loads(settings(tmp_path).read_text(encoding="utf-8"))
    for bad in (
        "x", {}, [{"type": "mirror"}], [["mirror"]], [[{"type": "delete"}]],
        [[{"type": "trim", "start": 0, "end": 999}]], [[{"type": "loop", "blend_frames": None}]] * 21,
        [[{"type": "mirror"}]] * 21,
    ):
        broken = dict(data, undo_stack=bad)
        settings(tmp_path).write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(CameraFluxError):
            Project.load(tmp_path)


class Crash(BaseException):
    pass


@pytest.mark.parametrize("where", ["numbers", "settings"])
def test_a_crash_while_saving_leaves_the_old_state(saved, tmp_path, monkeypatch, where):
    changed = Project.load(tmp_path)
    changed.summary, changed.layers = "new", []

    def crash(*args, **kwargs):
        raise Crash

    with monkeypatch.context() as patch:
        if where == "numbers":
            patch.setattr(np, "savez_compressed", crash)
        else:
            patch.setattr(os, "replace", crash)
        with pytest.raises(Crash):
            changed.save()
    same(saved, Project.load(tmp_path))


def settings(tmp_path):
    return tmp_path / ".project" / "project.json"


def test_no_project(tmp_path):
    with pytest.raises(CameraFluxError, match="no project"):
        Project.load(tmp_path)


def test_a_newer_file_is_refused(saved, tmp_path):
    data = json.loads(settings(tmp_path).read_text())
    data["format"] = 2
    settings(tmp_path).write_text(json.dumps(data))
    with pytest.raises(CameraFluxError, match="newer"):
        Project.load(tmp_path)


def put(data, path, value):
    for key in path[:-1]:
        data = data[key]
    data[path[-1]] = value


@pytest.mark.parametrize("path, value", [
    (("format",), "1"), (("extra",), 1), (("data",), "../x.npz"), (("data",), "data-" + "0" * 32 + ".npz"),
    (("clip", "name"), "C:/a/b.mp4"), (("clip", "frame_count"), 10**9), (("clip", "frame_count"), 60),
    (("clip", "fps"), 0), (("clip", "width"), -1), (("clip", "start"), float("nan")),
    (("edits",), [{"type": "run"}]), (("edits",), [{"type": "trim", "start": 0, "end": 500}]),
    (("layers",), [{"start": 0, "end": 500, "chosen": 0, "versions": []}]), (("layers", 0, "chosen"), 9),
    (("layers", 0, "versions", 0, "kind"), "ai"), (("layers", 0, "versions", 1, "score"), "x"),
    (("layers", 0, "start"), 31), (("contacts",), [{"joint": "Tail", "start": 0, "end": 2, "position": None}]),
    (("contacts", 0, "position"), [1, 2]), (("scores",), {"a": "b"}), (("scores",), {"likeness": 3}), (("scores",), {"likeness": {"total": 1}}), (("notes",), "x"), (("next_seed",), -1),
    (("undo_stack",), "x"), (("undo_stack",), [{"type": "mirror"}]), (("undo_stack",), [["mirror"]]),
    (("undo_stack",), [[{"type": "delete"}]]), (("undo_stack",), [[]] * 21),
])
def test_hostile_settings_are_refused(saved, tmp_path, path, value):
    data = json.loads(settings(tmp_path).read_text())
    put(data, path, value)
    settings(tmp_path).write_text(json.dumps(data))
    with pytest.raises(CameraFluxError):
        Project.load(tmp_path)


@pytest.mark.parametrize("text", ["", "{", "[1]", "null", "[" * 100000, '{"format": 1}'])
def test_damaged_settings_are_refused(saved, tmp_path, text):
    settings(tmp_path).write_text(text)
    with pytest.raises(CameraFluxError):
        Project.load(tmp_path)


def huge_header():
    """A small array file that claims to hold 80 TB."""
    out = io.BytesIO()
    np.lib.format.write_array_header_1_0(out, {"descr": "<f8", "fortran_order": False, "shape": (10**13,)})
    return out.getvalue()


def nan(a):
    a = a.copy()
    a.flat[0] = np.nan
    return a


@pytest.mark.parametrize("name, change", [
    ("motion.rotations", nan), ("motion.rotations", lambda a: a * 2), ("motion.rotations", lambda a: a[:60]),
    ("motion.root_positions", lambda a: a * 1e12), ("motion.parents", lambda a: a.astype(float)),
    ("motion.joint_names", lambda a: np.full(a.shape, "a b")), ("track.boxes", lambda a: a[:, :3]),
    ("confidence", lambda a: a * 7), ("camera.rotation", lambda a: a * 0),
    ("layer0.version1.rotations", lambda a: a[:5]), ("layer0.version1.root_positions", nan),
    ("motion.rest_positions", lambda a: a.astype(object)), ("motion.rotations", None), ("extra", lambda a: a),
    ("motion.rotations", huge_header),
])
def test_hostile_numbers_are_refused(saved, tmp_path, name, change):
    path = next((tmp_path / ".project").glob("*.npz"))
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    if change is None:
        del arrays[name]
    elif change is not huge_header:
        arrays[name] = change(arrays.get(name, np.zeros(3)))
    if change is huge_header:
        with zipfile.ZipFile(path) as old:
            members = {n: old.read(n) for n in old.namelist()}
        members[name + ".npy"] = huge_header()
        with zipfile.ZipFile(path, "w") as new:
            for member, content in members.items():
                new.writestr(member, content)
    else:
        np.savez_compressed(path, **arrays)
    with pytest.raises(CameraFluxError):
        Project.load(tmp_path)


def test_a_damaged_numbers_file_is_refused(saved, tmp_path):
    path = next((tmp_path / ".project").glob("*.npz"))
    path.write_bytes(path.read_bytes()[:200])
    with pytest.raises(CameraFluxError, match="damaged"):
        Project.load(tmp_path)


def test_redo_makes_new_versions_and_chooses_them(saved, tmp_path):
    made = redo(saved, 80, 100, tmp_path, whole_body=True)
    assert [(s.start, s.end) for s in saved.layers] == [(30, 60), (80, 100)] and saved.layers[1] is made
    assert made.chosen == 1 and made.versions[0].kind == "read" and len(made.versions) > 2
    np.testing.assert_array_equal(made.versions[0].root_positions, saved.pose.motion.root_positions[80:100])
    again = redo(saved, 80, 100, tmp_path, whole_body=True)
    assert len(saved.layers) == 2 and saved.layers[1] is again
    assert again.versions[1].seed != made.versions[1].seed
    assert not np.array_equal(again.versions[1].root_positions, made.versions[1].root_positions)
    assert redo(saved, 80, 100, tmp_path, seed=41).versions[1].seed == 41
    assert saved.next_seed == 42
    saved.save()
    same(saved, Project.load(tmp_path))


def test_redo_chooses_the_new_version_even_if_it_scores_worse(saved, tmp_path, monkeypatch):
    base = saved.motion()
    monkeypatch.setattr(fill, "_score",
                        lambda candidate, *rest: 90.0 if candidate.root_positions[90, 0] == base.root_positions[90, 0]
                        else 10.0)
    assert redo(saved, 80, 100, tmp_path, whole_body=True).chosen == 1


def test_redo_widens_to_cover_the_layers_it_touches(saved, tmp_path):
    made = redo(saved, 55, 90, tmp_path, whole_body=True)
    assert (made.start, made.end) == (30, 90) and saved.layers == [made]
    # version 0 is the read motion, not what the replaced layer had chosen
    np.testing.assert_array_equal(made.versions[0].root_positions, saved.pose.motion.root_positions[30:90])
    made = redo(saved, 40, 45, tmp_path)
    assert (made.start, made.end) == (30, 90) and saved.layers == [made]


def test_a_redo_that_fails_changes_nothing(saved, tmp_path):
    before = list(saved.layers), saved.next_seed
    with pytest.raises(CameraFluxError, match="whole video"):
        redo(saved, 0, FRAMES, tmp_path)
    assert (saved.layers, saved.next_seed) == before


def test_summary(saved):
    out = summarize(saved)
    assert (out["frames"], out["fps"], out["scores"]) == (FRAMES, FPS, {"quality": 88.5})
    [layer] = out["layers"]
    assert (layer["start"], layer["end"], layer["chosen"]) == (30, 60, 1)
    assert layer["versions"][0] == {"kind": "read", "score": saved.layers[0].versions[0].score}
    assert out["edits"] == [{"type": "speed", "factor": 2.0, "start": 10, "end": 20}, {"type": "mirror"}]
    assert out["undo_depth"] == 0
    json.dumps(out)


def outputs(tmp_path):
    return {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*")
            if p.is_file() and ".project" not in p.parts}


def with_preview(tmp_path):
    (tmp_path / ".preview").mkdir()
    (tmp_path / ".preview" / "preview.json").write_text("old")


def test_export(saved, tmp_path):
    with_preview(tmp_path)
    written = export(saved, Path("blender"))
    assert sorted(p.relative_to(tmp_path).as_posix() for p in written) == [
        ".preview/edited.json", ".preview/preview.json", "motion.bvh", "motion.fbx",
        "motion_edited.bvh", "motion_edited.fbx"]
    preview = json.loads((tmp_path / ".preview" / "preview.json").read_text())
    edited = json.loads((tmp_path / ".preview" / "edited.json").read_text())
    assert len(preview["frames"]) == FRAMES and len(edited["frames"]) == len(saved.edited().rotations)
    assert set(edited) == set(preview)
    set_edits(saved, [])
    export(saved, Path("blender"))
    assert sorted(outputs(tmp_path)) == [".preview/preview.json", "motion.bvh", "motion.fbx"]
    assert not list((tmp_path / ".project").glob("stage-*"))


def test_export_without_a_preview_or_blender(saved, tmp_path):
    export(saved, Path("blender"))
    assert not (tmp_path / ".preview").exists()
    export(saved, None)  # an FBX that no longer fits the BVH must not stay
    assert sorted(outputs(tmp_path)) == ["motion.bvh", "motion_edited.bvh"]


@pytest.mark.parametrize("locked", ["motion.fbx", "motion_edited.bvh", "preview.json", "edited.json"])
def test_a_locked_file_leaves_everything_as_it_was(saved, tmp_path, monkeypatch, locked):
    with_preview(tmp_path)
    export(saved, Path("blender"), save=True)
    before = outputs(tmp_path)
    choose(saved, 0, 2)
    set_edits(saved, [] if locked == "motion_edited.bvh" else [{"type": "mirror"}])
    real = os.replace

    def replace_(source, target):
        """As Windows does for an open file: it cannot be replaced or moved away."""
        if any(Path(p).name == locked and "stage-" not in str(p) for p in (source, target)):
            raise PermissionError("in use")
        real(source, target)

    monkeypatch.setattr(os, "replace", replace_)
    with pytest.raises(CameraFluxError, match=locked):
        export(saved, Path("blender"), save=True)
    assert outputs(tmp_path) == before
    assert Project.load(tmp_path).layers[0].chosen == 1


def test_no_result_file_is_ever_missing_while_exporting(saved, tmp_path, monkeypatch):
    """The window may kill the command at any moment."""
    with_preview(tmp_path)
    export(saved, Path("blender"), save=True)
    kept = ["motion.bvh", "motion.fbx", ".preview/preview.json", ".project/project.json"]
    real = os.replace
    calls = []

    def replace_(source, target):
        assert all((tmp_path / name).is_file() for name in kept)
        real(source, target)
        assert all((tmp_path / name).is_file() for name in kept)
        calls.append(Path(target).name)

    monkeypatch.setattr(os, "replace", replace_)
    set_edits(saved, [])
    export(saved, Path("blender"), save=True)
    results = [n for n in calls if n in ("project.json", "motion.bvh")]
    assert results[-2:] == ["project.json", "motion.bvh"]  # the project first, marked until the files follow
    assert Project.load(tmp_path).edits == []


# --- the command ---------------------------------------------------------------------------------


def run(capfd, *args):
    code = main([str(a) for a in args])
    out = capfd.readouterr()
    return code, out.out, out.err


def events(text):
    return [json.loads(line) for line in text.splitlines()]


def test_show(saved, tmp_path, capfd):
    code, out, _ = run(capfd, tmp_path, "show", "--json")
    assert code == 0 and json.loads(out) == summarize(Project.load(tmp_path))
    code, out, _ = run(capfd, tmp_path, "show")
    assert code == 0 and "1.00" in out and "2.00" in out  # the layer in seconds
    code, out, _ = run(capfd, tmp_path, "show", "--progress-json")
    assert [e["event"] for e in events(out)] == ["done"]


def test_show_prints_both_scores(saved, tmp_path, capfd):
    filmed(saved)
    choose(saved, 0, 0)
    saved.save()
    out = run(capfd, tmp_path, "show")[1]
    assert f"Likeness to the video: {saved.scores['likeness']['total']:.0f} of 100" in out
    assert f"Steady and smooth: {saved.scores['quality']:.0f} of 100" in out


def test_choose_exports(saved, tmp_path, capfd):
    code, out, _ = run(capfd, tmp_path, "choose", 0, 2, "--progress-json")
    lines = events(out)
    assert code == 0 and [e["event"] for e in lines] == ["stage", "warning", "done"] and lines[0]["stage"] == 3
    assert lines[-1]["files"] == ["motion.bvh", "motion_edited.bvh"]
    assert lines[-1]["project"]["layers"][0]["chosen"] == 2
    assert set(lines[-1]["project"]["scores"]) == {"quality", "likeness"}
    assert Project.load(tmp_path).layers[0].chosen == 2


def test_redo_command_in_seconds_and_frames(saved, tmp_path, capfd, monkeypatch):
    monkeypatch.setattr(camera_flux.export, "find_blender", lambda explicit=None: Path("blender"))
    code, out, _ = run(capfd, tmp_path, "redo", 2.5, 3.5, "--whole-body", "--progress-json")
    lines = events(out)
    assert code == 0 and [e["stage"] for e in lines if e["event"] == "stage"] == [2, 3]
    assert [(l["start"], l["end"]) for l in lines[-1]["project"]["layers"]] == [(30, 60), (75, 105)]
    code, out, _ = run(capfd, tmp_path, "redo", 80, 110, "--frames", "--no-export", "--progress-json")
    assert code == 0 and [e["stage"] for e in events(out) if e["event"] == "stage"] == [2, 3]
    assert events(out)[-1]["files"] == []
    assert [(s.start, s.end) for s in Project.load(tmp_path).layers] == [(30, 60), (75, 110)]
    # the end of the video, as a rounded number of seconds
    assert run(capfd, tmp_path, "redo", 3.7, 4.01, "--no-export")[0] == 0


def test_edits_command(saved, tmp_path, capfd):
    file = tmp_path / "edits.json"
    file.write_text(json.dumps([{"type": "trim", "start": 0, "end": 40}]))
    code, out, _ = run(capfd, tmp_path, "edits", file, "--progress-json")
    assert code == 0 and Project.load(tmp_path).edits == [Trim(0, 40)]
    assert (tmp_path / "motion_edited.bvh").is_file()
    assert run(capfd, tmp_path, "export")[0] == 0


def test_undo_command_restores_edits_and_exports(saved, tmp_path, capfd):
    file = tmp_path / "edits.json"
    file.write_text(json.dumps([{"type": "trim", "start": 0, "end": 40}]))
    assert run(capfd, tmp_path, "edits", file)[0] == 0
    assert Project.load(tmp_path).edits == [Trim(0, 40)]
    code, out, _ = run(capfd, tmp_path, "undo", "--progress-json")
    lines = events(out)
    assert code == 0 and [e["event"] for e in lines] == ["stage", "warning", "done"] and lines[0]["stage"] == 3
    project = Project.load(tmp_path)
    assert project.edits == [Speed(2.0, 10, 20), Mirror()] and project.undo_stack == []
    assert lines[-1]["project"]["undo_depth"] == 0
    assert "motion_edited.bvh" in lines[-1]["files"] and "motion.bvh" in lines[-1]["files"]
    # undo again takes back one more change (to the state before fixture edits), then runs out
    assert run(capfd, tmp_path, "undo", "--no-export", "--progress-json")[0] == 1


def test_undo_command_works_after_multiple_edits_and_saves_without_export(saved, tmp_path, capfd):
    first = saved.edits
    for edits in ([{"type": "mirror"}], [], [{"type": "trim", "start": 0, "end": 40}]):
        file = tmp_path / "edits.json"
        file.write_text(json.dumps(edits))
        assert run(capfd, tmp_path, "edits", file, "--no-export")[0] == 0
    assert not (tmp_path / "motion.bvh").exists()
    code, out, _ = run(capfd, tmp_path, "undo", "--no-export", "--progress-json")
    assert code == 0 and events(out)[-1]["files"] == []
    project = Project.load(tmp_path)
    assert project.edits == [] and project.undo_stack == [first, [Mirror()]]
    assert not (tmp_path / "motion.bvh").exists()


def test_undo_command_with_nothing_to_undo_is_a_friendly_error(saved, tmp_path, capfd):
    before = settings(tmp_path).read_bytes()
    code, out, err = run(capfd, tmp_path, "undo", "--progress-json")
    assert code == 1 and events(out)[-1]["event"] == "error" and "nothing to undo" in events(out)[-1]["text"]
    assert "Traceback" not in err and settings(tmp_path).read_bytes() == before
    code, out, err = run(capfd, tmp_path, "undo")
    assert code == 1 and "nothing to undo" in err.lower() and not (tmp_path / "motion.bvh").exists()


@pytest.mark.parametrize("args", [
    ("choose", 5, 0), ("redo", 0, 4), ("redo", 1.5, 2.5, "--frames"), ("redo", "nan", 2), ("edits", "nowhere.json"),
])
def test_command_errors(saved, tmp_path, capfd, args):
    before = settings(tmp_path).read_bytes()
    code, out, err = run(capfd, tmp_path, *args, "--progress-json")
    assert code == 1 and events(out)[-1]["event"] == "error" and "Traceback" not in err
    assert settings(tmp_path).read_bytes() == before and not (tmp_path / "motion.bvh").exists()
    code, out, err = run(capfd, tmp_path, *args)
    assert code == 1 and "Error:" in err


def test_an_export_that_fails_leaves_the_project_as_it_was(saved, tmp_path, capfd, monkeypatch):
    def fail(*args):
        raise CameraFluxError("Blender failed")

    monkeypatch.setattr(camera_flux.export, "find_blender", lambda explicit=None: Path("blender"))
    monkeypatch.setattr(camera_flux.export, "write_fbx", fail)
    code, out, _ = run(capfd, tmp_path, "choose", 0, 2, "--progress-json")
    assert code == 1 and "Blender failed" in events(out)[-1]["text"]
    assert Project.load(tmp_path).layers[0].chosen == 1 and not (tmp_path / "motion.bvh").exists()


def test_a_failed_save_leaves_no_numbers_behind(saved, tmp_path, monkeypatch):
    def locked(source, target):
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", locked)
    for attempt in (saved.save, lambda: export(saved, None, save=True)):
        with pytest.raises(CameraFluxError):
            attempt()
        assert len(list((tmp_path / ".project").glob("data-*.npz"))) == 1


def test_redo_of_a_run_over_several_windows_gives_something_new(tmp_path):
    frames = 900
    pose = pose_result()
    motion = replace(pose.motion, rotations=np.tile(np.eye(3), (frames, len(pose.motion.joint_names), 1, 1)),
                     root_positions=np.tile(pose.motion.rest_positions[0], (frames, 1)))
    conf = np.ones(motion.rotations.shape[:2])
    conf[60:120] = conf[700:760] = 0.1
    pose = PoseResult(motion, ActorTrack(np.tile([1.0, 2, 30, 40], (frames, 1)), np.ones(frames, bool)),
                      pose.camera, conf)
    clip = Clip(tmp_path / "w.avi", 640, 360, FPS, frames, tmp_path / "v.mp4", 640, 360)
    project = create(tmp_path, clip, pose, layers=make_versions(motion, conf, tmp_path))
    assert [s.versions[1].seed for s in project.layers] == [0, 1] and project.next_seed == 2
    project.next_seed = 1  # even if nothing noted what the run used
    old = project.layers[1].versions[1]
    made = redo(project, 700, 760, tmp_path)
    assert made.versions[1].seed == 2
    assert not np.array_equal(made.versions[1].root_positions, old.root_positions)


def exporting(tmp_path):
    return tmp_path / ".project" / "exporting"


def kill_at(monkeypatch, name):
    """From the moment ``name`` is to be replaced nothing is moved any more, as if the process were gone."""
    real, dead = os.replace, []

    def replace_(source, target):
        if dead or (Path(target).name == name and "stage-" not in str(target)):
            dead.append(1)
            raise OSError("killed")
        real(source, target)

    monkeypatch.setattr(os, "replace", replace_)


@pytest.mark.parametrize("save", [True, False])
def test_a_half_written_export_is_noticed_and_finished(saved, tmp_path, capfd, monkeypatch, save):
    with_preview(tmp_path)
    export(saved, Path("blender"), save=True)
    assert not exporting(tmp_path).exists() and not Project.load(tmp_path).stale
    choose(saved, 0, 0)
    if not save:
        saved.save()
    with monkeypatch.context() as patch:
        kill_at(patch, "motion_edited.bvh")
        with pytest.raises(CameraFluxError):
            export(saved, Path("blender"), save=save)
    half = outputs(tmp_path)
    loaded = Project.load(tmp_path)
    assert loaded.stale and loaded.layers[0].chosen == 0  # the project is ahead of some files
    monkeypatch.setattr(camera_flux.export, "find_blender", lambda explicit=None: Path("blender"))
    code, out, _ = run(capfd, tmp_path, "show", "--progress-json")
    assert code == 0 and [e["event"] for e in events(out)] == ["done"]
    assert outputs(tmp_path) != half and not exporting(tmp_path).exists() and not Project.load(tmp_path).stale
    fresh = outputs(tmp_path)
    export(Project.load(tmp_path), Path("blender"))
    assert outputs(tmp_path) == fresh


def test_a_show_that_cannot_finish_still_shows(saved, tmp_path, capfd, monkeypatch):
    exporting(tmp_path).touch()

    def fail(*args):
        raise CameraFluxError("Blender failed")

    monkeypatch.setattr(camera_flux.export, "find_blender", lambda explicit=None: Path("blender"))
    monkeypatch.setattr(camera_flux.export, "write_fbx", fail)
    code, out, _ = run(capfd, tmp_path, "show", "--progress-json")
    assert code == 0 and [e["event"] for e in events(out)] == ["warning", "done"]
    assert exporting(tmp_path).exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows keeps an open file from being moved")
def test_show_leaves_a_running_export_alone(saved, tmp_path, capfd):
    with open(exporting(tmp_path), "a"):
        assert run(capfd, tmp_path, "show")[0] == 0
    assert not (tmp_path / "motion.bvh").exists()


def test_a_failed_export_after_a_half_one_stays_marked(saved, tmp_path, monkeypatch):
    exporting(tmp_path).touch()

    def locked(source, target):
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(CameraFluxError):
        export(saved, None)
    assert exporting(tmp_path).exists()


@pytest.mark.parametrize("limit, value", [("_MAX_FRAMES", 100), ("_MAX_SETTINGS", 100), ("_MAX_NUMBERS", 1000),
                                          ("_MAX_LAYERS", 0), ("_MAX_VERSIONS", 1), ("_MAX_JOINTS", 3)])
def test_what_could_not_be_loaded_is_not_saved(saved, tmp_path, monkeypatch, limit, value):
    before = settings(tmp_path).read_bytes()
    saved.summary = "changed"
    monkeypatch.setattr(project_module, limit, value)
    for attempt in (saved.save, lambda: export(saved, None, save=True)):
        with pytest.raises(CameraFluxError, match="cannot be kept"):
            attempt()
    assert settings(tmp_path).read_bytes() == before and not (tmp_path / "motion.bvh").exists()
    assert len(list((tmp_path / ".project").glob("data-*.npz"))) == 1


@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
def test_a_load_during_a_save_tries_again(saved, tmp_path, monkeypatch, error):
    real, calls = project_module._read_numbers, []

    def busy(path):
        calls.append(1)
        if len(calls) < 3:
            raise error("busy")
        return real(path)

    monkeypatch.setattr(project_module, "_read_numbers", busy)
    same(saved, Project.load(tmp_path))


def test_a_project_that_stays_in_use_is_not_called_damaged(saved, tmp_path, monkeypatch):
    def busy(path):
        raise PermissionError("busy")

    monkeypatch.setattr(project_module, "_read_numbers", busy)
    with pytest.raises(CameraFluxError, match="in use"):
        Project.load(tmp_path)


def filmed(project):
    """Evidence that fits the read motion exactly, seen by the project's camera."""
    camera, motion = project.pose.camera, project.pose.motion
    evidence = Evidence(np.ones((*motion.rotations.shape[:2], 3)), np.tile(camera.rotation, (FRAMES, 1, 1)),
                        np.tile(camera.position, (FRAMES, 1)))
    evidence.keypoints[..., :2] = likeness.project(motion, evidence, camera.intrinsics)
    project.pose.evidence = evidence
    return project


def measured(project):
    made = likeness.measure(project.motion(), project.pose.evidence, project.pose.camera.intrinsics)
    return {"total": pytest.approx(made.total, abs=0.05), "coverage": pytest.approx(made.coverage, abs=0.001)}


def test_changes_measure_quality_and_likeness(saved, tmp_path):
    filmed(saved)
    choose(saved, 0, 0)
    assert set(saved.scores) == {"quality", "likeness"} and saved.scores["likeness"] == measured(saved)
    read = saved.scores["likeness"]["total"]
    choose(saved, 0, 1)
    assert saved.scores["likeness"] == measured(saved) and saved.scores["likeness"]["total"] < read - 1
    redo(saved, 80, 100, tmp_path, whole_body=True)
    assert saved.scores["likeness"] == measured(saved)
    saved.scores["likeness"] = {"total": 12.0, "coverage": 0.5}
    set_edits(saved, [{"type": "mirror"}])  # edits are not compared with the video
    assert saved.scores["likeness"] == {"total": 12.0, "coverage": 0.5} and "quality" in saved.scores
    saved.scores = {}
    set_edits(saved, [])
    assert saved.scores["likeness"] == measured(saved) and saved.scores["quality"] > 0
    saved.save()
    loaded = Project.load(tmp_path)
    assert loaded.scores == saved.scores and summarize(loaded)["scores"] == saved.scores


def test_without_evidence_there_is_no_likeness(saved, tmp_path):
    saved.pose.evidence = None
    choose(saved, 0, 0)
    assert saved.scores["likeness"] is None and likeness_detail(saved) is None
    saved.save()
    assert Project.load(tmp_path).scores["likeness"] is None


def test_a_likeness_that_fails_is_only_a_warning(saved, tmp_path, capfd, monkeypatch):
    def fail(*args, **kwargs):
        raise CameraFluxError("no such joint")

    monkeypatch.setattr(likeness, "measure", fail)
    with pytest.warns(UserWarning, match="likeness"):
        choose(saved, 0, 0)
    assert saved.scores["likeness"] is None and saved.layers[0].chosen == 0
    code, out, _ = run(capfd, tmp_path, "choose", 0, 2, "--no-export", "--progress-json")
    assert code == 0 and any(e["event"] == "warning" and "likeness" in e["text"] for e in events(out))


def test_likeness_detail_for_the_window(saved):
    filmed(saved)
    made = likeness.measure(saved.motion(), saved.pose.evidence, saved.pose.camera.intrinsics)
    detail = likeness_detail(saved)
    assert detail["total"] == pytest.approx(made.total, abs=0.05) and detail["worst"] == [list(s) for s in made.worst]
    assert len(detail["error"]) == FRAMES and detail["error"][45] == pytest.approx(made.error[45], abs=0.01)
    json.dumps(detail, allow_nan=False)
    saved.pose.evidence.keypoints[:10, :, 2] = 0
    assert likeness_detail(saved)["error"][:10] == [None] * 10
    short = likeness_detail(saved, most=50)["error"]
    assert len(short) == 50 and max(v for v in short if v is not None) == pytest.approx(np.nanmax(made.error), abs=0.01)


@pytest.mark.parametrize("command", [("show",), ("export",)])
def test_an_fbx_that_is_removed_without_blender_is_named(saved, tmp_path, capfd, command):
    export(saved, Path("blender"), save=True)
    exporting(tmp_path).touch()
    code, out, err = run(capfd, tmp_path, *command, "--progress-json")
    warned = [e["text"] for e in events(out) if e["event"] == "warning"]
    assert code == 0 and not (tmp_path / "motion.fbx").exists()
    assert any("motion.fbx" in t and "removed" in t for t in warned) and "removed" in err


@pytest.mark.parametrize("command", [("choose", 0, 2), ("redo", 2.5, 3.5), ("edits", "e.json"), ("export",)])
def test_commands_finish_a_half_written_export(saved, tmp_path, capfd, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "e.json").write_text("[]")
    exporting(tmp_path).touch()
    assert run(capfd, tmp_path, *command)[0] == 0
    assert not exporting(tmp_path).exists() and (tmp_path / "motion.bvh").is_file()


def test_a_file_that_is_busy_for_a_moment_is_tried_again(saved, tmp_path, monkeypatch):
    export(saved, Path("blender"), save=True)
    choose(saved, 0, 0)
    real, failed = os.replace, {}

    def busy(source, target):
        failed[target] = failed.get(target, 0) + 1
        if "stage-" not in str(target) and failed[target] < 3:
            raise PermissionError("sharing")
        real(source, target)

    monkeypatch.setattr(os, "replace", busy)
    export(saved, Path("blender"), save=True)
    assert Project.load(tmp_path).layers[0].chosen == 0 and not exporting(tmp_path).exists()

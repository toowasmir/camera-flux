"""Refine, versions, the project file, likeness and several videos in camera_flux.cli (stand-ins only)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from camera_flux import cli
from camera_flux import fill as real_fill
from camera_flux import project as real_project
from camera_flux.edit import Smooth, Speed, Trim
from camera_flux.export import write_bvh
from camera_flux.quality import read_bvh
from camera_flux.types import (ActorTrack, Camera, CameraFluxError, Clip, Evidence, Motion, PoseResult, Scene,
                               SceneContact, Surface)

from tests.app.test_cli import _install_standins, _make_pose_result


def _make_motion() -> Motion:
    names = np.array(["Hips", "Spine1", "Head", "LeftLeg", "LeftFoot", "RightLeg", "RightFoot"])
    rest = np.array([[0, 1, 0], [0, 1.3, 0], [0, 1.6, 0], [0.1, 0.9, 0], [0.1, 0.05, 0],
                     [-0.1, 0.9, 0], [-0.1, 0.05, 0]], dtype=float)
    identity = np.tile(np.eye(3), (len(names), 1, 1))
    return Motion(24.0, names, np.array([-1, 0, 1, 0, 3, 0, 5]), rest, identity,
                  np.tile(identity, (8, 1, 1, 1)), np.tile([0.0, 1.0, 0.0], (8, 1)))


def _module(monkeypatch, name: str, **attrs) -> None:
    import camera_flux

    mod = types.ModuleType(f"camera_flux.{name}")
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, f"camera_flux.{name}", mod)
    monkeypatch.setattr(camera_flux, name, mod, raising=False)


@pytest.fixture
def run(monkeypatch, tmp_path):
    calls: list[tuple[str, dict[str, Any]]] = []
    log: dict[str, list] = {"refine": [], "refine_scene": [], "likeness": []}
    _install_standins(monkeypatch, calls=calls, frames=4)

    def evidence():
        return Evidence(np.zeros((4, 1, 3)), np.tile(np.eye(3), (4, 1, 1)), np.zeros((4, 3)))

    def estimate_motion(clip, work_dir, weights_dir, *, camera_mode="static", focal_px=None):
        result = _make_pose_result(frames=4)
        result.evidence = evidence()
        return result

    monkeypatch.setattr(sys.modules["camera_flux.pose"], "estimate_motion", estimate_motion)

    def refine(motion, seen, intrinsics, *, scene=None):
        log["refine"].append(intrinsics)
        log["refine_scene"].append(scene)
        motion = type(motion)(**{**motion.__dict__, "root_positions": motion.root_positions + 1.0})
        return types.SimpleNamespace(motion=motion, rounds=2)

    def measure(motion, seen, intrinsics):
        log["likeness"].append(motion.root_positions.copy())
        return types.SimpleNamespace(total=81.44, coverage=0.7391)

    _module(monkeypatch, "refine", refine=refine)
    _module(monkeypatch, "likeness", measure=measure)

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out = tmp_path / "out"

    def go(*args: str) -> int:
        return cli.main([str(video), "-o", str(out), *args])

    go.out, go.calls, go.log, go.tmp = out, calls, log, tmp_path
    return go


def _saved() -> list:
    return sys.modules["camera_flux.project"].saved


def _events(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def test_refined_motion_is_written_saved_and_compared(run, capsys):
    assert run() == 0
    written = next(data["motion"] for name, data in run.calls if name == "write_bvh")
    assert written.root_positions[0].tolist() == [1.0, 1.0, 1.0]
    assert run.log["refine"][0][0, 0] == 1000.0
    assert _saved()[-1]["pose"].motion.root_positions[0, 0] == 1.0  # the project holds the refined pose
    assert run.log["likeness"][0][0, 0] == 1.0
    assert (run.out / ".project").is_dir()
    text = capsys.readouterr().out
    line = next(x for x in text.splitlines() if x.startswith("Likeness to the video:"))
    assert "81.4 of 100" in line and "74%" in line and line.endswith(".")
    assert sum(x.startswith("Motion quality:") for x in text.splitlines()) == 1


def test_no_refine(run):
    assert run("--no-refine") == 0
    assert run.log["refine"] == []
    assert _saved()[-1]["pose"].motion.root_positions[0, 0] == 0.0


def test_done_carries_likeness(run, capsys):
    assert run("--progress-json") == 0
    assert _events(capsys)[-1]["likeness"] == {"total": 81.4, "coverage": 0.739}


def test_project_is_saved_before_the_matte(run, monkeypatch):
    def broken(*args, **kwargs):
        raise CameraFluxError("matte broke")

    monkeypatch.setattr(sys.modules["camera_flux.matte"], "extract_matte", broken)
    assert run() == 1
    assert _saved() and (run.out / ".project").is_dir()


@pytest.mark.parametrize("module,name", [("refine", "refine"), ("fill", "make_versions"), ("project", "create")])
def test_a_failure_in_the_new_steps_is_only_a_warning(run, monkeypatch, capsys, module, name):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(sys.modules[f"camera_flux.{module}"], name, broken)
    (run.out / ".project").mkdir(parents=True)  # from an earlier run
    assert run() == 0
    assert "boom" in capsys.readouterr().out
    for file in ("motion.bvh", "mask.mp4"):
        assert (run.out / file).is_file()
    if module == "project":
        assert not (run.out / ".project").exists()  # an old project must not belong to the new files


def test_likeness_failure_gives_null(run, monkeypatch, capsys):
    monkeypatch.setattr(sys.modules["camera_flux.likeness"], "measure", lambda *a: 1 / 0)
    assert run("--progress-json") == 0
    assert _events(capsys)[-1]["likeness"] is None


def test_plan_edits_are_saved_in_the_project_and_previewed(run, monkeypatch, tmp_path):
    edit = types.SimpleNamespace(kind="mirror")
    plan = types.SimpleNamespace(summary="s", contacts=[], edits=[edit], notes=[])
    _module(
        monkeypatch,
        "understand",
        plan_from_dict=lambda data, frames: plan,
        plan_to_dict=lambda p: {},
        anchor=lambda p, m: [],
    )
    _module(monkeypatch, "edit", apply_edits=lambda motion, edits, weights: motion)
    written: list[str] = []
    preview_scenes: list = []
    _module(
        monkeypatch,
        "preview",
        write_preview_json=lambda motion, camera, clip, path, scene=None: (
            written.append(path.name), preview_scenes.append(scene)),
        PreviewVideoWriter=lambda *a: (_ for _ in ()).throw(RuntimeError("no video")),
    )
    (tmp_path / "plan.json").write_text("{}", encoding="utf-8")
    assert run("--plan", str(tmp_path / "plan.json"), "--preview") == 0
    assert _saved()[-1]["edits"] == [edit]
    assert written == ["preview.json", "edited.json"]
    assert preview_scenes and preview_scenes[0] is not None


def _scene() -> Scene:
    floor = Surface("floor", "floor", np.array([0.0, -0.025, 0.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([4.0, 0.05, 4.0]), np.eye(3), 1.0)
    fence = Surface("fence_1", "fence", np.array([0.0, 0.55, 1.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([1.8, 1.1, 0.12]), np.eye(3), 0.85)
    return Scene([floor, fence], [SceneContact("RightHand", 0, 2, "fence_1", np.array([0.0, 1.1, 1.0]),
                                               np.array([0.0, 1.0, 0.0]))])


def test_scene_is_detected_and_written_by_default(run):
    assert run() == 0
    assert (run.out / "scene.json").is_file()
    scene = json.loads((run.out / "scene.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in scene["surfaces"]] == ["floor"]
    assert run.log["refine_scene"] and run.log["refine_scene"][-1] is not None
    assert _saved()[-1]["scene"] is run.log["refine_scene"][-1]


def test_no_scene_skips_detection_and_scene_json(run, monkeypatch):
    import camera_flux.scene as scene_module

    called = []
    monkeypatch.setattr(scene_module, "detect_scene", lambda *a, **kw: called.append(1))
    assert run("--no-scene") == 0
    assert called == []
    assert run.log["refine_scene"] == [None]
    assert _saved()[-1]["scene"] is None
    assert not (run.out / "scene.json").exists()


def test_scene_file_is_loaded_and_validated(run, tmp_path, capsys):
    from camera_flux.scene import write_scene_json

    path = tmp_path / "my_scene.json"
    write_scene_json(_scene(), path)
    assert run("--scene", str(path)) == 0
    assert run.log["refine_scene"][-1] is not None
    assert [s.id for s in run.log["refine_scene"][-1].surfaces] == ["floor", "fence_1"]
    assert _saved()[-1]["scene"] is run.log["refine_scene"][-1]
    written = json.loads((run.out / "scene.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in written["surfaces"]] == ["floor", "fence_1"]


def test_bad_or_conflicting_scene_options_fail_early(run, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert run("--scene", str(bad)) == 1
    assert "not valid JSON" in capsys.readouterr().err
    assert run.calls == []
    good = tmp_path / "good.json"
    good.write_text("{}", encoding="utf-8")
    assert run("--scene", str(good), "--no-scene") == 1
    assert "not both" in capsys.readouterr().err
    assert run.calls == []


@pytest.mark.parametrize("edit", [Trim(0, 4), Speed(2.0)])
def test_edited_motion_uses_static_camera_for_moving_camera(run, monkeypatch, tmp_path, edit):
    base_motion = _make_motion()
    names = [*base_motion.joint_names, "LeftToeBase", "LeftToeEnd", "RightToeBase", "RightToeEnd"]
    parents = [*base_motion.parents, 4, 7, 6, 9]
    rest = np.vstack([base_motion.rest_positions, [0.1, 0.02, 0.1], [0.1, 0.02, 0.18],
                      [-0.1, 0.02, 0.1], [-0.1, 0.02, 0.18]])
    frames = len(base_motion.rotations)
    motion = Motion(base_motion.fps, np.array(names), np.array(parents), rest,
                    np.tile(np.eye(3), (len(names), 1, 1)),
                    np.tile(np.eye(3), (frames, len(names), 1, 1)), base_motion.root_positions)
    angles = np.linspace(0.0, 0.3, frames)
    rotations = np.tile(np.eye(3), (frames, 1, 1))
    rotations[:, 0, 0] = rotations[:, 2, 2] = np.cos(angles)
    rotations[:, 0, 2] = np.sin(angles)
    rotations[:, 2, 0] = -np.sin(angles)
    positions = np.stack([0.1 * np.sin(angles), np.full(frames, 1.2), 3.0 + 0.2 * angles], axis=-1)
    base = _make_pose_result(frames=frames)

    def moving_estimate(clip, work_dir, weights_dir, *, camera_mode="static", focal_px=None):
        camera = Camera(base.camera.intrinsics, rotations[0], positions[0],
                        rotations=rotations, positions=positions)
        track = ActorTrack(np.tile([1.0, 1.0, 9.0, 9.0], (frames, 1)), np.ones(frames, bool))
        return PoseResult(motion, track, camera, None, None)

    monkeypatch.setattr(sys.modules["camera_flux.pose"], "estimate_motion", moving_estimate)
    plan = types.SimpleNamespace(summary="s", contacts=[], edits=[edit], notes=[])
    _module(monkeypatch, "understand", plan_from_dict=lambda data, n: plan, plan_to_dict=lambda p: {},
            anchor=lambda p, m: [])
    plan_file = tmp_path / "plan.json"
    plan_file.write_text("{}", encoding="utf-8")
    assert run("--plan", str(plan_file)) == 0
    fbx_calls = [data for name, data in run.calls if name == "write_fbx"]
    assert len(fbx_calls) == 2
    main, edited = fbx_calls
    assert main["camera"].is_moving and len(main["motion"].rotations) == frames
    assert len(edited["motion"].rotations) != frames
    assert not edited["camera"].is_moving
    assert edited["camera"].rotations is None and edited["camera"].positions is None
    np.testing.assert_allclose(edited["camera"].rotation, rotations[0])
    np.testing.assert_allclose(edited["camera"].position, positions[0])


def test_failed_scene_redetection_keeps_the_first_scene(run, monkeypatch, tmp_path, capsys):
    import camera_flux.scene as scene_module

    real = scene_module.detect_scene
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return real(*args, **kwargs)
        raise RuntimeError("scene boom")

    monkeypatch.setattr(scene_module, "detect_scene", flaky)
    plan = types.SimpleNamespace(summary="s", contacts=[object()], edits=[], notes=[])
    _module(monkeypatch, "understand", plan_from_dict=lambda data, n: plan, plan_to_dict=lambda p: {},
            anchor=lambda p, m: [])
    plan_file = tmp_path / "plan.json"
    plan_file.write_text("{}", encoding="utf-8")
    assert run("--plan", str(plan_file)) == 0
    out = capsys.readouterr().out
    assert "Continuing with the scene detected before." in out
    assert len(calls) == 2
    scene = _saved()[-1]["scene"]
    assert scene is not None
    assert scene is run.log["refine_scene"][-1]
    assert (run.out / "scene.json").is_file()


def _videos(tmp_path: Path) -> list[str]:
    paths = [tmp_path / "a" / "take.mp4", tmp_path / "b" / "take.mp4", tmp_path / "other.mp4"]
    for path in paths:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"fake")
    return [str(p) for p in paths]


def test_several_videos_each_get_a_folder_and_one_failure_does_not_stop(run, capsys):
    videos = _videos(run.tmp)
    videos.insert(1, str(run.tmp / "missing.mp4"))
    assert cli.main([*videos, "-o", str(run.out), "--progress-json"]) == 1
    for folder in ("take", "take (2)", "other"):
        assert (run.out / folder / "motion.bvh").is_file()
    events = _events(capsys)
    assert all("video" in e for e in events)
    assert [e["video"] for e in events if e["event"] == "done"] == [1, 3, 4]
    assert [e["video"] for e in events if e["event"] == "error"] == [2]


def test_several_videos_go_to_output_by_default(run, monkeypatch):
    monkeypatch.chdir(run.tmp)
    assert cli.main(_videos(run.tmp)) == 0
    assert (run.tmp / "output" / "take (2)" / "motion.bvh").is_file()


def test_one_video_has_no_video_number(run, capsys):
    assert run("--progress-json") == 0
    assert not any("video" in e for e in _events(capsys))


def test_several_videos_with_ai_are_refused_before_any_work(run, capsys):
    assert cli.main([*_videos(run.tmp), "--ai", "openai"]) == 1
    assert "one video" in capsys.readouterr().err
    assert run.calls == []


def test_cancel_stops_the_remaining_videos(run, monkeypatch):
    def cancelled(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(sys.modules["camera_flux.pose"], "estimate_motion", cancelled)
    assert cli.main([*_videos(run.tmp), "-o", str(run.out)]) == 130
    assert not (run.out / "other").exists()


def test_the_project_gets_the_start_time_and_what_the_ai_said(run):
    assert run("--start", "2.5") == 0
    assert _saved()[-1]["start"] == 2.5 and _saved()[-1]["contacts"] == () and _saved()[-1]["summary"] == ""


def test_a_missing_refine_module_is_no_warning(run, monkeypatch, capsys):
    import camera_flux

    monkeypatch.delattr(camera_flux, "refine", raising=False)
    monkeypatch.setitem(sys.modules, "camera_flux.refine", None)
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: None)
    assert run() == 0
    assert "Warning" not in capsys.readouterr().out


def test_the_real_project_of_a_run_holds_what_was_written(run, monkeypatch):
    import camera_flux

    for name, module in (("project", real_project), ("fill", real_fill)):
        monkeypatch.setitem(sys.modules, f"camera_flux.{name}", module)
        monkeypatch.setattr(camera_flux, name, module, raising=False)
    monkeypatch.setattr(real_fill, "make_versions", lambda *a, **kw: [])
    motion = _make_motion()
    frames = len(motion.rotations)

    def estimate_motion(clip, work_dir, weights_dir, **options):
        result = _make_pose_result(frames=frames)
        result.motion, result.confidence = motion, None
        return PoseResult(motion, ActorTrack(np.tile([1.0, 1, 9, 9], (frames, 1)), np.ones(frames, bool)),
                          result.camera, None, None)

    def prepare_video(source, work_dir, **options):
        return Clip(work_dir / "work.avi", 640, 360, 24.0, frames, source, 640, 360)

    monkeypatch.setattr(sys.modules["camera_flux.pose"], "estimate_motion", estimate_motion)
    monkeypatch.setattr(sys.modules["camera_flux.video"], "prepare_video", prepare_video)
    monkeypatch.setattr(sys.modules["camera_flux.export"], "write_bvh", write_bvh)
    assert run("--no-refine") == 0
    loaded = real_project.Project.load(run.out)
    assert loaded.name == "clip.mp4" and loaded.start == 0.0 and not loaded.stale
    assert np.allclose(read_bvh(run.out / "motion.bvh").root_positions, loaded.motion().root_positions, atol=1e-3)


def test_smooth_and_simplify_flags_apply_to_plan_and_fbx(run):
    assert run("--smooth", "--simplify", "0.4", "--progress-json") == 0
    plan = json.loads((run.out / "plan.json").read_text(encoding="utf-8"))
    assert plan["edits"] == [{"type": "smooth", "amount": 0.5, "preserve_contacts": True}]
    assert _saved()[-1]["edits"] == [Smooth(0.5, True)]
    fbx_calls = [data for name, data in run.calls if name == "write_fbx"]
    assert len(fbx_calls) == 2
    assert all(data["simplify"] == 0.4 for data in fbx_calls)
    assert {data["path"].name for data in fbx_calls} == {"motion.fbx", "motion_edited.fbx"}
    bvh_names = [data["path"].name for name, data in run.calls if name == "write_bvh"]
    assert "motion_edited.bvh" in bvh_names


def test_smooth_zero_adds_no_edit_or_edited_files(run):
    assert run("--smooth", "0") == 0
    assert not (run.out / "plan.json").exists()
    assert not (run.out / "motion_edited.bvh").exists()
    assert not (run.out / "motion_edited.fbx").exists()
    assert _saved()[-1]["edits"] == []


def test_depth_scene_is_opt_in_and_keeps_ensure_weights_compatible(run, monkeypatch):
    import camera_flux.scene as scene_module

    def unexpected(*args, **kwargs):
        raise AssertionError("estimate_depth_surfaces must not run without --depth-scene")

    monkeypatch.setattr(scene_module, "estimate_depth_surfaces", unexpected)
    assert run() == 0
    ensure_calls = [data for name, data in run.calls if name == "ensure_weights"]
    assert ensure_calls and "depth" not in ensure_calls[0]


def test_depth_scene_adds_surfaces_and_requests_depth_weights(run, monkeypatch):
    import camera_flux.scene as scene_module

    seen: list[dict] = []
    returned: list[Scene] = []
    extra = Surface(
        "depth_wall_1",
        "wall",
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.5, 1.5, 0.12]),
        np.eye(3),
        0.8,
    )

    def fake_depth(video_path, motion, camera, evidence, *, weights_dir, base_scene=None):
        seen.append(
            {
                "video_path": video_path,
                "motion": motion,
                "camera": camera,
                "evidence": evidence,
                "weights_dir": weights_dir,
                "base_scene": base_scene,
            }
        )
        assert base_scene is not None
        merged = Scene([*base_scene.surfaces, extra], base_scene.contacts)
        returned.append(merged)
        return merged

    monkeypatch.setattr(scene_module, "estimate_depth_surfaces", fake_depth)
    assert run("--depth-scene", "--progress-json") == 0
    ensure_calls = [data for name, data in run.calls if name == "ensure_weights"]
    assert ensure_calls and ensure_calls[0]["depth"] is True
    assert len(seen) == 1
    call = seen[0]
    prepare = next(data for name, data in run.calls if name == "prepare_video")
    working_clip = Path(prepare["work_dir"]) / "work.avi"
    assert Path(call["video_path"]) == working_clip
    assert Path(call["video_path"]) != run.tmp / "clip.mp4"
    assert len(call["motion"].rotations) == 4
    assert call["camera"] is not None and call["evidence"] is not None
    assert call["weights_dir"] == cli._DEFAULT_WEIGHTS_DIR
    assert [surface.id for surface in call["base_scene"].surfaces] == ["floor"]
    assert returned and _saved()[-1]["scene"] is returned[0]
    written_scene = json.loads((run.out / "scene.json").read_text(encoding="utf-8"))
    assert [surface["id"] for surface in written_scene["surfaces"]] == ["floor", "depth_wall_1"]


def test_depth_scene_receives_trimmed_working_clip_path(run, monkeypatch):
    import camera_flux.scene as scene_module

    seen: list[Path] = []

    def fake_depth(video_path, motion, camera, evidence, *, weights_dir, base_scene=None):
        seen.append(Path(video_path))
        return base_scene

    monkeypatch.setattr(scene_module, "estimate_depth_surfaces", fake_depth)
    assert run("--start", "1.5", "--duration", "2.0", "--depth-scene") == 0
    prepare = next(data for name, data in run.calls if name == "prepare_video")
    assert prepare["start"] == 1.5 and prepare["duration"] == 2.0
    source = run.tmp / "clip.mp4"
    working_clip = Path(prepare["work_dir"]) / "work.avi"
    assert seen and seen[0] == working_clip
    assert seen[0] != source
    assert seen[0].name == "work.avi"


def test_depth_scene_failure_warns_and_keeps_the_existing_scene(run, monkeypatch, capsys):
    import camera_flux.scene as scene_module

    def broken(*args, **kwargs):
        raise RuntimeError("depth boom")

    monkeypatch.setattr(scene_module, "estimate_depth_surfaces", broken)
    assert run("--depth-scene", "--progress-json") == 0
    events = _events(capsys)
    warnings = [event["text"] for event in events if event.get("event") == "warning"]
    assert any(
        "Depth scene geometry could not be estimated" in text
        and "depth boom" in text
        and "Continuing with the existing scene" in text
        for text in warnings
    )
    scene = _saved()[-1]["scene"]
    assert scene is not None and [surface.id for surface in scene.surfaces] == ["floor"]
    written_scene = json.loads((run.out / "scene.json").read_text(encoding="utf-8"))
    assert [surface["id"] for surface in written_scene["surfaces"]] == ["floor"]
    assert (run.out / "motion.bvh").is_file()


def test_depth_scene_uses_explicit_scene_as_base(run, monkeypatch, tmp_path):
    import camera_flux.scene as scene_module
    from camera_flux.scene import write_scene_json

    scene_path = tmp_path / "my_scene.json"
    write_scene_json(_scene(), scene_path)
    seen: list[Scene | None] = []

    def fake_depth(video_path, motion, camera, evidence, *, weights_dir, base_scene=None):
        seen.append(base_scene)
        assert base_scene is not None
        return base_scene

    monkeypatch.setattr(scene_module, "estimate_depth_surfaces", fake_depth)
    assert run("--scene", str(scene_path), "--depth-scene") == 0
    assert seen and seen[0] is not None
    assert [surface.id for surface in seen[0].surfaces] == ["floor", "fence_1"]
    assert _saved()[-1]["scene"] is seen[0]

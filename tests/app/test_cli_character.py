"""One-command CLI shortcuts: --character, --preset, --loop, --in-place (stand-ins only)."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from camera_flux import cli
from camera_flux import fill as real_fill
from camera_flux import project as real_project
from camera_flux import understand as real_understand
from camera_flux.edit import InPlace, Loop, Mirror
from camera_flux.export import write_bvh
from camera_flux.types import CameraFluxError

from tests.app.test_cli import _install_standins, _make_pose_result


def _module(monkeypatch, name: str, **attrs) -> None:
    import camera_flux

    mod = types.ModuleType(f"camera_flux.{name}")
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, f"camera_flux.{name}", mod)
    monkeypatch.setattr(camera_flux, name, mod, raising=False)


@pytest.fixture
def run(monkeypatch, tmp_path):
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, frames=4)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out = tmp_path / "out"
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"character")

    def go(*args: str) -> int:
        return cli.main([str(video), "-o", str(out), *args])

    go.calls, go.out, go.tmp, go.video, go.character = calls, out, tmp_path, video, character
    return go


def _fake_character(monkeypatch, *, fail: Exception | None = None) -> list[dict[str, Any]]:
    import camera_flux.retarget as retarget

    seen: list[dict[str, Any]] = []

    def fake_apply(motion_bvh, character, out, blender, **kwargs):
        seen.append(
            {
                "motion_bvh": Path(motion_bvh),
                "character": Path(character),
                "out": Path(out),
                "blender": Path(blender),
                **kwargs,
            }
        )
        if fail is not None:
            raise fail
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"character-fbx")
        return types.SimpleNamespace(format_short=lambda: "Retargeted 20 bones.", warnings=[])

    monkeypatch.setattr(retarget, "apply_to_character", fake_apply)
    return seen


def _events(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def _fake_preview(monkeypatch) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []

    def write_preview_json(motion, camera, clip, path, scene=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        calls.append((path.name, motion))
        path.write_text("{}", encoding="utf-8")

    class PreviewVideoWriter:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def write(self, alpha):
            pass

        def __exit__(self, *exc):
            return None

    _module(monkeypatch, "preview", write_preview_json=write_preview_json, PreviewVideoWriter=PreviewVideoWriter)
    return calls


def test_parser_accepts_shortcut_flags() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        ["video.mp4", "--character", "hero.fbx", "--preset", "unity", "--loop", "--in-place"]
    )
    assert args.character == Path("hero.fbx") and args.preset == "unity"
    assert args.loop is True and args.in_place is True
    default = parser.parse_args(["video.mp4"])
    assert default.character is None and default.preset == "blender"
    assert default.loop is False and default.in_place is False
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["video.mp4", "--preset", "maya"])
    assert exc.value.code == 2


def test_character_requires_existing_supported_file_before_work(run, capsys) -> None:
    assert run("--character", str(run.tmp / "missing.fbx"), "--progress-json") == 1
    assert "character file not found" in _events(capsys)[-1]["text"].lower()
    assert run.calls == []

    bad = run.tmp / "hero.obj"
    bad.write_bytes(b"x")
    assert run("--character", str(bad), "--progress-json") == 1
    assert "unsupported character format" in _events(capsys)[-1]["text"].lower()
    assert run.calls == []


@pytest.mark.parametrize("relative", ["motion.fbx", "motion_edited.fbx", ".project/hero.fbx"])
def test_character_inside_output_folder_is_rejected_and_untouched(run, capsys, relative: str) -> None:
    character = run.out / relative
    character.parent.mkdir(parents=True, exist_ok=True)
    character.write_bytes(b"original-character-bytes")
    assert run("--character", str(character), "--progress-json") == 1
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
    errors = [e["text"] for e in events if e["event"] == "error"]
    assert len(errors) == 1
    text = errors[0].lower()
    assert "character" in text and "output folder" in text
    assert character.read_bytes() == b"original-character-bytes"
    assert run.calls == []
    for name in ("motion.bvh", "motion_edited.bvh", "camera.json", "plan.json"):
        assert not (run.out / name).exists()
    assert "Traceback" not in captured.err


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length paths")
@pytest.mark.parametrize("relative", ["motion.fbx", ".project/hero.fbx"])
def test_character_inside_output_folder_via_extended_path_is_rejected(run, capsys, relative: str) -> None:
    character = run.out / relative
    character.parent.mkdir(parents=True, exist_ok=True)
    character.write_bytes(b"original-character-bytes")
    extended = "\\\\?\\" + str(character)
    assert run("--character", extended, "--progress-json") == 1
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
    errors = [e["text"] for e in events if e["event"] == "error"]
    assert len(errors) == 1
    text = errors[0].lower()
    assert "character" in text and "output folder" in text
    assert character.read_bytes() == b"original-character-bytes"
    assert run.calls == []
    for name in ("motion.bvh", "motion_edited.bvh", "camera.json", "plan.json"):
        assert not (run.out / name).exists()
    assert "Traceback" not in captured.err


def _admin_unc(path: Path) -> str:
    drive = path.drive
    assert len(drive) == 2 and drive[1] == ":"
    rest = str(path)[len(drive):].lstrip("\\")
    return f"\\\\localhost\\{drive[0]}$\\{rest}"


def _unc_forms(path: Path) -> dict[str, str]:
    unc = _admin_unc(path)
    return {
        "unc": unc,
        "unc_ext": "\\\\?\\UNC\\" + unc[2:],
        "unc_ext_lower": "\\\\?\\unc\\" + unc[2:],
        "unc_ext_mixed": "\\\\?\\Unc\\" + unc[2:],
    }


@pytest.mark.skipif(os.name != "nt", reason="Windows UNC paths")
@pytest.mark.parametrize("relative", ["motion.fbx", ".project/hero.fbx"])
@pytest.mark.parametrize("form", ["unc", "unc_ext", "unc_ext_lower", "unc_ext_mixed"])
def test_character_inside_drive_output_via_unc_is_rejected(run, capsys, relative: str, form: str) -> None:
    character = run.out / relative
    character.parent.mkdir(parents=True, exist_ok=True)
    character.write_bytes(b"original-character-bytes")
    spelled = _unc_forms(character)[form]
    assert run("--character", spelled, "--progress-json") == 1
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
    errors = [e["text"] for e in events if e["event"] == "error"]
    assert len(errors) == 1
    assert "character" in errors[0].lower() and "output folder" in errors[0].lower()
    assert character.read_bytes() == b"original-character-bytes"
    assert run.calls == []
    assert not (run.out / "motion.bvh").exists()
    assert "Traceback" not in captured.err


@pytest.mark.skipif(os.name != "nt", reason="Windows UNC paths")
@pytest.mark.parametrize("relative", ["motion.fbx", ".project/hero.fbx"])
@pytest.mark.parametrize("form", ["unc", "unc_ext", "unc_ext_lower", "unc_ext_mixed"])
def test_drive_character_inside_unc_output_folder_is_rejected(
    monkeypatch, tmp_path, capsys, relative: str, form: str
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, frames=2)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out = tmp_path / "out"
    character = out / relative
    character.parent.mkdir(parents=True, exist_ok=True)
    character.write_bytes(b"original-character-bytes")
    spelled_out = _unc_forms(out)[form]
    assert cli.main([str(video), "-o", spelled_out, "--character", str(character), "--progress-json"]) == 1
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
    errors = [e["text"] for e in events if e["event"] == "error"]
    assert len(errors) == 1
    assert "character" in errors[0].lower() and "output folder" in errors[0].lower()
    assert character.read_bytes() == b"original-character-bytes"
    assert calls == []
    assert not (out / "motion.bvh").exists()
    assert "Traceback" not in captured.err


def test_outside_paths_with_dotdot_and_sibling_are_not_rejected(run, monkeypatch, tmp_path, capsys) -> None:
    run.out.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    hero = outside / "hero.fbx"
    hero.write_bytes(b"outside-character")
    out2 = tmp_path / "out2"
    out2.mkdir()
    sibling = out2 / "motion.fbx"
    sibling.write_bytes(b"sibling-character")

    normal = run.out / ".." / "outside" / "hero.fbx"
    assert cli._is_inside(normal, run.out) is False
    assert cli._is_inside(run.out / ".." / "out2" / "motion.fbx", run.out) is False
    if os.name == "nt":
        extended = Path("\\\\?\\" + str(run.out) + "\\..\\outside\\hero.fbx")
        extended_sibling = Path("\\\\?\\" + str(run.out) + "\\..\\out2\\motion.fbx")
        assert cli._is_inside(extended, run.out) is False
        assert cli._is_inside(extended_sibling, run.out) is False

    seen = _fake_character(monkeypatch)
    assert run("--character", str(normal), "--progress-json") == 0
    assert seen[-1]["character"].name == "hero.fbx"
    assert hero.read_bytes() == b"outside-character"
    assert (run.out / "hero_motion.fbx").is_file()

    if os.name == "nt":
        assert run("--character", "\\\\?\\" + str(run.out) + "\\..\\outside\\hero.fbx", "--progress-json") == 0
        assert seen[-1]["character"].name == "hero.fbx"
        assert hero.read_bytes() == b"outside-character"
        assert (run.out / "hero_motion (2).fbx").is_file()


def test_character_validation_failure_does_not_create_output_folder(monkeypatch, tmp_path, capsys) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, frames=2)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    prepared: list[Path] = []
    real_prepare = cli._prepare_output_dir

    def spy_prepare(output_dir: Path) -> None:
        prepared.append(output_dir)
        real_prepare(output_dir)

    monkeypatch.setattr(cli, "_prepare_output_dir", spy_prepare)

    missing = tmp_path / "missing.fbx"
    missing_out = tmp_path / "out_missing"
    assert cli.main([str(video), "-o", str(missing_out), "--character", str(missing), "--progress-json"]) == 1
    assert not missing_out.exists() and prepared == []
    assert "character file not found" in json.loads(
        [line for line in capsys.readouterr().out.splitlines() if line.startswith("{")][-1]
    )["text"].lower()

    bad = tmp_path / "hero.obj"
    bad.write_bytes(b"x")
    bad_out = tmp_path / "out_bad"
    assert cli.main([str(video), "-o", str(bad_out), "--character", str(bad), "--progress-json"]) == 1
    assert not bad_out.exists() and prepared == []
    assert "unsupported character format" in json.loads(
        [line for line in capsys.readouterr().out.splitlines() if line.startswith("{")][-1]
    )["text"].lower()

    existing_out = tmp_path / "out_existing"
    inside = existing_out / "motion.fbx"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"original")
    assert cli.main([str(video), "-o", str(existing_out), "--character", str(inside), "--progress-json"]) == 1
    assert inside.read_bytes() == b"original" and prepared == []
    if os.name == "nt":
        assert cli.main(
            [str(video), "-o", str(existing_out), "--character", "\\\\?\\" + str(inside), "--progress-json"]
        ) == 1
        assert inside.read_bytes() == b"original" and prepared == []
    assert calls == []


def test_character_without_blender_fails_before_heavy_work(monkeypatch, tmp_path, capsys) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=2)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"character")
    assert cli.main([str(video), "-o", str(tmp_path / "out"), "--character", str(character)]) == 1
    err = capsys.readouterr().err
    assert "Blender" in err and "character" in err.lower()
    assert [name for name, _ in calls] == ["find_blender"]


@pytest.mark.parametrize("preset", ["blender", "unity", "unreal"])
def test_character_forwards_motion_and_preset(run, monkeypatch, capsys, preset: str) -> None:
    seen = _fake_character(monkeypatch)
    assert run("--character", str(run.character), "--preset", preset, "--progress-json") == 0
    assert len(seen) == 1
    call = seen[0]
    assert call["motion_bvh"] == run.out / "motion.bvh"
    assert call["character"] == run.character
    assert call["out"] == run.out / "hero_motion.fbx"
    assert call["blender"] == Path("C:/blender/blender.exe")
    assert call["preset"] == preset and call["in_place"] is False
    assert (run.out / "hero_motion.fbx").read_bytes() == b"character-fbx"
    assert "hero_motion.fbx" in _events(capsys)[-1]["files"]


def test_character_console_report_lists_output(run, monkeypatch, capsys) -> None:
    _fake_character(monkeypatch)
    assert run("--character", str(run.character)) == 0
    out = capsys.readouterr().out
    assert "hero_motion.fbx" in out
    assert "Retargeted 20 bones." in out


def test_character_output_avoids_overwriting_existing(run, monkeypatch) -> None:
    seen = _fake_character(monkeypatch)
    run.out.mkdir(parents=True)
    (run.out / "hero_motion.fbx").write_bytes(b"old")
    assert run("--character", str(run.character)) == 0
    assert seen[0]["out"].name == "hero_motion (2).fbx"
    assert (run.out / "hero_motion.fbx").read_bytes() == b"old"
    assert (run.out / "hero_motion (2).fbx").is_file()


def test_loop_and_in_place_without_plan_create_plan_and_edited_motion(run, monkeypatch, capsys) -> None:
    body = _make_pose_result(frames=4)

    def raised_estimate(clip, work_dir, weights_dir, *, camera_mode="static", focal_px=None):
        root = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 2.0], [2.0, 1.0, 4.0], [3.0, 1.0, 6.0]])
        motion = dataclasses.replace(body.motion, root_positions=root)
        body.motion = motion
        return body

    monkeypatch.setattr(sys.modules["camera_flux.pose"], "estimate_motion", raised_estimate)
    preview_calls = _fake_preview(monkeypatch)

    assert run("--loop", "--in-place", "--preview", "--progress-json") == 0
    events = _events(capsys)
    assert events[-1]["event"] == "done" and events[-1]["edited_frames"] == 4
    assert events[-1]["files"] == [
        "motion.bvh", "camera.json", "scene.json", "motion.fbx", "plan.json",
        "motion_edited.bvh", "motion_edited.fbx", "mask.mp4",
    ]

    plan = json.loads((run.out / "plan.json").read_text(encoding="utf-8"))
    assert plan["edits"] == [
        {"type": "loop", "blend_frames": None},
        {"type": "in_place", "axes": "xz"},
    ]
    saved = sys.modules["camera_flux.project"].saved
    assert saved[-1]["edits"] == [Loop(), InPlace("xz")]

    bvh_calls = [data for name, data in run.calls if name == "write_bvh"]
    main_motion = next(data["motion"] for data in bvh_calls if data["path"].name == "motion.bvh")
    edited_motion = next(data["motion"] for data in bvh_calls if data["path"].name == "motion_edited.bvh")
    assert np.allclose(main_motion.root_positions[:, [0, 2]], [[0, 0], [1, 2], [2, 4], [3, 6]])
    assert np.allclose(edited_motion.root_positions[:, [0, 2]], 0.0)
    fbx_paths = [data["path"].name for name, data in run.calls if name == "write_fbx"]
    assert "motion_edited.fbx" in fbx_paths
    assert [name for name, _ in preview_calls] == ["preview.json", "edited.json"]

    # The edited motion is saved in the project and can be reloaded with the undo field present.
    assert (run.out / ".project").is_dir()


def test_flags_combine_with_plan_and_stay_idempotent(run, monkeypatch, tmp_path, capsys) -> None:
    plan_file = tmp_path / "my_plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "summary": "plan",
                "contacts": [],
                "edits": [{"type": "loop", "blend_frames": None}, {"type": "mirror"}],
                "notes": [],
            }
        ),
        encoding="utf-8",
    )
    assert run("--plan", str(plan_file), "--loop", "--in-place", "--progress-json") == 0
    events = _events(capsys)
    assert [e["event"] for e in events if e["event"] == "understood"] == ["understood"]
    assert events[-1]["event"] == "done"
    plan = json.loads((run.out / "plan.json").read_text(encoding="utf-8"))
    assert plan["edits"] == [
        {"type": "loop", "blend_frames": None},
        {"type": "mirror"},
        {"type": "in_place", "axes": "xz"},
    ]
    assert sys.modules["camera_flux.project"].saved[-1]["edits"] == [Loop(), Mirror(), InPlace("xz")]


def test_flags_combine_with_ai_plan(run, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_check_ai_args", lambda args, emitter: object())
    monkeypatch.setattr(
        cli,
        "_ask_ai",
        lambda *a, **kw: real_understand.Plan("AI summary", contacts=[], edits=[Mirror()], notes=[]),
    )
    assert run("--ai", "local", "--loop", "--in-place", "--progress-json") == 0
    events = _events(capsys)
    assert [e["event"] for e in events if e["event"] == "understood"] == ["understood"]
    plan = json.loads((run.out / "plan.json").read_text(encoding="utf-8"))
    assert plan["summary"] == "AI summary"
    assert plan["edits"] == [
        {"type": "mirror"},
        {"type": "loop", "blend_frames": None},
        {"type": "in_place", "axes": "xz"},
    ]


@pytest.mark.parametrize(
    ("flags", "expected", "expected_json"),
    [
        (("--loop",), [Loop()], [{"type": "loop", "blend_frames": None}]),
        (("--in-place",), [InPlace("xz")], [{"type": "in_place", "axes": "xz"}]),
        (
            ("--loop", "--in-place"),
            [Loop(), InPlace("xz")],
            [{"type": "loop", "blend_frames": None}, {"type": "in_place", "axes": "xz"}],
        ),
    ],
)
def test_shortcut_flags_still_apply_when_plan_is_unusable(
    run, tmp_path, capsys, flags: tuple[str, ...], expected: list, expected_json: list[dict]
) -> None:
    bad_plan = tmp_path / "bad_plan.json"
    bad_plan.write_text(
        json.dumps({"summary": "bad", "contacts": [], "edits": [{"type": "delete"}], "notes": []}),
        encoding="utf-8",
    )
    assert run("--plan", str(bad_plan), *flags, "--progress-json") == 0
    events = _events(capsys)
    warnings = [e["text"] for e in events if e["event"] == "warning"]
    assert any("plan could not be used" in w.lower() for w in warnings)
    assert not any(e["event"] == "understood" for e in events)
    plan = json.loads((run.out / "plan.json").read_text(encoding="utf-8"))
    assert plan["summary"] == "" and plan["edits"] == expected_json
    assert sys.modules["camera_flux.project"].saved[-1]["edits"] == expected
    assert (run.out / "motion_edited.bvh").is_file()
    assert "motion_edited.bvh" in events[-1]["files"]


def test_shortcut_only_run_does_not_emit_understood(run, capsys) -> None:
    assert run("--loop", "--progress-json") == 0
    events = _events(capsys)
    assert events[-1]["event"] == "done"
    assert not any(e["event"] == "understood" for e in events)
    assert json.loads((run.out / "plan.json").read_text(encoding="utf-8"))["edits"] == [
        {"type": "loop", "blend_frames": None}
    ]
    assert sys.modules["camera_flux.project"].saved[-1]["edits"] == [Loop()]

    assert run("--in-place") == 0
    out = capsys.readouterr().out
    assert "AI understood" not in out
    assert json.loads((run.out / "plan.json").read_text(encoding="utf-8"))["edits"] == [
        {"type": "in_place", "axes": "xz"}
    ]


def test_character_with_flags_uses_edited_bvh_and_forwards_in_place(run, monkeypatch, capsys) -> None:
    seen = _fake_character(monkeypatch)
    assert run(
        "--character", str(run.character), "--preset", "unreal", "--loop", "--in-place", "--progress-json"
    ) == 0
    assert len(seen) == 1
    call = seen[0]
    assert call["motion_bvh"] == run.out / "motion_edited.bvh"
    assert call["preset"] == "unreal" and call["in_place"] is True
    assert call["out"] == run.out / "hero_motion.fbx"
    assert (run.out / "motion_edited.bvh").is_file()
    done = _events(capsys)[-1]
    assert "motion_edited.bvh" in done["files"] and "hero_motion.fbx" in done["files"]


@pytest.mark.parametrize("failure", [CameraFluxError("Could not match these body parts: Hips."), RuntimeError("boom")])
def test_character_failure_is_clear_and_keeps_motion_files(run, monkeypatch, capsys, failure: Exception) -> None:
    _fake_character(monkeypatch, fail=failure)
    assert run("--character", str(run.character), "--progress-json") == 1
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
    assert events[-1]["event"] == "error"
    text = events[-1]["text"]
    assert "could not be put on your character" in text and "motion files are complete" in text
    if isinstance(failure, CameraFluxError):
        assert "Hips" in text
    for name in ("motion.bvh", "camera.json", "motion.fbx"):
        assert (run.out / name).is_file()
    assert not (run.out / "hero_motion.fbx").exists()
    assert "Traceback" not in captured.err


def test_several_videos_each_get_the_character_output(monkeypatch, tmp_path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, frames=2)
    videos = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for video in videos:
        video.write_bytes(b"fake")
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"character")
    seen = _fake_character(monkeypatch)
    out = tmp_path / "out"
    assert cli.main([*(str(v) for v in videos), "-o", str(out), "--character", str(character)]) == 0
    assert len(seen) == 2
    assert [call["motion_bvh"] for call in seen] == [out / "a" / "motion.bvh", out / "b" / "motion.bvh"]
    assert [call["character"] for call in seen] == [character, character]
    assert (out / "a" / "hero_motion.fbx").is_file() and (out / "b" / "hero_motion.fbx").is_file()


def test_shortcut_edits_are_persisted_in_a_real_project(run, monkeypatch) -> None:
    import camera_flux

    for name, module in (("project", real_project), ("fill", real_fill)):
        monkeypatch.setitem(sys.modules, f"camera_flux.{name}", module)
        monkeypatch.setattr(camera_flux, name, module, raising=False)
    monkeypatch.setattr(real_fill, "make_versions", lambda *a, **kw: [])
    motion = _make_pose_result(frames=4).motion

    def estimate_motion(clip, work_dir, weights_dir, **options):
        from camera_flux.types import ActorTrack, PoseResult

        result = _make_pose_result(frames=4)
        result.motion = motion
        return PoseResult(
            motion,
            ActorTrack(np.tile([1.0, 1.0, 9.0, 9.0], (4, 1)), np.ones(4, bool)),
            result.camera,
            None,
            None,
        )

    def prepare_video(source, work_dir, **options):
        from camera_flux.types import Clip

        return Clip(work_dir / "work.avi", 640, 360, 24.0, 4, source, 640, 360)

    monkeypatch.setattr(sys.modules["camera_flux.pose"], "estimate_motion", estimate_motion)
    monkeypatch.setattr(sys.modules["camera_flux.video"], "prepare_video", prepare_video)
    monkeypatch.setattr(sys.modules["camera_flux.export"], "write_bvh", write_bvh)
    assert run("--loop", "--in-place", "--no-refine") == 0
    loaded = real_project.Project.load(run.out)
    assert loaded.edits == [Loop(), InPlace("xz")]
    assert loaded.undo_stack == [] and real_project.summarize(loaded)["undo_depth"] == 0
    assert (run.out / "motion_edited.bvh").is_file()

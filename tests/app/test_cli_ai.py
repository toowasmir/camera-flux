"""The optional fill, understanding and edit steps, with fakes injected into sys.modules."""

from __future__ import annotations

import dataclasses
import io
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from camera_flux import cli
from camera_flux.types import CameraFluxError

from test_cli import _install_standins


@dataclass
class Contact:
    joint: str
    start: int
    end: int
    position: Any = None


@dataclass
class Edit:
    kind: str
    value: float = 1.0


@dataclass
class Plan:
    summary: str
    contacts: list = field(default_factory=list)
    edits: list = field(default_factory=list)
    notes: list = field(default_factory=list)


class Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def _fakes(monkeypatch, *, spans=(), edits=(), fill_error=None, ask_error=None, set_up=True):
    log: dict[str, list] = {"fill": [], "ask": [], "edit": []}
    import camera_flux

    def module(name: str, **attrs):
        mod = types.ModuleType(f"camera_flux.{name}")
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, f"camera_flux.{name}", mod)
        parent, _, child = name.rpartition(".")
        target = sys.modules[f"camera_flux.{parent}"] if parent else camera_flux
        monkeypatch.setattr(target, child, mod, raising=False)
        return mod

    def make_versions(motion, confidence, weights_dir, *, contacts=()):
        log["fill"].append({"confidence": confidence, "contacts": list(contacts)})
        if fill_error:
            raise CameraFluxError(fill_error)
        layers = []
        for start, end in spans:  # version 0 is the motion as read, version 1 the chosen AI one
            read, made = (
                types.SimpleNamespace(
                    kind=kind, score=50.0, rotations=motion.rotations[:1], root_positions=motion.root_positions[:1]
                )
                for kind in ("read", "ai")
            )
            layers.append(types.SimpleNamespace(start=start, end=end, chosen=1, versions=[read, made]))
        return layers

    def ask(sheets, motion, request, provider):
        log["ask"].append({"sheets": sheets, "request": request, "provider": provider})
        if ask_error:
            raise CameraFluxError(ask_error)
        return Plan("A jump.", [Contact("LeftFoot", 1, 2)], list(edits), ["No capes."])

    def anchor(plan, motion):
        return [dataclasses.replace(c, position=np.zeros(3)) for c in plan.contacts]

    def apply_edits(motion, wanted, weights_dir):
        log["edit"].append({"edits": list(wanted), "weights_dir": weights_dir})
        return motion

    def get_provider(name, *, model=None, base_url=None):
        if base_url and "127.0.0.1" not in base_url:
            raise CameraFluxError("The local AI address must be on this PC.")
        return types.SimpleNamespace(name=name, label=name.title(), destination=f"{name}.example")

    def plan_to_dict(plan):
        return {
            "summary": plan.summary,
            "contacts": [{"joint": c.joint, "start": c.start, "end": c.end} for c in plan.contacts],
            "edits": [dataclasses.asdict(e) for e in plan.edits],
            "notes": list(plan.notes),
        }

    def plan_from_dict(data, frames):
        if not isinstance(data, dict) or data["contacts"][0]["end"] > frames:
            raise CameraFluxError("The plan file cannot be used.")
        return Plan(data["summary"], [Contact(**c) for c in data["contacts"]], [Edit(**e) for e in data["edits"]], data["notes"])

    def anchor_in_place(plan, motion):
        plan.contacts = anchor(plan, motion)
        return plan.contacts

    module("fill", make_versions=make_versions, Contact=Contact)
    understand = module(
        "understand",
        get_provider=get_provider,
        make_sheets=lambda clip, track: [b"jpeg-one", b"jpeg-two"],
        ask=ask,
        anchor=anchor_in_place,
        plan_to_dict=plan_to_dict,
        plan_from_dict=plan_from_dict,
    )
    understand.__path__ = []
    module("understand.credentials", status=lambda: {"openai": set_up, "chatgpt": {"ready": set_up, "account": ""}})
    module("edit", apply_edits=apply_edits)
    return log


@pytest.fixture
def run(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out = tmp_path / "out"
    calls: list = []
    _install_standins(monkeypatch, calls=calls, frames=4)

    def go(*args: str) -> int:
        return cli.main([str(video), "-o", str(out), *args])

    go.out, go.calls = out, calls
    return go


def _call(calls, name):
    return next(data for n, data in calls if n == name)


@pytest.mark.parametrize(
    ("args", "mode"),
    [((), "auto"), (("--camera", "still"), "static"), (("--camera", "moving"), "background"), (("--handheld",), "background")],
)
def test_camera_choice(run, monkeypatch, args, mode):
    _fakes(monkeypatch)
    assert run(*args) == 0
    assert _call(run.calls, "estimate_motion")["camera_mode"] == mode


def test_fill_runs_by_default_and_names_the_made_seconds(run, monkeypatch, capsys):
    log = _fakes(monkeypatch, spans=[(1, 3)])
    assert run() == 0
    assert log["fill"] == [{"confidence": None, "contacts": []}]
    assert _call(run.calls, "ensure_weights")["fill"] is True
    assert "0.0-0.1 s" in capsys.readouterr().out
    assert not (run.out / "plan.json").exists()


def test_no_fill(run, monkeypatch):
    log = _fakes(monkeypatch)
    assert run("--no-fill") == 0
    assert log["fill"] == []
    assert _call(run.calls, "ensure_weights")["fill"] is False


def test_failed_fill_only_warns(run, monkeypatch, capsys):
    _fakes(monkeypatch, fill_error="no memory for the model")
    assert run() == 0
    assert "no memory for the model" in capsys.readouterr().out
    assert (run.out / "motion.bvh").is_file()


def test_ai_asks_then_fills_and_edits(run, monkeypatch, capsys):
    log = _fakes(monkeypatch, edits=[Edit("mirror")])
    monkeypatch.setattr(sys, "stdin", Tty("y\n"))
    assert run("--ai", "openai", "--request", "mirror it", "--yes") == 0
    assert log["ask"][0]["request"] == "mirror it"
    assert log["ask"][0]["provider"].name == "openai"
    assert log["fill"][0]["contacts"][0].position is not None
    assert log["edit"][0]["edits"] == [Edit("mirror")]
    for name in ("plan.json", "motion_edited.bvh", "motion_edited.fbx"):
        assert (run.out / name).is_file()
    assert (run.out / "ai_sheets" / "sheet_02.jpg").read_bytes() == b"jpeg-two"
    out = capsys.readouterr().out
    assert "2 picture sheet" in out and "openai.example" in out and "No capes." in out


@pytest.mark.parametrize("answer", ["n\n", "\n", ""])
def test_yes_flag_is_not_consent(run, monkeypatch, answer):
    log = _fakes(monkeypatch)
    monkeypatch.setattr(sys, "stdin", Tty(answer))
    assert run("--ai", "openai", "--yes") == 0
    assert log["ask"] == []
    assert not (run.out / "plan.json").exists()


def test_failed_ai_only_warns(run, monkeypatch, capsys):
    _fakes(monkeypatch, ask_error="quota used up")
    monkeypatch.setattr(sys, "stdin", Tty("yes\n"))
    assert run("--ai", "openai") == 0
    assert "quota used up" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "message", "set_up"),
    [
        (("--request", "faster"), "--ai", True),
        (("--ai", "openai"), "not set up", False),
        (("--ai", "chatgpt"), "not set up", False),
        (("--ai", "local", "--ai-url", "http://example.com/v1"), "on this PC", True),
        (("--ai-url", "http://127.0.0.1:1234/v1"), "--ai local", True),
        (("--ai", "openai", "--plan", "p.json"), "not both", True),
        (("--plan", "missing.json"), "Cannot read the plan", True),
    ],
)
def test_impossible_ai_options_fail_before_any_work(run, monkeypatch, capsys, args, message, set_up):
    _fakes(monkeypatch, set_up=set_up)
    monkeypatch.setattr(sys, "stdin", Tty("y\n"))
    assert run(*args) == 1
    assert message in capsys.readouterr().err
    assert run.calls == []


def test_ai_without_terminal_is_refused(run, monkeypatch, capsys):
    log = _fakes(monkeypatch)
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    assert run("--ai", "openai") == 1
    assert "terminal" in capsys.readouterr().err
    assert log["ask"] == []


def test_earlier_plan_is_used_and_nothing_is_sent(run, monkeypatch, tmp_path):
    log = _fakes(monkeypatch)
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "summary": "s",
                "contacts": [{"joint": "LeftFoot", "start": 0, "end": 1}],
                "edits": [{"kind": "speed", "value": 2}],
                "notes": [],
            }
        ),
        encoding="utf-8",
    )
    assert run("--plan", str(plan)) == 0
    assert log["ask"] == []
    assert log["edit"][0]["edits"] == [Edit("speed", 2)]
    assert json.loads((run.out / "plan.json").read_text(encoding="utf-8"))["contacts"][0]["joint"] == "LeftFoot"


@pytest.mark.parametrize(
    ("answer", "asked"),
    [("yes q1\n", 1), ("no q1\n", 0), ("yes\n", 0), ("yes q0\n", 0)],  # an answer to another question
)
def test_window_consent_goes_through_json_and_stdin(run, monkeypatch, capsys, answer, asked):
    log = _fakes(monkeypatch, spans=[(0, 4)], edits=[Edit("mirror")])
    monkeypatch.setattr("secrets.token_hex", lambda n=None: "q1")
    monkeypatch.setattr(sys, "stdin", io.StringIO(answer))
    assert run("--ai", "openai", "--progress-json") == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    by_kind = {e["event"]: e for e in events}
    assert by_kind["consent"] == {
        "event": "consent",
        "id": "q1",
        "provider": "openai",
        "label": "Openai",
        "destination": "openai.example",
        "sheets": ["sheet_01.jpg", "sheet_02.jpg"],
    }
    assert by_kind["filled"]["spans"] == [[0.0, 0.17]]
    assert len(log["ask"]) == asked
    assert ("understood" in by_kind) == bool(asked)
    assert ("edited_frames" in by_kind["done"]) == bool(asked)


def test_plan_for_another_clip_only_warns(run, monkeypatch, tmp_path, capsys):
    log = _fakes(monkeypatch)
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps({"summary": "s", "contacts": [{"joint": "LeftFoot", "start": 0, "end": 900}], "edits": [], "notes": []}),
        encoding="utf-8",
    )
    assert run("--plan", str(plan)) == 0
    assert "cannot be used" in capsys.readouterr().out
    assert log["edit"] == [] and (run.out / "motion.bvh").is_file()


def test_scene_is_redetected_with_ai_contacts(run, monkeypatch):
    import camera_flux.scene as scene_module

    calls = []
    real = scene_module.detect_scene

    def spy(motion, evidence=None, intrinsics=None, *, ai_contacts=()):
        calls.append(list(ai_contacts))
        return real(motion, evidence, intrinsics, ai_contacts=ai_contacts)

    monkeypatch.setattr(scene_module, "detect_scene", spy)
    _fakes(monkeypatch)
    monkeypatch.setattr(sys, "stdin", Tty("y\n"))
    assert run("--ai", "openai", "--request", "mirror") == 0
    assert calls and calls[0] == []
    assert any(len(contacts) == 1 for contacts in calls[1:])
    assert (run.out / "scene.json").is_file()


def test_quality_is_printed_and_sent_with_done(run, monkeypatch, capsys):
    _fakes(monkeypatch)
    assert run() == 0
    assert "87.2 of 100" in capsys.readouterr().out
    assert run("--progress-json") == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert events[-1]["quality"] == 87.2


@pytest.mark.parametrize("error", [RuntimeError("CUDA error"), ValueError("bad shape"), ImportError("no module")])
@pytest.mark.parametrize("step", ["fill", "sheets", "ask", "anchor", "edit"])
def test_a_broken_optional_step_never_costs_the_result(run, monkeypatch, capsys, step, error):
    _fakes(monkeypatch, edits=[Edit("mirror")])
    monkeypatch.setattr(sys, "stdin", Tty("y\n"))

    def broken(*args, **kwargs):
        raise error

    module, name = {"fill": ("fill", "make_versions"), "sheets": ("understand", "make_sheets"), "ask": ("understand", "ask"),
                    "anchor": ("understand", "anchor"), "edit": ("edit", "apply_edits")}[step]
    monkeypatch.setattr(sys.modules[f"camera_flux.{module}"], name, broken)
    assert run("--ai", "openai", "--request", "mirror") == 0
    for file in ("motion.bvh", "motion.fbx", "mask.mp4"):
        assert (run.out / file).is_file()
    captured = capsys.readouterr()
    assert type(error).__name__ in captured.out and "Traceback" not in captured.out
    assert "in broken" in captured.err  # where it happened stays in the log


def test_the_log_of_an_ai_failure_holds_no_secret(run, monkeypatch, capsys):
    key = "-".join(["sk", "secret"])
    _fakes(monkeypatch)
    monkeypatch.setattr(sys, "stdin", Tty("y\n"))

    def broken(*args):
        raise ValueError("header Bearer " + key)  # the source line in the log names no value

    monkeypatch.setattr(sys.modules["camera_flux.understand"], "ask", broken)
    assert run("--ai", "openai") == 0
    captured = capsys.readouterr()
    assert "sk-secret" not in captured.out + captured.err


@pytest.mark.parametrize("step", ["make_versions", "ask"])
def test_cancel_still_stops_in_an_optional_step(run, monkeypatch, step):
    _fakes(monkeypatch)
    monkeypatch.setattr(sys, "stdin", Tty("y\n"))

    def cancelled(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(sys.modules[f"camera_flux.{'fill' if step == 'make_versions' else 'understand'}"], step, cancelled)
    assert run("--ai", "openai") == 130
    assert not (run.out / "motion.bvh").exists()

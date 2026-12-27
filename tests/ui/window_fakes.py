"""Stand-ins for the window tests: results on disk, the project and likeness modules, child processes."""

from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import numpy as np

from test_server import _auth_cookie, _raw_req, _start_test_server


def make_result(root: Path, name: str, *, frames: int = 50, fps: float = 25.0, project: bool = True) -> Path:
    folder = root / name
    (folder / ".preview").mkdir(parents=True)
    (folder / "motion.bvh").write_text(
        f"HIERARCHY\nROOT Hips\n{{\n}}\nMOTION\nFrames: {frames}\nFrame Time: {1 / fps:.8f}\n0 0 0\n", encoding="ascii"
    )
    (folder / "motion.fbx").write_bytes(b"fbx")
    (folder / ".preview" / "preview.json").write_text('{"v": "old"}', encoding="utf-8")
    (folder / ".preview" / "preview.mp4").write_bytes(b"mp4-old")
    if project:
        (folder / ".project").mkdir()
        (folder / ".project" / "project.json").write_text(
            json.dumps({"frames": frames, "fps": fps, "chosen": 1, "edits": []}), encoding="utf-8"
        )
    return folder


class Edit:
    def __init__(self, kind):
        self.kind = kind


def fake_project_modules(monkeypatch) -> None:
    """``camera_flux.project`` reading the small JSON of ``make_result``."""
    import camera_flux
    import camera_flux.quality

    class Project:
        @classmethod
        def load(cls, folder):
            data = json.loads((Path(folder) / ".project" / "project.json").read_text(encoding="utf-8"))
            frames = data["frames"]
            self = cls()
            motion = types.SimpleNamespace(fps=data["fps"], rotations=np.zeros((frames, 1, 3, 3)))
            self.pose = types.SimpleNamespace(
                motion=motion, evidence=object(), camera=types.SimpleNamespace(intrinsics=np.eye(3))
            )
            versions = [types.SimpleNamespace(kind=k, score=s) for k, s in (("read", 40.0), ("ai", 62.3))]
            self.layers = [types.SimpleNamespace(start=5, end=20, chosen=data["chosen"], versions=versions)]
            self.edits = list(data["edits"])
            self.motion = lambda: motion
            return self

    def likeness_detail(project, most=600):
        return {"total": 73.5, "coverage": 0.8, "error": [None, 2.0, 9.0], "worst": [[30, 40]]}

    def summarize(project):
        motion = project.pose.motion
        return {
            "frames": len(motion.rotations), "fps": motion.fps, "edits": project.edits, "scores": {},
            "layers": [{"start": s.start, "end": s.end, "chosen": s.chosen,
                        "versions": [{"kind": v.kind, "score": v.score} for v in s.versions]} for s in project.layers],
        }

    for name, attrs in (("project", {"Project": Project, "summarize": summarize, "likeness_detail": likeness_detail}),):
        module = types.ModuleType(f"camera_flux.{name}")
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, f"camera_flux.{name}", module)
        monkeypatch.setattr(camera_flux, name, module, raising=False)
    monkeypatch.setattr(camera_flux.quality, "measure", lambda motion, span=None: types.SimpleNamespace(total=88.04))


# A change job: ``change.py MODE FOLDER GATE ARGS...``
CHANGE = """
import json, os, sys, time
from pathlib import Path
mode, folder, gate = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
(folder.parent / "change-args.json").write_text(json.dumps(sys.argv[4:]))
if sys.argv[4] == "edits":
    (folder.parent / "change-edits.json").write_text(Path(sys.argv[5]).read_text(encoding="utf-8"))
print(json.dumps({"event": "stage", "stage": 2}), flush=True)
if mode == "half":
    (folder / ".preview" / "preview.json").write_text('{"v": "ha')
    print(json.dumps({"event": "warning", "text": "writing"}), flush=True)
while mode in ("slow", "half") and not gate.exists():
    time.sleep(0.02)
if mode == "fail":
    print(json.dumps({"event": "error", "text": "That did not work."}), flush=True)
    sys.exit(1)
(folder / ".preview" / "preview.json").write_text('{"v": "new"}')
if sys.argv[4] == "edits":
    (folder / ".preview" / "edited.json").write_text('{"v": "edited"}')
    (folder / "motion_edited.bvh").write_text("MOTION\\nFrames: 25\\nFrame Time: 0.04\\n")
data = json.loads((folder / ".project" / "project.json").read_text())
data["chosen"] = 0
(folder / ".project" / "project.json").write_text(json.dumps(data))
print(json.dumps({"event": "done", "files": [], "frames": data["frames"]}), flush=True)
"""

# A make job: ``make.py OUT NAME GATE``; the name of the video decides what happens.
MAKE = """
import json, sys, time
from pathlib import Path
out, name, gate = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
while name.startswith("slow") and not gate.exists():
    time.sleep(0.02)
if name.startswith("fail"):
    print(json.dumps({"event": "error", "text": "Nobody in " + name}), flush=True)
    sys.exit(1)
out.mkdir(parents=True, exist_ok=True)
(out / "motion.bvh").write_text("MOTION\\nFrames: 10\\nFrame Time: 0.04\\n")
print(json.dumps({"event": "done", "files": ["motion.bvh"], "frames": 10, "quality": 90.5,
                  "likeness": {"total": 70.5, "coverage": 0.9}}), flush=True)
"""


class Window:
    def __init__(self, tmp_path: Path, **kwargs):
        self.tmp = tmp_path
        self.root = tmp_path / "output"
        self.gate = tmp_path / "gate"
        self.change_mode = "ok"
        self.commands: list[dict] = []
        (tmp_path / "change.py").write_text(CHANGE, encoding="utf-8")
        (tmp_path / "make.py").write_text(MAKE, encoding="utf-8")

        def make(upload, out_dir, **options):
            self.commands.append({"name": upload.name, "out": out_dir, **options})
            return [sys.executable, str(tmp_path / "make.py"), str(out_dir), upload.name, str(self.gate)]

        def change(folder, args):
            return [sys.executable, str(tmp_path / "change.py"), self.change_mode, str(folder), str(self.gate), *args]

        kwargs.setdefault("child_cmd_builder", make)
        kwargs.setdefault("change_cmd_builder", change)
        self.srv, self.state, _ = _start_test_server(tmp_path, **kwargs)
        self.state._compute_setup = lambda: []
        self.state._setup_cache = []
        self.cookie = _auth_cookie(self.srv, self.state)

    def raw(self, method, path, body=None, **kwargs):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        kwargs.setdefault("cookie", self.cookie)
        status, _, data = _raw_req(self.srv, method, path, body=body, **kwargs)
        return status, data

    def req(self, method, path, body=None):
        status, data = self.raw(method, path, body)
        return status, json.loads(data)

    def get(self, path):
        status, data = self.req("GET", path)
        assert status == 200, data
        return data

    def post(self, path, body):
        return self.req("POST", path, body)

    def upload(self, name: str) -> str:
        status, data = self.req("PUT", f"/api/video?name={name}", b"abc")
        assert status == 200, data
        return data["id"]

    def start(self, video: str, **extra):
        return self.post("/api/start", {"id": video, "start": 0, "duration": 2, **extra})

    def wait(self, until, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.get("/api/state")
            if until(state):
                return state
            time.sleep(0.02)
        raise AssertionError(f"never got there: {state}")

    def finished(self):
        return self.wait(lambda s: s["job"]["state"] != "running")["job"]

    def close(self):
        self.gate.write_text("")
        self.srv.shutdown()
        self.srv.server_close()
        self.state.shutdown()

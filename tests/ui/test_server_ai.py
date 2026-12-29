"""Refused uploads, the character job, and the optional AI in the window server."""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from camera_flux.types import CameraFluxError
from camera_flux.ui import server as ui_server

from test_server import _auth_cookie, _pid_alive, _raw_req, _start_test_server

_BIG = b"0" * (80 * 1024 * 1024)


@pytest.fixture
def window(tmp_path):
    servers = []

    def start(**kwargs):
        srv, state, _ = _start_test_server(tmp_path, **kwargs)
        servers.append((srv, state))
        state._compute_setup = lambda: []
        state._setup_cache = []
        cookie = _auth_cookie(srv, state)

        def req(method, path, body=None):
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            status, _, raw = _raw_req(srv, method, path, cookie=cookie, body=body)
            return status, raw

        return state, req

    yield start
    for srv, state in servers:
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def _wait(req, until, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = json.loads(req("GET", "/api/state")[1])["job"]
        if until(job):
            return job
        time.sleep(0.03)
    raise AssertionError(f"job never got there: {job}")


def _credentials(monkeypatch, **functions):
    module = types.ModuleType("camera_flux.understand.credentials")
    module.__dict__.update(functions)
    parent = types.ModuleType("camera_flux.understand")
    parent.__path__ = []
    parent.credentials = module
    import camera_flux

    monkeypatch.setitem(sys.modules, "camera_flux.understand", parent)
    monkeypatch.setitem(sys.modules, "camera_flux.understand.credentials", module)
    monkeypatch.setattr(camera_flux, "understand", parent, raising=False)


def test_refused_video_is_read_before_the_answer(window, monkeypatch):
    _, req = window()
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(1000, 990, 10))
    status, raw = req("PUT", "/api/video?name=big.mp4", _BIG)
    assert status == 507 and "disk" in json.loads(raw)["error"]


def test_refused_character_is_read_before_the_answer(window):
    _, req = window()
    status, raw = req("PUT", "/api/character?name=big.txt", _BIG)
    assert status == 400 and "character format" in json.loads(raw)["error"]


def test_cancel_stops_the_character_job_and_its_children(window, tmp_path):
    pids = tmp_path / "pids.json"
    standin = tmp_path / "blender_like.py"
    standin.write_text(
        "import json, os, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pids)!r}, 'w').write(json.dumps([os.getpid(), child.pid]))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    state, req = window(
        blender_finder=lambda: Path("blender.exe"),
        character_cmd_builder=lambda *a, **kw: [sys.executable, str(standin)],
    )
    out = tmp_path / "output" / "clip"
    out.mkdir(parents=True)
    (out / "motion.bvh").write_text("bvh", encoding="utf-8")
    state._last_finished_dir = out
    state._job = ui_server.JobState(state="done")
    assert req("PUT", "/api/character?name=hero.fbx", b"x")[0] == 200
    deadline = time.monotonic() + 10
    while not (pids.exists() and pids.read_text().endswith("]")) and time.monotonic() < deadline:
        time.sleep(0.03)
    running = json.loads(pids.read_text())
    assert req("POST", "/api/cancel", {})[0] == 200
    job = _wait(req, lambda j: "character" not in j)
    assert job["state"] == "done"
    deadline = time.monotonic() + 5
    while any(map(_pid_alive, running)) and time.monotonic() < deadline:
        time.sleep(0.03)
    assert not any(map(_pid_alive, running))


def test_character_child_runs_the_real_module_and_reports_errors(window, tmp_path):
    state, req = window(blender_finder=lambda: tmp_path / "no-blender.exe")
    out = tmp_path / "output" / "clip"
    out.mkdir(parents=True)
    (out / "motion.bvh").write_text("bvh", encoding="utf-8")
    state._last_finished_dir = out
    state._job = ui_server.JobState(state="done")
    assert req("PUT", "/api/character?name=hero.fbx", b"x")[0] == 200
    job = _wait(req, lambda j: j["character"]["state"] != "running", 30)
    assert job["character"]["state"] == "failed"
    assert "blender" in job["character"]["error"].lower() and "Traceback" not in job["character"]["error"]


def test_ai_setup_never_returns_the_key(window, monkeypatch):
    stored = {}
    release = threading.Event()

    def save_key(provider, key):
        if key == "bad-key":
            raise CameraFluxError("The key bad-key was refused.")
        stored[provider] = key

    def sign_in(open_browser):
        release.wait(5)
        stored["chatgpt"] = True
        return "someone"

    _credentials(
        monkeypatch,
        status=lambda: {
            "openai": "openai" in stored,
            "chatgpt": {"ready": "chatgpt" in stored, "account": ""},
        },
        save_key=save_key,
        forget=lambda p: (stored.pop(p, None), "Signed out here only.")[1],
        chatgpt_sign_in=sign_in,
    )
    _, req = window()

    def ai(**body):
        status, raw = req("POST", "/api/ai", body) if body else req("GET", "/api/ai")
        return status, json.loads(raw), raw

    assert ai()[1]["providers"] == {"local": False, "chatgpt": False, "openai": False, "gemini": False, "claude": False}
    status, data, raw = ai(action="save", provider="openai", key=" sk-secret ")
    assert status == 200 and stored["openai"] == "sk-secret" and data["providers"]["openai"] is True
    assert b"sk-secret" not in raw + ai()[2] + req("GET", "/api/state")[1]
    status, _, raw = ai(action="save", provider="openai", key="bad-key")
    assert status == 400 and b"bad-key" not in raw

    # Signing in does not block the request; the page polls.
    assert ai(action="sign_in", provider="chatgpt")[1]["signing_in"] is True
    release.set()
    deadline = time.monotonic() + 5
    while ai()[1]["signing_in"] and time.monotonic() < deadline:
        time.sleep(0.03)
    assert ai()[1]["providers"]["chatgpt"] is True

    status, data, _ = ai(action="forget", provider="openai")
    assert status == 200 and data["note"] == "Signed out here only." and "openai" not in stored
    assert ai(action="save", provider="other", key="k")[0] == 400


def test_local_address_is_checked_and_passed_on(window, monkeypatch, tmp_path):
    _credentials(monkeypatch, status=lambda: {})

    def get_provider(name, *, model=None, base_url=None):
        if "127.0.0.1" not in base_url:
            raise CameraFluxError("The local AI address must be on this PC.")

    sys.modules["camera_flux.understand"].get_provider = get_provider
    state, req = window()
    body = {"action": "save", "provider": "local", "key": "http://example.com/v1"}
    assert req("POST", "/api/ai", body)[0] == 400
    body["key"] = "http://127.0.0.1:1234/v1"
    status, raw = req("POST", "/api/ai", body)
    assert status == 200 and json.loads(raw)["providers"]["local"] is True
    video = json.loads(req("PUT", "/api/video?name=clip.mp4", b"abc")[1])["id"]
    command = state._default_child_cmd(
        state._uploads[video], tmp_path, camera="auto", fill=True, request="", ai="local",
        start=0.0, duration=1.0, refiner="guided", focal_mm=None, pass_yes=False,
    )
    assert "--ai-url=http://127.0.0.1:1234/v1" in command


_CHILD = """
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
(out / 'ai_sheets').mkdir(parents=True)
(out / 'ai_sheets' / 'sheet_01.jpg').write_bytes(b'the-picture')
def emit(**e): print(json.dumps(e), flush=True)
emit(event='consent', id='q1', provider='openai', label='OpenAI', destination='api.openai.com', sheets=['sheet_01.jpg', '../motion.bvh'])
answer = sys.stdin.readline().strip()
if answer == 'yes q1':
    emit(event='understood', summary='<b>A jump</b>', notes=['No capes.'])
emit(event='filled', spans=[[0.5, 1.5]])
(out / 'motion.bvh').write_text(answer)
(out / 'motion_edited.fbx').write_bytes(b'e')
emit(event='done', files=[], frames=50, edited_frames=25, quality=87.2)
"""


def _start_ai_job(window, tmp_path, monkeypatch):
    seen = {}
    child = tmp_path / "child.py"
    child.write_text(_CHILD, encoding="utf-8")

    def build(upload, out_dir, **options):
        seen.update(options, out=out_dir)
        return [sys.executable, str(child), str(out_dir)]

    _credentials(monkeypatch, status=lambda: {"openai": True})
    state, req = window(child_cmd_builder=build)
    video = json.loads(req("PUT", "/api/video?name=clip.mp4", b"abc")[1])["id"]
    start = {"id": video, "start": 0, "duration": 2, "camera": "moving", "fill": False, "ai": "openai", "request": "-faster "}
    assert req("POST", "/api/start", start)[0] == 200
    return state, req, seen, start


@pytest.mark.parametrize("send", [True, False])
def test_consent_shows_the_pictures_and_answers_the_child(window, tmp_path, monkeypatch, send):
    state, req, seen, _ = _start_ai_job(window, tmp_path, monkeypatch)
    assert (seen["camera"], seen["fill"], seen["ai"], seen["request"]) == ("moving", False, "openai", "-faster")
    job = _wait(req, lambda j: "consent" in j)
    assert job["consent"] == {
        "id": "q1", "provider": "openai", "label": "OpenAI", "destination": "api.openai.com", "sheets": 1, "request": "-faster"
    }
    assert req("GET", "/api/sheet?n=1") == (200, b"the-picture")
    assert req("GET", "/api/sheet?n=2")[0] == 404 and req("GET", "/api/sheet?n=0")[0] == 404
    # A page that still shows the question of an earlier job must not answer this one.
    for wrong in ({"send": True}, {"send": True, "id": "q0"}):
        assert req("POST", "/api/consent", wrong)[0] == 409
    assert "consent" in json.loads(req("GET", "/api/state")[1])["job"]
    assert req("POST", "/api/consent", {"send": send, "id": "q1"})[0] == 200
    assert req("POST", "/api/consent", {"send": True, "id": "q1"})[0] == 409
    job = _wait(req, lambda j: j["state"] != "running")
    assert job["state"] == "done" and "consent" not in job
    assert (seen["out"] / "motion.bvh").read_text() == ("yes q1" if send else "no q1")
    assert job.get("understood") == ({"summary": "<b>A jump</b>", "notes": ["No capes."]} if send else None)
    assert job["filled"] == [[0.5, 1.5]] and job["quality"] == 87.2
    opened = []
    monkeypatch.setattr(state, "_launch_blender_with_fbx", lambda p, n, f: (opened.append((p.name, n)), (200, {}))[1])
    assert req("POST", "/api/open", {"what": "blender"})[0] == 200
    assert opened == [("motion_edited.fbx", 25)]


def test_cancel_while_the_question_is_open(window, tmp_path, monkeypatch):
    _, req, seen, _ = _start_ai_job(window, tmp_path, monkeypatch)
    _wait(req, lambda j: "consent" in j)
    assert req("POST", "/api/cancel", {})[0] == 200
    job = _wait(req, lambda j: j["state"] != "running")
    assert job["state"] == "cancelled" and "consent" not in job


def test_ai_needs_setup_and_the_command_carries_the_options(window, tmp_path, monkeypatch):
    _credentials(monkeypatch, status=lambda: {"openai": False})
    state, req = window()
    video = json.loads(req("PUT", "/api/video?name=clip.mp4", b"abc")[1])["id"]
    assert req("POST", "/api/start", {"id": video, "ai": "openai"})[0] == 400
    assert req("POST", "/api/start", {"id": video, "camera": "drone"})[0] == 400
    upload = state._uploads[video]
    common = dict(start=0.0, duration=1.0, refiner="guided", focal_mm=None, pass_yes=False)
    command = state._default_child_cmd(upload, tmp_path, camera="auto", fill=True, request="", ai=None, **common)
    assert command[command.index("--camera") + 1] == "auto"
    assert "--no-fill" not in command and "--ai" not in command
    command = state._default_child_cmd(upload, tmp_path, camera="still", fill=False, request="-x", ai="local", **common)
    assert "--no-fill" in command and "--request=-x" in command and command[command.index("--ai") + 1] == "local"


def test_filling_switched_off_needs_no_fill_licence(window, tmp_path):
    state, req = window(child_cmd_builder=lambda *a, **k: [sys.executable, "-c", "pass"])
    state._setup_cache = [{"name": "k", "licence": "x", "url": "u", "size": 1, "optional": False, "fill": True}]
    video = json.loads(req("PUT", "/api/video?name=clip.mp4", b"abc")[1])["id"]
    assert req("POST", "/api/start", {"id": video})[0] == 409
    assert req("POST", "/api/start", {"id": video, "fill": False})[0] == 200


@pytest.mark.parametrize(("edited", "frames"), [(True, 25), (False, 50)])
def test_the_character_opens_with_the_length_of_the_motion_it_got(window, tmp_path, monkeypatch, edited, frames):
    standin = tmp_path / "character.py"
    standin.write_text("import sys\nopen(sys.argv[1], 'w').write('x')\n", encoding="utf-8")
    used = []

    def character_cmd(motion, character, out, blender, **options):
        used.append(motion.name)
        return [sys.executable, str(standin), str(out)]

    state, req = window(blender_finder=lambda: Path("blender.exe"), character_cmd_builder=character_cmd)
    out = tmp_path / "output" / "clip"
    out.mkdir(parents=True)
    (out / "motion.bvh").write_text("bvh", encoding="utf-8")
    if edited:
        (out / "motion_edited.bvh").write_text("bvh", encoding="utf-8")
    state._last_finished_dir, state._last_finished_frames = out, 50
    state._last_finished_edited_frames = 25 if edited else None
    state._job = ui_server.JobState(state="done")
    assert req("PUT", "/api/character?name=hero.fbx", b"x")[0] == 200
    _wait(req, lambda j: j["character"]["state"] == "done")
    opened = []
    monkeypatch.setattr(state, "_launch_blender_with_fbx", lambda p, n, f: (opened.append(n), (200, {}))[1])
    assert req("POST", "/api/open", {"what": "character"})[0] == 200
    assert used == ["motion_edited.bvh" if edited else "motion.bvh"] and opened == [frames]

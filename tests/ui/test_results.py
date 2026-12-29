"""Earlier results, the project of a result and the three changes."""

from __future__ import annotations

import json
import os
import socket
import sys
import time

import pytest

from window_fakes import Window, fake_project_modules, make_result


@pytest.fixture
def window(tmp_path, monkeypatch):
    fake_project_modules(monkeypatch)
    made = []

    def start(**kwargs):
        made.append(Window(tmp_path, **kwargs))
        return made[-1]

    yield start
    for w in made:
        w.close()


def _age(folder, seconds):
    stamp = 1_700_000_000 + seconds
    os.utime(folder / "motion.bvh", (stamp, stamp))


def _junction(link, target):
    if sys.platform != "win32":
        os.symlink(target, link, target_is_directory=True)
    else:
        import _winapi

        _winapi.CreateJunction(str(target), str(link))


def test_results_lists_finished_folders_only(window, tmp_path):
    w = window()
    _age(make_result(w.root, "old", project=False, frames=75), 0)
    _age(make_result(w.root, "new şğ"), 100)
    make_result(w.root, ".hidden")
    (w.root / "empty").mkdir()
    outside = make_result(tmp_path / "elsewhere", "secret")
    _junction(w.root / "linked", outside)
    results = w.get("/api/results")
    assert [r["id"] for r in results] == ["new şğ", "old"]
    assert results[1] == {
        "id": "old", "name": "old", "created": pytest.approx(results[1]["created"]),
        "frames": 75, "fps": 25.0, "seconds": 3.0, "editable": False,
    }
    assert results[0]["editable"] is True and results[0]["created"] > 1_000_000_000


def test_open_an_older_result_without_running_anything(window, tmp_path):
    def never(*a, **kw):
        raise AssertionError("must not run")

    w = window(child_cmd_builder=never, change_cmd_builder=never)
    folder = make_result(w.root, "old", project=False, frames=75)
    (folder / "hero_motion.fbx").write_bytes(b"x")
    w.upload("other.mp4")
    status, job = w.post("/api/result", {"id": "old"})
    assert status == 200, job
    assert (job["state"], job["kind"], job["frames"], job["error"]) == ("done", "make", 75, None)
    files = {f["name"]: f.get("character", False) for f in job["files"]}
    assert files == {"hero_motion.fbx": True, "motion.bvh": False, "motion.fbx": False}
    state = w.get("/api/state")
    assert state["job"]["state"] == "done" and state["video"] is None
    assert w.raw("GET", "/api/preview.json") == (200, b'{"v": "old"}')
    assert w.raw("GET", "/api/project")[0] == 404
    assert w.post("/api/project/choose", {"layer": 0, "version": 0})[0] == 404


@pytest.mark.parametrize("body", [{}, {"id": 5}, {"id": "nothing"}, {"id": "../old"}, {"id": "old/"}, {"id": "linked"}, {"id": ["old"]}])
def test_only_a_listed_id_is_opened(window, tmp_path, body):
    w = window()
    make_result(w.root, "old")
    _junction(w.root / "linked", make_result(tmp_path / "elsewhere", "secret"))
    assert w.post("/api/result", body)[0] == 404
    assert w.get("/api/state")["job"] is None


def test_new_requests_need_cookie_and_origin(window):
    w = window()
    make_result(w.root, "old")
    for path in ("/api/results", "/api/project", "/api/edited.json"):
        assert w.raw("GET", path, cookie=None)[0] == 403
    for path in ("/api/result", "/api/project/choose", "/api/project/redo", "/api/project/edits", "/api/project/undo", "/api/queue/remove"):
        assert w.raw("POST", path, {"id": "old"}, headers={"Origin": "http://evil.example"})[0] == 403
        assert w.raw("POST", path, b"[1", headers={"Content-Type": "application/json"})[0] == 400
        assert w.raw("POST", path, b"[" * 100_000)[0] == 400


def test_new_static_files_are_allowed(window):
    from camera_flux.ui.server import STATIC_FILES

    assert STATIC_FILES["/studio.js"][0] == "studio.js" and STATIC_FILES["/library.js"][0] == "library.js"


def _open(w, **kwargs):
    folder = make_result(w.root, "clip", **kwargs)
    assert w.post("/api/result", {"id": "clip"})[0] == 200
    return folder


def test_project_view(window):
    w = window()
    _open(w)
    view = w.get("/api/project")
    assert (view["fps"], view["frames"], view["quality"], view["edits"]) == (25.0, 50, 88.0, [])
    assert view["layers"] == [
        {"start": 5, "end": 20, "chosen": 1, "versions": [{"kind": "read", "score": 40.0}, {"kind": "ai", "score": 62.3}]}
    ]
    likeness = view["likeness"]
    assert (likeness["total"], likeness["coverage"], likeness["worst"]) == (73.5, 0.8, [[30, 40]])
    assert likeness["error"] == [None, 2.0, 9.0]


def test_choose_runs_the_project_command_and_raises_the_revision(window):
    w = window()
    _open(w)
    before = w.get("/api/state")["job"]
    status, job = w.post("/api/project/choose", {"layer": 0, "version": 0})
    assert status == 200, job
    assert job["kind"] == "change" and job["state"] == "running"
    done = w.finished()
    assert done["state"] == "done" and done["revision"] > before["revision"]
    assert done["frames"] == 50 and done["quality"] == 88.0
    assert json.loads((w.root / "change-args.json").read_text()) == ["choose", "0", "0"]
    assert w.get("/api/project")["layers"][0]["chosen"] == 0
    assert w.raw("GET", "/api/preview.json")[1] == b'{"v": "new"}'


def test_redo_sends_frames(window):
    w = window()
    _open(w)
    assert w.post("/api/project/redo", {"start": 5, "end": 30, "whole_body": True})[0] == 200
    w.finished()
    assert json.loads((w.root / "change-args.json").read_text()) == ["redo", "5", "30", "--frames", f"--weights={w.state.weights_dir}", "--whole-body"]


def test_edits_go_in_the_form_of_a_plan_and_edited_json_appears(window):
    w = window()
    _open(w)
    assert w.raw("GET", "/api/edited.json")[0] == 404
    edits = [{"type": "mirror"}, {"type": "speed", "factor": 2, "start": None, "end": None}]
    status, job = w.post("/api/project/edits", {"edits": edits})
    assert status == 200, job
    done = w.finished()
    assert done["state"] == "done", done
    sent = json.loads((w.root / "change-edits.json").read_text())
    assert set(sent) == {"summary", "contacts", "edits", "notes"} and len(sent["edits"]) == 2
    assert w.raw("GET", "/api/edited.json") == (200, b'{"v": "edited"}')
    assert "motion_edited.bvh" in [f["name"] for f in done["files"]]
    assert not list(w.state.temp_dir.glob("edits-*"))


def test_undo_runs_the_project_command(window):
    w = window()
    _open(w)
    status, job = w.post("/api/project/undo", {})
    assert status == 200, job
    assert job["kind"] == "change" and job["state"] == "running"
    done = w.finished()
    assert done["state"] == "done"
    assert json.loads((w.root / "change-args.json").read_text()) == ["undo"]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("choose", {"layer": 1, "version": 0}),
        ("choose", {"layer": 0, "version": 2}),
        ("choose", {"layer": -1, "version": 0}),
        ("choose", {"layer": "0", "version": 0}),
        ("choose", {"layer": True, "version": 0}),
        ("choose", {"layer": 0.5, "version": 0}),
        ("choose", {}),
        ("redo", {"start": 10, "end": 10}),
        ("redo", {"start": -1, "end": 10}),
        ("redo", {"start": 0, "end": 51}),
        ("redo", {"start": 0, "end": 1e400}),
        ("redo", {"start": 0, "end": 10, "whole_body": "yes"}),
        ("edits", {}),
        ("edits", {"edits": "mirror"}),
        ("edits", {"edits": [{"type": "explode"}]}),
        ("edits", {"edits": [{"type": "trim", "start": 0, "end": 999}]}),
    ],
)
def test_wrong_changes_are_refused(window, path, body):
    w = window()
    _open(w)
    status, answer = w.post(f"/api/project/{path}", body)
    assert status == 400 and answer["error"], answer
    assert w.get("/api/state")["job"]["kind"] == "make"


@pytest.mark.parametrize("how", ["fail", "cancel"])
def test_a_failed_or_cancelled_change_keeps_the_result(window, how):
    w = window(cancel_grace_s=0.2)
    _open(w)
    revision = w.get("/api/state")["job"]["revision"]
    w.change_mode = "fail" if how == "fail" else "slow"
    assert w.post("/api/project/choose", {"layer": 0, "version": 0})[0] == 200
    if how == "cancel":
        w.post("/api/cancel", {})
    job = w.finished()
    assert job["state"] == ("failed" if how == "fail" else "cancelled")
    assert (job["kind"], job["frames"], job["revision"], job["quality"]) == ("change", 50, revision, 88.0)
    assert [f["name"] for f in job["files"]] == ["motion.bvh", "motion.fbx"]
    assert w.get("/api/project")["layers"][0]["chosen"] == 1
    assert w.raw("GET", "/api/preview.json")[1] == b'{"v": "old"}'
    w.change_mode = "ok"  # and the next change works from here
    assert w.post("/api/project/choose", {"layer": 0, "version": 0})[0] == 200
    assert w.finished()["state"] == "done"


def test_while_a_change_is_written_the_old_files_are_served(window):
    w = window()
    _open(w)
    w.change_mode = "half"
    assert w.post("/api/project/choose", {"layer": 0, "version": 0})[0] == 200
    w.wait(lambda s: s["job"]["warnings"])
    assert w.raw("GET", "/api/preview.json")[1] == b'{"v": "old"}'
    assert w.get("/api/project")["layers"][0]["chosen"] == 1
    assert w.get("/api/results")[0]["editable"] is True
    for path, body in (("/api/result", {"id": "clip"}), ("/api/project/redo", {"start": 0, "end": 5})):
        assert w.post(path, body)[0] == 409
    w.gate.write_text("")
    assert w.finished()["state"] == "done"
    assert w.raw("GET", "/api/preview.json")[1] == b'{"v": "new"}'


def test_character_on_an_older_result_and_after_a_failed_change(window, tmp_path):
    standin = tmp_path / "character.py"
    standin.write_text("import sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_bytes(b'x')\n", encoding="utf-8")
    w = window(
        blender_finder=lambda: tmp_path / "blender.exe",
        character_cmd_builder=lambda bvh, character, out, blender, **options: [sys.executable, str(standin), str(out)],
    )
    folder = _open(w)
    w.change_mode = "fail"
    w.post("/api/project/choose", {"layer": 0, "version": 0})
    w.finished()
    assert w.raw("PUT", "/api/character?name=hero.fbx", b"x")[0] == 200
    job = w.wait(lambda s: s["job"]["character"]["state"] != "running")["job"]
    assert job["character"]["state"] == "done", job
    assert (folder / "hero_motion.fbx").is_file()


def test_hostile_events_do_not_leave_the_job_running(window, tmp_path):
    script = tmp_path / "odd.py"
    script.write_text(
        "print('{\"event\": \"stage\", \"stage\": \"x\"}')\n"
        "print('{\"event\": \"done\", \"frames\": 3, \"quality\": NaN, \"likeness\": {\"total\": \"a\"}}')\n",
        encoding="utf-8",
    )
    w = window(child_cmd_builder=lambda *a, **kw: [sys.executable, str(script)])
    w.start(w.upload("a.mp4"))
    job = w.finished()
    assert job["state"] == "done" and "quality" not in job and "likeness" not in job


@pytest.mark.parametrize(
    ("request_line", "extra", "status"),
    [
        ("POST /api/cancel", "Origin: http://evil.example", 403),
        ("PUT /api/video?name=a.mp4", "Origin: http://evil.example", 403),
        ("POST /api/nothing", "", 404),
    ],
)
def test_a_refusal_waits_for_the_body(window, request_line, extra, status):
    """Closing with an unread body resets the connection on Windows, and the answer is lost."""
    w = window()
    head = [f"{request_line} HTTP/1.1", f"Host: {w.srv.expected_host}", "Content-Length: 5",
            f"Cookie: {w.state.cookie_name}={w.cookie}", extra]
    with socket.create_connection(("127.0.0.1", w.srv.port), timeout=10) as conn:
        conn.sendall(("\r\n".join(x for x in head if x) + "\r\n\r\n").encode())
        time.sleep(0.3)  # a slow sender: the body comes after the headers
        conn.sendall(b"12345")
        assert conn.recv(100).startswith(f"HTTP/1.1 {status} ".encode())

"""CPU tests for camera_flux.ui.server using stand-in child processes."""

from __future__ import annotations

import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
import urllib.parse
from pathlib import Path

import pytest

from camera_flux.types import CameraFluxError
from camera_flux.ui import server as ui_server


def _start_test_server(tmp_path: Path, **state_kwargs):
    out_root = state_kwargs.pop("output_root", tmp_path / "output")
    weights_dir = state_kwargs.pop("weights_dir", tmp_path / "weights")
    state = ui_server.AppState(
        repo_root=tmp_path,
        output_root=out_root,
        weights_dir=weights_dir,
        video_prober=state_kwargs.pop("video_prober", lambda p: (640, 360, 25.0, 50, 2.0)),
        blender_finder=state_kwargs.pop("blender_finder", lambda: None),
        **state_kwargs,
    )
    srv = ui_server.CameraFluxHTTPServer(state, port=0)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return srv, state, thread


def _raw_req(
    srv: ui_server.CameraFluxHTTPServer,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    cookie: str | None = None,
):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
    hdrs = {"Host": srv.expected_host}
    if cookie:
        hdrs["Cookie"] = f"{srv.app_state.cookie_name}={cookie}"
    if headers:
        hdrs.update(headers)
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    resp_headers = dict(resp.getheaders())
    status = resp.status
    conn.close()
    return status, resp_headers, data


def _auth_cookie(srv: ui_server.CameraFluxHTTPServer, state: ui_server.AppState) -> str:
    status, headers, _ = _raw_req(srv, "GET", f"/?key={state.initial_key}")
    assert status == 302
    set_cookie = headers["Set-Cookie"]
    assert f"cf_session_{srv.port}=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=Strict" in set_cookie
    # One-time key must be invalid on reuse.
    st2, _, _ = _raw_req(srv, "GET", f"/?key={state.initial_key}")
    assert st2 == 403
    return state.cookie_token


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_security_host_key_origin_headers_and_static_allowlist(tmp_path: Path) -> None:
    srv, state, _ = _start_test_server(tmp_path)
    try:
        st, _, _ = _raw_req(srv, "GET", "/api/state")
        assert st == 403
        st, _, _ = _raw_req(srv, "GET", "/?key=wrong")
        assert st == 403

        cookie = _auth_cookie(srv, state)

        st, _, _ = _raw_req(srv, "GET", "/api/state", cookie=cookie, headers={"Host": "evil.example"})
        assert st == 403

        st, _, _ = _raw_req(
            srv,
            "POST",
            "/api/cancel",
            cookie=cookie,
            body=b"{}",
            headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
        )
        assert st == 403

        st, hdrs, body = _raw_req(srv, "GET", "/app.js", cookie=cookie)
        assert st == 200
        assert "javascript" in hdrs["Content-Type"]
        assert "default-src 'self'" in hdrs["Content-Security-Policy"]
        assert "blob:" in hdrs["Content-Security-Policy"]
        assert hdrs["X-Content-Type-Options"] == "nosniff"
        assert hdrs["Cache-Control"] == "no-store"
        assert hdrs["Referrer-Policy"] == "no-referrer"
        assert hdrs["Cross-Origin-Resource-Policy"] == "same-origin"
        assert len(body) > 0

        for bad_path in (
            "/../cli.py",
            "/..%2f..%2fcli.py",
            "/%2e%2e/server.py",
            "/C:/Windows/win.ini",
            "/api/../../cli.py",
        ):
            st, _, _ = _raw_req(srv, "GET", bad_path, cookie=cookie)
            assert st == 404, f"Expected 404 for {bad_path}, got {st}"
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def test_sanitize_filename_leading_dots_and_unique_output_dir(tmp_path: Path) -> None:
    assert ui_server.sanitize_filename("../../evil.mp4") == "evil.mp4"
    assert ui_server.sanitize_filename(".ui-x.mp4") == "ui-x.mp4"
    assert ui_server.sanitize_filename("...hidden.mov") == "hidden.mov"
    assert ui_server.sanitize_filename(r"C:\Windows\System32\CON.mp4") == "_CON.mp4"
    assert ui_server.sanitize_filename("aux.mov") == "_aux.mov"
    assert ui_server.sanitize_filename("şarkı ğüç İ.mp4...") == "şarkı ğüç İ.mp4"
    assert len(ui_server.sanitize_filename("a" * 200 + ".mp4")) <= 125

    out_root = tmp_path / "out"
    d1 = ui_server.unique_output_dir(out_root, "dans şarkı.mp4")
    assert d1.name == "dans şarkı"
    d1.mkdir(parents=True)
    d2 = ui_server.unique_output_dir(out_root, "dans şarkı.mp4")
    assert d2.name == "dans şarkı (2)"


def test_single_instance_lock_and_stale_cleanup(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    srv, state, _ = _start_test_server(tmp_path, output_root=out_root)
    try:
        assert state.lock_path.is_file()
        # Live instance returns a fresh one-time key URL.
        url = ui_server.try_existing_instance(out_root)
        assert url is not None and f"127.0.0.1:{srv.port}/?key=" in url
        key = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["key"][0]
        assert key != state.initial_key
        st, _, _ = _raw_req(srv, "GET", f"/?key={key}")
        assert st == 302
        st2, _, _ = _raw_req(srv, "GET", f"/?key={key}")
        assert st2 == 403
        # Live temp_dir must never be removed by starting a second AppState.
        assert state.temp_dir.is_dir()
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()
    assert not state.lock_path.exists()

    # Stale lock cleans up recorded temp_dir, job leftovers, and Blender start script inside allowed roots.
    stale_temp = out_root / ".ui-crashed"
    stale_temp.mkdir(parents=True)
    (stale_temp / "left.mp4").write_bytes(b"x")
    stale_job = out_root / "old_job"
    (stale_job / ".work-abc").mkdir(parents=True)
    (stale_job / ".mask.123.tmp.mp4").write_bytes(b"x")
    (stale_job / ".preview").mkdir()
    (stale_job / ".preview" / ".preview.123.tmp.mp4").write_bytes(b"x")
    (stale_job / "motion.bvh").write_text("keep", encoding="utf-8")
    # Valid Blender script in system temp dir is deleted; outside script and wrong name are kept.
    import tempfile

    sys_temp = Path(tempfile.gettempdir())
    stale_script = sys_temp / "camera_flux_open_staletest123.py"
    stale_script.write_text("pass", encoding="utf-8")
    outside_dir = tmp_path / ".ui-outside"
    outside_dir.mkdir()
    outside_script = tmp_path / "camera_flux_open_outside.py"
    outside_script.write_text("pass", encoding="utf-8")
    bad_name_script = sys_temp / "unrelated_keep_me.py"
    bad_name_script.write_text("pass", encoding="utf-8")

    # Non-UTF-8 / damaged lock file is safely ignored.
    (out_root / ui_server.LOCK_FILENAME).write_bytes(b"\xff\xfe\x00not-utf8")
    assert ui_server._read_lock_file(out_root) is None

    (out_root / ui_server.LOCK_FILENAME).write_text(
        json.dumps(
            {
                "pid": 99999999,
                "port": 1,
                "secret": "dead",
                "temp_dir": str(stale_temp),
                "job_dir": str(stale_job),
                "blender_scripts": [str(stale_script), str(outside_script), str(bad_name_script)],
            }
        ),
        encoding="utf-8",
    )
    assert ui_server.try_existing_instance(out_root) is None
    assert not stale_temp.exists()
    assert not (stale_job / ".work-abc").exists()
    assert not (stale_job / ".mask.123.tmp.mp4").exists()
    assert not (stale_job / ".preview" / ".preview.123.tmp.mp4").exists()
    assert (stale_job / "motion.bvh").is_file()
    assert not stale_script.exists()
    assert outside_script.is_file()
    assert bad_name_script.is_file()
    assert not (out_root / ui_server.LOCK_FILENAME).exists()

    # Path outside output_root in lock file is never deleted.
    (out_root / ui_server.LOCK_FILENAME).write_text(
        json.dumps({"pid": 99999999, "port": 1, "secret": "dead", "temp_dir": str(outside_dir)}),
        encoding="utf-8",
    )
    assert ui_server.try_existing_instance(out_root) is None
    assert outside_dir.is_dir()
    bad_name_script.unlink(missing_ok=True)


def test_two_real_processes_race_ten_rounds(tmp_path: Path) -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    worker = tmp_path / "race_worker.py"
    worker.write_text(
        "import json, sys, threading, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        "from camera_flux.ui.server import AppState, InstanceLock, CameraFluxHTTPServer, wait_for_existing_instance\n"
        "out_root = Path(sys.argv[1])\n"
        "lock = InstanceLock(out_root)\n"
        "if not lock.try_acquire():\n"
        "    url = wait_for_existing_instance(out_root, timeout_s=5.0)\n"
        "    print(json.dumps({'role': 'loser', 'url': url}), flush=True)\n"
        "    raise SystemExit(0 if url else 2)\n"
        "state = AppState(repo_root=out_root.parent, output_root=out_root, weights_dir=out_root / 'w', instance_lock=lock)\n"
        "srv = CameraFluxHTTPServer(state, port=0)\n"
        "threading.Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True).start()\n"
        "print(json.dumps({'role': 'winner', 'port': srv.port, 'temp_dir': str(state.temp_dir)}), flush=True)\n"
        "time.sleep(0.8)\n"
        "temp_ok = state.temp_dir.is_dir()\n"
        "lock_ok = state.lock_path.is_file()\n"
        "srv.shutdown(); srv.server_close(); state.shutdown()\n"
        "print(json.dumps({'temp_ok': temp_ok, 'lock_ok': lock_ok, 'lock_gone': not state.lock_path.exists()}), flush=True)\n",
        encoding="utf-8",
    )

    for rnd in range(10):
        out_root = tmp_path / f"race_{rnd}"
        p1 = subprocess.Popen([sys.executable, str(worker), str(out_root)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p2 = subprocess.Popen([sys.executable, str(worker), str(out_root)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        o1, e1 = p1.communicate(timeout=15)
        o2, e2 = p2.communicate(timeout=15)
        assert p1.returncode == 0, f"round {rnd} p1 rc={p1.returncode} out={o1} err={e1}"
        assert p2.returncode == 0, f"round {rnd} p2 rc={p2.returncode} out={o2} err={e2}"
        r1 = [json.loads(ln) for ln in o1.splitlines() if ln.strip()]
        r2 = [json.loads(ln) for ln in o2.splitlines() if ln.strip()]
        roles = sorted([r1[0]["role"], r2[0]["role"]])
        assert roles == ["loser", "winner"], f"round {rnd}: {roles} | {o1} | {o2}"
        winner_lines = r1 if r1[0]["role"] == "winner" else r2
        loser_lines = r2 if r1[0]["role"] == "winner" else r1
        assert f"127.0.0.1:{winner_lines[0]['port']}/?key=" in loser_lines[0]["url"]
        assert winner_lines[1] == {"temp_ok": True, "lock_ok": True, "lock_gone": True}


def test_used_key_with_valid_cookie_and_malformed_foreign_cookies(tmp_path: Path) -> None:
    srv, state, _ = _start_test_server(tmp_path)
    try:
        cookie = _auth_cookie(srv, state)
        # Reusing the spent key WITH a valid cookie redirects to /, not 403.
        st, hdrs, _ = _raw_req(srv, "GET", f"/?key={state.initial_key}", cookie=cookie)
        assert st == 302 and hdrs["Location"] == "/"

        # Malformed/foreign cookies on 127.0.0.1 must not break our cookie check.
        messy_cookie = f'broken=[bad; json={{"a":1}}; {state.cookie_name}={cookie}; trailing'
        st, _, _ = _raw_req(srv, "GET", "/api/state", headers={"Cookie": messy_cookie})
        assert st == 200
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def test_shutdown_only_removes_own_lock_file(tmp_path: Path) -> None:
    srv, state, _ = _start_test_server(tmp_path)
    try:
        # Simulate another process replacing the lock file secret.
        state.lock_path.write_text(json.dumps({"pid": 1, "port": 1, "secret": "other"}), encoding="utf-8")
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()
    assert state.lock_path.is_file()


def test_idle_timeout_with_fake_clock(tmp_path: Path) -> None:
    now = [100.0]
    state = ui_server.AppState(
        repo_root=tmp_path,
        output_root=tmp_path / "output",
        weights_dir=tmp_path / "weights",
        clock=lambda: now[0],
    )
    try:
        now[0] = 699.0
        assert not state.is_idle_expired()
        now[0] = 700.0
        assert state.is_idle_expired()
        state.touch()
        now[0] = 1299.0
        assert not state.is_idle_expired()
        # Running job prevents idle exit.
        state._job = ui_server.JobState(state="running", stage_started_at=now[0])
        now[0] = 5000.0
        assert not state.is_idle_expired()
        # Running character retarget also prevents idle exit.
        state._job = ui_server.JobState(
            state="done", character={"state": "running", "name": "hero.fbx", "file": None, "error": None}
        )
        assert not state.is_idle_expired()
    finally:
        state.shutdown()


def test_upload_cleanup_broken_upload_and_full_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv, state, _ = _start_test_server(tmp_path)
    try:
        cookie = _auth_cookie(srv, state)
        name = "oyuncu şğİ dans.mp4"
        encoded = urllib.parse.quote(name)

        st, _, raw = _raw_req(
            srv, "PUT", f"/api/video?name={encoded}", cookie=cookie, body=b"0123456789" * 10
        )
        assert st == 200
        info1 = json.loads(raw.decode("utf-8"))
        assert info1["name"] == name
        first_path = state._uploads[info1["id"]].path
        assert first_path.is_file()

        # Uploading a second video while idle deletes the previous upload.
        st, _, raw2 = _raw_req(
            srv, "PUT", "/api/video?name=second.mp4", cookie=cookie, body=b"abcdefghij" * 5
        )
        assert st == 200
        assert not first_path.exists()

        # Broken upload leaves no partial file behind.
        before = set(state.temp_dir.iterdir())
        with pytest.raises(ValueError, match="interrupted"):
            state.save_upload("broken.mp4", io.BytesIO(b"short"), 1000)
        assert set(state.temp_dir.iterdir()) == before

        # Full disk returns 507 and leaves no file behind.
        monkeypatch.setattr(
            shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(1000, 990, 10)
        )
        st, _, _ = _raw_req(srv, "PUT", "/api/video?name=big.mp4", cookie=cookie, body=b"x" * 100)
        assert st == 507
        assert set(state.temp_dir.iterdir()) == before
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def test_keepalive_second_request_after_cancel(tmp_path: Path) -> None:
    child = tmp_path / "slow.py"
    child.write_text("import time; time.sleep(60)\n", encoding="utf-8")
    srv, state, _ = _start_test_server(
        tmp_path,
        cancel_grace_s=0.3,
        child_cmd_builder=lambda *a, **kw: [sys.executable, str(child)],
    )
    try:
        state._compute_setup = lambda: []  # type: ignore[method-assign]
        state._setup_cache = []
        cookie = _auth_cookie(srv, state)
        _, _, raw = _raw_req(srv, "PUT", "/api/video?name=clip.mp4", cookie=cookie, body=b"abc")
        vid = json.loads(raw)["id"]
        st, _, _ = _raw_req(
            srv, "POST", "/api/start", cookie=cookie,
            body=json.dumps({"id": vid, "start": 0, "duration": 2}).encode(),
        )
        assert st == 200

        # Same keep-alive HTTPConnection sends cancel then state (must NOT get 501).
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
        hdrs = {
            "Host": srv.expected_host,
            "Cookie": f"{state.cookie_name}={cookie}",
            "Content-Type": "application/json",
        }
        conn.request("POST", "/api/cancel", body=b"{}", headers=hdrs)
        r1 = conn.getresponse()
        r1.read()
        assert r1.status == 200
        conn.request("GET", "/api/state", headers=hdrs)
        r2 = conn.getresponse()
        body2 = r2.read()
        conn.close()
        assert r2.status == 200
        assert "job" in json.loads(body2)
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def test_yes_only_when_accepted_setup_refreshed_and_reload_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_pass_yes: list[bool] = []
    script = tmp_path / "standin.py"
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "mode, out = sys.argv[1], Path(sys.argv[2])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / '.work-tmp').mkdir(exist_ok=True)\n"
        "if mode == 'ok':\n"
        "    print(json.dumps({'event': 'stage', 'stage': 1}), flush=True)\n"
        "    (out / 'motion.bvh').write_text('bvh', encoding='utf-8')\n"
        "    print(json.dumps({'event': 'done', 'files': ['motion.bvh'], 'frames': 10}), flush=True)\n"
        "else:\n"
        "    print('Missing weights', file=sys.stderr, flush=True)\n"
        "    sys.exit(1)\n",
        encoding="utf-8",
    )
    mode = ["fail"]
    setup_calls = [0]

    def builder(upload, out_dir, **kwargs):
        seen_pass_yes.append(kwargs["pass_yes"])
        return [sys.executable, str(script), mode[0], str(out_dir)]

    srv, state, _ = _start_test_server(tmp_path, child_cmd_builder=builder)
    try:
        def fake_setup():
            setup_calls[0] += 1
            return [{"name": "NVIDIA GEM-X", "licence": "NVIDIA/SAM/DINOv3", "url": "https://nvidia.com", "size": 100, "optional": False}]

        state._compute_setup = fake_setup  # type: ignore[method-assign]
        state._setup_cache = []
        cookie = _auth_cookie(srv, state)
        _, _, raw = _raw_req(srv, "PUT", "/api/video?name=clip.mp4", cookie=cookie, body=b"abc")
        vid = json.loads(raw)["id"]

        # accept_licences=False must NOT pass --yes even when setup looked empty.
        st, _, _ = _raw_req(
            srv, "POST", "/api/start", cookie=cookie,
            body=json.dumps({"id": vid, "start": 0, "duration": 2, "accept_licences": False}).encode(),
        )
        assert st == 200
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, _, sraw = _raw_req(srv, "GET", "/api/state", cookie=cookie)
            st_data = json.loads(sraw)
            if st_data["job"]["state"] != "running":
                break
            time.sleep(0.05)
        assert seen_pass_yes == [False]
        assert st_data["job"]["state"] == "failed"
        assert "Missing weights" in st_data["job"]["error"]
        # Setup was recomputed after failure so the licence box appears next time.
        assert len(st_data["setup"]) == 1
        # Leftover .work-* was removed by server.
        assert not (state._job.output_dir / ".work-tmp").exists()

        # Now accept_licences=True passes --yes and reload still exposes seconds + files.
        mode[0] = "ok"
        st, _, _ = _raw_req(
            srv, "POST", "/api/start", cookie=cookie,
            body=json.dumps({"id": vid, "start": 0, "duration": 2, "accept_licences": True}).encode(),
        )
        assert st == 200
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, _, sraw = _raw_req(srv, "GET", "/api/state", cookie=cookie)
            st_data = json.loads(sraw)
            if st_data["job"]["state"] != "running":
                break
            time.sleep(0.05)
        assert seen_pass_yes == [False, True]
        assert st_data["job"]["state"] == "done"
        assert len(st_data["job"]["seconds"]) == 5
        assert st_data["job"]["files"] == [{"name": "motion.bvh", "size": 3}]
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def test_range_requests_on_preview_video(tmp_path: Path) -> None:
    srv, state, _ = _start_test_server(tmp_path)
    try:
        cookie = _auth_cookie(srv, state)
        out_dir = tmp_path / "output" / "done"
        prev_dir = out_dir / ".preview"
        prev_dir.mkdir(parents=True)
        payload = b"0123456789ABCDEFGHIJ"
        (prev_dir / "preview.mp4").write_bytes(payload)
        state._last_finished_dir = out_dir

        st, _, body = _raw_req(srv, "GET", "/api/preview.mp4", cookie=cookie)
        assert st == 200 and body == payload
        st, hdrs, body = _raw_req(
            srv, "GET", "/api/preview.mp4", cookie=cookie, headers={"Range": "bytes=15-"}
        )
        assert st == 206 and body == b"FGHIJ"
        st, _, body = _raw_req(
            srv, "GET", "/api/preview.mp4", cookie=cookie, headers={"Range": "bytes=-4"}
        )
        assert st == 206 and body == b"GHIJ"
        for bad in ("bytes=20-", "bytes=99-100", "bytes=5-2", "bytes=abc"):
            st, _, _ = _raw_req(
                srv, "GET", "/api/preview.mp4", cookie=cookie, headers={"Range": bad}
            )
            assert st == 416
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def test_killed_server_kills_child_and_grandchild(tmp_path: Path) -> None:
    ready_file = tmp_path / "ready.json"
    out_root = tmp_path / "output"
    child_script = tmp_path / "child.py"
    child_script.write_text(
        "import subprocess, sys, time, json\n"
        "from pathlib import Path\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(ready_file)!r}).write_text(json.dumps({{'child': __import__('os').getpid(), 'gc': gc.pid}}), encoding='utf-8')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    server_script = tmp_path / "mini_server.py"
    server_script.write_text(
        "import json, sys, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n"
        "from camera_flux.ui.server import AppState, CameraFluxHTTPServer\n"
        f"state = AppState(repo_root=Path({str(tmp_path)!r}), output_root=Path({str(out_root)!r}), weights_dir=Path({str(tmp_path / 'w')!r}), "
        "video_prober=lambda p: (64, 64, 25.0, 25, 1.0), "
        f"child_cmd_builder=lambda *a, **kw: [sys.executable, {str(child_script)!r}])\n"
        "state._compute_setup = lambda: []\n"
        "state._setup_cache = []\n"
        "srv = CameraFluxHTTPServer(state, port=0)\n"
        "import io\n"
        "up = state.save_upload('a.mp4', io.BytesIO(b'x'), 1)\n"
        "state.start_job({'id': up.id, 'start': 0, 'duration': 1})\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen([sys.executable, str(server_script)])
    try:
        deadline = time.monotonic() + 8
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready_file.is_file(), "child never wrote ready.json"
        pids = json.loads(ready_file.read_text(encoding="utf-8"))
        # Forcibly kill the server process itself.
        proc.kill()
        proc.wait(timeout=5)
        deadline = time.monotonic() + 5
        while (_pid_alive(pids["child"]) or _pid_alive(pids["gc"])) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(pids["child"]), f"child {pids['child']} survived server kill"
        assert not _pid_alive(pids["gc"]), f"grandchild {pids['gc']} survived server kill"
    finally:
        if proc.poll() is None:
            proc.kill()
        shutil.rmtree(out_root, ignore_errors=True)


def test_character_retarget_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    has_blender = [True]
    blender_exe = tmp_path / "blender.exe"
    blender_exe.write_bytes(b"")
    retarget_calls: list[tuple[Path, Path, Path, Path, dict]] = []
    retarget_mode = ["ok"]

    standin = tmp_path / "standin_character.py"
    standin.write_text(
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "mode, out, gate = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])\n"
        "while mode == 'slow' and not gate.exists():\n"
        "    time.sleep(0.02)\n"
        "if mode == 'fail':\n"
        "    print(json.dumps({'error': 'Could not map bone: LeftHand'}))\n"
        "    sys.exit(1)\n"
        "out.write_bytes(b'retargeted-fbx')\n"
        "print(json.dumps({'warnings': ['Finger bone skipped']}))\n",
        encoding="utf-8",
    )
    gate = tmp_path / "gate"

    def character_cmd(motion_bvh: Path, character: Path, out: Path, blender: Path, **options) -> list[str]:
        retarget_calls.append((motion_bvh, character, out, blender, options))
        return [sys.executable, str(standin), retarget_mode[0], str(out), str(gate)]

    srv, state, _ = _start_test_server(
        tmp_path,
        blender_finder=lambda: blender_exe if has_blender[0] else None,
        character_cmd_builder=character_cmd,
    )
    try:
        cookie = _auth_cookie(srv, state)

        # No finished job -> 409.
        st, _, _ = _raw_req(srv, "PUT", "/api/character?name=hero.fbx", cookie=cookie, body=b"abc")
        assert st == 409

        # Set up a finished job.
        out_dir = tmp_path / "output" / "clip"
        out_dir.mkdir(parents=True)
        (out_dir / "motion.bvh").write_text("bvh", encoding="utf-8")
        (out_dir / "motion.fbx").write_bytes(b"fbx")
        state._last_finished_dir = out_dir
        state._last_finished_frames = 50
        state._last_finished_fps = 25.0
        state._job = ui_server.JobState(
            state="done", frames=50, files=[{"name": "motion.fbx", "size": 3}], blender=True
        )

        # .gltf rejected clearly asking for .glb.
        st, _, raw = _raw_req(srv, "PUT", "/api/character?name=hero.gltf", cookie=cookie, body=b"abc")
        assert st == 400 and ".glb" in json.loads(raw)["error"]

        # Large refused .gltf (30 MB) is drained cleanly and returns the JSON error.
        big_gltf = b"0" * (30 * 1024 * 1024)
        st, _, raw = _raw_req(srv, "PUT", "/api/character?name=big.gltf", cookie=cookie, body=big_gltf)
        assert st == 400 and ".glb" in json.loads(raw)["error"]

        # Missing Blender -> 409.
        has_blender[0] = False
        st, _, _ = _raw_req(srv, "PUT", "/api/character?name=hero.fbx", cookie=cookie, body=b"abc")
        assert st == 409
        has_blender[0] = True

        # Success run: uploads, runs worker, appends file with character=True, deletes upload.
        st, _, raw = _raw_req(srv, "PUT", "/api/character?name=Kahraman%20%C5%9F.fbx", cookie=cookie, body=b"char")
        assert st == 200
        assert json.loads(raw)["character"]["state"] == "running"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, _, sraw = _raw_req(srv, "GET", "/api/state", cookie=cookie)
            job = json.loads(sraw)["job"]
            if job["character"]["state"] != "running":
                break
            time.sleep(0.05)
        assert job["character"]["state"] == "done"
        assert job["character"]["file"] == "Kahraman ş_motion.fbx"
        assert job["character"]["warnings"] == ["Finger bone skipped"]
        assert any(f.get("character") is True and f["name"] == "Kahraman ş_motion.fbx" for f in job["files"])
        assert retarget_calls[0][4] == {"preset": "blender", "in_place": False}
        assert not retarget_calls[0][1].exists()

        # Re-running same name creates unique output; while running, second character and start both get 409.
        retarget_mode[0] = "slow"
        st, _, _ = _raw_req(srv, "PUT", "/api/character?name=Kahraman%20%C5%9F.fbx", cookie=cookie, body=b"char")
        assert st == 200
        st_dup, _, _ = _raw_req(srv, "PUT", "/api/character?name=other.fbx", cookie=cookie, body=b"char")
        assert st_dup == 409
        st_start, _, _ = _raw_req(
            srv, "POST", "/api/start", cookie=cookie,
            body=json.dumps({"id": "x", "start": 0, "duration": 1}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert st_start == 409
        gate.write_text("")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, _, sraw = _raw_req(srv, "GET", "/api/state", cookie=cookie)
            job = json.loads(sraw)["job"]
            if job["character"]["state"] != "running":
                break
            time.sleep(0.05)
        assert job["character"]["state"] == "done"
        assert job["character"]["file"] == "Kahraman ş_motion (2).fbx"

        # CameraFluxError text preserved unchanged.
        retarget_mode[0] = "fail"
        st, _, _ = _raw_req(srv, "PUT", "/api/character?name=bad.fbx", cookie=cookie, body=b"char")
        assert st == 200
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, _, sraw = _raw_req(srv, "GET", "/api/state", cookie=cookie)
            job = json.loads(sraw)["job"]
            if job["character"]["state"] != "running":
                break
            time.sleep(0.05)
        assert job["character"]["state"] == "failed"
        assert job["character"]["error"] == "Could not map bone: LeftHand"

        # POST /api/open {"what": "character"} launches Blender with the last character FBX.
        launched: list[list[str]] = []
        fake_proc = types.SimpleNamespace(poll=lambda: 0)
        monkeypatch.setattr(ui_server, "_restrict_file_to_current_user", lambda p: None)
        monkeypatch.setattr(ui_server.subprocess, "Popen", lambda cmd, **kw: (launched.append(cmd), fake_proc)[1])
        st, _, _ = _raw_req(
            srv, "POST", "/api/open", cookie=cookie,
            body=json.dumps({"what": "character"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        assert launched and str(blender_exe) == launched[0][0]
    finally:
        gate.write_text("")
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def test_character_preset_and_in_place_are_forwarded(tmp_path: Path) -> None:
    blender_exe = tmp_path / "blender.exe"
    blender_exe.write_bytes(b"")
    seen: list[dict[str, object]] = []
    standin = tmp_path / "standin_character.py"
    standin.write_text(
        "import sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_bytes(b'x')\n", encoding="utf-8"
    )

    def character_cmd(motion_bvh: Path, character: Path, out: Path, blender: Path, **options) -> list[str]:
        seen.append(options)
        return [sys.executable, str(standin), str(out)]

    srv, state, _ = _start_test_server(
        tmp_path, blender_finder=lambda: blender_exe, character_cmd_builder=character_cmd
    )
    try:
        cookie = _auth_cookie(srv, state)
        out_dir = tmp_path / "output" / "clip"
        out_dir.mkdir(parents=True)
        (out_dir / "motion.bvh").write_text("bvh", encoding="utf-8")
        state._last_finished_dir = out_dir
        state._last_finished_frames = 50
        state._last_finished_fps = 25.0
        state._job = ui_server.JobState(state="done", frames=50, files=[], blender=True)

        cases = [
            ("name=a.fbx", {"preset": "blender", "in_place": False}),
            ("name=a.fbx&preset=unity&in_place=1", {"preset": "unity", "in_place": True}),
            ("name=a.fbx&preset=unreal&in_place=true", {"preset": "unreal", "in_place": True}),
            ("name=a.fbx&preset=Unity&in_place=yes", {"preset": "unity", "in_place": True}),
            ("name=a.fbx&preset=blender&in_place=0", {"preset": "blender", "in_place": False}),
            ("name=a.fbx&preset=blender&in_place=false", {"preset": "blender", "in_place": False}),
            ("name=a.fbx&preset=blender&in_place=no", {"preset": "blender", "in_place": False}),
        ]
        for query, expected in cases:
            st, _, raw = _raw_req(srv, "PUT", f"/api/character?{query}", cookie=cookie, body=b"char")
            assert st == 200, raw
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                _, _, sraw = _raw_req(srv, "GET", "/api/state", cookie=cookie)
                job = json.loads(sraw)["job"]
                if job["character"]["state"] != "running":
                    break
                time.sleep(0.03)
            assert job["character"]["state"] == "done", job
            assert seen[-1] == expected
            assert job["character"]["preset"] == expected["preset"]
            assert job["character"]["in_place"] == expected["in_place"]

        calls = len(seen)
        for query in (
            "name=a.fbx&preset=maya",
            "name=a.fbx&preset=",
            "name=a.fbx&in_place=2",
            "name=a.fbx&in_place=maybe",
        ):
            st, _, raw = _raw_req(srv, "PUT", f"/api/character?{query}", cookie=cookie, body=b"char")
            assert st == 400 and json.loads(raw)["error"], (query, raw)
        assert len(seen) == calls
    finally:
        srv.shutdown()
        srv.server_close()
        state.shutdown()


def test_default_character_cmd_has_preset_and_in_place_flags(tmp_path: Path) -> None:
    from camera_flux.ui._charjob import _default_character_cmd

    motion, character, out, blender = (tmp_path / name for name in ("motion.bvh", "hero.fbx", "out.fbx", "blender.exe"))
    cmd = _default_character_cmd(motion, character, out, blender)
    assert cmd[1:5] == ["-m", "camera_flux.ui._character", str(motion), str(character)]
    assert cmd[5:7] == [str(out), str(blender)]
    assert cmd[-2:] == ["--preset", "blender"] and "--in-place" not in cmd
    cmd = _default_character_cmd(motion, character, out, blender, preset="unity", in_place=True)
    assert cmd[-4:] == [str(blender), "--preset", "unity", "--in-place"]


def test_character_child_forwards_preset_and_in_place(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    import camera_flux.retarget as retarget
    from camera_flux.ui import _character

    seen: list[tuple] = []

    def fake_apply(motion, character, out, blender, **options):
        seen.append((motion, character, out, blender, options))
        return types.SimpleNamespace(warnings=["w1"])

    monkeypatch.setattr(retarget, "apply_to_character", fake_apply)
    args = ["m.bvh", "c.fbx", "o.fbx", "blender.exe"]
    assert _character.main(args) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == {"warnings": ["w1"]}
    assert seen[-1][4] == {"preset": "blender", "in_place": False}
    assert _character.main(args + ["--preset", "unreal", "--in-place"]) == 0
    assert seen[-1][4] == {"preset": "unreal", "in_place": True}
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        _character.main(args + ["--preset", "maya"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        _character.main(["only-one"])
    assert exc.value.code == 2

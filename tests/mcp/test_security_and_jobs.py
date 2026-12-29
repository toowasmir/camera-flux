"""Security confinement, path validation and managed job tests for camera_flux.mcp."""

from __future__ import annotations

import io
import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from camera_flux import project
from camera_flux.mcp.jobs import (
    JobBusyError,
    JobError,
    JobManager,
    JobNotFoundError,
    _folder_key,
    strip_windows_extended_prefix,
)
from camera_flux.mcp.server import MCPServer
from camera_flux.mcp.tools import (
    _norm,
    _sanitize_component,
    default_registry,
    resolve_input_file,
    validate_safe_component,
)
from camera_flux.ui._system import _pid_alive

from tests.mcp.test_server import (
    make_context,
    make_synthetic_result,
    parse_tool_error,
    parse_tool_payload,
    write_synthetic_video,
)


def _wait_until(predicate, *, timeout: float = 10.0, interval: float = 0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition was not met in time")


def _wait_job(mgr: JobManager, job_id: str, *, timeout: float = 10.0) -> dict:
    def done():
        snapshot = mgr.status(job_id)
        return snapshot if snapshot["state"] != "running" else None

    return _wait_until(done, timeout=timeout)


# ---------------------------------------------------------------------------
# Security and path confinement
# ---------------------------------------------------------------------------


BAD_NAMES = [
    "../secret",
    "..\\secret",
    "C:\\Windows\\System32",
    "C:secret",
    "CON",
    "NUL",
    "prn",
    "COM1",
    "a/b",
    "a\\b",
    "bad\x00name",
    "bad\nname",
    ".",
    "..",
    ".hidden",
    "a" * 81,
    " leading",
    "trailing.",
]


def test_traversal_and_unsafe_names_rejected_for_all_output_namers(tmp_path):
    ctx = make_context(tmp_path)
    registry = default_registry()
    video = tmp_path / "video.mp4"
    video.write_bytes(b"not really a video but a regular file")
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"character")

    for bad in BAD_NAMES:
        error = registry.execute(ctx, "inspect_result", {"result_id": bad})
        assert error.is_error, bad
        assert "Invalid result_id" in parse_tool_error(error), bad

        error = registry.execute(ctx, "edit_motion", {"result_id": bad, "edits": []})
        assert error.is_error and "Invalid result_id" in parse_tool_error(error), bad

        error = registry.execute(
            ctx, "start_extract", {"video": str(video), "output_name": bad}
        )
        assert error.is_error, bad
        assert "Invalid output_name" in parse_tool_error(error), bad

        error = registry.execute(
            ctx,
            "compose_motions",
            {"mode": "extend", "results": ["clip"], "output_name": bad},
        )
        assert error.is_error, bad
        assert "Invalid output_name" in parse_tool_error(error), bad

        error = registry.execute(
            ctx,
            "apply_to_character",
            {"result_id": "clip", "character": str(character), "out_name": bad},
        )
        assert error.is_error, bad
        assert "Invalid out_name" in parse_tool_error(error), bad

        error = registry.execute(
            ctx,
            "guide_motion",
            {"result_id": "clip", "output_name": bad, "pin_frames": [0]},
        )
        assert error.is_error, bad
        assert "Invalid output_name" in parse_tool_error(error), bad

        error = registry.execute(
            ctx,
            "guide_motion",
            {"result_id": bad, "output_name": "guided-out", "pin_frames": [0]},
        )
        assert error.is_error, bad
        assert "Invalid result_id" in parse_tool_error(error), bad

        error = registry.execute(ctx, "render_showcase", {"result_id": "clip", "out_name": bad})
        assert error.is_error, bad
        assert "Invalid out_name" in parse_tool_error(error), bad

        error = registry.execute(ctx, "render_showcase", {"result_id": bad})
        assert error.is_error, bad
        assert "Invalid result_id" in parse_tool_error(error), bad

    # Only the legitimately created result folder exists in output_root.
    assert sorted(p.name for p in ctx.output_root.iterdir()) == ["clip"]
    assert folder.is_dir()


def test_input_extensions_and_regular_file_checks(tmp_path):
    ctx = make_context(tmp_path)
    registry = default_registry()
    make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"x")
    good_character = tmp_path / "hero.fbx"
    good_character.write_bytes(b"character")

    directory = registry.execute(ctx, "inspect_video", {"video": str(tmp_path)})
    assert directory.is_error and "regular file" in parse_tool_error(directory)
    missing = registry.execute(ctx, "inspect_video", {"video": str(tmp_path / "missing.mp4")})
    assert missing.is_error and "not found" in parse_tool_error(missing)
    control = registry.execute(ctx, "inspect_video", {"video": str(tmp_path) + "\x00bad"})
    assert control.is_error

    bad_character = tmp_path / "hero.txt"
    bad_character.write_text("not a character", encoding="utf-8")
    error = registry.execute(
        ctx, "apply_to_character", {"result_id": "clip", "character": str(bad_character)}
    )
    assert error.is_error and "Unsupported character" in parse_tool_error(error)

    bad_scene = tmp_path / "scene.txt"
    bad_scene.write_text("{}", encoding="utf-8")
    error = registry.execute(
        ctx,
        "start_extract",
        {"video": str(video), "scene_file": str(bad_scene), "output_name": "clip2"},
    )
    assert error.is_error and "Unsupported scene" in parse_tool_error(error)

    bad_bone_map = tmp_path / "bones.txt"
    bad_bone_map.write_text("{}", encoding="utf-8")
    error = registry.execute(
        ctx,
        "apply_to_character",
        {
            "result_id": "clip",
            "character": str(good_character),
            "bone_map": str(bad_bone_map),
        },
    )
    assert error.is_error and "Unsupported bone_map" in parse_tool_error(error)


def test_allow_root_blocks_reads_outside_allowed_directory(tmp_path, monkeypatch):
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    ctx = make_context(tmp_path, allow_roots=(allowed,))
    registry = default_registry()
    make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)

    inside_video = write_synthetic_video(allowed / "inside.mp4", frames=6)
    outside_video = write_synthetic_video(outside / "outside.mp4", frames=6)
    ok = parse_tool_payload(registry.execute(ctx, "inspect_video", {"video": str(inside_video)}))
    assert ok["width"] == 320 and ok["frame_count"] == 6
    blocked = registry.execute(ctx, "inspect_video", {"video": str(outside_video)})
    assert blocked.is_error
    assert "--allow-root" in parse_tool_error(blocked)

    scene_out = outside / "scene.json"
    scene_out.write_text("{}", encoding="utf-8")
    blocked_scene = registry.execute(
        ctx, "start_extract", {"video": str(inside_video), "scene_file": str(scene_out)}
    )
    assert blocked_scene.is_error and "--allow-root" in parse_tool_error(blocked_scene)

    char_out = outside / "hero.fbx"
    char_out.write_bytes(b"character")
    blocked_char = registry.execute(
        ctx, "apply_to_character", {"result_id": "clip", "character": str(char_out)}
    )
    assert blocked_char.is_error and "--allow-root" in parse_tool_error(blocked_char)

    char_in = allowed / "hero.fbx"
    char_in.write_bytes(b"character")
    bone_out = outside / "bones.json"
    bone_out.write_text("{}", encoding="utf-8")
    blocked_map = registry.execute(
        ctx,
        "apply_to_character",
        {"result_id": "clip", "character": str(char_in), "bone_map": str(bone_out)},
    )
    assert blocked_map.is_error and "--allow-root" in parse_tool_error(blocked_map)

    # The allowed character passes path confinement and fails later on missing Blender.
    allowed_char = registry.execute(
        ctx,
        "apply_to_character",
        {"result_id": "clip", "character": str(char_in), "out_name": "out.fbx"},
    )
    assert allowed_char.is_error
    message = parse_tool_error(allowed_char)
    assert "Blender" in message and "--allow-root" not in message


def test_no_images_blocks_before_reading_or_encoding_frames(tmp_path, monkeypatch):
    ctx = make_context(tmp_path, no_images=True)
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    preview = folder / ".preview" / "preview.mp4"
    write_synthetic_video(preview, frames=6)

    called: list[int] = []
    monkeypatch.setattr(
        "camera_flux.mcp.tools._extract_preview_sheets",
        lambda *a, **k: called.append(1) or [],
    )
    result = default_registry().execute(ctx, "get_preview_sheets", {"result_id": "clip"})
    assert result.is_error is True
    assert "--no-images" in parse_tool_error(result)
    assert called == []


def test_character_file_is_never_overwritten(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    character = folder / "hero.fbx"
    character.write_bytes(b"ORIGINAL CHARACTER")
    existing_default = folder / "hero_motion.fbx"
    existing_default.write_bytes(b"EXISTING OUTPUT")
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender
    registry = default_registry()

    # Explicit name equal to the character file is rejected as an input overwrite.
    explicit = registry.execute(
        ctx,
        "apply_to_character",
        {"result_id": "clip", "character": str(character), "out_name": "hero.fbx"},
    )
    assert explicit.is_error
    assert "input file" in parse_tool_error(explicit).lower() or "overwrite" in parse_tool_error(explicit).lower()
    assert character.read_bytes() == b"ORIGINAL CHARACTER"

    # Default naming avoids both the character and an existing output file beside it.
    captured: dict = {}

    def fake_start_job(**kwargs):
        captured.update(kwargs)
        return {"job_id": "job-1", "state": "running", "output_dir": str(kwargs["output_dir"])}

    monkeypatch.setattr(ctx.jobs, "start_job", fake_start_job)
    result = registry.execute(
        ctx, "apply_to_character", {"result_id": "clip", "character": str(character)}
    )
    assert not result.is_error, result.content
    payload = parse_tool_payload(result)
    out_path = Path(payload["out_path"])
    assert out_path != character and out_path.parent == folder
    assert out_path.name == "hero_motion (2).fbx"
    assert character.read_bytes() == b"ORIGINAL CHARACTER"
    assert existing_default.read_bytes() == b"EXISTING OUTPUT"
    assert str(out_path) in captured["cmd"]


# ---------------------------------------------------------------------------
# Job manager lifecycle
# ---------------------------------------------------------------------------


def test_gpu_lock_and_folder_lock_reject_concurrent_jobs(tmp_path):
    mgr = JobManager(tmp_path, tmp_path / "output")
    try:
        folder_a = tmp_path / "output" / "a"
        folder_b = tmp_path / "output" / "b"
        folder_c = tmp_path / "output" / "c"
        sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]

        first = mgr.start_job(kind="test", cmd=sleeper, output_dir=folder_a, gpu=True)
        assert first["state"] == "running"
        with pytest.raises(JobBusyError, match="GPU job"):
            mgr.start_job(kind="test", cmd=sleeper, output_dir=folder_b, gpu=True)
        with pytest.raises(JobBusyError, match="output folder"):
            mgr.start_job(kind="test", cmd=sleeper, output_dir=folder_a, gpu=False)
        # A non-GPU job in another folder is allowed while a GPU job runs.
        other = mgr.start_job(kind="test", cmd=sleeper, output_dir=folder_c, gpu=False)
        assert other["state"] == "running"
        with pytest.raises(JobBusyError, match="output folder"):
            mgr.start_job(kind="test", cmd=sleeper, output_dir=folder_c, gpu=False)

        cancelled = mgr.cancel(first["job_id"])
        assert cancelled["state"] == "cancelled" and cancelled["error"] is None
        assert mgr.cancel(other["job_id"])["state"] == "cancelled"

        # Locks are released after cancellation.
        quick = mgr.start_job(
            kind="test",
            cmd=[sys.executable, "-c", "pass"],
            output_dir=folder_b,
            gpu=True,
        )
        done = _wait_job(mgr, quick["job_id"])
        assert done["state"] == "done"
    finally:
        mgr.shutdown()


def test_job_finalizes_when_descendant_holds_stderr_open(tmp_path):
    pidfile = tmp_path / "grandchild.pid"
    child_script = tmp_path / "child.py"
    child_script.write_text(
        textwrap.dedent(
            """
            import subprocess, sys, time
            from pathlib import Path

            pidfile = Path(sys.argv[1])
            grand = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import os, sys, time; from pathlib import Path; "
                    "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)",
                    str(pidfile),
                ],
                stdout=subprocess.DEVNULL,
                stderr=None,
            )
            time.sleep(0.15)
            """
        ),
        encoding="utf-8",
    )
    mgr = JobManager(tmp_path, tmp_path / "output")
    grandchild_pid = None
    try:
        started = mgr.start_job(
            kind="test",
            cmd=[sys.executable, str(child_script), str(pidfile)],
            output_dir=tmp_path / "output" / "held",
            gpu=True,
        )
        grandchild_pid = int(
            _wait_until(
                lambda: pidfile.read_text(encoding="utf-8").strip() if pidfile.exists() else ""
            )
        )
        assert _pid_alive(grandchild_pid)
        began = time.monotonic()

        def finished():
            snapshot = mgr.status(started["job_id"])
            return snapshot if snapshot["state"] != "running" else None

        final = _wait_until(finished, timeout=8.0)
        elapsed = time.monotonic() - began
        assert elapsed < 5.0, elapsed
        assert final["state"] == "done", final
        assert mgr.active_job_ids() == []
        assert not mgr.is_folder_active(tmp_path / "output" / "held")

        # GPU and folder locks are released: a new GPU job can start immediately.
        quick = mgr.start_job(
            kind="test",
            cmd=[sys.executable, "-c", "pass"],
            output_dir=tmp_path / "output" / "next",
            gpu=True,
        )
        assert _wait_job(mgr, quick["job_id"])["state"] == "done"
        if sys.platform == "win32":
            _wait_until(lambda: not _pid_alive(grandchild_pid), timeout=5.0)
    finally:
        if grandchild_pid is not None and _pid_alive(grandchild_pid) and sys.platform != "win32":
            try:
                os.kill(grandchild_pid, 9)
            except OSError:
                pass
        mgr.shutdown()


def test_start_job_invalid_cwd_leaks_no_locks(tmp_path):
    mgr = JobManager(tmp_path, tmp_path / "output")
    try:
        first_out = tmp_path / "output" / "a"
        with pytest.raises(JobError):
            mgr.start_job(
                kind="test",
                cmd=[sys.executable, "-c", "pass"],
                output_dir=first_out,
                gpu=True,
                cwd="bad\x00cwd",
            )
        assert mgr.active_job_ids() == []
        assert not mgr.is_folder_active(first_out)
        # The GPU lock was not leaked.
        quick = mgr.start_job(
            kind="test",
            cmd=[sys.executable, "-c", "pass"],
            output_dir=first_out,
            gpu=True,
        )
        assert _wait_job(mgr, quick["job_id"])["state"] == "done"

        second_out = tmp_path / "output" / "b"
        with pytest.raises(JobError):
            mgr.start_job(
                kind="test",
                cmd=[sys.executable, "-c", "pass"],
                output_dir=second_out,
                gpu=True,
                cwd=tmp_path / "missing-cwd",
            )
        assert mgr.active_job_ids() == []
        assert not mgr.is_folder_active(second_out)
    finally:
        mgr.shutdown()


def test_path_exists_or_link_fails_closed_on_lstat_permission_error(tmp_path, monkeypatch):
    from camera_flux.mcp import tools as tools_module

    ctx = make_context(tmp_path)
    target = ctx.output_root.resolve() / "blocked"
    blocked_prefix = os.path.normcase(os.path.abspath(str(target)))
    real_lstat = os.lstat

    def deny_target(path):
        if os.path.normcase(os.path.abspath(str(path))).startswith(blocked_prefix):
            raise PermissionError("lstat denied")
        return real_lstat(path)

    monkeypatch.setattr(os, "lstat", deny_target)
    assert tools_module._path_exists_or_link(target) is True
    with pytest.raises(tools_module.ToolError):
        tools_module._path_exists_or_link_checked(target)
    with pytest.raises(tools_module.ToolError):
        tools_module._new_output_folder(ctx, "blocked")
    with pytest.raises(tools_module.ToolError):
        tools_module._unique_default_folder(ctx, "blocked")
    with pytest.raises(tools_module.ToolError):
        tools_module._unique_default_character_name(ctx.output_root, "blocked")

    video = tmp_path / "video.mp4"
    video.write_bytes(b"video bytes")
    rejected = default_registry().execute(
        ctx, "start_extract", {"video": str(video), "output_name": "blocked"}
    )
    assert rejected.is_error


def test_job_history_is_bounded(tmp_path):
    mgr = JobManager(tmp_path, tmp_path / "output", max_history=3)
    try:
        ids = []
        for index in range(5):
            snap = mgr.start_job(
                kind="test",
                cmd=[sys.executable, "-c", "pass"],
                output_dir=tmp_path / "output" / f"job{index}",
                gpu=True,
            )
            ids.append(snap["job_id"])
            assert _wait_job(mgr, snap["job_id"])["state"] == "done"
            internal = mgr._jobs[snap["job_id"]]
            assert internal._proc is None
            assert internal._win_job is None
            assert internal._thread is None
        for old in ids[:2]:
            with pytest.raises(JobNotFoundError):
                mgr.status(old)
        for recent in ids[2:]:
            assert mgr.status(recent)["state"] == "done"
    finally:
        mgr.shutdown()


FAKE_PROGRESS_MAIN = """
import json, sys, time
from pathlib import Path

args = sys.argv[1:]
out = Path(args[args.index("-o") + 1])
ready = Path({ready!r})
gate = Path({gate!r})

def emit(event):
    print(json.dumps(event), flush=True)

emit({{"event": "stage", "stage": 1}})
emit({{"event": "progress", "stage": 1, "done": 5, "total": 10}})
emit({{"event": "warning", "text": "synthetic warning"}})
ready.write_text("ready", encoding="utf-8")
while not gate.exists():
    time.sleep(0.02)
out.mkdir(parents=True, exist_ok=True)
(out / "motion.bvh").write_text("MOTION\\nFrames: 10\\nFrame Time: 0.04\\n", encoding="ascii")
emit({{"event": "done", "files": ["motion.bvh"], "frames": 10, "quality": 91.5,
      "likeness": {{"total": 70.0, "coverage": 0.8}}}})
"""


def test_start_extract_progress_json_updates_job_status(tmp_path):
    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    ready = tmp_path / "ready"
    gate = tmp_path / "gate"
    (fake_repo / "main.py").write_text(
        FAKE_PROGRESS_MAIN.format(ready=str(ready), gate=str(gate)), encoding="utf-8"
    )
    ctx = make_context(tmp_path, repo_root=fake_repo)
    registry = default_registry()
    try:
        video = tmp_path / "video.mp4"
        video.write_bytes(b"video")
        started = parse_tool_payload(
            registry.execute(ctx, "start_extract", {"video": str(video), "output_name": "clip"})
        )
        job_id = started["job_id"]
        assert started["state"] == "running"
        assert started["output_dir"] == str(ctx.output_root / "clip")

        def progressed():
            status = parse_tool_payload(registry.execute(ctx, "job_status", {"job_id": job_id}))
            return status if status["warnings"] and status["done"] == 5 else None

        status = _wait_until(progressed)
        assert status["state"] == "running"
        assert status["stage"] == 1
        assert status["done"] == 5 and status["total"] == 10
        assert "synthetic warning" in status["warnings"]
        assert status["elapsed_s"] >= 0.0
        assert status["error"] is None

        gate.write_text("go", encoding="utf-8")

        def finished():
            current = parse_tool_payload(registry.execute(ctx, "job_status", {"job_id": job_id}))
            return current if current["state"] != "running" else None

        final = _wait_until(finished)
        assert final["state"] == "done", final
        assert final["frames"] == 10
        assert final["quality"] == 91.5
        assert final["likeness"] == {"total": 70.0, "coverage": 0.8}
        assert "motion.bvh" in [item["name"] for item in final["files"]]
        assert (ctx.output_root / "clip" / "motion.bvh").is_file()

        # Unknown job ids are clean tool errors.
        unknown = registry.execute(ctx, "job_status", {"job_id": "job-does-not-exist"})
        assert unknown.is_error and "Unknown job_id" in parse_tool_error(unknown)
        unknown_cancel = registry.execute(ctx, "cancel_job", {"job_id": "job-does-not-exist"})
        assert unknown_cancel.is_error
    finally:
        ctx.jobs.shutdown()


FAKE_SLEEP_MAIN = """
import os, sys, time
from pathlib import Path
pidfile = Path({pidfile!r})
pidfile.write_text(str(os.getpid()), encoding="utf-8")
print('{{"event": "stage", "stage": 1}}', flush=True)
while True:
    time.sleep(0.05)
"""


def test_cancel_job_terminates_running_subprocess_cleanly(tmp_path):
    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    pidfile = tmp_path / "child.pid"
    (fake_repo / "main.py").write_text(
        FAKE_SLEEP_MAIN.format(pidfile=str(pidfile)), encoding="utf-8"
    )
    ctx = make_context(tmp_path, repo_root=fake_repo)
    registry = default_registry()
    try:
        video = tmp_path / "video.mp4"
        video.write_bytes(b"video")
        started = parse_tool_payload(
            registry.execute(ctx, "start_extract", {"video": str(video), "output_name": "clip"})
        )
        job_id = started["job_id"]
        pid = int(
            _wait_until(
                lambda: pidfile.read_text(encoding="utf-8").strip() if pidfile.exists() else ""
            )
        )
        assert _pid_alive(pid)
        assert parse_tool_payload(registry.execute(ctx, "job_status", {"job_id": job_id}))["state"] == "running"

        cancelled = parse_tool_payload(registry.execute(ctx, "cancel_job", {"job_id": job_id}))
        assert cancelled["state"] == "cancelled"
        assert cancelled["error"] is None
        _wait_until(lambda: not _pid_alive(pid))
        assert ctx.jobs.active_job_ids() == []
        # Cancelling a finished job is harmless and keeps its final state.
        again = parse_tool_payload(registry.execute(ctx, "cancel_job", {"job_id": job_id}))
        assert again["state"] == "cancelled"
    finally:
        ctx.jobs.shutdown()


def test_server_shutdown_on_eof_cleans_up_active_subprocesses(tmp_path):
    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    pidfile = tmp_path / "child.pid"
    main_script = fake_repo / "main.py"
    main_script.write_text(FAKE_SLEEP_MAIN.format(pidfile=str(pidfile)), encoding="utf-8")
    ctx = make_context(tmp_path, repo_root=fake_repo)
    started = ctx.jobs.start_job(
        kind="extract",
        cmd=[sys.executable, str(main_script)],
        output_dir=ctx.output_root / "clip",
        gpu=True,
        require_done_event=True,
    )
    job_id = started["job_id"]
    pid = int(_wait_until(lambda: (pidfile.read_text(encoding="utf-8").strip() if pidfile.exists() else "")))
    assert _pid_alive(pid)

    server = MCPServer(ctx)
    server.serve(io.StringIO(""), io.StringIO(), io.StringIO())  # EOF triggers close/shutdown
    status = ctx.jobs.status(job_id)
    assert status["state"] == "cancelled"
    _wait_until(lambda: not _pid_alive(pid))
    assert ctx.jobs.active_job_ids() == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object process-tree test")
def test_cancel_job_terminates_process_tree_on_windows(tmp_path):
    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    pids_file = tmp_path / "pids.txt"
    script = """
import os, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({pids!r}).write_text(f"{{os.getpid()}} {{child.pid}}", encoding="utf-8")
print('{{"event": "stage", "stage": 1}}', flush=True)
while True:
    time.sleep(0.05)
"""
    (fake_repo / "main.py").write_text(script.format(pids=str(pids_file)), encoding="utf-8")
    ctx = make_context(tmp_path, repo_root=fake_repo)
    registry = default_registry()
    try:
        video = tmp_path / "video.mp4"
        video.write_bytes(b"video")
        started = parse_tool_payload(
            registry.execute(ctx, "start_extract", {"video": str(video), "output_name": "clip"})
        )
        raw = _wait_until(
            lambda: pids_file.read_text(encoding="utf-8").strip() if pids_file.exists() else ""
        )
        parent_pid, child_pid = (int(part) for part in raw.split())
        assert _pid_alive(parent_pid) and _pid_alive(child_pid)
        cancelled = parse_tool_payload(
            registry.execute(ctx, "cancel_job", {"job_id": started["job_id"]})
        )
        assert cancelled["state"] == "cancelled"
        _wait_until(lambda: not _pid_alive(parent_pid) and not _pid_alive(child_pid), timeout=10.0)
    finally:
        ctx.jobs.shutdown()


# ---------------------------------------------------------------------------
# Atomic folder locking for project changes and composition
# ---------------------------------------------------------------------------


def test_project_change_tools_rejected_while_result_folder_is_active(tmp_path, monkeypatch):
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx = make_context(tmp_path)
    folder = make_synthetic_result(ctx.output_root, "clip")
    registry = default_registry()
    sleeper = ctx.jobs.start_job(
        kind="test",
        cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
        output_dir=folder,
        gpu=False,
    )
    try:
        calls = [
            ("edit_motion", {"result_id": "clip", "edits": [{"type": "trim", "start": 0, "end": 20}]}),
            ("undo_edit", {"result_id": "clip"}),
            ("choose_version", {"result_id": "clip", "layer": 0, "version": 0}),
        ]
        for tool_name, args in calls:
            result = registry.execute(ctx, tool_name, args)
            assert result.is_error, tool_name
            message = parse_tool_error(result).lower()
            assert "output folder" in message or "another job" in message, (tool_name, message)
        assert ctx.jobs.status(sleeper["job_id"])["state"] == "running"
        loaded = project.Project.load(folder)
        assert loaded.edits == []
        assert loaded.layers[0].chosen == 1
    finally:
        ctx.jobs.shutdown()


def test_compose_rejected_while_source_or_output_folder_is_active(tmp_path, monkeypatch):
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx = make_context(tmp_path)
    one = make_synthetic_result(ctx.output_root, "one", with_project=False, with_scene=False)
    make_synthetic_result(ctx.output_root, "two", with_project=False, with_scene=False)
    registry = default_registry()
    sleeper_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]

    source_job = ctx.jobs.start_job(
        kind="test", cmd=sleeper_cmd, output_dir=one, gpu=False
    )
    try:
        source_busy = registry.execute(
            ctx,
            "compose_motions",
            {"mode": "extend", "results": ["one"], "output_name": "composed"},
        )
        assert source_busy.is_error
        message = parse_tool_error(source_busy).lower()
        assert "output folder" in message or "another job" in message, message
        assert not (ctx.output_root / "composed").exists()
    finally:
        ctx.jobs.cancel(source_job["job_id"])

    output_target = ctx.output_root / "composed"
    output_job = ctx.jobs.start_job(
        kind="test", cmd=sleeper_cmd, output_dir=output_target, gpu=False
    )
    try:
        output_busy = registry.execute(
            ctx,
            "compose_motions",
            {"mode": "extend", "results": ["one"], "output_name": "composed"},
        )
        assert output_busy.is_error
        message = parse_tool_error(output_busy).lower()
        assert "output folder" in message or "another job" in message, message
    finally:
        ctx.jobs.shutdown()


def test_guide_motion_atomic_locking_gpu_lock_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx = make_context(tmp_path)
    ctx._blender_resolved = False
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    registry = default_registry()
    sleeper_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]

    source_job = ctx.jobs.start_job(kind="test", cmd=sleeper_cmd, output_dir=folder, gpu=False)
    try:
        blocked = registry.execute(
            ctx,
            "guide_motion",
            {"result_id": "clip", "output_name": "guided", "waypoints": {"5": [0.1, 0.1]}},
        )
        assert blocked.is_error
        message = parse_tool_error(blocked).lower()
        assert "output folder" in message or "another job" in message, message
        assert not (ctx.output_root / "guided").exists()
    finally:
        ctx.jobs.cancel(source_job["job_id"])

    out_job = ctx.jobs.start_job(
        kind="test", cmd=sleeper_cmd, output_dir=ctx.output_root / "guided", gpu=False
    )
    try:
        blocked_out = registry.execute(
            ctx,
            "guide_motion",
            {"result_id": "clip", "output_name": "guided", "waypoints": {"5": [0.1, 0.1]}},
        )
        assert blocked_out.is_error
        message = parse_tool_error(blocked_out).lower()
        assert "output folder" in message or "another job" in message, message
    finally:
        ctx.jobs.cancel(out_job["job_id"])

    gpu_job = ctx.jobs.start_job(
        kind="test", cmd=sleeper_cmd, output_dir=ctx.output_root / "gpu-job", gpu=True
    )
    try:
        blocked_gpu = registry.execute(
            ctx,
            "guide_motion",
            {
                "result_id": "clip",
                "output_name": "guided-ai",
                "waypoints": {"5": [0.1, 0.1]},
                "use_ai": True,
            },
        )
        assert blocked_gpu.is_error
        message = parse_tool_error(blocked_gpu).lower()
        assert "gpu" in message, message
        assert not (ctx.output_root / "guided-ai").exists()

        cpu_ok = registry.execute(
            ctx,
            "guide_motion",
            {"result_id": "clip", "output_name": "guided-cpu", "waypoints": {"5": [0.1, 0.1]}},
        )
        assert not cpu_ok.is_error, cpu_ok.content
        assert (ctx.output_root / "guided-cpu" / "motion.bvh").is_file()
    finally:
        ctx.jobs.cancel(gpu_job["job_id"])

    monkeypatch.setattr(
        "camera_flux.export.write_bvh",
        lambda motion, path: (_ for _ in ()).throw(RuntimeError("disk full")),
    )
    rollback = registry.execute(
        ctx,
        "guide_motion",
        {"result_id": "clip", "output_name": "rollback", "waypoints": {"5": [0.1, 0.1]}},
    )
    assert rollback.is_error
    assert "disk full" in parse_tool_error(rollback)
    assert not (ctx.output_root / "rollback").exists()


def test_render_showcase_security_locks_cleanup_and_missing_blender(tmp_path, monkeypatch):
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx = make_context(tmp_path)
    ctx._blender_resolved = False
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    registry = default_registry()
    from camera_flux.scene import showcase as showcase_module

    called: list[tuple] = []

    def fake_render(result_dir, out_dir, blender_arg, **kwargs):
        called.append((result_dir, out_dir, blender_arg, kwargs))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "partial.txt").write_text("partial", encoding="utf-8")
        raise RuntimeError("render exploded")

    monkeypatch.setattr(showcase_module, "render_showcase", fake_render)

    missing = registry.execute(ctx, "render_showcase", {"result_id": "clip", "out_name": "no-blender"})
    assert missing.is_error and "Blender" in parse_tool_error(missing)
    assert called == []

    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender
    ctx._blender_resolved = False

    existing = folder / "showcase"
    existing.mkdir()
    clobber = registry.execute(ctx, "render_showcase", {"result_id": "clip"})
    assert clobber.is_error and "already exists" in parse_tool_error(clobber).lower()
    assert called == []
    existing.rmdir()

    failed = registry.execute(ctx, "render_showcase", {"result_id": "clip", "out_name": "new-show"})
    assert failed.is_error and "render exploded" in parse_tool_error(failed)
    assert not (folder / "new-show").exists()
    assert len(called) == 1

    sleeper_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    source_job = ctx.jobs.start_job(kind="test", cmd=sleeper_cmd, output_dir=folder, gpu=False)
    try:
        locked = registry.execute(ctx, "render_showcase", {"result_id": "clip", "out_name": "locked"})
        assert locked.is_error
        message = parse_tool_error(locked).lower()
        assert "output folder" in message or "another job" in message, message
    finally:
        ctx.jobs.cancel(source_job["job_id"])

    target = folder / "target-busy"
    target_job = ctx.jobs.start_job(kind="test", cmd=sleeper_cmd, output_dir=target, gpu=False)
    try:
        locked_out = registry.execute(
            ctx, "render_showcase", {"result_id": "clip", "out_name": "target-busy"}
        )
        assert locked_out.is_error
        message = parse_tool_error(locked_out).lower()
        assert "output folder" in message or "another job" in message, message
    finally:
        ctx.jobs.cancel(target_job["job_id"])

    outside = tmp_path / "outside-assets"
    outside.mkdir()
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    allowed_assets = allowed / "assets"
    allowed_assets.mkdir()
    restricted = make_context(tmp_path, allow_roots=(allowed,))
    restricted.blender = blender

    blocked_assets = registry.execute(
        restricted,
        "render_showcase",
        {"result_id": "clip", "out_name": "assets-outside", "assets_dir": str(outside)},
    )
    assert blocked_assets.is_error
    message = parse_tool_error(blocked_assets).lower()
    assert "allowed" in message or "--allow-root" in message, message
    assert not (folder / "assets-outside").exists()

    ok_assets = registry.execute(
        restricted,
        "render_showcase",
        {"result_id": "clip", "out_name": "assets-allowed", "assets_dir": str(allowed_assets)},
    )
    assert ok_assets.is_error and "render exploded" in parse_tool_error(ok_assets)
    assert not (folder / "assets-allowed").exists()

    output_assets = ctx.output_root / "assets"
    output_assets.mkdir(exist_ok=True)
    ok_output_assets = registry.execute(
        ctx,
        "render_showcase",
        {"result_id": "clip", "out_name": "assets-output", "assets_dir": str(output_assets)},
    )
    assert ok_output_assets.is_error and "render exploded" in parse_tool_error(ok_output_assets)
    assert not (folder / "assets-output").exists()

    missing_assets = registry.execute(
        ctx,
        "render_showcase",
        {"result_id": "clip", "out_name": "assets-missing", "assets_dir": str(tmp_path / "nope")},
    )
    assert missing_assets.is_error and "not found" in parse_tool_error(missing_assets).lower()

    assets_file = tmp_path / "assets.txt"
    assets_file.write_text("not a folder", encoding="utf-8")
    file_assets = registry.execute(
        ctx,
        "render_showcase",
        {"result_id": "clip", "out_name": "assets-file", "assets_dir": str(assets_file)},
    )
    assert file_assets.is_error and "not a directory" in parse_tool_error(file_assets).lower()

    link = ctx.output_root / "assets-link"
    try:
        os.symlink(output_assets, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pass
    else:
        linked = registry.execute(
            ctx,
            "render_showcase",
            {"result_id": "clip", "out_name": "assets-link", "assets_dir": str(link)},
        )
        assert linked.is_error and "symbolic" in parse_tool_error(linked).lower()

    bad_character = tmp_path / "hero.txt"
    bad_character.write_text("not fbx", encoding="utf-8")
    wrong_char = registry.execute(
        ctx,
        "render_showcase",
        {"result_id": "clip", "out_name": "bad-char", "character_fbx": str(bad_character)},
    )
    assert wrong_char.is_error and "Unsupported character_fbx" in parse_tool_error(wrong_char)

    outside_char = outside / "hero.fbx"
    outside_char.write_bytes(b"character")
    blocked_char = registry.execute(
        restricted,
        "render_showcase",
        {"result_id": "clip", "out_name": "blocked-char", "character_fbx": str(outside_char)},
    )
    assert blocked_char.is_error and "--allow-root" in parse_tool_error(blocked_char)


def test_render_showcase_rejects_assets_dir_junction_and_ancestor_junction(tmp_path, monkeypatch):
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx = make_context(tmp_path)
    ctx._blender_resolved = False
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender
    from camera_flux.scene import showcase as showcase_module

    calls: list[tuple] = []
    monkeypatch.setattr(
        showcase_module,
        "render_showcase",
        lambda *args, **kwargs: calls.append((args, kwargs)) or {},
    )
    registry = default_registry()
    real_assets = ctx.output_root / "real-assets"
    real_assets.mkdir()
    sub = real_assets / "sub"
    sub.mkdir()
    junction = ctx.output_root / "assets-junction"
    made = False
    if sys.platform == "win32":
        import subprocess

        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction), str(real_assets)],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and os.path.exists(str(junction)):
            isjunction = getattr(os.path, "isjunction", None)
            made = bool(isjunction and isjunction(str(junction)))
    if made:
        targets = [(str(junction), "junc-out"), (str(junction / "sub"), "junc-ancestor-out")]
        try:
            for assets, out_name in targets:
                result = registry.execute(
                    ctx,
                    "render_showcase",
                    {"result_id": "clip", "out_name": out_name, "assets_dir": assets},
                )
                assert result.is_error
                message = parse_tool_error(result).lower()
                assert "junction" in message or "symbolic" in message, message
                assert not (folder / out_name).exists()
            assert calls == []
        finally:
            try:
                os.rmdir(junction)
            except OSError:
                pass
    else:
        monkeypatch.setattr(
            os.path,
            "isjunction",
            lambda p: os.path.normcase(os.path.abspath(str(p)))
            == os.path.normcase(os.path.abspath(str(real_assets))),
            raising=False,
        )
        for assets, out_name in (
            (str(real_assets), "junc-out"),
            (str(sub), "junc-ancestor-out"),
        ):
            result = registry.execute(
                ctx,
                "render_showcase",
                {"result_id": "clip", "out_name": out_name, "assets_dir": assets},
            )
            assert result.is_error
            message = parse_tool_error(result).lower()
            assert "junction" in message or "symbolic" in message, message
            assert not (folder / out_name).exists()
        assert calls == []


# ---------------------------------------------------------------------------
# Windows path canonicalization, name sanitization and dangling symlinks
# ---------------------------------------------------------------------------


def test_windows_extended_prefix_normalization(tmp_path):
    assert strip_windows_extended_prefix("\\\\?\\UNC\\server\\share\\file") == "\\\\server\\share\\file"
    assert strip_windows_extended_prefix("\\\\?\\C:\\folder\\file") == "C:\\folder\\file"
    assert strip_windows_extended_prefix("C:\\folder\\file") == "C:\\folder\\file"

    if sys.platform == "win32":
        folder = tmp_path / "allowed"
        folder.mkdir()
        video = folder / "clip.mp4"
        video.write_bytes(b"video")
        ctx = make_context(tmp_path, allow_roots=(folder,))
        prefixed = Path("\\\\?\\" + str(video))
        assert _norm(prefixed) == _norm(video)
        resolved = resolve_input_file(ctx, str(prefixed), "video")
        assert resolved == video.resolve()

        job_folder = tmp_path / "output" / "lock-path"
        prefixed_job_folder = Path("\\\\?\\" + str(job_folder))
        assert _folder_key(prefixed_job_folder) == _folder_key(job_folder)

        mgr = JobManager(tmp_path, tmp_path / "output")
        try:
            started = mgr.start_job(
                kind="test",
                cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
                output_dir=job_folder,
                gpu=False,
            )
            with pytest.raises(JobBusyError):
                mgr.start_job(
                    kind="test",
                    cmd=[sys.executable, "-c", "pass"],
                    output_dir=prefixed_job_folder,
                    gpu=False,
                )
            mgr.cancel(started["job_id"])
        finally:
            mgr.shutdown()


def test_sanitize_component_always_satisfies_validator():
    cases = [
        "CON." + "a" * 74 + ".b",
        "\u00a0clip",
        "  .hidden.  ",
        "CON",
        "x" * 200,
        "\t\u202fclip\u00a0",
        "...",
        "a\u00a0b",
        "..",
        " . ",
    ]
    for raw in cases:
        sanitized = _sanitize_component(raw, "video")
        assert validate_safe_component(sanitized, "output_name") == sanitized
        assert 1 <= len(sanitized) <= 80
    assert _sanitize_component("\u00a0clip", "video") == "clip"
    con_like = _sanitize_component("CON." + "a" * 74 + ".b", "video")
    assert len(con_like) <= 80 and not con_like.upper().startswith("CON")


def test_dangling_symlinks_are_rejected_or_skipped(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    ctx.output_root.mkdir(parents=True)
    target_link = ctx.output_root / "dangling_dir"
    try:
        os.symlink(ctx.output_root / "missing-dir", target_link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not permitted in this environment")
    registry = default_registry()
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video bytes")

    explicit = registry.execute(
        ctx, "start_extract", {"video": str(video), "output_name": "dangling_dir"}
    )
    assert explicit.is_error
    message = parse_tool_error(explicit).lower()
    assert "already exists" in message or "escapes" in message
    result_lookup = registry.execute(ctx, "inspect_result", {"result_id": "dangling_dir"})
    assert result_lookup.is_error

    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    dangling_out = folder / "hero_motion.fbx"
    try:
        os.symlink(folder / "missing-file.fbx", dangling_out)
    except (OSError, NotImplementedError):
        pytest.skip("file symlink creation is not permitted in this environment")
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"character")
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender
    captured: dict = {}

    def fake_start_job(**kwargs):
        captured.update(kwargs)
        return {"job_id": "job-1", "state": "running", "output_dir": str(kwargs["output_dir"])}

    monkeypatch.setattr(ctx.jobs, "start_job", fake_start_job)
    explicit_out = registry.execute(
        ctx,
        "apply_to_character",
        {"result_id": "clip", "character": str(character), "out_name": "hero_motion.fbx"},
    )
    assert explicit_out.is_error
    message = parse_tool_error(explicit_out).lower()
    assert "already exists" in message or "direct file" in message or "escapes" in message

    auto_named = registry.execute(
        ctx, "apply_to_character", {"result_id": "clip", "character": str(character)}
    )
    assert auto_named.is_error is False, auto_named.content
    payload = parse_tool_payload(auto_named)
    assert Path(payload["out_path"]).name == "hero_motion (2).fbx"
    assert dangling_out.is_symlink()

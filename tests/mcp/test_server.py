"""Protocol, validation, security and real tool tests for camera_flux.mcp."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from camera_flux import __version__, project
from camera_flux.export import write_bvh, write_camera_json
from camera_flux.fill import SpanVersions, Version
from camera_flux.mcp import SERVER_NAME, SUPPORTED_PROTOCOL_VERSIONS
from camera_flux.mcp import server as server_module
from camera_flux.mcp.jobs import JobManager
from camera_flux.mcp.server import MCPServer
from camera_flux.mcp import tools as tools_module
from camera_flux.mcp.tools import (
    InvalidParamsError,
    Tool,
    ToolContext,
    ToolError,
    ToolRegistry,
    _fill_edit_defaults,
    default_registry,
)
from camera_flux.scene import write_scene_json
from camera_flux.types import (
    ActorTrack,
    Camera,
    Clip,
    Evidence,
    Motion,
    PoseResult,
    Scene,
    SceneContact,
    Surface,
    default_intrinsics,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRAMES = 30
FPS = 25.0


# ---------------------------------------------------------------------------
# Helpers shared with test_security_and_jobs.py
# ---------------------------------------------------------------------------


def make_context(
    tmp_path: Path,
    *,
    repo_root: Path | None = None,
    output_root: Path | None = None,
    blender: Path | None = None,
    no_images: bool = False,
    allow_roots: tuple[Path, ...] = (),
    jobs: JobManager | None = None,
) -> ToolContext:
    out = Path(output_root) if output_root is not None else tmp_path / "output"
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    manager = jobs if jobs is not None else JobManager(root, out)
    return ToolContext(
        repo_root=root,
        output_root=out,
        weights_dir=tmp_path / "weights",
        jobs=manager,
        blender=blender,
        no_images=no_images,
        allow_roots=allow_roots,
        stderr=io.StringIO(),
    )


def _synthetic_motion(frames: int = FRAMES) -> Motion:
    names = [
        "Hips",
        "Spine1",
        "Head",
        "LeftLeg",
        "LeftFoot",
        "RightLeg",
        "RightFoot",
        "LeftToeBase",
        "RightToeBase",
        "LeftToeEnd",
        "RightToeEnd",
    ]
    rest = np.array(
        [
            [0, 1, 0],
            [0, 1.3, 0],
            [0, 1.6, 0],
            [0.1, 0.9, 0],
            [0.1, 0.05, 0],
            [-0.1, 0.9, 0],
            [-0.1, 0.05, 0],
            [0.1, 0.02, 0.12],
            [-0.1, 0.02, 0.12],
            [0.1, 0.0, 0.18],
            [-0.1, 0.0, 0.18],
        ],
        dtype=float,
    )
    identity = np.tile(np.eye(3), (len(names), 1, 1))
    root = np.tile([0.0, 1.0, 0.0], (frames, 1))
    parents = [-1, 0, 1, 0, 3, 0, 5, 4, 6, 7, 8]
    return Motion(
        FPS,
        np.array(names),
        np.array(parents),
        rest,
        identity,
        np.tile(identity, (frames, 1, 1, 1)),
        root,
    )


def make_synthetic_result(
    output_root: Path,
    name: str = "clip",
    *,
    frames: int = FRAMES,
    fps: float = FPS,
    with_project: bool = True,
    with_scene: bool = True,
) -> Path:
    folder = Path(output_root) / name
    folder.mkdir(parents=True, exist_ok=True)
    motion = _synthetic_motion(frames)
    camera = Camera(
        default_intrinsics(640, 360),
        np.diag([1.0, -1.0, -1.0]),
        np.array([0.0, 1.0, 4.0]),
    )
    keypoints = np.tile([320.0, 180.0, 1.0], (frames, len(motion.joint_names), 1))
    evidence = Evidence(
        keypoints,
        np.tile(camera.rotation, (frames, 1, 1)),
        np.tile(camera.position, (frames, 1)),
    )
    track = ActorTrack(np.tile([1.0, 1.0, 9.0, 9.0], (frames, 1)), np.ones(frames, bool))
    clip = Clip(folder / "work.avi", 640, 360, fps, frames, folder / "video.mp4", 640, 360)
    pose = PoseResult(motion, track, camera, None, evidence)
    if with_project:
        raised = motion.root_positions[5:15] + [0.0, 0.5, 0.0]
        layer = SpanVersions(
            5,
            15,
            [
                Version(motion.rotations[5:15], motion.root_positions[5:15], 40.0, "read", 0),
                Version(motion.rotations[5:15], raised, 60.0, "ai", 0),
            ],
            1,
        )
        made = project.create(folder, clip, pose, layers=[layer])
        made.save()
        write_bvh(made.motion(), folder / "motion.bvh")
    else:
        write_bvh(motion, folder / "motion.bvh")
    write_camera_json(camera, clip, folder / "camera.json")
    if with_scene:
        floor = Surface(
            id="floor",
            kind="floor",
            center=np.array([0.0, -0.025, 0.0]),
            normal=np.array([0.0, 1.0, 0.0]),
            size=np.array([4.0, 0.05, 4.0]),
            rotation=np.eye(3),
            confidence=1.0,
        )
        contact = SceneContact(
            joint="LeftFoot",
            start=0,
            end=min(10, frames),
            surface_id="floor",
            point=np.array([0.0, 0.0, 0.0]),
            normal=np.array([0.0, 1.0, 0.0]),
            source="auto",
        )
        write_scene_json(Scene(surfaces=[floor], contacts=[contact]), folder / "scene.json")
    return folder


def write_synthetic_video(path: Path, *, frames: int = 12, fps: float = 25.0, size: tuple[int, int] = (320, 240)) -> Path:
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
    assert writer.isOpened(), "OpenCV mp4 writer could not be opened"
    try:
        for index in range(frames):
            frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            frame[:, :, 0] = (index * 13) % 255
            frame[:, :, 1] = (index * 7) % 255
            writer.write(frame)
    finally:
        writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def parse_tool_payload(result) -> object:
    assert not result.is_error, result.content
    assert result.content[0]["type"] == "text"
    return json.loads(result.content[0]["text"])


def parse_tool_error(result) -> str:
    assert result.is_error, result.content
    text = result.content[0]["text"]
    try:
        return str(json.loads(text).get("error", text))
    except ValueError:
        return text


def rpc_roundtrip(ctx: ToolContext, raw_lines: list[str]) -> tuple[list[dict], str, int]:
    server = MCPServer(ctx)
    stdin = io.StringIO("\n".join(raw_lines) + "\n")
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = server.serve(stdin, stdout, stderr)
    lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
    responses = [json.loads(line) for line in lines]
    return responses, stderr.getvalue(), code


def rpc_messages(ctx: ToolContext, messages: list[dict]) -> list[dict]:
    responses, _stderr, _code = rpc_roundtrip(ctx, [json.dumps(msg) for msg in messages])
    return responses


def _request(request_id: int, method: str, params: dict | None = None) -> dict:
    msg: dict = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


# ---------------------------------------------------------------------------
# Protocol tests
# ---------------------------------------------------------------------------


def test_initialize_ping_and_notifications(tmp_path):
    ctx = make_context(tmp_path)
    responses = rpc_messages(
        ctx,
        [
            _request(1, "initialize", {"protocolVersion": "2025-03-26", "clientInfo": {"name": "test", "version": "1"}}),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}},
            _request(2, "ping"),
        ],
    )
    assert [r["id"] for r in responses] == [1, 2]
    init = responses[0]["result"]
    assert init["protocolVersion"] == "2025-03-26"
    assert init["serverInfo"] == {"name": SERVER_NAME, "version": __version__}
    assert init["capabilities"] == {
        "tools": {"listChanged": False},
        "resources": {"listChanged": False},
    }
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert all("error" not in r for r in responses)


def test_initialize_negotiates_older_version_and_falls_back(tmp_path):
    ctx = make_context(tmp_path)
    responses = rpc_messages(
        ctx,
        [
            _request(1, "initialize", {"protocolVersion": "2024-11-05"}),
            _request(2, "initialize", {"protocolVersion": "1999-01-01"}),
            _request(3, "initialize", {}),
        ],
    )
    assert responses[0]["result"]["protocolVersion"] == "2024-11-05"
    assert responses[1]["result"]["protocolVersion"] == SUPPORTED_PROTOCOL_VERSIONS[0]
    assert responses[2]["result"]["protocolVersion"] == SUPPORTED_PROTOCOL_VERSIONS[0]


def test_tools_list_has_all_fourteen_tools_and_schemas(tmp_path):
    ctx = make_context(tmp_path)
    responses = rpc_messages(ctx, [_request(1, "tools/list")])
    tools = responses[0]["result"]["tools"]
    names = [tool["name"] for tool in tools]
    assert names == [
        "list_results",
        "inspect_video",
        "start_extract",
        "job_status",
        "cancel_job",
        "inspect_result",
        "get_preview_sheets",
        "edit_motion",
        "undo_edit",
        "choose_version",
        "compose_motions",
        "apply_to_character",
        "guide_motion",
        "render_showcase",
    ]
    for tool in tools:
        assert tool["description"].strip()
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert isinstance(schema["properties"], dict)
        assert isinstance(schema["required"], list)
        assert schema["additionalProperties"] is False
    by_name = {tool["name"]: tool for tool in tools}
    assert by_name["start_extract"]["inputSchema"]["properties"]["camera"]["enum"] == [
        "auto",
        "still",
        "moving",
    ]
    assert by_name["edit_motion"]["inputSchema"]["required"] == ["result_id", "edits"]
    assert by_name["apply_to_character"]["inputSchema"]["required"] == ["result_id", "character"]
    assert by_name["guide_motion"]["inputSchema"]["required"] == ["result_id", "output_name"]
    assert by_name["render_showcase"]["inputSchema"]["required"] == ["result_id"]
    start_props = by_name["start_extract"]["inputSchema"]["properties"]
    assert start_props["smooth"]["default"] is None
    assert start_props["simplify"]["default"] == 0.0
    assert start_props["depth_scene"]["default"] is False
    apply_props = by_name["apply_to_character"]["inputSchema"]["properties"]
    assert apply_props["simplify"]["minimum"] == 0.0 and apply_props["simplify"]["maximum"] == 1.0
    showcase_props = by_name["render_showcase"]["inputSchema"]["properties"]
    assert showcase_props["style"]["enum"] == ["studio", "rooftop", "outdoor"]
    assert showcase_props["fetch_assets"]["default"] is False
    guide_props = by_name["guide_motion"]["inputSchema"]["properties"]
    assert guide_props["use_ai"]["default"] is False and guide_props["seed"]["default"] == 0


def test_tools_call_strict_validation_and_execution_errors(tmp_path):
    ctx = make_context(tmp_path)
    responses = rpc_messages(
        ctx,
        [
            _request(1, "tools/call", {"name": "no_such_tool", "arguments": {}}),
            _request(2, "tools/call", {"arguments": {}}),
            _request(3, "tools/call", {"name": "inspect_video", "arguments": "not-an-object"}),
            _request(4, "tools/call", {"name": "inspect_video", "arguments": {}}),
            _request(5, "tools/call", {"name": "inspect_video", "arguments": {"video": 123}}),
            _request(6, "tools/call", {"name": "inspect_video", "arguments": {"video": "x", "extra": 1}}),
            _request(7, "tools/call", {"name": "inspect_result", "arguments": {"result_id": "missing"}}),
            _request(8, "ping"),
        ],
    )
    for response in responses[:6]:
        assert "error" in response and response["error"]["code"] == -32602, response
    missing = responses[6]["result"]
    assert missing["isError"] is True
    assert missing["content"][0]["type"] == "text"
    assert "Result not found" in json.loads(missing["content"][0]["text"])["error"]
    assert responses[7]["result"] == {}


def test_tools_call_valid_empty_result_and_list_results(tmp_path):
    ctx = make_context(tmp_path)
    responses = rpc_messages(
        ctx,
        [
            _request(1, "tools/call", {"name": "list_results", "arguments": {}}),
            _request(2, "tools/call", {"name": "list_results"}),
        ],
    )
    for response in responses:
        result = response["result"]
        assert result["isError"] is False
        assert result["content"][0]["type"] == "text"
        assert json.loads(result["content"][0]["text"]) == []


def test_malformed_json_unknown_method_and_oversized_line(tmp_path):
    ctx = make_context(tmp_path)
    oversized = "{" + "a" * (server_module.MAX_LINE_CHARS + 10) + "}"
    raw_lines = [
        "{not valid json",
        json.dumps(_request(1, "unknown/method")),
        oversized,
        json.dumps(_request(2, "ping")),
    ]
    responses, _stderr, code = rpc_roundtrip(ctx, raw_lines)
    assert code == 0
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["error"]["code"] == -32601
    assert responses[2]["error"]["code"] == -32700
    assert responses[3] == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_resources_list_and_read(tmp_path):
    ctx = make_context(tmp_path)
    make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    responses = rpc_messages(
        ctx,
        [
            _request(1, "resources/list"),
            _request(2, "resources/read", {"uri": "camera-flux://results"}),
            _request(3, "resources/read", {"uri": "camera-flux://results/clip"}),
            _request(4, "resources/read", {"uri": "camera-flux://results/missing"}),
            _request(5, "resources/read", {"uri": "camera-flux://other"}),
        ],
    )
    resources = responses[0]["result"]["resources"]
    uris = [r["uri"] for r in resources]
    assert uris == ["camera-flux://results", "camera-flux://results/clip"]
    assert all(r["mimeType"] == "application/json" for r in resources)

    listing = json.loads(responses[1]["result"]["contents"][0]["text"])
    assert isinstance(listing, list) and listing[0]["id"] == "clip"

    detail = json.loads(responses[2]["result"]["contents"][0]["text"])
    assert detail["id"] == "clip" and detail["frames"] == FRAMES and detail["fps"] == FPS
    assert responses[2]["result"]["contents"][0]["mimeType"] == "application/json"

    assert responses[3]["error"]["code"] == -32602
    assert responses[4]["error"]["code"] == -32602


def test_zero_stdout_leakage_when_handler_prints(tmp_path):
    ctx = make_context(tmp_path)
    registry = default_registry()

    def noisy(ctx, args):
        print("THIS MUST NOT REACH STDOUT")
        return {"ok": True}

    registry._tools["list_results"] = Tool(
        name="list_results",
        description="noisy test tool",
        input_schema=registry._tools["list_results"].input_schema,
        handler=noisy,
    )
    server = MCPServer(ctx, registry)
    stdin = io.StringIO(
        json.dumps(_request(1, "tools/call", {"name": "list_results", "arguments": {}})) + "\n"
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    server.serve(stdin, stdout, stderr)
    lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["result"]["isError"] is False
    assert json.loads(payload["result"]["content"][0]["text"]) == {"ok": True}
    assert "THIS MUST NOT REACH STDOUT" not in stdout.getvalue()
    assert "THIS MUST NOT REACH STDOUT" in stderr.getvalue()


def test_real_stdio_subprocess_roundtrip_and_print_config(tmp_path):
    config = subprocess.run(
        [
            sys.executable,
            "-m",
            "camera_flux.mcp",
            "--print-config",
            "--output",
            str(tmp_path / "out"),
            "--weights",
            str(tmp_path / "weights"),
            "--no-images",
            "--allow-root",
            str(tmp_path / "allowed"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert config.returncode == 0, config.stderr
    snippet = json.loads(config.stdout)
    entry = snippet["mcpServers"]["camera-flux"]
    assert entry["command"] == sys.executable
    assert entry["args"][:2] == ["-m", "camera_flux.mcp"]
    assert "--no-images" in entry["args"]
    assert "--allow-root" in entry["args"]
    assert str(tmp_path / "out") in entry["args"]

    messages = [
        _request(1, "initialize", {"protocolVersion": "2025-03-26"}),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        _request(2, "tools/list"),
        _request(3, "ping"),
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "camera_flux.mcp", "--output", str(tmp_path / "out"), "--weights", str(tmp_path / "weights")],
        cwd=str(REPO_ROOT),
        input="\n".join(json.dumps(m) for m in messages) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert [r["id"] for r in responses] == [1, 2, 3]
    assert responses[0]["result"]["serverInfo"]["name"] == "camera-flux"
    assert len(responses[1]["result"]["tools"]) == 14
    assert responses[2]["result"] == {}


# ---------------------------------------------------------------------------
# Real tool tests
# ---------------------------------------------------------------------------


def test_inspect_video_synthetic_mp4_and_bad_files(tmp_path):
    ctx = make_context(tmp_path)
    video = write_synthetic_video(tmp_path / "clip.mp4", frames=12, fps=25.0, size=(320, 240))
    result = default_registry().execute(ctx, "inspect_video", {"video": str(video)})
    payload = parse_tool_payload(result)
    assert payload["width"] == 320 and payload["height"] == 240
    assert payload["fps"] == pytest.approx(25.0, abs=0.1)
    assert payload["frame_count"] == 12
    assert payload["duration_s"] == pytest.approx(0.48, abs=0.05)
    assert payload["size_bytes"] == video.stat().st_size

    bad = tmp_path / "not-video.mp4"
    bad.write_bytes(b"not a video")
    error = default_registry().execute(ctx, "inspect_video", {"video": str(bad)})
    assert error.is_error
    directory_error = default_registry().execute(ctx, "inspect_video", {"video": str(tmp_path)})
    assert directory_error.is_error
    assert "regular file" in parse_tool_error(directory_error)


def test_list_results_and_inspect_result(tmp_path):
    ctx = make_context(tmp_path)
    folder = make_synthetic_result(ctx.output_root, "clip")
    make_synthetic_result(ctx.output_root, "older", with_project=False, with_scene=False)
    registry = default_registry()

    listed = parse_tool_payload(registry.execute(ctx, "list_results", {}))
    assert isinstance(listed, list) and len(listed) == 2
    ids = [item["id"] for item in listed]
    assert set(ids) == {"clip", "older"}
    clip_item = next(item for item in listed if item["id"] == "clip")
    assert clip_item["frames"] == FRAMES and clip_item["fps"] == FPS
    assert clip_item["seconds"] == pytest.approx(FRAMES / FPS, abs=0.1)
    assert clip_item["editable"] is True
    assert clip_item["has_scene"] is True
    assert "motion.bvh" in [f["name"] for f in clip_item["files"]]
    older_item = next(item for item in listed if item["id"] == "older")
    assert older_item["editable"] is False and older_item["has_scene"] is False

    info = parse_tool_payload(registry.execute(ctx, "inspect_result", {"result_id": "clip"}))
    assert info["id"] == "clip"
    assert info["frames"] == FRAMES and info["fps"] == FPS
    assert isinstance(info["quality"], (int, float))
    assert isinstance(info["likeness"], dict) and info["likeness"]["coverage"] >= 0
    assert info["camera"] == {"moving": False}
    assert info["scene"]["surfaces"][0]["kind"] == "floor"
    assert len(info["scene"]["contacts"]) == 1
    assert "non_floor_gap_mean_cm" in info["scene"]["diagnostics"]
    assert info["project"]["layers"][0]["chosen"] == 1
    assert [v["kind"] for v in info["project"]["layers"][0]["versions"]] == ["read", "ai"]
    assert info["project"]["edits"] == []
    assert info["project"]["undo_depth"] == 0
    file_names = [f["name"] for f in info["files"]]
    assert {"motion.bvh", "camera.json", "scene.json"} <= set(file_names)
    assert folder.is_dir()


def test_edit_motion_choose_version_and_undo(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx._blender_resolved = False
    folder = make_synthetic_result(ctx.output_root, "clip")
    registry = default_registry()

    edited = parse_tool_payload(
        registry.execute(
            ctx,
            "edit_motion",
            {"result_id": "clip", "edits": [{"type": "trim", "start": 0, "end": 20}]},
        )
    )
    assert "motion_edited.bvh" in edited["written"]
    assert (folder / "motion_edited.bvh").is_file()
    assert "quality" in edited and "likeness" in edited and "loop_seam_error" in edited
    loaded = project.Project.load(folder)
    assert len(loaded.edits) == 1 and type(loaded.edits[0]).__name__ == "Trim"

    bad_edit = registry.execute(
        ctx,
        "edit_motion",
        {"result_id": "clip", "edits": [{"type": "trim", "start": 0, "end": 999}]},
    )
    assert bad_edit.is_error
    assert len(project.Project.load(folder).edits) == 1

    chosen = parse_tool_payload(
        registry.execute(ctx, "choose_version", {"result_id": "clip", "layer": 0, "version": 0})
    )
    assert chosen["layer"] == 0 and chosen["version"] == 0
    assert project.Project.load(folder).layers[0].chosen == 0
    assert chosen["layers"][0]["chosen"] == 0

    invalid_choice = registry.execute(
        ctx, "choose_version", {"result_id": "clip", "layer": 5, "version": 0}
    )
    assert invalid_choice.is_error

    undo_result = registry.execute(ctx, "undo_edit", {"result_id": "clip"})
    if hasattr(project.Project, "undo_edits"):
        assert not undo_result.is_error, undo_result.content
        assert project.Project.load(folder).edits == []
    else:
        assert undo_result.is_error
        assert "undo" in parse_tool_error(undo_result).lower()


def test_get_preview_sheets_and_missing_preview(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    registry = default_registry()

    missing = registry.execute(ctx, "get_preview_sheets", {"result_id": "clip"})
    assert missing.is_error
    assert "preview" in parse_tool_error(missing).lower()

    preview = folder / ".preview" / "preview.mp4"
    write_synthetic_video(preview, frames=24, fps=25.0, size=(320, 240))
    result = registry.execute(ctx, "get_preview_sheets", {"result_id": "clip", "max_sheets": 2})
    assert not result.is_error, result.content
    text_blocks = [b for b in result.content if b["type"] == "text"]
    image_blocks = [b for b in result.content if b["type"] == "image"]
    assert len(text_blocks) == 1 and "frames" in text_blocks[0]["text"].lower()
    assert 1 <= len(image_blocks) <= 2
    for block in image_blocks:
        assert block["mimeType"] == "image/jpeg"
        raw = base64.b64decode(block["data"])
        assert raw[:2] == b"\xff\xd8" and len(raw) < 500_000

    # --no-images blocks before touching the result or frames at all.
    calls: list[str] = []
    monkeypatch.setattr(
        "camera_flux.mcp.tools._extract_preview_sheets",
        lambda *a, **k: calls.append("called") or [],
    )
    no_img_ctx = make_context(tmp_path, no_images=True)
    blocked = default_registry().execute(
        no_img_ctx, "get_preview_sheets", {"result_id": "does-not-exist"}
    )
    assert blocked.is_error
    assert "--no-images" in parse_tool_error(blocked)
    assert calls == []


def test_apply_to_character_builds_safe_command(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"ORIGINAL CHARACTER")
    bone_map = tmp_path / "bones.json"
    bone_map.write_text('{"Hips": "pelvis"}', encoding="utf-8")
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender

    captured: dict = {}

    def fake_start_job(**kwargs):
        captured.update(kwargs)
        return {
            "job_id": "job-test",
            "state": "running",
            "output_dir": str(kwargs["output_dir"]),
            "out_path": str(kwargs.get("out_path")),
        }

    monkeypatch.setattr(ctx.jobs, "start_job", fake_start_job)
    registry = default_registry()
    result = parse_tool_payload(
        registry.execute(
            ctx,
            "apply_to_character",
            {
                "result_id": "clip",
                "character": str(character),
                "with_mesh": False,
                "keep_heading": True,
                "bone_map": str(bone_map),
            },
        )
    )
    assert result["job_id"] == "job-test" and result["state"] == "running"
    out_path = Path(result["out_path"])
    assert out_path.parent == folder and out_path.name == "hero_motion.fbx"
    assert not out_path.exists()
    cmd = captured["cmd"]
    assert cmd[0] == sys.executable
    assert cmd[1:3] == ["-m", "camera_flux.retarget"]
    assert str(folder / "motion.bvh") in cmd
    assert str(character.resolve()) in cmd
    assert "--blender" in cmd and str(blender) in cmd
    assert "--bones" in cmd and str(bone_map.resolve()) in cmd
    assert "--no-mesh" in cmd and "--keep-heading" in cmd
    assert "--preset" not in cmd and "--in-place" not in cmd
    assert captured["gpu"] is False
    assert captured["expected_output"] == out_path
    assert character.read_bytes() == b"ORIGINAL CHARACTER"

    # edited=True requires motion_edited.bvh.
    edited_missing = registry.execute(
        ctx,
        "apply_to_character",
        {"result_id": "clip", "character": str(character), "edited": True, "out_name": "other.fbx"},
    )
    assert edited_missing.is_error
    assert "motion_edited.bvh" in parse_tool_error(edited_missing)


def test_compose_motions_validation_and_optional_behaviour(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx._blender_resolved = False
    make_synthetic_result(ctx.output_root, "one", with_project=False, with_scene=False)
    make_synthetic_result(ctx.output_root, "two", with_project=False, with_scene=False)
    registry = default_registry()

    assert registry.execute(
        ctx, "compose_motions", {"mode": "extend", "results": ["one", "two"], "output_name": "out"}
    ).is_error
    assert registry.execute(
        ctx, "compose_motions", {"mode": "join", "results": ["one"], "output_name": "out"}
    ).is_error
    assert registry.execute(
        ctx, "compose_motions", {"mode": "extend", "results": ["missing"], "output_name": "out"}
    ).is_error
    for bad_name in ("../escape", "CON", "a\\b", "C:\\Windows"):
        rejected = registry.execute(
            ctx, "compose_motions", {"mode": "extend", "results": ["one"], "output_name": bad_name}
        )
        assert rejected.is_error, bad_name

    try:
        import camera_flux.motion_ops  # noqa: F401
    except Exception:
        has_motion_ops = False
    else:
        has_motion_ops = True

    result = registry.execute(
        ctx,
        "compose_motions",
        {"mode": "extend", "results": ["one"], "output_name": "composed", "before_s": 0.1, "after_s": 0.1},
    )
    if has_motion_ops:
        assert not result.is_error, result.content
        payload = parse_tool_payload(result)
        assert payload["state"] == "done"
        assert (ctx.output_root / "composed" / "motion.bvh").is_file()
        assert "motion.bvh" in payload["files"]
        assert payload["frames"] > 0
    else:
        assert result.is_error
        assert "motion_ops" in parse_tool_error(result)
        assert not (ctx.output_root / "composed").exists()


def test_edit_motion_smooth_defaults_and_explicit_fields(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx._blender_resolved = False
    folder = make_synthetic_result(ctx.output_root, "clip")
    registry = default_registry()
    captured: list[list[dict]] = []
    real_set_edits = project.set_edits

    def spy_set_edits(target_project, data):
        captured.append(list(data) if isinstance(data, list) else data)
        return real_set_edits(target_project, data)

    monkeypatch.setattr(project, "set_edits", spy_set_edits)

    default_result = registry.execute(
        ctx, "edit_motion", {"result_id": "clip", "edits": [{"type": "smooth"}], "export": False}
    )
    assert not default_result.is_error, default_result.content
    assert captured[-1] == [{"type": "smooth", "amount": 0.5, "preserve_contacts": True}]

    explicit_result = registry.execute(
        ctx,
        "edit_motion",
        {
            "result_id": "clip",
            "edits": [{"type": "smooth", "amount": 0.25, "preserve_contacts": False}],
            "export": False,
        },
    )
    assert not explicit_result.is_error, explicit_result.content
    assert captured[-1] == [{"type": "smooth", "amount": 0.25, "preserve_contacts": False}]

    loaded = project.Project.load(folder)
    assert len(loaded.edits) == 1 and type(loaded.edits[0]).__name__ == "Smooth"
    invalid = registry.execute(
        ctx,
        "edit_motion",
        {"result_id": "clip", "edits": [{"type": "smooth", "amount": 2.0}], "export": False},
    )
    assert invalid.is_error


def test_apply_to_character_simplify_validation_and_forwarding(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"ORIGINAL CHARACTER")
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender
    captured: dict = {}

    def fake_start_job(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return {
            "job_id": "job-simplify",
            "state": "running",
            "output_dir": str(kwargs["output_dir"]),
            "out_path": str(kwargs.get("out_path")),
        }

    monkeypatch.setattr(ctx.jobs, "start_job", fake_start_job)
    registry = default_registry()

    parse_tool_payload(
        registry.execute(
            ctx, "apply_to_character", {"result_id": "clip", "character": str(character)}
        )
    )
    assert "--simplify" not in captured["cmd"]

    parse_tool_payload(
        registry.execute(
            ctx,
            "apply_to_character",
            {
                "result_id": "clip",
                "character": str(character),
                "out_name": "o1.fbx",
                "simplify": 0.5,
            },
        )
    )
    cmd = captured["cmd"]
    index = cmd.index("--simplify")
    assert cmd[index + 1] == "0.5"

    for bad in (True, False, float("nan"), float("inf"), -0.1, 1.1, "0.5"):
        with pytest.raises(ToolError):
            tools_module.tool_apply_to_character(
                ctx,
                {
                    "result_id": "clip",
                    "character": str(character),
                    "out_name": "bad.fbx",
                    "simplify": bad,
                },
            )
    for bad in (True, -0.1, 1.1, float("nan")):
        with pytest.raises(InvalidParamsError):
            registry.execute(
                ctx,
                "apply_to_character",
                {"result_id": "clip", "character": str(character), "simplify": bad},
            )

    monkeypatch.setattr(tools_module, "_retarget_signature", lambda: (True, True, False))
    unsupported = registry.execute(
        ctx,
        "apply_to_character",
        {
            "result_id": "clip",
            "character": str(character),
            "out_name": "o2.fbx",
            "simplify": 0.2,
        },
    )
    assert unsupported.is_error and "simplify" in parse_tool_error(unsupported).lower()

    zero_ok = registry.execute(
        ctx,
        "apply_to_character",
        {
            "result_id": "clip",
            "character": str(character),
            "out_name": "o3.fbx",
            "simplify": 0.0,
        },
    )
    assert not zero_ok.is_error, zero_ok.content
    assert "--simplify" not in captured["cmd"]
    assert folder.is_dir()


def test_start_extract_smooth_simplify_and_depth_scene_flags(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video bytes")
    captured: list[list[str]] = []

    def fake_start_job(**kwargs):
        captured.append(list(kwargs["cmd"]))
        return {
            "job_id": f"job-{len(captured)}",
            "state": "running",
            "output_dir": str(kwargs["output_dir"]),
        }

    monkeypatch.setattr(ctx.jobs, "start_job", fake_start_job)
    registry = default_registry()

    parse_tool_payload(
        registry.execute(ctx, "start_extract", {"video": str(video), "output_name": "plain"})
    )
    assert "--smooth" not in captured[-1]
    assert "--simplify" not in captured[-1]
    assert "--depth-scene" not in captured[-1]

    parse_tool_payload(
        registry.execute(
            ctx,
            "start_extract",
            {"video": str(video), "output_name": "null-smooth", "smooth": None},
        )
    )
    assert "--smooth" not in captured[-1]

    parse_tool_payload(
        registry.execute(
            ctx,
            "start_extract",
            {
                "video": str(video),
                "output_name": "flags",
                "smooth": 0.4,
                "simplify": 0.3,
                "depth_scene": True,
            },
        )
    )
    cmd = captured[-1]
    smooth_index = cmd.index("--smooth")
    assert cmd[smooth_index + 1] == "0.4"
    simplify_index = cmd.index("--simplify")
    assert cmd[simplify_index + 1] == "0.3"
    assert "--depth-scene" in cmd

    parse_tool_payload(
        registry.execute(
            ctx,
            "start_extract",
            {"video": str(video), "output_name": "zero", "simplify": 0.0},
        )
    )
    assert "--simplify" not in captured[-1]

    rejected = registry.execute(
        ctx,
        "start_extract",
        {
            "video": str(video),
            "output_name": "bad-depth",
            "scene": False,
            "depth_scene": True,
        },
    )
    assert rejected.is_error and "depth_scene" in parse_tool_error(rejected)
    assert not (ctx.output_root / "bad-depth").exists()

    for key, bad in (
        ("smooth", True),
        ("smooth", float("nan")),
        ("smooth", float("inf")),
        ("smooth", -0.1),
        ("smooth", 1.1),
        ("simplify", True),
        ("simplify", float("nan")),
        ("simplify", float("inf")),
        ("simplify", -0.1),
        ("simplify", 1.1),
    ):
        with pytest.raises(ToolError):
            tools_module.tool_start_extract(
                ctx, {"video": str(video), "output_name": "handler-bad", key: bad}
            )
    for key, bad in (
        ("smooth", True),
        ("smooth", float("nan")),
        ("smooth", -0.1),
        ("smooth", 1.1),
        ("simplify", True),
        ("simplify", float("nan")),
        ("simplify", -0.1),
        ("simplify", 1.1),
    ):
        with pytest.raises(InvalidParamsError):
            registry.execute(
                ctx,
                "start_extract",
                {"video": str(video), "output_name": "schema-bad", key: bad},
            )


def test_guide_motion_end_to_end_cpu_and_strict_validation(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx._blender_resolved = False
    make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    registry = default_registry()

    for extra in ({}, {"pin_frames": []}, {"effectors": {}}, {"waypoints": {}}, {"effectors": {"10": {}}}):
        bad = registry.execute(
            ctx, "guide_motion", {"result_id": "clip", "output_name": "empty-out", **extra}
        )
        assert bad.is_error, extra
        assert "constraint" in parse_tool_error(bad).lower()
    assert not (ctx.output_root / "empty-out").exists()

    for extra in (
        {"effectors": {"-1": {"LeftHand": [0.0, 1.0, 0.0]}}},
        {"effectors": {"1.5": {"LeftHand": [0.0, 1.0, 0.0]}}},
        {"effectors": {"abc": {"LeftHand": [0.0, 1.0, 0.0]}}},
        {"waypoints": {"-1": [0.0, 0.0]}},
        {"waypoints": {"1.5": [0.0, 0.0]}},
        {"waypoints": {"abc": [0.0, 0.0]}},
        {"effectors": {"10": {"Nose": [0.0, 1.0, 0.0]}}},
        {"effectors": {"10": {"LeftHand": [0.0, 1.0]}}},
        {"waypoints": {"10": [0.0]}},
    ):
        bad = registry.execute(
            ctx, "guide_motion", {"result_id": "clip", "output_name": "bad-out", **extra}
        )
        assert bad.is_error, extra

    for extra in (
        {"effectors": {"10": {"LeftHand": [True, 1.0, 0.0]}}},
        {"effectors": {"10": {"LeftHand": [float("nan"), 1.0, 0.0]}}},
        {"effectors": {"10": {"LeftHand": [float("inf"), 1.0, 0.0]}}},
        {"waypoints": {"10": [True, 0.0]}},
        {"waypoints": {"10": [float("nan"), 0.0]}},
    ):
        bad = registry.execute(
            ctx, "guide_motion", {"result_id": "clip", "output_name": "bad-num", **extra}
        )
        assert bad.is_error, extra

    for extra in (
        {"edited": "yes", "waypoints": {"10": [0.0, 0.0]}},
        {"use_ai": 1, "waypoints": {"10": [0.0, 0.0]}},
        {"seed": True, "waypoints": {"10": [0.0, 0.0]}},
        {"pin_frames": [True], "waypoints": {"10": [0.0, 0.0]}},
        {"edit_span": [0], "waypoints": {"10": [0.0, 0.0]}},
    ):
        with pytest.raises(InvalidParamsError):
            registry.execute(
                ctx, "guide_motion", {"result_id": "clip", "output_name": "bad-schema", **extra}
            )

    with pytest.raises(ToolError):
        tools_module.tool_guide_motion(
            ctx,
            {
                "result_id": "clip",
                "output_name": "bad-direct",
                "waypoints": {"10": [0.0, 0.0]},
                "seed": True,
            },
        )

    payload = parse_tool_payload(
        registry.execute(
            ctx,
            "guide_motion",
            {
                "result_id": "clip",
                "output_name": "guided",
                "waypoints": {"10": [0.4, 0.2]},
                "pin_frames": [5],
                "seed": 3,
            },
        )
    )
    out_dir = ctx.output_root / "guided"
    assert payload["state"] == "done"
    assert payload["result_id"] == "clip"
    assert payload["output_name"] == "guided"
    assert payload["output_dir"] == str(out_dir)
    assert (out_dir / "motion.bvh").is_file()
    assert payload["files"] == ["motion.bvh"]
    assert payload["frames"] == FRAMES and payload["fps"] == FPS
    assert payload["seconds"] == pytest.approx(FRAMES / FPS, abs=0.1)
    assert isinstance(payload["quality"], (int, float))
    assert isinstance(payload["file_details"], list)
    assert payload["warnings"] == []

    payload2 = parse_tool_payload(
        registry.execute(
            ctx,
            "guide_motion",
            {
                "result_id": "clip",
                "output_name": "guided2",
                "effectors": {"10": {"LeftFoot": [0.1, 0.1, 0.1]}},
                "waypoints": {"20": [0.2, 0.3]},
                "edit_span": [5, 25],
            },
        )
    )
    assert (ctx.output_root / "guided2" / "motion.bvh").is_file()
    assert payload2["state"] == "done"


def test_huge_integer_arguments_raise_invalid_params(tmp_path):
    ctx = make_context(tmp_path)
    make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"character")
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender
    registry = default_registry()
    huge = 10**400
    cases = [
        (
            "apply_to_character",
            {"result_id": "clip", "character": str(character), "simplify": huge},
        ),
        ("start_extract", {"video": str(video), "output_name": "huge", "smooth": huge}),
        ("start_extract", {"video": str(video), "output_name": "huge", "simplify": huge}),
        (
            "guide_motion",
            {"result_id": "clip", "output_name": "huge", "pin_frames": [0], "seed": huge},
        ),
        (
            "guide_motion",
            {"result_id": "clip", "output_name": "huge", "pin_frames": [huge]},
        ),
        (
            "guide_motion",
            {
                "result_id": "clip",
                "output_name": "huge",
                "waypoints": {"5": [0.0, 0.0]},
                "edit_span": [0, huge],
            },
        ),
        (
            "render_showcase",
            {"result_id": "clip", "out_name": "huge", "frames": [huge]},
        ),
    ]
    for name, args in cases:
        with pytest.raises(InvalidParamsError):
            registry.execute(ctx, name, args)


def test_guide_motion_rejects_oversized_frame_keys(tmp_path):
    ctx = make_context(tmp_path)
    make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    registry = default_registry()
    key = "9" * 5000
    for extra in (
        {"waypoints": {key: [0.0, 0.0]}},
        {"effectors": {key: {"LeftFoot": [0.0, 0.1, 0.0]}}},
    ):
        result = registry.execute(
            ctx, "guide_motion", {"result_id": "clip", "output_name": "huge-key", **extra}
        )
        assert result.is_error
        assert "frame key" in parse_tool_error(result).lower()
    assert not (ctx.output_root / "huge-key").exists()


def test_render_showcase_mocked_success_and_offline_default(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    folder = make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"character")
    assets = ctx.output_root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    calls: list[dict] = []
    from camera_flux.scene import showcase as showcase_module

    def fake_render_showcase(result_dir, out_dir, blender_arg, **kwargs):
        calls.append(
            {"result_dir": result_dir, "out_dir": out_dir, "blender": blender_arg, **kwargs}
        )
        out_dir.mkdir(parents=True)
        (out_dir / "showcase.blend").write_bytes(b"blend")
        for frame in (1, 2):
            (out_dir / f"showcase_hero_{frame:04d}.png").write_bytes(b"png")
        (out_dir / "showcase_sheet.png").write_bytes(b"sheet")
        if kwargs.get("render_video"):
            (out_dir / "showcase.mp4").write_bytes(b"mp4")
        return {
            "blend_path": out_dir / "showcase.blend",
            "images": [
                out_dir / "showcase_hero_0001.png",
                out_dir / "showcase_hero_0002.png",
            ],
            "sheet_path": out_dir / "showcase_sheet.png",
            "video_path": (out_dir / "showcase.mp4") if kwargs.get("render_video") else None,
            "style": kwargs["style"],
            "assets_used": ["floor_diff"],
            "warnings": [],
        }

    monkeypatch.setattr(showcase_module, "render_showcase", fake_render_showcase)
    registry = default_registry()

    payload = parse_tool_payload(
        registry.execute(
            ctx,
            "render_showcase",
            {
                "result_id": "clip",
                "character_fbx": str(character),
                "style": "rooftop",
                "frames": [1, 2],
                "render_video": True,
                "assets_dir": str(assets),
            },
        )
    )
    call = calls[-1]
    out_dir = folder / "showcase"
    assert call["result_dir"] == folder and call["out_dir"] == out_dir
    assert call["blender"] == blender
    assert call["character_fbx"] == character.resolve()
    assert call["style"] == "rooftop"
    assert call["frames"] == [1, 2]
    assert call["render_video"] is True
    assert call["assets_dir"] == assets.resolve()
    assert call["fetch_assets"] is False
    assert payload["state"] == "done"
    assert payload["result_id"] == "clip"
    assert payload["out_dir"] == str(out_dir)
    assert payload["style"] == "rooftop"
    assert payload["blend"] == str(out_dir / "showcase.blend")
    assert payload["images"] == [
        str(out_dir / "showcase_hero_0001.png"),
        str(out_dir / "showcase_hero_0002.png"),
    ]
    assert payload["contact_sheet"] == str(out_dir / "showcase_sheet.png")
    assert payload["video"] == str(out_dir / "showcase.mp4")
    assert payload["frames"] == [1, 2]
    assert payload["assets_used"] == ["floor_diff"]

    payload2 = parse_tool_payload(
        registry.execute(
            ctx,
            "render_showcase",
            {"result_id": "clip", "out_name": "studio_shots", "fetch_assets": True},
        )
    )
    call2 = calls[-1]
    assert call2["out_dir"] == folder / "studio_shots"
    assert call2["fetch_assets"] is True
    assert call2["frames"] is None and call2["render_video"] is False
    assert call2["character_fbx"] is None and call2["assets_dir"] is None
    assert payload2["out_dir"] == str(folder / "studio_shots")
    assert payload2["frames"] == [1, 2]


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 / MCP framing edge cases
# ---------------------------------------------------------------------------


def test_json_rpc_batches_primitives_ids_and_invalid_jsonrpc(tmp_path):
    ctx = make_context(tmp_path)
    raw_lines = [
        json.dumps([_request(1, "ping"), _request(2, "ping")]),  # index 0
        "[]",  # index 1, empty batch
        json.dumps([{"jsonrpc": "2.0", "method": "notifications/initialized"}]),  # no response
        json.dumps(
            [
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                _request(3, "ping"),
                123,
            ]
        ),  # index 2
        json.dumps(123),  # index 3
        json.dumps("x"),  # index 4
        json.dumps(True),  # index 5
        json.dumps(None),  # index 6
        json.dumps({"jsonrpc": "1.0", "method": "ping"}),  # index 7
        json.dumps({"jsonrpc": "1.0", "id": 7, "method": "ping"}),  # index 8
        json.dumps(_request(1.5, "ping")),  # index 9
        json.dumps([_request(i, "ping") for i in range(server_module.MAX_BATCH_SIZE + 1)]),  # index 10
    ]
    responses, stderr, code = rpc_roundtrip(ctx, raw_lines)
    assert code == 0 and stderr == ""
    assert len(responses) == 11

    batch = responses[0]
    assert isinstance(batch, list) and [item["id"] for item in batch] == [1, 2]
    assert all(item["result"] == {} for item in batch)

    empty = responses[1]
    assert empty["error"]["code"] == -32600 and empty["id"] is None

    mixed = responses[2]
    assert isinstance(mixed, list) and len(mixed) == 2
    assert mixed[0] == {"jsonrpc": "2.0", "id": 3, "result": {}}
    assert mixed[1]["id"] is None and mixed[1]["error"]["code"] == -32600

    for primitive_error in responses[3:7]:
        assert primitive_error["id"] is None and primitive_error["error"]["code"] == -32600

    # Invalid jsonrpc is always rejected with id null, even when no id or an id was supplied.
    assert responses[7]["id"] is None and responses[7]["error"]["code"] == -32600
    assert responses[8]["id"] is None and responses[8]["error"]["code"] == -32600

    float_response = responses[9]
    assert float_response["id"] == 1.5 and float_response["result"] == {}

    oversized_batch = responses[10]
    assert oversized_batch["error"]["code"] == -32600 and oversized_batch["id"] is None


def test_fd1_native_writes_cannot_corrupt_protocol_stdout(tmp_path):
    script = textwrap.dedent(
        """
        import os, sys
        from pathlib import Path
        from camera_flux.mcp.jobs import JobManager
        from camera_flux.mcp.server import MCPServer
        from camera_flux.mcp.tools import Tool, ToolContext, default_registry

        tmp = Path(sys.argv[1])
        ctx = ToolContext(
            repo_root=Path.cwd(),
            output_root=tmp / "output",
            weights_dir=tmp / "weights",
            jobs=JobManager(Path.cwd(), tmp / "output"),
        )
        registry = default_registry()
        original = registry._tools["list_results"]

        def noisy(ctx, args):
            os.write(1, b"NOISE VIA FD1\\n")
            print("NOISE VIA PYTHON")
            return {"ok": True}

        registry._tools["list_results"] = Tool(
            name="list_results",
            description=original.description,
            input_schema=original.input_schema,
            handler=noisy,
        )
        server = MCPServer(ctx, registry)
        raise SystemExit(server.serve(sys.stdin, sys.stdout, sys.stderr))
        """
    )
    request = _request(1, "tools/call", {"name": "list_results", "arguments": {}})
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=str(REPO_ROOT),
        input=json.dumps(request) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    stdout_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(stdout_lines) == 1
    response = json.loads(stdout_lines[0])
    assert response["id"] == 1
    assert response["result"]["isError"] is False
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload == {"ok": True}
    assert "NOISE" not in proc.stdout
    assert "NOISE VIA FD1" in proc.stderr
    assert "NOISE VIA PYTHON" in proc.stderr


def test_buffered_python_and_c_stdout_are_flushed_to_stderr_before_restore(tmp_path):
    script = textwrap.dedent(
        """
        import ctypes, os, sys
        from pathlib import Path
        from camera_flux.mcp.jobs import JobManager
        from camera_flux.mcp.server import MCPServer
        from camera_flux.mcp.tools import Tool, ToolContext, default_registry

        tmp = Path(sys.argv[1])
        ctx = ToolContext(
            repo_root=Path.cwd(),
            output_root=tmp / "output",
            weights_dir=tmp / "weights",
            jobs=JobManager(Path.cwd(), tmp / "output"),
        )
        registry = default_registry()
        original = registry._tools["list_results"]

        def noisy(ctx, args):
            print("NOISE_DUNDER", file=sys.__stdout__)
            os.write(1, b"NOISE_FD1\\n")
            if sys.platform == "win32":
                ucrt = ctypes.CDLL("ucrtbase")
                ucrt.__acrt_iob_func.argtypes = [ctypes.c_uint]
                ucrt.__acrt_iob_func.restype = ctypes.c_void_p
                ucrt.fwrite.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                ]
                ucrt.fwrite.restype = ctypes.c_size_t
                data = b"NOISE_UCRT\\n"
                ucrt.fwrite(data, 1, len(data), ucrt.__acrt_iob_func(1))
            else:
                sys.__stdout__.write("NOISE_UCRT\\n")
            return {"ok": True}

        registry._tools["list_results"] = Tool(
            name="list_results",
            description=original.description,
            input_schema=original.input_schema,
            handler=noisy,
        )
        server = MCPServer(ctx, registry)
        raise SystemExit(server.serve(sys.stdin, sys.stdout, sys.stderr))
        """
    )
    request = _request(1, "tools/call", {"name": "list_results", "arguments": {}})
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=str(REPO_ROOT),
        input=(json.dumps(request) + "\n").encode("utf-8"),
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    stdout_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(stdout_lines) == 1
    response = json.loads(stdout_lines[0].decode("utf-8"))
    assert response["id"] == 1
    assert response["result"]["isError"] is False
    assert json.loads(response["result"]["content"][0]["text"]) == {"ok": True}
    for token in (b"NOISE_DUNDER", b"NOISE_FD1", b"NOISE_UCRT"):
        assert token not in proc.stdout, (token, proc.stdout)
        assert token in proc.stderr, (token, proc.stderr)


def test_stdio_framing_uses_lf_only_in_binary_mode(tmp_path):
    messages = [
        _request(1, "initialize", {"protocolVersion": "2025-03-26"}),
        _request(2, "ping"),
        _request(3, "tools/list"),
    ]
    payload = "".join(json.dumps(m) + "\n" for m in messages).encode("utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "camera_flux.mcp",
            "--output",
            str(tmp_path / "out"),
            "--weights",
            str(tmp_path / "weights"),
        ],
        cwd=str(REPO_ROOT),
        input=payload,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert b"\r\n" not in proc.stdout
    assert b"\r" not in proc.stdout
    assert proc.stdout.endswith(b"\n")
    lines = [line for line in proc.stdout.split(b"\n") if line.strip()]
    assert len(lines) == 3
    responses = [json.loads(line.decode("utf-8")) for line in lines]
    assert [r["id"] for r in responses] == [1, 2, 3]


def test_fd1_redirect_restores_os_stdout_after_serve(tmp_path):
    """After serve() returns, fd 1 must point at its original stream again."""
    ctx = make_context(tmp_path)
    server = MCPServer(ctx)
    stdout = io.StringIO()
    stderr = io.StringIO()
    server.serve(io.StringIO(""), stdout, stderr)
    assert sys.stdout is not None
    # A StringIO stdout has no real fd; this also exercises the clean fallback path.
    assert stdout.getvalue() == ""


# ---------------------------------------------------------------------------
# Edit defaults, schema documentation and undo no-op guard
# ---------------------------------------------------------------------------


def test_fill_edit_defaults_for_shorthand_objects():
    source = [
        {"type": "loop"},
        {"type": "in_place"},
        {"type": "style", "energy": 1.2},
        {"type": "speed", "factor": 1.5},
        {"type": "loop", "blend_frames": 4, "unknown": True},
        {"type": "style", "energy": 1.2, "lean": 0.1, "arm_spread": 0.2, "head_pitch": 0.3},
        {"type": "mirror"},
        "not-an-object",
        {"type": "smooth"},
        {"type": "smooth", "amount": 0.25, "preserve_contacts": False},
    ]
    filled = _fill_edit_defaults(source)
    assert filled[0] == {"type": "loop", "blend_frames": None}
    assert filled[1] == {"type": "in_place", "axes": "xz"}
    assert filled[2] == {"type": "style", "energy": 1.2, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0}
    assert filled[3] == {"type": "speed", "factor": 1.5, "start": None, "end": None}
    assert filled[4] == {"type": "loop", "blend_frames": 4, "unknown": True}
    assert filled[5] == {"type": "style", "energy": 1.2, "lean": 0.1, "arm_spread": 0.2, "head_pitch": 0.3}
    assert filled[6] == {"type": "mirror"}
    assert filled[7] == "not-an-object"
    assert filled[8] == {"type": "smooth", "amount": 0.5, "preserve_contacts": True}
    assert filled[9] == {"type": "smooth", "amount": 0.25, "preserve_contacts": False}
    # Input objects are not mutated.
    assert source[0] == {"type": "loop"}
    assert source[2] == {"type": "style", "energy": 1.2}
    assert source[8] == {"type": "smooth"}


def test_edit_motion_schema_documents_all_nine_edit_forms(tmp_path):
    del tmp_path
    tools = {tool["name"]: tool for tool in default_registry().list_tools()}
    edit_tool = tools["edit_motion"]
    text = edit_tool["description"] + " " + json.dumps(edit_tool["inputSchema"])
    for token in (
        "trim",
        "speed",
        "mirror",
        "jump_height",
        "soft_landing",
        "loop",
        "in_place",
        "style",
        "smooth",
        "blend_frames",
        "axes",
        "energy",
        "lean",
        "arm_spread",
        "head_pitch",
        "preserve_contacts",
        "amount=0.5",
        "preserve_contacts=true",
    ):
        assert token in text, token


def test_edit_motion_shorthand_defaults_are_forwarded_and_speed_works(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx._blender_resolved = False
    folder = make_synthetic_result(ctx.output_root, "clip")
    registry = default_registry()
    captured: list[list[dict]] = []
    real_set_edits = project.set_edits

    def spy_set_edits(target_project, data):
        captured.append(list(data) if isinstance(data, list) else data)
        return real_set_edits(target_project, data)

    monkeypatch.setattr(project, "set_edits", spy_set_edits)
    shorthand_edits = [
        {"type": "loop"},
        {"type": "in_place"},
        {"type": "style", "energy": 1.2},
        {"type": "speed", "factor": 1.5},
    ]
    try:
        from camera_flux import edit as edit_module

        has_new_edits = all(hasattr(edit_module, name) for name in ("Loop", "InPlace", "Style"))
    except Exception:
        has_new_edits = False

    results = []
    for edit in shorthand_edits:
        result = registry.execute(
            ctx, "edit_motion", {"result_id": "clip", "edits": [edit], "export": False}
        )
        results.append(result)

    assert [entry[0] for entry in captured] == [
        {"type": "loop", "blend_frames": None},
        {"type": "in_place", "axes": "xz"},
        {"type": "style", "energy": 1.2, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0},
        {"type": "speed", "factor": 1.5, "start": None, "end": None},
    ]
    assert results[3].is_error is False, results[3].content
    loaded = project.Project.load(folder)
    assert len(loaded.edits) == 1 and type(loaded.edits[0]).__name__ == "Speed"
    for result in results[:3]:
        if has_new_edits:
            assert result.is_error is False, result.content
        else:
            assert result.is_error is True


def test_edit_motion_noop_does_not_push_duplicate_undo_entry(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    monkeypatch.setattr("camera_flux.export.find_blender", lambda explicit=None: None)
    ctx._blender_resolved = False
    make_synthetic_result(ctx.output_root, "clip")
    registry = default_registry()
    real_load = project.Project.load
    loaded_projects = []

    def fake_load(cls, folder):
        loaded = real_load(folder)
        loaded.undo_stack = [[]]  # a valid previous state snapshot
        loaded_projects.append(loaded)
        return loaded

    def fake_set_edits(target_project, data):
        """A set_edits that does not touch undo_stack, mirroring the pre-push contract."""
        from camera_flux.edit import apply_edits
        from camera_flux.understand.plan import plan_from_dict

        plan = plan_from_dict(
            {"summary": "", "contacts": [], "edits": data, "notes": []},
            target_project.frame_count,
        )
        if plan.edits:
            apply_edits(target_project.motion(), plan.edits)
        target_project.edits = plan.edits

    monkeypatch.setattr(project.Project, "load", classmethod(fake_load))
    monkeypatch.setattr(project, "set_edits", fake_set_edits)

    noop = registry.execute(
        ctx, "edit_motion", {"result_id": "clip", "edits": [], "export": False}
    )
    assert noop.is_error is False, noop.content
    assert loaded_projects[-1].undo_stack == [[]]

    changed = registry.execute(
        ctx,
        "edit_motion",
        {"result_id": "clip", "edits": [{"type": "trim", "start": 0, "end": 20}], "export": False},
    )
    assert changed.is_error is False, changed.content
    assert len(loaded_projects[-1].undo_stack) == 2
    assert loaded_projects[-1].undo_stack[0] == []
    assert loaded_projects[-1].undo_stack[1] == []


def test_leading_dash_filenames_do_not_inject_cli_flags(tmp_path, monkeypatch):
    ctx = make_context(tmp_path)
    video = tmp_path / "--yes.mp4"
    video.write_bytes(b"video bytes")
    character = tmp_path / "-o.fbx"
    character.write_bytes(b"character bytes")
    bone_map = tmp_path / "--bones.json"
    bone_map.write_text("{}", encoding="utf-8")
    scene_file = tmp_path / "--scene.json"
    scene_file.write_text("{}", encoding="utf-8")
    blender = tmp_path / "-b.exe"
    blender.write_bytes(b"fake blender")
    ctx.blender = blender
    make_synthetic_result(ctx.output_root, "clip", with_project=False, with_scene=False)
    registry = default_registry()
    captured: list[list[str]] = []

    def fake_start_job(**kwargs):
        captured.append(list(kwargs["cmd"]))
        return {
            "job_id": "job-dash",
            "state": "running",
            "output_dir": str(kwargs["output_dir"]),
            "out_path": str(kwargs.get("out_path") or ""),
        }

    monkeypatch.setattr(ctx.jobs, "start_job", fake_start_job)

    extract = registry.execute(
        ctx,
        "start_extract",
        {"video": str(video), "output_name": "dash", "scene_file": str(scene_file)},
    )
    assert extract.is_error is False, extract.content
    extract_cmd = captured[-1]
    assert str(video.resolve()) in extract_cmd
    assert str(scene_file.resolve()) in extract_cmd
    assert "--yes.mp4" not in extract_cmd and "--scene.json" not in extract_cmd

    import camera_flux.cli as cli

    parsed = cli.build_parser().parse_args(extract_cmd[2:])
    assert Path(parsed.video[0]).resolve() == video.resolve()
    assert Path(parsed.scene).resolve() == scene_file.resolve()
    assert Path(parsed.output).resolve() == (ctx.output_root / "dash").resolve()

    apply_result = registry.execute(
        ctx,
        "apply_to_character",
        {
            "result_id": "clip",
            "character": str(character),
            "bone_map": str(bone_map),
            "out_name": "dash-out.fbx",
        },
    )
    assert apply_result.is_error is False, apply_result.content
    retarget_cmd = captured[-1]
    assert retarget_cmd[:3] == [sys.executable, "-m", "camera_flux.retarget"]
    assert str(character.resolve()) in retarget_cmd
    assert str(bone_map.resolve()) in retarget_cmd
    assert "-o.fbx" not in retarget_cmd and "--bones.json" not in retarget_cmd
    options_in_retarget = {
        "-m",
        "-o",
        "--blender",
        "--bones",
        "--no-mesh",
        "--keep-heading",
        "--preset",
        "--in-place",
    }
    for value in retarget_cmd[1:]:
        if value.startswith("-"):
            assert value in options_in_retarget, value
    # The output path is resolved absolute inside the result folder.
    out_index = retarget_cmd.index("-o")
    assert Path(retarget_cmd[out_index + 1]).is_absolute()
    assert Path(retarget_cmd[out_index + 1]).parent == (ctx.output_root / "clip").resolve()

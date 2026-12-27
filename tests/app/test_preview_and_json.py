"""Tests for camera_flux.preview and CLI --progress-json / --preview."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_flux import preview
from camera_flux.types import (
    Camera,
    Clip,
    Motion,
    Scene,
    SceneContact,
    Surface,
    default_intrinsics,
    joint_positions,
)


def _make_soma_like_motion(frames: int = 5) -> Motion:
    # Include all 38 preview joints plus intermediate unkept joints to test ancestor collapse.
    names = ["Hips", "PelvisHelper", "Spine1", "Spine2", "Chest", "Head", "HeadEnd", "LeftShoulder", "LeftArm", "RightLeg", "RightShin"]
    parents = [-1, 0, 1, 2, 3, 4, 5, 4, 7, 0, 9]
    rest = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 1.02, 0.0],
            [0.0, 1.1, 0.0],
            [0.0, 1.25, 0.0],
            [0.0, 1.4, 0.0],
            [0.0, 1.6, 0.0],
            [0.0, 1.8, 0.0],
            [0.15, 1.4, 0.0],
            [0.45, 1.4, 0.0],
            [-0.1, 0.9, 0.0],
            [-0.1, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    rotations = np.tile(np.eye(3, dtype=np.float64), (frames, len(names), 1, 1))
    roots = np.array([[0.01 * i, 1.0, 0.02 * i] for i in range(frames)], dtype=np.float64)
    return Motion(
        fps=25.0,
        joint_names=np.array(names),
        parents=np.array(parents),
        rest_positions=rest,
        rest_orientations=np.tile(np.eye(3, dtype=np.float64), (len(names), 1, 1)),
        rotations=rotations,
        root_positions=roots,
    )


def _project_points(K, R, t, pts):
    c = (pts - t) @ R
    uv = c @ K.T
    return uv[:, :2] / uv[:, 2:3]


def test_preview_json_joints_ancestors_and_projection(tmp_path: Path) -> None:
    motion = _make_soma_like_motion(frames=4)
    clip = Clip(tmp_path / "work.avi", 1012, 1920, 25.0, 4, tmp_path / "src.mp4", 1012, 1920)
    cam = Camera(
        intrinsics=default_intrinsics(clip.width, clip.height),
        rotation=np.eye(3, dtype=np.float64),
        position=np.array([0.1, 1.1, -3.5], dtype=np.float64),
    )
    out = tmp_path / ".preview" / "preview.json"
    preview.write_preview_json(motion, cam, clip, out)
    data = json.loads(out.read_text(encoding="utf-8"))

    assert data["fps"] == 25.0
    assert "PelvisHelper" not in data["names"]
    assert data["names"][0] == "Hips"
    # Spine1 collapsed over PelvisHelper so its parent is Hips (0).
    assert data["parents"][data["names"].index("Spine1")] == 0
    assert data["camera"]["size"] == [1012, 1920]
    assert len(data["frames"]) == 4

    # Projected preview joints match full motion joints projected with exported camera.
    full_pos = joint_positions(motion)
    name_to_idx = {str(n): i for i, n in enumerate(motion.joint_names)}
    K = np.array(data["camera"]["K"])
    R = np.array(data["camera"]["R"])
    t = np.array(data["camera"]["t"])
    for f_idx in range(4):
        prev_pts = np.array(data["frames"][f_idx]).reshape(-1, 3)
        full_pts = np.array([full_pos[f_idx, name_to_idx[n]] for n in data["names"]])
        uv_prev = _project_points(K, R, t, prev_pts)
        uv_full = _project_points(cam.intrinsics, cam.rotation, cam.position, full_pts)
        assert np.allclose(uv_prev, uv_full, atol=1.5)  # 3-decimal rounding in metres


def test_preview_json_moving_camera_and_scene(tmp_path: Path) -> None:
    motion = _make_soma_like_motion(frames=4)
    clip = Clip(tmp_path / "work.avi", 640, 360, 25.0, 4, tmp_path / "src.mp4", 640, 360)
    angles = np.linspace(0.0, 0.3, 4)
    rotations = np.tile(np.eye(3), (4, 1, 1))
    rotations[:, 0, 0] = rotations[:, 2, 2] = np.cos(angles)
    rotations[:, 0, 2] = np.sin(angles)
    rotations[:, 2, 0] = -np.sin(angles)
    positions = np.stack([0.1 * np.arange(4), np.full(4, 1.2), np.full(4, -3.0)], axis=-1)
    cam = Camera(default_intrinsics(640, 360), rotations[0], positions[0],
                 rotations=rotations, positions=positions)
    floor = Surface("floor", "floor", np.array([0.0, -0.025, 0.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([4.0, 0.05, 4.0]), np.eye(3), 1.0)
    step = Surface("step_1", "step", np.array([0.4, 0.15, 0.2]), np.array([0.0, 1.0, 0.0]),
                   np.array([0.8, 0.3, 0.6]), np.eye(3), 0.8)
    scene = Scene([floor, step], [SceneContact("RightFoot", 0, 2, "step_1", np.array([0.4, 0.3, 0.2]),
                                               np.array([0.0, 1.0, 0.0]))])
    out = tmp_path / ".preview" / "preview.json"
    preview.write_preview_json(motion, cam, clip, out, scene=scene)
    data = json.loads(out.read_text(encoding="utf-8"))
    camera = data["camera"]
    assert len(camera["Rs"]) == 4 and len(camera["ts"]) == 4
    assert np.allclose(camera["Rs"], rotations, atol=1e-4)
    assert np.allclose(camera["ts"], positions, atol=1e-3)
    assert np.allclose(camera["R"], rotations[0]) and np.allclose(camera["t"], positions[0])
    assert [s["id"] for s in data["scene"]] == ["floor", "step_1"]
    assert set(data["scene"][1]) == {"id", "kind", "center", "size", "rotation"}
    assert data["scene"][1]["kind"] == "step"
    assert np.allclose(data["scene"][1]["center"], [0.4, 0.15, 0.2])

    # A trimmed/edited motion whose timeline length differs omits Rs/ts safely.
    trimmed = _make_soma_like_motion(frames=3)
    data = preview.build_preview_motion(trimmed, cam, clip)
    assert "Rs" not in data["camera"] and "ts" not in data["camera"] and "scene" not in data

    # A static camera keeps the old shape exactly.
    static = Camera(default_intrinsics(640, 360), np.eye(3), np.array([0.0, 1.0, -3.0]))
    data = preview.build_preview_motion(motion, static, clip)
    assert set(data["camera"]) == {"K", "R", "t", "size"}


def test_preview_video_side_by_side_and_size(tmp_path: Path) -> None:
    src = tmp_path / "work.avi"
    w, h, n = 640, 1138, 6
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (w, h))
    for i in range(n):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 2] = 180  # distinctive red/blue channel
        writer.write(frame)
    writer.release()

    clip = Clip(src, w, h, 25.0, n, src, w, h)
    out = tmp_path / ".preview" / "preview.mp4"
    with preview.PreviewVideoWriter(out, clip) as pw:
        for _ in range(n):
            alpha = np.zeros((h, w), dtype=np.float32)
            alpha[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
            pw.write(alpha)

    assert out.is_file() and out.stat().st_size > 0
    cap = cv2.VideoCapture(str(out), cv2.CAP_FFMPEG)
    out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cnt = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cnt += 1
    cap.release()
    assert out_h <= 900
    assert out_w % 2 == 0 and out_h % 2 == 0
    assert fps == pytest.approx(25.0, rel=1e-3)
    assert cnt == n


def test_progress_json_stdout_stays_pure_json_even_with_native_noise() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import os, sys, json\n"
        "from camera_flux import cli\n"
        "with cli._redirect_stdout_to_stderr() as em:\n"
        "    print('noisy python print')\n"
        "    os.write(1, b'noisy native fd1 bytes\\n')\n"
        "    em.stage(1)\n"
        "    em.warning('Türkçe şğİ')\n"
        "    em.done([], 3)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 3
    events = [json.loads(ln) for ln in lines]
    assert events[0] == {"event": "stage", "stage": 1}
    assert events[1] == {"event": "warning", "text": "Türkçe şğİ"}
    assert events[2] == {"event": "done", "files": [], "frames": 3, "likeness": None}
    assert all(ord(c) < 128 for ln in lines for c in ln)
    assert "noisy python print" in proc.stderr
    assert "noisy native fd1 bytes" in proc.stderr


def test_list_missing_models_groups_all_five_models(tmp_path: Path) -> None:
    from camera_flux import models
    from camera_flux.models import list_missing_models

    # The filling step ships its own manifest; without it there is nothing to download for it.
    fill = {"NVIDIA Kimodo"} if (models._PACKAGE_ROOT / "fill" / "weights.json").is_file() else set()
    missing = list_missing_models(tmp_path / "empty_weights")
    by_name = {m["name"]: m for m in missing}
    assert set(by_name) == {
        "NVIDIA GEM-X",
        "NVIDIA SOMA-X",
        "YOLOX-X",
        "SAM 2.1 Base+",
        "ViTMatte-S",
    } | fill
    assert by_name["ViTMatte-S"]["optional"] is True
    assert by_name["NVIDIA GEM-X"]["optional"] is False
    assert "DINOv3 License" in str(by_name["NVIDIA GEM-X"]["licence"])
    assert "military" in str(by_name["NVIDIA GEM-X"]["licence"]).lower()
    assert all(int(m["size"]) > 0 and str(m["url"]).startswith("https://") for m in missing)


def test_kimodo_group_is_listed_as_needed_for_filling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from camera_flux import models

    manifest = tmp_path / "weights.json"
    entry = {"url": "https://example.invalid/w", "sha256": "0" * 64, "size": 5, "licence": "NVIDIA Open Model License"}
    manifest.write_text(json.dumps([{"path": f"kimodo/{n}", **entry} for n in ("a", "b")]), encoding="utf-8")
    monkeypatch.setattr(models, "_discover_manifests", lambda package_root=None: [manifest])

    (item,) = models.list_missing_models(tmp_path / "weights")
    assert (item["name"], item["size"], item["fill"], item["optional"]) == ("NVIDIA Kimodo", 10, True, False)


def test_failing_preview_never_fails_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    from camera_flux import cli
    from tests.app.test_cli import _install_standins

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    calls = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=2)

    def boom_json(*args, **kwargs):
        raise RuntimeError("preview json exploded")

    class BoomVideo:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise RuntimeError("preview video exploded")

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(preview, "write_preview_json", boom_json)
    monkeypatch.setattr(preview, "PreviewVideoWriter", BoomVideo)

    assert cli.main([str(video), "-o", str(out_dir), "--preview", "--progress-json"]) == 0
    captured = capsys.readouterr()
    events = [json.loads(ln) for ln in captured.out.splitlines() if ln.strip()]
    kinds = [e["event"] for e in events]
    assert "stage" in kinds and "progress" in kinds and "done" in kinds
    warn_texts = [e["text"] for e in events if e["event"] == "warning"]
    assert any("Preview motion" in t for t in warn_texts)
    assert any("Preview video" in t for t in warn_texts)
    assert (out_dir / "mask.mp4").is_file()


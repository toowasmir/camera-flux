"""Regression tests for atomic write failures and Windows ACL-denied folders."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from camera_flux.export import write_bvh, write_camera_json, write_fbx
from camera_flux.types import Camera, CameraFluxError, Clip, Motion, default_intrinsics


def _make_clip(tmp_path: Path) -> Clip:
    return Clip(
        path=tmp_path / "work.mp4",
        width=640,
        height=480,
        fps=30.0,
        frame_count=12,
        source_path=tmp_path / "src.mp4",
        source_width=640,
        source_height=480,
    )


def _make_camera() -> Camera:
    return Camera(
        intrinsics=default_intrinsics(640, 480),
        rotation=np.eye(3, dtype=np.float64),
        position=np.zeros(3, dtype=np.float64),
    )


def _fake_blender(tmp_path: Path) -> Path:
    exe = tmp_path / "fake_blender.exe"
    exe.write_bytes(b"fake")
    return exe


def test_directory_target_raises_camera_flux_error(tmp_path: Path, motion: Motion) -> None:
    target_dir = tmp_path / "folder"
    target_dir.mkdir()
    clip = _make_clip(tmp_path)
    camera = _make_camera()
    blender = _fake_blender(tmp_path)

    with pytest.raises(CameraFluxError, match="folder"):
        write_bvh(motion, target_dir)
    with pytest.raises(CameraFluxError, match="folder"):
        write_camera_json(camera, clip, target_dir)
    with pytest.raises(CameraFluxError, match="folder"):
        write_fbx(motion, camera, target_dir, blender)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file locking and read-only semantics")
def test_readonly_and_open_targets_raise_camera_flux_error(tmp_path: Path, motion: Motion) -> None:
    clip = _make_clip(tmp_path)
    camera = _make_camera()

    ro_bvh = tmp_path / "readonly.bvh"
    ro_bvh.write_bytes(b"OLD_BVH")
    os.chmod(ro_bvh, stat.S_IREAD)
    try:
        with pytest.raises(CameraFluxError, match="Close any program|read-only|folder"):
            write_bvh(motion, ro_bvh)
        assert ro_bvh.read_bytes() == b"OLD_BVH"
    finally:
        os.chmod(ro_bvh, stat.S_IWRITE | stat.S_IREAD)

    ro_json = tmp_path / "readonly.json"
    ro_json.write_bytes(b"OLD_JSON")
    os.chmod(ro_json, stat.S_IREAD)
    try:
        with pytest.raises(CameraFluxError, match="Close any program|read-only|folder"):
            write_camera_json(camera, clip, ro_json)
        assert ro_json.read_bytes() == b"OLD_JSON"
    finally:
        os.chmod(ro_json, stat.S_IWRITE | stat.S_IREAD)

    open_bvh = tmp_path / "open.bvh"
    open_bvh.write_bytes(b"OPEN_BVH")
    with open(open_bvh, "r+b"):
        with pytest.raises(CameraFluxError, match="Close any program|read-only|folder"):
            write_bvh(motion, open_bvh)
    assert open_bvh.read_bytes() == b"OPEN_BVH"


@pytest.mark.skipif(sys.platform != "win32", reason="Uses Windows icacls ACL deny")
def test_acl_denied_folder_fails_fast_without_hanging(tmp_path: Path) -> None:
    """Ensure none of the three writers hang like tempfile on an ACL-denied Windows folder."""
    locked = tmp_path / "locked"
    locked.mkdir()
    fake_blender = _fake_blender(tmp_path)
    user = os.environ["USERNAME"]

    subprocess.run(
        ["icacls", str(locked), "/deny", f"{user}:(WD,AD)"],
        check=True,
        capture_output=True,
    )
    repo_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root

    probe_code = (
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from camera_flux.export import write_bvh, write_camera_json, write_fbx\n"
        "from camera_flux.types import Camera, CameraFluxError, Clip, Motion, default_intrinsics\n"
        "m = Motion(fps=30.0, joint_names=np.array(['Hips','Head']), parents=np.array([-1,0]), "
        "rest_positions=np.array([[0,1,0],[0,1.6,0]],float), "
        "rest_orientations=np.tile(np.eye(3),(2,1,1)), "
        "rotations=np.tile(np.eye(3),(2,2,1,1)), "
        "root_positions=np.zeros((2,3),float))\n"
        f"clip = Clip(Path('w.mp4'), 640, 480, 30.0, 2, Path('s.mp4'), 640, 480)\n"
        "cam = Camera(default_intrinsics(640, 480), np.eye(3), np.zeros(3))\n"
        f"locked = Path({str(locked)!r})\n"
        f"blender = Path({str(fake_blender)!r})\n"
        "for label, fn in [\n"
        "    ('bvh', lambda: write_bvh(m, locked / 'motion.bvh')),\n"
        "    ('json', lambda: write_camera_json(cam, clip, locked / 'camera.json')),\n"
        "    ('fbx', lambda: write_fbx(m, cam, locked / 'motion.fbx', blender)),\n"
        "]:\n"
        "    try:\n"
        "        fn()\n"
        "    except CameraFluxError as exc:\n"
        "        msg = str(exc).lower()\n"
        "        assert 'folder' in msg or 'program' in msg, (label, str(exc))\n"
        "    else:\n"
        "        raise AssertionError(f'{label} unexpectedly succeeded')\n"
        "print('FAST_FAIL_OK')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        assert "FAST_FAIL_OK" in proc.stdout
        assert list(locked.iterdir()) == []
    finally:
        subprocess.run(
            ["icacls", str(locked), "/remove:d", user],
            check=False,
            capture_output=True,
        )


def test_write_fbx_job_file_disk_full_raises_camera_flux_error(
    tmp_path: Path, motion: Motion, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    fake_blender = _fake_blender(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    fbx_path = out_dir / "motion.fbx"
    orig_write_text = Path.write_text

    def fail_job(self: Path, *args, **kwargs):
        if self.name == "job.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_job)
    with pytest.raises(CameraFluxError, match="Disk is full"):
        write_fbx(motion, _make_camera(), fbx_path, fake_blender)
    assert not fbx_path.exists()


def test_write_fbx_passes_offline_mode_to_blender(
    tmp_path: Path, motion: Motion, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from camera_flux.export import blender_runner

    fake_blender = _fake_blender(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    fbx_path = out_dir / "motion.fbx"
    seen_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        seen_cmd.extend(cmd)
        # Write sentinel and non-empty temp FBX so write_fbx succeeds.
        job_path = Path(cmd[-1])
        job = json.loads(job_path.read_text(encoding="utf-8"))
        Path(job["fbx_path"]).write_bytes(b"fake-fbx")
        Path(job["sentinel_path"]).write_text("OK", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(blender_runner.subprocess, "run", fake_run)
    write_fbx(motion, _make_camera(), fbx_path, fake_blender)
    assert "--offline-mode" in seen_cmd


def test_write_fbx_job_includes_moving_camera_trajectory(
    tmp_path: Path, motion: Motion, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from camera_flux.export import blender_runner

    fake_blender = _fake_blender(tmp_path)
    fbx_path = tmp_path / "out" / "motion.fbx"
    frames = len(motion.rotations)
    rotations = np.tile(np.eye(3, dtype=np.float64), (frames, 1, 1))
    for i in range(frames):
        rotations[i] = rotations[i] @ np.array(
            [[np.cos(0.1 * i), 0.0, np.sin(0.1 * i)], [0.0, 1.0, 0.0], [-np.sin(0.1 * i), 0.0, np.cos(0.1 * i)]]
        )
    positions = np.array([[0.05 * i, 1.2, -4.0] for i in range(frames)], dtype=np.float64)
    camera = Camera(
        intrinsics=default_intrinsics(640, 480),
        rotation=rotations[0],
        position=positions[0],
        rotations=rotations,
        positions=positions,
    )
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        captured.update(job["camera"])
        Path(job["fbx_path"]).write_bytes(b"fake-fbx")
        Path(job["sentinel_path"]).write_text("OK", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(blender_runner.subprocess, "run", fake_run)
    write_fbx(motion, camera, fbx_path, fake_blender)
    assert captured["moving"] is True
    np.testing.assert_allclose(captured["rotations"], rotations)
    np.testing.assert_allclose(captured["positions"], positions)

    # Static camera job keeps moving=False and omits the trajectory arrays.
    captured.clear()
    write_fbx(motion, _make_camera(), tmp_path / "out" / "static.fbx", fake_blender)
    assert captured["moving"] is False
    assert "rotations" not in captured and "positions" not in captured


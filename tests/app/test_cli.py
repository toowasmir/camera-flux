"""Tests for camera_flux.cli and main.py using stand-ins (no GPU, no weights, no internet)."""

from __future__ import annotations

import dataclasses
import io
import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from camera_flux import cli
from camera_flux.types import ActorTrack, Camera, CameraFluxError, Clip, Motion


def _make_clip(source: Path, work_dir: Path, width: int = 1280, height: int = 720, frames: int = 4) -> Clip:
    return Clip(
        path=work_dir / "work.avi",
        width=width,
        height=height,
        fps=24.0,
        frame_count=frames,
        source_path=source,
        source_width=width,
        source_height=height,
    )


def _make_pose_result(frames: int = 4) -> Any:
    motion = Motion(
        fps=24.0,
        joint_names=np.array(["Hips"]),
        parents=np.array([-1]),
        rest_positions=np.zeros((1, 3), dtype=np.float64),
        rest_orientations=np.eye(3, dtype=np.float64)[None, :, :],
        rotations=np.repeat(np.eye(3, dtype=np.float64)[None, None, :, :], frames, axis=0),
        root_positions=np.zeros((frames, 3), dtype=np.float64),
    )
    track = ActorTrack(
        boxes=np.tile(np.array([[10.0, 20.0, 100.0, 200.0]]), (frames, 1)),
        visible=np.ones(frames, dtype=bool),
    )
    camera = Camera(
        intrinsics=np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]),
        rotation=np.eye(3, dtype=np.float64),
        position=np.zeros(3, dtype=np.float64),
    )
    return types.SimpleNamespace(motion=motion, track=track, camera=camera, confidence=None)


_UNSET = object()


def _install_standins(
    monkeypatch: pytest.MonkeyPatch,
    *,
    calls: list[tuple[str, dict[str, Any]]],
    blender: Path | None = Path("C:/blender/blender.exe"),
    fail_stage: str | None = None,
    fail_exc: Exception | None = None,
    clip_size: tuple[int, int] = (1280, 720),
    frames: int = 4,
    free_vram: int = 10 * 1024**3,
    cuda_available: bool = True,
) -> None:
    def maybe_fail(stage: str) -> None:
        if fail_stage == stage:
            raise (fail_exc if fail_exc is not None else CameraFluxError(f"failed in {stage}"))

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = type("Tensor", (), {})  # scipy looks for it
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        mem_get_info=lambda: (free_vram, 12 * 1024**3),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(cli, "_check_environment", lambda: None)
    monkeypatch.setattr(cli, "_probe_video", lambda source: (clip_size[0], clip_size[1], 24.0, frames))
    monkeypatch.setattr(cli, "_check_work_disk_space", lambda *a, **kw: None)

    fake_video = types.ModuleType("camera_flux.video")

    def prepare_video(source: Path, work_dir: Path, *, fps=None, max_side=1920, start=0.0, duration=None):
        calls.append(
            (
                "prepare_video",
                {"source": source, "work_dir": work_dir, "start": start, "duration": duration},
            )
        )
        maybe_fail("prepare_video")
        (work_dir / "work.avi").write_bytes(b"work")
        return _make_clip(source, work_dir, width=clip_size[0], height=clip_size[1], frames=frames)

    class MaskWriter:
        def __init__(self, path: Path, clip: Clip) -> None:
            self.path = path
            self.clip = clip
            self.count = 0

        def __enter__(self):
            calls.append(("mask_writer_enter", {"path": self.path, "clip": self.clip}))
            maybe_fail("mask_writer_enter")
            return self

        def write(self, alpha: np.ndarray) -> None:
            self.count += 1
            calls.append(("mask_writer_write", {"frame": self.count - 1, "shape": alpha.shape}))
            maybe_fail("mask_writer_write")

        def __exit__(self, exc_type, exc, tb) -> None:
            calls.append(("mask_writer_exit", {"exc_type": exc_type, "count": self.count}))
            if exc_type is None:
                maybe_fail("mask_writer_exit")
                self.path.write_bytes(b"new-mask")

    import camera_flux

    def set_submod(name: str, mod: types.ModuleType) -> None:
        monkeypatch.setitem(sys.modules, f"camera_flux.{name}", mod)
        monkeypatch.setattr(camera_flux, name, mod, raising=False)

    fake_video.prepare_video = prepare_video
    fake_video.iter_frames = lambda clip: iter(())  # the real understand package imports it
    fake_video.MaskWriter = MaskWriter
    set_submod("video", fake_video)

    fake_pose = types.ModuleType("camera_flux.pose")

    def estimate_motion(clip: Clip, work_dir: Path, weights_dir: Path, *, camera_mode="static", focal_px=None):
        calls.append(
            (
                "estimate_motion",
                {
                    "clip": clip,
                    "work_dir": work_dir,
                    "weights_dir": weights_dir,
                    "camera_mode": camera_mode,
                    "focal_px": focal_px,
                },
            )
        )
        maybe_fail("estimate_motion")
        return _make_pose_result(frames=frames)

    fake_pose.estimate_motion = estimate_motion
    set_submod("pose", fake_pose)

    fake_matte = types.ModuleType("camera_flux.matte")

    def extract_matte(clip: Clip, track: ActorTrack, weights_dir: Path, *, refiner="guided"):
        calls.append(
            (
                "extract_matte",
                {"clip": clip, "track": track, "weights_dir": weights_dir, "refiner": refiner},
            )
        )
        maybe_fail("extract_matte")
        for i in range(frames):
            if fail_stage == "extract_matte_iter" and i == 1:
                raise (fail_exc if fail_exc is not None else CameraFluxError("failed mid-matte"))
            yield np.full((clip.height, clip.width), 0.5, dtype=np.float32)

    fake_matte.extract_matte = extract_matte
    set_submod("matte", fake_matte)

    fake_fill = types.ModuleType("camera_flux.fill")
    fake_fill.make_versions = lambda motion, confidence, weights_dir, *, contacts=(): []
    set_submod("fill", fake_fill)

    class Project:
        def __init__(self, folder: Path, clip: Clip, pose: Any, **given: Any) -> None:
            self.folder, self.clip, self.pose, self.layers = folder, clip, pose, given["layers"]
            self.edits, self.given = [], given

        def motion(self) -> Motion:
            rotations = self.pose.motion.rotations.copy()
            root = self.pose.motion.root_positions.copy()
            for layer in self.layers:
                version = layer.versions[layer.chosen]
                rotations[layer.start : layer.end] = version.rotations
                root[layer.start : layer.end] = version.root_positions
            return dataclasses.replace(self.pose.motion, rotations=rotations, root_positions=root)

        def save(self) -> None:
            maybe_fail("project_save")
            (self.folder / ".project").mkdir(exist_ok=True)
            fake_project.saved.append({"layers": list(self.layers), "edits": list(self.edits), "pose": self.pose, **{k: v for k, v in self.given.items() if k not in ("layers", "edits")}})

    fake_project = types.ModuleType("camera_flux.project")
    fake_project.create, fake_project.saved = Project, []
    set_submod("project", fake_project)

    fake_quality = types.ModuleType("camera_flux.quality")
    fake_quality.measure = lambda motion, *, scene=None: types.SimpleNamespace(total=87.25)
    set_submod("quality", fake_quality)

    fake_models = types.ModuleType("camera_flux.models")

    def ensure_weights(
        weights_dir: Path,
        *,
        vitmatte: bool = False,
        assume_yes: bool = False,
        fill: bool = True,
        depth=_UNSET,
        on_stage_start=None,
        on_progress=None,
    ) -> None:
        payload = {"weights_dir": weights_dir, "vitmatte": vitmatte, "assume_yes": assume_yes, "fill": fill}
        if depth is not _UNSET:
            payload["depth"] = depth
        calls.append(("ensure_weights", payload))
        maybe_fail("ensure_weights")

    fake_models.ensure_weights = ensure_weights
    set_submod("models", fake_models)

    fake_export = types.ModuleType("camera_flux.export")

    def find_blender(explicit: Path | None = None) -> Path | None:
        calls.append(("find_blender", {"explicit": explicit}))
        maybe_fail("find_blender")
        return blender

    def write_bvh(motion: Motion, path: Path) -> None:
        calls.append(("write_bvh", {"motion": motion, "path": path}))
        maybe_fail("write_bvh")
        path.write_text("new-bvh", encoding="utf-8")

    def write_camera_json(camera: Camera, clip: Clip, path: Path) -> None:
        calls.append(("write_camera_json", {"camera": camera, "clip": clip, "path": path}))
        maybe_fail("write_camera_json")
        path.write_text("new-camera", encoding="utf-8")

    def write_fbx(motion: Motion, camera: Camera, path: Path, blender_path: Path, simplify: float = 0.0) -> None:
        calls.append(
            (
                "write_fbx",
                {
                    "motion": motion,
                    "camera": camera,
                    "path": path,
                    "blender": blender_path,
                    "simplify": simplify,
                },
            )
        )
        maybe_fail("write_fbx")
        path.write_bytes(b"new-fbx")

    fake_export.find_blender = find_blender
    fake_export.write_bvh = write_bvh
    fake_export.write_camera_json = write_camera_json
    fake_export.write_fbx = write_fbx
    set_submod("export", fake_export)


def test_help_does_not_import_heavy_modules() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, main; "
                "rc = 0\n"
                "try:\n"
                "    main.main(['--help'])\n"
                "except SystemExit as e:\n"
                "    rc = e.code\n"
                "bad = [m for m in ('torch', 'numpy', 'cv2', 'camera_flux.pose', 'camera_flux.matte') if m in sys.modules]\n"
                "assert rc == 0, rc\n"
                "assert not bad, bad\n"
            ),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_rejects_unknown_options() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["video.mp4", "--unknown-flag"])
    assert exc.value.code == 2


def test_stage_order_and_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    calls: list[tuple[str, dict[str, Any]]] = []
    blender_exe = tmp_path / "blender.exe"

    _install_standins(monkeypatch, calls=calls, blender=blender_exe, clip_size=(1920, 1080), frames=3)

    code = cli.main(
        [
            str(video_path),
            "-o",
            str(out_dir),
            "--start",
            "1.5",
            "--duration",
            "4.0",
            "--handheld",
            "--focal-mm",
            "50",
            "--refiner",
            "vitmatte",
            "--blender",
            str(blender_exe),
            "--yes",
        ]
    )
    assert code == 0

    names = [name for name, _ in calls]
    assert names == [
        "find_blender",
        "ensure_weights",
        "prepare_video",
        "estimate_motion",
        "write_bvh",
        "write_camera_json",
        "write_fbx",
        "mask_writer_enter",
        "extract_matte",
        "mask_writer_write",
        "mask_writer_write",
        "mask_writer_write",
        "mask_writer_exit",
    ]

    args_by_stage = {name: payload for name, payload in calls}
    assert args_by_stage["find_blender"]["explicit"] == blender_exe
    assert args_by_stage["ensure_weights"]["vitmatte"] is True
    assert args_by_stage["ensure_weights"]["assume_yes"] is True
    assert args_by_stage["prepare_video"]["start"] == 1.5
    assert args_by_stage["prepare_video"]["duration"] == 4.0
    assert args_by_stage["prepare_video"]["work_dir"].parent == out_dir

    expected_focal_px = (50.0 / math.hypot(36.0, 24.0)) * math.hypot(1920, 1080)
    assert args_by_stage["estimate_motion"]["camera_mode"] == "background"
    assert args_by_stage["estimate_motion"]["focal_px"] == pytest.approx(expected_focal_px)
    assert args_by_stage["extract_matte"]["refiner"] == "vitmatte"
    assert args_by_stage["write_fbx"]["blender"] == blender_exe

    # Work directory removed after success.
    work_dirs = [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith(".work-")]
    assert work_dirs == []

    stdout = capsys.readouterr().out
    assert "disputed" in stdout.lower()
    assert "motion.bvh" in stdout
    assert "camera.json" in stdout
    assert "motion.fbx" in stdout
    assert "mask.mp4" in stdout


@pytest.mark.parametrize(
    ("focal_mm", "width", "height"),
    [
        (35.0, 1920, 1080),
        (50.0, 1080, 1920),
        (24.0, 640, 480),
    ],
)
def test_focal_mm_conversion_uses_diagonal(focal_mm: float, width: int, height: int) -> None:
    expected = (focal_mm / math.hypot(36.0, 24.0)) * math.hypot(width, height)
    assert cli.focal_mm_to_px(focal_mm, width, height) == pytest.approx(expected)


def test_focal_mm_conversion_rejects_invalid() -> None:
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cli.focal_mm_to_px(bad, 1280, 720)


def test_no_blender_skips_fbx_and_exits_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=2)

    code = cli.main([str(video_path), "-o", str(out_dir)])
    assert code == 0
    assert "write_fbx" not in [name for name, _ in calls]
    assert (out_dir / "motion.bvh").is_file()
    assert (out_dir / "camera.json").is_file()
    assert (out_dir / "mask.mp4").is_file()
    assert not (out_dir / "motion.fbx").exists()

    stdout = capsys.readouterr().out
    assert "blender.org" in stdout
    assert "motion.fbx" not in stdout


def test_default_output_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    video_path = tmp_path / "my_clip.mp4"
    video_path.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=1)

    code = cli.main([str(video_path)])
    assert code == 0
    expected_dir = tmp_path / "output" / "my_clip"
    assert (expected_dir / "motion.bvh").is_file()
    assert (expected_dir / "camera.json").is_file()
    assert (expected_dir / "mask.mp4").is_file()


@pytest.mark.parametrize(
    ("stage", "expect_new_anim"),
    [
        ("find_blender", False),
        ("ensure_weights", False),
        ("prepare_video", False),
        ("estimate_motion", False),
        ("write_bvh", False),
        ("write_camera_json", False),
        ("write_fbx", False),
        ("extract_matte", True),
        ("extract_matte_iter", True),
        ("mask_writer_enter", True),
        ("mask_writer_write", True),
        ("mask_writer_exit", True),
    ],
)
def test_failure_in_each_stage_preserves_prior_results_and_animation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys,
    stage: str,
    expect_new_anim: bool,
) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "motion.bvh").write_text("old-bvh", encoding="utf-8")
    (out_dir / "camera.json").write_text("old-camera", encoding="utf-8")
    (out_dir / "motion.fbx").write_bytes(b"old-fbx")
    (out_dir / "mask.mp4").write_bytes(b"old-mask")

    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, fail_stage=stage, frames=3)

    code = cli.main([str(video_path), "-o", str(out_dir)])
    assert code == 1

    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "Error:" in err

    if stage == "write_fbx":
        # FBX failure continues with the matte step, keeps old FBX, and exits 1.
        assert (out_dir / "motion.bvh").read_text(encoding="utf-8") == "new-bvh"
        assert (out_dir / "camera.json").read_text(encoding="utf-8") == "new-camera"
        assert (out_dir / "motion.fbx").read_bytes() == b"old-fbx"
        assert (out_dir / "mask.mp4").read_bytes() == b"new-mask"
        assert "motion.fbx" in err
        assert "earlier run" in err
        work_dirs = [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith(".work-")]
        assert work_dirs == []
        return

    # Earlier mask is never destroyed when any other stage fails.
    assert (out_dir / "mask.mp4").read_bytes() == b"old-mask"

    if expect_new_anim:
        # Animation files were written before matte started.
        assert (out_dir / "motion.bvh").read_text(encoding="utf-8") == "new-bvh"
        assert (out_dir / "camera.json").read_text(encoding="utf-8") == "new-camera"
        assert (out_dir / "motion.fbx").read_bytes() == b"new-fbx"
    elif stage == "write_camera_json":
        assert (out_dir / "motion.bvh").read_text(encoding="utf-8") == "new-bvh"
        assert (out_dir / "camera.json").read_text(encoding="utf-8") == "old-camera"
        assert (out_dir / "motion.fbx").read_bytes() == b"old-fbx"
    else:
        assert (out_dir / "motion.bvh").read_text(encoding="utf-8") == "old-bvh"
        assert (out_dir / "camera.json").read_text(encoding="utf-8") == "old-camera"
        assert (out_dir / "motion.fbx").read_bytes() == b"old-fbx"
        assert "earlier run" in err

    # Temporary work directory is cleaned up.
    work_dirs = [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith(".work-")]
    assert work_dirs == []


def test_cheap_checks_fail_before_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, cuda_available=False)

    # Missing input.
    assert cli.main([str(tmp_path / "missing.mp4")]) == 1
    assert calls == []
    assert "not found" in capsys.readouterr().err.lower()

    # No CUDA GPU.
    video_path = tmp_path / "ok.mp4"
    video_path.write_bytes(b"fake")
    assert cli.main([str(video_path), "-o", str(tmp_path / "out1")]) == 1
    assert calls == []
    assert "cuda" in capsys.readouterr().err.lower()

    # Low VRAM.
    _install_standins(monkeypatch, calls=calls, free_vram=1 * 1024**3)
    assert cli.main([str(video_path), "-o", str(tmp_path / "out2")]) == 1
    assert calls == []
    assert "gpu memory" in capsys.readouterr().err.lower()


def test_ctrl_c_exits_130(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, fail_stage="estimate_motion", fail_exc=KeyboardInterrupt())

    assert cli.main([str(video_path), "-o", str(tmp_path / "out")]) == 130
    assert "cancelled" in capsys.readouterr().err.lower()


def test_unexpected_bug_short_message_and_debug_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, fail_stage="estimate_motion", fail_exc=RuntimeError("boom"))

    assert cli.main([str(video_path), "-o", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert "RuntimeError: boom" in err
    assert "bug in camera-flux" in err
    assert "--debug" in err
    assert "Traceback" not in err

    assert cli.main([str(video_path), "-o", str(tmp_path / "out"), "--debug"]) == 1
    err_dbg = capsys.readouterr().err
    assert "RuntimeError: boom" in err_dbg
    assert "Traceback" in err_dbg


def test_turkish_paths_and_non_utf8_console(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    weird_dir = tmp_path / "İstanbul çekim ğüş"
    weird_dir.mkdir()
    video_path = weird_dir / "oyuncu şarkı İ.mp4"
    video_path.write_bytes(b"fake")
    out_dir = weird_dir / "çıktı klasörü"

    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=1)

    for encoding in ("cp1254", "cp1252"):
        buf_out = io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors="strict")
        buf_err = io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors="strict")
        monkeypatch.setattr(sys, "stdout", buf_out)
        monkeypatch.setattr(sys, "stderr", buf_err)

        code = cli.main([str(video_path), "-o", str(out_dir)])
        assert code == 0
        buf_out.flush()
        buf_err.flush()
        assert "motion.bvh" in buf_out.buffer.getvalue().decode(encoding, errors="replace")


def test_fbx_failure_goes_to_stderr_without_progress_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, fail_stage="write_fbx", frames=2)

    assert cli.main([str(video), "-o", str(tmp_path / "out")]) == 1
    captured = capsys.readouterr()
    assert "FBX export failed" not in captured.out
    assert "FBX export failed" in captured.err



@pytest.mark.parametrize(
    ("fail_stage", "fail_exc", "expected_code"),
    [
        ("mask_writer_write", CameraFluxError("disk full"), 1),
        ("mask_writer_write", KeyboardInterrupt(), 130),
        ("mask_writer_enter", CameraFluxError("cannot open writer"), 1),
    ],
)
def test_matte_generator_closed_before_work_dir_removed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fail_stage: str,
    fail_exc: BaseException,
    expected_code: int,
) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, fail_stage=fail_stage, fail_exc=fail_exc, frames=3)

    events: list[str] = []
    real_rmtree = cli.shutil.rmtree

    def tracked_rmtree(path, *args, **kwargs):
        events.append("rmtree")
        return real_rmtree(path, *args, **kwargs)

    class ClosingFrames:
        def __init__(self, inner) -> None:
            self._inner = inner

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._inner)

        def close(self) -> None:
            events.append("matte_close")
            self._inner.close()

    matte_mod = sys.modules["camera_flux.matte"]
    orig_extract = matte_mod.extract_matte

    def tracked_extract(*args, **kwargs):
        return ClosingFrames(orig_extract(*args, **kwargs))

    monkeypatch.setattr(cli.shutil, "rmtree", tracked_rmtree)
    monkeypatch.setattr(matte_mod, "extract_matte", tracked_extract)

    code = cli.main([str(video_path), "-o", str(out_dir)])
    assert code == expected_code
    assert events == ["matte_close", "rmtree"]


@pytest.mark.parametrize("filename", cli.OUTPUT_FILENAMES)
def test_refuses_input_equal_to_output_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys, filename: str
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    src = out_dir / filename
    src.write_bytes(b"original-source")

    code = cli.main([str(src), "-o", str(out_dir)])
    assert code == 1
    assert calls == []
    assert src.read_bytes() == b"original-source"
    err = capsys.readouterr().err
    assert "same as output file" in err.lower()
    assert "earlier run" not in err.lower()


def test_refuses_input_matching_output_case_relative_and_hardlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls)
    monkeypatch.chdir(tmp_path)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    src = out_dir / "mask.mp4"
    src.write_bytes(b"keep-me")

    # Different case and relative path.
    assert cli.main(["out/MASK.MP4", "-o", "out"]) == 1
    assert src.read_bytes() == b"keep-me"
    assert calls == []

    # Hardlink pointing to the same real file.
    link_dir = tmp_path / "links"
    link_dir.mkdir()
    hardlink = link_dir / "source_copy.mp4"
    os.link(src, hardlink)
    assert cli.main([str(hardlink), "-o", str(out_dir)]) == 1
    assert src.read_bytes() == b"keep-me"
    assert calls == []

    # Symlink (when OS allows creating symlinks without elevation).
    symlink = link_dir / "sym_source.mp4"
    try:
        symlink.symlink_to(src)
    except OSError:
        pytest.skip("symlinks require elevated privileges on this Windows setup")
    assert cli.main([str(symlink), "-o", str(out_dir)]) == 1
    assert src.read_bytes() == b"keep-me"
    assert calls == []


def test_offline_and_no_telemetry_env_set_before_imports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.delenv(var, raising=False)

    seen_env: dict[str, str | None] = {}
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=1)

    orig_estimate = sys.modules["camera_flux.pose"].estimate_motion

    def check_env(*args, **kwargs):
        import os

        for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
            seen_env[var] = os.environ.get(var)
        return orig_estimate(*args, **kwargs)

    sys.modules["camera_flux.pose"].estimate_motion = check_env
    assert cli.main([str(video_path), "-o", str(tmp_path / "out")]) == 0
    assert seen_env == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }


def test_matte_progress_non_tty_and_tty(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=20)

    # Non-TTY: prints about every 10%.
    non_tty = io.StringIO()
    non_tty.isatty = lambda: False  # type: ignore[attr-defined]
    monkeypatch.setattr(sys, "stdout", non_tty)
    assert cli.main([str(video_path), "-o", str(tmp_path / "out_nontty")]) == 0
    lines = [ln for ln in non_tty.getvalue().splitlines() if "Matte:" in ln]
    assert len(lines) == 10
    assert "2/20 frames (10%)" in lines[0]
    assert "ETA" in lines[0]
    assert "20/20 frames (100%)" in lines[-1]

    # TTY: updates one line with \r at most ~once per second.
    clock = [0.0]

    def fake_monotonic() -> float:
        clock[0] += 0.4
        return clock[0]

    monkeypatch.setattr(cli.time, "monotonic", fake_monotonic)
    tty_buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    tty_buf.isatty = lambda: True  # type: ignore[attr-defined]
    monkeypatch.setattr(sys, "stdout", tty_buf)
    assert cli.main([str(video_path), "-o", str(tmp_path / "out_tty")]) == 0
    tty_buf.flush()
    raw = tty_buf.buffer.getvalue().decode("cp1252")
    assert "\r" in raw
    assert "20/20 frames (100%)" in raw
    assert "ETA" in raw


def test_environment_check_reports_missing_packages_and_old_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    import importlib.util

    orig_find_spec = importlib.util.find_spec

    def hide_some(name: str, package=None):
        if name in ("numpy", "gem", "transformers"):
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", hide_some)
    monkeypatch.setattr(cli.sys, "version_info", (3, 11, 9, "final", 0))
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")

    assert cli.main([str(video)]) == 1
    err = capsys.readouterr().err
    assert "Python 3.12" in err
    assert "numpy" in err
    assert "gem (GEM-X)" in err
    assert "transformers" in err
    assert ".venv\\Scripts\\python.exe" in err
    assert "README.md" in err


def test_torch_import_error_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    import builtins
    import ctypes

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    orig_import = builtins.__import__
    local_1455 = ctypes.FormatError(1455) if sys.platform == "win32" else "paging file is too small"
    local_193 = ctypes.FormatError(193) if sys.platform == "win32" else "%1 is not a valid Win32 application"

    cases = [
        (
            OSError(
                12,
                "The paging file is too small for this operation to complete. "
                "Error loading torch\\lib\\cublas64_13.dll",
                None,
                1455,
            ),
            ("not enough memory to load pytorch", "close other programs", "paging file"),
            ("reinstall", "not installed"),
        ),
        (
            ImportError(f"DLL load failed while importing _C: {local_1455}"),
            ("not enough memory to load pytorch", "close other programs", "paging file"),
            ("reinstall", "not installed"),
        ),
        (
            OSError(126, "The specified module could not be found", None, 126),
            ("could not load pytorch libraries", "reinstall requirements/torch.txt", "readme.md"),
            ("not enough memory",),
        ),
        (
            ImportError(f"DLL load failed while importing _C: {local_193}"),
            ("could not load pytorch libraries", "reinstall requirements/torch.txt", local_193.lower()),
            ("not installed", "not enough memory"),
        ),
        (
            ModuleNotFoundError("No module named 'torch'", name="torch"),
            ("pytorch with cuda is not installed", "readme.md"),
            ("not enough memory", "reinstall"),
        ),
    ]

    for exc, must_contain, must_not_contain in cases:
        calls: list[tuple[str, dict[str, Any]]] = []
        _install_standins(monkeypatch, calls=calls)
        monkeypatch.delitem(sys.modules, "torch", raising=False)

        def fail_torch(name, *args, _exc=exc, **kwargs):
            if name == "torch":
                raise _exc
            return orig_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fail_torch)
        assert cli.main([str(video), "-o", str(tmp_path / "out")]) == 1
        err = capsys.readouterr().err
        lower = err.lower()
        for token in must_contain:
            assert token in lower, f"Expected {token!r} in:\n{err}"
        for token in must_not_contain:
            assert token not in lower, f"Did not expect {token!r} in:\n{err}"
        assert "Traceback" not in err


def test_is_oom_error_localised_and_generic_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes

    from camera_flux._errors import is_oom_error

    # Exact Windows error 1455 codes match every exception type, e.g. SafetensorError / Exception.
    assert is_oom_error(Exception("os error 1455"))
    assert is_oom_error(Exception("winerror 1455"))
    assert is_oom_error(Exception("SafetensorError: error code: <1455>"))
    assert not is_oom_error(Exception("os error 14550"))
    assert not is_oom_error(Exception("winerror 14550"))

    # Localised Turkish text matched when ctypes.FormatError(1455) returns it (trailing dot stripped).
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(
        ctypes,
        "FormatError",
        lambda code: "Bu işlemin tamamlanması için disk belleği dosyası çok küçük." if code == 1455 else "",
    )
    assert is_oom_error(ImportError("DLL load failed: bu işlemin tamamlanması için disk belleği dosyası çok küçük"))

    # Empty FormatError text must never match arbitrary exceptions.
    monkeypatch.setattr(ctypes, "FormatError", lambda code: "")
    assert not is_oom_error(Exception("completely unrelated failure"))


def test_success_without_blender_reports_stale_fbx(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    old_fbx = out_dir / "motion.fbx"
    old_fbx.write_bytes(b"old-fbx")

    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=1)

    assert cli.main([str(video), "-o", str(out_dir)]) == 0
    assert old_fbx.read_bytes() == b"old-fbx"
    err = capsys.readouterr().err
    assert "earlier run" in err
    assert "motion.fbx" in err


def test_memory_and_disk_full_safety_net(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    import errno

    import cv2

    from camera_flux._errors import is_oom_error

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out_dir = tmp_path / "out"

    oom_cls = type("OutOfMemoryError", (RuntimeError,), {})
    for exc, expected in [
        (MemoryError("out of RAM"), "paging file"),
        (OSError(12, "paging file too small", None, 1455), "paging file"),
        (RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1024 bytes."), "paging file"),
        (oom_cls("CUDA out of memory"), "paging file"),
        (ImportError("DLL load failed while importing foo: paging file is too small"), "paging file"),
        (cv2.error("OpenCV(4.14.0) Insufficient memory (Failed to allocate 1000000 bytes)"), "paging file"),
        (OSError(errno.ENOSPC, "No space left on device"), "disk is full"),
    ]:
        calls: list[tuple[str, dict[str, Any]]] = []
        _install_standins(monkeypatch, calls=calls, fail_stage="estimate_motion", fail_exc=exc)
        assert cli.main([str(video), "-o", str(out_dir)]) == 1
        err = capsys.readouterr().err
        assert expected in err.lower(), f"Expected {expected!r} for {exc!r}, got:\n{err}"
        assert "bug in camera-flux" not in err.lower()
        assert "Traceback" not in err

    for unrelated in [
        OSError(126, "The specified module could not be found", None, 126),
        OSError(32, "File is used by another process (os error 32)"),
        ModuleNotFoundError("No module named 'torch'"),
        ImportError("cannot import name 'foo'"),
        cv2.error("OpenCV(4.14.0) invalid argument"),
        ValueError("paging file mentioned in user input"),
        RuntimeError("boom"),
    ]:
        assert not is_oom_error(unrelated), f"Should not match {unrelated!r}"


def test_warnings_formatting_and_pose_noise_filter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    import warnings

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, frames=1)

    orig_estimate = sys.modules["camera_flux.pose"].estimate_motion

    def noisy_estimate(*args, **kwargs):
        print("Skip loading CUDA and cuDNN DLLs since torch is imported.")
        print("Keep this important pose message.")
        warnings.warn(
            "Sparse CSR tensor support is in beta state. Please submit a feature request.",
            UserWarning,
        )
        warnings.warn("Keep this unknown warning.", UserWarning)
        return orig_estimate(*args, **kwargs)

    sys.modules["camera_flux.pose"].estimate_motion = noisy_estimate
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert cli.main([str(video), "-o", str(tmp_path / "out")]) == 0
    captured = capsys.readouterr()
    assert "Skip loading CUDA and cuDNN DLLs" not in captured.out
    assert "Keep this important pose message." in captured.out
    messages = [str(w.message) for w in caught]
    assert not any("Sparse CSR tensor support is in beta state" in m for m in messages)
    assert any("Keep this unknown warning." in m for m in messages)

    # Our own module UserWarning prints cleanly as "Warning: ..." with no source path.
    with cli._plain_warnings():
        warnings.showwarning(
            UserWarning("actor left frame"),
            UserWarning,
            str(Path(cli.__file__)),
            42,
        )
    plain_err = capsys.readouterr().err
    assert plain_err.strip() == "Warning: actor left frame"


def test_bad_video_rejected_before_weights_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    import camera_flux

    bad_video = tmp_path / "not_a_video.mp4"
    bad_video.write_bytes(b"definitely not a valid video file")

    fake_models = types.ModuleType("camera_flux.models")
    called_ensure = False

    def spy_ensure(*args, **kwargs):
        nonlocal called_ensure
        called_ensure = True

    fake_models.ensure_weights = spy_ensure
    monkeypatch.setitem(sys.modules, "camera_flux.models", fake_models)
    monkeypatch.setattr(camera_flux, "models", fake_models, raising=False)
    monkeypatch.setattr(cli, "_check_environment", lambda: None)

    assert cli.main([str(bad_video), "-o", str(tmp_path / "out")]) == 1
    assert not called_ensure
    err = capsys.readouterr().err.lower()
    assert "cannot open video" in err or "no readable frames" in err


def test_work_disk_space_check_stops_before_prepare_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    import shutil

    real_check = cli._check_work_disk_space
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=None, clip_size=(1920, 1080), frames=500)
    monkeypatch.setattr(cli, "_check_work_disk_space", real_check)
    monkeypatch.setattr(
        cli.shutil,
        "disk_usage",
        lambda path: shutil._ntuple_diskusage(10**9, 10**9 - 1024, 1024),
    )

    assert cli.main([str(video), "-o", str(tmp_path / "out")]) == 1
    assert "prepare_video" not in [name for name, _ in calls]
    err = capsys.readouterr().err.lower()
    assert "disk space" in err





def test_parser_accepts_smooth_simplify_and_depth_scene_flags() -> None:
    parser = cli.build_parser()
    default = parser.parse_args(["video.mp4"])
    assert default.smooth is None and default.simplify == 0.0 and default.depth_scene is False
    bare_smooth = parser.parse_args(["video.mp4", "--smooth"])
    assert bare_smooth.smooth == 0.5
    explicit = parser.parse_args(
        ["video.mp4", "--smooth", "0.25", "--simplify", "0.4", "--depth-scene"]
    )
    assert explicit.smooth == 0.25 and explicit.simplify == 0.4 and explicit.depth_scene is True


@pytest.mark.parametrize("flag", ["--smooth", "--simplify"])
@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "-0.01", "1.01"])
def test_invalid_smooth_and_simplify_rejected_before_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys, flag: str, bad: str
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, frames=1)

    assert cli.main([str(video), "-o", str(tmp_path / "out"), f"{flag}={bad}"]) == 1
    assert calls == []
    err = capsys.readouterr().err
    assert flag in err and "0.0 and 1.0" in err


def test_depth_scene_and_no_scene_conflict_fails_early(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, frames=1)

    assert cli.main([str(video), "-o", str(tmp_path / "out"), "--depth-scene", "--no-scene"]) == 1
    assert calls == []
    err = capsys.readouterr().err
    assert "--depth-scene" in err and "--no-scene" in err and "not both" in err


def test_simplify_is_forwarded_to_fbx_and_character(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    character = tmp_path / "hero.fbx"
    character.write_bytes(b"character")
    calls: list[tuple[str, dict[str, Any]]] = []
    _install_standins(monkeypatch, calls=calls, blender=tmp_path / "blender.exe", frames=2)

    import camera_flux.retarget as retarget

    seen: list[dict[str, Any]] = []

    def fake_apply(motion_bvh, character_path, out, blender, **options):
        seen.append({"motion_bvh": motion_bvh, "out": out, "options": options})
        Path(out).write_bytes(b"character-fbx")
        return types.SimpleNamespace(format_short=lambda: "Retargeted 20 bones.")

    monkeypatch.setattr(retarget, "apply_to_character", fake_apply)
    code = cli.main(
        [
            str(video),
            "-o",
            str(tmp_path / "out"),
            "--character",
            str(character),
            "--simplify",
            "0.35",
        ]
    )
    assert code == 0
    fbx_calls = [data for name, data in calls if name == "write_fbx"]
    assert fbx_calls and fbx_calls[0]["simplify"] == 0.35
    assert seen and seen[0]["options"]["simplify"] == 0.35
    assert (tmp_path / "out" / "motion.fbx").is_file()

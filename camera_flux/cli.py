"""Command-line entry point for camera-flux.

Heavy modules (torch, video, pose, matte, export) are imported inside functions
after argument parsing and environment checks so that ``python main.py --help``
stays instant and works even without dependencies installed.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import importlib.util
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path
from typing import Sequence, TextIO

BLENDER_DOWNLOAD_URL = "https://www.blender.org/download/"
MIN_PYTHON_VERSION = (3, 12)
MIN_FREE_VRAM_BYTES = 6 * 1024**3  # 6 GiB free GPU memory minimum
OUTPUT_FILENAMES = ("motion.bvh", "camera.json", "motion.fbx", "mask.mp4")
# Conservative MJPG working-video estimate (bytes per pixel per frame) plus output headroom.
_WORK_BYTES_PER_PIXEL_FRAME = 0.35
_WORK_HEADROOM_BYTES = 64 * 1024**2
_DEFAULT_MAX_SIDE = 1920
_FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_WEIGHTS_DIR = _REPO_ROOT / "weights"

# (import_name, display_name)
REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("cv2", "opencv-python-headless"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("PIL", "pillow"),
    ("scipy", "scipy"),
    ("einops", "einops"),
    ("omegaconf", "omegaconf"),
    ("onnxruntime", "onnxruntime"),
    ("gem", "gem (GEM-X)"),
    ("soma", "py-soma-x"),
    ("transformers", "transformers"),
    ("huggingface_hub", "huggingface-hub"),
    ("safetensors", "safetensors"),
    ("tokenizers", "tokenizers"),
)


def _configure_offline_env() -> None:
    """Keep Hugging Face libraries offline and telemetry disabled."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _safe_write(text: str, stream: TextIO | None = None, *, end: str = "\n") -> None:
    """Write ``text`` to ``stream`` without crashing on non-UTF-8 Windows consoles."""
    target = sys.stdout if stream is None else stream
    encoding = getattr(target, "encoding", None) or "utf-8"
    payload = f"{text}{end}"
    try:
        target.write(payload)
    except UnicodeEncodeError:
        safe = payload.encode(encoding, errors="replace").decode(encoding, errors="replace")
        target.write(safe)
    target.flush()


def _format_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}" if value >= 10 else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _format_elapsed(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m {rem:04.1f}s"
    hours, rem_min = divmod(minutes, 60.0)
    return f"{int(hours)}h {int(rem_min):02d}m {rem:04.1f}s"


def _check_environment() -> str | None:
    """Check Python version and required packages without importing heavy modules."""
    problems: list[str] = []
    if sys.version_info < MIN_PYTHON_VERSION:
        got = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
        want = f"{MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}"
        problems.append(f"Python {want} or newer is required (running {got})")

    missing: list[str] = []
    for mod_name, label in REQUIRED_PACKAGES:
        try:
            spec = importlib.util.find_spec(mod_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is None:
            missing.append(label)

    if missing:
        problems.append(f"missing packages: {', '.join(missing)}")

    if not problems:
        return None

    return (
        f"Environment is incomplete ({'; '.join(problems)}). "
        "Start the program with .venv\\Scripts\\python.exe main.py ... "
        "and follow the install steps in README.md."
    )


def focal_mm_to_px(focal_mm: float, width: int, height: int) -> float:
    """Convert a 35 mm equivalent focal length to clip pixels via the frame diagonal."""
    if not math.isfinite(focal_mm) or focal_mm <= 0.0:
        raise ValueError(f"focal_mm must be positive and finite, got {focal_mm!r}")
    if width <= 0 or height <= 0:
        raise ValueError(f"frame dimensions must be positive, got {width}x{height}")
    return (focal_mm / _FULL_FRAME_DIAGONAL_MM) * math.hypot(width, height)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Turn one ordinary video into skeleton animation (BVH/FBX), camera JSON, and an actor matte.",
    )
    parser.add_argument("video", type=Path, help="Input video file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output folder (default: output/<video name>).",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Start time in seconds (default: 0).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration to process in seconds.",
    )
    parser.add_argument(
        "--handheld",
        action="store_true",
        help="Track background motion for handheld camera clips.",
    )
    parser.add_argument(
        "--focal-mm",
        type=float,
        default=None,
        help="35 mm equivalent focal length.",
    )
    parser.add_argument(
        "--refiner",
        choices=("guided", "vitmatte"),
        default="guided",
        help="Matte edge refiner (default: guided).",
    )
    parser.add_argument(
        "--blender",
        type=Path,
        default=None,
        help="Path to Blender 4.5 or newer for FBX export.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Accept model licences without prompting (for scripts).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show full traceback on unexpected errors.",
    )
    return parser


def _is_same_file(first: Path, second: Path) -> bool:
    """Return True if two paths refer to the same real file (handles case, links, relative paths)."""
    try:
        if second.exists() and os.path.samefile(first, second):
            return True
    except OSError:
        pass
    norm_first = os.path.normcase(os.path.realpath(first))
    norm_second = os.path.normcase(os.path.realpath(second))
    return norm_first == norm_second


def _check_inputs(args: argparse.Namespace) -> tuple[Path, Path]:
    from camera_flux.types import CameraFluxError

    source = Path(args.video)
    if not source.exists():
        raise CameraFluxError(f"Input video not found: {source}. Check the path and try again.")
    if not source.is_file():
        raise CameraFluxError(f"Input path is not a file: {source}. Pass the path to a video file.")

    if not math.isfinite(args.start) or args.start < 0.0:
        raise CameraFluxError(f"--start must be a non-negative number of seconds, got {args.start}.")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0.0):
        raise CameraFluxError(f"--duration must be a positive number of seconds, got {args.duration}.")
    if args.focal_mm is not None and (not math.isfinite(args.focal_mm) or args.focal_mm <= 0.0):
        raise CameraFluxError(f"--focal-mm must be a positive number, got {args.focal_mm}.")

    output_dir = Path(args.output) if args.output is not None else Path("output") / source.stem

    for name in OUTPUT_FILENAMES:
        candidate = output_dir / name
        if _is_same_file(source, candidate):
            raise CameraFluxError(
                f"Input file {source} is the same as output file {candidate}. "
                "Choose a different output folder with -o so the input is not overwritten."
            )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe_fd, probe_name = tempfile.mkstemp(prefix=".write-test-", dir=output_dir)
        os.close(probe_fd)
        Path(probe_name).unlink(missing_ok=True)
    except OSError as exc:
        raise CameraFluxError(
            f"Output folder is not writable: {output_dir} ({exc}). Choose another folder with -o."
        ) from exc

    return source, output_dir


def _probe_video(source: Path) -> tuple[int, int, float, int]:
    """Quickly verify ``source`` opens as a readable video and return ``(w, h, fps, frame_count)``."""
    import cv2

    from camera_flux.types import CameraFluxError

    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise CameraFluxError(
                f"Cannot open video file: {source}. "
                "Check that the file is a valid video in a supported format."
            )
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        if not cap.grab():
            raise CameraFluxError(
                f"Video file contains no readable frames: {source}. "
                "Check that the file is not empty or damaged."
            )
        width = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
        height = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 0.0
        count_raw = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = int(round(count_raw)) if math.isfinite(count_raw) and count_raw > 0 else 0
        return width, height, fps, frame_count
    finally:
        cap.release()


def _estimate_work_bytes(
    width: int,
    height: int,
    fps: float,
    frame_count: int,
    *,
    start: float,
    duration: float | None,
    max_side: int = _DEFAULT_MAX_SIDE,
) -> int:
    """Conservatively estimate space required for the MJPG working file plus output headroom."""
    if width <= 0 or height <= 0:
        return _WORK_HEADROOM_BYTES
    scale = min(1.0, max_side / max(width, height))
    out_w = max(2, int(round((width * scale) / 2.0) * 2))
    out_h = max(2, int(round((height * scale) / 2.0) * 2))

    if duration is not None and fps > 0.0:
        est_frames = max(1, math.ceil(duration * fps))
        if frame_count > 0:
            est_frames = min(est_frames, frame_count)
    elif frame_count > 0 and fps > 0.0:
        est_frames = max(1, frame_count - int(start * fps))
    else:
        est_frames = frame_count

    return int(out_w * out_h * est_frames * _WORK_BYTES_PER_PIXEL_FRAME) + _WORK_HEADROOM_BYTES


def _check_work_disk_space(
    output_dir: Path,
    video_info: tuple[int, int, float, int],
    *,
    start: float,
    duration: float | None,
) -> None:
    from camera_flux.types import CameraFluxError

    width, height, fps, frame_count = video_info
    needed = _estimate_work_bytes(width, height, fps, frame_count, start=start, duration=duration)
    free = shutil.disk_usage(output_dir).free
    if free < needed:
        raise CameraFluxError(
            f"Not enough free disk space in {output_dir}: need about {_format_bytes(needed)} "
            f"for the working video, have {_format_bytes(free)}. "
            "Free up space, use a shorter --duration, or choose another folder with -o."
        )


def _check_gpu() -> None:
    from camera_flux._errors import is_oom_error
    from camera_flux.types import CameraFluxError

    try:
        import torch
    except (ImportError, OSError) as exc:
        if is_oom_error(exc):
            raise CameraFluxError(
                f"Not enough memory to load PyTorch ({exc}). "
                "Close other programs or increase the paging file."
            ) from exc
        if isinstance(exc, ModuleNotFoundError) and exc.name in (None, "torch"):
            raise CameraFluxError(
                "PyTorch with CUDA is not installed. Start with .venv\\Scripts\\python.exe "
                "and follow the install steps in README.md."
            ) from exc
        raise CameraFluxError(
            f"Could not load PyTorch libraries ({exc}). "
            "Reinstall requirements/torch.txt into .venv, check your NVIDIA driver and "
            "Microsoft Visual C++ Redistributable, and see README.md."
        ) from exc

    if not torch.cuda.is_available():
        raise CameraFluxError(
            "No CUDA GPU was detected. camera-flux requires an NVIDIA GPU with CUDA drivers."
        )

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < MIN_FREE_VRAM_BYTES:
        free_gib = free_bytes / 1024**3
        total_gib = total_bytes / 1024**3
        need_gib = MIN_FREE_VRAM_BYTES / 1024**3
        raise CameraFluxError(
            f"Not enough free GPU memory: {free_gib:.1f} GiB free of {total_gib:.1f} GiB "
            f"(need at least {need_gib:.1f} GiB). Close other GPU programs and try again."
        )


def _report_stale_outputs(output_dir: Path | None, written: Sequence[Path]) -> None:
    if output_dir is None:
        return
    written_names = {p.name for p in written}
    stale = [
        output_dir / name
        for name in OUTPUT_FILENAMES
        if name not in written_names and (output_dir / name).is_file()
    ]
    if not stale:
        return
    _safe_write(
        f"Note: these files in {output_dir} are from an earlier run and were kept:",
        stream=sys.stderr,
    )
    for path in stale:
        _safe_write(f"  - {path}", stream=sys.stderr)


def _format_matte_progress(done: int, total: int, elapsed: float) -> str:
    pct = int(min(100, (done * 100) // max(1, total)))
    if done >= total:
        return f"      Matte: {done}/{total} frames (100%)"
    eta = elapsed * (total - done) / max(1, done)
    return f"      Matte: {done}/{total} frames ({pct}%) - ETA {_format_elapsed(eta)}"


def _is_our_warning(filename: str) -> bool:
    if not filename:
        return False
    try:
        Path(filename).resolve().relative_to(_REPO_ROOT / "camera_flux")
    except (OSError, ValueError):
        return False
    return True


@contextlib.contextmanager
def _plain_warnings():
    """Print ``UserWarning`` from our own modules as ``Warning: ...`` without source paths."""
    orig_showwarning = warnings.showwarning

    def showwarning(message, category, filename, lineno, file=None, line=None):
        if issubclass(category, UserWarning) and _is_our_warning(str(filename)):
            _safe_write(f"Warning: {message}", stream=sys.stderr if file is None else file)
            return
        orig_showwarning(message, category, filename, lineno, file=file, line=line)

    warnings.showwarning = showwarning
    try:
        yield
    finally:
        warnings.showwarning = orig_showwarning


class _LineFilterStream:
    """Drop specific known harmless third-party lines while forwarding everything else."""

    def __init__(self, target: TextIO, drop_substrings: tuple[str, ...]) -> None:
        self._target = target
        self._drop = drop_substrings
        self._buf = ""

    @property
    def encoding(self) -> str:
        return getattr(self._target, "encoding", None) or "utf-8"

    def isatty(self) -> bool:
        return bool(getattr(self._target, "isatty", lambda: False)())

    def _emit_line(self, line: str) -> None:
        if any(tok in line for tok in self._drop):
            return
        self._target.write(line)

    def write(self, data: str) -> int:
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit_line(line + "\n")
        return len(data)

    def flush(self) -> None:
        if self._buf and not any(tok in self._buf for tok in self._drop):
            self._target.write(self._buf)
            self._buf = ""
        self._target.flush()

    def close_buf(self) -> None:
        if self._buf:
            self._emit_line(self._buf)
            self._buf = ""
        self._target.flush()


@contextlib.contextmanager
def _quiet_pose_noise():
    """Hide only the two known harmless noises during pose estimation."""
    drop = ("Skip loading CUDA and cuDNN DLLs",)
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    flt_out = _LineFilterStream(orig_stdout, drop)
    flt_err = _LineFilterStream(orig_stderr, drop)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Sparse CSR tensor support is in beta state.*",
            category=UserWarning,
        )
        sys.stdout = flt_out  # type: ignore[assignment]
        sys.stderr = flt_err  # type: ignore[assignment]
        try:
            yield
        finally:
            flt_out.close_buf()
            flt_err.close_buf()
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr


def _is_disk_full_error(exc: BaseException) -> bool:
    if not isinstance(exc, OSError):
        return False
    return exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) == 112


def _run_pipeline(
    args: argparse.Namespace,
    state: dict[str, object],
) -> tuple[list[Path], str | None]:
    from camera_flux.types import CameraFluxError

    _configure_offline_env()
    total_start = time.monotonic()

    # Cheap checks first so avoidable errors fail immediately.
    source, output_dir = _check_inputs(args)
    state["output_dir"] = output_dir

    if args.refiner == "vitmatte":
        _safe_write(
            "Warning: ViTMatte's training data terms (Adobe Image Matting Dataset) are disputed. "
            "Check them before any commercial use."
        )

    video_info = _probe_video(source)
    _check_gpu()

    import camera_flux.export as export
    import camera_flux.matte as matte
    import camera_flux.models as models
    import camera_flux.pose as pose
    import camera_flux.video as video

    blender = export.find_blender(args.blender)
    if blender is None:
        _safe_write(
            "Blender 4.5 or newer was not found. Skipping FBX export "
            f"(get Blender at {BLENDER_DOWNLOAD_URL})."
        )

    weights_dir = _DEFAULT_WEIGHTS_DIR
    models.ensure_weights(weights_dir, vitmatte=(args.refiner == "vitmatte"), assume_yes=args.yes)

    _check_work_disk_space(output_dir, video_info, start=args.start, duration=args.duration)

    camera_mode = "background" if args.handheld else "static"
    written: list[Path] = []
    state["written"] = written
    fbx_error: str | None = None
    work_dir = Path(tempfile.mkdtemp(prefix=".work-", dir=output_dir))

    try:
        t0 = time.monotonic()
        _safe_write("[1/4] Preparing video...")
        clip = video.prepare_video(source, work_dir, start=args.start, duration=args.duration)
        _safe_write(
            f"      Done ({_format_elapsed(time.monotonic() - t0)}): "
            f"{clip.width}x{clip.height}, {clip.frame_count} frames @ {clip.fps:.3g} fps"
        )

        focal_px = (
            focal_mm_to_px(args.focal_mm, clip.width, clip.height)
            if args.focal_mm is not None
            else None
        )

        t0 = time.monotonic()
        _safe_write(f"[2/4] Estimating motion ({camera_mode} camera)...")
        with _quiet_pose_noise():
            pose_result = pose.estimate_motion(
                clip,
                work_dir,
                weights_dir,
                camera_mode=camera_mode,
                focal_px=focal_px,
            )
        _safe_write(f"      Done ({_format_elapsed(time.monotonic() - t0)})")

        # Write animation files before matte starts so a matte failure cannot lose them.
        t0 = time.monotonic()
        _safe_write("[3/4] Writing animation files...")
        bvh_path = output_dir / "motion.bvh"
        export.write_bvh(pose_result.motion, bvh_path)
        written.append(bvh_path)

        cam_path = output_dir / "camera.json"
        export.write_camera_json(pose_result.camera, clip, cam_path)
        written.append(cam_path)

        if blender is not None:
            fbx_path = output_dir / "motion.fbx"
            try:
                export.write_fbx(pose_result.motion, pose_result.camera, fbx_path, blender)
            except CameraFluxError as exc:
                fbx_error = str(exc)
                _safe_write(
                    f"Warning: FBX export failed ({fbx_error}). Continuing with actor matte.",
                    stream=sys.stderr,
                )
            else:
                written.append(fbx_path)
        _safe_write(f"      Done ({_format_elapsed(time.monotonic() - t0)})")

        t0 = time.monotonic()
        _safe_write(f"[4/4] Extracting actor matte ({args.refiner} refiner)...")
        mask_path = output_dir / "mask.mp4"
        total_frames = clip.frame_count
        is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        last_update = 0.0
        last_bucket = 0
        last_len = 0
        done = 0

        with (
            contextlib.closing(
                matte.extract_matte(clip, pose_result.track, weights_dir, refiner=args.refiner)
            ) as frames,
            video.MaskWriter(mask_path, clip) as writer,
        ):
            for alpha in frames:
                writer.write(alpha)
                done += 1
                now = time.monotonic()
                elapsed = now - t0
                if is_tty:
                    if done == total_frames or now - last_update >= 1.0:
                        msg = _format_matte_progress(done, total_frames, elapsed)
                        padded = msg.ljust(last_len)
                        last_len = len(msg)
                        _safe_write(padded, end="\n" if done == total_frames else "\r")
                        last_update = now
                else:
                    bucket = (done * 10) // max(1, total_frames)
                    if bucket > last_bucket or done == total_frames:
                        _safe_write(_format_matte_progress(done, total_frames, elapsed))
                        last_bucket = bucket
        written.append(mask_path)
        _safe_write(f"      Done ({_format_elapsed(time.monotonic() - t0)})")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    _safe_write(f"\nFinished in {_format_elapsed(time.monotonic() - total_start)}. Files written:")
    for path in written:
        _safe_write(f"  - {path}")
    return written, fbx_error


def main(argv: Sequence[str] | None = None) -> int:
    _configure_offline_env()
    parser = build_parser()
    args = parser.parse_args(argv)

    env_error = _check_environment()
    if env_error is not None:
        _safe_write(f"Error: {env_error}", stream=sys.stderr)
        return 1

    from camera_flux._errors import is_oom_error
    from camera_flux.types import CameraFluxError

    state: dict[str, object] = {"output_dir": None, "written": []}
    try:
        with _plain_warnings():
            written, fbx_error = _run_pipeline(args, state)
    except CameraFluxError as exc:
        _safe_write(f"Error: {exc}", stream=sys.stderr)
        _report_stale_outputs(state["output_dir"], state["written"])  # type: ignore[arg-type]
        return 1
    except KeyboardInterrupt:
        _safe_write("Cancelled.", stream=sys.stderr)
        _report_stale_outputs(state["output_dir"], state["written"])  # type: ignore[arg-type]
        return 130
    except Exception as exc:
        if is_oom_error(exc):
            _safe_write(
                f"Error: not enough memory ({exc}). "
                "Close other programs, use a shorter --duration, or increase the paging file.",
                stream=sys.stderr,
            )
        elif _is_disk_full_error(exc):
            folder = state["output_dir"] or (
                Path(exc.filename).parent if getattr(exc, "filename", None) else Path.cwd()
            )
            _safe_write(
                f"Error: disk is full in {folder}. Free up space and try again.",
                stream=sys.stderr,
            )
        else:
            msg = (
                f"Error: unexpected {type(exc).__name__}: {exc}. "
                "This is a bug in camera-flux that can be reported."
            )
            if not args.debug:
                msg += " Re-run with --debug for the full traceback."
            _safe_write(msg, stream=sys.stderr)
        if args.debug:
            traceback.print_exc(file=sys.stderr)
        _report_stale_outputs(state["output_dir"], state["written"])  # type: ignore[arg-type]
        return 1

    if fbx_error is not None:
        _safe_write(f"Error: motion.fbx was not written: {fbx_error}", stream=sys.stderr)
        _report_stale_outputs(state["output_dir"], written)
        return 1

    _report_stale_outputs(state["output_dir"], written)
    return 0

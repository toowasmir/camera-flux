"""Command-line entry point for camera-flux.

Heavy modules (torch, video, pose, matte, export) are imported inside functions
after argument parsing and environment checks so that ``python main.py --help``
stays instant and works even without dependencies installed.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import errno
import importlib.util
import io
import json
import math
import os
import secrets
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import warnings
from pathlib import Path
from typing import Sequence, TextIO

BLENDER_DOWNLOAD_URL = "https://www.blender.org/download/"
MIN_PYTHON_VERSION = (3, 12)
MIN_FREE_VRAM_BYTES = 6 * 1024**3  # 6 GiB free GPU memory minimum
OUTPUT_FILENAMES = (
    "motion.bvh",
    "camera.json",
    "scene.json",
    "motion.fbx",
    "mask.mp4",
    "plan.json",
    "motion_edited.bvh",
    "motion_edited.fbx",
)
PROJECT_DIRNAME = ".project"
AI_PROVIDERS = ("local", "chatgpt", "openai", "gemini", "claude")
CHARACTER_EXTENSIONS = (".fbx", ".glb", ".gltf", ".vrm", ".blend")
EXPORT_PRESETS = ("blender", "unity", "unreal")
SHEETS_DIRNAME = "ai_sheets"
_CAMERA_MODES = {"auto": "auto", "still": "static", "moving": "background"}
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
    parser.add_argument("video", type=Path, nargs="+", help="Input video file, or several of them.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output folder (default: output/<video name>). With several videos: the folder above theirs.",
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
        "--camera",
        choices=tuple(_CAMERA_MODES),
        default="auto",
        help="Whether the camera stood still while filming (default: auto, measured from the picture).",
    )
    parser.add_argument(
        "--handheld",
        dest="camera",
        action="store_const",
        const="moving",
        help="Same as --camera moving.",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Do not correct the motion against what the picture showed.",
    )
    parser.add_argument(
        "--no-fill",
        action="store_true",
        help="Do not let the motion model fill in legs that the picture did not show.",
    )
    parser.add_argument(
        "--no-scene",
        action="store_true",
        help="Do not detect scene surfaces; use the floor only.",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=None,
        help="Use this scene.json instead of detecting the scene.",
    )
    parser.add_argument(
        "--depth-scene",
        action="store_true",
        default=False,
        help="Also estimate 3D scene surfaces with the optional depth model.",
    )
    parser.add_argument("--request", default=None, help="What should be different (needs --ai).")
    parser.add_argument(
        "--ai",
        choices=tuple(AI_PROVIDERS),
        default=None,
        help="Let a vision model look at a few pictures of the video. Asks before sending them.",
    )
    parser.add_argument(
        "--ai-url",
        default=None,
        help="Address of the model server for --ai local (default: Ollama on this PC).",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="Use a plan.json made earlier. Sends nothing.",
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
    parser.add_argument(
        "--progress-json",
        action="store_true",
        help="Emit machine-readable JSON progress lines on standard output.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Also write preview.mp4 and preview.json into .preview/ of the output folder.",
    )
    parser.add_argument(
        "--character",
        type=Path,
        default=None,
        help="Also put the finished motion on your own rigged character (.fbx, .glb, .gltf, .vrm or .blend); needs Blender.",
    )
    parser.add_argument(
        "--preset",
        choices=EXPORT_PRESETS,
        default="blender",
        help="FBX export preset for --character: blender (default), unity or unreal.",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Seal the end of the motion into its start so it can repeat without a seam.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Remove horizontal root travel so the character moves in place (keeps height and facing).",
    )
    parser.add_argument(
        "--smooth",
        nargs="?",
        const=0.5,
        default=None,
        type=float,
        help="Adaptive motion smoothing in [0.0, 1.0]; with no value: 0.5.",
    )
    parser.add_argument(
        "--simplify",
        type=float,
        default=0.0,
        help="Reduce FBX keyframes in [0.0, 1.0] (default: 0).",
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


def _input_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """Check cheap input arguments and return ``(source, output_dir)`` without touching the disk."""
    from camera_flux.types import CameraFluxError

    if getattr(args, "scene", None) is not None and getattr(args, "no_scene", False):
        raise CameraFluxError("Use either --scene (a scene.json file) or --no-scene, not both.")
    if getattr(args, "depth_scene", False) and getattr(args, "no_scene", False):
        raise CameraFluxError("Use either --depth-scene or --no-scene, not both.")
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
    smooth = getattr(args, "smooth", None)
    if smooth is not None and (not math.isfinite(smooth) or not 0.0 <= smooth <= 1.0):
        raise CameraFluxError(f"--smooth must be between 0.0 and 1.0, got {smooth}.")
    simplify = getattr(args, "simplify", 0.0)
    if simplify is not None and (not math.isfinite(simplify) or not 0.0 <= simplify <= 1.0):
        raise CameraFluxError(f"--simplify must be between 0.0 and 1.0, got {simplify}.")

    output_dir = Path(args.output) if args.output is not None else Path("output") / source.stem

    for name in OUTPUT_FILENAMES:
        candidate = output_dir / name
        if _is_same_file(source, candidate):
            raise CameraFluxError(
                f"Input file {source} is the same as output file {candidate}. "
                "Choose a different output folder with -o so the input is not overwritten."
            )

    return source, output_dir


def _prepare_output_dir(output_dir: Path) -> None:
    """Create the output folder and check that it is writable."""
    from camera_flux.types import CameraFluxError

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe_fd, probe_name = tempfile.mkstemp(prefix=".write-test-", dir=output_dir)
        os.close(probe_fd)
        Path(probe_name).unlink(missing_ok=True)
    except OSError as exc:
        raise CameraFluxError(
            f"Output folder is not writable: {output_dir} ({exc}). Choose another folder with -o."
        ) from exc


def _check_inputs(args: argparse.Namespace) -> tuple[Path, Path]:
    source, output_dir = _input_paths(args)
    _prepare_output_dir(output_dir)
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


class _JsonEmitter:
    """Thread-safe JSON-lines emitter writing strictly to the original stdout."""

    def __init__(self, stream: TextIO) -> None:
        self.video: int | None = None  # number of the video from 1, when there are several
        self._stream = stream
        self._lock = threading.Lock()
        self._last_progress: dict[int, float] = {}

    def emit(self, event: dict[str, object]) -> None:
        if self.video is not None:
            event = {**event, "video": self.video}
        line = json.dumps(event, ensure_ascii=True) + "\n"
        with self._lock:
            self._stream.write(line)
            self._stream.flush()

    def stage(self, stage: int) -> None:
        self._last_progress.pop(stage, None)
        self.emit({"event": "stage", "stage": int(stage)})

    def progress(self, stage: int, done: int, total: int, *, force: bool = False) -> None:
        now = time.monotonic()
        last = self._last_progress.get(stage, 0.0)
        if not force and total > 0 and done < total and now - last < 0.25:
            return
        self._last_progress[stage] = now
        self.emit({"event": "progress", "stage": int(stage), "done": int(done), "total": int(total)})

    def warning(self, text: str) -> None:
        self.emit({"event": "warning", "text": str(text)})

    def error(self, text: str) -> None:
        self.emit({"event": "error", "text": str(text)})

    def done(
        self,
        files: Sequence[Path],
        frames: int,
        *,
        edited_frames: int | None = None,
        quality: float | None = None,
        likeness: dict[str, float] | None = None,
    ) -> None:
        event: dict[str, object] = {"event": "done", "files": [p.name for p in files], "frames": int(frames)}
        if edited_frames is not None:
            event["edited_frames"] = int(edited_frames)
        if quality is not None:
            event["quality"] = quality
        event["likeness"] = likeness
        self.emit(event)


@contextlib.contextmanager
def _redirect_stdout_to_stderr():
    """Send Python and native fd-1 stdout to stderr so --progress-json owns stdout."""
    orig_stdout = sys.stdout
    saved_fd1: int | None = None
    try:
        orig_stdout.flush()
    except Exception:
        pass

    try:
        stderr_fd = sys.stderr.fileno()
        stdout_fd = orig_stdout.fileno()
        saved_fd1 = os.dup(stdout_fd)
        os.dup2(stderr_fd, stdout_fd)
        json_fd = saved_fd1
        json_stream: TextIO = io.TextIOWrapper(
            os.fdopen(json_fd, "wb", closefd=False),
            encoding="ascii",
            errors="replace",
            line_buffering=True,
        )
        owns_wrapper = True
    except (AttributeError, OSError, io.UnsupportedOperation, ValueError):
        json_stream = orig_stdout
        owns_wrapper = False

    sys.stdout = sys.stderr
    try:
        yield _JsonEmitter(json_stream)
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        sys.stdout = orig_stdout
        if owns_wrapper:
            try:
                json_stream.flush()
                json_stream.close()
            except Exception:
                pass
        if saved_fd1 is not None:
            try:
                os.dup2(saved_fd1, orig_stdout.fileno())
            except Exception:
                pass
            try:
                os.close(saved_fd1)
            except Exception:
                pass


def _install_sigbreak_handler() -> None:
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is None:
        return
    try:
        signal.signal(sigbreak, signal.default_int_handler)
    except (OSError, ValueError):
        pass


def _report_stale_outputs(
    output_dir: Path | None,
    written: Sequence[Path],
    emitter: _JsonEmitter | None = None,
) -> None:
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
    if emitter is not None:
        names = ", ".join(p.name for p in stale)
        emitter.warning(f"These files in {output_dir} are from an earlier run and were kept: {names}")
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
def _plain_warnings(emitter: _JsonEmitter | None = None):
    """Print ``UserWarning`` from our own modules as ``Warning: ...`` without source paths."""
    orig_showwarning = warnings.showwarning

    def showwarning(message, category, filename, lineno, file=None, line=None):
        if issubclass(category, UserWarning) and _is_our_warning(str(filename)):
            if emitter is not None:
                emitter.warning(str(message))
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


def _check_ai_args(args: argparse.Namespace, emitter: _JsonEmitter | None):
    """Fail before any heavy work when the AI options cannot work. Returns the provider, or None."""
    from camera_flux.types import CameraFluxError

    if args.plan is not None and args.ai is not None:
        raise CameraFluxError("Use either --plan (sends nothing) or --ai, not both.")
    if args.request and args.ai is None:
        raise CameraFluxError("--request needs --ai, so that a model can read what you wrote.")
    if args.ai_url and args.ai != "local":
        raise CameraFluxError("--ai-url is only for --ai local.")
    if args.ai is None:
        return None
    # The window answers the question through standard input; a person needs a terminal.
    if emitter is None and not sys.stdin.isatty():
        raise CameraFluxError(
            "--ai asks before it sends pictures, and there is no interactive terminal to answer in. "
            "Run it in a terminal, or use --plan with a plan made earlier."
        )
    from camera_flux import understand

    provider = understand.get_provider(args.ai, base_url=args.ai_url)
    if args.ai != "local":
        from camera_flux.understand import credentials

        ready = credentials.status().get(args.ai)
        if not (ready.get("ready") if isinstance(ready, dict) else ready):
            raise CameraFluxError(
                f"{provider.label} is not set up yet. Start camera-flux.bat and set it up "
                "under 'What should be different?'."
            )
    return provider


def _read_plan_file(path: Path) -> object:
    """The content of a ``plan.json``; it is checked once the length of the motion is known."""
    from camera_flux.types import CameraFluxError

    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise CameraFluxError(
            f"Cannot read the plan {path} ({type(exc).__name__}: {exc}). "
            "Pass a plan.json written by camera-flux."
        ) from exc


def _ask_consent(name: str, provider, sheets: list[Path], emitter: _JsonEmitter | None) -> bool:
    if emitter is not None:
        question = secrets.token_hex(8)  # the answer must name it, so it cannot meet another question
        emitter.emit(
            {
                "event": "consent",
                "id": question,
                "provider": name,
                "label": provider.label,
                "destination": provider.destination,
                "sheets": [p.name for p in sheets],
            }
        )
        return sys.stdin is not None and sys.stdin.readline().strip() == f"yes {question}"
    target = f"{provider.label} ({provider.destination})"
    _safe_write(f"\n{len(sheets)} picture sheet(s) of your video would go to {target}.")
    _safe_write(f"Look at them first: {sheets[0].parent if sheets else '-'}")
    _safe_write("Your request and a few measured numbers go with them; no file name, path or sound.")
    try:
        answer = input(f"Send these pictures to {provider.label}? [y/N]: ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _log_failure(exc: Exception, *, message: bool = True) -> str:
    """Where an optional step broke goes to the log; returns the cause in a few words.

    Without ``message`` the text of an unexpected error is left out: it could quote a key.
    """
    from camera_flux.types import CameraFluxError

    if isinstance(exc, CameraFluxError):
        return str(exc)
    cause = f"{type(exc).__name__}: {exc}" if message else type(exc).__name__
    _safe_write("".join(traceback.format_tb(exc.__traceback__)) + cause, stream=sys.stderr)
    return cause


def _ask_ai(args: argparse.Namespace, provider, clip, pose_result, output_dir: Path, emitter, warn):
    """Return the model's plan, or None when the user declines or the model cannot be asked."""
    try:
        from camera_flux import understand

        pictures = understand.make_sheets(clip, pose_result.track)
        folder = output_dir / SHEETS_DIRNAME
        folder.mkdir(exist_ok=True)
        for old in folder.glob("sheet_*.jpg"):
            old.unlink(missing_ok=True)
        sheets = []
        for number, picture in enumerate(pictures, 1):
            sheets.append(folder / f"sheet_{number:02d}.jpg")
            sheets[-1].write_bytes(picture)
        if not _ask_consent(args.ai, provider, sheets, emitter):
            _safe_write("Nothing was sent. Continuing without AI.")
            return None
        _safe_write(f"      Waiting for the answer of {provider.label}...")
        return understand.ask(pictures, pose_result.motion, args.request or "", provider)
    except Exception as exc:  # an optional step never costs the result; Ctrl+C is not an Exception
        warn(f"The AI could not be used ({_log_failure(exc, message=False)}). Continuing without it.")
        return None


def _warner(emitter: _JsonEmitter | None):
    def warn(text: str, *, to_stderr: bool = False) -> None:
        if emitter is not None:
            emitter.warning(text)
        stream = sys.stderr if (emitter is not None or to_stderr) else sys.stdout
        _safe_write(f"Warning: {text}", stream=stream)

    return warn


def _prepare_models(
    args: argparse.Namespace,
    output_dir: Path,
    video_info,
    emitter: _JsonEmitter | None,
    *,
    known_blender: Path | None = None,
):
    """Find Blender, fetch what is missing and check the disk. Returns Blender's path or None."""
    import camera_flux.export as export
    import camera_flux.models as models

    blender = known_blender if known_blender is not None else export.find_blender(args.blender)
    if blender is None:
        msg = (
            "Blender 4.5 or newer was not found. Skipping FBX export "
            f"(get Blender at {BLENDER_DOWNLOAD_URL})."
        )
        if emitter is not None:
            emitter.warning(msg)
        else:
            _safe_write(msg)

    ensure_kwargs: dict[str, object] = {
        "vitmatte": args.refiner == "vitmatte",
        "assume_yes": args.yes,
        "fill": not args.no_fill,
    }
    if getattr(args, "depth_scene", False):
        ensure_kwargs["depth"] = True
    if emitter is not None:
        ensure_kwargs["on_stage_start"] = lambda: emitter.stage(0)
        ensure_kwargs["on_progress"] = lambda d, t: emitter.progress(0, d, t, force=(d == t))
    models.ensure_weights(_DEFAULT_WEIGHTS_DIR, **ensure_kwargs)  # type: ignore[arg-type]

    _check_work_disk_space(output_dir, video_info, start=args.start, duration=args.duration)
    return blender


def _prepare_clip(args: argparse.Namespace, source: Path, work_dir: Path, emitter: _JsonEmitter | None):
    import camera_flux.video as video

    t0 = time.monotonic()
    if emitter is not None:
        emitter.stage(1)
    _safe_write("[1/4] Preparing video...")
    clip = video.prepare_video(source, work_dir, start=args.start, duration=args.duration)
    _safe_write(
        f"      Done ({_format_elapsed(time.monotonic() - t0)}): "
        f"{clip.width}x{clip.height}, {clip.frame_count} frames @ {clip.fps:.3g} fps"
    )
    return clip


def _refine(args: argparse.Namespace, pose_result, scene, warn):
    """``pose_result`` with its motion corrected against what the picture showed."""
    evidence = getattr(pose_result, "evidence", None)
    if args.no_refine or evidence is None:
        return pose_result
    try:
        from camera_flux import refine
    except ImportError as exc:
        if importlib.util.find_spec("camera_flux.refine") is not None:
            warn(f"The motion could not be checked against the video ({_log_failure(exc)}). Keeping it as it was read.")
        return pose_result  # not part of this copy
    try:
        result = refine.refine(pose_result.motion, evidence, pose_result.camera.intrinsics, scene=scene)
        refined = copy.copy(pose_result)
        refined.motion = result.motion
    except Exception as exc:
        warn(f"The motion could not be checked against the video ({_log_failure(exc)}). Keeping it as it was read.")
        return pose_result
    return refined


def _detect_scene(pose_result, ai_contacts, warn, *, keep_previous: bool = False):
    """Detect the scene; an unexpected failure is a warning and falls back to no scene."""
    try:
        from camera_flux import scene as scene_module

        movement = scene_module.detect_scene(
            pose_result.motion,
            getattr(pose_result, "evidence", None),
            pose_result.camera.intrinsics,
            ai_contacts=ai_contacts,
        )
        return movement
    except Exception as exc:
        if keep_previous:
            warn(f"Scene detection with the plan contacts could not be done ({_log_failure(exc)}). "
                 "Continuing with the scene detected before.")
        else:
            warn(f"Scene detection could not be done ({_log_failure(exc)}). Continuing with floor only.")
        return None


def _add_shortcut_edits(plan, *, loop: bool, in_place: bool, smooth: float | None = None) -> None:
    """Append --loop / --in-place / --smooth to an existing plan, once each."""
    wants_smooth = smooth is not None and smooth > 0.0
    if not (loop or in_place or wants_smooth):
        return
    from camera_flux import edit as edit_module

    if loop and not any(isinstance(e, edit_module.Loop) for e in plan.edits):
        plan.edits.append(edit_module.Loop())
    if in_place and not any(isinstance(e, edit_module.InPlace) for e in plan.edits):
        plan.edits.append(edit_module.InPlace("xz"))
    if wants_smooth and not any(isinstance(e, edit_module.Smooth) for e in plan.edits):
        plan.edits.append(edit_module.Smooth(amount=smooth, preserve_contacts=True))


def _shortcut_edit_dicts(loop: bool, in_place: bool, smooth: float | None = None) -> list[dict]:
    edits = []
    if loop:
        edits.append({"type": "loop", "blend_frames": None})
    if in_place:
        edits.append({"type": "in_place", "axes": "xz"})
    if smooth is not None and smooth > 0.0:
        edits.append({"type": "smooth", "amount": smooth, "preserve_contacts": True})
    return edits


def _make_plan(args: argparse.Namespace, provider, plan_data, clip, pose_result, output_dir: Path, emitter, warn):
    """The plan of the AI or of --plan, with its form as saved. ``(None, None)`` without one."""
    plan, saved_plan = None, None
    from_plan = False
    motion = pose_result.motion
    frames = len(motion.rotations)
    wants_loop = bool(getattr(args, "loop", False))
    wants_in_place = bool(getattr(args, "in_place", False))
    smooth = getattr(args, "smooth", None)
    wants_smooth = smooth is not None and smooth > 0.0
    if provider is not None:
        plan = _ask_ai(args, provider, clip, pose_result, output_dir, emitter, warn)
        from_plan = plan is not None
    if plan is not None or plan_data is not None:
        try:
            from camera_flux import understand

            if plan is None:
                plan = understand.plan_from_dict(plan_data, frames)
            from_plan = True
            _add_shortcut_edits(plan, loop=wants_loop, in_place=wants_in_place, smooth=smooth)
            saved_plan = understand.plan_to_dict(plan)  # before anchoring adds its own notes
            understand.anchor(plan, motion)  # also replaces plan.contacts
        except Exception as exc:
            warn(f"The plan could not be used ({_log_failure(exc)}). Continuing without it.")
            plan = None
            saved_plan = None
            from_plan = False
    if plan is None and (wants_loop or wants_in_place or wants_smooth):
        try:
            from camera_flux import understand

            plan = understand.plan_from_dict(
                {"summary": "", "contacts": [], "notes": [],
                 "edits": _shortcut_edit_dicts(wants_loop, wants_in_place, smooth)},
                frames,
            )
            saved_plan = understand.plan_to_dict(plan)
        except Exception as exc:
            warn(f"The changes could not be applied ({_log_failure(exc)}). Continuing without them.")
            plan = None
            saved_plan = None
    if plan is not None and from_plan:
        if emitter is not None:
            emitter.emit(
                {"event": "understood", "summary": str(plan.summary), "notes": [str(n) for n in plan.notes]}
            )
        _safe_write(f"      The AI understood: {plan.summary}")
        for note in plan.notes:
            _safe_write(f"      Note: {note}")
    return plan, saved_plan


def _make_layers(args: argparse.Namespace, clip, pose_result, plan, warn) -> list:
    if args.no_fill:
        return []
    try:
        from camera_flux import fill

        return fill.make_versions(
            pose_result.motion,
            pose_result.confidence,
            _DEFAULT_WEIGHTS_DIR,
            contacts=plan.contacts if plan is not None else (),
        )
    except Exception as exc:
        warn(f"Hidden parts could not be filled in ({_log_failure(exc)}). Keeping the motion as it was read.")
        return []


def _with_layers(motion, layers):
    """The motion with the chosen version of every layer, for when there is no project."""
    rotations, root = motion.rotations.copy(), motion.root_positions.copy()
    for layer in layers:
        version = layer.versions[layer.chosen]
        rotations[layer.start : layer.end] = version.rotations
        root[layer.start : layer.end] = version.root_positions
    return dataclasses.replace(motion, rotations=rotations, root_positions=root)


def _new_project(args: argparse.Namespace, output_dir: Path, clip, pose_result, layers, plan, scene, warn):
    """Save the project before anything else is written. Returns ``(project or None, motion)``."""
    old = output_dir / PROJECT_DIRNAME
    if old.exists():  # an earlier run's must not stay
        shutil.rmtree(old, ignore_errors=True)
    motion = None
    try:
        from camera_flux.project import create

        said = {} if plan is None else {"contacts": plan.contacts, "summary": plan.summary, "notes": plan.notes}
        project = create(
            output_dir, clip, pose_result, layers=layers, start=args.start, scene=scene,
            **{"contacts": (), "summary": "", "notes": (), **said},
        )
        motion = project.motion()
        project.save()
    except Exception as exc:
        warn(f"The project could not be saved, so this result cannot be changed later ({_log_failure(exc)}).")
        shutil.rmtree(old, ignore_errors=True)
        project = None
    return project, motion if motion is not None else _with_layers(pose_result.motion, layers)


def _report_filled(layers, fps: float, emitter: _JsonEmitter | None) -> None:
    spans = [
        [round(layer.start / fps, 2), round(layer.end / fps, 2)]
        for layer in layers
        if layer.versions[layer.chosen].kind == "ai"
    ]
    if not spans:
        return
    if emitter is not None:
        emitter.emit({"event": "filled", "spans": spans})
    times = ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in spans)
    _safe_write(f"      The legs were hidden and made by the AI at: {times}")


def _estimate(args: argparse.Namespace, provider, plan_data, clip, work_dir: Path, output_dir: Path, emitter, warn,
              fixed_scene=None):
    """Stage 2: read the motion, check it against the video, fill hidden parts, save the project."""
    import camera_flux.pose as pose

    focal_px = (
        focal_mm_to_px(args.focal_mm, clip.width, clip.height) if args.focal_mm is not None else None
    )
    camera_mode = _CAMERA_MODES[args.camera]
    t0 = time.monotonic()
    if emitter is not None:
        emitter.stage(2)
    _safe_write(f"[2/4] Estimating motion ({camera_mode} camera)...")
    with _quiet_pose_noise():
        pose_result = pose.estimate_motion(
            clip, work_dir, _DEFAULT_WEIGHTS_DIR, camera_mode=camera_mode, focal_px=focal_px
        )
    auto_scene = fixed_scene is None and not getattr(args, "no_scene", False)
    scene = fixed_scene
    if auto_scene:
        scene = _detect_scene(pose_result, (), warn)
    pose_result = _refine(args, pose_result, scene, warn)
    plan, saved_plan = _make_plan(args, provider, plan_data, clip, pose_result, output_dir, emitter, warn)
    if auto_scene and plan is not None and getattr(plan, "contacts", None):
        updated = _detect_scene(pose_result, plan.contacts, warn, keep_previous=scene is not None)
        if updated is not None:
            scene = updated
    if getattr(args, "depth_scene", False):
        try:
            from camera_flux import scene as scene_module

            depth_scene = scene_module.estimate_depth_surfaces(
                clip.path,
                pose_result.motion,
                pose_result.camera,
                getattr(pose_result, "evidence", None),
                weights_dir=_DEFAULT_WEIGHTS_DIR,
                base_scene=scene,
            )
            if depth_scene is not None:
                scene = depth_scene
        except Exception as exc:
            warn(
                f"Depth scene geometry could not be estimated ({_log_failure(exc)}). "
                "Continuing with the existing scene."
            )
    layers = _make_layers(args, clip, pose_result, plan, warn)
    project, motion = _new_project(args, output_dir, clip, pose_result, layers, plan, scene, warn)
    _report_filled(layers, clip.fps, emitter)
    _safe_write(f"      Done ({_format_elapsed(time.monotonic() - t0)})")
    return pose_result, motion, plan, saved_plan, project, scene


def _camera_for_motion(camera, motion):
    """A static camera when an edited motion's frame count no longer matches a moving camera."""
    if (
        getattr(camera, "is_moving", False)
        and camera.rotations is not None
        and len(camera.rotations) != len(motion.rotations)
    ):
        from camera_flux.types import Camera

        return Camera(camera.intrinsics, camera.rotation, camera.position)
    return camera


def _write_edited(args, motion, camera, plan, project, output_dir, blender, written, state, warn):
    try:
        from camera_flux import edit

        edited = edit.apply_edits(motion, plan.edits, None if args.no_fill else _DEFAULT_WEIGHTS_DIR)
        import camera_flux.export as export

        edited_bvh = output_dir / "motion_edited.bvh"
        export.write_bvh(edited, edited_bvh)
        written.append(edited_bvh)
        state["edited_frames"] = len(edited.rotations)
        if blender is not None:
            edited_fbx = output_dir / "motion_edited.fbx"
            export.write_fbx(
                edited, _camera_for_motion(camera, edited), edited_fbx, blender,
                simplify=getattr(args, "simplify", 0.0),
            )
            written.append(edited_fbx)
    except Exception as exc:
        warn(f"Your changes could not be applied ({_log_failure(exc)}). The unchanged motion files are complete.")
        return None
    if project is not None:
        try:
            project.edits = list(plan.edits)
            project.save()
        except Exception as exc:
            warn(f"Your changes could not be saved in the project ({_log_failure(exc)}).")
    return edited


def _write_preview_motion(motion, camera, clip, path: Path, warn, scene=None) -> None:
    try:
        import camera_flux.preview as preview

        preview.write_preview_json(motion, camera, clip, path, scene=scene)
    except Exception as exc:
        warn(f"Preview motion could not be written: {exc}")


def _write_animation(
    args, clip, pose_result, motion, plan, saved_plan, project, scene, output_dir, blender, written, state,
    emitter, warn
) -> str | None:
    """Stage 3. Written before the matte starts so a matte failure cannot lose them.

    Returns why the FBX could not be written, or None.
    """
    import camera_flux.export as export
    from camera_flux.types import CameraFluxError

    fbx_error: str | None = None
    preview_dir = output_dir / ".preview"
    t0 = time.monotonic()
    if emitter is not None:
        emitter.stage(3)
    _safe_write("[3/4] Writing animation files...")
    bvh_path = output_dir / "motion.bvh"
    export.write_bvh(motion, bvh_path)
    written.append(bvh_path)

    cam_path = output_dir / "camera.json"
    export.write_camera_json(pose_result.camera, clip, cam_path)
    written.append(cam_path)

    if scene is not None:
        try:
            from camera_flux.scene import write_scene_json

            scene_path = output_dir / "scene.json"
            write_scene_json(scene, scene_path)
            written.append(scene_path)
        except Exception as exc:
            warn(f"scene.json could not be written ({_log_failure(exc)}).")

    if blender is not None:
        fbx_path = output_dir / "motion.fbx"
        try:
            export.write_fbx(
                motion, pose_result.camera, fbx_path, blender,
                simplify=getattr(args, "simplify", 0.0),
            )
        except CameraFluxError as exc:
            fbx_error = str(exc)
            warn(f"FBX export failed ({fbx_error}). Continuing with actor matte.", to_stderr=True)
        else:
            written.append(fbx_path)

    if plan is not None:
        plan_path = output_dir / "plan.json"
        try:
            plan_path.write_text(json.dumps(saved_plan, ensure_ascii=False, indent=2), encoding="utf-8")
            written.append(plan_path)
        except Exception as exc:
            warn(f"plan.json could not be written ({_log_failure(exc)}).")

    edited = None
    if plan is not None and plan.edits:
        edited = _write_edited(
            args, motion, pose_result.camera, plan, project, output_dir, blender, written, state, warn
        )

    if args.preview:
        _write_preview_motion(motion, pose_result.camera, clip, preview_dir / "preview.json", warn, scene=scene)
        (preview_dir / "edited.json").unlink(missing_ok=True)
        if edited is not None:
            _write_preview_motion(edited, pose_result.camera, clip, preview_dir / "edited.json", warn, scene=scene)
    _safe_write(f"      Done ({_format_elapsed(time.monotonic() - t0)})")
    return fbx_error


def _strip_windows_prefix(value: str) -> str:
    """Turn ``\\\\?\\C:\\...``, ``\\\\?\\UNC\\server\\...`` and ``\\\\.\\...`` into ordinary paths."""
    lower = value.lower()
    for prefix in ("\\\\?\\unc\\", "\\\\.\\unc\\", "//?/unc/", "//./unc/"):
        if lower.startswith(prefix):
            return "\\\\" + value[len(prefix):]
    for prefix in ("\\\\?\\", "\\\\.\\", "//?/", "//./"):
        if lower.startswith(prefix):
            return value[len(prefix):]
    return value


def _unc_admin_to_drive(value: str) -> str | None:
    """Map ``\\\\localhost\\C$\\...`` (and the PC's own name) to ``C:\\...``."""
    if not value.startswith("\\\\"):
        return None
    parts = value[2:].split("\\")
    if len(parts) < 2:
        return None
    host = parts[0].lower()
    local_names = {"localhost", "127.0.0.1", "."}
    computer = os.environ.get("COMPUTERNAME", "").lower()
    if computer:
        local_names.add(computer)
    share = parts[1]
    if host not in local_names or len(share) != 2 or not share[0].isalpha() or share[1] != "$":
        return None
    return f"{share[0]}:\\" + "\\".join(parts[2:])


def _lexical_keys(path: Path) -> set[str]:
    """Normalized absolute lexical spellings (no raw ``..`` forms), including local admin UNC → drive."""
    text = os.fspath(path)
    plain = _strip_windows_prefix(text)
    variants = [plain]
    for value in (text, plain):
        try:
            variants.append(_strip_windows_prefix(os.path.realpath(value)))
        except (OSError, ValueError):
            pass
    keys: set[str] = set()
    for value in variants:
        try:
            cleaned = os.path.normpath(os.path.abspath(_strip_windows_prefix(value)))
        except (OSError, ValueError):
            continue
        keys.add(os.path.normcase(cleaned))
        mapped = _unc_admin_to_drive(cleaned)
        if mapped is not None:
            keys.add(os.path.normcase(os.path.normpath(mapped)))
    return keys


def _stat_identity(path: Path) -> tuple[int, int] | None:
    """The filesystem identity (volume/device, file id) following links and aliases."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino


def _is_inside(path: Path, folder: Path) -> bool:
    """Whether ``path`` is ``folder`` or lies below it (aliases, UNC, links, ``..`` and ``\\\\?\\`` aware)."""
    for candidate in _lexical_keys(path):
        for base in _lexical_keys(folder):
            try:
                if os.path.commonpath([candidate, base]) == base:
                    return True
            except ValueError:
                pass

    folder_id = _stat_identity(folder)
    if folder_id is None:
        return False
    text = os.fspath(path)
    resolved_paths: list[Path] = []
    for value in (text, _strip_windows_prefix(text)):
        try:
            resolved = Path(_strip_windows_prefix(os.path.realpath(value)))
        except (OSError, ValueError):
            continue
        if resolved not in resolved_paths:
            resolved_paths.append(resolved)
    for current in resolved_paths:
        # The folder may be the path itself (existing or not) or any existing ancestor of it.
        while True:
            if _stat_identity(current) == folder_id:
                return True
            parent = current.parent
            if parent == current:
                break
            current = parent

    # A folder that does not exist yet: compare the nearest existing ancestor identity plus the tail.
    return False


def _character_path(args: argparse.Namespace, output_dir: Path) -> Path | None:
    """Check --character early, before any heavy work. Returns the path or None."""
    from camera_flux.types import CameraFluxError

    raw = getattr(args, "character", None)
    if raw is None:
        return None
    path = Path(raw)
    if not path.is_file():
        # An extended-length path with ".." is not openable as written; try its resolved form.
        resolved = Path(_strip_windows_prefix(os.path.realpath(os.fspath(path))))
        if resolved.is_file():
            path = resolved
        else:
            raise CameraFluxError(
                f"Character file not found: {path}. "
                "Pass a rigged character (.fbx, .glb, .gltf, .vrm or .blend) with --character."
            )
    if path.suffix.lower() not in CHARACTER_EXTENSIONS:
        raise CameraFluxError(
            f"Unsupported character format {path.suffix or '(none)'!r}: {path.name}. "
            "Use .fbx, .glb, .gltf, .vrm or .blend."
        )
    if _is_inside(path, output_dir):
        raise CameraFluxError(
            f"The character file is inside the output folder ({path}). "
            "The run writes and removes files there, so the original character could be overwritten or lost. "
            "Move the character file to another folder and pass that path with --character."
        )
    return path


def _unique_output_path(path: Path) -> Path:
    """``path`` if free, otherwise ``stem (2).suffix``, ``(3)`` and so on."""
    if not path.exists():
        return path
    counter = 2
    while True:
        candidate = path.parent / f"{path.stem} ({counter}){path.suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _apply_character(
    character: Path | None,
    args: argparse.Namespace,
    output_dir: Path,
    written: list[Path],
    blender: Path | None,
    warn,
) -> None:
    """Put the finished motion on the user's character and write ``<name>_motion.fbx``."""
    if character is None:
        return
    from camera_flux.retarget import apply_to_character
    from camera_flux.types import CameraFluxError

    edited_bvh = output_dir / "motion_edited.bvh"
    motion_bvh = edited_bvh if edited_bvh in written else output_dir / "motion.bvh"
    out_path = _unique_output_path(output_dir / f"{character.stem}_motion.fbx")
    _safe_write("Putting the motion on your character...")
    try:
        report = apply_to_character(
            motion_bvh,
            character,
            out_path,
            blender,
            preset=args.preset,
            in_place=bool(args.in_place),
            simplify=getattr(args, "simplify", 0.0),
        )
    except CameraFluxError as exc:
        raise CameraFluxError(
            f"The motion could not be put on your character ({exc}). The motion files are complete."
        ) from exc
    except Exception as exc:
        raise CameraFluxError(
            f"The motion could not be put on your character ({type(exc).__name__}: {exc}). "
            "The motion files are complete."
        ) from exc
    written.append(out_path)
    try:
        if report is not None and hasattr(report, "format_short"):
            _safe_write(report.format_short())
    except Exception:
        pass


def _write_matte(args, clip, track, output_dir: Path, written, emitter, warn) -> None:
    """Stage 4: the actor matte, and the preview video beside it."""
    import camera_flux.matte as matte
    import camera_flux.video as video

    preview_dir = output_dir / ".preview"
    t0 = time.monotonic()
    if emitter is not None:
        emitter.stage(4)
    _safe_write(f"[4/4] Extracting actor matte ({args.refiner} refiner)...")
    mask_path = output_dir / "mask.mp4"
    total_frames = clip.frame_count
    is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)()) and emitter is None
    last_update = 0.0
    last_bucket = 0
    last_len = 0
    done = 0

    preview_writer = None
    if args.preview:
        try:
            import camera_flux.preview as preview

            pw = preview.PreviewVideoWriter(preview_dir / "preview.mp4", clip)
            pw.__enter__()
            preview_writer = pw
        except Exception as exc:
            warn(f"Preview video could not be started: {exc}")
            preview_writer = None

    try:
        with (
            contextlib.closing(
                matte.extract_matte(clip, track, _DEFAULT_WEIGHTS_DIR, refiner=args.refiner)
            ) as frames,
            video.MaskWriter(mask_path, clip) as writer,
        ):
            for alpha in frames:
                writer.write(alpha)
                if preview_writer is not None:
                    try:
                        preview_writer.write(alpha)
                    except Exception as exc:
                        warn(f"Preview video stopped: {exc}")
                        try:
                            preview_writer.__exit__(type(exc), exc, exc.__traceback__)
                        except Exception:
                            pass
                        preview_writer = None
                done += 1
                if emitter is not None:
                    emitter.progress(4, done, total_frames, force=(done == total_frames))
                    continue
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
    finally:
        if preview_writer is not None:
            try:
                preview_writer.__exit__(None, None, None)
            except Exception as exc:
                warn(f"Preview video could not be finalized: {exc}")
    written.append(mask_path)
    _safe_write(f"      Done ({_format_elapsed(time.monotonic() - t0)})")


def _report_scores(motion, pose_result, state: dict[str, object], warn, scene=None) -> None:
    try:
        from camera_flux import quality

        state["quality"] = round(float(quality.measure(motion, scene=scene).total), 1)
    except Exception as exc:
        warn(f"The motion could not be scored: {_log_failure(exc)}")
    else:
        _safe_write(
            f"\nMotion quality: {state['quality']} of 100 (how steady the feet are and how smooth "
            "the movement is, not how close it is to the video)."
        )
    evidence = getattr(pose_result, "evidence", None)
    if evidence is None:
        return
    try:
        from camera_flux import likeness

        result = likeness.measure(motion, evidence, pose_result.camera.intrinsics)
        total, coverage = round(float(result.total), 1), round(float(result.coverage), 3)
        if not (math.isfinite(total) and math.isfinite(coverage)):
            return  # nothing was seen
    except Exception as exc:
        warn(f"The motion could not be compared with the video: {_log_failure(exc)}")
        return
    state["likeness"] = {"total": total, "coverage": coverage}
    _safe_write(
        f"Likeness to the video: {total} of 100 (how closely the skeleton follows what the picture showed; "
        f"{coverage:.0%} of its joints could be seen, and one camera cannot see depth)."
    )


def _run_pipeline(
    args: argparse.Namespace,
    state: dict[str, object],
    emitter: _JsonEmitter | None = None,
) -> tuple[list[Path], str | None, int]:
    warn = _warner(emitter)
    _configure_offline_env()
    total_start = time.monotonic()

    # Cheap checks first so avoidable errors fail immediately and before the output folder is created.
    source, output_dir = _input_paths(args)
    state["output_dir"] = output_dir

    character = _character_path(args, output_dir)
    character_blender = None
    if character is not None:
        import camera_flux.export as export
        from camera_flux.types import CameraFluxError

        character_blender = export.find_blender(args.blender)
        if character_blender is None:
            raise CameraFluxError(
                "Blender 4.5 or newer is needed to put the motion on your character (--character), "
                f"but it was not found. Install Blender (get it at {BLENDER_DOWNLOAD_URL}) or pass --blender <path>."
            )

    _prepare_output_dir(output_dir)

    if args.refiner == "vitmatte":
        warn(
            "ViTMatte's training data terms (Adobe Image Matting Dataset) are disputed. "
            "Check them before any commercial use."
        )

    provider = _check_ai_args(args, emitter)
    plan_data = _read_plan_file(args.plan) if args.plan is not None else None
    fixed_scene = None
    if getattr(args, "scene", None) is not None:
        from camera_flux.scene import read_scene_json

        fixed_scene = read_scene_json(args.scene)

    video_info = _probe_video(source)
    _check_gpu()
    blender = _prepare_models(args, output_dir, video_info, emitter, known_blender=character_blender)

    written: list[Path] = []
    state["written"] = written
    work_dir = Path(tempfile.mkdtemp(prefix=".work-", dir=output_dir))
    try:
        clip = _prepare_clip(args, source, work_dir, emitter)
        pose_result, motion, plan, saved_plan, project, scene = _estimate(
            args, provider, plan_data, clip, work_dir, output_dir, emitter, warn, fixed_scene=fixed_scene
        )
        fbx_error = _write_animation(
            args, clip, pose_result, motion, plan, saved_plan, project, scene, output_dir, blender, written,
            state, emitter, warn,
        )
        _apply_character(character, args, output_dir, written, blender, warn)
        _write_matte(args, clip, pose_result.track, output_dir, written, emitter, warn)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    _report_scores(motion, pose_result, state, warn, scene=scene)

    _safe_write(f"\nFinished in {_format_elapsed(time.monotonic() - total_start)}. Files written:")
    for path in written:
        _safe_write(f"  - {path}")
    return written, fbx_error, clip.frame_count


def _main_with_emitter(args: argparse.Namespace, emitter: _JsonEmitter | None) -> int:
    def emit_err(text: str) -> None:
        if emitter is not None:
            emitter.error(text)
        _safe_write(f"Error: {text}", stream=sys.stderr)

    env_error = _check_environment()
    if env_error is not None:
        emit_err(env_error)
        return 1

    from camera_flux._errors import is_oom_error
    from camera_flux.types import CameraFluxError

    state: dict[str, object] = {"output_dir": None, "written": []}
    try:
        with _plain_warnings(emitter):
            written, fbx_error, frame_count = _run_pipeline(args, state, emitter)
    except CameraFluxError as exc:
        emit_err(str(exc))
        _report_stale_outputs(state["output_dir"], state["written"], emitter)  # type: ignore[arg-type]
        return 1
    except KeyboardInterrupt:
        if emitter is not None:
            emitter.error("Cancelled.")
        _safe_write("Cancelled.", stream=sys.stderr)
        _report_stale_outputs(state["output_dir"], state["written"], emitter)  # type: ignore[arg-type]
        return 130
    except Exception as exc:
        if is_oom_error(exc):
            emit_err(
                f"not enough memory ({exc}). "
                "Close other programs, use a shorter --duration, or increase the paging file."
            )
        elif _is_disk_full_error(exc):
            folder = state["output_dir"] or (
                Path(exc.filename).parent if getattr(exc, "filename", None) else Path.cwd()
            )
            emit_err(f"disk is full in {folder}. Free up space and try again.")
        else:
            msg = (
                f"unexpected {type(exc).__name__}: {exc}. "
                "This is a bug in camera-flux that can be reported."
            )
            if not args.debug:
                msg += " Re-run with --debug for the full traceback."
            emit_err(msg)
        if args.debug:
            traceback.print_exc(file=sys.stderr)
        _report_stale_outputs(state["output_dir"], state["written"], emitter)  # type: ignore[arg-type]
        return 1

    if fbx_error is not None:
        emit_err(f"motion.fbx was not written: {fbx_error}")
        _report_stale_outputs(state["output_dir"], written, emitter)
        return 1

    _report_stale_outputs(state["output_dir"], written, emitter)
    if emitter is not None:
        emitter.done(
            written,
            frame_count,
            edited_frames=state.get("edited_frames"),  # type: ignore[arg-type]
            quality=state.get("quality"),  # type: ignore[arg-type]
            likeness=state.get("likeness"),  # type: ignore[arg-type]
        )
    return 0


def _video_folders(videos: Sequence[Path], parent: Path) -> list[Path]:
    """One folder per video below ``parent``; videos of the same name do not share one."""
    folders: list[Path] = []
    taken: set[str] = set()
    for video in videos:
        name, number = video.stem, 2
        while name.lower() in taken:
            name, number = f"{video.stem} ({number})", number + 1
        taken.add(name.lower())
        folders.append(parent / name)
    return folders


def _main_many(args: argparse.Namespace, emitter: _JsonEmitter | None) -> int:
    """The videos one after the other. One failure does not stop the rest; Cancel does."""
    if len(args.video) == 1:
        args.video = args.video[0]
        return _main_with_emitter(args, emitter)
    if args.ai is not None:
        text = "--ai works with one video only. Run that video on its own."
        if emitter is not None:
            emitter.error(text)
        _safe_write(f"Error: {text}", stream=sys.stderr)
        return 1
    result = 0
    folders = _video_folders(args.video, args.output if args.output is not None else Path("output"))
    for number, (video, folder) in enumerate(zip(args.video, folders), 1):
        if emitter is not None:
            emitter.video = number
        _safe_write(f"\nVideo {number} of {len(folders)}: {video.name}")
        one = argparse.Namespace(**{**vars(args), "video": video, "output": folder})
        with warnings.catch_warnings():  # a warning of the video before is shown again
            code = _main_with_emitter(one, emitter)
        if code == 130:
            return code
        result = max(result, code)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    _configure_offline_env()
    _install_sigbreak_handler()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.progress_json:
        with _redirect_stdout_to_stderr() as emitter:
            return _main_many(args, emitter)
    return _main_many(args, None)

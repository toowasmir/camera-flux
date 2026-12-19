"""Video I/O built solely on OpenCV (opencv-python-headless 4.x).

No PyAV and no external FFmpeg executable are used. OpenCV's bundled FFmpeg
backend (``cv2.CAP_FFMPEG``) passes UTF-8 paths to Windows wide-character file
APIs, so paths containing spaces or non-ASCII characters (for example Turkish
letters such as ``ş``, ``ğ``, ``İ``) work directly without temporary renames.
"""

from __future__ import annotations

import math
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from camera_flux.types import CameraFluxError, Clip

# MJPG in AVI: compact, fast to write, intra-only (every frame is a keyframe),
# and ~6 dB higher PSNR than mp4v at a fraction of FFV1's size and write time.
_WORK_FILENAME = "work.avi"
_WORK_FOURCC = "MJPG"

# Mask codecs by extension (greyscale, isColor=False; all verified in Blender 5.3).
# OpenCV 4.14 cannot mux FFV1 into MP4 and falls back from MJPG to mp4v there;
# vp09 preserves soft alpha edges better than mp4v in MP4, while FFV1 is lossless in MKV/AVI.
_MASK_CODECS: dict[str, str] = {
    ".mp4": "vp09",
    ".mkv": "FFV1",
    ".avi": "FFV1",
}

_STANDARD_RATES = (24.0, 25.0, 30.0, 48.0, 50.0, 60.0, 90.0, 120.0, 240.0)
_NTSC_RATES = (24000.0 / 1001.0, 30000.0 / 1001.0, 60000.0 / 1001.0)
_ALL_STANDARD_RATES = _STANDARD_RATES + _NTSC_RATES


def _temp_path(target: Path) -> Path:
    """Return a unique temporary path in the same directory and with the same suffix.

    Keeping the suffix is required because OpenCV selects the container muxer
    from the file extension.
    """
    return target.parent / f".{target.stem}.{uuid.uuid4().hex[:8]}.tmp{target.suffix}"


def _open_capture(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        raise CameraFluxError(
            f"Cannot open video file: {path}. The file may not be a valid video or may use an unsupported codec."
        )
    # OpenCV 4.14 with CAP_FFMPEG rotates frames upright automatically and reports
    # upright width/height when CAP_PROP_ORIENTATION_AUTO is 1. Set it explicitly
    # so frames are always upright without rotating a second time.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def _cluster_mean_interval(positive_diffs: np.ndarray) -> float:
    """Average inter-frame intervals near the median to remove 1 ms rounding and VFR dips."""
    med = float(np.median(positive_diffs))
    # 1.5 ms covers ±1 ms quantization at high rates (120/240 fps) while still
    # rejecting 2x dropped-frame gaps; 15% covers lower-rate jitter.
    tol = max(0.15 * med, 0.0015)
    inliers = positive_diffs[np.abs(positive_diffs - med) <= tol]
    return float(np.mean(inliers)) if inliers.size else med


def _scan_timestamps(cap: cv2.VideoCapture, container_fps: float, source: Path) -> tuple[np.ndarray, float]:
    """Scan all source frames via grab() and return (timestamps_sec, tail_dt_sec)."""
    raw_ms: list[float] = []
    while cap.grab():
        raw_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))

    if not raw_ms:
        raise CameraFluxError(
            f"Video file contains no readable frames: {source}. Check that the file is not empty or damaged."
        )

    raw_arr = np.asarray(raw_ms, dtype=np.float64)
    ts = (raw_arr - raw_arr[0]) * 1e-3

    has_valid_fps = math.isfinite(container_fps) and container_fps > 0.0
    if len(ts) == 1:
        if not has_valid_fps:
            raise CameraFluxError(
                f"Video has only one frame and no valid frame rate: {source}. Pass `fps` explicitly."
            )
        return ts, 1.0 / container_fps

    # Exclude trailing 0 ms timestamps emitted by OpenCV for flushed B-frames in AVI/MPG.
    tail_end = len(raw_arr)
    while tail_end > 1 and raw_arr[tail_end - 1] <= 0.0:
        tail_end -= 1

    valid_ts = ts[:tail_end]
    diffs = np.diff(valid_ts)
    positive_diffs = diffs[diffs > 0.0]
    if positive_diffs.size == 0 or not np.isfinite(raw_arr).all():
        # Container reported unusable timestamps (e.g. all zeros). Fall back to CFR.
        if not has_valid_fps:
            raise CameraFluxError(
                f"Video has neither usable frame timestamps nor a valid frame rate: {source}. Pass `fps` explicitly."
            )
        ts = np.arange(len(ts), dtype=np.float64) / container_fps
        return ts, 1.0 / container_fps

    if np.any(diffs < 0.0):
        # Guard against rare interior out-of-order timestamp glitches.
        ts[:tail_end] = np.maximum.accumulate(valid_ts)
        diffs = np.diff(ts[:tail_end])
        positive_diffs = diffs[diffs > 0.0]

    dt_tail = _cluster_mean_interval(positive_diffs)
    for i in range(tail_end, len(ts)):
        ts[i] = ts[i - 1] + dt_tail

    return ts, dt_tail


def _infer_nominal_fps(ts: np.ndarray, container_fps: float) -> float:
    """Infer the nominal frame rate from frame timestamps, resisting VFR dips and 1 ms rounding."""
    has_valid_container = math.isfinite(container_fps) and container_fps > 0.0
    diffs = np.diff(ts)
    positive_diffs = diffs[diffs > 0.0]
    if positive_diffs.size == 0:
        if has_valid_container:
            return float(container_fps)
        raise CameraFluxError("Cannot determine the video frame rate. Pass `fps` explicitly.")

    fps_est = 1.0 / _cluster_mean_interval(positive_diffs)

    # Trust a standard container rate only when it agrees closely enough (< 0.04%,
    # less than half the 0.1% NTSC gap) that it cannot pull 30.0 to 29.97 or vice versa.
    if has_valid_container and abs(container_fps - fps_est) / fps_est <= 0.0004:
        for rate in _ALL_STANDARD_RATES:
            if abs(container_fps - rate) / rate <= 0.0005:
                return float(container_fps)

    # Snap the clustered rate to the nearest standard CFR or NTSC rate if within 3%.
    nearest = min(_ALL_STANDARD_RATES, key=lambda r: abs(fps_est - r) / r)
    if abs(fps_est - nearest) / nearest <= 0.03:
        return nearest

    return fps_est


def _scaled_even_size(src_w: int, src_h: int, max_side: int) -> tuple[int, int]:
    """Scale (src_w, src_h) down so the longer side is <= max_side and both sides are even."""
    scale = min(1.0, max_side / max(src_w, src_h))
    if scale == 1.0:
        return max(2, src_w & ~1), max(2, src_h & ~1)
    cap_even = max(2, max_side & ~1)
    w = min(cap_even, max(2, round((src_w * scale) / 2.0) * 2))
    h = min(cap_even, max(2, round((src_h * scale) / 2.0) * 2))
    return w, h


def _nearest_source_indices(ts: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    """Pick the nearest source frame index for each monotonically increasing target time."""
    right = np.searchsorted(ts, target_times, side="left")
    right_clamped = np.clip(right, 0, len(ts) - 1)
    left_clamped = np.clip(right - 1, 0, len(ts) - 1)
    # Small epsilon keeps exact half-step ties on the earlier frame despite float rounding.
    choose_left = (target_times - ts[left_clamped]) <= (ts[right_clamped] - target_times) + 1e-9
    return np.where(choose_left, left_clamped, right_clamped)


def _count_video_frames(path: Path) -> int:
    """Return the frame count stored in a video file, falling back to grab() if needed."""
    cap = _open_capture(path)
    try:
        prop = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if math.isfinite(prop) and prop > 0:
            return int(round(prop))
        count = 0
        while cap.grab():
            count += 1
        return count
    finally:
        cap.release()


def prepare_video(
    source: Path,
    work_dir: Path,
    *,
    fps: float | None = None,
    max_side: int = 1920,
    start: float = 0.0,
    duration: float | None = None,
) -> Clip:
    """Resample ``source`` onto a constant-rate upright working video in ``work_dir``.

    Nominal frame rate (when ``fps`` is ``None``):
        Container average frame rates on variable-frame-rate (VFR) phone videos
        are skewed downward by occasional dropped frames or long exposures.
        This function scans every frame timestamp via ``CAP_PROP_POS_MSEC``,
        averages the positive inter-frame intervals clustered around the median
        (ignoring both VFR drop gaps and 1 ms MKV/WebM rounding jitter), and
        converts that mean interval to frames per second. A standard container
        rate is kept only when it agrees within 0.04% (less than half the 0.1%
        NTSC gap); otherwise the estimated rate snaps to the nearest standard
        CFR or NTSC rate (23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 90,
        120, 240) when within 3%, or is kept as measured.

    Rotation metadata:
        OpenCV 4.14 with ``CAP_FFMPEG`` and ``CAP_PROP_ORIENTATION_AUTO=1``
        automatically rotates frames upright and reports upright dimensions, so
        no manual rotation is applied.

    Args:
        source: Input video file path.
        work_dir: Directory where the working copy (``work.avi``, MJPG) is written.
        fps: Optional target constant frame rate. ``None`` keeps the source's nominal rate.
        max_side: Maximum length of the longer frame side in pixels (must be >= 2).
        start: Start offset in seconds within the video (must be >= 0).
        duration: Optional window length in seconds (must be > 0 and fit inside the video).

    Returns:
        A ``Clip`` describing the written working file and the upright source size.
    """
    source = Path(source)
    work_dir = Path(work_dir)

    if max_side < 2:
        raise CameraFluxError(f"max_side must be at least 2, got {max_side}.")
    if fps is not None and (not math.isfinite(fps) or fps <= 0.0):
        raise CameraFluxError(f"fps must be a positive finite number, got {fps}.")
    if not math.isfinite(start) or start < 0.0:
        raise CameraFluxError(f"start must be a non-negative finite number of seconds, got {start}.")
    if duration is not None and (not math.isfinite(duration) or duration <= 0.0):
        raise CameraFluxError(f"duration must be a positive finite number of seconds, got {duration}.")

    if not source.exists():
        raise CameraFluxError(f"Video file not found: {source}. Check the path and try again.")
    if not source.is_file():
        raise CameraFluxError(f"Input path is not a file: {source}. Pass the path to a video file.")

    # Pass 1: inspect metadata and record all frame timestamps without full pixel decoding.
    cap = _open_capture(source)
    try:
        container_fps = float(cap.get(cv2.CAP_PROP_FPS))
        ts, dt_tail = _scan_timestamps(cap, container_fps, source)
    finally:
        cap.release()

    target_fps = float(fps) if fps is not None else _infer_nominal_fps(ts, container_fps)
    total_duration = float(ts[-1]) + dt_tail

    if start >= total_duration - 1e-6:
        raise CameraFluxError(
            f"Start time ({start:.3f} s) is at or past the end of the video ({total_duration:.3f} s): {source}."
        )
    if duration is not None and start + duration > total_duration + 1e-3:
        raise CameraFluxError(
            f"Requested window ({start:.3f} s + {duration:.3f} s = {start + duration:.3f} s) "
            f"exceeds video duration ({total_duration:.3f} s): {source}."
        )

    end_time = min(total_duration, start + duration) if duration is not None else total_duration
    # Allow 1 ms of timestamp rounding (MKV/WebM timebase) when running to the end of the clip.
    reaches_end = duration is None or start + duration >= total_duration - 1e-3
    tol_frames = max(1e-6, 0.001 * target_fps) if reaches_end else 1e-6
    frame_count = int(math.floor((end_time - start) * target_fps + tol_frames))
    if frame_count <= 0:
        raise CameraFluxError(
            f"Requested window ({end_time - start:.4f} s) is too short for any frame at {target_fps:.3f} fps."
        )

    target_times = start + np.arange(frame_count, dtype=np.float64) / target_fps
    source_indices = _nearest_source_indices(ts, target_times)

    try:
        work_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CameraFluxError(f"Cannot create working directory {work_dir}: {exc}.") from exc

    work_path = work_dir / _WORK_FILENAME
    tmp_path = _temp_path(work_path)

    # Pass 2: decode sequentially, keeping only one frame in memory at a time.
    writer: cv2.VideoWriter | None = None
    cap = _open_capture(source)
    try:
        src_idx = -1
        current_src_frame: np.ndarray | None = None
        current_out_frame: np.ndarray | None = None
        source_width = 0
        source_height = 0
        out_width = 0
        out_height = 0

        for out_i, want_src in enumerate(source_indices):
            want = int(want_src)
            if want != src_idx:
                while src_idx < want - 1:
                    if not cap.grab():
                        raise CameraFluxError(
                            f"Video ended unexpectedly while reading frame {src_idx + 1}: {source}. "
                            "The file may be damaged."
                        )
                    src_idx += 1

                ok, frame = cap.read()
                if not ok or frame is None:
                    raise CameraFluxError(
                        f"Video ended unexpectedly while decoding frame {want}: {source}. "
                        "The file may be damaged."
                    )
                src_idx = want
                current_src_frame = frame

                if out_i == 0:
                    source_height, source_width = frame.shape[:2]
                    out_width, out_height = _scaled_even_size(source_width, source_height, max_side)
                    writer = cv2.VideoWriter(
                        str(tmp_path),
                        cv2.VideoWriter_fourcc(*_WORK_FOURCC),
                        target_fps,
                        (out_width, out_height),
                        isColor=True,
                    )
                    if not writer.isOpened():
                        raise CameraFluxError(
                            f"Cannot open working video writer at {work_path}. "
                            "Check disk space, permissions, and the output path."
                        )
                elif frame.shape[:2] != (source_height, source_width):
                    raise CameraFluxError(
                        f"Frame {want} changed resolution from {source_width}x{source_height} "
                        f"to {frame.shape[1]}x{frame.shape[0]}: {source}."
                    )

                if (out_width, out_height) != (source_width, source_height):
                    interp = cv2.INTER_AREA if (out_width < source_width or out_height < source_height) else cv2.INTER_LINEAR
                    current_out_frame = cv2.resize(current_src_frame, (out_width, out_height), interpolation=interp)
                else:
                    current_out_frame = current_src_frame

            assert writer is not None and current_out_frame is not None
            writer.write(current_out_frame)
    except BaseException:
        if writer is not None:
            writer.release()
            writer = None
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise CameraFluxError(
            f"Failed to write working video to {work_path}. Check free disk space and permissions."
        )

    written_count = _count_video_frames(tmp_path)
    if written_count != frame_count:
        tmp_path.unlink(missing_ok=True)
        raise CameraFluxError(
            f"Working video at {work_path} has {written_count} frames, expected {frame_count}. "
            "Check free disk space and permissions."
        )

    try:
        os.replace(tmp_path, work_path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise CameraFluxError(f"Cannot save working video to {work_path}: {exc}.") from exc

    return Clip(
        path=work_path,
        width=out_width,
        height=out_height,
        fps=target_fps,
        frame_count=frame_count,
        source_path=source,
        source_width=source_width,
        source_height=source_height,
    )


def iter_frames(clip: Clip) -> Iterator[np.ndarray]:
    """Yield exactly ``clip.frame_count`` RGB uint8 frames from ``clip.path``.

    Frames are read one at a time so memory stays flat. Closing the generator
    early releases the underlying OpenCV capture immediately.
    """
    path = Path(clip.path)
    if not path.exists() or not path.is_file():
        raise CameraFluxError(
            f"Working video file not found: {path}. Run prepare_video again."
        )

    cap = _open_capture(path)
    try:
        for i in range(clip.frame_count):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise CameraFluxError(
                    f"Working video ended early after {i} of {clip.frame_count} frames: {path}. "
                    "The file may be damaged."
                )
            if frame.shape != (clip.height, clip.width, 3):
                raise CameraFluxError(
                    f"Frame {i} has shape {frame.shape}, expected ({clip.height}, {clip.width}, 3): {path}."
                )
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


class MaskWriter:
    """Context manager writing float32 ``[0, 1]`` alpha frames to a greyscale mask video.

    Alpha frames arrive at clip resolution ``(clip.height, clip.width)``, are
    scaled in float32 to ``(clip.source_height, clip.source_width)``, rounded to
    nearest ``uint8``, and written via OpenCV (``vp09`` for ``.mp4``, lossless
    ``FFV1`` for ``.mkv``/``.avi``). Note that OpenCV's YUV420P writers truncate
    odd output dimensions down by 1 pixel.

    Output is written to a temporary file next to ``path`` and moved into place
    only after the context exits cleanly with ``clip.frame_count`` verified
    frames, so exceptions or empty runs never leave a partial file at ``path``.
    """

    def __init__(self, path: Path, clip: Clip) -> None:
        self._path = Path(path)
        self._clip = clip
        self._tmp_path: Path | None = None
        self._writer: cv2.VideoWriter | None = None
        self._count = 0

    def __enter__(self) -> MaskWriter:
        ext = self._path.suffix.lower()
        fourcc = _MASK_CODECS.get(ext)
        if fourcc is None:
            supported = ", ".join(sorted(_MASK_CODECS))
            raise CameraFluxError(
                f"Unsupported mask video extension '{self._path.suffix}' for {self._path}. "
                f"Use one of: {supported}."
            )

        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CameraFluxError(
                f"Cannot create output directory {self._path.parent}: {exc}."
            ) from exc

        tmp_path = _temp_path(self._path)
        writer = cv2.VideoWriter(
            str(tmp_path),
            cv2.VideoWriter_fourcc(*fourcc),
            self._clip.fps,
            (self._clip.source_width, self._clip.source_height),
            isColor=False,
        )
        if not writer.isOpened():
            writer.release()
            tmp_path.unlink(missing_ok=True)
            raise CameraFluxError(
                f"Cannot open mask video writer at {self._path} using codec {fourcc}. "
                "Check disk space, permissions, and the output path."
            )

        self._tmp_path = tmp_path
        self._writer = writer
        self._count = 0
        return self

    def write(self, alpha: np.ndarray) -> None:
        """Validate, scale to source size, round, and write one alpha frame."""
        if self._writer is None:
            raise CameraFluxError("MaskWriter is not open. Use it inside a 'with' statement.")
        if not isinstance(alpha, np.ndarray):
            raise ValueError(f"alpha must be a numpy ndarray, got {type(alpha).__name__}")
        if alpha.dtype != np.float32:
            raise ValueError(f"alpha must have dtype float32, got {alpha.dtype}")
        expected_shape = (self._clip.height, self._clip.width)
        if alpha.shape != expected_shape:
            raise ValueError(f"alpha has shape {alpha.shape}, expected {expected_shape}")
        if not np.isfinite(alpha).all():
            raise ValueError("alpha contains NaN or infinity")
        if float(alpha.min()) < 0.0 or float(alpha.max()) > 1.0:
            raise ValueError("alpha values must be in [0, 1]")
        if self._count >= self._clip.frame_count:
            raise ValueError(
                f"Cannot write more than clip.frame_count ({self._clip.frame_count}) frames"
            )

        if (self._clip.height, self._clip.width) != (self._clip.source_height, self._clip.source_width):
            scaled = cv2.resize(
                alpha,
                (self._clip.source_width, self._clip.source_height),
                interpolation=cv2.INTER_LINEAR,
            )
            np.clip(scaled, 0.0, 1.0, out=scaled)
        else:
            scaled = alpha

        frame_u8 = np.rint(scaled * np.float32(255.0)).astype(np.uint8)
        self._writer.write(frame_u8)
        self._count += 1

    def __exit__(self, exc_type, exc, tb) -> None:
        writer = self._writer
        tmp_path = self._tmp_path
        self._writer = None
        self._tmp_path = None

        if writer is not None:
            writer.release()

        if tmp_path is None:
            return

        if exc_type is not None:
            tmp_path.unlink(missing_ok=True)
            return

        if self._count == 0:
            tmp_path.unlink(missing_ok=True)
            raise CameraFluxError(
                f"No frames were written to mask video {self._path}."
            )
        if self._count != self._clip.frame_count:
            tmp_path.unlink(missing_ok=True)
            raise CameraFluxError(
                f"Mask video {self._path} received {self._count} frames, expected {self._clip.frame_count}."
            )
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            raise CameraFluxError(
                f"Failed to write mask video to {self._path}. Check free disk space and permissions."
            )

        written_count = _count_video_frames(tmp_path)
        if written_count != self._count:
            tmp_path.unlink(missing_ok=True)
            raise CameraFluxError(
                f"Mask video {self._path} has {written_count} frames on disk, expected {self._count}."
            )

        try:
            os.replace(tmp_path, self._path)
        except OSError as exc_os:
            # Keep the verified temporary file so minutes of matting work are not lost.
            raise CameraFluxError(
                f"Cannot move finished mask video to {self._path}: {exc_os}. "
                f"Close any program using {self._path} and move {tmp_path} into place manually."
            ) from exc_os

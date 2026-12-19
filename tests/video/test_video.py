"""Tests for camera_flux.video using synthetic clips generated on the fly."""

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from camera_flux.types import CameraFluxError, Clip
from camera_flux.video import MaskWriter, iter_frames, prepare_video


def _make_encoded_frame(index: int, width: int, height: int) -> np.ndarray:
    """Build a BGR frame with ``index`` encoded in 8 top-bar blocks plus a moving square."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Dark blue background so RGB vs BGR channel order is also verifiable.
    frame[:, :] = (60, 20, 10)  # BGR -> RGB (10, 20, 60)

    bar_h = max(12, height // 5)
    block_w = width / 8.0
    for bit in range(8):
        x0 = int(round(bit * block_w))
        x1 = int(round((bit + 1) * block_w))
        val = 255 if (index >> bit) & 1 else 0
        frame[:bar_h, x0:x1] = (val, val, val)

    # Moving red square (BGR: 0, 0, 255)
    sq = max(8, min(width, height) // 8)
    cx = int((index * 7) % max(1, width - sq))
    cy = bar_h + int((index * 5) % max(1, height - bar_h - sq))
    frame[cy : cy + sq, cx : cx + sq] = (0, 0, 255)
    return frame


def _decode_frame_index(rgb: np.ndarray) -> int:
    """Decode the 8-bit frame index from the top bar of an RGB frame."""
    h, w = rgb.shape[:2]
    bar_h = max(12, h // 5)
    block_w = w / 8.0
    idx = 0
    for bit in range(8):
        x0 = int(round(bit * block_w)) + 2
        x1 = int(round((bit + 1) * block_w)) - 2
        patch = rgb[2 : max(3, bar_h - 2), x0:max(x0 + 1, x1)]
        if float(patch.mean()) > 127.0:
            idx |= 1 << bit
    return idx


def _write_synthetic_video(
    path: Path,
    frame_count: int,
    fps: float,
    width: int = 160,
    height: int = 96,
    fourcc: str = "FFV1",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
    assert writer.isOpened(), f"Failed to open writer for {path}"
    try:
        for i in range(frame_count):
            writer.write(_make_encoded_frame(i, width, height))
    finally:
        writer.release()


def _patch_mp4_rotation(src: Path, dst: Path, angle_deg: int) -> None:
    """Patch the tkhd 3x3 display matrix in a single-track MP4 to set rotation metadata."""
    data = bytearray(src.read_bytes())
    idx = data.find(b"tkhd")
    assert idx != -1
    version = data[idx + 4]
    mat_off = idx + 8 + (36 if version == 0 else 48)
    one = 1 << 16
    w_one = 1 << 30
    matrices = {
        0: (one, 0, 0, 0, one, 0, 0, 0, w_one),
        90: (0, one, 0, -one, 0, 0, 0, 0, w_one),
        180: (-one, 0, 0, 0, -one, 0, 0, 0, w_one),
        270: (0, -one, 0, one, 0, 0, 0, 0, w_one),
    }
    struct.pack_into(">9i", data, mat_off, *matrices[angle_deg])
    dst.write_bytes(data)


def _patch_mp4_vfr_stts(src: Path, dst: Path, sample_deltas_ms: list[int]) -> None:
    """Rewrite an MP4's stts table (and track/movie durations) with explicit per-frame ms deltas.

    Only works on the simple single-track MP4 produced by OpenCV ``mp4v`` where
    the original ``stts`` has a single entry.
    """
    data = bytearray(src.read_bytes())

    # OpenCV mp4v uses timescale=1000..15360; inspect mdhd timescale to scale ms deltas.
    mdhd_idx = data.find(b"mdhd")
    assert mdhd_idx != -1
    mdhd_ver = data[mdhd_idx + 4]
    ts_off = mdhd_idx + 8 + (8 if mdhd_ver == 0 else 16)
    timescale = struct.unpack_from(">I", data, ts_off)[0]
    new_deltas = [max(1, int(round(ms * timescale / 1000.0))) for ms in sample_deltas_ms]
    new_media_dur = sum(new_deltas)

    # Locate stts box inside stbl -> minf -> mdia -> trak -> moov.
    stts_idx = data.find(b"stts")
    assert stts_idx != -1
    old_stts_size = struct.unpack_from(">I", data, stts_idx - 4)[0]
    new_stts_body = struct.pack(">II", 0, len(new_deltas))
    for d in new_deltas:
        new_stts_body += struct.pack(">II", 1, d)
    new_stts_size = 8 + len(new_stts_body)
    new_stts_box = struct.pack(">I4s", new_stts_size, b"stts") + new_stts_body
    size_delta = new_stts_size - old_stts_size

    # Update parent box sizes before replacing stts (mvhd/tkhd/mdhd durations too).
    mvhd_idx = data.find(b"mvhd")
    mvhd_ver = data[mvhd_idx + 4]
    mvhd_ts_off = mvhd_idx + 8 + (8 if mvhd_ver == 0 else 16)
    mvhd_ts = struct.unpack_from(">I", data, mvhd_ts_off)[0]
    new_movie_dur = int(round(sum(sample_deltas_ms) * mvhd_ts / 1000.0))

    if mvhd_ver == 0:
        struct.pack_into(">I", data, mvhd_ts_off + 4, new_movie_dur)
    else:
        struct.pack_into(">Q", data, mvhd_ts_off + 4, new_movie_dur)

    tkhd_idx = data.find(b"tkhd")
    tkhd_ver = data[tkhd_idx + 4]
    tkhd_dur_off = tkhd_idx + 8 + (16 if tkhd_ver == 0 else 24)
    if tkhd_ver == 0:
        struct.pack_into(">I", data, tkhd_dur_off, new_movie_dur)
    else:
        struct.pack_into(">Q", data, tkhd_dur_off, new_movie_dur)

    if mdhd_ver == 0:
        struct.pack_into(">I", data, ts_off + 4, new_media_dur)
    else:
        struct.pack_into(">Q", data, ts_off + 4, new_media_dur)

    elst_idx = data.find(b"elst")
    if elst_idx != -1:
        elst_ver = data[elst_idx + 4]
        if elst_ver == 0:
            struct.pack_into(">I", data, elst_idx + 12, new_movie_dur)
        else:
            struct.pack_into(">Q", data, elst_idx + 12, new_movie_dur)

    for box_tag in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
        pos = data.find(box_tag)
        assert pos != -1 and pos < stts_idx
        old_sz = struct.unpack_from(">I", data, pos - 4)[0]
        struct.pack_into(">I", data, pos - 4, old_sz + size_delta)

    # Adjust stco chunk offsets because moov precedes mdat in OpenCV's mp4v output.
    stco_idx = data.find(b"stco")
    mdat_idx = data.find(b"mdat")
    assert stco_idx != -1 and mdat_idx != -1
    if mdat_idx > stts_idx:
        n_chunks = struct.unpack_from(">I", data, stco_idx + 8)[0]
        for i in range(n_chunks):
            off = stco_idx + 12 + 4 * i
            struct.pack_into(">I", data, off, struct.unpack_from(">I", data, off)[0] + size_delta)

    out = bytes(data[: stts_idx - 4]) + new_stts_box + bytes(data[stts_idx - 4 + old_stts_size :])
    dst.write_bytes(out)


def test_prepare_and_iter_roundtrip_content_and_rgb(tmp_path: Path) -> None:
    src = tmp_path / "src.mkv"
    _write_synthetic_video(src, frame_count=25, fps=25.0, width=160, height=96)

    clip = prepare_video(src, tmp_path / "work")
    assert clip.path.exists()
    assert clip.fps == pytest.approx(25.0)
    assert clip.frame_count == 25
    assert (clip.width, clip.height) == (160, 96)
    assert (clip.source_width, clip.source_height) == (160, 96)
    assert clip.source_path == src

    frames = list(iter_frames(clip))
    assert len(frames) == 25
    for expected_idx, rgb in enumerate(frames):
        assert rgb.dtype == np.uint8
        assert rgb.shape == (96, 160, 3)
        assert _decode_frame_index(rgb) == expected_idx
        # Background BGR (60, 20, 10) must arrive as RGB (10, 20, 60).
        bg = rgb[-5:, -5:].mean(axis=(0, 1))
        assert bg[2] > bg[1] > bg[0]


@pytest.mark.parametrize("native_fps", [25.0, 60.0])
def test_keeps_source_nominal_fps(tmp_path: Path, native_fps: float) -> None:
    src = tmp_path / f"cfr_{int(native_fps)}.mp4"
    _write_synthetic_video(src, frame_count=30, fps=native_fps, width=128, height=96, fourcc="mp4v")

    clip = prepare_video(src, tmp_path / "work")
    assert clip.fps == pytest.approx(native_fps)
    assert clip.frame_count == 30


def test_framerate_change_downsample_and_upsample(tmp_path: Path) -> None:
    src60 = tmp_path / "src60.mkv"
    _write_synthetic_video(src60, frame_count=60, fps=60.0, width=160, height=96)

    down = prepare_video(src60, tmp_path / "down", fps=30.0)
    assert down.fps == pytest.approx(30.0)
    assert down.frame_count == 30
    down_ids = [_decode_frame_index(f) for f in iter_frames(down)]
    assert down_ids == list(range(0, 60, 2))

    src25 = tmp_path / "src25.mkv"
    _write_synthetic_video(src25, frame_count=10, fps=25.0, width=160, height=96)

    up = prepare_video(src25, tmp_path / "up", fps=50.0)
    assert up.fps == pytest.approx(50.0)
    assert up.frame_count == 20
    up_ids = [_decode_frame_index(f) for f in iter_frames(up)]
    # Target times 0, 20, 40, 60, ... ms against source 0, 40, 80, ... ms (ties go earlier).
    assert up_ids == [i // 2 for i in range(20)]


def test_vfr_recovers_nominal_fps_and_resamples_by_timestamp(tmp_path: Path) -> None:
    raw = tmp_path / "raw30.mp4"
    _write_synthetic_video(raw, frame_count=20, fps=30.0, width=160, height=96, fourcc="mp4v")

    # 15 normal ~33 ms frames + 5 big ~120 ms drops -> average fps is ~18.2, median is 30 fps.
    deltas_ms = [33] * 8 + [120, 120, 120, 120, 120] + [33] * 7
    vfr = tmp_path / "vfr.mp4"
    _patch_mp4_vfr_stts(raw, vfr, deltas_ms)

    clip = prepare_video(vfr, tmp_path / "work")
    assert clip.fps == pytest.approx(30.0)

    ids = [_decode_frame_index(f) for f in iter_frames(clip)]
    # Verify every resampled frame index matches the nearest timestamp in deltas_ms.
    ts_sec = np.cumsum([0.0] + deltas_ms[:-1]) / 1000.0
    target_times = np.arange(clip.frame_count, dtype=np.float64) / 30.0
    expected = [int(np.argmin(np.abs(ts_sec - t))) for t in target_times]
    assert ids == expected
    # During the 5x120 ms stretch, frames must repeat to keep timeline timing intact.
    assert len(ids) > 20
    assert any(ids[i] == ids[i + 1] for i in range(len(ids) - 1))


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_rotation_metadata_applied_once(tmp_path: Path, angle: int) -> None:
    base = tmp_path / "base.mp4"
    w, h = 160, 96
    writer = cv2.VideoWriter(str(base), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
    # Quadrants in BGR: TL red, TR green, BL blue, BR white.
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[: h // 2, : w // 2] = (0, 0, 255)
    img[: h // 2, w // 2 :] = (0, 255, 0)
    img[h // 2 :, : w // 2] = (255, 0, 0)
    img[h // 2 :, w // 2 :] = (255, 255, 255)
    for _ in range(4):
        writer.write(img)
    writer.release()

    rotated = tmp_path / f"rot_{angle}.mp4"
    _patch_mp4_rotation(base, rotated, angle)

    clip = prepare_video(rotated, tmp_path / f"work_{angle}")
    expected_size = (h, w) if angle in (90, 270) else (w, h)
    assert (clip.source_width, clip.source_height) == expected_size
    assert (clip.width, clip.height) == expected_size

    rgb = next(iter_frames(clip))
    assert (rgb.shape[1], rgb.shape[0]) == expected_size

    def label(px: np.ndarray) -> str:
        r, g, b = px
        if r > 150 and g < 80 and b < 80:
            return "R"
        if g > 150 and r < 80 and b < 80:
            return "G"
        if b > 150 and r < 80 and g < 80:
            return "B"
        return "W"

    eh, ew = rgb.shape[:2]
    corners = (
        label(rgb[8, 8]),
        label(rgb[8, ew - 9]),
        label(rgb[eh - 9, 8]),
        label(rgb[eh - 9, ew - 9]),
    )
    expected_corners = {
        0: ("R", "G", "B", "W"),
        90: ("B", "R", "W", "G"),
        180: ("W", "B", "G", "R"),
        270: ("G", "W", "R", "B"),
    }
    assert corners == expected_corners[angle]


def test_odd_size_and_max_side(tmp_path: Path) -> None:
    # MJPG/FFV1 in OpenCV VideoWriter truncates odd dimensions down by 1 pixel on write,
    # so construct an odd-sized uncompressed AVI only if possible; otherwise test downscale
    # to an odd-computed intermediate size with max_side.
    src = tmp_path / "src_300x170.mkv"
    # Test max_side forcing an odd rounded value (300x170 with max_side=199 -> 198x112 even).
    _write_synthetic_video(src, frame_count=5, fps=25.0, width=300, height=170)

    clip = prepare_video(src, tmp_path / "work", max_side=199)
    assert clip.width % 2 == 0 and clip.height % 2 == 0
    assert max(clip.width, clip.height) <= 199
    assert (clip.source_width, clip.source_height) == (300, 170)
    frame = next(iter_frames(clip))
    assert frame.shape == (clip.height, clip.width, 3)


def test_odd_source_size_unit_scaling() -> None:
    from camera_flux.video import _scaled_even_size

    w, h = _scaled_even_size(101, 75, 1920)
    assert (w, h) == (100, 74)
    w2, h2 = _scaled_even_size(2160, 4096, 1920)
    assert (w2, h2) == (1012, 1920)
    w3, h3 = _scaled_even_size(1921, 1081, 1920)
    assert w3 % 2 == 0 and h3 % 2 == 0
    assert max(w3, h3) <= 1920


def test_start_and_duration_window(tmp_path: Path) -> None:
    src = tmp_path / "win.mkv"
    _write_synthetic_video(src, frame_count=30, fps=25.0, width=160, height=96)

    clip = prepare_video(src, tmp_path / "work", start=0.4, duration=0.4)
    assert clip.frame_count == 10
    ids = [_decode_frame_index(f) for f in iter_frames(clip)]
    assert ids == list(range(10, 20))


def test_non_ascii_turkish_path_with_spaces(tmp_path: Path) -> None:
    sub = tmp_path / "türkçe boşluk şğİ öüç"
    src = sub / "giriş video şğİ.mkv"
    work_dir = sub / "çalışma alanı şğİ"
    _write_synthetic_video(src, frame_count=8, fps=25.0, width=160, height=96)

    clip = prepare_video(src, work_dir)
    ids = [_decode_frame_index(f) for f in iter_frames(clip)]
    assert ids == list(range(8))

    mask_path = sub / "maske çıktı şğİ.mkv"
    with MaskWriter(mask_path, clip) as writer:
        for i in range(clip.frame_count):
            writer.write(np.full((clip.height, clip.width), i / 7.0, dtype=np.float32))
    assert mask_path.exists()
    cap = cv2.VideoCapture(str(mask_path), cv2.CAP_FFMPEG)
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame.shape == (clip.source_height, clip.source_width, 3)
    finally:
        cap.release()


def test_iter_frames_early_exit_releases_handle(tmp_path: Path) -> None:
    src = tmp_path / "early.mkv"
    _write_synthetic_video(src, frame_count=12, fps=25.0, width=160, height=96)
    clip = prepare_video(src, tmp_path / "work")

    gen = iter_frames(clip)
    first = next(gen)
    assert _decode_frame_index(first) == 0
    gen.close()

    # On Windows an open capture handle blocks unlinking.
    clip.path.unlink()
    assert not clip.path.exists()


def test_iter_frames_damaged_or_shorter_raises(tmp_path: Path) -> None:
    src = tmp_path / "short.mkv"
    _write_synthetic_video(src, frame_count=6, fps=25.0, width=160, height=96)
    clip = prepare_video(src, tmp_path / "work")

    longer_clip = Clip(
        path=clip.path,
        width=clip.width,
        height=clip.height,
        fps=clip.fps,
        frame_count=10,
        source_path=clip.source_path,
        source_width=clip.source_width,
        source_height=clip.source_height,
    )
    with pytest.raises(CameraFluxError, match="ended early"):
        list(iter_frames(longer_clip))


def test_prepare_video_error_cases(tmp_path: Path) -> None:
    with pytest.raises(CameraFluxError, match="not found"):
        prepare_video(tmp_path / "missing.mp4", tmp_path / "w")

    with pytest.raises(CameraFluxError, match="not a file"):
        prepare_video(tmp_path, tmp_path / "w")

    not_video = tmp_path / "fake.mp4"
    not_video.write_text("definitely not a video", encoding="utf-8")
    with pytest.raises(CameraFluxError, match="Cannot open video"):
        prepare_video(not_video, tmp_path / "w")

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    with pytest.raises(CameraFluxError, match="Cannot open video"):
        prepare_video(empty_file, tmp_path / "w")

    src = tmp_path / "valid.mkv"
    _write_synthetic_video(src, frame_count=10, fps=25.0, width=160, height=96)

    with pytest.raises(CameraFluxError, match="Start time"):
        prepare_video(src, tmp_path / "w", start=1.0)
    with pytest.raises(CameraFluxError, match="exceeds video duration"):
        prepare_video(src, tmp_path / "w", start=0.2, duration=1.0)
    with pytest.raises(CameraFluxError, match="start"):
        prepare_video(src, tmp_path / "w", start=-0.1)
    with pytest.raises(CameraFluxError, match="duration"):
        prepare_video(src, tmp_path / "w", duration=0.0)
    with pytest.raises(CameraFluxError, match="fps"):
        prepare_video(src, tmp_path / "w", fps=0.0)
    with pytest.raises(CameraFluxError, match="max_side"):
        prepare_video(src, tmp_path / "w", max_side=1)

    blocker = tmp_path / "blocker_file"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(CameraFluxError, match="Cannot create working directory"):
        prepare_video(src, blocker)


@pytest.mark.parametrize("suffix,max_tol", [(".mkv", 0), (".mp4", 2)])
def test_mask_writer_roundtrip_scaling_and_rounding(tmp_path: Path, suffix: str, max_tol: int) -> None:
    clip = Clip(
        path=tmp_path / "unused.avi",
        width=128,
        height=64,
        fps=25.0,
        frame_count=4,
        source_path=tmp_path / "src.mp4",
        source_width=256,
        source_height=128,
    )
    out = tmp_path / f"mask{suffix}"
    # Linear horizontal ramp 0..1 tests rounding and soft-edge survival.
    ramp = np.linspace(0.0, 1.0, 128, dtype=np.float32)[None, :].repeat(64, axis=0)
    expected_scaled = np.rint(
        np.clip(cv2.resize(ramp, (256, 128), interpolation=cv2.INTER_LINEAR), 0.0, 1.0) * 255.0
    ).astype(np.uint8)

    with MaskWriter(out, clip) as writer:
        for _ in range(4):
            writer.write(ramp)

    assert out.exists()
    cap = cv2.VideoCapture(str(out), cv2.CAP_FFMPEG)
    try:
        assert cap.isOpened()
        assert int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))) == 4
        for _ in range(4):
            ok, frame = cap.read()
            assert ok
            assert frame.shape == (128, 256, 3)
            g = frame[:, :, 0]
            diff = np.abs(g.astype(np.int16) - expected_scaled.astype(np.int16))
            assert int(diff.max()) <= max_tol
    finally:
        cap.release()


def test_mask_writer_exact_uint8_rounding(tmp_path: Path) -> None:
    clip = Clip(
        path=tmp_path / "unused.avi",
        width=256,
        height=16,
        fps=25.0,
        frame_count=1,
        source_path=tmp_path / "src.mp4",
        source_width=256,
        source_height=16,
    )
    out = tmp_path / "exact.mkv"
    row = (np.arange(256, dtype=np.float32) / np.float32(255.0))[None, :].repeat(16, axis=0)
    # Also nudge values slightly above k/255 by +0.49/255 to confirm nearest rounding (not truncation).
    nudged = np.clip(row + np.float32(0.4 / 255.0), 0.0, 1.0).astype(np.float32)
    expected = np.rint(nudged * np.float32(255.0)).astype(np.uint8)

    with MaskWriter(out, clip) as writer:
        writer.write(nudged)

    cap = cv2.VideoCapture(str(out), cv2.CAP_FFMPEG)
    try:
        ok, frame = cap.read()
        assert ok
        assert np.array_equal(frame[:, :, 0], expected)
    finally:
        cap.release()


def test_mask_writer_validation_and_atomic_cleanup(tmp_path: Path) -> None:
    clip = Clip(
        path=tmp_path / "unused.avi",
        width=64,
        height=48,
        fps=25.0,
        frame_count=2,
        source_path=tmp_path / "src.mp4",
        source_width=64,
        source_height=48,
    )
    good = np.full((48, 64), 0.5, dtype=np.float32)

    # Wrong shape / dtype / NaN / inf / out-of-range must raise and leave no file.
    bad_inputs = [
        np.zeros((40, 64), dtype=np.float32),
        np.zeros((48, 64), dtype=np.uint8),
        np.zeros((48, 64), dtype=np.float64),
        np.full((48, 64), np.nan, dtype=np.float32),
        np.full((48, 64), np.inf, dtype=np.float32),
        np.full((48, 64), -0.01, dtype=np.float32),
        np.full((48, 64), 1.01, dtype=np.float32),
    ]
    for i, bad in enumerate(bad_inputs):
        out = tmp_path / f"bad_{i}.mp4"
        with pytest.raises(ValueError):
            with MaskWriter(out, clip) as writer:
                writer.write(good)
                writer.write(bad)
        assert not out.exists()

    # Zero frames written.
    empty_out = tmp_path / "empty.mp4"
    with pytest.raises(CameraFluxError, match="No frames"):
        with MaskWriter(empty_out, clip):
            pass
    assert not empty_out.exists()

    # Too few frames written.
    short_out = tmp_path / "short.mp4"
    with pytest.raises(CameraFluxError, match="received 1 frames"):
        with MaskWriter(short_out, clip) as writer:
            writer.write(good)
    assert not short_out.exists()

    # Exception inside block leaves no file and no leftover tmp files.
    err_dir = tmp_path / "err_clean"
    err_out = err_dir / "mask.mp4"
    with pytest.raises(RuntimeError, match="boom"):
        with MaskWriter(err_out, clip) as writer:
            writer.write(good)
            raise RuntimeError("boom")
    assert not err_out.exists()
    assert list(err_dir.iterdir()) == []

    # Unsupported extension.
    with pytest.raises(CameraFluxError, match="Unsupported mask video extension"):
        with MaskWriter(tmp_path / "mask.mov", clip):
            pass

    # Parent path blocked by a regular file.
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(CameraFluxError, match="Cannot create output directory"):
        with MaskWriter(blocker / "mask.mp4", clip):
            pass


def test_mask_writer_keeps_temp_file_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import camera_flux.video as video_mod

    clip = Clip(
        path=tmp_path / "unused.avi",
        width=64,
        height=48,
        fps=25.0,
        frame_count=3,
        source_path=tmp_path / "src.mp4",
        source_width=64,
        source_height=48,
    )
    out = tmp_path / "mask.mkv"

    def fail_replace(src: Path, dst: Path) -> None:
        raise PermissionError("file in use")

    monkeypatch.setattr(video_mod.os, "replace", fail_replace)

    with pytest.raises(CameraFluxError, match="Close any program") as exc_info:
        with MaskWriter(out, clip) as writer:
            for _ in range(3):
                writer.write(np.full((48, 64), 0.5, dtype=np.float32))

    assert not out.exists()
    leftovers = list(tmp_path.glob("*.tmp.mkv"))
    assert len(leftovers) == 1
    assert str(leftovers[0]) in str(exc_info.value)
    cap = cv2.VideoCapture(str(leftovers[0]), cv2.CAP_FFMPEG)
    try:
        assert int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))) == 3
    finally:
        cap.release()


@pytest.mark.parametrize(
    "rate",
    [30000.0 / 1001.0, 30.0],
)
@pytest.mark.parametrize("frame_count", [31, 100, 662])
def test_mkv_keeps_all_frames_at_2997_and_30(tmp_path: Path, rate: float, frame_count: int) -> None:
    src = tmp_path / f"src_{rate:.2f}_{frame_count}.mkv"
    _write_synthetic_video(src, frame_count=frame_count, fps=rate, width=64, height=64)

    clip = prepare_video(src, tmp_path / "work")
    assert clip.fps == pytest.approx(rate, rel=1e-4)
    assert clip.frame_count == frame_count


@pytest.mark.parametrize("rate", [30000.0 / 1001.0, 30.0])
@pytest.mark.parametrize("frame_count", [31, 100])
def test_mkv_duration_ending_at_eof_keeps_last_frame(
    tmp_path: Path, rate: float, frame_count: int
) -> None:
    src = tmp_path / f"eof_{rate:.2f}_{frame_count}.mkv"
    _write_synthetic_video(src, frame_count=frame_count, fps=rate, width=64, height=64)

    full_clip = prepare_video(src, tmp_path / "full", duration=frame_count / rate)
    assert full_clip.frame_count == frame_count

    start_frame = 5
    tail_clip = prepare_video(
        src,
        tmp_path / "tail",
        start=start_frame / rate,
        duration=(frame_count - start_frame) / rate,
    )
    assert tail_clip.frame_count == frame_count - start_frame


@pytest.mark.parametrize(
    "rate",
    [24000.0 / 1001.0, 24.0, 25.0, 30000.0 / 1001.0, 30.0, 48.0, 50.0, 60000.0 / 1001.0, 60.0, 90.0, 120.0, 240.0],
)
def test_mkv_detects_standard_and_high_rates_from_ms_timestamps(tmp_path: Path, rate: float) -> None:
    from camera_flux.video import _infer_nominal_fps, _scan_timestamps

    src = tmp_path / f"rate_{rate:.3f}.mkv"
    _write_synthetic_video(src, frame_count=100, fps=rate, width=64, height=64)

    cap = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG)
    try:
        ts, _ = _scan_timestamps(cap, container_fps=1000.0, source=src)
    finally:
        cap.release()

    # Even when container_fps is misleading (1000.0 timebase), clustered intervals recover the rate.
    detected = _infer_nominal_fps(ts, container_fps=1000.0)
    assert detected == pytest.approx(rate, rel=1e-4)


@pytest.mark.parametrize(
    "rate,deltas_ms",
    [
        (24000.0 / 1001.0, [41.708333] * 12 + [125.125] * 4 + [41.708333] * 12),
        (30000.0 / 1001.0, [33.366667] * 12 + [100.1] * 4 + [33.366667] * 12),
        (60000.0 / 1001.0, [16.683333] * 12 + [50.05] * 4 + [16.683333] * 12),
        (30.0, [33.333333] * 12 + [100.0] * 4 + [33.333333] * 12),
    ],
)
def test_vfr_ntsc_and_30_do_not_cross_snap(tmp_path: Path, rate: float, deltas_ms: list[float]) -> None:
    raw = tmp_path / f"raw_{rate:.3f}.mp4"
    _write_synthetic_video(raw, frame_count=len(deltas_ms) + 1, fps=rate, width=96, height=64, fourcc="mp4v")

    vfr = tmp_path / f"vfr_{rate:.3f}.mp4"
    _patch_mp4_vfr_stts(raw, vfr, [int(round(d)) for d in deltas_ms])

    # Also test exact sub-ms VFR timestamps directly (since integer ms patching cannot express .367 ms).
    from camera_flux.video import _infer_nominal_fps

    ts = np.cumsum([0.0] + deltas_ms) * 1e-3
    avg_fps = len(deltas_ms) / float(ts[-1])
    assert _infer_nominal_fps(ts, container_fps=avg_fps) == pytest.approx(rate, rel=1e-4)

    # Confirm a 30.0 fps clip with 1 dropped frame (avg container fps ~29.97) stays 30.0.
    ts30_drop = np.cumsum([0.0] + [1000.0 / 30.0] * 997 + [2000.0 / 30.0]) * 1e-3
    avg_drop = (len(ts30_drop) - 1) / float(ts30_drop[-1])
    assert avg_drop == pytest.approx(30000.0 / 1001.0, rel=5e-4)
    assert _infer_nominal_fps(ts30_drop, container_fps=avg_drop) == pytest.approx(30.0, rel=1e-6)


@pytest.mark.parametrize(
    "raw_ms,expected_len",
    [
        ([0.0, 40.0, 80.0, 120.0, 160.0, 0.0], 6),
        ([0.0, 40.0, 80.0, 120.0, 160.0, 0.0, 0.0], 7),
        ([1000.0, 1040.0, 1080.0, 1120.0, 0.0, 0.0], 6),
    ],
)
def test_trailing_zero_bframe_timestamps_extrapolated(
    tmp_path: Path, raw_ms: list[float], expected_len: int
) -> None:
    from camera_flux.video import _scan_timestamps

    class FakeCapture:
        def __init__(self, times: list[float]) -> None:
            self._times = times
            self._idx = -1

        def grab(self) -> bool:
            self._idx += 1
            return self._idx < len(self._times)

        def get(self, prop: int) -> float:
            assert prop == cv2.CAP_PROP_POS_MSEC
            return self._times[self._idx]

    fake = FakeCapture(raw_ms)
    ts, dt_tail = _scan_timestamps(fake, container_fps=25.0, source=tmp_path / "bframe.avi")
    assert len(ts) == expected_len
    assert dt_tail == pytest.approx(0.04, abs=1e-6)
    expected_ts = np.arange(expected_len, dtype=np.float64) * 0.04
    assert np.allclose(ts, expected_ts, atol=1e-6)
    total_dur = float(ts[-1]) + dt_tail
    assert int(np.floor(total_dur * 25.0 + 0.001 * 25.0)) == expected_len

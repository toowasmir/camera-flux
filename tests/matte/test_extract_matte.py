"""Contract tests for extract_matte (no GPU/weights needed for default suite)."""

from pathlib import Path

import numpy as np
import pytest

from camera_flux.matte import extract_matte
from camera_flux.types import ActorTrack, CameraFluxError, Clip


def _make_clip(tmp_path: Path, frame_count: int = 6, height: int = 120, width: int = 160) -> Clip:
    return Clip(
        path=tmp_path / "working.mp4",
        width=width,
        height=height,
        fps=25.0,
        frame_count=frame_count,
        source_path=tmp_path / "source.mp4",
        source_width=width,
        source_height=height,
    )


def _make_fake_weights(tmp_path: Path, *, vitmatte: bool = False) -> Path:
    sam = tmp_path / "sam2.1-hiera-base-plus"
    sam.mkdir(parents=True)
    for name in (
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
    ):
        (sam / name).write_bytes(b"{}")
    if vitmatte:
        vm = tmp_path / "vitmatte-small"
        vm.mkdir(parents=True)
        for name in ("config.json", "model.safetensors", "preprocessor_config.json"):
            (vm / name).write_bytes(b"{}")
    return tmp_path


class _FakeTracker:
    def __init__(self, height: int, width: int):
        self.height = height
        self.width = width
        self.closed = False

    def step(self, frame_idx: int, rgb: np.ndarray, *, visible: bool, box: np.ndarray | None) -> np.ndarray:
        del rgb, box
        if not visible:
            return np.zeros((self.height, self.width), dtype=np.uint8)
        m = np.zeros((self.height, self.width), dtype=np.uint8)
        m[20:100, 40 + frame_idx * 2 : 110 + frame_idx * 2] = 1
        return m

    def close(self) -> None:
        self.closed = True


class _FakeRefiner:
    def __init__(self):
        self.closed = False

    def refine(self, rgb: np.ndarray, binary_mask: np.ndarray, trimap: np.ndarray, *, band_radius=None):
        del rgb, trimap, band_radius
        return binary_mask.astype(np.float32)

    def close(self) -> None:
        self.closed = True


def test_extract_matte_frame_count_and_range(tmp_path, monkeypatch):
    clip = _make_clip(tmp_path, frame_count=5)
    weights = _make_fake_weights(tmp_path)
    track = ActorTrack(
        boxes=np.tile(np.array([[40, 20, 110, 100]], dtype=np.float32), (5, 1)),
        visible=np.array([True, True, False, True, True]),
    )
    fake_tracker = _FakeTracker(clip.height, clip.width)
    fake_refiner = _FakeRefiner()

    monkeypatch.setattr("camera_flux.matte.Sam2Tracker.from_weights", lambda _w, **_kw: fake_tracker)
    monkeypatch.setattr("camera_flux.matte._create_refiner", lambda _r, _w: fake_refiner)
    monkeypatch.setattr(
        "camera_flux.matte._iter_clip_frames",
        lambda _c: (np.full((clip.height, clip.width, 3), 120, dtype=np.uint8) for _ in range(clip.frame_count)),
    )

    frames = list(extract_matte(clip, track, weights, refiner="guided"))
    assert len(frames) == clip.frame_count
    for f in frames:
        assert f.shape == (clip.height, clip.width)
        assert f.dtype == np.float32
        assert np.isfinite(f).all()
        assert f.min() >= 0.0 and f.max() <= 1.0
    assert not frames[2].any()
    assert frames[0].any() and frames[3].any()
    assert fake_tracker.closed
    assert fake_refiner.closed


def test_extract_matte_early_exit_frees_resources(tmp_path, monkeypatch):
    clip = _make_clip(tmp_path, frame_count=10)
    weights = _make_fake_weights(tmp_path)
    track = ActorTrack(
        boxes=np.tile(np.array([[40, 20, 110, 100]], dtype=np.float32), (10, 1)),
        visible=np.ones(10, dtype=bool),
    )
    fake_tracker = _FakeTracker(clip.height, clip.width)
    fake_refiner = _FakeRefiner()

    monkeypatch.setattr("camera_flux.matte.Sam2Tracker.from_weights", lambda _w, **_kw: fake_tracker)
    monkeypatch.setattr("camera_flux.matte._create_refiner", lambda _r, _w: fake_refiner)
    monkeypatch.setattr(
        "camera_flux.matte._iter_clip_frames",
        lambda _c: (np.full((clip.height, clip.width, 3), 100, dtype=np.uint8) for _ in range(clip.frame_count)),
    )

    gen = extract_matte(clip, track, weights)
    first = next(gen)
    assert first.shape == (clip.height, clip.width)
    gen.close()
    assert fake_tracker.closed
    assert fake_refiner.closed


def test_extract_matte_error_cases(tmp_path):
    clip = _make_clip(tmp_path, frame_count=4)
    weights = _make_fake_weights(tmp_path, vitmatte=False)
    ok_track = ActorTrack(
        boxes=np.tile(np.array([[10, 10, 80, 80]], dtype=np.float32), (4, 1)),
        visible=np.ones(4, dtype=bool),
    )

    # Missing SAM 2.1 weights
    with pytest.raises(CameraFluxError, match="SAM 2.1"):
        extract_matte(clip, ok_track, tmp_path / "empty_weights")

    # Missing optional ViTMatte weights
    with pytest.raises(CameraFluxError, match="ViTMatte-S"):
        extract_matte(clip, ok_track, weights, refiner="vitmatte")

    # Unknown refiner
    with pytest.raises(CameraFluxError, match="Unknown matte refiner"):
        extract_matte(clip, ok_track, weights, refiner="invalid")  # type: ignore[arg-type]

    # Length mismatch
    short_track = ActorTrack(
        boxes=np.tile(np.array([[10, 10, 80, 80]], dtype=np.float32), (3, 1)),
        visible=np.ones(3, dtype=bool),
    )
    with pytest.raises(CameraFluxError, match="does not match clip frame count"):
        extract_matte(clip, short_track, weights)

    # No visible frames
    invisible_track = ActorTrack(
        boxes=np.zeros((4, 4), dtype=np.float32),
        visible=np.zeros(4, dtype=bool),
    )
    with pytest.raises(CameraFluxError, match="no visible frames"):
        extract_matte(clip, invisible_track, weights)


def test_extract_matte_applies_flicker_smoothing(tmp_path, monkeypatch):
    """Verify extract_matte runs the flicker filter on unknown-band alpha values."""
    h, w, n = 120, 120, 6
    clip = _make_clip(tmp_path, frame_count=n, height=h, width=w)
    weights = _make_fake_weights(tmp_path)
    track = ActorTrack(
        boxes=np.tile(np.array([[30, 20, 90, 100]], dtype=np.float32), (n, 1)),
        visible=np.ones(n, dtype=bool),
    )

    static_mask = np.zeros((h, w), dtype=np.uint8)
    static_mask[20:100, 30:90] = 1
    static_rgb = np.full((h, w, 3), 128, dtype=np.uint8)

    class _StaticTracker:
        def step(self, _idx, _rgb, *, visible, box):
            del visible, box
            return static_mask.copy()

        def close(self):
            pass

    raw_outputs = []

    class _JitterRefiner:
        def __init__(self):
            self.idx = 0

        def refine(self, _rgb, _mask, trimap, *, band_radius=None):
            del band_radius
            out = (trimap == 255).astype(np.float32)
            unk = trimap == 128
            out[unk] = 0.8 if (self.idx % 2 == 0) else 0.2
            self.idx += 1
            raw_outputs.append(out.copy())
            return out

        def close(self):
            pass

    monkeypatch.setattr("camera_flux.matte.Sam2Tracker.from_weights", lambda _w, **_kw: _StaticTracker())
    monkeypatch.setattr("camera_flux.matte._create_refiner", lambda _r, _w: _JitterRefiner())
    monkeypatch.setattr("camera_flux.matte._iter_clip_frames", lambda _c: (static_rgb.copy() for _ in range(n)))

    smoothed = list(extract_matte(clip, track, weights))
    # Compare frame-to-frame difference on the unknown band (where raw alternates 0.8 <-> 0.2).
    raw_mad = float(np.mean([np.mean(np.abs(raw_outputs[t] - raw_outputs[t - 1])) for t in range(1, n)]))
    sm_mad = float(np.mean([np.mean(np.abs(smoothed[t] - smoothed[t - 1])) for t in range(1, n)]))
    assert sm_mad < raw_mad * 0.7


def _write_minimal_safetensors(path: Path, *, truncate_by: int = 0) -> None:
    import json
    import struct

    header = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
    payload = b"\x00" * 16
    raw = struct.pack("<Q", len(header)) + header + payload
    if truncate_by > 0:
        raw = raw[:-truncate_by]
    path.write_bytes(raw)


def _make_valid_vitmatte_dir(tmp_path: Path) -> Path:
    from transformers import VitMatteConfig, VitMatteImageProcessor

    vm_dir = tmp_path / "vitmatte-small"
    vm_dir.mkdir(parents=True)
    VitMatteConfig().save_pretrained(vm_dir)
    VitMatteImageProcessor().save_pretrained(vm_dir)
    _write_minimal_safetensors(vm_dir / "model.safetensors")
    return vm_dir


@pytest.mark.parametrize(
    "broken_file,payload",
    [
        ("model.safetensors", b""),
        ("model.safetensors", "truncated"),
        ("config.json", b"{broken"),
        ("preprocessor_config.json", b"{broken"),
    ],
)
def test_damaged_vitmatte_weights_name_exact_full_path(tmp_path, broken_file, payload):
    from camera_flux.matte.refiners import VITMATTE_REQUIRED_FILES, ViTMatteRefiner

    vm_dir = _make_valid_vitmatte_dir(tmp_path)
    target = vm_dir / broken_file
    if payload == "truncated":
        _write_minimal_safetensors(target, truncate_by=1)
    else:
        target.write_bytes(payload)

    with pytest.raises(CameraFluxError) as exc_info:
        ViTMatteRefiner(tmp_path)
    msg = str(exc_info.value)
    assert str(target) in msg
    assert f"Delete {target}" in msg
    for other in VITMATTE_REQUIRED_FILES:
        if other != broken_file:
            assert str(vm_dir / other) not in msg


@pytest.mark.parametrize(
    "kind",
    ["memory_error", "torch_oom", "cpu_alloc", "winerror_1455"],
)
def test_vitmatte_load_oom_becomes_memory_error_without_delete(tmp_path, monkeypatch, kind):
    import torch
    from transformers import VitMatteForImageMatting

    from camera_flux.matte.refiners import ViTMatteRefiner

    _make_valid_vitmatte_dir(tmp_path)
    exc_map = {
        "memory_error": MemoryError("out of host RAM"),
        "torch_oom": torch.OutOfMemoryError("CUDA out of memory"),
        "cpu_alloc": RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1024 bytes."),
        "winerror_1455": OSError(12, "The paging file is too small for this operation to complete", None, 1455),
    }

    def boom(*args, **kwargs):
        raise exc_map[kind]

    monkeypatch.setattr(VitMatteForImageMatting, "from_pretrained", boom)
    with pytest.raises(CameraFluxError) as exc_info:
        ViTMatteRefiner(tmp_path)
    msg = str(exc_info.value)
    assert "Not enough memory" in msg
    assert "Close other programs" in msg
    assert "delete" not in msg.lower()
    assert "damaged" not in msg.lower()


def test_vitmatte_load_missing_package_passes_through(tmp_path, monkeypatch):
    from transformers import VitMatteForImageMatting

    from camera_flux.matte.refiners import ViTMatteRefiner

    _make_valid_vitmatte_dir(tmp_path)

    def boom(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(VitMatteForImageMatting, "from_pretrained", boom)
    with pytest.raises(ModuleNotFoundError, match="PIL"):
        ViTMatteRefiner(tmp_path)


@pytest.mark.gpu
def test_extract_matte_gpu_smoke(tmp_path, monkeypatch):
    """End-to-end GPU test against downloaded SAM 2.1 and ViTMatte-S weights."""
    import os

    import torch

    weights_dir = Path(os.environ.get("CAMERA_FLUX_WEIGHTS_DIR", "weights"))
    assert weights_dir.is_dir(), f"Weights directory not found: {weights_dir}"
    assert torch.cuda.is_available()

    h, w, n = 480, 360, 4
    yy, xx = np.mgrid[:h, :w]
    frames = []
    for t in range(n):
        img = np.full((h, w, 3), 220, dtype=np.uint8)
        cx = 180 + t * 4
        mask = ((xx - cx) ** 2 / 55.0**2 + (yy - 240) ** 2 / 140.0**2) <= 1.0
        img[mask] = (40, 35, 30)
        frames.append(img)

    clip = _make_clip(tmp_path, frame_count=n, height=h, width=w)
    track = ActorTrack(
        boxes=np.array([[120 + t * 4, 95, 240 + t * 4, 385] for t in range(n)], dtype=np.float32),
        visible=np.ones(n, dtype=bool),
    )

    for refiner in ("guided", "vitmatte"):
        monkeypatch.setattr("camera_flux.matte._iter_clip_frames", lambda _c: iter(frames))
        out = list(extract_matte(clip, track, weights_dir, refiner=refiner))
        assert len(out) == n
        for alpha in out:
            assert alpha.shape == (h, w)
            assert alpha.dtype == np.float32
            assert 0.0 <= alpha.min() <= alpha.max() <= 1.0
            assert alpha.mean() > 0.05

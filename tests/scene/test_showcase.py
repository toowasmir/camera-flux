"""Unit and Blender integration tests for camera_flux.scene.showcase (0.6G)."""

from __future__ import annotations

import json
import subprocess
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from camera_flux.export import find_blender, write_fbx
from camera_flux.scene import showcase
from camera_flux.scene.io import write_scene_json
from camera_flux.scene.showcase import (
    SHOWCASE_STYLES,
    fetch_polyhaven_assets,
    render_showcase,
)
from camera_flux.types import (
    Camera,
    CameraFluxError,
    Scene,
    Surface,
    default_intrinsics,
)

_EXPECTED_SLOTS = (
    "env",
    "floor_diff",
    "floor_rough",
    "wall_diff",
    "wall_rough",
    "step_diff",
    "step_rough",
)

_HDRI_ASSETS = {
    "studio_small_08",
    "rooftop_night",
    "kloofendal_48d_partly_cloudy",
}


# ---------------------------------------------------------------------------
# Test helpers (no Blender required)
# ---------------------------------------------------------------------------


def _write_png(path: Path, width: int = 80, height: int = 45, color=(40, 90, 140)) -> None:
    import cv2

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = tuple(int(c) for c in color)
    # Simple gradient so the image is not uniform.
    ramp = np.linspace(0, 40, width, dtype=np.uint8)
    image[:, :, 0] = np.clip(image[:, :, 0].astype(np.int16) + ramp[None, :], 0, 255).astype(np.uint8)
    extension = ".jpg" if path.suffix.lower() in (".jpg", ".jpeg") else ".png"
    ok, encoded = cv2.imencode(extension, image)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def _decode_image(path: Path) -> np.ndarray:
    import cv2

    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    assert image is not None, f"Could not decode image: {path}"
    return image


class _FakeResponse:
    def __init__(self, data: bytes, url: str, headers: dict[str, str] | None = None):
        self._data = data
        self._pos = 0
        self._url = url
        self.headers = {} if headers is None else headers
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = len(self._data) - self._pos
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk

    def geturl(self) -> str:
        return self._url

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _fake_metadata(asset_id: str) -> dict:
    if asset_id in _HDRI_ASSETS:
        return {
            "hdri": {
                "1k": {
                    "hdr": {"url": f"https://dl.polyhaven.org/fake/{asset_id}_1k.hdr", "size": 32},
                    "exr": {"url": f"https://dl.polyhaven.org/fake/{asset_id}_1k.exr", "size": 48},
                }
            }
        }
    return {
        "Diffuse": {
            "1k": {
                "jpg": {"url": f"https://dl.polyhaven.org/fake/{asset_id}_diff_1k.jpg", "size": 40},
                "png": {"url": f"https://dl.polyhaven.org/fake/{asset_id}_diff_1k.png", "size": 60},
            }
        },
        "Rough": {
            "1k": {
                "jpg": {"url": f"https://dl.polyhaven.org/fake/{asset_id}_rough_1k.jpg", "size": 36},
                "png": {"url": f"https://dl.polyhaven.org/fake/{asset_id}_rough_1k.png", "size": 56},
            }
        },
    }


def _install_polyhaven_router(monkeypatch, *, overrides=None, file_sizes=None, headers_for=None):
    """Mock showcase._urlopen with a Poly Haven API/file router."""
    calls: list[tuple[str, float | None]] = []
    overrides = overrides or {}
    file_sizes = file_sizes or {}
    headers_for = headers_for or {}

    def fake_urlopen(request, timeout=None):
        url = request.full_url if hasattr(request, "full_url") else str(request)
        calls.append((url, timeout))
        if url in overrides:
            value = overrides[url]
            if isinstance(value, Exception):
                raise value
            return value(url)
        if url.startswith("https://api.polyhaven.com/files/"):
            asset_id = url.rsplit("/", 1)[-1]
            meta = _fake_metadata(asset_id)
            if asset_id in overrides.get("_meta_by_asset", {}):
                meta = overrides["_meta_by_asset"][asset_id]
            payload = json.dumps(meta).encode("utf-8")
            return _FakeResponse(payload, url)
        if url.startswith("https://dl.polyhaven.org/fake/"):
            size = file_sizes.get(url, 24)
            payload = (b"FAKE" + url.rsplit("/", 1)[-1].encode("utf-8") + b"X" * 8)[: max(size, 8)]
            headers = headers_for.get(url, {"Content-Length": str(len(payload))})
            return _FakeResponse(payload, url, headers=headers)
        raise urllib.error.URLError(f"unexpected URL in test: {url}")

    monkeypatch.setattr(showcase, "_urlopen", fake_urlopen)
    return calls


def _make_result_dir(root: Path, *, motion: bool = True, scene: Scene | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if motion:
        (root / "motion.fbx").write_bytes(b"FAKE_FBX")
    if scene is not None:
        write_scene_json(scene, root / "scene.json")
    return root


def _sample_scene() -> Scene:
    return Scene(
        [
            Surface("floor", "floor", np.array([0.0, -0.025, 0.0]), np.array([0.0, 1.0, 0.0]),
                    np.array([6.0, 0.05, 5.0]), np.eye(3)),
            Surface("wall_1", "wall", np.array([2.5, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
                    np.array([0.15, 2.0, 2.4]), np.eye(3)),
            Surface("step_1", "step", np.array([1.5, 0.2, -0.8]), np.array([0.0, 1.0, 0.0]),
                    np.array([1.0, 0.4, 0.8]), np.eye(3)),
            Surface("fence_1", "fence", np.array([0.0, 0.6, -2.6]), np.array([0.0, 1.0, 0.0]),
                    np.array([2.0, 1.2, 0.08]), np.eye(3)),
            Surface("prop_1", "prop", np.array([-1.6, 0.4, 0.8]), np.array([0.0, 1.0, 0.0]),
                    np.array([0.5, 0.8, 0.5]), np.eye(3)),
        ],
        [],
    )


def _install_fake_blender(monkeypatch, *, default_frames=(1, 2), assets_used=None, warnings=None):
    calls: list[dict] = []

    def fake_run_blender(
        blender,
        script,
        job_path,
        *,
        sentinel_path=None,
        output_path=None,
        timeout_s=180.0,
        extra_flags=(),
        label="Blender operation",
    ):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        calls.append(
            {
                "blender": Path(blender),
                "script": Path(script),
                "job": job,
                "sentinel_path": Path(sentinel_path) if sentinel_path is not None else None,
                "output_path": Path(output_path) if output_path is not None else None,
                "timeout_s": timeout_s,
                "extra_flags": tuple(extra_flags),
                "label": label,
            }
        )
        Path(job["blend_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(job["blend_path"]).write_bytes(b"FAKE_BLEND_DATA")
        frames = job["frames"] if job["frames"] is not None else list(default_frames)
        image_paths = []
        for index, frame in enumerate(frames):
            path = Path(job["images_dir"]) / f"showcase_hero_{frame:04d}.png"
            _write_png(path, 96, 54, (30 + 20 * index, 70 + 15 * index, 120))
            image_paths.append(str(path))
        if job.get("render_video") and job.get("video_path"):
            Path(job["video_path"]).write_bytes(b"FAKE_MP4_VIDEO")
        result = {
            "rendered_frames": [int(f) for f in frames],
            "images": image_paths,
            "video_path": job.get("video_path") if job.get("render_video") else None,
            "blend_path": job["blend_path"],
            "style": job["style"],
            "assets_used": list(job["assets"].keys()) if assets_used is None else list(assets_used),
            "warnings": list(warnings or []),
        }
        Path(job["result_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(job["result_path"]).write_text(json.dumps(result), encoding="utf-8")
        if sentinel_path is not None:
            Path(sentinel_path).write_text("OK\n", encoding="utf-8")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(showcase, "run_blender", fake_run_blender)
    return calls


def _dummy_blender(tmp_path: Path) -> Path:
    path = tmp_path / "blender.exe"
    if not path.exists():
        path.write_bytes(b"FAKE_BLENDER_EXE")
    return path


# ---------------------------------------------------------------------------
# Poly Haven asset helper tests (offline default + mocked network)
# ---------------------------------------------------------------------------


def test_showcase_styles_constant():
    assert SHOWCASE_STYLES == ("studio", "rooftop", "outdoor")


def test_fetch_offline_never_calls_network_and_returns_cached(tmp_path, monkeypatch):
    calls: list[str] = []

    def forbidden_urlopen(*args, **kwargs):
        calls.append("called")
        raise AssertionError("Offline asset lookup must never touch the network")

    monkeypatch.setattr(showcase, "_urlopen", forbidden_urlopen)

    cache = tmp_path / "asset-cache"
    assert fetch_polyhaven_assets(cache, preset="rooftop", allow_network=False) == {}
    assert calls == []
    assert not cache.exists()

    asset_dir = cache / "rooftop"
    asset_dir.mkdir(parents=True)
    expected_files = {
        "env": "env.hdr",
        "floor_diff": "floor_diff.jpg",
        "floor_rough": "floor_rough.jpg",
        "wall_diff": "wall_diff.png",
        "wall_rough": "wall_rough.jpg",
        "step_diff": "step_diff.jpg",
    }
    for name in expected_files.values():
        (asset_dir / name).write_bytes(b"cached")
    # Unknown files and other presets must be ignored.
    (asset_dir / "unrelated.txt").write_text("ignore", encoding="utf-8")

    found = fetch_polyhaven_assets(cache, preset="rooftop", allow_network=False)
    assert calls == []
    assert set(found) == set(expected_files)
    for key, name in expected_files.items():
        assert found[key] == asset_dir / name
    assert not (asset_dir / "assets_manifest.json").exists()

    # env.exr is accepted too when env.hdr is absent.
    (asset_dir / "env.hdr").unlink()
    (asset_dir / "env.exr").write_bytes(b"cached-exr")
    found = fetch_polyhaven_assets(cache, preset="rooftop", allow_network=False)
    assert found["env"] == asset_dir / "env.exr"
    assert calls == []


def test_fetch_rejects_unknown_or_traversal_preset_without_network(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        showcase,
        "_urlopen",
        lambda *a, **k: calls.append("called") or (_ for _ in ()).throw(AssertionError("network")),
    )
    for preset in ("unknown", "../rooftop", "", None):
        with pytest.raises(CameraFluxError, match="preset"):
            fetch_polyhaven_assets(tmp_path / "cache", preset=preset, allow_network=False)
    assert calls == []
    assert not (tmp_path / "cache").exists()


def test_fetch_online_downloads_cc0_assets_and_manifest(tmp_path, monkeypatch):
    calls = _install_polyhaven_router(monkeypatch)
    cache = tmp_path / "Türkçe_ğüş_önbellek_çiçek"

    found = fetch_polyhaven_assets(cache, preset="rooftop", allow_network=True)
    assert set(found) == set(_EXPECTED_SLOTS)
    asset_dir = cache / "rooftop"
    assert found["env"].name == "env.hdr"
    assert found["floor_diff"].name == "floor_diff.jpg"
    assert found["floor_rough"].name == "floor_rough.jpg"
    assert found["wall_diff"].name == "wall_diff.jpg"
    assert found["wall_rough"].name == "wall_rough.jpg"
    assert found["step_diff"].name == "step_diff.jpg"
    assert found["step_rough"].name == "step_rough.jpg"
    for key, path in found.items():
        assert path.parent == asset_dir
        assert path.is_file() and path.stat().st_size > 0

    manifest_path = asset_dir / "assets_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["license"] == "CC0-1.0"
    assert manifest["source"] == "Poly Haven"
    assert manifest["preset"] == "rooftop"
    assert set(manifest["assets"]) == set(_EXPECTED_SLOTS)
    for entry in manifest["assets"].values():
        assert entry["license"] == "CC0-1.0"
        assert entry["source"] == "Poly Haven"
        assert (asset_dir / entry["file"]).is_file()

    # No temp files left behind.
    assert sorted(p.name for p in asset_dir.iterdir()) == sorted(
        [manifest_path.name] + [p.name for p in found.values()]
    )
    # All network calls used HTTPS Poly Haven endpoints and a 20 second timeout.
    assert calls
    for url, timeout in calls:
        assert url.startswith("https://")
        assert "polyhaven.com" in url or "polyhaven.org" in url
        assert timeout == 20.0
    api_urls = [url for url, _ in calls if url.startswith("https://api.polyhaven.com/files/")]
    assert len(api_urls) == 4  # 1 HDRI + 3 textures
    expected_ids = {
        showcase._PRESET_ASSETS["rooftop"][role] for role in ("env", "floor", "wall", "step")
    }
    assert {url.rsplit("/", 1)[-1] for url in api_urls} == expected_ids

    # Subsequent online call with a complete cache must not touch the network.
    before = len(calls)
    again = fetch_polyhaven_assets(cache, preset="rooftop", allow_network=True)
    assert set(again) == set(found)
    assert len(calls) == before

    # Offline lookup still sees everything without network.
    monkeypatch.setattr(
        showcase,
        "_urlopen",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")),
    )
    offline = fetch_polyhaven_assets(cache, preset="rooftop", allow_network=False)
    assert set(offline) == set(found)


@pytest.mark.parametrize("preset", SHOWCASE_STYLES)
def test_fetch_online_works_for_every_preset(tmp_path, monkeypatch, preset):
    calls = _install_polyhaven_router(monkeypatch)
    found = fetch_polyhaven_assets(tmp_path / "cache", preset=preset, allow_network=True)
    assert set(found) == set(_EXPECTED_SLOTS)
    assert all(path.is_file() for path in found.values())
    assert (tmp_path / "cache" / preset / "assets_manifest.json").is_file()
    assert any(f"/{showcase._PRESET_ASSETS[preset]['env']}" in url for url, _ in calls)


def test_fetch_online_fetches_only_missing_files(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    asset_dir = cache / "rooftop"
    asset_dir.mkdir(parents=True)
    cached_env = asset_dir / "env.hdr"
    cached_env.write_bytes(b"USER_CACHED_HDR")
    calls = _install_polyhaven_router(monkeypatch)

    found = fetch_polyhaven_assets(cache, preset="rooftop", allow_network=True)
    assert found["env"] == cached_env
    assert cached_env.read_bytes() == b"USER_CACHED_HDR"
    requested = [url for url, _ in calls]
    assert not any("rooftop_night" in url for url in requested)
    assert len([url for url in requested if url.startswith("https://api.polyhaven.com/files/")]) == 3


def test_fetch_online_rejects_non_https_non_polyhaven_and_oversized(tmp_path, monkeypatch):
    # Note: metadata is cached per asset id across slots, so use a custom override map keyed by asset id.
    preset = "rooftop"
    floor_id = showcase._PRESET_ASSETS[preset]["floor"]
    hdri_id = showcase._PRESET_ASSETS[preset]["env"]

    # 1) Non-HTTPS URL in metadata.
    meta_http = {
        hdri_id: _fake_metadata(hdri_id),
        floor_id: {
            "Diffuse": {"1k": {"jpg": {"url": "http://dl.polyhaven.org/insecure.jpg", "size": 10}}},
            "Rough": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/fake/rough.jpg", "size": 10}}},
        },
    }
    cache = tmp_path / "case_http"
    _install_polyhaven_router(monkeypatch, overrides={"_meta_by_asset": meta_http})
    with pytest.raises(CameraFluxError, match="HTTPS"):
        fetch_polyhaven_assets(cache, preset=preset, allow_network=True)
    # The HDRI was downloaded first (and then cleaned up because the batch failed).
    assert (cache / preset).exists() and list((cache / preset).iterdir()) == []

    # 2) Non-Poly-Haven host.
    meta_host = {
        hdri_id: _fake_metadata(hdri_id),
        floor_id: {
            "Diffuse": {"1k": {"jpg": {"url": "https://evil.example.com/stolen.jpg", "size": 10}}},
            "Rough": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/fake/rough.jpg", "size": 10}}},
        },
    }
    cache = tmp_path / "case_host"
    _install_polyhaven_router(monkeypatch, overrides={"_meta_by_asset": meta_host})
    with pytest.raises(CameraFluxError, match="Poly Haven"):
        fetch_polyhaven_assets(cache, preset=preset, allow_network=True)
    assert list((cache / preset).iterdir()) == []

    # 3) Declared size over the 25 MB cap.
    big = showcase.MAX_ASSET_BYTES + 1
    meta_big = {
        hdri_id: _fake_metadata(hdri_id),
        floor_id: {
            "Diffuse": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/fake/big.jpg", "size": big}}},
            "Rough": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/fake/rough.jpg", "size": 10}}},
        },
    }
    cache = tmp_path / "case_big"
    _install_polyhaven_router(monkeypatch, overrides={"_meta_by_asset": meta_big})
    with pytest.raises(CameraFluxError, match="limit|oversized"):
        fetch_polyhaven_assets(cache, preset=preset, allow_network=True)
    assert list((cache / preset).iterdir()) == []

    # 4) Streaming size cap (response lies about / omits Content-Length).
    cache = tmp_path / "case_stream"
    calls = _install_polyhaven_router(
        monkeypatch,
        file_sizes={
            f"https://dl.polyhaven.org/fake/{hdri_id}_1k.hdr": 64,
        },
        headers_for={f"https://dl.polyhaven.org/fake/{hdri_id}_1k.hdr": {}},
    )
    monkeypatch.setattr(showcase, "MAX_ASSET_BYTES", 100)
    # Keep declared metadata sizes below the monkeypatched cap so streaming triggers it.
    monkeypatch.setattr(
        showcase,
        "_pick_1k_entry",
        lambda meta, asset_id, kind: (
            ("https://dl.polyhaven.org/fake/" + asset_id + "_1k.hdr", "hdr", 10)
            if kind == "hdri"
            else (
                "https://dl.polyhaven.org/fake/" + asset_id + ("_rough_1k.jpg" if kind == "roughness" else "_diff_1k.jpg"),
                "jpg",
                10,
            )
        ),
    )
    # All file responses are 64 bytes, under the patched 100 byte cap; make the first file 200 bytes.
    original_router = showcase._urlopen

    def big_stream_urlopen(request, timeout=None):
        url = request.full_url if hasattr(request, "full_url") else str(request)
        if url.endswith(f"{hdri_id}_1k.hdr"):
            return _FakeResponse(b"X" * 200, url, headers={})
        return original_router(request, timeout=timeout)

    monkeypatch.setattr(showcase, "_urlopen", big_stream_urlopen)
    with pytest.raises(CameraFluxError, match="limit|exceeds"):
        fetch_polyhaven_assets(cache, preset=preset, allow_network=True)
    assert list((cache / preset).iterdir()) == []
    assert calls  # metadata + stream attempted


class _RedirectResponse:
    """Minimal HTTP response used to drive urllib's real redirect machinery."""

    def __init__(self, status: int, location: str | None, url: str):
        self.status = status
        self.code = status
        self.msg = "Found" if status in (301, 302, 303, 307, 308) else "OK"
        self.reason = self.msg
        self.headers = {} if location is None else {"Location": location}
        self._url = url

    def info(self):
        return self.headers

    def geturl(self) -> str:
        return self._url

    def getcode(self) -> int:
        return self.status

    def read(self, size: int = -1) -> bytes:
        return b""

    def close(self) -> None:
        pass


def _recording_protocol_handler(location: str, status: int = 302):
    import urllib.request

    class _Handler(urllib.request.BaseHandler):
        handler_order = 1  # run before the default HTTPSHandler

        def __init__(self):
            self.requests: list[str] = []

        def _respond(self, req):
            self.requests.append(req.full_url)
            return _RedirectResponse(status, location, req.full_url)

        def https_open(self, req):
            return self._respond(req)

        def http_open(self, req):
            return self._respond(req)

    return _Handler()


@pytest.mark.parametrize(
    "location",
    [
        "http://dl.polyhaven.org/downgrade.hdr",
        "https://evil.example.com/steal.hdr",
        "//evil.example.com/protocol-relative.hdr",
    ],
)
def test_fetch_redirect_target_validated_before_any_request(tmp_path, monkeypatch, location):
    import urllib.request

    handler = _recording_protocol_handler(location)
    # Real urllib opener: our SafeRedirectHandler replaces the default redirect handler.
    opener = urllib.request.build_opener(showcase._SafeRedirectHandler(), handler)
    monkeypatch.setattr(showcase, "_urlopen", lambda request, *, timeout: opener.open(request, timeout=timeout))

    with pytest.raises(CameraFluxError, match="HTTPS|Poly-Haven|Poly Haven"):
        fetch_polyhaven_assets(tmp_path / "cache", preset="studio", allow_network=True)
    # Only the initial Poly Haven API request was made; the forbidden redirect target was never requested.
    assert handler.requests == ["https://api.polyhaven.com/files/studio_small_08"]
    assert not (tmp_path / "cache" / "studio" / "assets_manifest.json").exists()


def test_safe_redirect_handler_allows_only_https_polyhaven_targets():
    import urllib.request

    handler = showcase._SafeRedirectHandler()
    request = urllib.request.Request("https://api.polyhaven.com/files/studio_small_08")
    allowed = handler.redirect_request(
        request, None, 302, "Found", {}, "https://dl.polyhaven.org/file/asset.hdr"
    )
    assert isinstance(allowed, urllib.request.Request)
    assert allowed.full_url == "https://dl.polyhaven.org/file/asset.hdr"
    allowed_relative = handler.redirect_request(request, None, 302, "Found", {}, "/files/other")
    assert allowed_relative.full_url == "https://api.polyhaven.com/files/other"
    for target in ("http://dl.polyhaven.org/a.hdr", "https://evil.example.com/a.hdr"):
        with pytest.raises(CameraFluxError):
            handler.redirect_request(request, None, 302, "Found", {}, target)


def test_fetch_online_network_error_and_metadata_errors(tmp_path, monkeypatch):
    cache = tmp_path / "cache"

    def offline_urlopen(request, timeout=None):
        raise urllib.error.URLError("simulated offline")

    monkeypatch.setattr(showcase, "_urlopen", offline_urlopen)
    with pytest.raises(CameraFluxError, match="Poly Haven|internet|offline"):
        fetch_polyhaven_assets(cache, preset="studio", allow_network=True)
    assert not (cache / "studio" / "assets_manifest.json").exists()

    # Invalid JSON metadata.
    def bad_json_urlopen(request, timeout=None):
        return _FakeResponse(b"{not json", request.full_url)

    monkeypatch.setattr(showcase, "_urlopen", bad_json_urlopen)
    with pytest.raises(CameraFluxError, match="metadata"):
        fetch_polyhaven_assets(cache, preset="studio", allow_network=True)

    # Missing 1k file in metadata.
    monkeypatch.setattr(
        showcase,
        "_urlopen",
        lambda request, timeout=None: _FakeResponse(
            json.dumps({"hdri": {"1k": {"hdr": {"url": "https://dl.polyhaven.org/x.hdr"}}}}).encode(),
            request.full_url,
        ),
    )
    with pytest.raises(CameraFluxError, match="1k|Diffuse|files"):
        fetch_polyhaven_assets(cache, preset="studio", allow_network=True)


def test_fetch_online_failure_preserves_already_cached_files(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    asset_dir = cache / "studio"
    asset_dir.mkdir(parents=True)
    cached_env = asset_dir / "env.hdr"
    cached_env.write_bytes(b"EXISTING_ENV")

    def failing_urlopen(request, timeout=None):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(showcase, "_urlopen", failing_urlopen)
    with pytest.raises(CameraFluxError):
        fetch_polyhaven_assets(cache, preset="studio", allow_network=True)
    assert cached_env.read_bytes() == b"EXISTING_ENV"
    assert sorted(p.name for p in asset_dir.iterdir()) == ["env.hdr"]


def test_fetch_online_rejects_redirect_to_http(tmp_path, monkeypatch):
    asset_dir_asset = "https://api.polyhaven.com/files/studio_small_08"

    def redirect_response(url):
        return _FakeResponse(json.dumps(_fake_metadata("studio_small_08")).encode("utf-8"),
                             "http://api.polyhaven.com/files/studio_small_08")

    _install_polyhaven_router(monkeypatch, overrides={asset_dir_asset: redirect_response})
    with pytest.raises(CameraFluxError, match="HTTPS"):
        fetch_polyhaven_assets(tmp_path / "cache", preset="studio", allow_network=True)


# ---------------------------------------------------------------------------
# render_showcase validation + orchestration tests (fake Blender)
# ---------------------------------------------------------------------------


def test_render_showcase_validates_inputs(tmp_path):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")

    with pytest.raises(CameraFluxError, match="style"):
        render_showcase(result_dir, tmp_path / "out", blender, style="cinematic")
    with pytest.raises(CameraFluxError, match="style"):
        render_showcase(result_dir, tmp_path / "out", blender, style=None)

    with pytest.raises(CameraFluxError, match="Result folder not found"):
        render_showcase(tmp_path / "missing", tmp_path / "out", blender)

    file_result = tmp_path / "result_file"
    file_result.write_text("not a dir", encoding="utf-8")
    with pytest.raises(CameraFluxError, match="not a folder"):
        render_showcase(file_result, tmp_path / "out", blender)

    empty_result = tmp_path / "empty_result"
    empty_result.mkdir()
    with pytest.raises(CameraFluxError, match="motion.fbx"):
        render_showcase(empty_result, tmp_path / "out", blender)

    char_wrong = tmp_path / "character.obj"
    char_wrong.write_bytes(b"obj")
    with pytest.raises(CameraFluxError, match=r"\.fbx|fbx"):
        render_showcase(result_dir, tmp_path / "out", blender, character_fbx=char_wrong)

    with pytest.raises(CameraFluxError, match="Character FBX not found"):
        render_showcase(result_dir, tmp_path / "out", blender, character_fbx=tmp_path / "missing.fbx")

    out_file = tmp_path / "out_file"
    out_file.write_text("x", encoding="utf-8")
    with pytest.raises(CameraFluxError, match="Output path is not a folder"):
        render_showcase(result_dir, out_file, blender)

    with pytest.raises(CameraFluxError, match="Blender executable not found"):
        render_showcase(result_dir, tmp_path / "out", tmp_path / "missing_blender.exe")

    bad_scene_dir = _make_result_dir(tmp_path / "bad_scene")
    (bad_scene_dir / "scene.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(CameraFluxError, match="scene.json|JSON"):
        render_showcase(bad_scene_dir, tmp_path / "out", blender)


@pytest.mark.parametrize(
    "bad_frames",
    [
        [],
        [-1],
        [True],
        [False],
        [1.5],
        [1.0],
        ["1"],
        "12",
        12,
        [None],
        [10_000_001],
        list(range(65)),
    ],
)
def test_render_showcase_rejects_invalid_frames(tmp_path, bad_frames):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")
    with pytest.raises(CameraFluxError, match="frames"):
        render_showcase(result_dir, tmp_path / "out", blender, frames=bad_frames)
    assert not (tmp_path / "out").exists()


def test_render_showcase_offline_success_and_job_contents(tmp_path, monkeypatch):
    def forbidden_urlopen(*args, **kwargs):
        raise AssertionError("Offline render_showcase must not touch the network")

    monkeypatch.setattr(showcase, "_urlopen", forbidden_urlopen)
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result", scene=_sample_scene())
    out_dir = tmp_path / "out"
    calls = _install_fake_blender(monkeypatch, warnings=["EEVEE fallback warning"], assets_used=["ghost", "env"])

    result = render_showcase(
        result_dir,
        out_dir,
        blender,
        style="rooftop",
        frames=[3, 1, 3],
        render_video=False,
    )

    assert len(calls) == 1
    call = calls[0]
    assert call["script"] == showcase.SCRIPT_PATH
    assert call["script"].name == "scene_showcase.py"
    assert call["blender"] == blender
    assert call["sentinel_path"].name == "ok.txt"
    assert call["output_path"].name == "showcase.blend"
    assert call["timeout_s"] > 0
    job = call["job"]
    assert job["fbx_path"] == str((result_dir / "motion.fbx").resolve())
    assert job["style"] == "rooftop"
    assert job["frames"] == [3, 1]
    assert job["render_video"] is False
    assert job["assets"] == {}
    assert len(job["surfaces"]) == 5
    assert {surface["kind"] for surface in job["surfaces"]} == {"floor", "wall", "step", "fence", "prop"}
    assert all(len(surface["center"]) == 3 and len(surface["rotation"]) == 3 for surface in job["surfaces"])
    assert job["resolution"] == list(showcase.DEFAULT_RESOLUTION)
    # Job JSON must be strict JSON (no NaN) and UTF-8.
    json.dumps(job, allow_nan=False)

    assert result["blend_path"] == out_dir / "showcase.blend"
    assert result["blend_path"].read_bytes() == b"FAKE_BLEND_DATA"
    assert result["images"] == [out_dir / "showcase_hero_0003.png", out_dir / "showcase_hero_0001.png"]
    for image in result["images"]:
        assert image.is_file() and image.stat().st_size > 0
        decoded = _decode_image(image)
        assert decoded.shape == (54, 96, 3)
    assert result["sheet_path"] == out_dir / "showcase_sheet.png"
    assert result["sheet_path"].is_file() and result["sheet_path"].stat().st_size > 0
    sheet = _decode_image(result["sheet_path"])
    assert sheet.shape[0] >= 54 and sheet.shape[1] >= 96 * 2
    assert result["video_path"] is None
    assert result["style"] == "rooftop"
    assert result["assets_used"] == []  # unknown asset keys are filtered out
    assert result["warnings"] == ["EEVEE fallback warning"]
    # No staging directories or temp files remain in out_dir.
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "showcase.blend",
        "showcase_hero_0001.png",
        "showcase_hero_0003.png",
        "showcase_sheet.png",
    ]


def test_render_showcase_character_fbx_override_and_missing_scene_json(tmp_path, monkeypatch):
    blender = _dummy_blender(tmp_path)
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    character = tmp_path / "Hero Character.FBX"
    character.write_bytes(b"CHARACTER_FBX")
    calls = _install_fake_blender(monkeypatch)

    result = render_showcase(result_dir, tmp_path / "out", blender, character_fbx=character, style="studio")
    job = calls[0]["job"]
    assert job["fbx_path"] == str(character.resolve())
    assert job["surfaces"] == []
    assert job["frames"] is None
    assert result["images"] == [
        tmp_path / "out" / "showcase_hero_0001.png",
        tmp_path / "out" / "showcase_hero_0002.png",
    ]
    assert result["video_path"] is None
    assert result["style"] == "studio"


def test_render_showcase_cached_assets_offline_and_fetch_assets(tmp_path, monkeypatch):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")
    assets_dir = tmp_path / "assets"
    preset_dir = assets_dir / "outdoor"
    preset_dir.mkdir(parents=True)
    (preset_dir / "env.hdr").write_bytes(b"HDR")
    (preset_dir / "floor_diff.jpg").write_bytes(b"JPG")
    (preset_dir / "wall_rough.png").write_bytes(b"PNG")

    def forbidden_urlopen(*args, **kwargs):
        raise AssertionError("cached offline assets must not use the network")

    monkeypatch.setattr(showcase, "_urlopen", forbidden_urlopen)
    calls = _install_fake_blender(monkeypatch)
    result = render_showcase(
        result_dir, tmp_path / "out", blender, style="outdoor", frames=[1], assets_dir=assets_dir
    )
    job = calls[0]["job"]
    assert job["assets"] == {
        "env": str((preset_dir / "env.hdr").resolve()),
        "floor_diff": str((preset_dir / "floor_diff.jpg").resolve()),
        "wall_rough": str((preset_dir / "wall_rough.png").resolve()),
    }
    assert sorted(result["assets_used"]) == ["env", "floor_diff", "wall_rough"]

    # Direct folder layout (env.hdr directly in assets_dir) is also accepted.
    direct_dir = tmp_path / "direct_assets"
    direct_dir.mkdir()
    (direct_dir / "env.exr").write_bytes(b"EXR")
    calls = _install_fake_blender(monkeypatch)
    result = render_showcase(
        result_dir, tmp_path / "out2", blender, style="studio", frames=[1], assets_dir=direct_dir
    )
    assert calls[0]["job"]["assets"] == {"env": str((direct_dir / "env.exr").resolve())}

    # Missing assets_dir with fetch_assets=False stays offline and warns.
    calls = _install_fake_blender(monkeypatch)
    result = render_showcase(
        result_dir, tmp_path / "out3", blender, style="studio", frames=[1], assets_dir=tmp_path / "nope"
    )
    assert calls[0]["job"]["assets"] == {}
    assert result["assets_used"] == []
    assert any("not found" in warning for warning in result["warnings"])

    # fetch_assets=True delegates to fetch_polyhaven_assets with allow_network=True.
    fetch_calls: list[tuple] = []

    def fake_fetch(cache_dir, *, preset="rooftop", allow_network=False):
        fetch_calls.append((Path(cache_dir), preset, allow_network))
        target = Path(cache_dir) / preset / "env.hdr"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"DOWNLOADED")
        return {"env": target}

    monkeypatch.setattr(showcase, "fetch_polyhaven_assets", fake_fetch)
    calls = _install_fake_blender(monkeypatch)
    result = render_showcase(
        result_dir, tmp_path / "out4", blender, style="rooftop", frames=[1], fetch_assets=True
    )
    assert fetch_calls == [(tmp_path / "out4" / "assets", "rooftop", True)]
    assert calls[0]["job"]["assets"] == {
        "env": str((tmp_path / "out4" / "assets" / "rooftop" / "env.hdr").resolve())
    }
    assert result["assets_used"] == ["env"]

    fetch_calls.clear()
    monkeypatch.setattr(
        showcase,
        "fetch_polyhaven_assets",
        lambda cache_dir, *, preset="rooftop", allow_network=False: fetch_calls.append(
            (Path(cache_dir), preset, allow_network)
        )
        or {"env": preset_dir / "env.hdr"},
    )
    calls = _install_fake_blender(monkeypatch)
    render_showcase(
        result_dir, tmp_path / "out5", blender, style="outdoor", frames=[1],
        assets_dir=assets_dir, fetch_assets=True,
    )
    assert fetch_calls == [(assets_dir, "outdoor", True)]


def test_render_showcase_fetch_assets_failure_propagates_and_cleans_staging(tmp_path, monkeypatch):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    existing_blend = out_dir / "showcase.blend"
    existing_blend.write_bytes(b"OLD_BLEND")

    def failing_fetch(cache_dir, *, preset="rooftop", allow_network=False):
        raise CameraFluxError("Poly Haven is unreachable; check your internet connection.")

    monkeypatch.setattr(showcase, "fetch_polyhaven_assets", failing_fetch)
    with pytest.raises(CameraFluxError, match="unreachable"):
        render_showcase(result_dir, out_dir, blender, style="rooftop", frames=[1], fetch_assets=True)
    assert existing_blend.read_bytes() == b"OLD_BLEND"
    assert list(out_dir.iterdir()) == [existing_blend]


def test_render_showcase_video_and_multiple_frames_sheet(tmp_path, monkeypatch):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")
    calls = _install_fake_blender(monkeypatch)

    result = render_showcase(
        result_dir,
        tmp_path / "out",
        blender,
        style="studio",
        frames=[0, 4, 8, 12],
        render_video=True,
    )
    assert calls[0]["job"]["render_video"] is True
    assert calls[0]["job"]["frames"] == [0, 4, 8, 12]
    assert result["video_path"] == tmp_path / "out" / "showcase.mp4"
    assert result["video_path"].read_bytes() == b"FAKE_MP4_VIDEO"
    assert [p.name for p in result["images"]] == [
        "showcase_hero_0000.png",
        "showcase_hero_0004.png",
        "showcase_hero_0008.png",
        "showcase_hero_0012.png",
    ]
    sheet = _decode_image(result["sheet_path"])
    # 4 images in a 3-column grid -> two rows.
    assert sheet.shape[0] >= 54 * 2
    assert sheet.shape[1] >= 96 * 3


def test_render_showcase_failure_preserves_existing_outputs_and_cleans_staging(tmp_path, monkeypatch):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "showcase.blend").write_bytes(b"EXISTING_BLEND")
    (out_dir / "showcase_sheet.png").write_bytes(b"EXISTING_SHEET")

    def failing_run_blender(blender_arg, script, job_path, **kwargs):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        Path(job["blend_path"]).write_bytes(b"PARTIAL_BLEND")
        Path(job["images_dir"], "partial.png").write_bytes(b"partial")
        raise CameraFluxError("Blender PBR showcase render failed (exit code 1): boom")

    monkeypatch.setattr(showcase, "run_blender", failing_run_blender)
    with pytest.raises(CameraFluxError, match="boom"):
        render_showcase(result_dir, out_dir, blender, style="studio", frames=[1])
    assert (out_dir / "showcase.blend").read_bytes() == b"EXISTING_BLEND"
    assert (out_dir / "showcase_sheet.png").read_bytes() == b"EXISTING_SHEET"
    assert sorted(p.name for p in out_dir.iterdir()) == ["showcase.blend", "showcase_sheet.png"]


def test_render_showcase_rejects_bad_blender_result(tmp_path, monkeypatch):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")
    out_dir = tmp_path / "out"

    def run_writing_bad_result(blender_arg, script, job_path, **kwargs):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        Path(job["blend_path"]).write_bytes(b"BLEND")
        Path(job["images_dir"], "hero.png").write_bytes(b"PNGDATA")
        result = {
            "rendered_frames": [1, 2],
            "images": [str(Path(job["images_dir"], "hero.png"))],
            "warnings": [],
            "assets_used": [],
        }
        Path(job["result_path"]).write_text(json.dumps(result), encoding="utf-8")
        Path(kwargs["sentinel_path"]).write_text("OK\n", encoding="utf-8")

    monkeypatch.setattr(showcase, "run_blender", run_writing_bad_result)
    with pytest.raises(CameraFluxError, match="different number"):
        render_showcase(result_dir, out_dir, blender, style="studio", frames=[1])
    assert list(out_dir.iterdir()) == []

    # Video requested but missing from staging is an error.
    def run_without_video(blender_arg, script, job_path, **kwargs):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        Path(job["blend_path"]).write_bytes(b"B")
        image = Path(job["images_dir"]) / "showcase_hero_0001.png"
        _write_png(image)
        result = {"rendered_frames": [1], "images": [str(image)]}
        Path(job["result_path"]).write_text(json.dumps(result), encoding="utf-8")
        Path(kwargs["sentinel_path"]).write_text("OK\n", encoding="utf-8")

    monkeypatch.setattr(showcase, "run_blender", run_without_video)
    with pytest.raises(CameraFluxError, match="showcase.mp4"):
        render_showcase(result_dir, out_dir, blender, style="studio", frames=[1], render_video=True)
    assert list(out_dir.iterdir()) == []

    # Invalid PNG data from Blender fails cleanly without leftovers.
    def run_with_bad_png(blender_arg, script, job_path, **kwargs):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        Path(job["blend_path"]).write_bytes(b"B")
        image = Path(job["images_dir"]) / "showcase_hero_0001.png"
        image.write_bytes(b"not-a-png")
        result = {"rendered_frames": [1], "images": [str(image)]}
        Path(job["result_path"]).write_text(json.dumps(result), encoding="utf-8")
        Path(kwargs["sentinel_path"]).write_text("OK\n", encoding="utf-8")

    monkeypatch.setattr(showcase, "run_blender", run_with_bad_png)
    with pytest.raises(CameraFluxError, match="contact sheet|decode|hero image"):
        render_showcase(result_dir, out_dir, blender, style="studio", frames=[1])
    assert list(out_dir.iterdir()) == []


def test_render_showcase_unicode_paths(tmp_path, monkeypatch):
    blender = _dummy_blender(tmp_path)
    base = tmp_path / "Türkçe Çalışma ğüşöç"
    result_dir = _make_result_dir(base / "sonuçlar", scene=_sample_scene())
    assets_dir = base / "varlıklar" / "studio"
    assets_dir.mkdir(parents=True)
    (assets_dir / "env.hdr").write_bytes(b"HDR")
    out_dir = base / "çıktı klaösörü"
    calls = _install_fake_blender(monkeypatch)

    result = render_showcase(
        result_dir,
        out_dir,
        blender,
        style="studio",
        frames=[2, 5],
        assets_dir=base / "varlıklar",
    )
    assert calls[0]["job"]["style"] == "studio"
    assert result["images"] and all(p.is_file() for p in result["images"])
    assert result["sheet_path"].is_file() and result["sheet_path"].stat().st_size > 0
    assert result["blend_path"].is_file()
    assert result["assets_used"] == ["env"]
    assert _decode_image(result["sheet_path"]).shape[0] >= 54


def test_render_showcase_does_not_overwrite_input_files(tmp_path, monkeypatch):
    out_dir = tmp_path / "shared"
    out_dir.mkdir()
    source = out_dir / "motion.fbx"
    source.write_bytes(b"INPUT_FBX")
    blender = _dummy_blender(tmp_path)
    _install_fake_blender(monkeypatch)

    # Outputs have distinct showcase.* names, so sharing out_dir with inputs is allowed.
    result = render_showcase(out_dir, out_dir, blender, style="studio", frames=[1])
    assert source.read_bytes() == b"INPUT_FBX"
    assert result["blend_path"] == out_dir / "showcase.blend"

    # The collision guard rejects any planned output equal to an input path.
    schematic = out_dir / "showcase_sheet.png"
    with pytest.raises(CameraFluxError, match="overwrite input file"):
        showcase._check_output_collisions([schematic], [schematic])
    with pytest.raises(CameraFluxError, match="overwrite input file"):
        showcase._check_output_collisions([out_dir / "showcase_hero_0001.png"],
                                          [out_dir / "showcase_hero_0001.png"])


def test_render_showcase_assets_dir_file_is_rejected(tmp_path):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")
    bad_assets = tmp_path / "assets_file"
    bad_assets.write_bytes(b"x")
    with pytest.raises(CameraFluxError, match="not a folder"):
        render_showcase(result_dir, tmp_path / "out", blender, style="studio", frames=[1], assets_dir=bad_assets)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fetch_assets": "false"},
        {"fetch_assets": "true"},
        {"fetch_assets": 1},
        {"fetch_assets": None},
        {"render_video": "false"},
        {"render_video": 1},
        {"render_video": None},
    ],
)
def test_render_showcase_requires_strict_booleans(tmp_path, monkeypatch, kwargs):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")
    out_dir = tmp_path / "out"
    calls = _install_fake_blender(monkeypatch)
    with pytest.raises(CameraFluxError, match="must be True or False"):
        render_showcase(result_dir, out_dir, blender, style="studio", frames=[1], **kwargs)
    assert calls == []
    assert not out_dir.exists()


def test_render_showcase_fetch_assets_false_string_never_downloads(tmp_path, monkeypatch):
    blender = _dummy_blender(tmp_path)
    result_dir = _make_result_dir(tmp_path / "result")

    def forbidden_fetch(*args, **kwargs):
        raise AssertionError("fetch_assets='false' must not enable downloads")

    monkeypatch.setattr(showcase, "fetch_polyhaven_assets", forbidden_fetch)
    with pytest.raises(CameraFluxError, match="fetch_assets must be True or False"):
        render_showcase(result_dir, tmp_path / "out", blender, style="rooftop", frames=[1], fetch_assets="false")


# ---------------------------------------------------------------------------
# Pure Blender-script helper tests (no Blender required)
# ---------------------------------------------------------------------------


def _load_blender_showcase_module():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "blender" / "scene_showcase.py"
    spec = importlib.util.spec_from_file_location("camera_flux_blender_scene_showcase", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_blender_surface_names_utf8_byte_safe_and_unique():
    module = _load_blender_showcase_module()
    ids = [
        "壁" * 80,
        "壁" * 70 + "A",
        "🎬🔥🚀" * 40,
        "Scene_" + "日本語の壁面" * 12,
        "a" * 100,
        "a" * 95 + "b",
        "duplicate",
        "duplicate",
        "duplicate",
        "Scene_Duplicate",
        "floor",
    ]
    used: set[str] = set()
    names = [module._surface_names(surface_id, used) for surface_id in ids]
    assert len(names) == len(set(names))
    assert names == list(dict.fromkeys(names))
    assert all(len(name.encode("utf-8")) <= 63 for name in names)
    assert all(len(name.encode("utf-8")) <= 63 for name in used)
    assert all(name for name in names)
    assert names[-1] == "Scene_Floor"
    # Collisions after truncation get unique numeric suffixes that also stay within 63 bytes.
    colliding = module._surface_names("壁" * 80, used)
    assert colliding not in names
    assert len(colliding.encode("utf-8")) <= 63
    assert colliding.endswith("_3")  # first two truncated CJK ids already used the base and _2


def test_blender_ensure_mesh_material_slots_replaces_none_slots():
    module = _load_blender_showcase_module()

    class _FakeMeshData:
        def __init__(self, materials):
            self.materials = materials

    hero = object()
    existing = object()

    mixed = _FakeMeshData([None, existing, None])
    assert module._ensure_mesh_material_slots(mixed, hero) is True
    assert mixed.materials == [hero, existing, hero]

    empty = _FakeMeshData([])
    assert module._ensure_mesh_material_slots(empty, hero) is True
    assert empty.materials == [hero]

    all_none = _FakeMeshData([None, None])
    assert module._ensure_mesh_material_slots(all_none, hero) is True
    assert all_none.materials == [hero, hero]

    untouched = _FakeMeshData([existing])
    assert module._ensure_mesh_material_slots(untouched, hero) is False
    assert untouched.materials == [existing]


def test_render_showcase_resolves_relative_paths_in_blender_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result_dir = Path("rel_result")
    out_dir = Path("rel_showcase")
    result_dir.mkdir()
    (result_dir / "motion.fbx").write_bytes(b"FBX")
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"")
    captured: dict = {}

    def fake_run_blender(
        _blender, _script, job_path, *, sentinel_path, output_path, timeout_s, label
    ):
        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        captured.update(job)
        Path(output_path).write_bytes(b"BLEND")
        img = Path(job["images_dir"]) / "showcase_hero_0001.png"
        _write_png(img, 32, 24, (120, 120, 120))
        Path(job["video_path"]).write_bytes(b"MP4")
        Path(job["result_path"]).write_text(
            json.dumps(
                {
                    "rendered_frames": [1],
                    "images": [str(img)],
                    "video_path": job["video_path"],
                    "blend_path": job["blend_path"],
                    "style": "studio",
                    "assets_used": [],
                    "warnings": [],
                }
            ),
            encoding="utf-8",
        )
        Path(sentinel_path).write_text("OK\n", encoding="utf-8")

    monkeypatch.setattr(showcase, "validate_blender_exe", lambda p: p)
    monkeypatch.setattr(showcase, "run_blender", fake_run_blender)

    res = render_showcase(result_dir, out_dir, blender, frames=[1], render_video=True)
    for key in ("fbx_path", "blend_path", "images_dir", "video_path", "result_path", "sentinel_path"):
        assert Path(captured[key]).is_absolute(), f"{key} was not absolute: {captured[key]!r}"
    assert res["blend_path"].is_file()
    assert res["sheet_path"].is_file()


# ---------------------------------------------------------------------------
# Real Blender integration test
# ---------------------------------------------------------------------------


@pytest.mark.blender
def test_blender_render_showcase_creates_blend_heroes_and_sheet(tmp_path: Path, motion) -> None:
    blender = find_blender()
    assert blender is not None, "Blender 4.5+ is required for @pytest.mark.blender tests"

    result_dir = tmp_path / "Türkçe sonuçlar"
    result_dir.mkdir(parents=True)
    camera = Camera(
        intrinsics=default_intrinsics(640, 360),
        rotation=np.eye(3, dtype=np.float64),
        position=np.array([2.0, 1.4, 3.5], dtype=np.float64),
    )
    motion_path = result_dir / "motion.fbx"
    write_fbx(motion, camera, motion_path, blender)
    assert motion_path.is_file() and motion_path.stat().st_size > 0

    scene = _sample_scene()
    scene.surfaces.append(
        Surface(
            "壁" * 80,
            "prop",
            np.array([-3.0, 0.2, 1.5]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.4, 0.4, 0.4]),
            np.eye(3),
        )
    )
    write_scene_json(scene, result_dir / "scene.json")

    # A real cached diffuse texture exercises the image-texture PBR path.
    assets_dir = tmp_path / "assets"
    preset_dir = assets_dir / "rooftop"
    preset_dir.mkdir(parents=True)
    _write_png(preset_dir / "floor_diff.jpg", 128, 128, (110, 105, 95))

    out_dir = tmp_path / "showcase çıktısı"
    result = render_showcase(
        result_dir,
        out_dir,
        blender,
        style="rooftop",
        frames=[1, 4],
        assets_dir=assets_dir,
        render_video=False,
    )

    assert result["style"] == "rooftop"
    assert result["blend_path"] == out_dir / "showcase.blend"
    assert result["blend_path"].is_file() and result["blend_path"].stat().st_size > 0
    assert len(result["images"]) == 2
    for path in result["images"]:
        assert path.is_file() and path.stat().st_size > 0
        image = _decode_image(path)
        assert image.shape[0] == showcase.DEFAULT_RESOLUTION[1]
        assert image.shape[1] == showcase.DEFAULT_RESOLUTION[0]
        assert float(image.mean()) > 3.0  # rendered a real scene, not an empty black frame
    assert result["images"][0] != result["images"][1]
    assert result["sheet_path"] == out_dir / "showcase_sheet.png"
    assert result["sheet_path"].is_file() and result["sheet_path"].stat().st_size > 0
    sheet = _decode_image(result["sheet_path"])
    assert sheet.shape[0] >= showcase.DEFAULT_RESOLUTION[1]
    assert sheet.shape[1] >= showcase.DEFAULT_RESOLUTION[0] * 2
    assert result["video_path"] is None
    assert "floor_diff" in result["assets_used"]
    assert isinstance(result["warnings"], list)
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "showcase.blend",
        "showcase_hero_0001.png",
        "showcase_hero_0004.png",
        "showcase_sheet.png",
    ]

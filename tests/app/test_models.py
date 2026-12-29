"""Tests for camera_flux.models against a local HTTP server (no internet, no GPU)."""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from camera_flux import models
from camera_flux.types import CameraFluxError


class _ServerState:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.requests: list[dict[str, Any]] = []
        self.truncate_after: dict[str, int] = {}
        self.ignore_range: bool = False
        self.drop_on_resume_once: bool = False


def _start_server(state: _ServerState):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            key = self.path.lstrip("/")
            range_hdr = self.headers.get("Range")
            user_agent = self.headers.get("User-Agent")
            state.requests.append({"path": key, "range": range_hdr, "user_agent": user_agent})

            if key not in state.files:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            data = state.files[key]
            total = len(data)
            start = 0

            if range_hdr and not state.ignore_range and range_hdr.startswith("bytes="):
                span = range_hdr[len("bytes=") :].split(",")[0]
                start_str = span.split("-")[0]
                start = int(start_str) if start_str else 0
                if start >= total:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = data[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{total - 1}/{total}")
            else:
                body = data
                self.send_response(200)

            limit = state.truncate_after.pop(key, None)
            if limit is not None:
                send_body = body[:limit]
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(send_body)
                self.wfile.flush()
                return

            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    return server, thread, base_url


def _write_manifest(pkg_root: Path, module_name: str, entries: list[dict[str, Any]]) -> Path:
    mod_dir = pkg_root / module_name
    mod_dir.mkdir(parents=True, exist_ok=True)
    manifest = mod_dir / "weights.json"
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    return manifest


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _entry(base_url: str, rel_path: str, data: bytes, *, licence: str = "Apache-2.0", optional: bool = False) -> dict[str, Any]:
    out = {
        "path": rel_path,
        "url": f"{base_url}/{rel_path}",
        "sha256": _sha256(data),
        "size": len(data),
        "licence": licence,
    }
    if optional:
        out["optional"] = True
    return out


def test_download_verify_and_skip_rehash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    payload = b"hello model weights" * 1024
    state = _ServerState({"sam2.1-hiera-base-plus/model.bin": payload})
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        _write_manifest(pkg_root, "matte", [_entry(base_url, "sam2.1-hiera-base-plus/model.bin", payload)])
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        weights_dir = tmp_path / "weights"
        models.ensure_weights(weights_dir, assume_yes=True)

        target = weights_dir / "sam2.1-hiera-base-plus" / "model.bin"
        assert target.read_bytes() == payload
        assert not target.with_name("model.bin.part").exists()
        assert (weights_dir / models.VERIFIED_FILENAME).is_file()
        assert len(state.requests) == 1
        assert state.requests[0]["user_agent"] == models.USER_AGENT

        # Second run trusts size + mtime_ns + sha256 sidecar and does not re-hash or re-download.
        hash_calls = 0
        real_hash = models._sha256_file

        def counting_hash(path: Path) -> str:
            nonlocal hash_calls
            hash_calls += 1
            return real_hash(path)

        monkeypatch.setattr(models, "_sha256_file", counting_hash)
        models.ensure_weights(weights_dir, assume_yes=True)
        assert hash_calls == 0
        assert len(state.requests) == 1

        # Changing mtime forces a single re-hash check (and passes without re-downloading).
        st = target.stat()
        os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        models.ensure_weights(weights_dir, assume_yes=True)
        assert hash_calls == 1
        assert len(state.requests) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_resume_after_interruption(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    payload = bytes(range(256)) * 400  # 102,400 bytes
    rel = "yolox/yolox_x.onnx"
    state = _ServerState({rel: payload})
    state.truncate_after[rel] = 30_000
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        _write_manifest(pkg_root, "pose", [_entry(base_url, rel, payload)])
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        weights_dir = tmp_path / "weights"
        with pytest.raises(CameraFluxError, match="incomplete|interrupted"):
            models.ensure_weights(weights_dir, assume_yes=True)

        target = weights_dir / rel
        part = target.with_name("yolox_x.onnx.part")
        assert not target.exists()
        assert part.is_file()
        assert part.stat().st_size == 30_000

        # Next run resumes from byte 30000 and finishes cleanly.
        models.ensure_weights(weights_dir, assume_yes=True)
        assert target.read_bytes() == payload
        assert not part.exists()
        assert state.requests[-1]["range"] == "bytes=30000-"
    finally:
        server.shutdown()
        server.server_close()


def test_resume_fallback_when_server_ignores_range(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    payload = b"0123456789" * 500
    rel = "yolox/model.bin"
    state = _ServerState({rel: payload})
    state.ignore_range = True
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        _write_manifest(pkg_root, "pose", [_entry(base_url, rel, payload)])
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        weights_dir = tmp_path / "weights"
        part = weights_dir / "yolox" / "model.bin.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"stale-partial")

        models.ensure_weights(weights_dir, assume_yes=True)
        assert (weights_dir / rel).read_bytes() == payload
        assert state.requests[0]["range"] == f"bytes={len(b'stale-partial')}-"
    finally:
        server.shutdown()
        server.server_close()


def test_wrong_hash_discards_part_and_never_uses_damaged_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    payload = b"corrupted payload bytes" * 10
    rel = "yolox/bad.onnx"
    state = _ServerState({rel: payload})
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        entry = _entry(base_url, rel, payload)
        entry["sha256"] = "0" * 64
        _write_manifest(pkg_root, "pose", [entry])
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        weights_dir = tmp_path / "weights"
        with pytest.raises(CameraFluxError, match="Checksum mismatch"):
            models.ensure_weights(weights_dir, assume_yes=True)

        target = weights_dir / rel
        assert not target.exists()
        assert not target.with_name("bad.onnx.part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_existing_damaged_file_is_removed_and_redownloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    payload = b"good content" * 50
    rel = "yolox/ok.onnx"
    state = _ServerState({rel: payload})
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        _write_manifest(pkg_root, "pose", [_entry(base_url, rel, payload)])
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        weights_dir = tmp_path / "weights"
        target = weights_dir / rel
        target.parent.mkdir(parents=True)
        # Same size, wrong bytes.
        target.write_bytes(b"X" * len(payload))

        models.ensure_weights(weights_dir, assume_yes=True)
        assert target.read_bytes() == payload
        assert len(state.requests) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_gemx_consent_names_three_licences_and_bans(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    payload = b"fake gemx"
    rel = "gem-x/body_s240000.ckpt"
    state = _ServerState({rel: payload})
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        _write_manifest(
            pkg_root,
            "pose",
            [_entry(base_url, rel, payload, licence="NVIDIA Open Model License AND SAM License")],
        )
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        # Non-TTY without --yes stops with clear message and no download.
        fake_stdin = io.StringIO("")
        fake_stdin.isatty = lambda: False  # type: ignore[attr-defined]
        monkeypatch.setattr(sys, "stdin", fake_stdin)

        weights_dir = tmp_path / "weights"
        with pytest.raises(CameraFluxError, match="--yes"):
            models.ensure_weights(weights_dir, assume_yes=False)
        assert state.requests == []

        out = capsys.readouterr().out
        for required in (
            "NVIDIA Open Model License",
            "SAM License",
            "DINOv3 License",
            "military",
            "weapons",
            "nuclear",
            "espionage",
        ):
            assert required.lower() in out.lower(), f"Missing {required!r} in output:\n{out}"

        # Interactive "n" cancels without downloading.
        tty_stdin = io.StringIO("n\n")
        tty_stdin.isatty = lambda: True  # type: ignore[attr-defined]
        monkeypatch.setattr(sys, "stdin", tty_stdin)
        monkeypatch.setattr("builtins.input", lambda prompt: "n")

        with pytest.raises(CameraFluxError, match="cancelled"):
            models.ensure_weights(weights_dir, assume_yes=False)
        assert state.requests == []
    finally:
        server.shutdown()
        server.server_close()


def test_vitmatte_optional_only_downloaded_when_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    sam_data = b"sam2"
    vit_data = b"vitmatte"
    state = _ServerState(
        {
            "sam2.1-hiera-base-plus/model.bin": sam_data,
            "vitmatte-small/model.bin": vit_data,
        }
    )
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        _write_manifest(
            pkg_root,
            "matte",
            [
                _entry(base_url, "sam2.1-hiera-base-plus/model.bin", sam_data),
                _entry(
                    base_url,
                    "vitmatte-small/model.bin",
                    vit_data,
                    licence="Apache-2.0 (training data terms disputed)",
                    optional=True,
                ),
            ],
        )
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        weights_dir = tmp_path / "weights"
        models.ensure_weights(weights_dir, vitmatte=False, assume_yes=True)
        assert (weights_dir / "sam2.1-hiera-base-plus" / "model.bin").is_file()
        assert not (weights_dir / "vitmatte-small" / "model.bin").exists()

        models.ensure_weights(weights_dir, vitmatte=True, assume_yes=True)
        assert (weights_dir / "vitmatte-small" / "model.bin").read_bytes() == vit_data
        assert "disputed" in capsys.readouterr().out.lower()
    finally:
        server.shutdown()
        server.server_close()


def test_not_enough_disk_space_stops_before_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    payload = b"x" * 1000
    state = _ServerState({"yolox/big.onnx": payload})
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        _write_manifest(pkg_root, "pose", [_entry(base_url, "yolox/big.onnx", payload)])
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda path: shutil._ntuple_diskusage(10_000, 9_500, 500),
        )

        with pytest.raises(CameraFluxError, match="disk space"):
            models.ensure_weights(tmp_path / "weights", assume_yes=True)
        assert state.requests == []
    finally:
        server.shutdown()
        server.server_close()


def test_turkish_weights_path_and_non_utf8_console(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    payload = b"weights data" * 20
    rel = "gem-x/test.ckpt"
    state = _ServerState({rel: payload})
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        _write_manifest(pkg_root, "pose", [_entry(base_url, rel, payload)])
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        for encoding in ("cp1254", "cp1252"):
            weights_dir = tmp_path / f"ağırlıklar İ {encoding}"
            buf = io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors="strict")
            monkeypatch.setattr(sys, "stdout", buf)
            models.ensure_weights(weights_dir, assume_yes=True)
            assert (weights_dir / rel).read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()


def test_rejects_path_traversal_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pkg_root = tmp_path / "pkg"
    _write_manifest(
        pkg_root,
        "pose",
        [
            {
                "path": "../escape.bin",
                "url": "http://127.0.0.1:9999/escape.bin",
                "sha256": "a" * 64,
                "size": 10,
                "licence": "Apache-2.0",
            }
        ],
    )
    monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)
    with pytest.raises(CameraFluxError, match="Invalid weight path"):
        models.ensure_weights(tmp_path / "weights", assume_yes=True)


def test_refuses_non_https_manifest_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pkg_root = tmp_path / "pkg"
    _write_manifest(
        pkg_root,
        "pose",
        [
            {
                "path": "yolox/a.onnx",
                "url": "http://example.com/a.onnx",
                "sha256": "a" * 64,
                "size": 10,
                "licence": "Apache-2.0",
            }
        ],
    )
    monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)
    with pytest.raises(CameraFluxError, match="non-HTTPS"):
        models.ensure_weights(tmp_path / "weights", assume_yes=True)


def test_refuses_https_to_http_redirect() -> None:
    import urllib.request

    handler = models._NoDowngradeRedirectHandler()
    req = urllib.request.Request("https://example.com/weights.bin")
    with pytest.raises(CameraFluxError, match="insecure redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://example.com/weights.bin")


def test_weights_path_file_and_unwritable_dir_raise_camera_flux_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import tempfile

    # Weights path is an existing file.
    bad_file = tmp_path / "not_a_dir"
    bad_file.write_bytes(b"oops")
    with pytest.raises(CameraFluxError, match="not a folder"):
        models.ensure_weights(bad_file, assume_yes=True)

    # Weights folder exists but is not writable.
    ro_dir = tmp_path / "ro_weights"
    ro_dir.mkdir()

    def deny_write(*args, **kwargs):
        raise PermissionError("access denied")

    monkeypatch.setattr(tempfile, "mkstemp", deny_write)
    with pytest.raises(CameraFluxError, match="not writable"):
        models.ensure_weights(ro_dir, assume_yes=True)



def test_fill_weights_are_left_out_without_fill(tmp_path: Path) -> None:
    from camera_flux import models

    manifest = tmp_path / "weights.json"
    manifest.write_text(
        json.dumps(
            [
                {"path": p, "url": f"https://example.invalid/{p}", "sha256": "0" * 64, "size": 1, "licence": "x"}
                for p in ("kimodo/model.bin", "yolox/a.onnx")
            ]
        ),
        encoding="utf-8",
    )
    assert [e.rel_path for e in models._load_entries([manifest], vitmatte=False)] == ["kimodo/model.bin", "yolox/a.onnx"]
    assert [e.rel_path for e in models._load_entries([manifest], vitmatte=False, fill=False)] == ["yolox/a.onnx"]


def test_depth_weights_are_skipped_by_default_and_included_when_requested(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setattr(models, "_ALLOWED_SCHEMES", ("https", "http"))
    required_data = b"yolox"
    depth_data = b"depth-anything"
    required_rel = "yolox/model.bin"
    depth_rel = "depth-anything-v2-small/model.safetensors"
    state = _ServerState({required_rel: required_data, depth_rel: depth_data})
    server, _, base_url = _start_server(state)
    try:
        pkg_root = tmp_path / "pkg"
        manifest = _write_manifest(
            pkg_root,
            "scene",
            [
                _entry(base_url, required_rel, required_data),
                _entry(base_url, depth_rel, depth_data, optional=True),
            ],
        )
        monkeypatch.setattr(models, "_PACKAGE_ROOT", pkg_root)

        assert [e.rel_path for e in models._load_entries([manifest], vitmatte=False)] == [required_rel]
        assert [e.rel_path for e in models._load_entries([manifest], vitmatte=False, depth=True)] == [
            required_rel,
            depth_rel,
        ]

        weights_dir = tmp_path / "weights"
        models.ensure_weights(weights_dir, assume_yes=True)
        assert (weights_dir / required_rel).read_bytes() == required_data
        assert not (weights_dir / depth_rel).exists()

        models.ensure_weights(weights_dir, depth=True, assume_yes=True)
        assert (weights_dir / depth_rel).read_bytes() == depth_data
        output = capsys.readouterr().out
        assert "depth-anything-v2-small/model.safetensors" in output
        assert "Apache-2.0" in output
    finally:
        server.shutdown()
        server.server_close()

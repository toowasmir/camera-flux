"""HTTP routes of the window server: who may ask (Host, cookie, Origin) and what is answered."""

from __future__ import annotations

import http.server
import json
import re
import secrets
import sys
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from camera_flux.ui.server import AppState

STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_MAX_DRAIN_BYTES = 16 * 1024**3
_DRAIN_TIMEOUT_S = 120.0
_DRAIN_STALL_S = 5.0

STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/api.js": ("api.js", "text/javascript; charset=utf-8"),
    "/figure.js": ("figure.js", "text/javascript; charset=utf-8"),
    "/picture.js": ("picture.js", "text/javascript; charset=utf-8"),
    "/strings.js": ("strings.js", "text/javascript; charset=utf-8"),
    "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
    "/library.js": ("library.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/idle.json": ("idle.json", "application/json; charset=utf-8"),
}

_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _parse_range_header(header: str | None, total_size: int) -> tuple[int, int] | None | str:
    if not header:
        return None
    if "," in header:
        return "invalid"
    match = _RANGE_RE.match(header.strip())
    if match is None or total_size <= 0:
        return "invalid"
    start_str, end_str = match.groups()
    if not start_str and not end_str:
        return "invalid"
    if not start_str:
        suffix = int(end_str)
        if suffix <= 0:
            return "invalid"
        start = max(0, total_size - suffix)
        return (start, total_size - 1)
    start = int(start_str)
    if start >= total_size:
        return "invalid"
    end = int(end_str) if end_str else total_size - 1
    if end < start:
        return "invalid"
    end = min(end, total_size - 1)
    return (start, end)


class _CountingStream:
    def __init__(self, inner) -> None:
        self._inner = inner
        self.count = 0

    def read(self, n: int = -1) -> bytes:
        chunk = self._inner.read(n)
        self.count += len(chunk)
        return chunk


class CameraFluxHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, state: AppState, port: int = 0) -> None:
        self.app_state = state
        super().__init__(("127.0.0.1", port), _Handler)
        self.port = int(self.server_address[1])
        self.app_state.bind_port(self.port)
        self.expected_host = f"127.0.0.1:{self.port}"
        self.expected_origin = f"http://127.0.0.1:{self.port}"
        self.base_url = f"http://127.0.0.1:{self.port}/"
        self.start_url = f"http://127.0.0.1:{self.port}/?key={state.initial_key}"

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    @property
    def srv(self) -> CameraFluxHTTPServer:
        return self.server  # type: ignore[return-value]

    def _add_security_headers(self) -> None:
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        extra_headers: dict[str, str] | None = None,
        close: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._add_security_headers()
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def parse_request(self) -> bool:
        self._unread = 0
        if not super().parse_request():
            return False
        try:
            self._unread = max(0, int(self.headers.get("Content-Length") or 0))
        except ValueError:
            pass
        return True

    def _send_json(
        self,
        status: int,
        data: dict[str, object] | list,
        *,
        close: bool = False,
    ) -> None:
        if status >= 400 and self._unread:
            self._drain_body(self._unread)
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw, close=(close or status >= 400))

    def _check_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        return host == self.srv.expected_host.lower()

    def _check_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        return origin.strip().lower() == self.srv.expected_origin.lower()

    def _has_valid_cookie(self) -> bool:
        raw = self.headers.get("Cookie")
        if not raw:
            return False
        target_name = self.srv.app_state.cookie_name
        for part in raw.split(";"):
            name, sep, value = part.partition("=")
            if sep and name.strip() == target_name:
                return secrets.compare_digest(value.strip(), self.srv.app_state.cookie_token)
        return False

    def _drain_body(self, content_length: int) -> None:
        """Read and drop a refused body: answering early resets the connection on Windows."""
        self._unread = 0
        remaining = min(content_length, _MAX_DRAIN_BYTES)
        deadline = time.monotonic() + _DRAIN_TIMEOUT_S
        try:
            self.connection.settimeout(_DRAIN_STALL_S)
            while remaining > 0 and time.monotonic() < deadline:
                chunk = self.rfile.read1(min(UPLOAD_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass

    def _read_json_body(self) -> dict[str, object] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError:
            return None
        if length < 0 or length > 1024 * 1024:
            return None
        if length == 0:
            return {}
        data = self.rfile.read(length)
        self._unread = 0
        if len(data) != length:
            return None
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def _serve_file_with_range(self, path: Path, content_type: str) -> None:
        total = path.stat().st_size
        parsed_range = _parse_range_header(self.headers.get("Range"), total)
        if parsed_range == "invalid":
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{total}")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.close_connection = True
            self._add_security_headers()
            self.end_headers()
            return

        if parsed_range is None:
            start, end = 0, total - 1
            self.send_response(200)
        else:
            start, end = parsed_range
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")

        length = max(0, end - start + 1)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self._add_security_headers()
        self.end_headers()

        if length == 0:
            return
        with path.open("rb") as fh:
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(UPLOAD_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self) -> None:
        if not self._check_host():
            self._send_json(403, {"error": "Forbidden host."})
            return

        parts = urllib.parse.urlsplit(self.path)
        req_path = parts.path
        query = urllib.parse.parse_qs(parts.query)

        # Start link exchanges a ONE-TIME key for an HttpOnly SameSite=Strict cookie.
        # If the key was already used (e.g. Edge loading twice) and cookie is valid, redirect to /.
        if req_path in ("/", "/index.html") and "key" in query:
            provided = query["key"][0]
            if self.srv.app_state.consume_one_time_key(provided):
                self.srv.app_state.touch()
                cookie_val = (
                    f"{self.srv.app_state.cookie_name}={self.srv.app_state.cookie_token}; "
                    "HttpOnly; SameSite=Strict; Path=/"
                )
                self._send_bytes(
                    302,
                    "text/plain; charset=utf-8",
                    b"",
                    extra_headers={"Set-Cookie": cookie_val, "Location": "/"},
                )
                return
            if self._has_valid_cookie():
                self.srv.app_state.touch()
                self._send_bytes(
                    302,
                    "text/plain; charset=utf-8",
                    b"",
                    extra_headers={"Location": "/"},
                )
                return
            self._send_bytes(403, "text/plain; charset=utf-8", b"Forbidden", close=True)
            return

        if not self._has_valid_cookie():
            if req_path.startswith("/api/"):
                self._send_json(403, {"error": "Forbidden."})
            else:
                self._send_bytes(403, "text/plain; charset=utf-8", b"Forbidden", close=True)
            return

        self.srv.app_state.touch()

        if req_path in STATIC_FILES:
            filename, content_type = STATIC_FILES[req_path]
            file_path = STATIC_DIR / filename
            if not file_path.is_file():
                self._send_bytes(404, "text/plain; charset=utf-8", b"Not found", close=True)
                return
            self._send_bytes(200, content_type, file_path.read_bytes())
            return

        if req_path == "/api/state":
            self._send_json(200, self.srv.app_state.get_state())
            return

        if req_path == "/api/ai":
            self._send_json(200, self.srv.app_state.ai.status())
            return

        if req_path == "/api/sheet":
            fp = self.srv.app_state.sheet_path(query.get("n", [""])[0])
            if fp is None:
                self._send_json(404, {"error": "Picture not found."})
                return
            self._send_bytes(200, "image/jpeg", fp.read_bytes())
            return

        if req_path == "/api/preview.mp4":
            fp = self.srv.app_state.preview_video()
            if fp is None:
                self._send_json(404, {"error": "Preview video is not available."})
                return
            self._serve_file_with_range(fp, "video/mp4")
            return

        if req_path in ("/api/preview.json", "/api/edited.json"):
            raw = self.srv.app_state.preview_json(req_path.rsplit("/", 1)[1])
            if raw is None:
                self._send_json(404, {"error": "Preview motion is not available."})
                return
            self._send_bytes(200, "application/json; charset=utf-8", raw)
            return

        if req_path == "/api/results":
            self._send_json(200, self.srv.app_state.results())
            return

        if req_path == "/api/project":
            view = self.srv.app_state.project()
            if view is None:
                self._send_json(404, {"error": "This result cannot be changed."})
                return
            self._send_json(200, view)
            return

        self._send_json(404, {"error": "Not found."})

    def do_PUT(self) -> None:
        if not self._check_host() or not self._check_origin() or not self._has_valid_cookie():
            self._send_json(403, {"error": "Forbidden."})
            return

        parts = urllib.parse.urlsplit(self.path)
        self.srv.app_state.touch()
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(400, {"error": "Missing Content-Length header."})
            return
        try:
            content_length = int(raw_len)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        query = urllib.parse.parse_qs(parts.query)
        params = urllib.parse.parse_qs(parts.query, keep_blank_values=True)
        body = _CountingStream(self.rfile)
        app = self.srv.app_state

        if parts.path == "/api/video":
            try:
                upload = app.save_upload(query.get("name", ["video.mp4"])[0], body, content_length)
                status, resp = 200, upload.to_dict()
            except OSError as exc:
                status = 507 if (exc.errno == 28 or getattr(exc, "winerror", None) == 112) else 500
                resp = {"error": f"Could not save video: {exc}"}
            except ValueError as exc:
                status, resp = 400, {"error": str(exc)}
        elif parts.path == "/api/character":
            preset = params.get("preset", ["blender"])[0].strip().lower()
            if preset not in ("blender", "unity", "unreal"):
                self._send_json(
                    400, {"error": "Unknown export preset. Choose one of: blender, unity, unreal."}
                )
                return
            raw_in_place = params.get("in_place", ["0"])[0].strip().lower()
            if raw_in_place in ("1", "true", "yes"):
                in_place = True
            elif raw_in_place in ("0", "false", "no"):
                in_place = False
            else:
                self._send_json(400, {"error": "Invalid in_place value. Use 1 or 0."})
                return
            status, resp = app.start_character_retarget(
                query.get("name", ["character.fbx"])[0], body, content_length, preset=preset, in_place=in_place
            )
        else:
            status, resp = 404, {"error": "Not found."}

        self._unread = content_length - body.count
        self._send_json(status, resp)

    def do_POST(self) -> None:
        if not self._check_host():
            self._send_json(403, {"error": "Forbidden."})
            return

        parts = urllib.parse.urlsplit(self.path)

        # Internal endpoint for a second camera-flux instance to request a fresh one-time key.
        if parts.path == "/api/internal/open-key":
            secret = self.headers.get("X-Lock-Secret", "")
            self._read_json_body()
            if not secrets.compare_digest(secret, self.srv.app_state.lock_secret):
                self._send_json(403, {"error": "Forbidden."})
                return
            self.srv.app_state.touch()
            self._send_json(200, {"key": self.srv.app_state.mint_one_time_key()})
            return

        if not self._check_origin() or not self._has_valid_cookie():
            self._send_json(403, {"error": "Forbidden."})
            return

        self.srv.app_state.touch()

        app = self.srv.app_state
        if parts.path == "/api/cancel":
            self._read_json_body()  # drain request body so keep-alive stays clean
            self._send_json(*app.cancel_job())
            return

        routes = {
            "/api/start": app.start_job,
            "/api/ai": app.ai.setup,
            "/api/consent": lambda body: app.answer_consent(body.get("send") is True, body.get("id")),
            "/api/open": lambda body: app.open_result(str(body.get("what", ""))),
            "/api/result": lambda body: app.open_earlier(body.get("id")),
            "/api/project/choose": lambda body: app.change_project("choose", body),
            "/api/project/redo": lambda body: app.change_project("redo", body),
            "/api/project/edits": lambda body: app.change_project("edits", body),
            "/api/project/undo": lambda body: app.change_project("undo", body),
            "/api/queue/remove": lambda body: app.remove_waiting(body.get("id")),
        }
        action = routes.get(parts.path)
        if action is None:
            self._send_json(404, {"error": "Not found."})
            return
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": "Invalid JSON body."})
            return
        self._send_json(*action(body))

"""Standard JSON-RPC 2.0 MCP server over newline-delimited stdin/stdout JSON.

Only the Python standard library is used for the transport.  Diagnostics are
written strictly to stderr; stdout carries protocol messages and nothing else.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any, TextIO

from camera_flux import __version__

from . import SERVER_NAME, SUPPORTED_PROTOCOL_VERSIONS
from .jobs import JobManager
from .tools import (
    InvalidParamsError,
    ToolContext,
    ToolError,
    ToolRegistry,
    default_registry,
    tool_inspect_result,
    tool_list_results,
)

MAX_LINE_CHARS = 4 * 1024 * 1024  # 4 MiB cap to prevent memory denial of service
MAX_BATCH_SIZE = 64
REPO_ROOT = Path(__file__).resolve().parents[2]


def _valid_request_id(value: Any) -> bool:
    """JSON-RPC ids: null, string, or finite non-boolean integer/float."""
    if value is None or isinstance(value, str):
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _flush_c_stdio() -> None:
    """Best-effort ``fflush(NULL)`` on loaded C runtimes so buffered stdio stays off the pipe."""
    try:
        import ctypes
    except Exception:
        return
    for library_name in ("ucrtbase", "msvcrt"):
        try:
            library = ctypes.CDLL(library_name)
        except Exception:
            continue
        try:
            fflush = library.fflush
            fflush.argtypes = [ctypes.c_void_p]
            fflush.restype = ctypes.c_int
            fflush(None)
        except Exception:
            pass


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)


def _error_response(request_id: Any, code: int, message: str) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": int(code), "message": str(message)},
    }


def _result_response(request_id: Any, result: object) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


class MCPServer:
    """MCP protocol handler bound to one tool context and one job manager."""

    def __init__(self, context: ToolContext, registry: ToolRegistry | None = None) -> None:
        self.ctx = context
        self.registry = registry or default_registry()
        self._stderr: TextIO | None = None
        self._closed = False

    # ---- protocol ------------------------------------------------------------------------------

    def _write(self, stream: TextIO, message: object) -> None:
        text = json.dumps(message, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        stream.write(text + "\n")
        stream.flush()

    def _log_error(self, text: str) -> None:
        if self._stderr is not None:
            try:
                self._stderr.write(text if text.endswith("\n") else text + "\n")
                self._stderr.flush()
                return
            except Exception:
                pass
        try:
            sys.stderr.write(text if text.endswith("\n") else text + "\n")
        except Exception:
            pass

    def handle_message(self, message: object) -> dict[str, object] | list[dict[str, object]] | None:
        """Handle one parsed JSON-RPC message (or batch array).

        Returns a response dict, a list of responses for a non-empty batch, or
        ``None`` when the message is a notification (or every batch item is).
        """
        if isinstance(message, list):
            return self._handle_batch(message)
        return self._handle_single(message)

    def _handle_batch(self, batch: list[Any]) -> dict[str, object] | list[dict[str, object]] | None:
        if not batch:
            return _error_response(None, -32600, "Invalid Request: empty batch")
        if len(batch) > MAX_BATCH_SIZE:
            return _error_response(None, -32600, f"Invalid Request: batch exceeds {MAX_BATCH_SIZE} items")
        responses: list[dict[str, object]] = []
        for item in batch:
            if not isinstance(item, dict):
                responses.append(_error_response(None, -32600, "Invalid Request"))
                continue
            response = self._handle_single(item)
            if response is not None:
                responses.append(response)
        if not responses:
            return None
        return responses

    def _handle_single(self, message: object) -> dict[str, object] | None:
        if not isinstance(message, dict):
            return _error_response(None, -32600, "Invalid Request")
        if message.get("jsonrpc") != "2.0":
            return _error_response(None, -32600, "Invalid Request")
        has_id = "id" in message
        request_id = message.get("id")
        if has_id and not _valid_request_id(request_id):
            return _error_response(None, -32600, "Invalid Request")
        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _error_response(request_id if has_id else None, -32600, "Invalid Request")
        params = message.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if not has_id:
                return None
            return _error_response(request_id, -32602, "Invalid params: params must be an object")
        if not has_id:
            # MCP notifications (including notifications/initialized and notifications/cancelled)
            # never get a response, whether known or not.
            return None
        try:
            result = self._dispatch(method, params)
        except InvalidParamsError as exc:
            return _error_response(request_id, -32602, str(exc))
        except ToolError as exc:
            return _error_response(request_id, -32602, str(exc))
        except _RpcError as exc:
            return _error_response(request_id, exc.code, exc.message)
        except Exception as exc:  # pragma: no cover - defensive protocol boundary
            self._log_error(traceback.format_exc())
            return _error_response(request_id, -32603, f"Internal error: {type(exc).__name__}: {exc}")
        return _result_response(request_id, result)

    def _dispatch(self, method: str, params: dict[str, Any]) -> object:
        if method == "initialize":
            requested = params.get("protocolVersion")
            if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
                negotiated = requested
            else:
                negotiated = SUPPORTED_PROTOCOL_VERSIONS[0]
            return {
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"listChanged": False},
                },
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
            }
        if method in ("notifications/initialized", "notifications/cancelled"):
            return {}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.registry.list_tools()}
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or not name:
                raise InvalidParamsError("Invalid params: 'name' must be a non-empty string.")
            arguments = params.get("arguments", {})
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise InvalidParamsError("Invalid params: 'arguments' must be an object.")
            result = self.registry.execute(self.ctx, name, arguments)
            return result.to_mcp()
        if method == "resources/list":
            return {"resources": self._list_resources()}
        if method == "resources/templates/list":
            return {"resourceTemplates": []}
        if method == "resources/read":
            return self._read_resource(params)
        raise _RpcError(-32601, f"Method not found: {method}")

    # ---- resources -----------------------------------------------------------------------------

    def _list_resources(self) -> list[dict[str, object]]:
        resources: list[dict[str, object]] = [
            {
                "uri": "camera-flux://results",
                "name": "results",
                "description": "Finished camera-flux results in the output folder, newest first.",
                "mimeType": "application/json",
            }
        ]
        try:
            results = tool_list_results(self.ctx, {})
        except Exception:
            results = []
        for item in results:
            rid = str(item.get("id", ""))
            if not rid:
                continue
            resources.append(
                {
                    "uri": f"camera-flux://results/{rid}",
                    "name": rid,
                    "description": f"Structured metadata for result '{rid}'.",
                    "mimeType": "application/json",
                }
            )
        return resources

    def _read_resource(self, params: dict[str, Any]) -> dict[str, object]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise InvalidParamsError("Invalid params: 'uri' must be a non-empty string.")
        if uri == "camera-flux://results":
            try:
                payload = tool_list_results(self.ctx, {})
            except ToolError as exc:
                raise InvalidParamsError(str(exc)) from None
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
        prefix = "camera-flux://results/"
        if uri.startswith(prefix):
            result_id = uri[len(prefix) :]
            if not result_id or "/" in result_id or "\\" in result_id:
                raise InvalidParamsError(f"Unknown resource uri: {uri}")
            try:
                payload = tool_inspect_result(self.ctx, {"result_id": result_id})
            except ToolError as exc:
                raise InvalidParamsError(str(exc)) from None
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
        raise InvalidParamsError(f"Unknown resource uri: {uri}")

    # ---- stdio loop ----------------------------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.ctx.jobs.shutdown()
        except Exception:
            pass

    def serve(self, stdin: TextIO, stdout: TextIO, stderr: TextIO | None = None) -> int:
        """Read newline-delimited JSON from ``stdin`` and write responses to ``stdout``.

        When both streams expose real OS file descriptors, fd 1 is redirected to
        stderr for the lifetime of the loop so C/C++ libraries cannot corrupt the
        JSON-RPC framing on the original stdout pipe.  Protocol responses are
        written through a duplicated descriptor of the original stdout.
        """
        err = stderr if stderr is not None else sys.stderr
        previous_stderr = self._stderr
        previous_ctx_stderr = self.ctx.stderr
        self._stderr = err
        self.ctx.stderr = err
        original_stdout = sys.stdout
        protocol_out: Any = stdout
        saved_fd: int | None = None
        out_fd: int | None = None
        fd_redirected = False
        wrapper: io.TextIOWrapper | None = None
        try:
            try:
                candidate_out = stdout.fileno()
                candidate_err = err.fileno()
            except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
                candidate_out = None
            if candidate_out is not None:
                try:
                    stdout.flush()
                    saved_fd = os.dup(candidate_out)
                    wrapper = io.TextIOWrapper(
                        os.fdopen(saved_fd, "wb", closefd=False),
                        encoding="utf-8",
                        errors="replace",
                        line_buffering=True,
                        newline="\n",
                    )
                    os.dup2(candidate_err, candidate_out)
                    fd_redirected = True
                    out_fd = candidate_out
                    protocol_out = wrapper
                except (OSError, ValueError, AttributeError, io.UnsupportedOperation):
                    if wrapper is not None:
                        try:
                            wrapper.close()
                        except Exception:
                            pass
                        wrapper = None
                    if saved_fd is not None:
                        try:
                            os.close(saved_fd)
                        except OSError:
                            pass
                        saved_fd = None
                    fd_redirected = False
                    out_fd = None
                    protocol_out = stdout
            # Keep stray Python prints away from protocol stdout too.
            sys.stdout = err  # type: ignore[assignment]
            while True:
                piece = self._read_line(stdin, MAX_LINE_CHARS)
                if piece is None:
                    break
                if piece is False:
                    # Oversized line: drained, reject with a parse error and keep serving.
                    self._write(
                        protocol_out,
                        _error_response(
                            None,
                            -32700,
                            f"Parse error: request line exceeds {MAX_LINE_CHARS} bytes.",
                        ),
                    )
                    continue
                line = piece.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except (ValueError, RecursionError):
                    self._write(protocol_out, _error_response(None, -32700, "Parse error"))
                    continue
                try:
                    response = self.handle_message(message)
                except Exception as exc:  # pragma: no cover - defensive loop boundary
                    self._log_error(traceback.format_exc())
                    response = _error_response(None, -32603, f"Internal error: {type(exc).__name__}: {exc}")
                if response is not None:
                    self._write(protocol_out, response)
            return 0
        finally:
            try:
                self.close()
            except Exception:
                pass
            if wrapper is not None:
                try:
                    wrapper.flush()
                except Exception:
                    pass
            if fd_redirected:
                # Flush Python and C stdout buffers while fd 1 still points at
                # stderr, otherwise they are emitted later into the protocol pipe.
                for stream in (stdout, getattr(sys, "__stdout__", None)):
                    if stream is not None:
                        try:
                            stream.flush()
                        except Exception:
                            pass
                _flush_c_stdio()
            if fd_redirected and saved_fd is not None and out_fd is not None:
                try:
                    os.dup2(saved_fd, out_fd)
                except OSError:
                    pass
            if wrapper is not None:
                try:
                    wrapper.close()
                except Exception:
                    pass
            if saved_fd is not None:
                try:
                    os.close(saved_fd)
                except OSError:
                    pass
            sys.stdout = original_stdout
            self._stderr = previous_stderr
            self.ctx.stderr = previous_ctx_stderr

    @staticmethod
    def _read_line(stream: TextIO, limit: int) -> str | bool | None:
        """Read one line up to ``limit`` chars.

        Returns the line, ``False`` when an oversized line was drained, or ``None`` at EOF.
        """
        try:
            piece = stream.readline(limit + 1)
        except (OSError, ValueError):
            return None
        if piece == "":
            return None
        if piece.endswith("\n"):
            return piece if len(piece) - 1 <= limit else False
        if len(piece) <= limit:
            # A final line without a trailing newline at EOF.
            return piece
        # Drain the rest of the oversized line in bounded chunks.
        while True:
            try:
                more = stream.readline(min(65536, max(limit + 1, 1)))
            except (OSError, ValueError):
                return False
            if not more or more.endswith("\n"):
                break
        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m camera_flux.mcp",
        description="Zero-dependency local stdio MCP server for camera-flux.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output root folder (default: {REPO_ROOT / 'output'}).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help=f"Weights folder (default: {REPO_ROOT / 'weights'}).",
    )
    parser.add_argument("--blender", type=Path, default=None, help="Explicit path to Blender 4.5+.")
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Disable get_preview_sheets and never return preview image bytes.",
    )
    parser.add_argument(
        "--allow-root",
        action="append",
        type=Path,
        default=[],
        metavar="DIR",
        help="Restrict input file reads (video, character, bone_map, scene) to this directory; repeatable.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print a ready-to-paste MCP client JSON snippet and exit 0.",
    )
    return parser


def config_snippet(
    *,
    python: str,
    output_root: Path,
    weights_dir: Path,
    blender: Path | None,
    no_images: bool,
    allow_roots: tuple[Path, ...],
) -> dict[str, object]:
    args: list[str] = ["-m", "camera_flux.mcp", "--output", str(output_root), "--weights", str(weights_dir)]
    if blender is not None:
        args.extend(["--blender", str(blender)])
    if no_images:
        args.append("--no-images")
    for root in allow_roots:
        args.extend(["--allow-root", str(root)])
    return {"mcpServers": {SERVER_NAME: {"command": python, "args": args}}}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = REPO_ROOT
    output_root = Path(args.output).expanduser().resolve() if args.output is not None else repo_root / "output"
    weights_dir = Path(args.weights).expanduser().resolve() if args.weights is not None else repo_root / "weights"
    blender = Path(args.blender).expanduser().resolve() if args.blender is not None else None
    allow_roots = tuple(Path(root).expanduser().resolve() for root in (args.allow_root or []))

    if args.print_config:
        snippet = config_snippet(
            python=sys.executable,
            output_root=output_root,
            weights_dir=weights_dir,
            blender=blender,
            no_images=bool(args.no_images),
            allow_roots=allow_roots,
        )
        sys.stdout.write(json.dumps(snippet, indent=2) + "\n")
        sys.stdout.flush()
        return 0

    jobs = JobManager(repo_root, output_root)
    context = ToolContext(
        repo_root=repo_root,
        output_root=output_root,
        weights_dir=weights_dir,
        jobs=jobs,
        blender=blender,
        no_images=bool(args.no_images),
        allow_roots=allow_roots,
        stderr=sys.stderr,
    )
    server = MCPServer(context)
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name)
        try:
            if stream_name == "stdout":
                stream.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[union-attr]
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass
    try:
        return server.serve(sys.stdin, sys.stdout, sys.stderr)
    except KeyboardInterrupt:
        return 130
    finally:
        server.close()

"""MCP tool definitions, strict argument validation, path confinement and handlers.

Handlers are synchronous; heavy work is either launched as a managed background
job (``start_extract``, ``apply_to_character``) or executed while holding the
job manager lock (``compose_motions``).  No handler uses a shell, network or
arbitrary command execution.
"""

from __future__ import annotations

import base64
import functools
import inspect
import json
import math
import os
import re
import shutil
import sys
import traceback
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .jobs import (
    JobBusyError,
    JobError,
    JobManager,
    JobNotFoundError,
    canonical_path_text,
    resolve_path_normalized,
)


# ---------------------------------------------------------------------------
# Errors and tool result types
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """An expected failure inside a tool: returned to the client as isError=true."""


class InvalidParamsError(Exception):
    """Protocol-level invalid params (unknown tool / schema mismatch): JSON-RPC -32602."""


@dataclass
class ToolResult:
    content: list[dict[str, object]]
    is_error: bool = False

    def to_mcp(self) -> dict[str, object]:
        return {"content": [dict(block) for block in self.content], "isError": bool(self.is_error)}


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, object]
    handler: Callable[["ToolContext", dict[str, Any]], object]


@dataclass
class ToolContext:
    repo_root: Path
    output_root: Path
    weights_dir: Path
    jobs: JobManager
    blender: Path | None = None
    no_images: bool = False
    allow_roots: tuple[Path, ...] = ()
    stderr: Any = field(default=None, repr=False)
    _blender_cache: Any = field(default=None, init=False, repr=False)
    _blender_resolved: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.repo_root = self._resolve_setting_path(self.repo_root, "repo_root")
        self.output_root = self._resolve_setting_path(self.output_root, "output_root")
        self.weights_dir = self._resolve_setting_path(self.weights_dir, "weights_dir")
        if self.blender is not None:
            self.blender = self._resolve_setting_path(self.blender, "blender")
        self.allow_roots = tuple(
            self._resolve_setting_path(root, "allow_root") for root in self.allow_roots
        )

    @staticmethod
    def _resolve_setting_path(value: object, what: str) -> Path:
        try:
            return resolve_path_normalized(Path(value))
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Invalid {what} path: {exc}") from None

    def log(self, text: str) -> None:
        stream = self.stderr if self.stderr is not None else sys.stderr
        try:
            payload = text if str(text).endswith("\n") else f"{text}\n"
            stream.write(str(payload))
            stream.flush()
        except Exception:
            pass

    def find_blender(self) -> Path | None:
        if self._blender_resolved:
            return self._blender_cache  # type: ignore[return-value]
        self._blender_resolved = True
        if self.blender is not None:
            candidate = Path(self.blender)
            self._blender_cache = candidate if candidate.is_file() else None
            return self._blender_cache
        try:
            from camera_flux.export import find_blender as _find_blender

            found = _find_blender()
        except Exception:
            found = None
        self._blender_cache = Path(found) if found is not None else None
        return self._blender_cache


# ---------------------------------------------------------------------------
# Safe names, paths and JSON helpers
# ---------------------------------------------------------------------------

SAFE_NAME_MAX = 80
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_INVALID_NAME_CHARS = set('/\\:*?"<>|')
_CHARACTER_EXTS = {".fbx", ".glb", ".gltf", ".vrm", ".blend"}
_JSON_EXTS = {".json"}
_OUTPUT_FILE_NAMES = (
    "motion.bvh",
    "motion.fbx",
    "motion_edited.bvh",
    "motion_edited.fbx",
    "camera.json",
    "scene.json",
    "mask.mp4",
    "plan.json",
)


def validate_safe_component(name: object, what: str, *, max_len: int = SAFE_NAME_MAX) -> str:
    """Accept only a single safe folder/file component (no traversal, devices or reserved names)."""
    if not isinstance(name, str):
        raise ToolError(f"Invalid {what}: must be a string.")
    if not name or len(name) > max_len:
        raise ToolError(f"Invalid {what}: length must be between 1 and {max_len} characters.")
    if name in (".", ".."):
        raise ToolError(f"Invalid {what}: '.' and '..' are not allowed.")
    if name != name.strip() or name.endswith("."):
        raise ToolError(f"Invalid {what}: leading/trailing spaces or trailing dots are not allowed.")
    if name.startswith("."):
        raise ToolError(f"Invalid {what}: hidden names starting with '.' are not allowed.")
    for ch in name:
        if ch in _INVALID_NAME_CHARS:
            raise ToolError(f"Invalid {what}: contains a forbidden path or reserved character.")
        if ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch).startswith("C"):
            raise ToolError(f"Invalid {what}: contains a control character.")
    base = name.split(".", 1)[0].rstrip(" .").upper()
    if base in _WINDOWS_RESERVED:
        raise ToolError(f"Invalid {what}: '{base}' is a reserved Windows device name.")
    return name


def _strip_safe_edges(name: str) -> str:
    """Strip all Unicode whitespace and dots from both ends."""
    start, end = 0, len(name)
    while start < end and (name[start].isspace() or name[start] == "."):
        start += 1
    while end > start and (name[end - 1].isspace() or name[end - 1] == "."):
        end -= 1
    return name[start:end]


def _sanitize_component(raw: object, default: str, *, max_len: int = SAFE_NAME_MAX) -> str:
    text = unicodedata.normalize("NFC", str(raw or ""))
    text = "".join(" " if ch.isspace() else ch for ch in text)
    cleaned = []
    for ch in text:
        if ch in _INVALID_NAME_CHARS or ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch).startswith("C"):
            cleaned.append("_")
        else:
            cleaned.append(ch)
    name = _strip_safe_edges("".join(cleaned))
    if not name:
        name = _strip_safe_edges(str(default or "")) or "video"

    def _fix(name: str) -> str:
        name = _strip_safe_edges(name[:max_len])
        if not name:
            return _strip_safe_edges(str(default or ""))[:max_len] or "video"
        if name.startswith("."):
            name = "_" + name.lstrip(".")
        if name in (".", ".."):
            name = "_" + name
        base = name.split(".", 1)[0].rstrip(" .").upper()
        if base in _WINDOWS_RESERVED:
            name = "_" + name
        return _strip_safe_edges(name[:max_len])

    for _ in range(4):
        fixed = _fix(name)
        if fixed == name:
            break
        name = fixed
    name = _fix(name)
    # Guarantee parity with validate_safe_component even for pathological input.
    if not name or name in (".", "..") or name.startswith(".") or name != name.strip() or name.endswith("."):
        name = "video"
    if name.split(".", 1)[0].rstrip(" .").upper() in _WINDOWS_RESERVED:
        name = "_" + name
    return name


def _norm(path: Path) -> str | None:
    """Canonical normalized path, or None when the path cannot be resolved (fail closed)."""
    try:
        resolved = resolve_path_normalized(Path(path))
    except (OSError, RuntimeError, ValueError):
        return None
    return canonical_path_text(resolved)


class _PathInspectionError(Exception):
    """Non-ENOENT error while inspecting whether a path exists."""


def _lstat_exists(path: Path) -> bool:
    """True if ``path`` exists or is a dangling symlink; False only on FileNotFoundError."""
    try:
        os.lstat(str(path))
        return True
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        raise _PathInspectionError(str(exc)) from None


def _path_exists_or_link(path: Path) -> bool:
    """True if ``path`` exists or is a dangling symlink; fail closed on other errors."""
    try:
        return _lstat_exists(path)
    except _PathInspectionError:
        return True


def _path_exists_or_link_checked(path: Path) -> bool:
    """Like ``_path_exists_or_link`` but rejects (ToolError) on non-ENOENT errors."""
    try:
        return _lstat_exists(path)
    except _PathInspectionError as exc:
        raise ToolError(f"Could not inspect path: {exc}") from None


def _contained(path: Path, root: Path, *, allow_equal: bool = False) -> bool:
    child = _norm(path)
    parent = _norm(root)
    if child is None or parent is None:
        return False
    if child == parent:
        return allow_equal
    prefix = parent.rstrip("\\/") + os.sep
    return child.startswith(prefix)


def _same_file(first: Path, second: Path) -> bool:
    try:
        if first.exists() and second.exists() and os.path.samefile(first, second):
            return True
    except OSError:
        pass
    first_norm = _norm(first)
    second_norm = _norm(second)
    if first_norm is None or second_norm is None:
        return True  # fail closed: unresolvable paths are treated as conflicting
    return first_norm == second_norm


def _plain(value: Any) -> Any:
    """Convert NumPy scalars/arrays and non-finite floats into JSON-safe Python values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if hasattr(value, "item"):
        try:
            return _plain(value.item())
        except Exception:
            pass
    return str(value)


def _round_list(values: Any, digits: int = 3) -> list[float]:
    seq = value_to_list(values)
    out = []
    for item in seq:
        try:
            number = float(item)
        except (TypeError, ValueError):
            out.append(None)  # type: ignore[arg-type]
            continue
        out.append(round(number, digits) if math.isfinite(number) else None)  # type: ignore[arg-type]
    return out


def value_to_list(values: Any) -> list[Any]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        return list(values)
    return [values]


def _friendly_error(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or type(exc).__name__


@functools.lru_cache(maxsize=1)
def _cli_options() -> frozenset[str]:
    try:
        from camera_flux.cli import build_parser

        options: set[str] = set()
        for action in build_parser()._actions:
            options.update(getattr(action, "option_strings", ()))
        return frozenset(options)
    except Exception:
        return frozenset()


@functools.lru_cache(maxsize=1)
def _retarget_signature() -> tuple[bool, bool, bool]:
    """(supports_preset, supports_in_place, supports_simplify) for apply_to_character."""
    try:
        from camera_flux import retarget

        params = inspect.signature(retarget.apply_to_character).parameters
        return ("preset" in params, "in_place" in params, "simplify" in params)
    except Exception:
        return (False, False, False)


def resolve_input_file(
    ctx: ToolContext,
    raw: object,
    what: str,
    *,
    extensions: set[str] | None = None,
) -> Path:
    """Validate an input file path (regular file, extension, optional --allow-root confinement)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError(f"Invalid {what} path: must be a non-empty string.")
    if len(raw) > 4096:
        raise ToolError(f"Invalid {what} path: too long.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ToolError(f"Invalid {what} path: contains a control character.")
    try:
        path = Path(raw)
    except (OSError, ValueError) as exc:
        raise ToolError(f"Invalid {what} path: {exc}") from None
    try:
        exists = path.exists()
    except (OSError, ValueError) as exc:
        raise ToolError(f"Invalid {what} path: {exc}") from None
    if not exists:
        raise ToolError(f"{what} file not found: {raw}")
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if not is_file:
        raise ToolError(f"{what} path is not a regular file: {raw}")
    try:
        resolved = resolve_path_normalized(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolError(f"Could not resolve {what} path: {exc}") from None
    if extensions is not None:
        suffix = resolved.suffix.lower()
        if suffix not in extensions:
            allowed = ", ".join(sorted(extensions))
            raise ToolError(f"Unsupported {what} file type {suffix or '(none)'!r}. Allowed: {allowed}.")
    if ctx.allow_roots:
        allowed_roots = tuple(ctx.allow_roots)
        if not any(_contained(resolved, root, allow_equal=False) for root in allowed_roots):
            raise ToolError(
                f"{what} path is outside the allowed directories configured with --allow-root: {raw}"
            )
    return resolved


def _resolve_result_folder(ctx: ToolContext, result_id: object) -> Path:
    name = validate_safe_component(result_id, "result_id")
    root = ctx.output_root
    expected = root / name
    folder = root / name
    if not _contained(folder, ctx.output_root, allow_equal=False):
        raise ToolError("Invalid result_id: path escapes the output folder.")
    normalized_folder = _norm(folder)
    normalized_expected = _norm(expected)
    if (
        normalized_folder is None
        or normalized_expected is None
        or normalized_folder != normalized_expected
    ):
        raise ToolError("Invalid result_id: result folder must be a direct child of the output folder.")
    try:
        exists = folder.exists()
        is_dir = folder.is_dir() if exists else False
    except (OSError, RuntimeError) as exc:
        raise ToolError(f"Could not inspect result '{name}': {exc}") from None
    if not exists:
        raise ToolError(f"Result not found: {name}")
    if not is_dir:
        raise ToolError(f"Result is not a folder: {name}")
    return expected


def _new_output_folder(ctx: ToolContext, output_name: str) -> Path:
    root = ctx.output_root
    target = root / output_name
    if not _contained(target, root, allow_equal=False):
        raise ToolError("Invalid output_name: output folder escapes the output root.")
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(f"Could not create output folder root: {exc}") from None
    if _path_exists_or_link_checked(target):
        raise ToolError(f"Output folder already exists: {output_name}")
    if ctx.jobs.is_folder_active(target):
        raise ToolError(f"Output folder is in use by a running job: {output_name}")
    return target


def _unique_default_folder(ctx: ToolContext, base: str) -> tuple[str, Path]:
    root = ctx.output_root
    candidate = base
    index = 2
    while True:
        target = root / candidate
        if not _path_exists_or_link_checked(target) and not ctx.jobs.is_folder_active(target):
            return candidate, target
        suffix = f" ({index})"
        candidate = base[: max(1, SAFE_NAME_MAX - len(suffix))].rstrip(" .") + suffix
        index += 1


def _ensure_not_busy(ctx: ToolContext, folder: Path) -> None:
    if ctx.jobs.is_folder_active(folder):
        raise ToolError(
            "Another job is currently writing to this result folder. Wait for it to finish or cancel it."
        )


def _format_number(value: float) -> str:
    return format(float(value), ".12g")


def _strict_bool_arg(args: dict[str, Any], key: str, default: bool = False) -> bool:
    value = args.get(key, default)
    if not isinstance(value, bool):
        raise ToolError(f"{key} must be true or false.")
    return value


def _strict_range_number(value: object, what: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"{what} must be a finite number from {minimum} to {maximum}.")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ToolError(f"{what} must be a finite number from {minimum} to {maximum}.") from None
    if not math.isfinite(number):
        raise ToolError(f"{what} must be a finite number from {minimum} to {maximum}.")
    if number < minimum or number > maximum:
        raise ToolError(f"{what} must be between {minimum} and {maximum}.")
    return number


def _strict_nonneg_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ToolError(f"{what} must be a non-negative integer.")
    return int(value)


def _strict_number_array(value: object, length: int, what: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ToolError(f"{what} must be an array of {length} finite numbers.")
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ToolError(f"{what} must be an array of {length} finite numbers.")
        try:
            number = float(item)
        except (OverflowError, TypeError, ValueError):
            raise ToolError(f"{what} must be an array of {length} finite numbers.") from None
        if not math.isfinite(number):
            raise ToolError(f"{what} must be an array of {length} finite numbers.")
        out.append(number)
    return out


_FRAME_KEY_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
_GUIDE_EFFECTORS = ("LeftHand", "RightHand", "LeftFoot", "RightFoot")


def _strict_frame_keyed_object(value: object, what: str) -> dict[int, Any]:
    if not isinstance(value, dict):
        raise ToolError(f"{what} must be an object mapping frame indices to targets.")
    out: dict[int, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or len(key) > 12 or not _FRAME_KEY_RE.fullmatch(key):
            raise ToolError(
                f"Invalid {what} frame key: must be a non-negative integer string such as '10'."
            )
        try:
            frame = int(key)
        except ValueError:
            raise ToolError(
                f"Invalid {what} frame key: must be a non-negative integer string such as '10'."
            ) from None
        if frame in out:
            raise ToolError(f"Duplicate {what} frame index: {frame}.")
        out[frame] = item
    return out


def _parse_effectors(raw: object) -> dict[int, dict[str, list[float]]] | None:
    if raw is None:
        return None
    frames = _strict_frame_keyed_object(raw, "effectors")
    out: dict[int, dict[str, list[float]]] = {}
    for frame, targets in frames.items():
        if not isinstance(targets, dict):
            raise ToolError("effectors values must be objects mapping joint names to [x, y, z] targets.")
        slot: dict[str, list[float]] = {}
        for joint, target in targets.items():
            if not isinstance(joint, str) or joint not in _GUIDE_EFFECTORS:
                raise ToolError(
                    f"effectors joint must be one of {', '.join(_GUIDE_EFFECTORS)}."
                )
            slot[joint] = _strict_number_array(target, 3, f"effectors {joint} target")
        out[frame] = slot
    return out


def _parse_waypoints(raw: object) -> dict[int, list[float]] | None:
    if raw is None:
        return None
    frames = _strict_frame_keyed_object(raw, "waypoints")
    out: dict[int, list[float]] = {}
    for frame, target in frames.items():
        out[frame] = _strict_number_array(target, 2, "waypoints target")
    return out


def _is_link_or_junction(path: object) -> bool:
    """True for symlinks and Windows directory junctions (fails closed on inspection errors)."""
    text = str(path)
    try:
        if os.path.islink(text):
            return True
        isjunction = getattr(os.path, "isjunction", None)
        if callable(isjunction) and isjunction(text):
            return True
    except OSError:
        return True
    return False


def _resolve_assets_dir(ctx: ToolContext, raw: object) -> Path | None:
    """Validate an existing confined directory for showcase assets (no links, junctions or escapes)."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("Invalid assets_dir path: must be a non-empty string.")
    if len(raw) > 4096:
        raise ToolError("Invalid assets_dir path: too long.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ToolError("Invalid assets_dir path: contains a control character.")
    try:
        path = Path(raw)
    except (OSError, ValueError) as exc:
        raise ToolError(f"Invalid assets_dir path: {exc}") from None
    if not _path_exists_or_link_checked(path):
        raise ToolError(f"assets_dir folder not found: {raw}")
    try:
        if _is_link_or_junction(path):
            raise ToolError("Invalid assets_dir path: symbolic links and junctions are not allowed.")
        is_dir = path.is_dir()
    except OSError as exc:
        raise ToolError(f"Invalid assets_dir path: {exc}") from None
    if not is_dir:
        raise ToolError(f"assets_dir path is not a directory: {raw}")
    try:
        resolved = resolve_path_normalized(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolError(f"Could not resolve assets_dir path: {exc}") from None
    allowed_roots = (ctx.output_root, *ctx.allow_roots)
    matched_root: Path | None = None
    for root in allowed_roots:
        if _contained(resolved, root, allow_equal=True):
            matched_root = root
            break
    if matched_root is None:
        if ctx.allow_roots:
            raise ToolError(
                "assets_dir path is outside the allowed directories (output_root or --allow-root): " + raw
            )
        raise ToolError("assets_dir path must be inside the output root: " + raw)
    root_norm = _norm(matched_root)
    current = Path(os.path.abspath(str(path)))
    while True:
        try:
            if _is_link_or_junction(current):
                raise ToolError("Invalid assets_dir path: symbolic links and junctions are not allowed.")
        except OSError as exc:
            raise ToolError(f"Invalid assets_dir path: {exc}") from None
        if root_norm is not None and _norm(current) == root_norm:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent
    return resolved


# ---------------------------------------------------------------------------
# JSON Schema validation
# ---------------------------------------------------------------------------


def _is_finite_representable_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _matches_type(kind: str, value: Any) -> bool:
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool) and _is_finite_representable_number(value)
    if kind == "number":
        return _is_finite_representable_number(value)
    if kind == "null":
        return value is None
    if kind == "array":
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, dict)
    return False


def _validate_value(schema: dict[str, Any], value: Any, where: str) -> None:
    if "anyOf" in schema:
        last_error: InvalidParamsError | None = None
        for sub in schema["anyOf"]:
            try:
                _validate_value(sub, value, where)
                return
            except InvalidParamsError as exc:
                last_error = exc
        raise last_error or InvalidParamsError(f"Invalid params: {where} does not match the schema.")
    types = schema.get("type")
    if types is not None:
        allowed = [types] if isinstance(types, str) else list(types)
        if not any(_matches_type(kind, value) for kind in allowed):
            raise InvalidParamsError(
                f"Invalid params: {where} must be of type {' or '.join(allowed)}."
            )
    if "enum" in schema and value not in schema["enum"]:
        raise InvalidParamsError(f"Invalid params: {where} must be one of {schema['enum']}.")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise InvalidParamsError(f"Invalid params: {where} is too short.")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise InvalidParamsError(f"Invalid params: {where} is too long.")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            raise InvalidParamsError(f"Invalid params: {where} must be a finite number.") from None
        if not math.isfinite(number):
            raise InvalidParamsError(f"Invalid params: {where} must be a finite number.")
        if "minimum" in schema and number < float(schema["minimum"]):
            raise InvalidParamsError(f"Invalid params: {where} must be at least {schema['minimum']}.")
        if "maximum" in schema and number > float(schema["maximum"]):
            raise InvalidParamsError(f"Invalid params: {where} must be at most {schema['maximum']}.")
        if "exclusiveMinimum" in schema and number <= float(schema["exclusiveMinimum"]):
            raise InvalidParamsError(
                f"Invalid params: {where} must be greater than {schema['exclusiveMinimum']}."
            )
        if "exclusiveMaximum" in schema and number >= float(schema["exclusiveMaximum"]):
            raise InvalidParamsError(
                f"Invalid params: {where} must be less than {schema['exclusiveMaximum']}."
            )
    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            raise InvalidParamsError(f"Invalid params: {where} needs at least {schema['minItems']} item(s).")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise InvalidParamsError(f"Invalid params: {where} allows at most {schema['maxItems']} item(s).")
        if isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                _validate_value(schema["items"], item, f"{where}[{index}]")
    if isinstance(value, dict) and (
        schema.get("type") == "object" or "properties" in schema or "required" in schema
    ):
        _validate_object(schema, value, where)


def _validate_object(schema: dict[str, Any], value: Any, where: str) -> None:
    if not isinstance(value, dict):
        raise InvalidParamsError(f"Invalid params: {where} must be an object.")
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    for key in required:
        if key not in value:
            raise InvalidParamsError(f"Invalid params: missing required argument '{key}'.")
    if schema.get("additionalProperties", True) is False:
        extra = sorted(set(value) - set(props))
        if extra:
            raise InvalidParamsError(f"Invalid params: unknown argument(s): {', '.join(extra)}.")
    for key, item in value.items():
        if key in props and isinstance(props[key], dict):
            _validate_value(props[key], item, f"{where}.{key}")


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    _validate_object(schema, arguments, "arguments")


# ---------------------------------------------------------------------------
# Schema builders
# ---------------------------------------------------------------------------

_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_NUM = {"type": "number"}
_INT = {"type": "integer"}
_NULLABLE_STR = {"type": ["string", "null"]}
_NULLABLE_NUM = {"type": ["number", "null"]}


def _object(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required or []),
        "additionalProperties": False,
    }


def _prop(base: dict[str, Any], description: str, **extra: Any) -> dict[str, Any]:
    out = dict(base)
    out["description"] = description
    out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def _result_helpers():
    from camera_flux.ui._results import (
        bvh_header,
        inside,
        load_project,
        project_signature,
        result_folders,
        scan_files,
    )

    return bvh_header, inside, load_project, project_signature, result_folders, scan_files


def tool_list_results(ctx: ToolContext, args: dict[str, Any]) -> list[dict[str, object]]:
    del args
    bvh_header, inside, load_project, project_signature, result_folders, scan_files = _result_helpers()
    found: list[tuple[float, str, dict[str, object]]] = []
    for folder in result_folders(ctx.output_root):
        if ctx.jobs.is_folder_active(folder):
            continue
        header = bvh_header(inside(folder, "motion.bvh"))
        if header is None:
            continue
        frames, fps = header
        try:
            stat = folder.stat()
        except OSError:
            continue
        created = float(getattr(stat, "st_birthtime", stat.st_ctime))
        editable = project_signature(folder) is not None and load_project(folder) is not None
        has_scene = inside(folder, "scene.json") is not None
        seconds = round(frames / fps, 2) if fps > 0 else 0.0
        entry: dict[str, object] = {
            "id": folder.name,
            "frames": int(frames),
            "fps": float(fps),
            "seconds": float(seconds),
            "editable": bool(editable),
            "has_scene": bool(has_scene),
            "files": scan_files(folder),
        }
        found.append((created, folder.name, entry))
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [entry for _, _, entry in found]


def tool_inspect_video(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    video = resolve_input_file(ctx, args.get("video"), "video")
    try:
        import cv2

        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    except Exception as exc:
        raise ToolError(f"Cannot probe video: {exc}") from None
    try:
        if not cap.isOpened():
            raise ToolError("Cannot open video file. Check that it is a valid video in a supported format.")
        try:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        except Exception:
            pass
        if not cap.grab():
            raise ToolError("Video file contains no readable frames.")
        width = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
        height = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS))
        fps = fps_raw if math.isfinite(fps_raw) and fps_raw > 0.0 else 0.0
        count_raw = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = int(round(count_raw)) if math.isfinite(count_raw) and count_raw > 0 else 0
    finally:
        try:
            cap.release()
        except Exception:
            pass
    try:
        size_bytes = video.stat().st_size
    except OSError as exc:
        raise ToolError(f"Could not read video file size: {exc}") from None
    duration_s = round(frame_count / fps, 3) if fps > 0 and frame_count > 0 else 0.0
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3) if fps else 0.0,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "size_bytes": int(size_bytes),
    }


def tool_start_extract(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    video = resolve_input_file(ctx, args.get("video"), "video")
    start = args.get("start", 0.0)
    if isinstance(start, bool) or not isinstance(start, (int, float)) or not math.isfinite(start) or start < 0.0:
        raise ToolError("start must be a non-negative finite number of seconds.")
    duration = args.get("duration")
    if duration is not None:
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration <= 0.0
        ):
            raise ToolError("duration must be a positive finite number of seconds or null.")
        duration = float(duration)
    camera = str(args.get("camera", "auto"))
    if camera not in ("auto", "still", "moving"):
        raise ToolError("camera must be one of auto, still or moving.")
    fill = bool(args.get("fill", True))
    refine = bool(args.get("refine", True))
    scene = bool(args.get("scene", True))
    smooth_raw = args.get("smooth")
    if smooth_raw is None:
        smooth = None
    else:
        smooth = _strict_range_number(smooth_raw, "smooth", 0.0, 1.0)
    simplify = _strict_range_number(args.get("simplify", 0.0), "simplify", 0.0, 1.0)
    depth_scene = _strict_bool_arg(args, "depth_scene", False)
    if depth_scene and not scene:
        raise ToolError("depth_scene=true requires scene=true.")
    scene_file_raw = args.get("scene_file")
    scene_file = None
    if scene_file_raw is not None:
        if not scene:
            raise ToolError("Use either scene_file or scene=false, not both.")
        scene_file = resolve_input_file(ctx, scene_file_raw, "scene", extensions=_JSON_EXTS)
    character_raw = args.get("character")
    character = None
    if character_raw is not None:
        character = resolve_input_file(ctx, character_raw, "character", extensions=_CHARACTER_EXTS)
    preset = str(args.get("preset", "blender"))
    if preset not in ("blender", "unity", "unreal"):
        raise ToolError("preset must be one of blender, unity or unreal.")
    in_place = bool(args.get("in_place", False))
    loop = bool(args.get("loop", False))
    yes = bool(args.get("yes", False))

    cli_options = _cli_options()
    if character is not None and "--character" not in cli_options:
        raise ToolError("This build of camera-flux does not support --character on main.py yet.")
    if preset != "blender" and "--preset" not in cli_options:
        raise ToolError(f"This build of camera-flux does not support preset={preset!r} yet.")
    if in_place and "--in-place" not in cli_options:
        raise ToolError("This build of camera-flux does not support in_place=true yet.")
    if loop and "--loop" not in cli_options:
        raise ToolError("This build of camera-flux does not support loop=true yet.")

    output_name_raw = args.get("output_name")
    if output_name_raw is None:
        base = _sanitize_component(Path(video.name).stem, "video")
        output_name, target = _unique_default_folder(ctx, base)
        if not _contained(target, ctx.output_root, allow_equal=False):
            raise ToolError("Invalid derived output folder.")
    else:
        output_name = validate_safe_component(output_name_raw, "output_name")
        target = _new_output_folder(ctx, output_name)

    protected = [video] + ([character] if character is not None else [])
    if _same_file(target, video) or (character is not None and _same_file(target, character)):
        raise ToolError("Output folder would overwrite the input video or character file.")
    for source in protected:
        for name in (*_OUTPUT_FILE_NAMES, "preview.mp4"):
            candidate = target / name
            if _same_file(candidate, source):
                raise ToolError("An output file would overwrite an input video or character file. Choose another output_name.")

    try:
        ctx.output_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(f"Could not create output folder root: {exc}") from None

    cmd: list[str] = [
        sys.executable,
        str(ctx.repo_root / "main.py"),
        str(video),
        "-o",
        str(target),
        "--camera",
        camera,
        "--progress-json",
        "--preview",
    ]
    if float(start) != 0.0:
        cmd.extend(["--start", _format_number(float(start))])
    if duration is not None:
        cmd.extend(["--duration", _format_number(duration)])
    if not fill:
        cmd.append("--no-fill")
    if not refine:
        cmd.append("--no-refine")
    if not scene:
        cmd.append("--no-scene")
    if scene_file is not None:
        cmd.extend(["--scene", str(scene_file)])
    if smooth is not None:
        cmd.extend(["--smooth", _format_number(smooth)])
    if simplify > 0.0:
        cmd.extend(["--simplify", _format_number(simplify)])
    if depth_scene:
        cmd.append("--depth-scene")
    if character is not None:
        cmd.extend(["--character", str(character)])
    if preset != "blender":
        cmd.extend(["--preset", preset])
    if in_place:
        cmd.append("--in-place")
    if loop:
        cmd.append("--loop")
    if yes:
        cmd.append("--yes")
    if ctx.blender is not None and "--blender" in cli_options:
        cmd.extend(["--blender", str(Path(ctx.blender))])

    try:
        snapshot = ctx.jobs.start_job(
            kind="extract",
            cmd=cmd,
            output_dir=target,
            gpu=True,
            require_done_event=True,
        )
    except (JobBusyError, JobError) as exc:
        raise ToolError(str(exc)) from None
    snapshot["output_name"] = output_name
    return snapshot


def _job_id_arg(args: dict[str, Any], key: str = "job_id") -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value or len(value) > 128:
        raise ToolError(f"Invalid {key}.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ToolError(f"Invalid {key}.")
    return value


def tool_job_status(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    job_id = _job_id_arg(args)
    try:
        return ctx.jobs.status(job_id)
    except JobNotFoundError as exc:
        raise ToolError(str(exc)) from None


def tool_cancel_job(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    job_id = _job_id_arg(args)
    try:
        return ctx.jobs.cancel(job_id)
    except JobNotFoundError as exc:
        raise ToolError(str(exc)) from None


def tool_inspect_result(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    folder = _resolve_result_folder(ctx, args.get("result_id"))
    bvh_header, inside, load_project, _project_signature, _result_folders, scan_files = _result_helpers()
    header = bvh_header(inside(folder, "motion.bvh"))
    if header is None:
        raise ToolError(f"Result '{folder.name}' has no readable motion.bvh.")
    frames, fps = header

    project = load_project(folder)
    motion = None
    quality_value: float | None = None
    likeness_value: dict[str, float] | None = None
    project_info: dict[str, object] | None = None
    undo_depth = 0
    if project is not None:
        try:
            from camera_flux.project import summarize

            info = summarize(project)
            layers = _plain(info.get("layers", []))
            edits = _plain(info.get("edits", []))
        except Exception:
            layers, edits = [], []
        scores = getattr(project, "scores", {}) or {}
        if isinstance(scores, dict):
            raw_quality = scores.get("quality")
            if isinstance(raw_quality, (int, float)) and not isinstance(raw_quality, bool) and math.isfinite(raw_quality):
                quality_value = round(float(raw_quality), 1)
            raw_likeness = scores.get("likeness")
            if isinstance(raw_likeness, dict):
                try:
                    likeness_value = {
                        "total": round(float(raw_likeness["total"]), 1),
                        "coverage": round(float(raw_likeness["coverage"]), 3),
                    }
                except (KeyError, TypeError, ValueError):
                    likeness_value = None
        try:
            motion = project.motion()
        except Exception:
            motion = None
        undo_stack = getattr(project, "undo_stack", None)
        if isinstance(undo_stack, (list, tuple)):
            undo_depth = len(undo_stack)
        project_info = {"layers": layers, "edits": edits, "undo_depth": int(undo_depth)}

    if motion is None:
        try:
            from camera_flux.quality import read_bvh

            bvh_path = inside(folder, "motion.bvh")
            if bvh_path is not None:
                motion = read_bvh(bvh_path)
        except Exception:
            motion = None

    if quality_value is None and motion is not None:
        try:
            from camera_flux import quality as quality_module

            scene_obj = None
            if project is not None:
                scene_obj = getattr(project, "scene", None)
            quality_value = round(float(quality_module.measure(motion, scene=scene_obj).total), 1)
        except Exception:
            quality_value = None

    scene_info: dict[str, object] | None = None
    scene_path = inside(folder, "scene.json")
    if scene_path is not None:
        try:
            from camera_flux.scene import read_scene_json, scene_contact_error

            scene_obj = read_scene_json(scene_path)
            surfaces = [
                {
                    "id": surface.id,
                    "kind": surface.kind,
                    "center": _round_list(surface.center),
                    "normal": _round_list(surface.normal),
                    "size": _round_list(surface.size),
                    "confidence": round(float(surface.confidence), 3),
                }
                for surface in scene_obj.surfaces
            ]
            contacts = [
                {
                    "joint": contact.joint,
                    "start": int(contact.start),
                    "end": int(contact.end),
                    "surface_id": contact.surface_id,
                    "source": contact.source,
                    "point": _round_list(contact.point),
                }
                for contact in scene_obj.contacts
            ]
            diagnostics = None
            if motion is not None:
                diagnostics = {
                    str(key): round(float(value), 3)
                    for key, value in scene_contact_error(motion, scene_obj).items()
                }
            scene_info = {"surfaces": surfaces, "contacts": contacts, "diagnostics": diagnostics}
        except Exception as exc:
            scene_info = {"error": _friendly_error(exc)}

    camera_info: dict[str, object] | None = None
    camera_path = inside(folder, "camera.json")
    if camera_path is not None:
        try:
            camera_data = json.loads(camera_path.read_text(encoding="utf-8"))
            if isinstance(camera_data, dict):
                camera_info = {"moving": bool(camera_data.get("moving", False))}
        except Exception:
            camera_info = None

    return {
        "id": folder.name,
        "frames": int(frames),
        "fps": float(fps),
        "quality": quality_value,
        "likeness": likeness_value,
        "scene": scene_info,
        "camera": camera_info,
        "project": project_info,
        "files": scan_files(folder),
    }


def _extract_preview_sheets(preview_path: Path, max_sheets: int) -> list[tuple[list[int], bytes]]:
    """Make up to ``max_sheets`` compact JPEG contact sheets with numbered tiles."""
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        raise ToolError(f"Preview images need OpenCV and NumPy: {exc}") from None
    try:
        cap = cv2.VideoCapture(str(preview_path), cv2.CAP_FFMPEG)
    except Exception as exc:
        raise ToolError(f"Cannot open preview video: {exc}") from None
    if not cap.isOpened():
        raise ToolError("Cannot open the preview video. Run extraction with preview enabled to regenerate it.")
    total = 0
    fps = 30.0
    try:
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS))
        if math.isfinite(fps_raw) and fps_raw > 0:
            fps = fps_raw
        count_raw = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if math.isfinite(count_raw) and count_raw > 0:
            total = int(round(count_raw))
        if total <= 0:
            while cap.grab():
                total += 1
            cap.release()
            cap = cv2.VideoCapture(str(preview_path), cv2.CAP_FFMPEG)
            if not cap.isOpened():
                raise ToolError("Cannot reopen the preview video.")
        if total <= 0:
            raise ToolError("Preview video contains no readable frames.")
        max_tiles = 6
        wanted = min(total, max(1, max_sheets) * max_tiles)
        indices: list[int] = []
        for i in range(wanted):
            idx = 0 if wanted == 1 else int(round(i * (total - 1) / (wanted - 1)))
            if not indices or indices[-1] != idx:
                indices.append(idx)
        frames: dict[int, Any] = {}
        for idx in indices:
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            if ok and frame is not None:
                frames[int(idx)] = frame
        if len(frames) < len(indices):
            # Some codecs cannot seek reliably: one sequential pass fills the rest.
            missing = {idx for idx in indices if idx not in frames}
            try:
                cap.release()
                cap = cv2.VideoCapture(str(preview_path), cv2.CAP_FFMPEG)
                if cap.isOpened():
                    current = 0
                    last_wanted = max(missing) if missing else -1
                    while current <= last_wanted:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        if current in missing:
                            frames[current] = frame
                            if len(frames) >= len(indices):
                                break
                        current += 1
            except Exception:
                pass
        if not frames:
            raise ToolError("Could not read frames from the preview video.")
    finally:
        try:
            cap.release()
        except Exception:
            pass

    available = [idx for idx in indices if idx in frames]
    if not available:
        raise ToolError("Could not read frames from the preview video.")
    sheet_count = min(max(1, max_sheets), max(1, math.ceil(len(available) / 6)))
    groups: list[list[int]] = []
    base = len(available) // sheet_count
    remainder = len(available) % sheet_count
    pos = 0
    for sheet_index in range(sheet_count):
        size = base + (1 if sheet_index < remainder else 0)
        groups.append(available[pos : pos + size])
        pos += size

    tile_max_w, tile_max_h = 360, 220
    sheets: list[tuple[list[int], bytes]] = []
    for group in groups:
        if not group:
            continue
        prepared: list[tuple[int, Any, int, int]] = []
        cell_w, cell_h = 1, 1
        for idx in group:
            frame = frames[idx]
            height, width = frame.shape[:2]
            scale = min(1.0, tile_max_w / max(1, width), tile_max_h / max(1, height))
            tw = max(1, int(round(width * scale)))
            th = max(1, int(round(height * scale)))
            cell_w, cell_h = max(cell_w, tw), max(cell_h, th)
            prepared.append((idx, frame, tw, th))
        columns = min(3, len(prepared))
        rows = math.ceil(len(prepared) / columns)
        canvas = np.zeros((rows * cell_h, columns * cell_w, 3), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.4, min(1.0, cell_h / 420.0))
        thick = 1 if cell_h < 180 else 2
        bgr = (0, 0, 0)
        for i, (idx, frame, tw, th) in enumerate(prepared):
            tile = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            row, col = divmod(i, columns)
            y0, x0 = row * cell_h, col * cell_w
            canvas[y0 : y0 + th, x0 : x0 + tw] = tile
            label = str(idx)
            (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thick)
            cv2.rectangle(
                canvas,
                (x0, y0),
                (x0 + text_w + 8, y0 + text_h + baseline + 8),
                bgr,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (x0 + 4, y0 + text_h + 4),
                font,
                scale,
                (255, 255, 255),
                thick,
                cv2.LINE_AA,
            )
        ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise ToolError("A preview contact sheet could not be encoded.")
        sheets.append((list(group), bytes(buffer.tobytes())))
    return sheets


def tool_get_preview_sheets(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    # Must happen before any result lookup or frame reading: strict privacy switch.
    if ctx.no_images:
        raise ToolError(
            "Preview images are disabled by --no-images. Restart the MCP server without --no-images to use get_preview_sheets."
        )
    folder = _resolve_result_folder(ctx, args.get("result_id"))
    max_sheets = args.get("max_sheets", 2)
    if isinstance(max_sheets, bool) or not isinstance(max_sheets, int) or not 1 <= max_sheets <= 2:
        raise ToolError("max_sheets must be 1 or 2.")
    _bvh_header, inside, _load_project, _project_signature, _result_folders, _scan_files = _result_helpers()
    preview_path = inside(folder, ".preview", "preview.mp4")
    if preview_path is None:
        raise ToolError(
            f"No preview video was found for result '{folder.name}'. Run extraction with the preview video enabled "
            "(main.py --preview) to generate .preview/preview.mp4."
        )
    sheets = _extract_preview_sheets(preview_path, max_sheets)
    parts = []
    for number, (indices, _data) in enumerate(sheets, 1):
        parts.append(f"sheet {number}: frames {', '.join(str(i) for i in indices)}")
    caption = f"Preview contact sheets for result '{folder.name}' ({'; '.join(parts)})."
    content: list[dict[str, object]] = [{"type": "text", "text": caption}]
    for _indices, jpeg in sheets:
        content.append(
            {
                "type": "image",
                "data": base64.b64encode(jpeg).decode("ascii"),
                "mimeType": "image/jpeg",
            }
        )
    return ToolResult(content=content, is_error=False)


def _load_project_for_change(folder: Path):
    try:
        from camera_flux import project as project_module
    except Exception as exc:
        raise ToolError(f"Project support is not available: {exc}") from None
    try:
        projection = project_module.Project.load(folder)
    except Exception as exc:
        raise ToolError(_friendly_error(exc)) from None
    return project_module, projection


def _run_folder_operation(ctx: ToolContext, folder: Path, kind: str, work: Callable[[], Any]) -> Any:
    """Run ``work`` while atomically holding the result folder lock via the job manager."""
    try:
        _job_id, value = ctx.jobs.run_blocking(kind=kind, output_dir=folder, fn=work, gpu=False)
        return value
    except JobBusyError as exc:
        raise ToolError(str(exc)) from None
    except JobError as exc:
        raise ToolError(str(exc)) from None
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(_friendly_error(exc)) from None


def _fill_edit_defaults(edits: list[object]) -> list[object]:
    """Fill documented default fields for shorthand edit objects without dropping extra keys."""
    out: list[object] = []
    for item in edits:
        if not isinstance(item, dict):
            out.append(item)
            continue
        filled = dict(item)
        kind = filled.get("type")
        if kind == "loop":
            filled.setdefault("blend_frames", None)
        elif kind == "in_place":
            filled.setdefault("axes", "xz")
        elif kind == "style":
            filled.setdefault("energy", 1.0)
            filled.setdefault("lean", 0.0)
            filled.setdefault("arm_spread", 0.0)
            filled.setdefault("head_pitch", 0.0)
        elif kind == "speed":
            filled.setdefault("start", None)
            filled.setdefault("end", None)
        elif kind == "smooth":
            filled.setdefault("amount", 0.5)
            filled.setdefault("preserve_contacts", True)
        out.append(filled)
    return out


def _export_or_save(ctx: ToolContext, project_module, project, *, export: bool) -> list[Path]:
    try:
        if export:
            blender = ctx.find_blender()
            return list(project_module.export(project, blender, save=True))
        project.save()
        return []
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(_friendly_error(exc)) from None


def _edit_result_payload(
    ctx: ToolContext,
    project,
    folder: Path,
    written: list[Path],
    *,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    del ctx
    _bvh_header, _inside, _load_project, _project_signature, _result_folders, scan_files = _result_helpers()
    scores = getattr(project, "scores", {}) or {}
    quality = None
    likeness = None
    if isinstance(scores, dict):
        raw_quality = scores.get("quality")
        if isinstance(raw_quality, (int, float)) and not isinstance(raw_quality, bool) and math.isfinite(raw_quality):
            quality = round(float(raw_quality), 1)
        raw_likeness = scores.get("likeness")
        if isinstance(raw_likeness, dict):
            try:
                likeness = {
                    "total": round(float(raw_likeness["total"]), 1),
                    "coverage": round(float(raw_likeness["coverage"]), 3),
                }
            except (KeyError, TypeError, ValueError):
                likeness = None
    edits_summary: object = []
    layers_summary: object = []
    try:
        from camera_flux.project import summarize

        info = summarize(project)
        edits_summary = _plain(info.get("edits", []))
        layers_summary = _plain(info.get("layers", []))
    except Exception:
        edits_summary = _plain(getattr(project, "edits", []))
    loop_error: object = None
    try:
        from camera_flux import motion_ops as motion_ops_module

        motion = project.edited() if getattr(project, "edits", None) else project.motion()
        if hasattr(motion_ops_module, "loop_seam_error"):
            loop_error = _plain(motion_ops_module.loop_seam_error(motion))
    except Exception:
        loop_error = None
    payload: dict[str, object] = {
        "result_id": folder.name,
        "edits": edits_summary,
        "layers": layers_summary,
        "quality": quality,
        "likeness": likeness,
        "loop_seam_error": loop_error,
        "files": scan_files(folder),
        "written": [path.name for path in written],
    }
    if extra:
        payload.update(extra)
    return payload


def tool_edit_motion(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    folder = _resolve_result_folder(ctx, args.get("result_id"))
    edits = args.get("edits")
    if not isinstance(edits, list):
        raise ToolError("edits must be a list of edit objects.")
    edits = _fill_edit_defaults(edits)
    export = bool(args.get("export", True))

    def work():
        project_module, project = _load_project_for_change(folder)
        old_edits = list(getattr(project, "edits", []) or [])
        stack_before = getattr(project, "undo_stack", None)
        stack_snapshot = list(stack_before) if isinstance(stack_before, list) else None
        try:
            project_module.set_edits(project, edits)
        except Exception as exc:
            raise ToolError(_friendly_error(exc)) from None
        stack_after = getattr(project, "undo_stack", None)
        changed_by_set = (
            isinstance(stack_after, list)
            and stack_snapshot is not None
            and stack_after != stack_snapshot
        )
        if (
            isinstance(stack_after, list)
            and not changed_by_set
            and project.edits != old_edits
        ):
            stack_after.append(old_edits)
            if len(stack_after) > 20:
                del stack_after[:-20]
        written = _export_or_save(ctx, project_module, project, export=export)
        return _edit_result_payload(ctx, project, folder, written)

    return _run_folder_operation(ctx, folder, "edit", work)


def tool_undo_edit(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    folder = _resolve_result_folder(ctx, args.get("result_id"))
    export = bool(args.get("export", True))

    def work():
        project_module, project = _load_project_for_change(folder)
        method = getattr(project, "undo_edits", None)
        function = getattr(project_module, "undo_edits", None)
        if not callable(method) and not callable(function):
            raise ToolError(
                f"Nothing to undo for result '{folder.name}': this build of camera-flux does not keep undo history."
            )
        try:
            if callable(method):
                changed = method()
            else:
                changed = function(project)
        except Exception as exc:
            raise ToolError(_friendly_error(exc)) from None
        if not changed:
            raise ToolError(f"Nothing to undo for result '{folder.name}'.")
        written = _export_or_save(ctx, project_module, project, export=export)
        return _edit_result_payload(ctx, project, folder, written)

    return _run_folder_operation(ctx, folder, "undo", work)


def tool_choose_version(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    folder = _resolve_result_folder(ctx, args.get("result_id"))
    layer = args.get("layer")
    version = args.get("version")
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise ToolError("layer must be a non-negative integer.")
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise ToolError("version must be a non-negative integer.")
    export = bool(args.get("export", True))

    def work():
        project_module, project = _load_project_for_change(folder)
        try:
            project_module.choose(project, layer, version)
        except Exception as exc:
            raise ToolError(_friendly_error(exc)) from None
        written = _export_or_save(ctx, project_module, project, export=export)
        extra = {"layer": layer, "version": version}
        return _edit_result_payload(ctx, project, folder, written, extra=extra)

    return _run_folder_operation(ctx, folder, "choose", work)


def _compose_camera(folder: Path, motion):
    """Static camera for composed FBX export, read from the first source result when available."""
    del motion
    import numpy as np

    from camera_flux.types import Camera, default_intrinsics

    try:
        from camera_flux.ui._results import inside

        camera_path = inside(folder, "camera.json")
        if camera_path is not None:
            data = json.loads(camera_path.read_text(encoding="utf-8"))
            intrinsics = data.get("intrinsics")
            rotation = data.get("rotation")
            position = data.get("position")
            if intrinsics is not None and rotation is not None and position is not None:
                return Camera(
                    intrinsics=np.asarray(intrinsics, dtype=np.float64),
                    rotation=np.asarray(rotation, dtype=np.float64),
                    position=np.asarray(position, dtype=np.float64),
                )
    except Exception:
        pass
    width, height = 1920, 1080
    return Camera(
        default_intrinsics(width, height),
        np.diag([1.0, -1.0, -1.0]),
        np.asarray([0.0, 1.0, 4.0], dtype=np.float64),
    )


def tool_compose_motions(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    mode = args.get("mode")
    if mode not in ("extend", "join"):
        raise ToolError("mode must be 'extend' or 'join'.")
    raw_results = args.get("results")
    if not isinstance(raw_results, list) or not all(isinstance(item, str) for item in raw_results):
        raise ToolError("results must be a list of result_id strings.")
    if mode == "extend" and len(raw_results) != 1:
        raise ToolError("mode='extend' needs exactly one result_id.")
    if mode == "join" and len(raw_results) < 2:
        raise ToolError("mode='join' needs at least two result_ids.")
    before_s = args.get("before_s", 0.0)
    after_s = args.get("after_s", 0.0)
    transition_s = args.get("transition_s", 0.35)
    for label, value, upper in (
        ("before_s", before_s, 8.0),
        ("after_s", after_s, 8.0),
        ("transition_s", transition_s, None),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0.0
        ):
            raise ToolError(f"{label} must be a non-negative finite number.")
        if upper is not None and value > upper:
            raise ToolError(f"{label} must be at most {upper} seconds.")
    before_s = float(before_s)
    after_s = float(after_s)
    transition_s = float(transition_s)
    align_heading = bool(args.get("align_heading", True))
    use_ai = bool(args.get("use_ai", False))
    output_name = validate_safe_component(args.get("output_name"), "output_name")
    target = _new_output_folder(ctx, output_name)

    source_folders = [_resolve_result_folder(ctx, result_id) for result_id in raw_results]
    first_folder = source_folders[0]

    def work():
        try:
            from camera_flux import motion_ops
        except Exception:
            raise ToolError(
                "Motion composition is not available: camera_flux.motion_ops is not part of this build."
            ) from None
        try:
            from camera_flux.quality import read_bvh
            from camera_flux.export import write_bvh
        except Exception as exc:
            raise ToolError(f"Motion export support is not available: {exc}") from None
        _bvh_header, inside, _load_project, _project_signature, _result_folders, _scan_files = _result_helpers()
        motions = []
        for folder in source_folders:
            motion_path = inside(folder, "motion_edited.bvh") or inside(folder, "motion.bvh")
            if motion_path is None:
                raise ToolError(f"Result '{folder.name}' has no motion.bvh to compose.")
            try:
                motions.append(read_bvh(motion_path))
            except Exception as exc:
                raise ToolError(f"Could not read source motion: {_friendly_error(exc)}") from None
        weights = ctx.weights_dir if use_ai else None
        try:
            if mode == "extend":
                if not hasattr(motion_ops, "extend_motion"):
                    raise ToolError("camera_flux.motion_ops.extend_motion is not available.")
                out_motion = motion_ops.extend_motion(
                    motions[0],
                    before_s=before_s,
                    after_s=after_s,
                    weights_dir=weights,
                    seed=0,
                )
            else:
                if not hasattr(motion_ops, "join_motions"):
                    raise ToolError("camera_flux.motion_ops.join_motions is not available.")
                out_motion = motion_ops.join_motions(
                    motions,
                    transition_s=transition_s,
                    align_heading=align_heading,
                    weights_dir=weights,
                    seed=0,
                )
            created = False
            try:
                target.mkdir(parents=True, exist_ok=False)
                created = True
                written: list[Path] = []
                bvh_path = target / "motion.bvh"
                write_bvh(out_motion, bvh_path)
                written.append(bvh_path)
                warnings: list[str] = []
                blender = ctx.find_blender()
                if blender is not None:
                    try:
                        from camera_flux.export import write_fbx

                        camera = _compose_camera(first_folder, out_motion)
                        fbx_path = target / "motion.fbx"
                        write_fbx(out_motion, camera, fbx_path, blender)
                        written.append(fbx_path)
                    except Exception as exc:
                        warnings.append(f"FBX export skipped: {_friendly_error(exc)}")
                return out_motion, written, warnings, motion_ops
            except BaseException:
                if created:
                    import shutil

                    shutil.rmtree(target, ignore_errors=True)
                raise
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(_friendly_error(exc)) from None

    try:
        job_id, data = ctx.jobs.run_blocking(
            kind="compose",
            output_dir=target,
            fn=work,
            gpu=True,
            lock_folders=source_folders,
        )
    except JobError as exc:
        raise ToolError(str(exc)) from None
    except ToolError:
        raise
    out_motion, written, warnings, motion_ops = data
    frames = len(out_motion.rotations)
    fps = float(out_motion.fps)
    quality_value = None
    try:
        from camera_flux import quality as quality_module

        quality_value = round(float(quality_module.measure(out_motion).total), 1)
    except Exception:
        quality_value = None
    loop_error = None
    try:
        if hasattr(motion_ops, "loop_seam_error"):
            loop_error = _plain(motion_ops.loop_seam_error(out_motion))
    except Exception:
        loop_error = None
    _bvh_header, _inside, _load_project, _project_signature, _result_folders, scan_files = _result_helpers()
    return {
        "job_id": job_id,
        "state": "done",
        "mode": mode,
        "results": list(raw_results),
        "output_name": output_name,
        "output_dir": str(target),
        "frames": int(frames),
        "fps": fps,
        "seconds": round(frames / fps, 2) if fps > 0 else 0.0,
        "quality": quality_value,
        "loop_seam_error": loop_error,
        "files": [path.name for path in written],
        "file_details": scan_files(target),
        "warnings": warnings,
    }


def _unique_default_character_name(folder: Path, character_stem: str) -> str:
    base = _sanitize_component(character_stem, "character", max_len=SAFE_NAME_MAX - len("_motion.fbx"))
    stem = base + "_motion"
    candidate = f"{stem}.fbx"
    index = 2
    while True:
        if not _path_exists_or_link_checked(folder / candidate):
            return candidate
        suffix = f" ({index}).fbx"
        candidate = stem[: max(1, SAFE_NAME_MAX - len(suffix))].rstrip(" .") + suffix
        index += 1


def tool_apply_to_character(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    folder = _resolve_result_folder(ctx, args.get("result_id"))
    edited = bool(args.get("edited", False))
    _bvh_header, inside, _load_project, _project_signature, _result_folders, _scan_files = _result_helpers()
    motion_name = "motion_edited.bvh" if edited else "motion.bvh"
    motion_bvh = inside(folder, motion_name)
    if motion_bvh is None:
        if edited:
            raise ToolError(
                f"Result '{folder.name}' has no motion_edited.bvh. Add motion edits first or pass edited=false."
            )
        raise ToolError(f"Result '{folder.name}' has no motion.bvh.")
    character = resolve_input_file(ctx, args.get("character"), "character", extensions=_CHARACTER_EXTS)
    bone_map = None
    if args.get("bone_map") is not None:
        bone_map = resolve_input_file(ctx, args.get("bone_map"), "bone_map", extensions=_JSON_EXTS)
    preset = str(args.get("preset", "blender"))
    if preset not in ("blender", "unity", "unreal"):
        raise ToolError("preset must be one of blender, unity or unreal.")
    in_place = bool(args.get("in_place", False))
    with_mesh = bool(args.get("with_mesh", True))
    keep_heading = bool(args.get("keep_heading", False))
    simplify = _strict_range_number(args.get("simplify", 0.0), "simplify", 0.0, 1.0)
    supports_preset, supports_in_place, supports_simplify = _retarget_signature()
    if preset != "blender" and not supports_preset:
        raise ToolError(f"This build of camera_flux.retarget does not support preset={preset!r} yet.")
    if in_place and not supports_in_place:
        raise ToolError("This build of camera_flux.retarget does not support in_place=true yet.")
    if simplify > 0.0 and not supports_simplify:
        raise ToolError("This build of camera_flux.retarget does not support simplify yet.")

    out_name_raw = args.get("out_name")
    if out_name_raw is None:
        out_name = _unique_default_character_name(folder, character.stem)
    else:
        out_name = validate_safe_component(out_name_raw, "out_name")
        suffix = Path(out_name).suffix.lower()
        if suffix == "":
            if len(out_name) >= SAFE_NAME_MAX:
                out_name = out_name[: SAFE_NAME_MAX - len(".fbx")].rstrip(" .")
            out_name = out_name + ".fbx"
        elif suffix != ".fbx":
            raise ToolError("Invalid out_name: must end with .fbx.")
        validate_safe_component(out_name, "out_name")
    out_path = folder / out_name
    if not _contained(out_path, folder, allow_equal=False) or not _contained(out_path, ctx.output_root, allow_equal=False):
        raise ToolError("Invalid out_name: output path escapes the result folder.")
    try:
        actual = out_path.resolve()
        expected = folder.resolve() / out_name
        if canonical_path_text(actual) != canonical_path_text(expected):
            raise ToolError("Invalid out_name: output path must be a direct file in the result folder.")
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolError(f"Could not inspect output path: {exc}") from None
    protected = [motion_bvh, character] + ([bone_map] if bone_map is not None else [])
    for source in protected:
        if _same_file(out_path, source):
            raise ToolError(
                "Output file would overwrite an input file (motion, character or bone map). Choose another out_name."
            )
    if _path_exists_or_link_checked(out_path):
        raise ToolError(f"Output file already exists: {out_name}. Choose another out_name.")
    _ensure_not_busy(ctx, folder)

    blender = ctx.find_blender()
    if blender is None:
        raise ToolError(
            "Blender 4.5 or newer was not found. Install Blender or start the MCP server with --blender <path> "
            "to apply a motion to a character."
        )

    cmd: list[str] = [
        sys.executable,
        "-m",
        "camera_flux.retarget",
        str(motion_bvh),
        str(character),
        "-o",
        str(out_path),
        "--blender",
        str(blender),
    ]
    if bone_map is not None:
        cmd.extend(["--bones", str(bone_map)])
    if not with_mesh:
        cmd.append("--no-mesh")
    if keep_heading:
        cmd.append("--keep-heading")
    if preset != "blender":
        cmd.extend(["--preset", preset])
    if in_place:
        cmd.append("--in-place")
    if simplify > 0.0:
        cmd.extend(["--simplify", str(float(simplify))])

    try:
        snapshot = ctx.jobs.start_job(
            kind="retarget",
            cmd=cmd,
            output_dir=folder,
            gpu=False,
            expected_output=out_path,
            require_done_event=False,
            out_path=out_path,
        )
    except (JobBusyError, JobError) as exc:
        raise ToolError(str(exc)) from None
    return {
        "job_id": snapshot["job_id"],
        "state": snapshot["state"],
        "out_path": str(out_path),
    }


def tool_guide_motion(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    folder = _resolve_result_folder(ctx, args.get("result_id"))
    output_name = validate_safe_component(args.get("output_name"), "output_name")
    edited = _strict_bool_arg(args, "edited", False)
    use_ai = _strict_bool_arg(args, "use_ai", False)
    seed = _strict_nonneg_int(args.get("seed", 0), "seed")

    pin_raw = args.get("pin_frames", [])
    if pin_raw is None:
        pin_frames: list[int] = []
    else:
        if not isinstance(pin_raw, list):
            raise ToolError("pin_frames must be an array of non-negative integers.")
        pin_frames = [_strict_nonneg_int(item, "pin_frames item") for item in pin_raw]

    effectors = _parse_effectors(args.get("effectors"))
    waypoints = _parse_waypoints(args.get("waypoints"))

    edit_span_raw = args.get("edit_span")
    if edit_span_raw is None:
        edit_span = None
    else:
        if not isinstance(edit_span_raw, list) or len(edit_span_raw) != 2:
            raise ToolError("edit_span must be an array [start, end] of two non-negative integers.")
        span_start = _strict_nonneg_int(edit_span_raw[0], "edit_span start")
        span_end = _strict_nonneg_int(edit_span_raw[1], "edit_span end")
        if span_start >= span_end:
            raise ToolError("edit_span must satisfy start < end.")
        edit_span = (span_start, span_end)

    has_effectors = bool(effectors) and any(bool(targets) for targets in effectors.values())
    has_waypoints = bool(waypoints)
    if not pin_frames and not has_effectors and not has_waypoints:
        raise ToolError("Provide at least one constraint: pin_frames, effectors or waypoints.")

    target = _new_output_folder(ctx, output_name)
    if _same_file(target, folder):
        raise ToolError("Output folder would overwrite the source result folder.")

    motion_name = "motion_edited.bvh" if edited else "motion.bvh"

    def work():
        try:
            from camera_flux import motion_ops
        except Exception:
            raise ToolError(
                "Guided motion editing is not available: camera_flux.motion_ops is not part of this build."
            ) from None
        try:
            from camera_flux.export import write_bvh
            from camera_flux.quality import read_bvh
        except Exception as exc:
            raise ToolError(f"Motion export support is not available: {exc}") from None
        _bvh_header, inside, _load_project, _project_signature, _result_folders, _scan_files = _result_helpers()
        motion_path = inside(folder, motion_name)
        if motion_path is None:
            if edited:
                raise ToolError(
                    f"Result '{folder.name}' has no motion_edited.bvh. Add motion edits first or pass edited=false."
                )
            raise ToolError(f"Result '{folder.name}' has no motion.bvh.")
        try:
            motion = read_bvh(motion_path)
        except Exception as exc:
            raise ToolError(f"Could not read source motion: {_friendly_error(exc)}") from None
        if not hasattr(motion_ops, "guide_motion"):
            raise ToolError("camera_flux.motion_ops.guide_motion is not available.")
        weights = ctx.weights_dir if use_ai else None
        try:
            out_motion = motion_ops.guide_motion(
                motion,
                pin_frames=pin_frames,
                effectors=effectors,
                waypoints=waypoints,
                edit_span=edit_span,
                weights_dir=weights,
                seed=seed,
            )
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(_friendly_error(exc)) from None
        created = False
        try:
            target.mkdir(parents=True, exist_ok=False)
            created = True
            written: list[Path] = []
            bvh_path = target / "motion.bvh"
            write_bvh(out_motion, bvh_path)
            written.append(bvh_path)
            warnings: list[str] = []
            blender = ctx.find_blender()
            if blender is not None:
                try:
                    from camera_flux.export import write_fbx

                    camera = _compose_camera(folder, out_motion)
                    fbx_path = target / "motion.fbx"
                    write_fbx(out_motion, camera, fbx_path, blender)
                    written.append(fbx_path)
                except Exception as exc:
                    warnings.append(f"FBX export skipped: {_friendly_error(exc)}")
            return out_motion, written, warnings
        except BaseException:
            if created:
                shutil.rmtree(target, ignore_errors=True)
            raise

    try:
        job_id, data = ctx.jobs.run_blocking(
            kind="guide",
            output_dir=target,
            fn=work,
            gpu=use_ai,
            lock_folders=[folder],
        )
    except ToolError:
        raise
    except JobError as exc:
        raise ToolError(str(exc)) from None
    except Exception as exc:
        raise ToolError(_friendly_error(exc)) from None

    out_motion, written, warnings = data
    frames = len(out_motion.rotations)
    fps = float(out_motion.fps)
    quality_value = None
    try:
        from camera_flux import quality as quality_module

        quality_value = round(float(quality_module.measure(out_motion).total), 1)
    except Exception:
        quality_value = None
    _bvh_header, _inside, _load_project, _project_signature, _result_folders, scan_files = _result_helpers()
    return {
        "job_id": job_id,
        "state": "done",
        "result_id": folder.name,
        "output_name": output_name,
        "output_dir": str(target),
        "frames": int(frames),
        "fps": fps,
        "seconds": round(frames / fps, 2) if fps > 0 else 0.0,
        "quality": quality_value,
        "files": [path.name for path in written],
        "file_details": scan_files(target),
        "warnings": warnings,
    }


def tool_render_showcase(ctx: ToolContext, args: dict[str, Any]) -> dict[str, object]:
    folder = _resolve_result_folder(ctx, args.get("result_id"))
    out_name = validate_safe_component(args.get("out_name", "showcase"), "out_name")
    out_dir = folder / out_name
    if not _contained(out_dir, folder, allow_equal=False) or not _contained(
        out_dir, ctx.output_root, allow_equal=False
    ):
        raise ToolError("Invalid out_name: output folder escapes the result folder.")
    norm_folder = _norm(folder)
    norm_out = _norm(out_dir)
    if norm_folder is None or norm_out is None:
        raise ToolError("Invalid out_name: output folder could not be resolved.")
    if norm_out.rsplit(os.sep, 1)[0] != norm_folder.rstrip("\\/"):
        raise ToolError("Invalid out_name: output folder must be a direct child of the result folder.")
    if _path_exists_or_link_checked(out_dir):
        raise ToolError(f"Output folder already exists: {out_name}. Choose another out_name.")

    style = args.get("style", "studio")
    if not isinstance(style, str) or style not in ("studio", "rooftop", "outdoor"):
        raise ToolError("style must be one of studio, rooftop or outdoor.")

    frames_raw = args.get("frames")
    if frames_raw is None:
        frames = None
    else:
        if not isinstance(frames_raw, list) or not frames_raw:
            raise ToolError("frames must be a non-empty array of non-negative integers or null.")
        frames = [_strict_nonneg_int(item, "frames item") for item in frames_raw]

    render_video = _strict_bool_arg(args, "render_video", False)
    fetch_assets = _strict_bool_arg(args, "fetch_assets", False)

    character_raw = args.get("character_fbx")
    character_fbx = None
    if character_raw is not None:
        character_fbx = resolve_input_file(ctx, character_raw, "character_fbx", extensions={".fbx"})

    assets_dir = _resolve_assets_dir(ctx, args.get("assets_dir"))

    blender = ctx.find_blender()
    if blender is None:
        raise ToolError(
            "Blender 4.5 or newer was not found. Install Blender or start the MCP server with --blender <path> "
            "to render a showcase."
        )

    def work():
        try:
            from camera_flux.scene import showcase as showcase_module
        except Exception as exc:
            raise ToolError(f"Showcase rendering is not available: {_friendly_error(exc)}") from None
        if not hasattr(showcase_module, "render_showcase"):
            raise ToolError("camera_flux.scene.showcase.render_showcase is not available.")
        if _path_exists_or_link_checked(out_dir):
            raise ToolError(f"Output folder already exists: {out_name}. Choose another out_name.")
        try:
            return showcase_module.render_showcase(
                folder,
                out_dir,
                blender,
                character_fbx=character_fbx,
                style=style,
                frames=frames,
                render_video=render_video,
                assets_dir=assets_dir,
                fetch_assets=fetch_assets,
            )
        except ToolError:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise ToolError(_friendly_error(exc)) from None

    try:
        job_id, result = ctx.jobs.run_blocking(
            kind="showcase",
            output_dir=out_dir,
            fn=work,
            gpu=False,
            lock_folders=[folder],
        )
    except ToolError:
        raise
    except JobError as exc:
        raise ToolError(str(exc)) from None
    except Exception as exc:
        raise ToolError(_friendly_error(exc)) from None

    if not isinstance(result, dict):
        result = {}
    raw_images = result.get("images") or []
    images = [str(item) for item in raw_images] if isinstance(raw_images, list) else []
    raw_frames = result.get("frames")
    if isinstance(raw_frames, list) and all(
        isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in raw_frames
    ):
        payload_frames = [int(item) for item in raw_frames]
    else:
        payload_frames = []
        for item in images:
            match = re.fullmatch(r"showcase_hero_(\d+)\.png", Path(item).name)
            if match:
                payload_frames.append(int(match.group(1)))
        if not payload_frames and frames is not None:
            payload_frames = list(frames)
    result_style = result.get("style", style)
    raw_assets_used = result.get("assets_used", [])
    assets_used = [str(item) for item in raw_assets_used] if isinstance(raw_assets_used, list) else []
    blend_path = result.get("blend_path")
    sheet_path = result.get("sheet_path")
    video_path = result.get("video_path")
    return {
        "job_id": job_id,
        "state": "done",
        "result_id": folder.name,
        "out_dir": str(out_dir),
        "style": result_style if isinstance(result_style, str) else style,
        "blend": str(blend_path) if blend_path is not None else None,
        "images": images,
        "contact_sheet": str(sheet_path) if sheet_path is not None else None,
        "video": str(video_path) if video_path is not None else None,
        "frames": payload_frames,
        "assets_used": assets_used,
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


_EDIT_FORMS_DESCRIPTION = (
    "Closed list of edit objects (whole list replaces the current edits): "
    "{'type':'trim','start':int,'end':int} keep clip frames [start,end); "
    "{'type':'speed','factor':0.25-4.0,'start':int|null,'end':int|null} retime whole clip (start/end null) or span (defaults start=null,end=null); "
    "{'type':'mirror'} swap left and right; "
    "{'type':'jump_height','factor':0.5-1.5} scale jump arc; "
    "{'type':'soft_landing','amount':0.0-1.0} deeper knee bend after landing; "
    "{'type':'loop','blend_frames':int|null} close a seamless loop (default blend_frames=null auto ~0.25s); "
    "{'type':'in_place','axes':'xz'|'z'|'xyz'} remove horizontal root travel (default axes='xz'); "
    "{'type':'style','energy':0.5-1.5,'lean':-0.4..0.4,'arm_spread':-0.4..0.4,'head_pitch':-0.4..0.4} "
    "pose stylization (defaults energy=1.0, lean=0.0, arm_spread=0.0, head_pitch=0.0); "
    "{'type':'smooth','amount':0.0-1.0,'preserve_contacts':true|false} adaptive motion smoothing "
    "(defaults amount=0.5, preserve_contacts=true)."
)


def _tool_definitions() -> list[Tool]:
    edits_prop = {
        "type": "array",
        "items": {"type": "object", "description": _EDIT_FORMS_DESCRIPTION},
        "maxItems": 8,
        "description": _EDIT_FORMS_DESCRIPTION,
    }
    tools = [
        Tool(
            name="list_results",
            description="List finished camera-flux results in the output folder, newest first.",
            input_schema=_object({}),
            handler=tool_list_results,
        ),
        Tool(
            name="inspect_video",
            description="Probe a local video file (size, fps, frame count) without running any model or GPU work.",
            input_schema=_object(
                {
                    "video": _prop(_STR, "Path to a local video file (regular file)."),
                },
                ["video"],
            ),
            handler=tool_inspect_video,
        ),
        Tool(
            name="start_extract",
            description=(
                "Start extracting motion and actor matte from a video as an asynchronous managed job "
                "(one active GPU job at a time)."
            ),
            input_schema=_object(
                {
                    "video": _prop(_STR, "Path to a local video file (regular file)."),
                    "output_name": _prop(
                        _NULLABLE_STR,
                        "Safe folder name under the output root; omitted derives one from the video name.",
                    ),
                    "start": _prop(_NUM, "Start time in seconds.", minimum=0.0, default=0.0),
                    "duration": _prop(_NULLABLE_NUM, "Duration in seconds (null = to the end).", exclusiveMinimum=0.0),
                    "camera": _prop(
                        _STR,
                        "Camera mode: auto, still or moving.",
                        enum=["auto", "still", "moving"],
                        default="auto",
                    ),
                    "fill": _prop(_BOOL, "Fill hidden body parts with the motion model.", default=True),
                    "refine": _prop(_BOOL, "Refine motion against what the video showed.", default=True),
                    "scene": _prop(_BOOL, "Detect scene surfaces and contacts (false: floor only).", default=True),
                    "scene_file": _prop(_NULLABLE_STR, "Optional path to a scene.json to use instead of detection."),
                    "smooth": _prop(
                        {"type": ["number", "null"], "minimum": 0.0, "maximum": 1.0},
                        "Optional adaptive motion smoothing amount (0.0-1.0) applied after extraction.",
                        default=None,
                    ),
                    "simplify": _prop(
                        _NUM,
                        "Optional FBX keyframe reduction amount (0.0 = off, 1.0 = strongest).",
                        minimum=0.0,
                        maximum=1.0,
                        default=0.0,
                    ),
                    "depth_scene": _prop(
                        _BOOL,
                        "Use the optional depth-based 3D scene estimator (requires scene=true).",
                        default=False,
                    ),
                    "character": _prop(
                        _NULLABLE_STR,
                        "Optional character file (.fbx/.glb/.gltf/.vrm/.blend) for one-command retargeting.",
                    ),
                    "preset": _prop(
                        _STR,
                        "Engine export preset for character output.",
                        enum=["blender", "unity", "unreal"],
                        default="blender",
                    ),
                    "in_place": _prop(_BOOL, "Remove horizontal root travel for character output.", default=False),
                    "loop": _prop(_BOOL, "Make the resulting motion loop seamlessly.", default=False),
                    "yes": _prop(_BOOL, "Accept model licences without prompting (non-interactive).", default=False),
                },
                ["video"],
            ),
            handler=tool_start_extract,
        ),
        Tool(
            name="job_status",
            description="Return the live status snapshot of a managed job.",
            input_schema=_object(
                {"job_id": _prop(_STR, "Job id returned by start_extract, apply_to_character or compose_motions.")},
                ["job_id"],
            ),
            handler=tool_job_status,
        ),
        Tool(
            name="cancel_job",
            description="Cancel a running managed job and terminate its child processes cleanly.",
            input_schema=_object(
                {"job_id": _prop(_STR, "Job id to cancel.")},
                ["job_id"],
            ),
            handler=tool_cancel_job,
        ),
        Tool(
            name="inspect_result",
            description=(
                "Return structured metadata for a finished result: motion facts, quality/likeness, "
                "scene diagnostics, camera, project layers/edits and files."
            ),
            input_schema=_object(
                {"result_id": _prop(_STR, "Folder name of a result under the output root.")},
                ["result_id"],
            ),
            handler=tool_inspect_result,
        ),
        Tool(
            name="get_preview_sheets",
            description=(
                "Extract up to two compact JPEG contact sheets from a result's preview video and return "
                "them as MCP image content blocks with frame-number captions. Disabled by --no-images."
            ),
            input_schema=_object(
                {
                    "result_id": _prop(_STR, "Folder name of a result under the output root."),
                    "max_sheets": _prop(
                        _INT,
                        "Maximum number of contact sheets to return (1 or 2).",
                        minimum=1,
                        maximum=2,
                        default=2,
                    ),
                },
                ["result_id"],
            ),
            handler=tool_get_preview_sheets,
        ),
        Tool(
            name="edit_motion",
            description=(
                "Validate and apply a list of motion edits to a result's project, save it and re-export "
                "motion_edited.bvh/.fbx when export=true. " + _EDIT_FORMS_DESCRIPTION
            ),
            input_schema=_object(
                {
                    "result_id": _prop(_STR, "Folder name of a result under the output root."),
                    "edits": _prop(edits_prop, "List of edit objects (whole list replaces current edits)."),
                    "export": _prop(_BOOL, "Re-export motion files after saving the project.", default=True),
                },
                ["result_id", "edits"],
            ),
            handler=tool_edit_motion,
        ),
        Tool(
            name="undo_edit",
            description="Restore the previous edit state of a result's project and re-export.",
            input_schema=_object(
                {
                    "result_id": _prop(_STR, "Folder name of a result under the output root."),
                    "export": _prop(_BOOL, "Re-export motion files after restoring the previous edits.", default=True),
                },
                ["result_id"],
            ),
            handler=tool_undo_edit,
        ),
        Tool(
            name="choose_version",
            description="Choose a span version for a layer in a result's project, save it and re-export.",
            input_schema=_object(
                {
                    "result_id": _prop(_STR, "Folder name of a result under the output root."),
                    "layer": _prop(_INT, "Layer index (counted from 0).", minimum=0),
                    "version": _prop(_INT, "Version index (0 is the motion as read).", minimum=0),
                    "export": _prop(_BOOL, "Re-export motion files after saving the project.", default=True),
                },
                ["result_id", "layer", "version"],
            ),
            handler=tool_choose_version,
        ),
        Tool(
            name="compose_motions",
            description=(
                "Extend one result's motion or join several results into a new composed result folder "
                "under the output root (motion.bvh and, when Blender is available, motion.fbx)."
            ),
            input_schema=_object(
                {
                    "mode": _prop(_STR, "extend (one result) or join (two or more results).", enum=["extend", "join"]),
                    "results": _prop(
                        {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 16,
                        },
                        "Result folder ids to compose, in order.",
                    ),
                    "output_name": _prop(_STR, "Safe new folder name under the output root."),
                    "before_s": _prop(_NUM, "Seconds to extend before the motion (extend mode).", minimum=0.0, maximum=8.0, default=0.0),
                    "after_s": _prop(_NUM, "Seconds to extend after the motion (extend mode).", minimum=0.0, maximum=8.0, default=0.0),
                    "transition_s": _prop(_NUM, "Transition duration in seconds (join mode).", minimum=0.0, default=0.35),
                    "align_heading": _prop(_BOOL, "Align each clip's start heading to the previous clip.", default=True),
                    "use_ai": _prop(_BOOL, "Allow Kimodo weights when present (otherwise CPU continuation).", default=False),
                },
                ["mode", "results", "output_name"],
            ),
            handler=tool_compose_motions,
        ),
        Tool(
            name="apply_to_character",
            description=(
                "Apply a result's motion to a user's rigged character as an asynchronous managed job; "
                "the input character file is never overwritten."
            ),
            input_schema=_object(
                {
                    "result_id": _prop(_STR, "Folder name of a result under the output root."),
                    "character": _prop(_STR, "Path to a character file (.fbx/.glb/.gltf/.vrm/.blend)."),
                    "out_name": _prop(_NULLABLE_STR, "Optional output .fbx file name inside the result folder."),
                    "edited": _prop(_BOOL, "Use motion_edited.bvh instead of motion.bvh.", default=False),
                    "preset": _prop(
                        _STR,
                        "Engine export preset for the retargeted FBX.",
                        enum=["blender", "unity", "unreal"],
                        default="blender",
                    ),
                    "in_place": _prop(_BOOL, "Remove horizontal root travel during retargeting.", default=False),
                    "with_mesh": _prop(_BOOL, "Export the character mesh together with the animation.", default=True),
                    "keep_heading": _prop(_BOOL, "Keep the video's facing direction.", default=False),
                    "simplify": _prop(
                        _NUM,
                        "Optional FBX keyframe reduction amount (0.0 = off, 1.0 = strongest).",
                        minimum=0.0,
                        maximum=1.0,
                        default=0.0,
                    ),
                    "bone_map": _prop(_NULLABLE_STR, "Optional JSON bone-map file."),
                },
                ["result_id", "character"],
            ),
            handler=tool_apply_to_character,
        ),
        Tool(
            name="guide_motion",
            description=(
                "Guide a result's motion to pinned poses, hand/foot effector targets and 2D root waypoints, "
                "writing a new result folder under the output root (motion.bvh and, when Blender is available, "
                "motion.fbx). Uses Kimodo weights when present and use_ai=true, otherwise CPU fallback."
            ),
            input_schema=_object(
                {
                    "result_id": _prop(_STR, "Folder name of a result under the output root."),
                    "output_name": _prop(_STR, "Safe new folder name under the output root."),
                    "edited": _prop(_BOOL, "Read motion_edited.bvh instead of motion.bvh.", default=False),
                    "pin_frames": _prop(
                        {"type": "array", "items": {"type": "integer", "minimum": 0}, "default": []},
                        "Frame indices whose full-body pose is pinned (unchanged).",
                    ),
                    "effectors": _prop(
                        {"type": ["object", "null"]},
                        "Optional object mapping frame-index strings (e.g. '10') to joint targets "
                        "{'LeftHand'|'RightHand'|'LeftFoot'|'RightFoot': [x, y, z]}.",
                        default=None,
                    ),
                    "waypoints": _prop(
                        {"type": ["object", "null"]},
                        "Optional object mapping frame-index strings (e.g. '10') to 2D root [x, z] waypoints.",
                        default=None,
                    ),
                    "edit_span": _prop(
                        {
                            "type": ["array", "null"],
                            "items": {"type": "integer", "minimum": 0},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "Optional [start, end) frame span to edit (whole clip when null).",
                        default=None,
                    ),
                    "use_ai": _prop(
                        _BOOL,
                        "Allow Kimodo weights when present (uses the GPU lock; otherwise CPU fallback).",
                        default=False,
                    ),
                    "seed": _prop(_INT, "Deterministic seed for guided generation.", minimum=0, default=0),
                },
                ["result_id", "output_name"],
            ),
            handler=tool_guide_motion,
        ),
        Tool(
            name="render_showcase",
            description=(
                "Render a Blender PBR showcase (showcase.blend, hero PNGs, contact sheet and optional MP4) "
                "into a new subfolder of a result folder. Offline by default; never clobbers an existing folder."
            ),
            input_schema=_object(
                {
                    "result_id": _prop(_STR, "Folder name of a result under the output root."),
                    "out_name": _prop(
                        _STR,
                        "Safe subfolder name inside the result folder (new folder).",
                        default="showcase",
                    ),
                    "character_fbx": _prop(
                        _NULLABLE_STR,
                        "Optional character .fbx to showcase instead of the result's motion.fbx.",
                        default=None,
                    ),
                    "style": _prop(
                        _STR,
                        "Showcase environment style.",
                        enum=["studio", "rooftop", "outdoor"],
                        default="studio",
                    ),
                    "frames": _prop(
                        {
                            "type": ["array", "null"],
                            "items": {"type": "integer", "minimum": 0},
                            "minItems": 1,
                        },
                        "Optional non-empty list of hero frame numbers (null = automatic).",
                        default=None,
                    ),
                    "render_video": _prop(_BOOL, "Also render showcase.mp4.", default=False),
                    "assets_dir": _prop(
                        _NULLABLE_STR,
                        "Optional existing local assets folder confined to the output root or --allow-root.",
                        default=None,
                    ),
                    "fetch_assets": _prop(
                        _BOOL,
                        "Allow downloading CC0 Poly Haven assets (offline by default).",
                        default=False,
                    ),
                },
                ["result_id"],
            ),
            handler=tool_render_showcase,
        ),
    ]
    return tools


def default_registry() -> "ToolRegistry":
    return ToolRegistry(_tool_definitions())


class ToolRegistry:
    """Holds tool definitions and validates/executes calls strictly."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def list_tools(self) -> list[dict[str, object]]:
        return [
            {"name": tool.name, "description": tool.description, "inputSchema": tool.input_schema}
            for tool in self._tools.values()
        ]

    @staticmethod
    def _error(message: str) -> ToolResult:
        text = json.dumps({"error": message}, ensure_ascii=False, separators=(",", ":"))
        return ToolResult(content=[{"type": "text", "text": text}], is_error=True)

    def execute(self, ctx: ToolContext, name: str, arguments: Any) -> ToolResult:
        if not isinstance(name, str) or not name:
            raise InvalidParamsError("Invalid params: 'name' must be a non-empty string.")
        tool = self._tools.get(name)
        if tool is None:
            raise InvalidParamsError(f"Unknown tool: {name}")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise InvalidParamsError("Invalid params: 'arguments' must be an object.")
        validate_arguments(tool.input_schema, arguments)
        try:
            result = tool.handler(ctx, arguments)
        except ToolError as exc:
            return self._error(str(exc))
        except (JobError, JobBusyError, JobNotFoundError) as exc:
            return self._error(str(exc))
        except Exception as exc:
            try:
                from camera_flux.types import CameraFluxError

                if isinstance(exc, CameraFluxError):
                    return self._error(str(exc))
            except Exception:
                pass
            ctx.log(traceback.format_exc())
            return self._error(f"unexpected {type(exc).__name__}: {exc}")
        if isinstance(result, ToolResult):
            return result
        try:
            text = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            return self._error(f"Tool returned data that is not valid JSON: {exc}")
        return ToolResult(content=[{"type": "text", "text": text}], is_error=False)

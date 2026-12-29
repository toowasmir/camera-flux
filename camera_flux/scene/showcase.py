"""PBR showcase scene rendering and opt-in Poly Haven CC0 asset helper.

Offline by default: :func:`fetch_polyhaven_assets` never touches the network
unless ``allow_network=True`` is passed explicitly, and :func:`render_showcase`
only downloads assets when ``fetch_assets=True``. Everything else uses locally
cached CC0 files or fully procedural PBR materials inside Blender.
"""

from __future__ import annotations

import http.client
import io
import json
import numbers
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from camera_flux.export._io import (
    atomic_write_text,
    cleanup_temp,
    ensure_parent_dir,
    replace_atomic,
    unique_temp_path,
)
from camera_flux.export.blender_runner import (
    run_blender,
    validate_blender_exe,
    write_job_json,
)
from camera_flux.scene.io import read_scene_json, scene_to_dict
from camera_flux.types import CameraFluxError

SHOWCASE_STYLES: tuple[str, ...] = ("studio", "rooftop", "outdoor")

POLYHAVEN_API = "https://api.polyhaven.com/files/"
POLYHAVEN_SOURCE = "Poly Haven"
POLYHAVEN_LICENSE = "CC0-1.0"
POLYHAVEN_SITE = "https://polyhaven.com"
USER_AGENT = "camera-flux/0.1"

#: Strict network limits for explicit Poly Haven downloads.
NETWORK_TIMEOUT_S = 20.0
MAX_ASSET_BYTES = 25 * 1024 * 1024
MAX_METADATA_BYTES = 2 * 1024 * 1024
_CHUNK_SIZE = 64 * 1024

#: Rendering limits.
DEFAULT_RESOLUTION = (768, 432)
MAX_FRAMES = 64
MAX_FRAME_NUMBER = 10_000_000
SHOWCASE_TIMEOUT_S = 600.0
MANIFEST_NAME = "assets_manifest.json"
SCRIPT_PATH = Path(__file__).resolve().parents[2] / "blender" / "scene_showcase.py"

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".exr", ".hdr")

# Verified CC0 Poly Haven asset ids (HDRIs and concrete/stone textures).
_PRESET_ASSETS: dict[str, dict[str, str]] = {
    "studio": {
        "env": "studio_small_08",
        "floor": "concrete_floor_painted",
        "wall": "plastered_wall_02",
        "step": "concrete_floor_02",
    },
    "rooftop": {
        "env": "rooftop_night",
        "floor": "concrete_floor_worn_001",
        "wall": "concrete_wall_008",
        "step": "concrete_floor_02",
    },
    "outdoor": {
        "env": "kloofendal_48d_partly_cloudy",
        "floor": "cobblestone_floor_04",
        "wall": "stone_wall_04",
        "step": "stone_tiles_02",
    },
}

# Slot -> (asset role in preset, file stem, kind). Order defines manifest order.
_SLOT_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("env", "env", "env", "hdri"),
    ("floor_diff", "floor", "floor_diff", "diffuse"),
    ("floor_rough", "floor", "floor_rough", "roughness"),
    ("wall_diff", "wall", "wall_diff", "diffuse"),
    ("wall_rough", "wall", "wall_rough", "roughness"),
    ("step_diff", "step", "step_diff", "diffuse"),
    ("step_rough", "step", "step_rough", "roughness"),
)

_ENV_FILES = ("env.hdr", "env.exr")


# ---------------------------------------------------------------------------
# Cached / Poly Haven asset discovery
# ---------------------------------------------------------------------------


def _find_cached_assets(asset_dir: Path) -> dict[str, Path]:
    """Return recognized cached asset files in ``asset_dir`` (no network)."""
    found: dict[str, Path] = {}
    try:
        if not asset_dir.is_dir():
            return found
    except OSError:
        return found
    for slot, _role, stem, kind in _SLOT_SPECS:
        if kind == "hdri":
            for name in _ENV_FILES:
                candidate = asset_dir / name
                try:
                    if candidate.is_file():
                        found[slot] = candidate
                        break
                except OSError:
                    continue
            continue
        try:
            matches = sorted(
                path
                for path in asset_dir.glob(stem + ".*")
                if path.is_file() and path.suffix.lower() in _IMAGE_EXTS
            )
        except OSError:
            matches = []
        if matches:
            found[slot] = matches[0]
    return found


def _expected_slots(preset: str) -> list[tuple[str, str, str, str]]:
    entries = []
    for slot, role, stem, kind in _SLOT_SPECS:
        asset_id = _PRESET_ASSETS[preset][role]
        entries.append((slot, asset_id, stem, kind))
    return entries


def _validate_preset(preset: str) -> str:
    if not isinstance(preset, str) or preset not in _PRESET_ASSETS:
        raise CameraFluxError(
            f"Unknown Poly Haven asset preset {preset!r}. "
            f"Choose one of: {', '.join(sorted(_PRESET_ASSETS))}."
        )
    return preset


def _validate_https_url(url: object, *, what: str = "Poly Haven URL") -> str:
    """Reject non-HTTPS, credential-bearing and non-Poly-Haven URLs."""
    if not isinstance(url, str) or not url.strip():
        raise CameraFluxError(f"Refusing empty {what}.")
    text = url.strip()
    try:
        parsed = urllib.parse.urlparse(text)
    except ValueError as exc:
        raise CameraFluxError(f"Refusing invalid {what}: {text!r} ({exc}).") from None
    if parsed.scheme.lower() != "https":
        raise CameraFluxError(
            f"Refusing non-HTTPS {what}: {text!r}. Only HTTPS downloads from Poly Haven are allowed."
        )
    host = (parsed.hostname or "").lower()
    if not host:
        raise CameraFluxError(f"Refusing {what} without a host: {text!r}.")
    if parsed.username or parsed.password:
        raise CameraFluxError(f"Refusing {what} with embedded credentials: {text!r}.")
    if not any(host == domain or host.endswith("." + domain) for domain in ("polyhaven.com", "polyhaven.org")):
        raise CameraFluxError(
            f"Refusing download from non-Poly-Haven host {host!r}. "
            "Only CC0 assets from Poly Haven are allowed."
        )
    return text


def _format_mb(limit_bytes: int) -> str:
    return f"{limit_bytes / (1024 * 1024):.1f} MB"


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every redirect target before urllib opens a connection to it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_https_url(resolved, what="Poly Haven redirect URL")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_SAFE_REDIRECT_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _urlopen(request: urllib.request.Request, *, timeout: float) -> object:
    """Open ``request`` through the redirect-validating opener (test seam)."""
    return _SAFE_REDIRECT_OPENER.open(request, timeout=timeout)


def _open_url(url: str, *, timeout: float) -> object:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
    )
    try:
        return _urlopen(request, timeout=timeout)
    except CameraFluxError:
        raise
    except urllib.error.HTTPError as exc:
        raise CameraFluxError(
            f"Poly Haven returned HTTP {exc.code} for {url}. Try again later or run offline."
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException) as exc:
        raise CameraFluxError(
            f"Could not reach Poly Haven ({url}): {exc}. "
            "Check your internet connection, or keep fetch_assets=False to stay offline."
        ) from None


def _checked_response_url(response: object, requested: str) -> str:
    getter = getattr(response, "geturl", None)
    final = requested
    if callable(getter):
        try:
            candidate = getter()
        except Exception:
            candidate = requested
        if isinstance(candidate, str) and candidate:
            final = candidate
    _validate_https_url(final, what="Poly Haven response URL")
    return final


def _content_length(response: object) -> int | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("Content-Length")
    except Exception:
        return None
    if raw is None:
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _close_response(response: object) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _read_url_bytes(url: str, *, limit: int, timeout: float, label: str) -> bytes:
    _validate_https_url(url)
    response = _open_url(url, timeout=timeout)
    try:
        _checked_response_url(response, url)
        length = _content_length(response)
        if length is not None and length > limit:
            raise CameraFluxError(
                f"{label} is {length} bytes, above the {_format_mb(limit)} limit. "
                "Refusing to download an oversized file."
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = response.read(_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise CameraFluxError(
                    f"{label} exceeds the {_format_mb(limit)} download limit. "
                    "Refusing to download an oversized file."
                )
            chunks.append(chunk)
        return b"".join(chunks)
    except CameraFluxError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException) as exc:
        raise CameraFluxError(
            f"Network error while reading {label}: {exc}. "
            "Check your internet connection, or keep fetch_assets=False to stay offline."
        ) from None
    finally:
        _close_response(response)


def _download_url_to_file(url: str, target: Path, *, limit: int, timeout: float, label: str) -> None:
    _validate_https_url(url)
    ensure_parent_dir(target)
    temp_path = unique_temp_path(target, suffix=".part")
    response = None
    created = False
    try:
        response = _open_url(url, timeout=timeout)
        _checked_response_url(response, url)
        length = _content_length(response)
        if length is not None and length > limit:
            raise CameraFluxError(
                f"{label} is {length} bytes, above the {_format_mb(limit)} limit. "
                "Refusing to download an oversized file."
            )
        try:
            handle = open(temp_path, "xb")
        except OSError as exc:
            raise CameraFluxError(
                f"Could not create temporary asset file {temp_path}: {exc}. "
                "Check free disk space and folder permissions."
            ) from None
        created = True
        total = 0
        try:
            with handle:
                while True:
                    chunk = response.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > limit:
                        raise CameraFluxError(
                            f"{label} exceeds the {_format_mb(limit)} download limit. "
                            "Refusing to download an oversized file."
                        )
                    handle.write(chunk)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
        except CameraFluxError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException) as exc:
            raise CameraFluxError(
                f"Network error while downloading {label}: {exc}. "
                "Check your internet connection, or keep fetch_assets=False to stay offline."
            ) from None
        if total == 0:
            raise CameraFluxError(f"Poly Haven returned an empty file for {label}.")
        try:
            os.replace(temp_path, target)
        except OSError as exc:
            raise CameraFluxError(
                f"Could not store downloaded asset {target}: {exc}. "
                "Check free disk space and folder permissions."
            ) from None
        created = False
    except CameraFluxError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException) as exc:
        raise CameraFluxError(
            f"Network error while downloading {label}: {exc}. "
            "Check your internet connection, or keep fetch_assets=False to stay offline."
        ) from None
    finally:
        if response is not None:
            _close_response(response)
        if created:
            cleanup_temp(temp_path)


def _fetch_metadata(asset_id: str, cache: dict[str, dict]) -> dict:
    if asset_id in cache:
        return cache[asset_id]
    api_url = _validate_https_url(
        POLYHAVEN_API + urllib.parse.quote(asset_id, safe=""), what="Poly Haven API URL"
    )
    raw = _read_url_bytes(
        api_url,
        limit=MAX_METADATA_BYTES,
        timeout=NETWORK_TIMEOUT_S,
        label=f"Poly Haven metadata for {asset_id}",
    )
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise CameraFluxError(
            f"Poly Haven returned invalid metadata for {asset_id}: {exc}. Try again later."
        ) from None
    if not isinstance(meta, dict):
        raise CameraFluxError(
            f"Poly Haven returned unexpected metadata for {asset_id}. Try again later."
        )
    cache[asset_id] = meta
    return meta


def _pick_1k_entry(meta: dict, asset_id: str, kind: str) -> tuple[str, str, int | None]:
    """Select the 1k download URL and extension for ``kind`` from Poly Haven metadata."""
    if kind == "hdri":
        candidates = (("hdri",),)
        formats = ("hdr", "exr")
    elif kind == "diffuse":
        candidates = (("Diffuse",), ("diffuse",), ("diff",), ("Color",), ("col",))
        formats = ("jpg", "jpeg", "png")
    elif kind == "roughness":
        candidates = (("Rough",), ("Roughness",), ("rough",), ("roughness",))
        formats = ("jpg", "jpeg", "png")
    else:
        raise CameraFluxError(f"Unsupported Poly Haven asset kind {kind!r}.")

    bucket = None
    for keys in candidates:
        node: object = meta
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                node = None
                break
            node = node[key]
        if isinstance(node, dict) and isinstance(node.get("1k"), dict):
            bucket = node["1k"]
            break
    if bucket is None:
        raise CameraFluxError(
            f"Poly Haven metadata for {asset_id} has no 1k {kind} files. Try again later."
        )
    for fmt in formats:
        info = bucket.get(fmt)
        if isinstance(info, dict) and isinstance(info.get("url"), str):
            size = info.get("size")
            byte_size = int(size) if isinstance(size, int) and not isinstance(size, bool) and size > 0 else None
            return _validate_https_url(info["url"], what=f"Poly Haven {kind} URL"), fmt, byte_size
    raise CameraFluxError(
        f"Poly Haven metadata for {asset_id} has no usable 1k {kind} URL. Try again later."
    )


def _write_manifest(asset_dir: Path, preset: str, entries: dict[str, dict]) -> Path:
    manifest_path = asset_dir / MANIFEST_NAME
    manifest = {
        "schema_version": 1,
        "preset": preset,
        "source": POLYHAVEN_SOURCE,
        "source_url": POLYHAVEN_SITE,
        "license": POLYHAVEN_LICENSE,
        "assets": entries,
    }
    try:
        text = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise CameraFluxError(f"Could not encode Poly Haven asset manifest: {exc}.") from None
    try:
        atomic_write_text(manifest_path, text, encoding="utf-8")
    except CameraFluxError:
        raise
    except OSError as exc:
        raise CameraFluxError(
            f"Could not write Poly Haven asset manifest {manifest_path}: {exc}. "
            "Check free disk space and folder permissions."
        ) from None
    return manifest_path


def fetch_polyhaven_assets(
    cache_dir: Path,
    *,
    preset: str = "rooftop",
    allow_network: bool = False,
) -> dict[str, Path]:
    """Return cached CC0 Poly Haven assets for ``preset``.

    With ``allow_network=False`` (the default) this function performs no
    network I/O at all: it only looks for cached files in
    ``cache_dir / preset`` (``env.hdr``/``env.exr``, ``floor_diff.*``,
    ``floor_rough.*``, ``wall_diff.*``, ``wall_rough.*``, ``step_diff.*``,
    ``step_rough.*``) and returns ``{}`` when nothing is cached.

    With ``allow_network=True`` any missing asset is downloaded from the Poly
    Haven API over HTTPS (1k HDRI plus 1k diffuse/roughness textures), with a
    20 second timeout, a 25 MB per-file cap, strict HTTPS/Poly-Haven URL
    validation, atomic temp-file replacement and an ``assets_manifest.json``
    recording ``"license": "CC0-1.0"`` and ``"source": "Poly Haven"``. Any
    network or metadata failure raises :class:`CameraFluxError`.
    """
    preset = _validate_preset(preset)
    try:
        cache_root = Path(cache_dir)
    except TypeError as exc:
        raise CameraFluxError(f"Invalid assets cache folder: {cache_dir!r}.") from exc
    if cache_root.exists() and not cache_root.is_dir():
        raise CameraFluxError(
            f"Assets cache path is not a folder: {cache_root}. Choose a folder path."
        )
    if not isinstance(allow_network, bool):
        raise CameraFluxError("allow_network must be True or False.")
    asset_dir = cache_root / preset
    cached = _find_cached_assets(asset_dir)
    if not allow_network:
        return cached

    plan = _expected_slots(preset)
    missing = [item for item in plan if item[0] not in cached]
    if not missing:
        # Everything is already cached locally; no reason to touch the network.
        if not (asset_dir / MANIFEST_NAME).is_file():
            entries = {}
            for slot, asset_id, _stem, _kind in plan:
                entries[slot] = {
                    "file": cached[slot].name,
                    "asset_id": asset_id,
                    "source": POLYHAVEN_SOURCE,
                    "license": POLYHAVEN_LICENSE,
                }
            _write_manifest(asset_dir, preset, entries)
        return cached

    try:
        asset_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CameraFluxError(
            f"Could not create assets cache folder {asset_dir}: {exc}. "
            "Check free disk space and folder permissions."
        ) from None

    metadata_cache: dict[str, dict] = {}
    downloaded = dict(cached)
    new_files: list[Path] = []
    manifest_entries: dict[str, dict] = {}
    try:
        for slot, asset_id, stem, kind in plan:
            if slot in downloaded:
                manifest_entries[slot] = {
                    "file": downloaded[slot].name,
                    "asset_id": asset_id,
                    "source": POLYHAVEN_SOURCE,
                    "license": POLYHAVEN_LICENSE,
                }
                continue
            meta = _fetch_metadata(asset_id, metadata_cache)
            url, ext, declared_size = _pick_1k_entry(meta, asset_id, kind)
            if declared_size is not None and declared_size > MAX_ASSET_BYTES:
                raise CameraFluxError(
                    f"Poly Haven file for {asset_id} is {declared_size} bytes, above the "
                    f"{_format_mb(MAX_ASSET_BYTES)} limit. Refusing to download an oversized file."
                )
            target = asset_dir / f"{stem}.{ext}"
            _download_url_to_file(
                url,
                target,
                limit=MAX_ASSET_BYTES,
                timeout=NETWORK_TIMEOUT_S,
                label=f"Poly Haven asset {asset_id} ({slot})",
            )
            new_files.append(target)
            downloaded[slot] = target
            manifest_entries[slot] = {
                "file": target.name,
                "asset_id": asset_id,
                "source": POLYHAVEN_SOURCE,
                "license": POLYHAVEN_LICENSE,
                "url": url,
            }
        _write_manifest(asset_dir, preset, manifest_entries)
    except Exception:
        for path in new_files:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return downloaded


# ---------------------------------------------------------------------------
# Showcase rendering wrapper
# ---------------------------------------------------------------------------


def _validate_frames(frames: Sequence[int] | None) -> list[int] | None:
    if frames is None:
        return None
    if isinstance(frames, (str, bytes, bytearray)) or not isinstance(frames, Sequence):
        raise CameraFluxError(
            "frames must be a sequence of non-negative whole frame numbers, or None for automatic hero frames."
        )
    if len(frames) == 0:
        raise CameraFluxError("frames must contain at least one frame number, or be None.")
    if len(frames) > MAX_FRAMES:
        raise CameraFluxError(f"frames can list at most {MAX_FRAMES} hero frames.")
    result: list[int] = []
    seen: set[int] = set()
    for item in frames:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise CameraFluxError(
                f"frames must contain only whole numbers (got {item!r}). Remove text, booleans or decimals."
            )
        value = int(item)
        if value < 0 or value > MAX_FRAME_NUMBER:
            raise CameraFluxError(
                f"frames must be non-negative whole numbers up to {MAX_FRAME_NUMBER} (got {value})."
            )
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _resolve_key(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = Path(os.path.abspath(path))
    text = str(resolved)
    return text.casefold() if os.name == "nt" else text


def _check_output_collisions(
    outputs: Iterable[Path],
    inputs: Iterable[Path],
) -> None:
    input_map = {_resolve_key(Path(p)): Path(p) for p in inputs}
    for output in outputs:
        key = _resolve_key(output)
        original = input_map.get(key)
        if original is not None:
            raise CameraFluxError(
                f"Refusing to overwrite input file {original} with showcase output {output}. "
                "Choose a different out_dir."
            )


def _build_contact_sheet_sheet(images: list[Path], sheet_path: Path) -> None:
    """Stitch rendered hero PNGs into one contact sheet PNG using PIL (or OpenCV)."""
    ensure_parent_dir(sheet_path)
    try:
        from PIL import Image
    except ImportError:
        Image = None  # type: ignore[assignment]

    if Image is not None:
        opened = []
        try:
            for path in images:
                data = path.read_bytes()
                with Image.open(io.BytesIO(data)) as image:
                    opened.append(image.convert("RGB"))
        except OSError as exc:
            raise CameraFluxError(
                f"Could not read a rendered hero image for the contact sheet: {exc}."
            ) from None
        except Exception as exc:
            raise CameraFluxError(
                f"Could not decode a rendered hero image for the contact sheet: {exc}."
            ) from None
        columns = min(3, len(opened))
        rows = (len(opened) + columns - 1) // columns
        cell_w = max(image.width for image in opened)
        cell_h = max(image.height for image in opened)
        gap = max(8, cell_h // 30)
        margin = gap
        sheet_w = margin * 2 + columns * cell_w + (columns - 1) * gap
        sheet_h = margin * 2 + rows * cell_h + (rows - 1) * gap
        canvas = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 24))
        for index, image in enumerate(opened):
            row, col = divmod(index, columns)
            x = margin + col * (cell_w + gap) + (cell_w - image.width) // 2
            y = margin + row * (cell_h + gap) + (cell_h - image.height) // 2
            canvas.paste(image, (x, y))
        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG")
        data = buffer.getvalue()
    else:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise CameraFluxError(
                "A contact sheet needs Pillow or OpenCV. Install Pillow to render the showcase sheet."
            ) from exc
        decoded = []
        for path in images:
            buffer = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if frame is None:
                raise CameraFluxError(f"Could not decode a rendered hero image: {path}.")
            decoded.append(frame)
        columns = min(3, len(decoded))
        rows = (len(decoded) + columns - 1) // columns
        cell_h, cell_w = decoded[0].shape[:2]
        gap = max(8, cell_h // 30)
        sheet = np.full(
            (rows * cell_h + (rows + 1) * gap, columns * cell_w + (columns + 1) * gap, 3),
            (24, 20, 18),
            dtype=np.uint8,
        )
        for index, frame in enumerate(decoded):
            row, col = divmod(index, columns)
            y = gap + row * (cell_h + gap)
            x = gap + col * (cell_w + gap)
            sheet[y : y + frame.shape[0], x : x + frame.shape[1]] = frame
        ok, encoded = cv2.imencode(".png", sheet)
        if not ok:
            raise CameraFluxError("OpenCV could not encode the contact sheet PNG.")
        data = encoded.tobytes()

    temp_path = unique_temp_path(sheet_path, suffix=".tmp")
    created = False
    try:
        try:
            with open(temp_path, "xb") as handle:
                created = True
                handle.write(data)
        except OSError as exc:
            raise CameraFluxError(
                f"Could not write contact sheet {sheet_path}: {exc}. "
                "Check free disk space and folder permissions."
            ) from None
        replace_atomic(temp_path, sheet_path)
        created = False
    finally:
        if created:
            cleanup_temp(temp_path)


def _load_render_result(result_path: Path, stage_dir: Path) -> dict:
    try:
        text = result_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CameraFluxError(
            f"Blender did not report the showcase render result ({exc})."
        ) from None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise CameraFluxError(f"Blender wrote an unreadable showcase result: {exc}.") from None
    if not isinstance(data, dict):
        raise CameraFluxError("Blender wrote an unexpected showcase result.")
    if not isinstance(data.get("rendered_frames"), list):
        raise CameraFluxError("Blender did not report rendered showcase frames.")
    if not isinstance(data.get("images"), list) or not data["images"]:
        raise CameraFluxError("Blender did not report any rendered showcase hero images.")
    stage_resolved = stage_dir.resolve()
    images: list[Path] = []
    for raw in data["images"]:
        candidate = Path(str(raw))
        try:
            resolved = candidate.resolve()
            resolved.relative_to(stage_resolved)
        except (OSError, ValueError):
            raise CameraFluxError(
                f"Blender reported an image outside the staging folder: {candidate}."
            ) from None
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise CameraFluxError(f"Blender reported a missing or empty hero image: {candidate}.")
        images.append(candidate)
    data["_image_paths"] = images
    return data


def render_showcase(
    result_dir: Path,
    out_dir: Path,
    blender: Path,
    *,
    character_fbx: Path | None = None,
    style: Literal["studio", "rooftop", "outdoor"] = "studio",
    frames: Sequence[int] | None = None,
    render_video: bool = False,
    assets_dir: Path | None = None,
    fetch_assets: bool = False,
) -> dict:
    """Render a PBR-lit showcase scene (hero stills, contact sheet, optional MP4).

    Blender always runs locally in offline background mode; this function
    never uses the network by default. Cached CC0 Poly Haven assets under
    ``assets_dir / style`` are used when present. Passing ``fetch_assets=True``
    explicitly allows downloading CC0 Poly Haven assets into the cache folder
    before Blender starts; ``fetch_assets=False`` (the default) never touches
    the network. Returns a dictionary with ``blend_path``, ``images``,
    ``sheet_path``, ``video_path``, ``style``, ``assets_used`` and ``warnings``.
    """
    try:
        result_path_dir = Path(result_dir)
    except TypeError as exc:
        raise CameraFluxError(f"Invalid result folder: {result_dir!r}.") from exc
    try:
        out_path_dir = Path(out_dir)
    except TypeError as exc:
        raise CameraFluxError(f"Invalid output folder: {out_dir!r}.") from exc

    if not isinstance(style, str) or style not in SHOWCASE_STYLES:
        raise CameraFluxError(
            f"Unknown showcase style {style!r}. Choose one of: {', '.join(SHOWCASE_STYLES)}."
        )
    if not isinstance(fetch_assets, bool):
        raise CameraFluxError(
            f"fetch_assets must be True or False (got {fetch_assets!r}). "
            "Use False to stay offline or True to explicitly allow Poly Haven downloads."
        )
    if not isinstance(render_video, bool):
        raise CameraFluxError(f"render_video must be True or False (got {render_video!r}).")
    validated_frames = _validate_frames(frames)

    if not result_path_dir.exists():
        raise CameraFluxError(
            f"Result folder not found: {result_path_dir}. "
            "Run camera-flux on a video first or choose an existing result folder."
        )
    if not result_path_dir.is_dir():
        raise CameraFluxError(
            f"Result path is not a folder: {result_path_dir}. "
            "Pass the folder that contains motion.fbx and scene.json."
        )
    if out_path_dir.exists() and not out_path_dir.is_dir():
        raise CameraFluxError(
            f"Output path is not a folder: {out_path_dir}. Choose a folder for the showcase files."
        )

    if character_fbx is not None:
        try:
            char_path = Path(character_fbx)
        except TypeError as exc:
            raise CameraFluxError(f"Invalid character FBX path: {character_fbx!r}.") from exc
        if char_path.suffix.lower() != ".fbx":
            raise CameraFluxError(f"Character file must be an .fbx file: {char_path}.")
        if not char_path.is_file():
            raise CameraFluxError(
                f"Character FBX not found: {char_path}. Check the file path and try again."
            )
        source_fbx = char_path
    else:
        source_fbx = result_path_dir / "motion.fbx"
        if not source_fbx.is_file():
            raise CameraFluxError(
                f"motion.fbx not found in {result_path_dir}. "
                "Run the motion export first, or pass character_fbx=... with an .fbx character."
            )

    try:
        blender_exe = validate_blender_exe(Path(blender))
    except TypeError as exc:
        raise CameraFluxError(f"Invalid Blender executable path: {blender!r}.") from exc
    if not SCRIPT_PATH.is_file():
        raise CameraFluxError(f"Blender showcase script not found: {SCRIPT_PATH}.")

    scene_path = result_path_dir / "scene.json"
    surfaces: list[dict] = []
    if scene_path.exists():
        scene = read_scene_json(scene_path)
        surfaces = scene_to_dict(scene)["surfaces"]

    warnings: list[str] = []
    inputs: list[Path] = [source_fbx]
    if character_fbx is not None:
        inputs.append(Path(character_fbx))
    if scene_path.exists():
        inputs.append(scene_path)

    cache_root: Path | None = None
    if assets_dir is not None:
        try:
            cache_root = Path(assets_dir)
        except TypeError as exc:
            raise CameraFluxError(f"Invalid assets folder: {assets_dir!r}.") from exc
        if cache_root.exists() and not cache_root.is_dir():
            raise CameraFluxError(f"Assets path is not a folder: {cache_root}.")

    assets: dict[str, Path] = {}
    if fetch_assets:
        fetch_root = cache_root if cache_root is not None else (out_path_dir / "assets")
        assets = fetch_polyhaven_assets(fetch_root, preset=style, allow_network=True)
    elif cache_root is not None:
        preset_dir = cache_root / style
        assets = _find_cached_assets(preset_dir)
        if not assets:
            assets = _find_cached_assets(cache_root)
        if not assets and not cache_root.is_dir():
            warnings.append(
                f"Assets folder not found: {cache_root}; rendered with procedural PBR materials."
            )

    asset_paths: dict[str, Path] = {}
    for key, value in assets.items():
        candidate = Path(value)
        if candidate.is_file():
            asset_paths[key] = candidate
            inputs.append(candidate)
    manifest_candidate = (cache_root / style / MANIFEST_NAME) if cache_root is not None else None
    if manifest_candidate is not None and manifest_candidate.is_file():
        inputs.append(manifest_candidate)

    blend_path = out_path_dir / "showcase.blend"
    sheet_path = out_path_dir / "showcase_sheet.png"
    video_path = out_path_dir / "showcase.mp4" if render_video else None
    planned_outputs: list[Path] = [blend_path, sheet_path]
    if video_path is not None:
        planned_outputs.append(video_path)
    if validated_frames is not None:
        for frame in validated_frames:
            planned_outputs.append(out_path_dir / f"showcase_hero_{frame:04d}.png")
    _check_output_collisions(planned_outputs, inputs)

    try:
        out_path_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CameraFluxError(
            f"Could not create output folder {out_path_dir}: {exc}. "
            "Check free disk space and folder permissions."
        ) from None

    staging = out_path_dir / f".showcase_tmp_{uuid.uuid4().hex}"
    try:
        try:
            staging.mkdir()
            heroes_dir = staging / "heroes"
            heroes_dir.mkdir()
        except OSError as exc:
            raise CameraFluxError(
                f"Could not create temporary showcase folder in {out_path_dir}: {exc}. "
                "Check free disk space and folder permissions."
            ) from None

        stage_blend = staging / "showcase.blend"
        stage_sheet = staging / "showcase_sheet.png"
        stage_video = staging / "showcase.mp4" if render_video else None
        stage_result = staging / "blender_result.json"
        stage_sentinel = staging / "ok.txt"
        job_path = staging / "job.json"

        job = {
            "fbx_path": str(source_fbx.resolve()),
            "blend_path": str(stage_blend.resolve()),
            "images_dir": str(heroes_dir.resolve()),
            "video_path": str(stage_video.resolve()) if stage_video is not None else None,
            "result_path": str(stage_result.resolve()),
            "sentinel_path": str(stage_sentinel.resolve()),
            "style": style,
            "surfaces": surfaces,
            "frames": validated_frames,
            "render_video": bool(render_video),
            "assets": {key: str(path.resolve()) for key, path in asset_paths.items()},
            "resolution": list(DEFAULT_RESOLUTION),
        }
        write_job_json(job_path, job)

        run_blender(
            blender_exe,
            SCRIPT_PATH,
            job_path,
            sentinel_path=stage_sentinel,
            output_path=stage_blend,
            timeout_s=SHOWCASE_TIMEOUT_S,
            label="Blender PBR showcase render",
        )

        result = _load_render_result(stage_result, staging)
        rendered_frames = [int(value) for value in result["rendered_frames"]]
        stage_images: list[Path] = result["_image_paths"]
        if len(stage_images) != len(rendered_frames):
            raise CameraFluxError(
                "Blender reported a different number of hero images and rendered frames."
            )
        if validated_frames is not None and rendered_frames != validated_frames:
            raise CameraFluxError(
                "Blender rendered unexpected showcase frames: "
                f"expected {validated_frames}, got {rendered_frames}."
            )

        final_images: list[Path] = []
        for frame, stage_image in zip(rendered_frames, stage_images):
            final_images.append(out_path_dir / f"showcase_hero_{frame:04d}.png")
        if validated_frames is None:
            _check_output_collisions(final_images, inputs)

        _build_contact_sheet_sheet(stage_images, stage_sheet)

        if stage_video is not None:
            if not stage_video.is_file() or stage_video.stat().st_size == 0:
                raise CameraFluxError(
                    "render_video=True was requested, but Blender did not produce showcase.mp4. "
                    "Check the Blender console output and try again."
                )

        assets_used_raw = result.get("assets_used", [])
        assets_used: list[str] = []
        if isinstance(assets_used_raw, list):
            for key in assets_used_raw:
                text = str(key)
                if text in asset_paths and text not in assets_used:
                    assets_used.append(text)
        blender_warnings = result.get("warnings", [])
        if isinstance(blender_warnings, list):
            for item in blender_warnings:
                text = str(item).strip()
                if text and text not in warnings:
                    warnings.append(text)

        # Publish all outputs only after every artifact rendered successfully.
        replace_atomic(stage_blend, blend_path)
        for final_image, stage_image in zip(final_images, stage_images):
            replace_atomic(stage_image, final_image)
        replace_atomic(stage_sheet, sheet_path)
        if stage_video is not None and video_path is not None:
            replace_atomic(stage_video, video_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return {
        "blend_path": blend_path,
        "images": final_images,
        "sheet_path": sheet_path,
        "video_path": video_path,
        "style": style,
        "assets_used": assets_used,
        "warnings": warnings,
    }


__all__ = [
    "SHOWCASE_STYLES",
    "fetch_polyhaven_assets",
    "render_showcase",
]

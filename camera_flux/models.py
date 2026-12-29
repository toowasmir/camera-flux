"""Model weight manifest reader, consent prompt, and resumable verified downloader.

Standard library only so importing this module stays instant and free of heavy
dependencies. Reads ``camera_flux/*/weights.json`` so weights are never listed twice.

Integrity verification rule
---------------------------
To avoid hashing ~7.5 GB on every start, verified files are recorded in
``<weights_dir>/.verified.json`` with their byte ``size``, ``mtime_ns``, and
``sha256``. On later runs a file skips re-hashing only when it exists with the
exact manifest ``size`` and its ``size``, ``mtime_ns``, and ``sha256`` all match
that record. If the file is missing, replaced, modified, or the record is absent
or disagrees with the manifest, the file is streamed through SHA-256 (or
re-downloaded if damaged). This trusts unchanged filesystem metadata between runs
rather than re-reading gigabytes of weights every time.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from camera_flux.types import CameraFluxError

USER_AGENT = "camera-flux/0.1"
VERIFIED_FILENAME = ".verified.json"
_ALLOWED_SCHEMES = ("https",)
_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_PROGRESS_INTERVAL_S = 0.25
_TIMEOUT_S = 60.0
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE_ROOT = Path(__file__).resolve().parent
_VITMATTE_PREFIX = "vitmatte-small/"
_GEMX_PREFIX = "gem-x/"
_FILL_PREFIX = "kimodo/"  # only for filling hidden parts
_DEPTH_PREFIX = "depth-anything-v2-small/"

# Human-readable model metadata for the graphical interface setup panel.
_MODEL_GROUPS: tuple[tuple[str, str, str, str, bool], ...] = (
    (
        "gem-x/",
        "NVIDIA GEM-X",
        "NVIDIA Open Model License, SAM License, and DINOv3 License "
        "(military, weapons, nuclear, espionage, and reverse engineering forbidden)",
        "https://huggingface.co/nvidia/GEM-X",
        False,
    ),
    (
        "soma-x/",
        "NVIDIA SOMA-X",
        "Apache-2.0",
        "https://huggingface.co/nvidia/SOMA-X",
        False,
    ),
    (
        "yolox/",
        "YOLOX-X",
        "Apache-2.0",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0",
        False,
    ),
    (
        "sam2.1-hiera-base-plus/",
        "SAM 2.1 Base+",
        "Apache-2.0",
        "https://huggingface.co/facebook/sam2.1-hiera-base-plus",
        False,
    ),
    (
        "kimodo/",
        "NVIDIA Kimodo",
        "NVIDIA Open Model License",
        "https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2",
        False,
    ),
    (
        "vitmatte-small/",
        "ViTMatte-S",
        "Apache-2.0 (training data terms disputed)",
        "https://huggingface.co/hustvl/vitmatte-small-composition-1k",
        True,
    ),
)


def list_missing_models(weights_dir: Path) -> list[dict[str, object]]:
    """Fast check (no hashing) returning missing weight groups for the UI setup panel."""
    weights_dir = Path(weights_dir)
    manifests = _discover_manifests()
    if not manifests:
        return []
    entries = _load_entries(manifests, vitmatte=True)

    missing_by_prefix: dict[str, int] = {}
    extra_groups: dict[str, dict[str, object]] = {}

    for entry in entries:
        target = weights_dir / entry.rel_path
        try:
            ok = target.is_file() and target.stat().st_size == entry.size
        except OSError:
            ok = False
        if ok:
            continue

        matched = False
        for prefix, *_rest in _MODEL_GROUPS:
            if entry.rel_path.startswith(prefix):
                missing_by_prefix[prefix] = missing_by_prefix.get(prefix, 0) + entry.size
                matched = True
                break
        if not matched:
            folder = entry.rel_path.split("/", 1)[0]
            group = extra_groups.setdefault(
                folder,
                {
                    "name": folder,
                    "licence": entry.licence,
                    "url": entry.url,
                    "size": 0,
                    "optional": entry.optional,
                },
            )
            group["size"] = int(group["size"]) + entry.size

    out: list[dict[str, object]] = []
    for prefix, name, licence, url, optional in _MODEL_GROUPS:
        size = missing_by_prefix.get(prefix, 0)
        if size > 0:
            item: dict[str, object] = {
                "name": name,
                "licence": licence,
                "url": url,
                "size": size,
                "optional": optional,
            }
            if prefix == _FILL_PREFIX:
                item["fill"] = True  # not needed when filling is switched off
            out.append(item)
    out.extend(extra_groups.values())
    return out


@dataclass(frozen=True)
class WeightEntry:
    """One weight file declared in a module's ``weights.json``."""

    rel_path: str
    url: str
    sha256: str
    size: int
    licence: str
    optional: bool = False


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


def _normalize_rel_path(raw: str) -> str:
    rel = raw.replace("\\", "/").strip()
    if not rel or rel.startswith("/") or ":" in rel.split("/")[0]:
        raise CameraFluxError(f"Invalid weight path in manifest: {raw!r}.")
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise CameraFluxError(f"Invalid weight path in manifest: {raw!r}.")
    return "/".join(parts)


def _target_path(weights_dir: Path, entry: WeightEntry) -> Path:
    root = weights_dir.resolve()
    target = (weights_dir / entry.rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise CameraFluxError(f"Weight path escapes weights directory: {entry.rel_path!r}.") from exc
    return target


def _discover_manifests(package_root: Path | None = None) -> list[Path]:
    root = _PACKAGE_ROOT if package_root is None else package_root
    return sorted(root.glob("*/weights.json"))


def _load_entries(
    manifest_paths: list[Path], *, vitmatte: bool, fill: bool = True, depth: bool = False
) -> list[WeightEntry]:
    entries: list[WeightEntry] = []
    seen_paths: set[str] = set()
    required_keys = ("path", "url", "sha256", "size", "licence")

    for manifest in manifest_paths:
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CameraFluxError(f"Cannot read weight manifest {manifest}: {exc}.") from exc

        if not isinstance(data, list):
            raise CameraFluxError(f"Weight manifest {manifest} must contain a JSON list.")

        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise CameraFluxError(f"Weight manifest {manifest} entry {idx} must be an object.")
            missing = [k for k in required_keys if k not in item]
            if missing:
                raise CameraFluxError(
                    f"Weight manifest {manifest} entry {idx} is missing required fields: {', '.join(missing)}."
                )

            rel_path = _normalize_rel_path(str(item["path"]))
            url = str(item["url"])
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
                raise CameraFluxError(
                    f"Refusing non-HTTPS weight URL in {manifest}: {url!r}. Use https:// URLs only."
                )

            sha256 = str(item["sha256"]).strip().lower()
            if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
                raise CameraFluxError(f"Invalid SHA-256 value for {rel_path} in {manifest}.")

            size = item["size"]
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise CameraFluxError(f"Invalid size for {rel_path} in {manifest}: {size!r}.")

            licence = str(item["licence"]).strip()
            if not licence:
                raise CameraFluxError(f"Missing licence string for {rel_path} in {manifest}.")

            optional = bool(item.get("optional", False))
            is_vitmatte = rel_path.startswith(_VITMATTE_PREFIX)
            is_depth = rel_path.startswith(_DEPTH_PREFIX)
            if is_vitmatte and not vitmatte:
                continue
            if is_depth and not depth:
                continue
            if rel_path.startswith(_FILL_PREFIX) and not fill:
                continue
            if optional and not ((vitmatte and is_vitmatte) or (depth and is_depth)):
                continue

            if rel_path in seen_paths:
                raise CameraFluxError(f"Duplicate weight entry {rel_path!r} in {manifest}.")
            seen_paths.add(rel_path)

            entries.append(
                WeightEntry(
                    rel_path=rel_path,
                    url=url,
                    sha256=sha256,
                    size=size,
                    licence=licence,
                    optional=optional,
                )
            )

    return entries


def _load_verified(weights_dir: Path) -> dict[str, dict[str, object]]:
    record_path = weights_dir / VERIFIED_FILENAME
    if not record_path.is_file():
        return {}
    try:
        data = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _check_weights_dir(weights_dir: Path) -> None:
    if weights_dir.exists() and not weights_dir.is_dir():
        raise CameraFluxError(
            f"Weights path is not a folder: {weights_dir}. "
            "Remove the file or choose a different weights folder."
        )
    if weights_dir.is_dir():
        try:
            probe_fd, probe_name = tempfile.mkstemp(prefix=".write-test-", dir=weights_dir)
            os.close(probe_fd)
            Path(probe_name).unlink(missing_ok=True)
        except OSError as exc:
            raise CameraFluxError(
                f"Weights folder is not writable: {weights_dir} ({exc}). "
                "Check folder permissions and try again."
            ) from exc


def _ensure_weights_dir_writable(weights_dir: Path) -> None:
    if weights_dir.exists() and not weights_dir.is_dir():
        raise CameraFluxError(
            f"Weights path is not a folder: {weights_dir}. "
            "Remove the file or choose a different weights folder."
        )
    try:
        weights_dir.mkdir(parents=True, exist_ok=True)
        probe_fd, probe_name = tempfile.mkstemp(prefix=".write-test-", dir=weights_dir)
        os.close(probe_fd)
        Path(probe_name).unlink(missing_ok=True)
    except OSError as exc:
        raise CameraFluxError(
            f"Weights folder is not writable: {weights_dir} ({exc}). "
            "Check folder permissions and try again."
        ) from exc


class _NoDowngradeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject redirects that downgrade HTTPS downloads to a non-HTTPS scheme."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        old_scheme = urllib.parse.urlparse(req.full_url).scheme.lower()
        new_scheme = urllib.parse.urlparse(resolved).scheme.lower()
        if old_scheme == "https" and new_scheme != "https":
            raise CameraFluxError(
                f"Refusing insecure redirect from {old_scheme} to {new_scheme or 'unknown'}: {resolved}"
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _save_verified(weights_dir: Path, records: dict[str, dict[str, object]]) -> None:
    tmp_path = weights_dir / f"{VERIFIED_FILENAME}.{os.getpid()}.tmp"
    try:
        weights_dir.mkdir(parents=True, exist_ok=True)
        record_path = weights_dir / VERIFIED_FILENAME
        tmp_path.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, record_path)
    except OSError as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise CameraFluxError(
            f"Cannot write weight verification record in {weights_dir}: {exc}. "
            "Check folder permissions and try again."
        ) from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file(path: Path, entry: WeightEntry) -> bool:
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size != entry.size:
        return False
    return _sha256_file(path) == entry.sha256


def _mark_verified(records: dict[str, dict[str, object]], entry: WeightEntry, path: Path) -> None:
    st = path.stat()
    records[entry.rel_path] = {
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": entry.sha256,
    }


def _find_missing(
    weights_dir: Path,
    entries: list[WeightEntry],
    records: dict[str, dict[str, object]],
) -> tuple[list[WeightEntry], bool]:
    """Return ``(entries_to_download, records_changed)``.

    Any existing file whose size or SHA-256 disagrees with the manifest is removed
    so a damaged file can never be used.
    """
    to_download: list[WeightEntry] = []
    changed = False

    for entry in entries:
        target = _target_path(weights_dir, entry)
        if not target.is_file():
            if entry.rel_path in records:
                records.pop(entry.rel_path, None)
                changed = True
            to_download.append(entry)
            continue

        st = target.stat()
        if st.st_size != entry.size:
            target.unlink(missing_ok=True)
            records.pop(entry.rel_path, None)
            changed = True
            _safe_write(f"Removed damaged weight file (wrong size): {entry.rel_path}")
            to_download.append(entry)
            continue

        rec = records.get(entry.rel_path)
        if (
            isinstance(rec, dict)
            and rec.get("size") == st.st_size
            and rec.get("mtime_ns") == st.st_mtime_ns
            and rec.get("sha256") == entry.sha256
        ):
            continue

        _safe_write(f"Verifying {entry.rel_path} ...")
        if _sha256_file(target) == entry.sha256:
            _mark_verified(records, entry, target)
            changed = True
        else:
            target.unlink(missing_ok=True)
            records.pop(entry.rel_path, None)
            changed = True
            _safe_write(f"Removed damaged weight file (wrong SHA-256): {entry.rel_path}")
            to_download.append(entry)

    return to_download, changed


def _disk_probe_path(weights_dir: Path) -> Path:
    probe = weights_dir.resolve()
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    return probe


def _remaining_bytes(weights_dir: Path, pending: list[WeightEntry]) -> int:
    remaining = 0
    for entry in pending:
        part = _target_path(weights_dir, entry).with_name(f"{Path(entry.rel_path).name}.part")
        if part.is_file():
            existing = part.stat().st_size
            if 0 < existing <= entry.size:
                remaining += entry.size - existing
                continue
        remaining += entry.size
    return remaining


def _check_disk_space(weights_dir: Path, pending: list[WeightEntry]) -> None:
    needed = _remaining_bytes(weights_dir, pending)
    probe = _disk_probe_path(weights_dir)
    free = shutil.disk_usage(probe).free
    if free < needed:
        raise CameraFluxError(
            f"Not enough free disk space in {probe}: need {_format_bytes(needed)}, "
            f"have {_format_bytes(free)}. Free up space and try again."
        )


def _display_licences_and_confirm(pending: list[WeightEntry], *, assume_yes: bool) -> None:
    total_size = sum(e.size for e in pending)
    has_gemx = any(e.rel_path.startswith(_GEMX_PREFIX) for e in pending)
    has_vitmatte = any(e.rel_path.startswith(_VITMATTE_PREFIX) for e in pending)

    _safe_write("")
    _safe_write(
        f"The following model weights will be downloaded ({len(pending)} file(s), "
        f"{_format_bytes(total_size)} total):"
    )
    for entry in pending:
        _safe_write(f"  - {entry.rel_path} ({_format_bytes(entry.size)}) [{entry.licence}]")

    _safe_write("")
    _safe_write(f"Full licence texts: {_REPO_ROOT / 'licenses'}")
    _safe_write(f"Summary and links:  {_REPO_ROOT / 'THIRD_PARTY.md'}")

    if has_gemx:
        _safe_write("")
        _safe_write("Notice for GEM-X weights:")
        _safe_write(
            "  These weights are treated as covered by three licences: the NVIDIA Open Model License, "
            "the SAM License, and the DINOv3 License (see licenses/)."
        )
        _safe_write(
            "  Military, weapons, nuclear, and espionage uses are forbidden, as is reverse engineering."
        )

    if has_vitmatte:
        _safe_write("")
        _safe_write("Warning for ViTMatte weights:")
        _safe_write(
            "  The terms of ViTMatte's training data (Adobe Image Matting Dataset) are disputed. "
            "Check them before any commercial use."
        )

    if assume_yes:
        return

    if not sys.stdin.isatty():
        raise CameraFluxError(
            "Model weights must be downloaded, but there is no interactive terminal to accept "
            "their licences. Re-run in a terminal or pass --yes to accept the licences."
        )

    _safe_write("")
    try:
        answer = input("Accept these licences and download the weights? [y/N]: ")
    except EOFError as exc:
        raise CameraFluxError(
            "Could not read licence confirmation. Re-run in a terminal or pass --yes."
        ) from exc

    if answer.strip().lower() not in ("y", "yes"):
        raise CameraFluxError("Download cancelled because the licences were not accepted.")


def _content_range_start(header: str | None) -> int | None:
    if not header:
        return None
    # Expected format: "bytes <start>-<end>/<total>"
    parts = header.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bytes":
        return None
    span = parts[1].split("/")[0]
    start_str = span.split("-")[0]
    try:
        return int(start_str)
    except ValueError:
        return None


def _print_progress(label: str, done: int, total: int, *, final: bool = False) -> None:
    if total > 0:
        pct = min(100.0, 100.0 * done / total)
        line = f"  {label}: {pct:5.1f}% ({_format_bytes(done)} / {_format_bytes(total)})"
    else:
        line = f"  {label}: {_format_bytes(done)}"
    end = "\n" if final else "\r"
    _safe_write(line, end=end)


def _download_entry(
    weights_dir: Path,
    entry: WeightEntry,
    *,
    progress_offset: int = 0,
    progress_total: int = 0,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    target = _target_path(weights_dir, entry)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CameraFluxError(
            f"Weights folder is not writable: {target.parent} ({exc}). "
            "Check folder permissions and try again."
        ) from exc
    part = target.with_name(f"{target.name}.part")
    opener = urllib.request.build_opener(_NoDowngradeRedirectHandler())

    # Allow at most one restart if a stale .part file produces HTTP 416.
    for attempt in range(2):
        existing = part.stat().st_size if part.is_file() else 0
        if existing > entry.size:
            part.unlink(missing_ok=True)
            existing = 0

        if existing == entry.size and entry.size > 0:
            if _verify_file(part, entry):
                os.replace(part, target)
                return target
            part.unlink(missing_ok=True)
            existing = 0

        headers = {"User-Agent": USER_AGENT}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(entry.url, headers=headers)
        try:
            resp = opener.open(req, timeout=_TIMEOUT_S)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and attempt == 0:
                exc.close()
                if existing == entry.size and _verify_file(part, entry):
                    os.replace(part, target)
                    return target
                part.unlink(missing_ok=True)
                continue
            detail = f"HTTP {exc.code} {exc.reason}"
            exc.close()
            raise CameraFluxError(
                f"Failed to download {entry.rel_path} ({detail}). Re-run to resume."
            ) from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise CameraFluxError(
                f"Failed to download {entry.rel_path}: {exc}. Partial file kept; re-run to resume."
            ) from exc

        try:
            status = getattr(resp, "status", resp.getcode())
            if existing > 0 and status == 206:
                start = _content_range_start(resp.headers.get("Content-Range"))
                if start == existing:
                    mode = "ab"
                    downloaded = existing
                else:
                    mode = "wb"
                    downloaded = 0
            else:
                mode = "wb"
                downloaded = 0

            last_report = 0.0
            with part.open(mode) as fh:
                while True:
                    chunk = resp.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if now - last_report >= _PROGRESS_INTERVAL_S:
                        _print_progress(entry.rel_path, downloaded, entry.size)
                        if on_progress is not None:
                            on_progress(progress_offset + downloaded, progress_total)
                        last_report = now
            _print_progress(entry.rel_path, downloaded, entry.size, final=True)
            if on_progress is not None:
                on_progress(progress_offset + downloaded, progress_total)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise CameraFluxError(
                f"Download interrupted for {entry.rel_path}: {exc}. Partial file kept; re-run to resume."
            ) from exc
        finally:
            resp.close()
        break

    actual_size = part.stat().st_size if part.is_file() else -1
    if actual_size != entry.size:
        # Leave partial file if it is short (server closed early); discard if oversized.
        if actual_size > entry.size:
            part.unlink(missing_ok=True)
            raise CameraFluxError(
                f"Downloaded {entry.rel_path} had unexpected size ({actual_size} bytes, "
                f"expected {entry.size}). The damaged file was removed."
            )
        raise CameraFluxError(
            f"Download incomplete for {entry.rel_path} ({actual_size} of {entry.size} bytes). "
            "Partial file kept; re-run to resume."
        )

    actual_sha = _sha256_file(part)
    if actual_sha != entry.sha256:
        part.unlink(missing_ok=True)
        raise CameraFluxError(
            f"Checksum mismatch for {entry.rel_path} (expected {entry.sha256[:12]}..., "
            f"got {actual_sha[:12]}...). The damaged file was removed."
        )

    os.replace(part, target)
    return target


def ensure_weights(
    weights_dir: Path,
    *,
    vitmatte: bool = False,
    assume_yes: bool = False,
    fill: bool = True,
    depth: bool = False,
    on_stage_start: Callable[[], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    """Verify required model weights in ``weights_dir`` and download missing ones.

    Reads all ``camera_flux/*/weights.json`` manifests, displays licences and
    asks for consent before downloading, checks free disk space, resumes partial
    downloads, and verifies exact byte size and SHA-256 before moving a file
    into place.
    """
    weights_dir = Path(weights_dir)
    _check_weights_dir(weights_dir)
    manifests = _discover_manifests()
    if not manifests:
        raise CameraFluxError(
            "No weight manifests (camera_flux/*/weights.json) were found. "
            "Make sure the pose and matte modules are installed."
        )

    entries = _load_entries(manifests, vitmatte=vitmatte, fill=fill, depth=depth)
    records = _load_verified(weights_dir)
    pending, records_changed = _find_missing(weights_dir, entries, records)

    if records_changed and not pending:
        _save_verified(weights_dir, records)

    if not pending:
        return

    _check_disk_space(weights_dir, pending)
    _ensure_weights_dir_writable(weights_dir)
    _display_licences_and_confirm(pending, assume_yes=assume_yes)

    if records_changed:
        _save_verified(weights_dir, records)

    if on_stage_start is not None:
        on_stage_start()
    total_bytes = sum(e.size for e in pending)
    done_bytes = 0
    if on_progress is not None:
        on_progress(0, total_bytes)

    for entry in pending:
        target = _download_entry(
            weights_dir,
            entry,
            progress_offset=done_bytes,
            progress_total=total_bytes,
            on_progress=on_progress,
        )
        done_bytes += entry.size
        _mark_verified(records, entry, target)
        _save_verified(weights_dir, records)

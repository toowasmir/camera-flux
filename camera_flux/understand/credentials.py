"""Keys and tokens, encrypted for the Windows user (DPAPI), outside the repository.

Nothing here is ever printed, logged or put into an error message.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from camera_flux.types import CameraFluxError

KEY_PROVIDERS = ("openai", "gemini", "claude")
REPLACE_SECONDS = 2.0
# Data that could not be written yet. A renewed token exists nowhere else, so it is kept and written later.
_unsaved: dict | None = None


def _store_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / "AppData" / "Local") / "camera-flux"


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_char))]


def _dpapi(data: bytes, protect: bool) -> bytes:
    if sys.platform != "win32":
        raise CameraFluxError("Saving keys needs Windows. Use the local AI provider instead.")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    buffer = ctypes.create_string_buffer(data, len(data))
    source = _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))
    result = _Blob()
    function = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    # 1 = CRYPTPROTECT_UI_FORBIDDEN; without the machine flag only this Windows user can decrypt.
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError(ctypes.get_last_error(), "DPAPI failed")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        kernel32.LocalFree(result.data)


def _retry(action: Callable[[], object]) -> object:
    """Windows refuses to replace or open a file while another program has it open: wait a little."""
    deadline = time.monotonic() + REPLACE_SECONDS
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def _write(data: dict) -> None:
    global _unsaved
    _unsaved = copy.deepcopy(data)
    temporary = _store_dir() / "credentials.new"
    try:
        temporary.write_bytes(_dpapi(json.dumps(data).encode(), protect=True))
        _retry(lambda: os.replace(temporary, _store_dir() / "credentials.bin"))
    except OSError:
        raise CameraFluxError(
            "The sign-in or key could not be saved: the file is in use or cannot be written. Try again."
        ) from None
    _unsaved = None


def _read() -> dict:
    if _unsaved is not None:
        return copy.deepcopy(_unsaved)
    try:
        raw = _retry((_store_dir() / "credentials.bin").read_bytes)
    except FileNotFoundError:
        return {}
    except OSError:
        raise CameraFluxError("The saved keys cannot be read: the file is in use. Try again.") from None
    try:
        data = json.loads(_dpapi(raw, protect=False))
    except (OSError, ValueError):
        return {}  # written by another Windows user, or damaged: sign in again
    return data if isinstance(data, dict) else {}


@contextlib.contextmanager
def locked(wait: float = 90.0) -> Iterator[dict]:
    """The stored data, for one process at a time; changes are saved when the block ends well."""
    folder = _store_dir()
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "credentials.lock", "a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            deadline = time.monotonic() + wait
            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise CameraFluxError("The saved sign-in is in use by another camera-flux. Try again.") from None
                    time.sleep(0.1)
        try:
            data = _read()
            before = copy.deepcopy(data)
            yield data
            if data != before or _unsaved is not None:
                _write(data)
        finally:
            if sys.platform == "win32":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _expect_key_provider(provider: str) -> None:
    if provider not in KEY_PROVIDERS:
        raise CameraFluxError(f"A key can be saved for: {', '.join(KEY_PROVIDERS)}.")


def save_key(provider: str, key: str) -> None:
    _expect_key_provider(provider)
    key = key.strip()
    if not 8 <= len(key) <= 500 or not key.isascii() or not key.isprintable() or " " in key:
        raise CameraFluxError("This does not look like an API key. Copy the whole key, without spaces.")
    with locked() as data:
        data.setdefault("keys", {})[provider] = key


def load_key(provider: str) -> str | None:
    """For the providers only."""
    return _read().get("keys", {}).get(provider)


def status() -> dict:
    """What is ready, without any secret: {provider: bool} and {"chatgpt": {"ready", "account"}}."""
    data = _read()
    out: dict = {name: name in data.get("keys", {}) for name in KEY_PROVIDERS}
    session = data.get("chatgpt", {})
    ready = bool(session.get("refresh_token") and session.get("plan_usage"))
    out["chatgpt"] = {"ready": ready, "account": session.get("email", "") if session.get("refresh_token") else ""}
    return out


def forget(provider: str) -> str | None:
    """Delete a key or sign out. Returns a note for the user if something could not be confirmed."""
    if provider == "chatgpt":
        from camera_flux.understand import chatgpt

        return chatgpt.sign_out()
    _expect_key_provider(provider)
    with locked() as data:
        data.get("keys", {}).pop(provider, None)
    return None


def chatgpt_sign_in(open_browser: Callable[[str], object], *, timeout: float = 300.0) -> str:
    """Sign in with ChatGPT in the browser. Returns the account's e-mail address for display."""
    from camera_flux.understand import chatgpt

    return chatgpt.sign_in(open_browser, timeout=timeout)

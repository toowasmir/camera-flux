"""Setting up the optional AI from the window. A stored key never goes back to the page."""

from __future__ import annotations

import threading
import webbrowser
from pathlib import Path

from camera_flux.types import CameraFluxError

PROVIDERS = ("local", "chatgpt", "openai", "gemini", "claude")
_LOCAL_FILE = ".local-ai"  # the address of the local model server is not a secret


def local_address(folder: Path) -> str:
    try:
        return (folder / _LOCAL_FILE).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""


class AiSetup:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = threading.Lock()
        self._signing_in = False
        self._error = ""

    def status(self) -> dict[str, object]:
        """Which providers are set up; none when the understanding step is not installed."""
        try:
            from camera_flux.understand import credentials

            ready = credentials.status()
            account = ready.get("chatgpt")
            account = account if isinstance(account, dict) else {"ready": bool(account)}
            providers = {name: bool(ready.get(name)) for name in PROVIDERS}
            providers["chatgpt"] = bool(account.get("ready"))
            providers["local"] = bool(local_address(self.folder))
        except Exception:
            return {"providers": {}}
        with self._lock:
            return {
                "providers": providers,
                "account": str(account.get("account", "")),
                "signing_in": self._signing_in,
                "error": self._error,
            }

    def _sign_in(self) -> None:
        error = ""
        try:
            from camera_flux.understand import credentials

            credentials.chatgpt_sign_in(webbrowser.open)
        except CameraFluxError as exc:
            error = str(exc)
        except Exception as exc:
            error = f"The sign-in did not work ({type(exc).__name__})."
        with self._lock:
            self._signing_in, self._error = False, error

    def setup(self, body: dict[str, object]) -> tuple[int, dict[str, object]]:
        action, provider, key = body.get("action"), body.get("provider"), body.get("key")
        key = key.strip() if isinstance(key, str) else ""
        if (
            provider not in PROVIDERS
            or action not in ("save", "forget", "sign_in")
            or (action == "save" and (not key or provider == "chatgpt"))
            or (action == "sign_in" and provider != "chatgpt")
        ):
            return 400, {"error": "Invalid AI setup request."}
        note = None
        try:
            from camera_flux import understand
            from camera_flux.understand import credentials

            if action == "sign_in":
                with self._lock:
                    start, self._signing_in, self._error = not self._signing_in, True, ""
                if start:
                    threading.Thread(target=self._sign_in, daemon=True).start()
            elif provider == "local":
                if action == "save":
                    understand.get_provider("local", base_url=key)  # refuses other computers
                    (self.folder / _LOCAL_FILE).write_text(key, encoding="utf-8")
                else:
                    (self.folder / _LOCAL_FILE).unlink(missing_ok=True)
            elif action == "save":
                credentials.save_key(provider, key)
            else:
                note = credentials.forget(provider)
        except CameraFluxError as exc:
            message = str(exc)
            return 400, {"error": message.replace(key, "***") if key else message}
        except Exception as exc:  # the text of an unknown error could contain the key
            return 500, {"error": f"The AI could not be set up ({type(exc).__name__})."}
        return 200, {**self.status(), "note": note}

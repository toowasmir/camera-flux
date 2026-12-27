"""Entry point for ``python -m camera_flux.ui``."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Callable

from camera_flux.ui import _window
from camera_flux.ui.server import (
    AppState,
    InstanceAlreadyRunningError,
    InstanceLock,
    REPO_ROOT,
    create_server,
    wait_for_existing_instance,
)


def _find_edge() -> Path | None:
    if os.name != "nt":
        return None
    on_path = shutil.which("msedge")
    if on_path:
        return Path(on_path)
    for root in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if not root:
            continue
        candidate = Path(root) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
        if candidate.is_file():
            return candidate
    return None


def _open_window(url: str) -> None:
    """The fallbacks: an Edge application window, else the default browser."""
    edge = _find_edge()
    if edge is not None:
        try:
            subprocess.Popen(
                [str(edge), f"--app={url}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except OSError:
            pass
    webbrowser.open(url)


def _show(make_url: Callable[[], str], output_root: Path) -> bool:
    """True: our own window was shown and has been closed. False: a browser was asked instead."""
    if _window.run(make_url(), output_root):
        return True
    _open_window(make_url())  # a new one-time key: the first may be used up
    return False


def _busy(state: AppState) -> bool:
    job = state.get_state()["job"] or {}
    return "running" in (job.get("state"), (job.get("character") or {}).get("state"))


def _needs_console() -> bool:
    return Path(sys.executable).name.lower() == "pythonw.exe"


def _run_with_hidden_console() -> int:
    """Started by pythonw: run under python.exe with a console that has no window.

    Without any console, Cancel could not send Ctrl+Break to the job, and helper programs would
    flash their own windows. Errors at the start are shown in a message box.
    """
    log = REPO_ROOT / "output" / ".window-error.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as errors:
        code = subprocess.run(
            [str(Path(sys.executable).with_name("python.exe")), "-m", "camera_flux.ui"],
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=errors,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).returncode
    if code:
        import ctypes

        tail = log.read_text(encoding="utf-8", errors="replace").strip()[-1500:]
        ctypes.windll.user32.MessageBoxW(
            None,
            f"camera-flux could not start.\n\n{tail}\n\nRun install.bat again to repair the installation.",
            "camera-flux",
            0x10,  # error icon
        )
    return code


def _show_running_instance(output_root: Path) -> bool:
    url = wait_for_existing_instance(output_root, timeout_s=5.0)
    if url is None:
        return False
    print("camera-flux interface is already running; opening window.", flush=True)
    if not _window.focus_existing():
        # The first key is unused until now; a fallback asks for another.
        first = [url]
        _show(lambda: first.pop() if first else wait_for_existing_instance(output_root) or url, output_root)
    return True


def main() -> int:
    if _needs_console():
        return _run_with_hidden_console()

    output_root = REPO_ROOT / "output"
    lock = InstanceLock(output_root)
    if not lock.try_acquire():
        if _show_running_instance(output_root):
            return 0
        print("camera-flux is already starting or being updated; try again in a moment.", file=sys.stderr, flush=True)
        return 1

    try:
        state = AppState(output_root=output_root, instance_lock=lock)
    except InstanceAlreadyRunningError:
        lock.release()
        return 0 if _show_running_instance(output_root) else 1

    server = create_server(state)
    # Print ONLY the base address (never the one-time start key).
    print(f"camera-flux interface: {server.base_url}", flush=True)

    stop_watch = threading.Event()

    def watchdog() -> None:
        while not stop_watch.wait(5.0):
            if server.app_state.is_idle_expired():
                server.shutdown()
                return

    threading.Thread(target=watchdog, daemon=True).start()
    serving = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True)
    serving.start()

    try:
        closed = _show(lambda: f"{server.base_url}?key={server.app_state.mint_one_time_key()}", output_root)
        # Our window was closed: end at once, unless a job runs (then the 10 minute rule stays).
        if closed and not _busy(server.app_state):
            server.shutdown()
        while serving.is_alive():
            serving.join(0.5)
    except KeyboardInterrupt:
        print("\nStopping camera-flux interface...", flush=True)
        server.shutdown()
    finally:
        stop_watch.set()
        server.server_close()
        server.app_state.shutdown()
        time.sleep(0.05)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Entry point for ``python -m camera_flux.ui``."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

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


def main() -> int:
    output_root = REPO_ROOT / "output"
    lock = InstanceLock(output_root)
    if not lock.try_acquire():
        existing_url = wait_for_existing_instance(output_root, timeout_s=5.0)
        if existing_url is not None:
            print("camera-flux interface is already running; opening window.", flush=True)
            _open_window(existing_url)
            return 0
        print("camera-flux interface is already starting; try again in a moment.", flush=True)
        return 1

    try:
        state = AppState(output_root=output_root, instance_lock=lock)
    except InstanceAlreadyRunningError:
        lock.release()
        existing_url = wait_for_existing_instance(output_root, timeout_s=5.0)
        if existing_url is not None:
            print("camera-flux interface is already running; opening window.", flush=True)
            _open_window(existing_url)
            return 0
        return 1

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
    threading.Thread(target=_open_window, args=(server.start_url,), daemon=True).start()

    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopping camera-flux interface...", flush=True)
    finally:
        stop_watch.set()
        server.server_close()
        server.app_state.shutdown()
        time.sleep(0.05)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

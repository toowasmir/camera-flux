"""The program window of its own (pywebview with the WebView2 of Windows).

The address holds a one-time key: it is never printed, logged or saved here.
"""

from __future__ import annotations

import ctypes
import json
import sys
import threading
import time
import urllib.parse
from pathlib import Path

TITLE = "camera-flux"
APP_ID = "camera-flux.window"
BACKGROUND = "#2e2e2e"  # --panel in static/app.css
MIN_SIZE = (760, 560)
DEFAULT_GEOMETRY = {"x": None, "y": None, "width": 1240, "height": 840, "maximized": False}
ICON = Path(__file__).resolve().parents[2] / "assets" / "icon.ico"
LOAD_TIMEOUT_S = 30.0


def load_geometry(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        shape = dict(DEFAULT_GEOMETRY)
        for name in ("width", "height"):
            shape[name] = int(data.get(name, shape[name]))
        if data.get("x") is not None and data.get("y") is not None:
            shape["x"], shape["y"] = int(data["x"]), int(data["y"])
        shape["maximized"] = data.get("maximized") is True
    except (OSError, ValueError, TypeError, AttributeError, OverflowError):
        return dict(DEFAULT_GEOMETRY)
    shape["width"] = max(shape["width"], MIN_SIZE[0])
    shape["height"] = max(shape["height"], MIN_SIZE[1])
    return shape


def save_geometry(path: Path, shape: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(shape), encoding="utf-8")
    except OSError:
        pass


def webview2_present() -> bool:
    """Without the runtime pywebview would fall back to Internet Explorer and write to the registry."""
    if sys.platform != "win32":
        return False
    import winreg

    key = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for root, path in (
        (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\WOW6432Node\\" + key),
        (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\" + key),
        (winreg.HKEY_CURRENT_USER, "SOFTWARE\\" + key),
    ):
        try:
            with winreg.OpenKey(root, path) as handle:
                if winreg.QueryValueEx(handle, "pv")[0] not in ("", "0.0.0.0"):
                    return True
        except OSError:
            pass
    return False


def focus_existing() -> bool:
    """Bring a camera-flux window that is already open to the front."""
    if sys.platform != "win32":
        return False
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def look(hwnd, _):
        title, kind = ctypes.create_unicode_buffer(64), ctypes.create_unicode_buffer(64)
        user32.GetWindowTextW(hwnd, title, 64)
        user32.GetClassNameW(hwnd, kind, 64)
        # WindowsForms: our own window, not an Explorer folder or browser tab of the same name.
        if title.value == TITLE and kind.value.startswith("WindowsForms") and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
            return False
        return True

    user32.EnumWindows(look, 0)
    if not found:
        return False
    hwnd = wintypes.HWND(found[0])
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)
    return True


def _on_a_screen(shape: dict) -> bool:
    """False when the remembered place is on a screen that is no longer there."""
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    scale = user32.GetDpiForSystem() / 96
    left, top = shape["x"] * scale, shape["y"] * scale
    title_bar = wintypes.RECT(int(left) + 40, int(top), int(left + shape["width"] * scale) - 40, int(top) + 30)
    return bool(user32.MonitorFromRect(ctypes.byref(title_bar), 0))  # 0: null if on no screen


def _placement(handle: int) -> dict:
    """Place and size of the window when not maximised, in the units pywebview takes."""
    from ctypes import wintypes

    class Placement(ctypes.Structure):
        _fields_ = [("length", wintypes.UINT), ("flags", wintypes.UINT), ("show", wintypes.UINT),
                    ("minimised", wintypes.POINT), ("maximised", wintypes.POINT), ("normal", wintypes.RECT)]

    user32 = ctypes.WinDLL("user32")
    place = Placement(length=ctypes.sizeof(Placement))
    if not user32.GetWindowPlacement(wintypes.HWND(handle), ctypes.byref(place)):
        return {}
    scale = user32.GetDpiForWindow(wintypes.HWND(handle)) / 96 or 1
    rect = place.normal
    # 3: maximised; 2: minimised, and flag 2 then means it was maximised before.
    return {
        "x": round(rect.left / scale),
        "y": round(rect.top / scale),
        "width": round((rect.right - rect.left) / scale),
        "height": round((rect.bottom - rect.top) / scale),
        "maximized": place.show == 3 or (place.show == 2 and bool(place.flags & 2)),
    }


def _forget_history(storage: Path) -> None:
    """The browser engine keeps visited addresses; the start address carried the (used) key."""
    for path in [*storage.glob("EBWebView/*/History*"), *storage.glob("EBWebView/*/Favicons*")]:
        try:
            path.unlink()
        except OSError:
            pass


def run(url: str, output_root: Path) -> bool:
    """Show the window and wait until it is closed. False: it could not be shown."""
    if not webview2_present():
        return False
    try:
        return _run(url, Path(output_root))
    except Exception as exc:  # noqa: BLE001 - any failure here means: use the browser
        # The message of the exception could hold the address, so only its type is printed.
        print(f"The camera-flux window did not start ({type(exc).__name__}).", file=sys.stderr, flush=True)
        return False


def _run(url: str, output_root: Path) -> bool:
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    ctypes.windll.user32.SetProcessDPIAware()
    import webview
    from webview.platforms import edgechromium

    parts = urllib.parse.urlsplit(url)
    own_pages = f"{parts.scheme}://{parts.netloc}/"
    elsewhere = edgechromium.EdgeChrome.on_new_window_request

    def new_window(self, sender, args):
        address = str(args.get_Uri())
        if not address.startswith(own_pages):
            return elsewhere(self, sender, args)  # other sites: the default browser
        # A picture of our own server needs our cookie, which the default browser does not have.
        args.set_Handled(True)
        threading.Thread(
            target=webview.create_window,
            args=(TITLE, address),
            kwargs={"background_color": BACKGROUND},
            daemon=True,
        ).start()

    edgechromium.EdgeChrome.on_new_window_request = new_window

    state_file = output_root / ".window.json"
    storage = output_root / ".webview"
    shape = load_geometry(state_file)
    if shape["x"] is not None and not _on_a_screen(shape):
        shape["x"] = shape["y"] = None
    window = webview.create_window(
        TITLE,
        url,
        width=shape["width"],
        height=shape["height"],
        x=shape["x"],
        y=shape["y"],
        maximized=shape["maximized"],
        min_size=MIN_SIZE,
        background_color=BACKGROUND,
        text_select=True,
        zoomable=True,
    )

    def remember():
        shape.update(_placement(window.native.Handle.ToInt64()))

    window.events.closing += remember

    blank: list[bool] = []

    def watch():
        """A WebView2 that fails to start leaves an empty window: close it and use the browser."""
        end = time.monotonic() + LOAD_TIMEOUT_S
        while time.monotonic() < end:
            if window.events.loaded.wait(0.2) or window.events.closed.is_set():
                return
        blank.append(True)
        window.destroy()

    _forget_history(storage)
    # private_mode off keeps the chosen language (localStorage). No js_api, no developer tools.
    webview.start(
        watch,
        gui="edgechromium",
        debug=False,
        private_mode=False,
        storage_path=str(storage),
        icon=str(ICON) if ICON.is_file() else None,
    )
    save_geometry(state_file, shape)
    _forget_history(storage)
    return not blank

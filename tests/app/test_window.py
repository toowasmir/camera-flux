"""The program window: place memory, fallback order, start and end rules. No real window here."""

from __future__ import annotations

import json
import sys

import pytest

from camera_flux.ui import __main__ as entry
from camera_flux.ui import _window


def test_geometry_round_trip(tmp_path):
    path = tmp_path / ".window.json"
    _window.save_geometry(path, {"x": 10, "y": 20, "width": 1000, "height": 700, "maximized": True})
    assert _window.load_geometry(path) == {"x": 10, "y": 20, "width": 1000, "height": 700, "maximized": True}


@pytest.mark.parametrize("text", ["", "not json", "[1]", '{"width": "big"}', '{"width": 1e999}'])
def test_damaged_geometry_gives_defaults(tmp_path, text):
    path = tmp_path / ".window.json"
    path.write_text(text, encoding="utf-8")
    assert _window.load_geometry(path) == _window.DEFAULT_GEOMETRY


def test_geometry_is_never_smaller_than_the_minimum(tmp_path):
    path = tmp_path / ".window.json"
    path.write_text(json.dumps({"width": 1, "height": 1}), encoding="utf-8")
    shape = _window.load_geometry(path)
    assert (shape["width"], shape["height"]) == _window.MIN_SIZE


class _State:
    def __init__(self, job):
        self.job = job

    def get_state(self):
        return {"job": self.job}


@pytest.mark.parametrize(
    "job, busy",
    [
        (None, False),
        ({"state": "done"}, False),
        ({"state": "running"}, True),
        ({"state": "done", "character": {"state": "running"}}, True),
        ({"state": "done", "character": {"state": "done"}}, False),
    ],
)
def test_busy(job, busy):
    assert entry._busy(_State(job)) is busy


def test_own_window_first_then_the_old_ways_with_a_new_key(monkeypatch):
    seen = []
    keys = iter(["one", "two"])
    monkeypatch.setattr(entry._window, "run", lambda url, output: seen.append(("own", url)) or False)
    monkeypatch.setattr(entry, "_open_window", lambda url: seen.append(("browser", url)))
    own = entry._show(lambda: next(keys), None)
    assert own is False
    assert seen == [("own", "one"), ("browser", "two")]


def test_own_window_closed_needs_no_browser(monkeypatch):
    monkeypatch.setattr(entry._window, "run", lambda url, output: True)
    monkeypatch.setattr(entry, "_open_window", lambda url: pytest.fail("browser opened"))
    assert entry._show(lambda: "url", None) is True


def test_no_webview2_means_no_own_window(monkeypatch, tmp_path):
    monkeypatch.setattr(_window, "webview2_present", lambda: False)
    assert _window.run("http://127.0.0.1:1/?key=secret", tmp_path) is False
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name, hidden", [("pythonw.exe", True), ("PythonW.exe", True), ("python.exe", False)])
def test_only_pythonw_is_restarted_with_a_hidden_console(monkeypatch, tmp_path, name, hidden):
    monkeypatch.setattr(sys, "executable", str(tmp_path / name))
    assert entry._needs_console() is hidden


def test_version():
    import camera_flux

    assert camera_flux.__version__ == "0.4.0"


def test_visited_addresses_are_forgotten(tmp_path):
    profile = tmp_path / "EBWebView" / "Default"
    profile.mkdir(parents=True)
    for name in ("History", "History-journal", "Favicons", "Preferences"):
        (profile / name).write_text("x")
    _window._forget_history(tmp_path)
    assert [p.name for p in profile.iterdir()] == ["Preferences"]

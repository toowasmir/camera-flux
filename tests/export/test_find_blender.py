"""Unit tests for find_blender using fake folders and mocked version probes."""

from __future__ import annotations

from pathlib import Path

import pytest

from camera_flux.export import find_blender
from camera_flux.export import blender_runner as runner
from camera_flux.types import CameraFluxError


def _make_fake(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("fake", encoding="utf-8")
    return path


def test_find_blender_explicit_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = _make_fake(tmp_path / "Blender 4.5" / "blender.exe")
    monkeypatch.setattr(runner, "_blender_version", lambda p: (4, 5, 18))
    assert find_blender(exe) == exe.resolve()


def test_find_blender_explicit_missing(tmp_path: Path) -> None:
    missing = tmp_path / "nope" / "blender.exe"
    with pytest.raises(CameraFluxError, match="not found"):
        find_blender(missing)


def test_find_blender_explicit_too_old(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = _make_fake(tmp_path / "Blender 4.2" / "blender.exe")
    monkeypatch.setattr(runner, "_blender_version", lambda p: (4, 2, 23))
    with pytest.raises(CameraFluxError, match="too old"):
        find_blender(exe)


def test_find_blender_explicit_invalid_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = _make_fake(tmp_path / "not_blender.exe")
    monkeypatch.setattr(runner, "_blender_version", lambda p: None)
    with pytest.raises(CameraFluxError, match="Could not determine"):
        find_blender(exe)


def test_find_blender_picks_newest_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pf = tmp_path / "Program Files"
    old_42 = _make_fake(pf / "Blender Foundation" / "Blender 4.2" / "blender.exe")
    lts_45 = _make_fake(pf / "Blender Foundation" / "Blender 4.5" / "blender.exe")
    lts_52 = _make_fake(pf / "Blender Foundation" / "Blender 5.2" / "blender.exe")
    on_path = _make_fake(tmp_path / "bin" / "blender.exe")

    versions = {
        old_42.resolve(): (4, 2, 23),
        lts_45.resolve(): (4, 5, 18),
        lts_52.resolve(): (5, 2, 6),
        on_path.resolve(): (5, 0, 1),
    }
    monkeypatch.setattr(runner.sys, "platform", "win32")
    monkeypatch.setattr(runner, "_path_blenders", lambda env: [on_path])
    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(runner, "_blender_version", lambda p: versions.get(p.resolve()))

    assert find_blender() == lts_52.resolve()


def test_find_blender_returns_none_when_only_old(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pf = tmp_path / "Program Files"
    old_42 = _make_fake(pf / "Blender Foundation" / "Blender 4.2" / "blender.exe")
    monkeypatch.setattr(runner.sys, "platform", "win32")
    monkeypatch.setattr(runner, "_path_blenders", lambda env: [])
    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(runner, "_blender_version", lambda p: (4, 2, 23) if p.resolve() == old_42.resolve() else None)

    assert find_blender() is None


def test_find_blender_never_uses_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cwd_blender = _make_fake(tmp_path / "blender.exe")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner.sys, "platform", "win32")
    # Even if "." and the explicit CWD appear in PATH, _path_blenders must skip them.
    monkeypatch.setenv("PATH", f".;{tmp_path}")
    monkeypatch.delenv("ProgramFiles", raising=False)
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(runner, "_blender_version", lambda p: (5, 3, 1) if p.resolve() == cwd_blender.resolve() else None)

    assert find_blender() is None


def test_standard_blender_paths_macos_and_linux(tmp_path: Path) -> None:
    mac_home = tmp_path / "mac_home"
    fake_mac = _make_fake(mac_home / "Applications" / "Blender.app" / "Contents" / "MacOS" / "Blender")
    mac_paths = runner._standard_blender_paths("darwin", {}, mac_home)
    assert fake_mac in mac_paths

    linux_paths = runner._standard_blender_paths("linux", {}, tmp_path)
    assert Path("/usr/bin/blender") in linux_paths
    assert Path("/usr/local/bin/blender") in linux_paths
    assert Path("/snap/bin/blender") in linux_paths

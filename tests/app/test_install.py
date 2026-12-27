"""install.ps1 and update.ps1: their pure parts and whole updates from a local fake server."""

from __future__ import annotations

import functools
import hashlib
import http.server
import os
import shutil
import stat
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import pytest

from camera_flux.ui._system import InstanceLock

ROOT = Path(__file__).resolve().parents[2]
windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell")


def powershell(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", *args],
        capture_output=True, text=True, errors="replace", env=env, timeout=120,
    )


def call(script: str, expression: str) -> str:
    """Dot-source a script and evaluate an expression with its functions."""
    result = powershell("-Command", f". '{ROOT / 'scripts' / script}'; {expression}")
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.mark.parametrize("name", ["install.bat", "update.bat", "camera-flux.bat"])
def test_bat_files_have_windows_line_ends(name):
    data = (ROOT / name).read_bytes()
    assert data.count(b"\r\n") == data.count(b"\n") > 0


@pytest.mark.parametrize("name", ["common.ps1", "install.ps1", "update.ps1"])
def test_scripts_are_ascii(name):
    (ROOT / "scripts" / name).read_bytes().decode("ascii")  # PowerShell 5.1 guesses other encodings wrong


def git_output(*args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()


def manifest() -> dict[str, str]:
    lines = (ROOT / "scripts" / "shipped.txt").read_text(encoding="utf-8").splitlines()
    return {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in lines}


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r", b"")).hexdigest()  # line ends do not count


REGENERATE = "run: powershell -ExecutionPolicy Bypass -File scripts\\update.ps1 -WriteManifest"


def test_manifest_lists_what_git_ships():
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        pytest.skip("not a git checkout")
    assert list(manifest()) == git_output("ls-files"), REGENERATE


def test_manifest_hashes_are_current():
    """Only on master: a stale hash is safe (one copy too many), so other branches are not held up."""
    if not shutil.which("git") or git_output("branch", "--show-current") != ["master"]:
        pytest.skip("the manifest is written on master")
    stale = [n for n, h in manifest().items() if h != "-" and h != content_hash((ROOT / n).read_bytes())]
    assert not stale, REGENERATE


@windows
def test_gpu_answer():
    out = call("install.ps1", "@('617.42, 12227','580.88, 8188','560.94, 12282','617.42, 6144','no devices') | "
                              "ForEach-Object { '[' + (Get-GpuProblem $_) + ']' }").splitlines()
    assert out[0] == out[1] == "[]"
    assert "too old" in out[2] and "8 GB" in out[3] and "not understood" in out[4]


@windows
@pytest.mark.parametrize(
    "path, words",
    [
        (r"C:\camera-flux", []),
        (r"C:\My Files\camera-flux", ["spaces"]),
        ("C:\\Belg\u00e9\\cf", ["non-English"]),
        (r"C:\x\OneDrive - Firm\cf", ["spaces", "OneDrive"]),
        (r"\\server\share\cf", ["network"]),
        ("C:\\" + "a" * 100, ["very long"]),
    ],
)
def test_path_warnings(path, words):
    literal = f"'{path}'" if path.isascii() else f"-join [char[]]@({','.join(str(ord(c)) for c in path)})"
    out = call("install.ps1", f"Get-PathWarnings ({literal}) ''").splitlines()
    assert len(out) == len(words), out
    for line, word in zip(out, words):
        assert word in line


@windows
def test_needed_space():
    assert call("install.ps1", "Get-NeededGB 0 0; Get-NeededGB 5 0; Get-NeededGB 4.5 8.4").replace(",", ".").split() == ["13", "9", "0.6"]


@windows
def test_venv_state(tmp_path):
    venv = tmp_path / "venv"
    state = lambda: call("install.ps1", f"Get-VenvState '{venv}'")
    assert state() == "none"
    venv.mkdir()
    assert state() == "broken"  # stopped before Python was put in
    shutil.rmtree(venv)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    assert state() == "ok"
    (venv / "camera-flux.installing").write_text("x")
    assert state() == "interrupted"


@windows
def test_downloads_only_over_https():
    out = call("install.ps1", "try { Save-Download 'http://example.org/x' 'x' } catch { $_.Exception.Message }")
    assert "unsafe" in out


@windows
def test_lock_is_the_one_of_the_program(tmp_path):
    ask = f"$l = Lock-Program '{tmp_path}'; if ($l) {{ 'free'; $l.Dispose() }} else {{ 'taken' }}"
    lock = InstanceLock(tmp_path / "output")
    assert lock.try_acquire()
    try:
        assert call("install.ps1", ask) == "taken"
    finally:
        lock.release()
    assert call("install.ps1", ask) == "free"


@windows
def test_shortcut(tmp_path):
    call("install.ps1", f"New-Shortcut '{ROOT}' '{tmp_path}'")
    data = (tmp_path / "camera-flux.lnk").read_bytes()
    assert "camera-flux.bat".encode("utf-16-le") in data or b"camera-flux.bat" in data


@windows
def test_this_tree_passes_as_a_new_version():
    assert call("update.ps1", f"'[' + (Get-ArchiveProblem '{ROOT}') + ']'") == "[]"


# --- updates -----------------------------------------------------------------


def write(folder: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


def program(version: str, **extra: str) -> dict[str, str]:
    """A tiny camera-flux with the real launchers and update scripts."""
    files = {
        "main.py": f"# {version}\n",
        "camera_flux/__init__.py": f'''"""camera-flux: test."""\n__version__ = "{version}"\n''',
        "requirements/torch.txt": "torch==1\n",
        "scripts/install.ps1": "exit 42\n",
        **extra,
    }
    for name in ("scripts/common.ps1", "scripts/update.ps1", "scripts/restore.ps1",
                 "camera-flux.bat", "install.bat", "update.bat"):
        files.setdefault(name, (ROOT / name).read_bytes().decode("ascii"))
    lines = [f"{content_hash(text.encode())}  {name}\n" for name, text in files.items()]
    files["scripts/shipped.txt"] = "".join(lines) + "-  scripts/shipped.txt\n"
    return files


@pytest.fixture
def server(tmp_path):
    folder = tmp_path / "server"
    folder.mkdir()

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def publish(version: str, files: dict[str, str]) -> None:
        (folder / "version.txt").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
        with zipfile.ZipFile(folder / "main.zip", "w") as archive:
            for name, text in files.items():
                archive.writestr(f"camera-flux-main/{name}", text)

    publish.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield publish
    httpd.shutdown()
    httpd.server_close()


def update(folder: Path, url: str) -> subprocess.CompletedProcess:
    return powershell("-File", str(folder / "scripts" / "update.ps1"), "-NonInteractive",
                      "-VersionUrl", f"{url}/version.txt", "-ArchiveUrl", f"{url}/main.zip")


def snapshot(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8", errors="replace")
        for p in folder.rglob("*")
        if p.is_file() and p.name != ".ui.guard"
    }


MINE = {
    "input/clip.mp4": "video",
    "output/clip/motion.bvh": "motion",
    "weights/model.bin": "model",
    ".venv/pyvenv.cfg": "venv",
    ".tools/uv.exe": "uv",
    "notes.txt": "mine",
    "camera_flux/my_script.py": "mine",
}


@windows
def test_update_replaces_only_program_files(tmp_path, server):
    app = tmp_path / "my app"
    write(app, {**program("0.4.0", **{"camera_flux/old.py": "old"}), **MINE, "added.py": "my own file"})
    new = program("0.5.0", **{"camera_flux/new/part.py": "new", "added.py": "shipped now", "input/clip.mp4": "bad"})
    server("0.5.0", new)
    result = update(app, server.url)
    assert result.returncode == 42, result.stdout + result.stderr
    after = snapshot(app)
    assert after["main.py"] == "# 0.5.0\n"
    assert after["camera_flux/new/part.py"] == "new"
    assert "camera_flux/old.py" not in after  # no longer shipped
    assert {name: after[name] for name in MINE} == MINE
    assert after["added.py"] == "shipped now" and kept(app) == {"added.py": "my own file"}
    assert not (app / ".tools" / "backup").exists() and not (app / ".tools" / "update").exists()


@windows
def test_nothing_to_do(tmp_path, server):
    app = tmp_path / "app"
    write(app, program("0.4.0"))
    server("0.4.0", program("0.4.0"))
    before = snapshot(app)
    result = update(app, server.url)
    assert result.returncode == 42 and "newest" in result.stdout
    assert snapshot(app) == before


@windows
def test_a_strange_archive_changes_nothing(tmp_path, server):
    app = tmp_path / "app"
    write(app, program("0.4.0"))
    server("0.5.0", {"readme.txt": "something else"})
    before = snapshot(app)
    result = update(app, server.url)
    assert result.returncode == 1 and "not camera-flux" in result.stdout
    assert snapshot(app) == before


@windows
def test_a_failed_update_is_taken_back(tmp_path, server):
    app = tmp_path / "app"
    write(app, {**program("0.4.0", **{"camera_flux/old.py": "old"}), **MINE})
    broken = {"requirements/torch.txt": "torch==2\n", "scripts/install.ps1": "exit 1\n", "extra.py": "new"}
    new = program("0.5.0")
    new.update(broken)
    server("0.5.0", new)
    before = snapshot(app)
    result = update(app, server.url)
    assert result.returncode == 1 and "restoring" in result.stdout, result.stdout + result.stderr
    assert snapshot(app) == before


def kept(app: Path) -> dict[str, str]:
    return {
        "/".join(p.relative_to(app).parts[2:]): p.read_bytes().decode()
        for p in (app / "kept-changes").rglob("*") if p.is_file()
    }


@windows
def test_changed_program_files_are_kept(tmp_path, server):
    app = tmp_path / "br [1]"
    old = program("0.4.0", **{"edited.py": "a\n", "crlf.py": "a\nb\n", "gone.py": "old\n", "gone_edited.py": "old\n"})
    write(app, old)
    write(app, {"edited.py": "my edit\n", "crlf.py": "a\r\nb\r\n", "gone_edited.py": "my other edit\n"})
    server("0.5.0", program("0.5.0", **{"edited.py": "b\n", "crlf.py": "c\n", "kept-changes/x": "bad"}))
    result = update(app, server.url)
    assert result.returncode == 42, result.stdout + result.stderr
    assert kept(app) == {"edited.py": "my edit\n", "gone_edited.py": "my other edit\n"}
    assert "edited.py" in result.stdout and "gone_edited.py" in result.stdout and "crlf.py" not in result.stdout
    assert (app / "edited.py").read_text() == "b\n" and not (app / "gone_edited.py").exists()


@windows
def test_a_file_of_unknown_origin_counts_as_changed(tmp_path, server):
    app = tmp_path / "app"
    files = program("0.4.0")
    files["scripts/shipped.txt"] = "-  main.py\n"
    write(app, files)
    server("0.5.0", program("0.5.0"))
    assert update(app, server.url).returncode == 42
    assert kept(app)["main.py"] == "# 0.4.0\n"


def test_kept_changes_are_ignored_by_git():
    assert "kept-changes/" in (ROOT / ".gitignore").read_text().split()


def cmd(app: Path, bat: str, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}
    return subprocess.run(["cmd.exe", "/c", str(app / bat), *args], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, errors="replace", env=env, timeout=120)


KILL_THE_UPDATER = (
    "$p = (Get-CimInstance Win32_Process -Filter \"ProcessId=$PID\").ParentProcessId\n"
    "Stop-Process -Id $p -Force\nexit 42\n"
)


@windows
@pytest.mark.parametrize("bat", ["camera-flux.bat", "install.bat", "update.bat"])
@pytest.mark.parametrize("damaged", ["scripts/common.ps1", "scripts/update.ps1"])
def test_every_launcher_repairs_a_killed_update(tmp_path, server, bat, damaged):
    app = tmp_path / "my app [1]"
    write(app, program("0.4.0", **{"camera_flux/old.py": "old"}))
    before = snapshot(app)
    new = program("0.5.0", **{"requirements/torch.txt": "torch==2\n", "scripts/install.ps1": KILL_THE_UPDATER,
                              "new.py": "new", damaged: (ROOT / damaged).read_text(encoding="ascii") + "# new\n"})
    (app / ".venv").mkdir()
    server("0.5.0", new)
    assert update(app, server.url).returncode != 0
    assert (app / "main.py").read_text() == "# 0.5.0\n"  # really stopped half way
    (app / damaged).write_text("function {", encoding="ascii")
    args = ["-NonInteractive", "-VersionUrl", f"{server.url}/none", "-ArchiveUrl", f"{server.url}/none"]
    result = cmd(app, bat, *(args if bat == "update.bat" else []))
    after = snapshot(app)
    assert {k: v for k, v in after.items() if not k.startswith((".tools/", "kept-changes/"))} == before, result.stdout
    assert not (app / ".tools" / "backup").exists()


@windows
def test_the_repair_waits_for_a_running_update(tmp_path):
    app = tmp_path / "app"
    write(app, {**program("0.4.0"), ".tools/backup/added.txt": "main.py\n"})
    shutil.copy(ROOT / "scripts" / "restore.ps1", app / ".tools" / "backup")
    lock = InstanceLock(app / "output")
    assert lock.try_acquire()
    try:
        result = cmd(app, "camera-flux.bat")
    finally:
        lock.release()
    assert result.returncode == 1 and (app / "main.py").exists()


@windows
@pytest.mark.parametrize("damaged", ["scripts/common.ps1", "scripts/update.ps1"])
def test_update_bat_fails_on_a_parse_error(tmp_path, damaged):
    app = tmp_path / "app"
    write(app, {**program("0.4.0"), damaged: "function {"})
    assert cmd(app, "update.bat", "-NonInteractive").returncode == 1


@windows
def test_a_broken_uv_is_downloaded_again(tmp_path):
    write(tmp_path, {".tools/uv.exe": "MZ cut off"})
    out = call("install.ps1", "function Save-Download { throw 'DOWNLOADING' }; "
                              f"try {{ Install-Uv '{tmp_path}' }} catch {{ $_.Exception.Message }}")
    assert out == "DOWNLOADING"


@windows
def test_download_into_a_folder_with_brackets(tmp_path, server):
    server("1.0.0", {"a": "b"})
    folder = tmp_path / "br [1]"
    folder.mkdir()
    call("install.ps1", f"Save-Download '{server.url}/version.txt' '{folder / 'v.txt'}'")
    assert "1.0.0" in (folder / "v.txt").read_text()


@windows
def test_the_lock_is_held_while_installing(tmp_path):
    if not shutil.which("nvidia-smi"):
        pytest.skip("no NVIDIA driver")
    (tmp_path / ".venv").mkdir()
    out = call("install.ps1", (
        "$NonInteractive = $true; $SkipGpuCheck = $true; "
        "function Get-GpuProblem {''}; function Get-NeededGB {0}; function Install-Uv {'uv'}; "
        "function Get-VenvState {'ok'}; function Invoke-Checked($What) "
        f"{{ $l = Lock-Program '{tmp_path}'; if ($l) {{ $l.Dispose(); Write-Host FREE }} else {{ Write-Host HELD }} }}; "
        f"Install-CameraFlux '{tmp_path}'; $l = Lock-Program '{tmp_path}'; if ($l) {{ 'RELEASED' }}"
    ))
    words = [w for w in out.split() if w in ("HELD", "FREE", "RELEASED")]
    assert words == ["HELD", "HELD", "RELEASED"]


@windows
def test_update_refuses_while_the_program_runs(tmp_path, server):
    app = tmp_path / "app"
    write(app, program("0.4.0"))
    server("0.5.0", program("0.5.0"))
    lock = InstanceLock(app / "output")
    assert lock.try_acquire()
    try:
        result = update(app, server.url)
    finally:
        lock.release()
    assert result.returncode == 1 and "running" in result.stdout
    assert (app / "main.py").read_text() == "# 0.4.0\n"


@windows
def test_changed_git_checkout_is_left_alone(tmp_path):
    if not shutil.which("git"):
        pytest.skip("no git")
    app = tmp_path / "app"
    write(app, program("0.4.0"))
    git = ["git", "-C", str(app), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
        subprocess.run(git + command, check=True, capture_output=True)
    (app / "main.py").write_text("changed", encoding="utf-8")
    result = powershell("-File", str(app / "scripts" / "update.ps1"), "-NonInteractive")
    assert result.returncode == 1 and "changed" in result.stdout
    assert (app / "main.py").read_text() == "changed"


# --- files that cannot be written ---------------------------------------------


@pytest.fixture
def hold():
    """Keep a file open in another process, as an editor or a virus scanner does: no one can replace it."""
    running = []

    def open_it(path: Path):
        code = "import sys; f = open(sys.argv[1], 'rb'); print('open', flush=True); sys.stdin.read()"
        process = subprocess.Popen([sys.executable, "-c", code, str(path)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, text=True)
        running.append(process)
        assert process.stdout.readline().strip() == "open"

        def release():
            process.communicate()

        return release

    yield open_it
    for process in running:
        if process.poll() is None:
            process.kill()


def program_files(app: Path) -> dict[str, str]:
    return {k: v for k, v in snapshot(app).items() if not k.startswith((".tools/", "kept-changes/"))}


def killed_update(app: Path, server) -> dict[str, str]:
    """An update stopped after every file was written; returns the files as they were before."""
    write(app, program("0.4.0"))
    before = snapshot(app)
    (app / ".venv").mkdir()
    server("0.5.0", program("0.5.0", **{"requirements/torch.txt": "torch==2\n", "scripts/install.ps1": KILL_THE_UPDATER}))
    assert update(app, server.url).returncode != 0
    assert (app / "main.py").read_text() == "# 0.5.0\n"
    return before


@windows
@pytest.mark.parametrize("name", ["main.py", "main.py.cf-new"])
def test_a_read_only_file_does_not_stop_an_update(tmp_path, server, name):
    app = tmp_path / "app"
    write(app, program("0.4.0"))
    if name != "main.py":
        write(app, {name: "left over"})
    os.chmod(app / name, stat.S_IREAD)
    server("0.5.0", program("0.5.0"))
    result = update(app, server.url)
    assert result.returncode == 42, result.stdout + result.stderr
    assert (app / "main.py").read_text() == "# 0.5.0\n"


@windows
def test_a_file_held_open_during_an_update(tmp_path, server, hold):
    app = tmp_path / "app"
    write(app, program("0.4.0"))
    before = snapshot(app)
    server("0.5.0", program("0.5.0"))
    release = hold(app / "main.py")
    result = update(app, server.url)
    assert result.returncode == 1 and "main.py" in result.stdout and "Close" in result.stdout, result.stdout
    assert program_files(app) == before and not (app / ".tools" / "backup").exists()
    assert "not installed" in cmd(app, "camera-flux.bat").stdout  # the launcher goes on
    release()
    assert update(app, server.url).returncode == 42


@windows
def test_a_file_held_open_during_the_repair(tmp_path, server, hold):
    app = tmp_path / "app"
    before = killed_update(app, server)
    release = hold(app / "main.py")
    result = cmd(app, "camera-flux.bat")
    assert result.returncode == 1 and "main.py" in result.stdout and "Close" in result.stdout, result.stdout
    assert (app / ".tools" / "backup" / "restore.ps1").exists()
    release()
    cmd(app, "camera-flux.bat")
    assert program_files(app) == before and not (app / ".tools" / "backup").exists()


@windows
def test_the_repair_of_read_only_files(tmp_path, server):
    app = tmp_path / "app"
    before = killed_update(app, server)
    write(app, {"main.py.cf-new": "left over"})
    for name in ("main.py", "main.py.cf-new"):
        os.chmod(app / name, stat.S_IREAD)
    result = cmd(app, "camera-flux.bat")
    assert program_files(app) == before, result.stdout
    assert not (app / ".tools" / "backup").exists()


def unfinished(app: Path, **backup: str) -> None:
    write(app, program("0.4.0"))
    write(app, {".tools/backup/files/main.py": "# 0.4.0\n", **{f".tools/backup/{k}": v for k, v in backup.items()}})
    shutil.copy(ROOT / "scripts" / "restore.ps1", app / ".tools" / "backup")


@windows
def test_identical_files_never_stop_a_launcher(tmp_path, hold):
    app = tmp_path / "app"
    unfinished(app, **{"added.txt": "new.py\n"})
    write(app, {"new.py": "new"})
    hold(app / "main.py")
    hold(app / "new.py")  # not part of the old version: may stay
    hold(app / ".tools" / "backup" / "files" / "main.py")  # the backup cannot be moved away
    result = cmd(app, "camera-flux.bat")
    assert "not installed" in result.stdout, result.stdout
    assert not (app / ".tools" / "backup" / "restore.ps1").exists()


@windows
def test_a_complete_new_version_is_not_taken_back(tmp_path):
    app = tmp_path / "app"
    unfinished(app, complete="")
    write(app, {"main.py": "# 0.5.0\n"})
    result = cmd(app, "camera-flux.bat")
    assert "not installed" in result.stdout, result.stdout
    assert (app / "main.py").read_text() == "# 0.5.0\n" and not (app / ".tools" / "backup").exists()

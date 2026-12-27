import hashlib
import zipfile

from build_addon import build
from camera_flux import __version__


def test_build_is_deterministic(addon_zip, tmp_path):
    second = build(tmp_path)
    assert second.name == addon_zip.name == f"camera_flux-{__version__}.zip"
    assert hashlib.sha256(second.read_bytes()).digest() == hashlib.sha256(addon_zip.read_bytes()).digest()


def test_contents_and_permissions(addon_zip):
    with zipfile.ZipFile(addon_zip) as archive:
        names = set(archive.namelist())
        manifest = archive.read("blender_manifest.toml").decode()
        sources = b"".join(archive.read(n) for n in names if n.endswith(".py")).decode()
    assert {"__init__.py", "LICENSE", "_shared/retarget_core.py", "_shared/blender_retarget.py"} <= names
    assert not any(n.endswith(".pyc") for n in names)
    assert 'license = ["SPDX:Apache-2.0"]' in manifest
    permissions = manifest.split("[permissions]")[1]
    assert "files" in permissions and "network" not in permissions
    assert "import urllib" not in sources and "import socket" not in sources

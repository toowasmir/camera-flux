"""The add-on is tested as it ships: built into a zip first."""

import importlib
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from build_addon import build  # noqa: E402

PACKAGE = "camera_flux_addon_under_test"  # not "camera_flux", which is the program itself


@pytest.fixture(scope="session")
def addon_zip(tmp_path_factory) -> Path:
    return build(tmp_path_factory.mktemp("dist"))


@pytest.fixture(scope="session")
def addon(addon_zip, tmp_path_factory):
    """``addon("job")`` imports a module of the unpacked zip that does not need ``bpy``."""
    target = tmp_path_factory.mktemp("unpacked")
    with zipfile.ZipFile(addon_zip) as archive:
        archive.extractall(target / PACKAGE)
    sys.path.insert(0, str(target))
    yield lambda name: importlib.import_module(f"{PACKAGE}.{name}")
    sys.path.remove(str(target))

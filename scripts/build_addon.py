"""Build the Blender extension zip into ``dist/``: ``python scripts/build_addon.py [--out FOLDER]``.

The zip holds ``blender/addon/camera_flux`` and, in ``_shared/``, unchanged copies of the files the command
line uses too. The same sources give the same bytes.
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "blender" / "addon" / "camera_flux"
SHARED = {  # name in the zip: file in the repository
    "_shared/blender_retarget.py": "blender/retarget.py",
    "_shared/export_fbx.py": "blender/export_fbx.py",
    "_shared/retarget_core.py": "camera_flux/retarget_core.py",
    "_shared/system.py": "camera_flux/ui/_system.py",
}


def _text(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")  # independent of how Git checked the file out


def build(out_dir: Path) -> Path:
    files = {p.relative_to(SOURCE).as_posix(): _text(p) for p in SOURCE.rglob("*") if p.suffix in {".py", ".toml"}}
    files.update({name: _text(ROOT / source) for name, source in SHARED.items()})
    files["_shared/__init__.py"] = b""
    files["LICENSE"] = _text(ROOT / "LICENSE")
    version = re.search(rb'^version = "([^"]+)"', files["blender_manifest.toml"], re.M).group(1).decode()

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"camera_flux-{version}.zip"
    with zipfile.ZipFile(target, "w") as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, files[name])
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    print(build(parser.parse_args().out))

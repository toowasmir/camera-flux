"""Child process of the window: put a motion on a character. It runs in a job, so Cancel stops Blender too."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    from camera_flux.retarget_core import EXPORT_PRESETS

    parser = argparse.ArgumentParser(prog="camera_flux.ui._character")
    parser.add_argument("motion", type=Path)
    parser.add_argument("character", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("blender", type=Path)
    parser.add_argument("--preset", choices=EXPORT_PRESETS, default="blender")
    parser.add_argument("--in-place", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    motion, character, out, blender = args.motion, args.character, args.out, args.blender
    from camera_flux.types import CameraFluxError

    try:
        from camera_flux.retarget import apply_to_character

        report = apply_to_character(
            motion, character, out, blender, preset=args.preset, in_place=bool(args.in_place)
        )
    except CameraFluxError as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        return 1
    except Exception as exc:
        print(json.dumps({"error": f"Unexpected {type(exc).__name__}: {exc}"}), flush=True)
        return 1
    print(json.dumps({"warnings": [str(w) for w in getattr(report, "warnings", None) or ()]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

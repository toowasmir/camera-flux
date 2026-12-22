"""Child process of the window: put a motion on a character. It runs in a job, so Cancel stops Blender too."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    motion, character, out, blender = map(Path, sys.argv[1:] if argv is None else argv)
    from camera_flux.types import CameraFluxError

    try:
        from camera_flux.retarget import apply_to_character

        report = apply_to_character(motion, character, out, blender)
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

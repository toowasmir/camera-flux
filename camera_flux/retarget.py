"""Retarget a camera-flux motion (BVH) onto a user's character via headless Blender.

All bone recognition, hierarchy validation, rest-pose alignment, spine
distribution, scaling, and floor alignment run in pure Python + NumPy here so
they are fast and testable without Blender. ``blender/retarget.py`` only loads
the character, inserts the precomputed keyframes, and exports the FBX.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from camera_flux.export._io import atomic_write_text, cleanup_temp, create_exclusive_temp, ensure_parent_dir, replace_atomic
from camera_flux.export.blender_runner import find_blender, run_blender, validate_blender_exe, write_job_json
from camera_flux.retarget_core import (  # noqa: F401  (part of this module's interface)
    EXPORT_PRESETS,
    ExportPreset,
    auto_map_bones,
    compute_retarget_data,
    load_custom_bone_map,
    normalize_bone_name,
    parse_motion_bvh,
    select_armature,
    validate_mapping,
    _REQUIRED_SINGLE_SLOTS,
    _SLOT_LABELS,
    _SLOT_TO_SOMA,
    _missing_required,
    _optional_bone_warnings,
    _orthonormalize,
    _rodrigues,
    _rot_to_rotvec,
    validate_simplify,
)
from camera_flux.types import CameraFluxError

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "blender" / "retarget.py"
_SUPPORTED_EXTENSIONS = {".fbx", ".glb", ".gltf", ".vrm", ".blend"}
_RETARGET_TIMEOUT_S = 300.0

@dataclass
class RetargetReport:
    """Summary returned by ``apply_to_character``."""

    pairs: list[tuple[str, str]]  # (source SOMA name, character bone name)
    unmapped: list[str]  # character bones left at rest pose relative to their parent
    scale: float
    warnings: list[str] = field(default_factory=list)
    floor_shift_m: float = 0.0
    armature_name: str = ""
    action_name: str = ""
    preset: str = "blender"
    in_place: bool = False
    simplify: float = 0.0

    def format_short(self) -> str:
        lines = [
            f"Retargeted {len(self.pairs)} bones onto armature {self.armature_name!r} "
            f"(action {self.action_name!r}, scale={self.scale:.3f}, floor_shift={self.floor_shift_m:+.4f} m)."
        ]
        if self.preset != "blender":
            lines.append(f"Export preset: {self.preset}")
        if self.in_place:
            lines.append("In-place: horizontal root travel removed")
        if self.simplify > 0.0:
            lines.append(f"Keyframe reduction: simplify={self.simplify:.2f}")
        if self.unmapped:
            preview = ", ".join(self.unmapped[:8])
            suffix = f" (+{len(self.unmapped) - 8} more)" if len(self.unmapped) > 8 else ""
            lines.append(f"Left at rest ({len(self.unmapped)}): {preview}{suffix}")
        for w in self.warnings:
            lines.append(f"Warning: {w}")
        return "\n".join(lines)


def write_bone_map_template(
    template_path: Path,
    mapping: dict[str, str],
    missing: list[str],
    bones: list[dict[str, Any]],
) -> None:
    """Write a starter ``bones.json`` template beside the output with found bones as a guide."""
    payload: dict[str, Any] = {
        "_help": "Fill in the empty character bone names below and re-run with --bones bones.json.",
        "_missing_required": missing,
        "_found_bones": [b["name"] for b in bones],
    }
    for slot, soma_name in _SLOT_TO_SOMA.items():
        val = mapping.get(slot, "")
        if val or slot in _REQUIRED_SINGLE_SLOTS or slot in ("spine1", "chest", "neck1", "head", "left_clavicle", "right_clavicle", "left_toe", "right_toe"):
            payload[soma_name] = val
    atomic_write_text(template_path, json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Public API & CLI
# ---------------------------------------------------------------------------

def _unique_file_path(path: Path) -> Path:
    """Return ``path`` if it does not exist, else ``stem (2).suffix``, ``(3)``, etc."""
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    counter = 2
    while True:
        candidate = parent / f"{stem} ({counter}){suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _is_same_file(a: Path, b: Path) -> bool:
    """Return True if ``a`` and ``b`` refer to the same file (case/links aware)."""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    try:
        ra = os.path.normcase(str(a.resolve()))
        rb = os.path.normcase(str(b.resolve()))
        return ra == rb
    except OSError:
        return False


def _format_missing_bones_error(
    armature_name: str,
    missing: list[str],
    bones: list[dict[str, Any]],
    template_path: Path,
) -> str:
    pretty_missing = [_SLOT_LABELS.get(m, m) for m in missing]
    found_names = [b["name"] for b in bones]
    preview = ", ".join(found_names[:20])
    if len(found_names) > 20:
        preview += f", ... ({len(found_names)} total)"
    return (
        f"Could not match these body parts on {armature_name!r}: {', '.join(pretty_missing)}. "
        f"Bones found in the file: {preview or 'none'}. "
        f"A template was saved to {template_path.name} next to the output; "
        f"fill in the missing bone names and pass it with --bones {template_path}."
    )


def apply_to_character(
    motion_bvh: Path,
    character: Path,
    out: Path,
    blender: Path,
    *,
    bone_map: Path | None = None,
    with_mesh: bool = True,
    keep_heading: bool = False,
    preset: ExportPreset = "blender",
    in_place: bool = False,
    simplify: float = 0.0,
) -> RetargetReport:
    """Apply ``motion_bvh`` to ``character`` and export the result as an FBX file.

    By default (``keep_heading=False``), the whole motion is turned around the
    vertical axis so that in the first clear frame the hips face the character's
    own rest-pose forward direction and start at its horizontal origin. If the
    person in the video starts sideways, that starting direction becomes
    "forward". Pass ``keep_heading=True`` to keep the video's heading.
    ``preset`` selects engine FBX export settings (``blender``, ``unity``, or
    ``unreal``). ``in_place=True`` removes horizontal root travel while keeping
    vertical bounce and facing rotation. ``simplify`` (0.0 to 1.0) optionally
    reduces the number of exported keyframes with error-bounded decimation.
    """
    if preset not in EXPORT_PRESETS:
        raise CameraFluxError(
            f"Unknown export preset {preset!r}. Choose one of: {', '.join(EXPORT_PRESETS)}."
        )
    simplify_value = validate_simplify(simplify)
    bvh_path = Path(motion_bvh)
    char_path = Path(character)
    out_path = Path(out)
    blender_exe = validate_blender_exe(blender)

    if not bvh_path.is_file():
        raise CameraFluxError(f"Motion BVH file not found: {bvh_path}.")
    if not char_path.is_file():
        raise CameraFluxError(f"Character file not found: {char_path}.")
    if char_path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
        raise CameraFluxError(
            f"Unsupported character format {char_path.suffix!r}. Use .fbx, .glb, .gltf, .vrm, or .blend."
        )
    if _is_same_file(out_path, char_path):
        raise CameraFluxError(
            "Output file and character file are the same. "
            "Choose a different output path so the original character is not overwritten."
        )
    if not _SCRIPT_PATH.is_file():
        raise CameraFluxError(f"Blender retarget script not found: {_SCRIPT_PATH}.")

    src = parse_motion_bvh(bvh_path)
    action_name = bvh_path.resolve().parent.name or "motion"

    ensure_parent_dir(out_path)

    with tempfile.TemporaryDirectory(prefix="camera_flux_retarget_") as work_str:
        work_dir = Path(work_str)
        inspect_job = work_dir / "inspect_job.json"
        inspect_out = work_dir / "inspect_out.json"
        inspect_ok = work_dir / "inspect_ok.txt"

        write_job_json(
            inspect_job,
            {
                "mode": "inspect",
                "character_path": str(char_path.resolve()),
                "out_json": str(inspect_out),
                "sentinel_path": str(inspect_ok),
            },
        )
        run_blender(
            blender_exe,
            _SCRIPT_PATH,
            inspect_job,
            sentinel_path=inspect_ok,
            output_path=inspect_out,
            timeout_s=_RETARGET_TIMEOUT_S,
            extra_flags=("--disable-autoexec",),
            label="Character inspection in Blender",
        )
        inspect_data = json.loads(inspect_out.read_text(encoding="utf-8"))

        armature, mapping, spine_chain, neck_chain = select_armature(
            inspect_data["armatures"], bone_map
        )
        missing = _missing_required(mapping, spine_chain)
        if missing:
            template_path = _unique_file_path(out_path.parent / "bones.json")
            write_bone_map_template(template_path, mapping, missing, armature["bones"])
            raise CameraFluxError(
                _format_missing_bones_error(armature["name"], missing, armature["bones"], template_path)
            )

        left_dir, forward_dir, up_dir = validate_mapping(armature["bones"], mapping, spine_chain, neck_chain)
        animated_bones, hips_bone, local_quats, hips_loc, scale, floor_shift, pairs, unmapped, heading_warnings, _ = (
            compute_retarget_data(
                src,
                armature,
                mapping,
                spine_chain,
                neck_chain,
                left_dir,
                forward_dir,
                up_dir,
                keep_heading=keep_heading,
                in_place=in_place,
            )
        )

        # Pack float32 binary: quats (T, B, 4) + hips_loc (T, 3).
        keys_path = work_dir / "keys.bin"
        packed = np.concatenate(
            [local_quats.astype(np.float32).ravel(), hips_loc.astype(np.float32).ravel()]
        )
        keys_path.write_bytes(packed.tobytes())

        apply_job = work_dir / "apply_job.json"
        apply_ok = work_dir / "apply_ok.txt"
        meta_json = work_dir / "meta.json"
        tmp_fbx: Path | None = create_exclusive_temp(out_path, suffix=".fbx")

        try:
            write_job_json(
                apply_job,
                {
                    "mode": "apply",
                    "character_path": str(char_path.resolve()),
                    "fbx_path": str(tmp_fbx),
                    "keys_path": str(keys_path),
                    "sentinel_path": str(apply_ok),
                    "meta_json": str(meta_json),
                    "armature_name": armature["name"],
                    "action_name": action_name,
                    "fps": float(src.fps),
                    "frame_count": int(src.world_pos.shape[0]),
                    "with_mesh": bool(with_mesh),
                    "preset": preset,
                    "simplify": simplify_value,
                    "animated_bones": animated_bones,
                    "hips_bone": hips_bone,
                },
            )
            run_blender(
                blender_exe,
                _SCRIPT_PATH,
                apply_job,
                sentinel_path=apply_ok,
                output_path=tmp_fbx,
                timeout_s=_RETARGET_TIMEOUT_S,
                extra_flags=("--disable-autoexec",),
                label="Character retargeting in Blender",
            )
            replace_atomic(tmp_fbx, out_path)
            tmp_fbx = None
        finally:
            cleanup_temp(tmp_fbx)

        warnings: list[str] = list(heading_warnings)
        warnings.extend(_optional_bone_warnings(mapping))
        if meta_json.is_file():
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
            muted = meta.get("muted_constraints", [])
            if muted:
                warnings.append(
                    f"Switched off constraints on {len(muted)} bone(s) so the new motion drives them."
                )

    return RetargetReport(
        pairs=pairs,
        unmapped=unmapped,
        scale=scale,
        warnings=warnings,
        floor_shift_m=floor_shift,
        armature_name=armature["name"],
        action_name=action_name,
        preset=preset,
        in_place=bool(in_place),
        simplify=simplify_value,
    )


def _resolve_motion_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_dir():
        return p / "motion.bvh"
    return p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m camera_flux.retarget",
        description="Apply a camera-flux motion.bvh to your own rigged character.",
    )
    parser.add_argument("motion", help="Path to output/<clip> folder or motion.bvh")
    parser.add_argument("character", help="Character file (.fbx, .glb, .gltf, .vrm, .blend)")
    parser.add_argument("-o", "--out", help="Output .fbx path (default: <motion dir>/<character>_motion.fbx)")
    parser.add_argument("--bones", help="Custom JSON bone map")
    parser.add_argument("--no-mesh", action="store_true", help="Export animation only (no mesh)")
    parser.add_argument(
        "--keep-heading",
        action="store_true",
        help="Keep the video's facing direction instead of turning frame 1 forward",
    )
    parser.add_argument(
        "--preset",
        choices=EXPORT_PRESETS,
        default="blender",
        help="FBX export preset: blender (default), unity, or unreal",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Remove horizontal root travel while keeping vertical bounce and rotation",
    )
    parser.add_argument(
        "--simplify",
        type=float,
        default=0.0,
        help="Optional keyframe reduction amount from 0.0 (keep all keys) to 1.0",
    )
    parser.add_argument("--blender", help="Explicit path to Blender 4.5+ executable")
    args = parser.parse_args(argv)

    try:
        motion_bvh = _resolve_motion_path(args.motion)
        character = Path(args.character)
        out_path = (
            Path(args.out)
            if args.out
            else _unique_file_path(motion_bvh.parent / f"{character.stem}_motion.fbx")
        )
        bone_map = Path(args.bones) if args.bones else None
        blender = find_blender(Path(args.blender) if args.blender else None)
        if blender is None:
            raise CameraFluxError(
                "Blender 4.5 or newer was not found. Install Blender or pass --blender <path>."
            )
        report = apply_to_character(
            motion_bvh,
            character,
            out_path,
            blender,
            bone_map=bone_map,
            with_mesh=not args.no_mesh,
            keep_heading=bool(args.keep_heading),
            preset=args.preset,
            in_place=bool(args.in_place),
            simplify=float(args.simplify),
        )
        print(report.format_short())
        print(f"Saved: {out_path}")
        return 0
    except CameraFluxError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

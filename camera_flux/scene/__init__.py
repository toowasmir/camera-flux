"""Scene geometry detection, contact diagnostics and strict ``scene.json`` IO.

Pure NumPy/SciPy. See ``docs/ARCHITECTURE.md`` (section "Scene and moving camera (0.5)").
"""

from __future__ import annotations

from importlib import import_module

from .detect import detect_scene, scene_contact_error
from .io import read_scene_json, scene_from_dict, scene_to_dict, write_scene_json
from camera_flux.types import Scene, SceneContact, Surface

__all__ = [
    "Surface",
    "SceneContact",
    "Scene",
    "detect_scene",
    "scene_contact_error",
    "scene_to_dict",
    "scene_from_dict",
    "write_scene_json",
    "read_scene_json",
    "render_showcase",
    "fetch_polyhaven_assets",
    "estimate_depth_surfaces",
    "calibrate_metric_depth",
    "backproject_background",
    "extract_planes_ransac",
    "merge_depth_surfaces",
]

# Loaded lazily so importing ``camera_flux.scene`` never pulls OpenCV, torch or
# the Blender runner (and stays pure-CPU/fast until the optional helpers are used).
_LAZY_EXPORTS = {
    "render_showcase": ".showcase",
    "fetch_polyhaven_assets": ".showcase",
    "estimate_depth_surfaces": ".depth",
    "calibrate_metric_depth": ".depth",
    "backproject_background": ".depth",
    "extract_planes_ransac": ".depth",
    "merge_depth_surfaces": ".depth",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))

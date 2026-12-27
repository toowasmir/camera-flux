"""Scene geometry detection, contact diagnostics and strict ``scene.json`` IO.

Pure NumPy/SciPy. See ``docs/ARCHITECTURE.md`` (section "Scene and moving camera (0.5)").
"""

from __future__ import annotations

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
]

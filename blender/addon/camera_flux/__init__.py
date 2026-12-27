"""camera-flux for Blender. ``results`` and ``job`` do not need ``bpy``; everything else is in ``ui``."""


def register() -> None:
    from . import ui

    ui.register()


def unregister() -> None:
    from . import ui

    ui.unregister()

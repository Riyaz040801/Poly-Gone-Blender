"""Poly Gone — Feature-aware mesh optimizer, topology healer, and edge-flow remesher."""

from __future__ import annotations

import bpy
from bpy.props import StringProperty
from bpy.types import AddonPreferences

from . import ui
from .ui.overlay import OverlayManager


class PolyGonePreferences(AddonPreferences):
    """Add-on preferences for solver backends and viewport diagnostics."""

    bl_idname = __package__

    quadwild_executable: StringProperty(
        name="QuadWild Executable (Optional)",
        description="Only needed if you installed the separate QuadWild program. Leave empty otherwise",
        subtype="FILE_PATH",
        default="",
    )
    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        box = layout.box()
        box.label(text="Extra program (optional)", icon="PREFERENCES")
        box.prop(self, "quadwild_executable")


_CLASSES = (PolyGonePreferences,)


def register() -> None:
    """Register Poly Gone preferences, properties, operators, and UI panels."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    ui.register()


def unregister() -> None:
    """Unregister Poly Gone UI, properties, and preferences."""
    OverlayManager.disable()
    ui.unregister()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

"""Poly Gone — Feature-aware mesh optimizer, topology healer, and edge-flow remesher."""

from __future__ import annotations

import math

import bpy
from bpy.props import BoolProperty, FloatProperty, StringProperty
from bpy.types import AddonPreferences

from . import ui
from .ui.overlay import OverlayManager


class PolyGonePreferences(AddonPreferences):
    """Add-on preferences for solver backends and viewport diagnostics."""

    bl_idname = __package__

    quadwild_executable: StringProperty(
        name="QuadWild Executable (Optional)",
        description="Optional path to an external QuadWild CLI binary for the Organic Quad backend",
        subtype="FILE_PATH",
        default="",
    )
    default_auto_backup: BoolProperty(
        name="Keep Non-Destructive Backup",
        description="Automatically store original meshes in a hidden backup collection before optimizing",
        default=True,
    )
    default_crease_angle: FloatProperty(
        name="Default Crease Angle",
        description="Dihedral angle above which edges are treated as hard features",
        default=math.radians(35.0),
        min=math.radians(1.0),
        max=math.radians(179.0),
        subtype="ANGLE",
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "default_auto_backup")
        layout.prop(self, "default_crease_angle")
        box = layout.box()
        box.label(text="Optional External Solver Backend", icon="PREFERENCES")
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

"""Blender UI registration for Poly Gone."""

from __future__ import annotations

import bpy
from bpy.app.handlers import persistent

from . import operators, panels, properties
from .overlay import OverlayManager


@persistent
def _on_load_pre(_filepath: str) -> None:
    """Clear cached viewport overlay geometry before loading another blend file."""
    OverlayManager.disable()


@persistent
def _on_load_post(_filepath: str) -> None:
    """Re-attach viewport overlay if the loaded scene had ``show_overlay`` enabled."""
    scene = getattr(bpy.context, "scene", None)
    if scene is None:
        return
    settings = getattr(scene, "poly_gone", None)
    if settings is None or not settings.show_overlay:
        return
    obj = getattr(bpy.context, "active_object", None)
    OverlayManager.enable(
        bpy.context,
        obj if (obj is not None and obj.type == "MESH") else None,
        crease_angle_rad=settings.crease_angle,
        heatmap_max_pct=settings.heatmap_max_pct,
        show_creases=settings.overlay_creases,
        show_defects=settings.overlay_defects,
        show_heatmap=settings.overlay_heatmap,
    )


def register() -> None:
    """Register UI property groups, operators, panels, and file-load handlers."""
    properties.register()
    operators.register()
    panels.register()
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)


def unregister() -> None:
    """Unregister file-load handlers, overlay, panels, operators, and property groups."""
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    OverlayManager.disable()
    panels.unregister()
    operators.unregister()
    properties.unregister()

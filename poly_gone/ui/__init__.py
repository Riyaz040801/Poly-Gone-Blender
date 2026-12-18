"""Blender UI registration for Poly Gone."""

from __future__ import annotations

from . import operators, panels, properties


def register() -> None:
    """Register UI property groups, operators, and panels."""
    properties.register()
    operators.register()
    panels.register()


def unregister() -> None:
    """Unregister UI panels, operators, and property groups."""
    panels.unregister()
    operators.unregister()
    properties.unregister()

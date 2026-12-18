"""Scene PropertyGroups storing Poly Gone settings and latest mesh audit results."""

from __future__ import annotations

import math

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup


class PolyGoneAuditResult(PropertyGroup):
    """Stores the most recent mesh diagnostic audit for display in the N-Panel."""

    has_result: BoolProperty(default=False)
    object_name: StringProperty(default="")
    vertex_count: IntProperty(default=0)
    edge_count: IntProperty(default=0)
    face_count: IntProperty(default=0)
    tri_count: IntProperty(default=0)
    pure_tri_faces: IntProperty(default=0)
    quad_faces: IntProperty(default=0)
    ngon_faces: IntProperty(default=0)
    quad_ratio: FloatProperty(default=0.0, subtype="PERCENTAGE", min=0.0, max=100.0)
    non_manifold_edges: IntProperty(default=0)
    boundary_edges: IntProperty(default=0)
    loose_verts: IntProperty(default=0)
    island_count: IntProperty(default=0)
    degenerate_faces: IntProperty(default=0)
    e_poles: IntProperty(default=0)
    high_poles: IntProperty(default=0)
    sharp_edges: IntProperty(default=0)
    coplanar_redundant_edges: IntProperty(default=0)
    estimated_occluded_pct: FloatProperty(default=0.0, min=0.0, max=100.0)
    recommended_mode: StringProperty(default="HYBRID_AUTO")
    health_score: IntProperty(default=100, min=0, max=100)


class PolyGoneSettings(PropertyGroup):
    """User-facing settings for Poly Gone N-Panel (Simple & Advanced modes)."""

    ui_mode: EnumProperty(
        name="UI Mode",
        items=[
            ("SIMPLE", "Simple", "1-click presets and essential target controls"),
            ("ADVANCED", "Advanced", "Full feature thresholds, culling, and symmetry controls"),
        ],
        default="SIMPLE",
    )
    preset: EnumProperty(
        name="Preset",
        items=[
            ("GAME_ASSET", "Game Asset", "Strict triangle budget with internal culling and crease locks"),
            ("SUBD_READY", "Sub-D Ready", "Clean quad-dominant topology with minimal poles"),
            ("PRINT_WATERTIGHT", "3D Print Watertight", "Manifold watertight shell with thin/debris cleanup"),
            ("AI_CLEANUP", "AI Mesh Cleanup", "Heal fused/non-manifold AI geometry and rebuild clean flow"),
        ],
        default="AI_CLEANUP",
    )
    engine_mode: EnumProperty(
        name="Engine",
        items=[
            ("HYBRID_AUTO", "Hybrid Auto", "Auto-classify planar hard-surface vs curved organic zones"),
            ("HARD_SURFACE", "Hard-Surface", "Preserve sharp creases, flat panels, and circular holes"),
            ("ORGANIC", "Organic Quad", "Field-aligned clean quad edge flow"),
        ],
        default="HYBRID_AUTO",
    )
    target_tris: IntProperty(
        name="Target Triangles",
        description="Strict triangle budget for optimization output",
        default=10000,
        min=12,
        soft_max=500000,
    )
    crease_angle: FloatProperty(
        name="Crease Angle",
        description="Angle above which edges are locked as hard features",
        default=math.radians(35.0),
        min=math.radians(1.0),
        max=math.radians(179.0),
        subtype="ANGLE",
    )
    cull_internals: BoolProperty(
        name="Cull Hidden Internals",
        description="Strip completely occluded interior geometry before optimizing",
        default=True,
    )
    heal_non_manifold: BoolProperty(
        name="Heal Non-Manifold",
        description="Purge loose debris and repair non-manifold/open cracks before remeshing",
        default=True,
    )
    symmetry_x: BoolProperty(name="X", description="Enforce X symmetry", default=False)
    symmetry_y: BoolProperty(name="Y", description="Enforce Y symmetry", default=False)
    symmetry_z: BoolProperty(name="Z", description="Enforce Z symmetry", default=False)
    keep_backup: BoolProperty(
        name="Non-Destructive Backup",
        description="Snapshot original mesh into _PolyGone_Backups before modifying",
        default=True,
    )


_CLASSES = (PolyGoneAuditResult, PolyGoneSettings)


def register() -> None:
    """Register PropertyGroups on Scene."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.poly_gone = PointerProperty(type=PolyGoneSettings)
    bpy.types.Scene.poly_gone_audit = PointerProperty(type=PolyGoneAuditResult)


def unregister() -> None:
    """Remove Scene PropertyGroups and unregister classes."""
    if hasattr(bpy.types.Scene, "poly_gone_audit"):
        del bpy.types.Scene.poly_gone_audit
    if hasattr(bpy.types.Scene, "poly_gone"):
        del bpy.types.Scene.poly_gone
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

"""Scene PropertyGroups storing Poly Gone settings and latest audit/optimize/batch results."""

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

from ..pipeline.presets import PRESET_ENUM_ITEMS, apply_preset_to_settings
from .overlay import OverlayManager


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


class PolyGoneOptimizeResult(PropertyGroup):
    """Stores the most recent Phase 2 optimization summary for display in the N-Panel."""

    has_result: BoolProperty(default=False)
    object_name: StringProperty(default="")
    initial_tris: IntProperty(default=0)
    final_tris: IntProperty(default=0)
    culled_faces: IntProperty(default=0)
    culled_islands: IntProperty(default=0)
    manifold_repaired: BoolProperty(default=False)
    budget_met: BoolProperty(default=False)
    mean_error_pct: FloatProperty(default=0.0, min=0.0)
    max_error_pct: FloatProperty(default=0.0, min=0.0)
    engine_used: StringProperty(default="")
    backend_used: StringProperty(default="")


class PolyGoneBatchResult(PropertyGroup):
    """Stores the most recent batch optimization summary for display in the N-Panel."""

    has_result: BoolProperty(default=False)
    total_objects: IntProperty(default=0)
    succeeded: IntProperty(default=0)
    skipped: IntProperty(default=0)
    failed: IntProperty(default=0)
    total_initial_tris: IntProperty(default=0)
    total_final_tris: IntProperty(default=0)
    error_summary: StringProperty(default="")


def _on_preset_update(settings: "PolyGoneSettings", _context: bpy.types.Context) -> None:
    """Apply preset defaults to optimization settings when preset changes."""
    apply_preset_to_settings(settings, settings.preset)


def _sync_overlay_from_settings(settings: "PolyGoneSettings", context: bpy.types.Context) -> None:
    """Synchronize OverlayManager state and cached buffers with UI overlay settings."""
    if not settings.show_overlay:
        if OverlayManager.is_enabled():
            OverlayManager.disable()
        return

    obj = getattr(context, "active_object", None)
    if OverlayManager.is_enabled():
        OverlayManager.refresh(
            context,
            obj,
            crease_angle_rad=settings.crease_angle,
            heatmap_max_pct=settings.heatmap_max_pct,
            show_creases=settings.overlay_creases,
            show_defects=settings.overlay_defects,
            show_heatmap=settings.overlay_heatmap,
        )
    else:
        OverlayManager.enable(
            context,
            obj,
            crease_angle_rad=settings.crease_angle,
            heatmap_max_pct=settings.heatmap_max_pct,
            show_creases=settings.overlay_creases,
            show_defects=settings.overlay_defects,
            show_heatmap=settings.overlay_heatmap,
        )


def _on_crease_angle_update(settings: "PolyGoneSettings", context: bpy.types.Context) -> None:
    """Refresh active viewport overlay when crease angle threshold changes."""
    if OverlayManager.is_enabled() and settings.show_overlay:
        _sync_overlay_from_settings(settings, context)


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
        items=list(PRESET_ENUM_ITEMS),
        default="AI_CLEANUP",
        update=_on_preset_update,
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
    strict_budget: BoolProperty(
        name="Strict Budget",
        description="Relax feature locks if needed to strictly meet target triangle budget",
        default=True,
    )
    crease_angle: FloatProperty(
        name="Crease Angle",
        description="Angle above which edges are locked as hard features",
        default=math.radians(35.0),
        min=math.radians(1.0),
        max=math.radians(179.0),
        subtype="ANGLE",
        update=_on_crease_angle_update,
    )
    dissolve_coplanar: BoolProperty(
        name="Dissolve Coplanar",
        description="Merge redundant coplanar triangles before simplifying",
        default=True,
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
    force_watertight: BoolProperty(
        name="Force Watertight",
        description="Force manifold3d solid repair even on meshes with open boundaries",
        default=False,
    )
    lock_features: BoolProperty(
        name="Lock Features",
        description="Preserve sharp crease edges and boundaries during simplification",
        default=True,
    )
    aggressiveness: FloatProperty(
        name="Aggressiveness",
        description="Simplification aggressiveness (higher allows more geometry collapse)",
        default=7.0,
        min=0.0,
        max=10.0,
    )
    symmetry_x: BoolProperty(name="X", description="Enforce X symmetry", default=False)
    symmetry_y: BoolProperty(name="Y", description="Enforce Y symmetry", default=False)
    symmetry_z: BoolProperty(name="Z", description="Enforce Z symmetry", default=False)
    keep_backup: BoolProperty(
        name="Non-Destructive Backup",
        description="Snapshot original mesh into _PolyGone_Backups before modifying",
        default=True,
    )
    show_overlay: BoolProperty(
        name="Show Overlay",
        description="Display creases, non-manifold defects, high poles, and drift heatmap in 3D View",
        default=False,
        update=_sync_overlay_from_settings,
    )
    overlay_creases: BoolProperty(
        name="Creases",
        description="Highlight sharp crease and guide seam edges in the viewport overlay",
        default=True,
        update=_sync_overlay_from_settings,
    )
    overlay_defects: BoolProperty(
        name="Defects",
        description="Highlight non-manifold edges and 6+ valence poles in the viewport overlay",
        default=True,
        update=_sync_overlay_from_settings,
    )
    overlay_heatmap: BoolProperty(
        name="Heatmap",
        description="Display surface drift heatmap relative to the backup snapshot",
        default=True,
        update=_sync_overlay_from_settings,
    )
    heatmap_max_pct: FloatProperty(
        name="Heatmap Max Drift %",
        description="Surface drift percentage mapped to red on the overlay heatmap",
        default=2.0,
        min=0.05,
        max=25.0,
        subtype="PERCENTAGE",
        update=_sync_overlay_from_settings,
    )
    batch_scope: EnumProperty(
        name="Batch Scope",
        description="Target mesh objects for batch optimization and restore",
        items=[
            ("SELECTED", "Selected", "Process all selected mesh objects"),
            ("COLLECTION", "Collection", "Process all mesh objects inside the target collection"),
        ],
        default="SELECTED",
    )
    batch_collection: PointerProperty(
        name="Collection",
        description="Collection containing mesh objects to optimize or restore",
        type=bpy.types.Collection,
    )


_CLASSES = (PolyGoneAuditResult, PolyGoneOptimizeResult, PolyGoneBatchResult, PolyGoneSettings)


def register() -> None:
    """Register PropertyGroups on Scene."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.poly_gone = PointerProperty(type=PolyGoneSettings)
    bpy.types.Scene.poly_gone_audit = PointerProperty(type=PolyGoneAuditResult)
    bpy.types.Scene.poly_gone_opt = PointerProperty(type=PolyGoneOptimizeResult)
    bpy.types.Scene.poly_gone_batch = PointerProperty(type=PolyGoneBatchResult)


def unregister() -> None:
    """Remove Scene PropertyGroups and unregister classes."""
    if hasattr(bpy.types.Scene, "poly_gone_batch"):
        del bpy.types.Scene.poly_gone_batch
    if hasattr(bpy.types.Scene, "poly_gone_opt"):
        del bpy.types.Scene.poly_gone_opt
    if hasattr(bpy.types.Scene, "poly_gone_audit"):
        del bpy.types.Scene.poly_gone_audit
    if hasattr(bpy.types.Scene, "poly_gone"):
        del bpy.types.Scene.poly_gone
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

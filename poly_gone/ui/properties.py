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

from ..pipeline.presets import (
    PRESET_ENUM_ITEMS,
    PRESETS,
    _PRESET_SETTINGS_FIELDS,
    apply_preset_to_settings,
)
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
    """Stores the most recent optimization summary for display in the N-Panel."""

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
    quad_ratio: FloatProperty(default=0.0, subtype="PERCENTAGE", min=0.0, max=100.0)
    hard_surface_pct: FloatProperty(default=0.0, subtype="PERCENTAGE", min=0.0, max=100.0)
    coarse_funnel_used: BoolProperty(default=False)
    proxy_ref_tris: IntProperty(default=0, min=0)
    warnings_text: StringProperty(default="")
    summary_text: StringProperty(default="")
    topology_goal: StringProperty(default="CLEAN_QUADS")
    val4_ratio: FloatProperty(default=-1.0)
    pole_6p: IntProperty(default=0)
    pole_6p_ratio: FloatProperty(default=0.0)
    sliver_ratio: FloatProperty(default=0.0)
    folded_quad_count: IntProperty(default=0)
    ngon_count: IntProperty(default=0)
    face_count: IntProperty(default=0)


class PolyGoneBatchResult(PropertyGroup):
    """Stores the most recent batch optimization summary for display in the N-Panel."""

    has_result: BoolProperty(default=False)
    total_objects: IntProperty(default=0)
    succeeded: IntProperty(default=0)
    skipped: IntProperty(default=0)
    failed: IntProperty(default=0)
    failed_count: IntProperty(default=0)
    total_initial_tris: IntProperty(default=0)
    total_final_tris: IntProperty(default=0)
    initial_tris: IntProperty(default=0)
    final_tris: IntProperty(default=0)
    budget_allocation_mode: StringProperty(default="TOTAL_BUDGET")
    error_summary: StringProperty(default="")
    warnings_text: StringProperty(default="")
    summary_text: StringProperty(default="")
    topology_goal: StringProperty(default="CLEAN_QUADS")
    val4_ratio: FloatProperty(default=-1.0)
    pole_6p: IntProperty(default=0)
    pole_6p_ratio: FloatProperty(default=0.0)
    sliver_ratio: FloatProperty(default=0.0)
    folded_quad_count: IntProperty(default=0)
    ngon_count: IntProperty(default=0)
    face_count: IntProperty(default=0)


def _on_preset_update(settings: "PolyGoneSettings", _context: bpy.types.Context) -> None:
    """Apply preset defaults to optimization settings when preset changes."""
    profile = PRESETS.get(settings.preset)
    if profile is None:
        return
    goal_prop = settings.bl_rna.properties.get("topology_goal")
    valid_goals = (
        {item.identifier for item in goal_prop.enum_items}
        if goal_prop is not None
        else set()
    )
    if profile.topology_goal in valid_goals:
        apply_preset_to_settings(settings, settings.preset)
        return
    # Guard against PresetProfile.topology_goal="LEGACY" not being in Easy Mode's 3-item enum.
    for field_name in _PRESET_SETTINGS_FIELDS:
        if not hasattr(settings, field_name):
            continue
        val = getattr(profile, field_name)
        if field_name == "topology_goal" and val not in valid_goals:
            continue
        setattr(settings, field_name, val)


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
    """User-facing settings for Poly Gone N-Panel and optimization pipeline."""

    ui_mode: EnumProperty(
        name="UI Mode",
        description="Switch between plain-English Easy Mode and full Expert controls",
        items=[
            ("SIMPLE", "Easy Mode", "4 plain-English controls for clean topology and fast results"),
            ("ADVANCED", "Expert Mode", "Full feature thresholds, culling, presets, and symmetry controls"),
        ],
        default="SIMPLE",
    )
    topology_goal: EnumProperty(
        name="Goal",
        description="Choose the output topology style for optimization",
        items=[
            ("CLEAN_QUADS", "Clean Quads", "Reworkable quad edge flow preserving creases and borders"),
            ("KEEP_FLAT", "Keep Flat", "Merge flat panels cleanly with zero drift on planar faces"),
            ("ULTRA_LOW", "Ultra Low", "Aggressive triangle reduction for games and distant LODs"),
        ],
        default="CLEAN_QUADS",
    )
    quality_level: EnumProperty(
        name="Detail",
        description="Target mesh detail density in Easy Mode",
        items=[
            ("LOW", "Low", "10% density"),
            ("MEDIUM", "Medium", "25% density"),
            ("HIGH", "High", "50% density"),
        ],
        default="MEDIUM",
    )
    rearrange_mode: EnumProperty(
        name="Rearrange Mode",
        description="Strategy used when running Rearrange Topo on the active mesh",
        items=[
            ("CLEAN_QUADS", "Clean Quads", "Rebuild clean quad flow aligned to sharp creases and borders"),
            ("REBUILD_FLAT", "Rebuild Flat", "Dissolve redundant diagonals on flat panels with zero drift"),
            ("SMOOTH_REFLOW", "Smooth Re-Flow", "Voxel remesh, smooth, and quad-reflow closed meshes"),
        ],
        default="CLEAN_QUADS",
    )
    project_to_backup: BoolProperty(
        name="Project to Original Backup",
        description="Project rearranged vertices back onto the saved backup snapshot for higher detail",
        default=True,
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
    budget_input_mode: EnumProperty(
        name="Budget Mode",
        description="Specify triangle budget as an absolute count or a ratio of source triangles",
        items=[
            ("TRIS", "Tris", "Absolute target triangle count"),
            ("RATIO", "Ratio %", "Target percentage of source triangles"),
        ],
        default="TRIS",
    )
    target_tris: IntProperty(
        name="Target Triangles",
        description="Target triangle budget for optimization output",
        default=10000,
        min=12,
        soft_max=500000,
    )
    target_ratio: FloatProperty(
        name="Target Ratio",
        description="Target triangle fraction relative to the source mesh",
        min=0.01,
        max=1.0,
        default=0.5,
        subtype="FACTOR",
    )
    strict_budget: BoolProperty(
        name="Strict Budget",
        description="Relax minor feature locks if needed to strictly meet target triangle budget",
        default=False,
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
    coplanar_angle: FloatProperty(
        name="Coplanar Angle",
        description="Maximum dihedral angle for dissolving flat coplanar interior edges",
        default=math.radians(1.5),
        min=0.0,
        max=math.radians(45.0),
        subtype="ANGLE",
    )
    dissolve_coplanar: BoolProperty(
        name="Dissolve Coplanar",
        description="Merge redundant coplanar interior edges after simplification",
        default=True,
    )
    cull_internals: BoolProperty(
        name="Cull Hidden Internals",
        description="Strip completely occluded interior islands before optimizing",
        default=True,
    )
    cull_interior_faces: BoolProperty(
        name="Cull Interior Faces",
        description="Also cull individual occluded faces (off by default to protect overlapping seams)",
        default=False,
    )
    heal_non_manifold: BoolProperty(
        name="Heal Non-Manifold",
        description="Clean loose debris and repair non-manifold edges before remeshing",
        default=True,
    )
    force_watertight: BoolProperty(
        name="Force Watertight",
        description="Force manifold3d solid union/repair even on multi-island or open meshes",
        default=False,
    )
    lock_features: BoolProperty(
        name="Lock Features",
        description="Preserve sharp crease edges, seams, materials, and boundaries during simplification",
        default=True,
    )
    lock_circular_holes: BoolProperty(
        name="Lock Circular Holes",
        description="Protect circular cutout boundary loops during hard-surface decimation",
        default=True,
    )
    join_quads: BoolProperty(
        name="Join Quads",
        description="Join coplanar triangle pairs into clean quads after simplification",
        default=True,
    )
    aggressiveness: FloatProperty(
        name="Aggressiveness",
        description="Simplification aggressiveness (lower preserves silhouette and fine bevels)",
        default=3.0,
        min=0.0,
        max=10.0,
    )
    max_deviation_pct: FloatProperty(
        name="Max Deviation %",
        description="Maximum allowed Hausdorff surface drift percentage before rolling back",
        min=0.05,
        max=25.0,
        default=1.5,
        subtype="PERCENTAGE",
    )
    coarse_to_fine_enabled: BoolProperty(
        name="Coarse-to-Fine Funnel",
        description="Use progressive multi-stage coarse-to-fine reduction on dense meshes (>200K tris)",
        default=True,
    )
    large_mesh_threshold_tris: IntProperty(
        name="Large Mesh Threshold",
        description="Triangle threshold above which Optimize prompts for separation or coarse-to-fine",
        min=50_000,
        max=10_000_000,
        default=500_000,
    )
    separation_surface_type: EnumProperty(
        name="Surface Profile",
        description="Surface classification profile used when separating a mesh into parts",
        items=[
            ("AUTO_DETECT", "Auto-Detect", "Classify zones automatically into Hard-Surface and Organic"),
            ("HARD_SURFACE", "Hard-Surface", "Treat parts as hard-surface and allow spatial chunking"),
            ("ORGANIC", "Organic", "Keep smooth organic islands intact for QuadriFlow"),
        ],
        default="AUTO_DETECT",
    )
    separation_mode: EnumProperty(
        name="Separation Mode",
        description="Strategy used to split the active mesh into organized sub-collections",
        items=[
            ("AUTO", "Auto", "Loose parts, surface-zone splitting, and large hard-surface chunking"),
            ("BY_LOOSE_PARTS", "Loose Parts", "Separate disconnected mesh islands"),
            ("BY_SURFACE_ZONE", "Surface Zones", "Split mixed shells into Hard-Surface and Organic zones"),
            ("BY_MATERIAL", "By Material", "Split faces by assigned material slot"),
            ("SPATIAL_CHUNKS", "Spatial Chunks", "Bisect dense geometry along bounding-box axes"),
        ],
        default="AUTO",
    )
    max_chunk_tris: IntProperty(
        name="Max Chunk Tris",
        description="Maximum triangles per hard-surface part before spatial chunk bisection",
        min=10_000,
        max=2_000_000,
        default=250_000,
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
    batch_budget_mode: EnumProperty(
        name="Batch Budget Mode",
        description="How the target triangle budget is applied across batch objects",
        items=[
            ("TOTAL_BUDGET", "Total Budget", "Split target budget proportionally across all parts"),
            ("PER_OBJECT", "Per Object", "Apply target budget independently to each object"),
        ],
        default="TOTAL_BUDGET",
    )
    batch_honor_engine_override: BoolProperty(
        name="Honor Part Engine Overrides",
        description="Respect per-part Hard-Surface / Organic tags set by Mesh Separator",
        default=True,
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

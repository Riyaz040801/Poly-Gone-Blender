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
    kept_original: BoolProperty(default=False)
    keep_reason: StringProperty(default="")
    raised_from_tris: IntProperty(default=0, min=0)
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
        name="Mode",
        description="Easy shows only what you need. Expert shows every setting",
        items=[
            ("SIMPLE", "Easy", "Three choices and one button"),
            ("ADVANCED", "Expert", "Show every setting and extra tool"),
        ],
        default="SIMPLE",
    )
    topology_goal: EnumProperty(
        name="Goal",
        description="What you want to do with the model afterwards",
        items=[
            ("CLEAN_QUADS", "Easy to Edit", "Neat four-sided faces. Best if you will keep modelling or sculpting"),
            ("KEEP_FLAT", "Clean Flat Faces", "Merge needless faces on flat surfaces. Best for CAD and mechanical parts"),
            ("ULTRA_LOW", "Fewest Faces", "Reduce triangles as far as possible. Best for games. Harder to edit later"),
        ],
        default="CLEAN_QUADS",
    )
    quality_level: EnumProperty(
        name="Detail",
        description="How much of the original detail to keep",
        items=[
            ("LOW", "Low", "Keep about 10%. For background objects. Small holes and bevels may be lost"),
            ("MEDIUM", "Medium", "Keep about 25%. A good starting point for dense models"),
            ("HIGH", "High", "Keep about 50%. Use this for small parts, holes and thin walls"),
        ],
        default="MEDIUM",
    )
    rearrange_mode: EnumProperty(
        name="Rebuild Style",
        description="How Rebuild Faces should lay out the new faces",
        items=[
            ("CLEAN_QUADS", "Neat Quads", "New four-sided faces that follow the sharp edges"),
            ("REBUILD_FLAT", "Flat Faces", "Only tidy flat surfaces. The shape does not change"),
            ("SMOOTH_REFLOW", "Smooth", "Rebuild and smooth the whole surface. For closed, rounded models"),
        ],
        default="CLEAN_QUADS",
    )
    project_to_backup: BoolProperty(
        name="Match Original Shape",
        description="Pull the new faces back onto the saved original so the shape stays accurate",
        default=True,
    )
    preset: EnumProperty(
        name="Preset",
        description="Ready-made settings for a common job",
        items=list(PRESET_ENUM_ITEMS),
        default="AI_CLEANUP",
        update=_on_preset_update,
    )
    engine_mode: EnumProperty(
        name="Model Type",
        description="What kind of model this is",
        items=[
            ("HYBRID_AUTO", "Not Sure", "Let Poly Gone decide. Choosing a type yourself is more reliable"),
            ("HARD_SURFACE", "Mechanical", "Machines, furniture, buildings: flat faces, sharp edges and holes"),
            ("ORGANIC", "Organic", "Characters, animals, plants: smooth, rounded shapes"),
        ],
        default="HYBRID_AUTO",
    )
    budget_input_mode: EnumProperty(
        name="Size By",
        description="Set the final size as a number of triangles or as a percentage",
        items=[
            ("TRIS", "Number", "Type the number of triangles"),
            ("RATIO", "Percentage", "Keep a share of the original triangles"),
        ],
        default="TRIS",
    )
    target_tris: IntProperty(
        name="Triangles to Keep",
        description="About how many triangles the finished model should have",
        default=10000,
        min=12,
        soft_max=500000,
    )
    target_ratio: FloatProperty(
        name="Amount to Keep",
        description="How much of the original triangle count to keep. 0.25 keeps a quarter",
        min=0.01,
        max=1.0,
        default=0.5,
        subtype="FACTOR",
    )
    strict_budget: BoolProperty(
        name="Force Exact Limit",
        description="Go below the triangle limit even if some small details are lost",
        default=False,
    )
    crease_angle: FloatProperty(
        name="Sharp Edge Angle",
        description="Edges bent more than this are kept sharp. Lower keeps more sharp edges",
        default=math.radians(35.0),
        min=math.radians(1.0),
        max=math.radians(179.0),
        subtype="ANGLE",
        update=_on_crease_angle_update,
    )
    coplanar_angle: FloatProperty(
        name="Flat Tolerance",
        description="Faces bent less than this count as one flat surface",
        default=math.radians(1.5),
        min=0.0,
        max=math.radians(45.0),
        subtype="ANGLE",
    )
    dissolve_coplanar: BoolProperty(
        name="Merge Flat Faces",
        description="Remove edges that are not needed on flat surfaces",
        default=True,
    )
    cull_internals: BoolProperty(
        name="Remove Hidden Parts",
        description="Delete whole parts sealed inside the model that nobody can see",
        default=True,
    )
    cull_interior_faces: BoolProperty(
        name="Remove Hidden Faces Too",
        description="Also delete single hidden faces. Can leave gaps where parts overlap",
        default=False,
    )
    heal_non_manifold: BoolProperty(
        name="Fix Broken Mesh",
        description="Repair loose bits and badly connected edges first. Leave this on",
        default=True,
    )
    force_watertight: BoolProperty(
        name="Close All Holes",
        description="Make one sealed solid for 3D printing. Fills every opening, even wanted ones",
        default=False,
    )
    lock_features: BoolProperty(
        name="Keep Sharp Edges",
        description="Protect sharp edges, UV seams, material borders and open edges",
        default=True,
    )
    lock_circular_holes: BoolProperty(
        name="Keep Round Holes",
        description="Stop screw holes and other round cut-outs from losing their shape",
        default=True,
    )
    join_quads: BoolProperty(
        name="Turn Triangles into Quads",
        description="Join pairs of triangles into four-sided faces, which are easier to edit",
        default=True,
    )
    aggressiveness: FloatProperty(
        name="Reduction Strength",
        description="Low is careful and keeps the outline. High removes faces faster but is rougher",
        default=3.0,
        min=0.0,
        max=10.0,
    )
    max_deviation_pct: FloatProperty(
        name="Max Shape Change",
        description="Results that move the surface more than this are not used. Values under 2.5% still allow up to 2.5%",
        min=0.05,
        max=25.0,
        default=1.5,
        subtype="PERCENTAGE",
    )
    coarse_to_fine_enabled: BoolProperty(
        name="Speed Up Big Models",
        description="Reduce very dense models in stages so they finish sooner",
        default=True,
    )
    large_mesh_threshold_tris: IntProperty(
        name="Warn Above",
        description="Show a warning before working on models with more triangles than this",
        min=50_000,
        max=10_000_000,
        default=500_000,
    )
    separation_surface_type: EnumProperty(
        name="Model Type",
        description="What kind of model you are splitting",
        items=[
            ("AUTO_DETECT", "Not Sure", "Let Poly Gone decide for each part"),
            ("HARD_SURFACE", "Mechanical", "Flat faces and sharp edges. Very large parts may be cut into pieces"),
            ("ORGANIC", "Organic", "Smooth shapes. Each one is kept whole"),
        ],
        default="AUTO_DETECT",
    )
    separation_mode: EnumProperty(
        name="Split By",
        description="How to decide where one part ends and the next begins",
        items=[
            ("AUTO", "Automatic", "Pick the best way to split. Start with this"),
            ("BY_LOOSE_PARTS", "Loose Parts", "Split pieces that are not connected to each other"),
            ("BY_SURFACE_ZONE", "Surface Type", "Split mechanical areas from smooth areas"),
            ("BY_MATERIAL", "Material", "Split wherever the material changes"),
            ("SPATIAL_CHUNKS", "Equal Blocks", "Cut a dense model into blocks. Leaves cut lines between them"),
        ],
        default="AUTO",
    )
    max_chunk_tris: IntProperty(
        name="Largest Part Size",
        description="Mechanical parts with more triangles than this are cut into smaller pieces",
        min=10_000,
        max=2_000_000,
        default=250_000,
    )
    symmetry_x: BoolProperty(name="X", description="Make both sides match, mirrored along X", default=False)
    symmetry_y: BoolProperty(name="Y", description="Make both sides match, mirrored along Y", default=False)
    symmetry_z: BoolProperty(name="Z", description="Make both sides match, mirrored along Z", default=False)
    keep_backup: BoolProperty(
        name="Save Original First",
        description="Keep a hidden copy so Restore Original can bring it back. Leave this on",
        default=True,
    )
    show_overlay: BoolProperty(
        name="Show Check View",
        description="Colour the model in the viewport to show problems",
        default=False,
        update=_sync_overlay_from_settings,
    )
    overlay_creases: BoolProperty(
        name="Sharp Edges",
        description="Draw sharp edges in cyan",
        default=True,
        update=_sync_overlay_from_settings,
    )
    overlay_defects: BoolProperty(
        name="Problems",
        description="Draw broken edges in red and messy points in orange",
        default=True,
        update=_sync_overlay_from_settings,
    )
    overlay_heatmap: BoolProperty(
        name="Shape Change",
        description="Colour the surface by how far it is from the original: green is good, red is bad",
        default=True,
        update=_sync_overlay_from_settings,
    )
    heatmap_max_pct: FloatProperty(
        name="Red Means",
        description="How much shape change is shown as full red",
        default=2.0,
        min=0.05,
        max=25.0,
        subtype="PERCENTAGE",
        update=_sync_overlay_from_settings,
    )
    batch_scope: EnumProperty(
        name="Apply To",
        description="Which models to process",
        items=[
            ("SELECTED", "Selected", "All selected models"),
            ("COLLECTION", "Collection", "Every model in one collection"),
        ],
        default="SELECTED",
    )
    batch_collection: PointerProperty(
        name="Collection",
        description="The collection that holds the models to process",
        type=bpy.types.Collection,
    )
    batch_budget_mode: EnumProperty(
        name="Triangle Limit",
        description="Whether the triangle limit is shared or applies to each model",
        items=[
            ("TOTAL_BUDGET", "Shared", "Share the limit between all models. Bigger ones get more"),
            ("PER_OBJECT", "Each Model", "Every model gets the full limit"),
        ],
        default="TOTAL_BUDGET",
    )
    batch_honor_engine_override: BoolProperty(
        name="Use Each Part's Own Type",
        description="Use the model type that Split Model saved on each part",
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

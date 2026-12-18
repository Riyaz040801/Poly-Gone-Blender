"""Blender operators for Poly Gone mesh auditing, repair, culling, optimization, and backup/restore."""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core.audit import audit_mesh
from ..core.occlusion import cull_occluded_object
from ..core.repair import RepairConfig, repair_mesh_object
from ..pipeline.runner import (
    BACKUP_PROP_KEY,
    OptimizePipelineConfig,
    _get_owned_backup,
    backup_original_object,
    restore_original_object,
    run_optimize_pipeline,
)


def _active_mesh_object(context: bpy.types.Context) -> bpy.types.Object | None:
    obj = context.active_object
    if obj is not None and obj.type == "MESH" and obj.data is not None:
        return obj
    return None


def _ensure_backup_if_enabled(context: bpy.types.Context, obj: bpy.types.Object) -> None:
    settings = context.scene.poly_gone
    if not settings.keep_backup:
        return
    if _get_owned_backup(obj) is None:
        backup_original_object(context, obj)


class POLYGONE_OT_audit_mesh(Operator):
    """Analyze the active mesh for topology, poles, non-manifold defects, and hidden internals"""

    bl_idname = "poly_gone.audit_mesh"
    bl_label = "Audit Active Mesh"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"WARNING"}, "Select a Mesh object to audit")
            return {"CANCELLED"}

        settings = context.scene.poly_gone
        report = audit_mesh(obj, crease_angle_rad=settings.crease_angle)

        state = context.scene.poly_gone_audit
        state.has_result = True
        state.object_name = report.object_name
        state.vertex_count = report.vertex_count
        state.edge_count = report.edge_count
        state.face_count = report.face_count
        state.tri_count = report.tri_count
        state.pure_tri_faces = report.pure_tri_faces
        state.quad_faces = report.quad_faces
        state.ngon_faces = report.ngon_faces
        state.quad_ratio = report.quad_ratio * 100.0
        state.non_manifold_edges = report.non_manifold_edges
        state.boundary_edges = report.boundary_edges
        state.loose_verts = report.loose_verts
        state.island_count = report.island_count
        state.degenerate_faces = report.degenerate_faces
        state.e_poles = report.e_poles
        state.high_poles = report.high_poles
        state.sharp_edges = report.sharp_edges
        state.coplanar_redundant_edges = report.coplanar_redundant_edges
        state.estimated_occluded_pct = report.estimated_occluded_ratio * 100.0
        state.recommended_mode = report.recommended_mode
        state.health_score = report.health_score

        self.report(
            {"INFO"},
            f"Poly Gone Audit ({report.object_name}): Health {report.health_score}/100 | "
            f"{report.tri_count:,} tris | Recommended: {report.recommended_mode}",
        )
        return {"FINISHED"}


class POLYGONE_OT_backup_snapshot(Operator):
    """Save a hidden non-destructive backup snapshot of the active mesh"""

    bl_idname = "poly_gone.backup_snapshot"
    bl_label = "Snapshot Backup"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}
        backup_obj = backup_original_object(context, obj)
        self.report({"INFO"}, f"Saved backup snapshot: {backup_obj.name}")
        return {"FINISHED"}


class POLYGONE_OT_restore_backup(Operator):
    """Restore the active mesh from its non-destructive Poly Gone backup snapshot"""

    bl_idname = "poly_gone.restore_backup"
    bl_label = "Restore Backup"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = _active_mesh_object(context)
        return obj is not None and bool(obj.get(BACKUP_PROP_KEY))

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}
        if not restore_original_object(context, obj, remove_backup=True):
            self.report({"WARNING"}, "Backup snapshot not found")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Restored original mesh for {obj.name}")
        return {"FINISHED"}


class POLYGONE_OT_repair_mesh(Operator):
    """Heal loose debris, non-manifold edges, and optional watertightness on the active mesh"""

    bl_idname = "poly_gone.repair_mesh"
    bl_label = "Repair Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}

        _ensure_backup_if_enabled(context, obj)
        settings = context.scene.poly_gone
        report = repair_mesh_object(
            obj,
            RepairConfig(force_watertight=settings.force_watertight),
        )
        self.report(
            {"INFO"},
            f"Poly Gone Heal ({obj.name}): welded {report.welded_verts} verts, "
            f"purged {report.purged_debris_faces} debris faces, filled {report.filled_holes} holes, "
            f"manifold_repaired={report.manifold_repaired}, non_manifold={report.final_non_manifold_edges}",
        )
        return {"FINISHED"}


class POLYGONE_OT_cull_occluded(Operator):
    """Strip completely hidden interior geometry from the active mesh"""

    bl_idname = "poly_gone.cull_occluded"
    bl_label = "Cull Occluded Internals"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}

        _ensure_backup_if_enabled(context, obj)
        report = cull_occluded_object(obj)
        self.report(
            {"INFO"},
            f"Poly Gone Cull ({obj.name}): removed {report.culled_faces} faces "
            f"({report.culled_islands} hidden islands), {report.remaining_faces} faces remaining",
        )
        return {"FINISHED"}


def _get_quadwild_executable(context: bpy.types.Context) -> str:
    """Safely read the optional QuadWild CLI path from AddonPreferences."""
    addon_key = (__package__ or "poly_gone.ui").rsplit(".", 1)[0]
    prefs_map = getattr(context, "preferences", None)
    if prefs_map is None:
        return ""
    addon_entry = prefs_map.addons.get(addon_key)
    if addon_entry is None or addon_entry.preferences is None:
        return ""
    return str(getattr(addon_entry.preferences, "quadwild_executable", "") or "")


class POLYGONE_OT_optimize_budget(Operator):
    """Run full optimization pipeline (repair, internal cull, classification, remeshing, and budget)"""

    bl_idname = "poly_gone.optimize_budget"
    bl_label = "Optimize Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}

        settings = context.scene.poly_gone
        cfg = OptimizePipelineConfig(
            target_tris=settings.target_tris,
            strict_budget=settings.strict_budget,
            crease_angle_rad=settings.crease_angle,
            heal_non_manifold=settings.heal_non_manifold,
            force_watertight=settings.force_watertight,
            cull_internals=settings.cull_internals,
            dissolve_coplanar=settings.dissolve_coplanar,
            lock_features=settings.lock_features,
            aggressiveness=settings.aggressiveness,
            keep_backup=settings.keep_backup,
            engine_mode=settings.engine_mode,
            symmetry_x=settings.symmetry_x,
            symmetry_y=settings.symmetry_y,
            symmetry_z=settings.symmetry_z,
            quadwild_executable=_get_quadwild_executable(context),
        )
        report = run_optimize_pipeline(context, obj, cfg)

        opt_state = context.scene.poly_gone_opt
        opt_state.has_result = True
        opt_state.object_name = report.object_name
        opt_state.initial_tris = report.initial_tris
        opt_state.final_tris = report.final_tris
        opt_state.culled_faces = report.occlusion.culled_faces if report.occlusion is not None else 0
        opt_state.culled_islands = report.occlusion.culled_islands if report.occlusion is not None else 0
        opt_state.manifold_repaired = report.repair.manifold_repaired if report.repair is not None else False
        opt_state.budget_met = report.budget.budget_met
        opt_state.mean_error_pct = report.budget.deviation.mean_error_pct
        opt_state.max_error_pct = report.budget.deviation.max_error_pct
        opt_state.engine_used = report.engine_used
        opt_state.backend_used = report.backend_used

        self.report(
            {"INFO"},
            f"Poly Gone Optimized ({report.object_name}, {report.engine_used}): "
            f"{report.initial_tris:,} -> {report.final_tris:,} tris | "
            f"Quads: {report.quad_ratio * 100.0:.1f}% | "
            f"Culled: {opt_state.culled_faces} faces | Max Drift: {opt_state.max_error_pct:.2f}%",
        )
        return {"FINISHED"}


_CLASSES = (
    POLYGONE_OT_audit_mesh,
    POLYGONE_OT_repair_mesh,
    POLYGONE_OT_cull_occluded,
    POLYGONE_OT_optimize_budget,
    POLYGONE_OT_backup_snapshot,
    POLYGONE_OT_restore_backup,
)


def register() -> None:
    """Register Poly Gone operators."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    """Unregister Poly Gone operators."""
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

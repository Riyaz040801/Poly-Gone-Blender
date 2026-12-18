"""Blender operators for Poly Gone mesh auditing, repair, optimization, overlays, and batching."""

from __future__ import annotations

import bmesh
import bpy
from bpy.props import StringProperty
from bpy.types import Operator

from ..core.audit import audit_mesh
from ..core.occlusion import cull_occluded_object
from ..core.repair import RepairConfig, repair_mesh_object
from ..pipeline.batch import (
    collect_target_mesh_objects,
    restore_batch_backups,
    run_batch_optimize,
)
from ..pipeline.presets import (
    build_pipeline_config_from_settings,
    export_settings_json,
    import_settings_json,
)
from ..pipeline.runner import (
    BACKUP_PROP_KEY,
    _get_owned_backup,
    backup_original_object,
    restore_original_object,
    run_optimize_pipeline,
)
from .overlay import OverlayManager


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


def _refresh_overlay_if_enabled(
    context: bpy.types.Context,
    obj: bpy.types.Object | None = None,
) -> None:
    """Refresh or re-enable viewport overlay geometry when active in settings or manager."""
    settings = getattr(context.scene, "poly_gone", None)
    if settings is None:
        return
    if not settings.show_overlay and not OverlayManager.is_enabled():
        return
    target = obj if obj is not None else _active_mesh_object(context)
    if settings.show_overlay and not OverlayManager.is_enabled():
        OverlayManager.enable(
            context,
            target,
            crease_angle_rad=settings.crease_angle,
            heatmap_max_pct=settings.heatmap_max_pct,
            show_creases=settings.overlay_creases,
            show_defects=settings.overlay_defects,
            show_heatmap=settings.overlay_heatmap,
        )
        return
    OverlayManager.refresh(
        context,
        target,
        crease_angle_rad=settings.crease_angle,
        heatmap_max_pct=settings.heatmap_max_pct,
        show_creases=settings.overlay_creases,
        show_defects=settings.overlay_defects,
        show_heatmap=settings.overlay_heatmap,
    )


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
        _refresh_overlay_if_enabled(context, obj)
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
        _refresh_overlay_if_enabled(context, obj)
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
        _refresh_overlay_if_enabled(context, obj)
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
        cfg = build_pipeline_config_from_settings(
            settings,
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

        if settings.show_overlay:
            if OverlayManager.is_enabled():
                _refresh_overlay_if_enabled(context, obj)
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

        self.report(
            {"INFO"},
            f"Poly Gone Optimized ({report.object_name}, {report.engine_used}): "
            f"{report.initial_tris:,} -> {report.final_tris:,} tris | "
            f"Quads: {report.quad_ratio * 100.0:.1f}% | "
            f"Culled: {opt_state.culled_faces} faces | Max Drift: {opt_state.max_error_pct:.2f}%",
        )
        return {"FINISHED"}


class POLYGONE_OT_toggle_overlay(Operator):
    """Toggle the Poly Gone viewport diagnostic overlay and surface drift heatmap"""

    bl_idname = "poly_gone.toggle_overlay"
    bl_label = "Toggle Overlay"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return OverlayManager.is_enabled() or _active_mesh_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.poly_gone
        if OverlayManager.is_enabled():
            OverlayManager.disable()
            settings.show_overlay = False
            self.report({"INFO"}, "Poly Gone viewport overlay disabled")
            return {"FINISHED"}

        obj = _active_mesh_object(context)
        if obj is None:
            settings.show_overlay = False
            self.report({"WARNING"}, "Select a Mesh object to enable overlay")
            return {"CANCELLED"}

        settings.show_overlay = True
        if not OverlayManager.is_enabled():
            OverlayManager.enable(
                context,
                obj,
                crease_angle_rad=settings.crease_angle,
                heatmap_max_pct=settings.heatmap_max_pct,
                show_creases=settings.overlay_creases,
                show_defects=settings.overlay_defects,
                show_heatmap=settings.overlay_heatmap,
            )
        data = OverlayManager.get_cached_data()
        n_creases = (len(data.crease_lines) // 2) if data is not None else 0
        n_defects = (len(data.non_manifold_lines) // 2) if data is not None else 0
        n_poles = len(data.high_pole_points) if data is not None else 0
        self.report(
            {"INFO"},
            f"Poly Gone overlay enabled ({obj.name}): {n_creases} creases, "
            f"{n_defects} defect edges, {n_poles} high poles",
        )
        return {"FINISHED"}


class POLYGONE_OT_refresh_overlay(Operator):
    """Rebuild cached Poly Gone viewport overlay buffers from the active mesh"""

    bl_idname = "poly_gone.refresh_overlay"
    bl_label = "Refresh Overlay"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}
        settings = context.scene.poly_gone
        if not OverlayManager.is_enabled():
            settings.show_overlay = True
            if not OverlayManager.is_enabled():
                OverlayManager.enable(
                    context,
                    obj,
                    crease_angle_rad=settings.crease_angle,
                    heatmap_max_pct=settings.heatmap_max_pct,
                    show_creases=settings.overlay_creases,
                    show_defects=settings.overlay_defects,
                    show_heatmap=settings.overlay_heatmap,
                )
        else:
            OverlayManager.refresh(
                context,
                obj,
                crease_angle_rad=settings.crease_angle,
                heatmap_max_pct=settings.heatmap_max_pct,
                show_creases=settings.overlay_creases,
                show_defects=settings.overlay_defects,
                show_heatmap=settings.overlay_heatmap,
            )
        self.report({"INFO"}, f"Refreshed Poly Gone overlay for {obj.name}")
        return {"FINISHED"}


def _set_selected_edges_guide_crease(
    context: bpy.types.Context,
    mark: bool,
) -> tuple[bpy.types.Object | None, int]:
    """Mark or clear seam+sharp flags on selected Edit Mode edges."""
    obj = _active_mesh_object(context)
    if obj is None or obj.mode != "EDIT":
        return None, 0

    bm = bmesh.from_edit_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    updated = 0
    for edge in bm.edges:
        if edge.select:
            edge.seam = mark
            edge.smooth = not mark
            updated += 1

    if updated > 0:
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        _refresh_overlay_if_enabled(context, obj)
    return obj, updated


class POLYGONE_OT_mark_guide_crease(Operator):
    """Mark selected Edit Mode edges as locked guide creases (seam + sharp)"""

    bl_idname = "poly_gone.mark_guide_crease"
    bl_label = "Mark Guide Crease"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = _active_mesh_object(context)
        return obj is not None and obj.mode == "EDIT"

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj, updated = _set_selected_edges_guide_crease(context, mark=True)
        if obj is None:
            return {"CANCELLED"}
        if updated == 0:
            self.report({"WARNING"}, "Select one or more edges in Edit Mode")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Marked {updated} guide crease edge(s) on {obj.name}")
        return {"FINISHED"}


class POLYGONE_OT_clear_guide_crease(Operator):
    """Clear guide crease (seam + sharp) flags from selected Edit Mode edges"""

    bl_idname = "poly_gone.clear_guide_crease"
    bl_label = "Clear Guide Crease"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = _active_mesh_object(context)
        return obj is not None and obj.mode == "EDIT"

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj, updated = _set_selected_edges_guide_crease(context, mark=False)
        if obj is None:
            return {"CANCELLED"}
        if updated == 0:
            self.report({"WARNING"}, "Select one or more edges in Edit Mode")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Cleared {updated} guide crease edge(s) on {obj.name}")
        return {"FINISHED"}


def _has_batch_source(context: bpy.types.Context) -> bool:
    scene = getattr(context, "scene", None)
    if scene is None or not hasattr(scene, "poly_gone"):
        return False
    settings = scene.poly_gone
    if settings.batch_scope == "COLLECTION":
        return settings.batch_collection is not None
    return bool(getattr(context, "selected_objects", None))


class POLYGONE_OT_batch_optimize(Operator):
    """Run the Poly Gone optimization pipeline across all selected or collection meshes"""

    bl_idname = "poly_gone.batch_optimize"
    bl_label = "Batch Optimize"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _has_batch_source(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.poly_gone
        targets = collect_target_mesh_objects(
            context,
            scope=settings.batch_scope,
            collection=settings.batch_collection,
        )
        if not targets:
            self.report({"WARNING"}, "No eligible mesh objects found for batch optimization")
            return {"CANCELLED"}

        cfg = build_pipeline_config_from_settings(
            settings,
            quadwild_executable=_get_quadwild_executable(context),
        )
        report = run_batch_optimize(context, targets, cfg)

        batch_state = context.scene.poly_gone_batch
        batch_state.has_result = True
        batch_state.total_objects = report.total_objects
        batch_state.succeeded = report.succeeded
        batch_state.skipped = report.skipped
        batch_state.failed = report.failed
        batch_state.total_initial_tris = report.total_initial_tris
        batch_state.total_final_tris = report.total_final_tris
        batch_state.error_summary = (
            "; ".join(f"{name}: {msg}" for name, msg in report.errors[:2])
            if report.errors
            else ""
        )

        _refresh_overlay_if_enabled(context, _active_mesh_object(context))
        level = "WARNING" if report.failed > 0 else "INFO"
        self.report(
            {level},
            f"Poly Gone Batch: {report.succeeded}/{report.total_objects} optimized | "
            f"{report.total_initial_tris:,} -> {report.total_final_tris:,} tris | "
            f"Failed: {report.failed}",
        )
        return {"FINISHED"}


class POLYGONE_OT_batch_restore(Operator):
    """Restore original mesh snapshots for all selected or collection meshes"""

    bl_idname = "poly_gone.batch_restore"
    bl_label = "Batch Restore"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _has_batch_source(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.poly_gone
        targets = collect_target_mesh_objects(
            context,
            scope=settings.batch_scope,
            collection=settings.batch_collection,
        )
        if not targets:
            self.report({"WARNING"}, "No eligible mesh objects found for batch restore")
            return {"CANCELLED"}

        restored = restore_batch_backups(context, targets)
        if restored == 0:
            self.report({"WARNING"}, "No Poly Gone backups found for batch targets")
            return {"CANCELLED"}

        _refresh_overlay_if_enabled(context, _active_mesh_object(context))
        self.report({"INFO"}, f"Restored {restored} mesh object(s) from backups")
        return {"FINISHED"}


def _resolve_preset_filepath(raw_path: str) -> str:
    """Resolve a user or Blender-relative ``//`` preset path cleanly."""
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError("No preset path specified")
    if cleaned.startswith("//") and not bpy.data.filepath:
        raise ValueError("Save the .blend file or provide an absolute path for '//' relative presets")
    return bpy.path.abspath(cleaned)


class POLYGONE_OT_export_preset(Operator):
    """Export current Poly Gone optimization settings to a JSON preset file"""

    bl_idname = "poly_gone.export_preset"
    bl_label = "Export Preset JSON"
    bl_options = {"REGISTER"}

    filepath: StringProperty(
        name="File Path",
        description="Destination JSON file path for exported preset settings",
        subtype="FILE_PATH",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
        default="",
    )
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if not self.filepath:
            preset_slug = context.scene.poly_gone.preset.lower()
            self.filepath = f"poly_gone_{preset_slug}.json"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            resolved = _resolve_preset_filepath(self.filepath)
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        try:
            export_settings_json(context.scene.poly_gone, resolved)
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, f"Failed to export preset: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Exported Poly Gone preset to {resolved}")
        return {"FINISHED"}


class POLYGONE_OT_import_preset(Operator):
    """Import Poly Gone optimization settings from a JSON preset file"""

    bl_idname = "poly_gone.import_preset"
    bl_label = "Import Preset JSON"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(
        name="File Path",
        description="Source JSON file path for Poly Gone preset settings",
        subtype="FILE_PATH",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
        default="",
    )
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            resolved = _resolve_preset_filepath(self.filepath)
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        try:
            import_settings_json(context.scene.poly_gone, resolved)
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, f"Failed to import preset: {exc}")
            return {"CANCELLED"}
        _refresh_overlay_if_enabled(context, _active_mesh_object(context))
        self.report({"INFO"}, f"Imported Poly Gone preset from {resolved}")
        return {"FINISHED"}


_CLASSES = (
    POLYGONE_OT_audit_mesh,
    POLYGONE_OT_repair_mesh,
    POLYGONE_OT_cull_occluded,
    POLYGONE_OT_optimize_budget,
    POLYGONE_OT_backup_snapshot,
    POLYGONE_OT_restore_backup,
    POLYGONE_OT_toggle_overlay,
    POLYGONE_OT_refresh_overlay,
    POLYGONE_OT_mark_guide_crease,
    POLYGONE_OT_clear_guide_crease,
    POLYGONE_OT_batch_optimize,
    POLYGONE_OT_batch_restore,
    POLYGONE_OT_export_preset,
    POLYGONE_OT_import_preset,
)


def register() -> None:
    """Register Poly Gone operators."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    """Unregister Poly Gone operators."""
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

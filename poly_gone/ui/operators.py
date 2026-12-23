"""Blender operators for Poly Gone mesh auditing, repair, separation, optimization, overlays, and batching."""

from __future__ import annotations

from dataclasses import replace
import math
import textwrap
from typing import Any, Callable

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy.types import Operator
import numpy as np

from ..core.audit import MeshAuditReport, audit_mesh
from ..core.occlusion import OcclusionConfig, OcclusionReport, cull_occluded_object
from ..core.rearrange import (
    RearrangeConfig,
    RearrangeReport,
    rearrange_mesh_object,
)
from ..core.repair import RepairConfig, RepairReport, repair_mesh_object
from ..core.separate import (
    MergeConfig,
    SeparateConfig,
    SeparateReport,
    iter_separate_mesh_object,
    merge_separated_parts,
    separate_mesh_object,
)
from ..pipeline.background import BackgroundSession, StepwiseSession, create_responsive_session
from ..pipeline.batch import (
    BatchOptimizeReport,
    allocate_proportional_budgets,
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
    ENGINE_OVERRIDE_PROP_KEY,
    OFF_ORIGIN_PROP_KEY,
    SPLIT_COLLECTION_PROP_KEY,
    SPLIT_SOURCE_PROP_KEY,
    OptimizePipelineConfig,
    OptimizePipelineReport,
    OptimizePipelineSession,
    _get_owned_backup,
    backup_original_object,
    restore_original_object,
    run_optimize_pipeline,
)
from .overlay import OverlayManager
from .progress import (
    begin_wm_progress,
    cancel_active_progress,
    disable_progress_hud,
    enable_progress_hud,
    end_wm_progress,
    get_progress_state,
    trigger_ui_redraw,
    update_wm_progress,
)

# Above this size, repairing takes longer than starting a second Blender.
_BACKGROUND_TOOL_TRIS = 150_000

_ACTIVE_MODAL_ABORT: Callable[[], None] | None = None
_VALID_ENGINE_OVERRIDES = frozenset({"HARD_SURFACE", "ORGANIC"})
_SEPARATION_ACCURACY_WARNING = (
    "Auto Mesh Separation splits the object into independent parts or spatial chunks "
    "before optimization. Silhouette seams, inter-part occlusion culling, and shared "
    "borders between separated parts will not cross-communicate, so final fit/continuity "
    "may be less accurate than manual part separation."
)


def _set_active_modal_abort(cb: Callable[[], None] | None) -> None:
    global _ACTIVE_MODAL_ABORT
    _ACTIVE_MODAL_ABORT = cb


def abort_active_modal_operator() -> None:
    """Abort any active modal Poly Gone operator safely during teardown."""
    global _ACTIVE_MODAL_ABORT
    cb = _ACTIVE_MODAL_ABORT
    _ACTIVE_MODAL_ABORT = None
    if cb is not None:
        try:
            cb()
        except Exception:
            pass


def _active_mesh_object(context: bpy.types.Context) -> bpy.types.Object | None:
    obj = getattr(context, "active_object", None)
    if obj is not None and obj.type == "MESH" and obj.data is not None:
        return obj
    return None


def _count_mesh_tris_fast(obj: bpy.types.Object) -> int:
    """Count triangulated faces on ``obj`` quickly without building a BMesh."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        return 0
    if obj.mode == "EDIT":
        try:
            obj.update_from_editmode()
        except Exception:
            pass
    mesh = obj.data
    polys = getattr(mesh, "polygons", None)
    if polys is None or len(polys) == 0:
        return 0
    if hasattr(mesh, "calc_loop_triangles"):
        mesh.calc_loop_triangles()
        n_lt = len(mesh.loop_triangles)
        if n_lt > 0:
            return n_lt
    n_p = len(polys)
    if hasattr(polys, "foreach_get"):
        totals = np.empty(n_p, dtype=np.int32)
        polys.foreach_get("loop_total", totals)
        return int(np.maximum(1, totals - 2).sum())
    return sum(max(1, len(getattr(p, "vertices", ())) - 2) for p in polys)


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


def _populate_audit_state(context: bpy.types.Context, report: MeshAuditReport) -> None:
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


def _fmt_compact_tris(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return f"{count:,}"


def _format_goal_summary(
    initial_tris: int,
    final_tris: int,
    *,
    topology_goal: str,
    quad_ratio_pct: float,
    face_count: int,
    ngon_count: int,
    max_error_pct: float,
) -> str:
    goal = str(topology_goal or "LEGACY").upper()
    src = _fmt_compact_tris(initial_tris)
    dst = _fmt_compact_tris(final_tris)
    if goal == "CLEAN_QUADS":
        return f"{src} -> {dst} | {quad_ratio_pct:.0f}% Quads"
    if goal == "KEEP_FLAT":
        return f"{src} -> {dst} | {face_count:,} Flat Panels ({ngon_count:,} N-gons)"
    if goal == "ULTRA_LOW":
        return f"{src} -> {dst} | Game Tris"
    delta_pct = ((final_tris - initial_tris) / initial_tris) * 100.0 if initial_tris > 0 else 0.0
    return f"{initial_tris:,} -> {final_tris:,} ({delta_pct:+.1f}%) | Dev: {max_error_pct:.2f}%"


def _populate_optimize_state(
    context: bpy.types.Context,
    report: OptimizePipelineReport,
    *,
    face_count: int | None = None,
) -> None:
    opt_state = context.scene.poly_gone_opt
    opt_state.has_result = True
    opt_state.object_name = report.object_name
    opt_state.initial_tris = report.initial_tris
    opt_state.final_tris = report.final_tris
    opt_state.culled_faces = report.occlusion.culled_faces if report.occlusion is not None else 0
    opt_state.culled_islands = report.occlusion.culled_islands if report.occlusion is not None else 0
    opt_state.manifold_repaired = (
        report.repair.manifold_repaired if report.repair is not None else False
    )
    opt_state.budget_met = report.budget.budget_met
    opt_state.mean_error_pct = report.budget.deviation.mean_error_pct
    opt_state.max_error_pct = report.budget.deviation.max_error_pct
    opt_state.engine_used = report.engine_used
    opt_state.backend_used = report.backend_used
    opt_state.quad_ratio = report.quad_ratio * 100.0
    if report.classification is not None:
        opt_state.hard_surface_pct = report.classification.hard_surface_ratio * 100.0
    elif report.engine_used == "HARD_SURFACE":
        opt_state.hard_surface_pct = 100.0
    elif report.engine_used == "ORGANIC":
        opt_state.hard_surface_pct = 0.0
    else:
        opt_state.hard_surface_pct = 50.0
    opt_state.coarse_funnel_used = report.coarse_funnel_used
    opt_state.proxy_ref_tris = report.proxy_ref_tris
    opt_state.topology_goal = str(getattr(report, "topology_goal", "LEGACY") or "LEGACY")
    raw_val4 = getattr(report, "val4_ratio", None)
    opt_state.val4_ratio = -1.0 if raw_val4 is None else float(raw_val4)
    opt_state.pole_6p = int(getattr(report, "pole_6p", 0))
    opt_state.pole_6p_ratio = float(getattr(report, "pole_6p_ratio", 0.0))
    opt_state.sliver_ratio = float(getattr(report, "sliver_ratio", 0.0))
    opt_state.folded_quad_count = int(getattr(report, "folded_quad_count", 0))
    opt_state.ngon_count = int(getattr(report, "ngon_count", 0))

    resolved_faces = int(face_count) if face_count is not None else 0
    if resolved_faces <= 0:
        obj = bpy.data.objects.get(report.object_name)
        if obj is not None and obj.type == "MESH" and obj.data is not None:
            resolved_faces = len(obj.data.polygons)
    opt_state.face_count = resolved_faces

    opt_state.warnings_text = "; ".join(report.warnings) if report.warnings else ""
    opt_state.kept_original = report.kept_original
    opt_state.keep_reason = report.keep_reason
    opt_state.raised_from_tris = report.raised_from_tris
    opt_state.summary_text = _format_goal_summary(
        report.initial_tris,
        report.final_tris,
        topology_goal=opt_state.topology_goal,
        quad_ratio_pct=opt_state.quad_ratio,
        face_count=opt_state.face_count,
        ngon_count=opt_state.ngon_count,
        max_error_pct=opt_state.max_error_pct,
    )


def _populate_rearrange_state(
    context: bpy.types.Context,
    report: RearrangeReport,
    *,
    initial_tris: int,
    final_tris: int,
) -> None:
    after = report.after_metrics
    opt_state = context.scene.poly_gone_opt
    opt_state.has_result = True
    opt_state.object_name = report.object_name
    opt_state.initial_tris = int(initial_tris)
    opt_state.final_tris = int(final_tris)
    opt_state.culled_faces = 0
    opt_state.culled_islands = 0
    opt_state.manifold_repaired = False
    opt_state.budget_met = bool(report.success)
    opt_state.mean_error_pct = 0.0
    opt_state.max_error_pct = (
        float(after.max_error_pct) if math.isfinite(after.max_error_pct) else 0.0
    )
    opt_state.engine_used = report.mode_used
    opt_state.backend_used = report.backend_used
    opt_state.quad_ratio = float(after.quad_ratio) * 100.0
    opt_state.coarse_funnel_used = False
    opt_state.proxy_ref_tris = 0

    goal = "KEEP_FLAT" if report.mode_used == "REBUILD_FLAT" else "CLEAN_QUADS"
    opt_state.topology_goal = goal
    opt_state.val4_ratio = -1.0 if after.val4_ratio is None else float(after.val4_ratio)
    opt_state.pole_6p = int(after.pole_6p)
    opt_state.pole_6p_ratio = float(after.pole_6p_ratio)
    opt_state.sliver_ratio = float(after.sliver_ratio)
    opt_state.folded_quad_count = int(after.folded_quad_count)
    opt_state.ngon_count = int(after.ngon_count)
    opt_state.face_count = int(after.face_count)

    combined_warnings = (*report.warnings, *report.uv_warnings)
    opt_state.warnings_text = "; ".join(combined_warnings) if combined_warnings else ""
    opt_state.kept_original = not report.success
    opt_state.raised_from_tris = 0
    opt_state.keep_reason = "" if report.success else "No better face layout was found"
    opt_state.summary_text = _format_goal_summary(
        initial_tris,
        final_tris,
        topology_goal=goal,
        quad_ratio_pct=opt_state.quad_ratio,
        face_count=opt_state.face_count,
        ngon_count=opt_state.ngon_count,
        max_error_pct=opt_state.max_error_pct,
    )


def _populate_batch_state(context: bpy.types.Context, report: BatchOptimizeReport) -> None:
    batch_state = context.scene.poly_gone_batch
    batch_state.has_result = True
    batch_state.total_objects = report.total_objects
    batch_state.succeeded = report.succeeded
    batch_state.skipped = report.skipped
    batch_state.failed = report.failed
    batch_state.failed_count = report.failed
    batch_state.total_initial_tris = report.total_initial_tris
    batch_state.total_final_tris = report.total_final_tris
    batch_state.initial_tris = report.total_initial_tris
    batch_state.final_tris = report.total_final_tris
    batch_state.budget_allocation_mode = report.budget_allocation_mode
    batch_state.error_summary = (
        "; ".join(f"{name}: {msg}" for name, msg in report.errors[:2])
        if report.errors
        else ""
    )
    warnings: list[str] = []
    for obj_rep in report.object_reports:
        warnings.extend(obj_rep.warnings)
    batch_state.warnings_text = "; ".join(warnings[:4]) if warnings else ""
    kept = sum(1 for obj_rep in report.object_reports if obj_rep.kept_original)
    batch_state.summary_text = (
        f"{report.succeeded}/{report.total_objects} OK | "
        f"{report.total_initial_tris:,} -> {report.total_final_tris:,} tris | "
        f"Failed: {report.failed}"
        + (f" | Not changed: {kept}" if kept else "")
    )


def _push_undo_safe(message: str) -> None:
    if bpy.app.background:
        return
    try:
        bpy.ops.ed.undo_push(message=message)
    except Exception:
        pass


def _remove_timer_safe(wm: bpy.types.WindowManager | None, timer: Any) -> None:
    if wm is not None and timer is not None:
        try:
            wm.event_timer_remove(timer)
        except Exception:
            pass


def _finish_progress_cleanly(context: bpy.types.Context | None) -> None:
    get_progress_state().finish()
    disable_progress_hud()
    end_wm_progress(context)
    trigger_ui_redraw(context)


def _build_per_object_batch_config(
    obj: bpy.types.Object,
    base_cfg: OptimizePipelineConfig,
    target_tris: int,
    honor_engine_override: bool,
) -> OptimizePipelineConfig:
    updates: dict[str, Any] = {}
    if target_tris != base_cfg.target_tris:
        updates["target_tris"] = max(1, int(target_tris))

    get_fn = getattr(obj, "get", None)
    if callable(get_fn):
        if honor_engine_override:
            override = get_fn(ENGINE_OVERRIDE_PROP_KEY)
            if isinstance(override, str):
                override_key = override.upper()
                if override_key in _VALID_ENGINE_OVERRIDES and override_key != base_cfg.engine_mode:
                    updates["engine_mode"] = override_key
        if bool(get_fn(OFF_ORIGIN_PROP_KEY, False)):
            if base_cfg.symmetry_x or base_cfg.symmetry_y or base_cfg.symmetry_z:
                updates["symmetry_x"] = False
                updates["symmetry_y"] = False
                updates["symmetry_z"] = False

    return replace(base_cfg, **updates) if updates else base_cfg


class _ShowsProgress:
    """Mixin: show the loading box and cursor percentage while an operator works.

    An operator whose ``_make_session`` returns a session works through it in short steps. Any
    other one takes a moment at most, so the box is drawn first and ``execute`` runs after that.
    """

    busy_text = "Working"
    busy_min_tris = 50_000

    _timer: Any = None
    _session: Any = None
    _ticks: int = 0

    def _make_session(self, context: bpy.types.Context, obj: bpy.types.Object) -> Any:
        return None

    def _finish_session(self, context: bpy.types.Context, session: Any) -> set[str]:
        return {"FINISHED"}

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if getattr(context, "window", None) is None or bpy.app.background:
            return self.execute(context)
        obj = _active_mesh_object(context)
        self._session = self._make_session(context, obj) if obj is not None else None
        if self._session is None and obj is not None and _count_mesh_tris_fast(obj) < self.busy_min_tris:
            return self.execute(context)

        self._ticks = 0
        name = obj.name if obj is not None else ""
        progress = get_progress_state()
        progress.start(title=f"{self.busy_text} {name}".strip(), target_obj_name=name, stage_label="Getting ready")
        progress.follow_mouse(event)
        enable_progress_hud()
        begin_wm_progress(context, 0, 100)
        trigger_ui_redraw(context)
        _set_active_modal_abort(lambda: self._stop(None))
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _release(self, context: bpy.types.Context | None) -> None:
        wm = getattr(context or bpy.context, "window_manager", None)
        _remove_timer_safe(wm, self._timer)
        self._timer = None
        _set_active_modal_abort(None)

    def _stop(self, context: bpy.types.Context | None) -> None:
        if self._session is not None:
            self._session.abort()
            self._session = None
        self._release(context)
        cancel_active_progress(context)
        trigger_ui_redraw(context)

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        progress = get_progress_state()
        if (event.type == "ESC" and event.value == "PRESS") or progress.cancel_requested or not progress.active:
            self._stop(context)
            self.report({"WARNING"}, "Stopped. Your model was not changed.")
            return {"CANCELLED"}
        progress.follow_mouse(event)
        if event.type != "TIMER":
            return {"RUNNING_MODAL"} if getattr(self._session, "blocks_input", False) else {"PASS_THROUGH"}

        self._ticks += 1
        if self._session is None:
            progress.update(fraction=0.1 * self._ticks, stage_label="Working, this takes a moment")
            update_wm_progress(0.1 * self._ticks, context)
            trigger_ui_redraw(context)
            if self._ticks < 4:  # Let the box reach the screen before the work starts.
                return {"RUNNING_MODAL"}
            try:
                return self.execute(context)
            finally:
                self._release(context)
                _finish_progress_cleanly(context)

        status = self._session.step()
        progress.update(fraction=self._session.fraction, stage_label=self._session.stage_label)
        update_wm_progress(self._session.fraction, context)
        trigger_ui_redraw(context)
        if status == "running":
            return {"RUNNING_MODAL"}
        session, self._session = self._session, None
        self._release(context)
        _finish_progress_cleanly(context)
        if status == "error":
            self.report({"ERROR"}, session.error or "Something went wrong. Your model was not changed.")
            return {"CANCELLED"}
        return self._finish_session(context, session)


class POLYGONE_OT_audit_mesh(Operator):
    """Look for problems in the selected model. Nothing is changed"""

    bl_idname = "poly_gone.audit_mesh"
    bl_label = "Check Model"
    bl_options = {"REGISTER"}

    _timer: Any = None
    _window: Any = None
    _target_obj_name: str = ""
    _step_phase: int = 0

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None and not get_progress_state().active

    def _cleanup_modal(self, context: bpy.types.Context | None, aborted: bool) -> None:
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is None:
            wm = getattr(bpy.context, "window_manager", None)
        _remove_timer_safe(wm, self._timer)
        self._timer = None
        self._window = None
        _set_active_modal_abort(None)
        if aborted:
            cancel_active_progress(context)
            trigger_ui_redraw(context)
        else:
            _finish_progress_cleanly(context)

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if getattr(context, "window", None) is None or bpy.app.background:
            return self.execute(context)

        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"WARNING"}, "Select a Mesh object to audit")
            return {"CANCELLED"}

        progress = get_progress_state()
        if progress.active:
            self.report({"WARNING"}, "Another Poly Gone operation is already running")
            return {"CANCELLED"}

        tri_count = _count_mesh_tris_fast(obj)
        self._target_obj_name = obj.name
        self._step_phase = 0

        progress.start(
            title=f"Checking {obj.name}",
            stage_total=1,
            target_obj_name=obj.name,
            stage_label="Studying the model",
            stage_index=1,
        )
        progress.follow_mouse(_event)
        enable_progress_hud()
        begin_wm_progress(context, 0, 100)
        update_wm_progress(0.1, context)
        trigger_ui_redraw(context)

        _set_active_modal_abort(lambda: self._cleanup_modal(None, aborted=True))
        self._window = context.window
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type == "ESC" and event.value in {"PRESS", "ANY"}:
            self._cleanup_modal(context, aborted=True)
            self.report({"WARNING"}, "Poly Gone audit cancelled")
            return {"CANCELLED"}

        progress = get_progress_state()
        progress.follow_mouse(event)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if progress.cancel_requested or not progress.active:
            self._cleanup_modal(context, aborted=True)
            return {"CANCELLED"}

        if self._step_phase == 0:
            self._step_phase = 1
            progress.update(fraction=0.35, detail="")
            update_wm_progress(0.35, context)
            trigger_ui_redraw(context)
            return {"RUNNING_MODAL"}

        obj = bpy.data.objects.get(self._target_obj_name)
        if obj is None or obj.type != "MESH" or obj.data is None:
            self._cleanup_modal(context, aborted=True)
            self.report({"WARNING"}, "Target mesh was removed before audit completed")
            return {"CANCELLED"}

        try:
            settings = context.scene.poly_gone
            report = audit_mesh(obj, crease_angle_rad=settings.crease_angle)
            _populate_audit_state(context, report)
        except Exception as exc:
            self._cleanup_modal(context, aborted=True)
            self.report({"ERROR"}, f"Audit failed: {exc}")
            return {"CANCELLED"}

        self._cleanup_modal(context, aborted=False)
        self.report(
            {"INFO"},
            f"Poly Gone Audit ({report.object_name}): Health {report.health_score}/100 | "
            f"{report.tri_count:,} tris | Recommended: {report.recommended_mode}",
        )
        return {"FINISHED"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"WARNING"}, "Select a Mesh object to audit")
            return {"CANCELLED"}

        settings = context.scene.poly_gone
        report = audit_mesh(obj, crease_angle_rad=settings.crease_angle)
        _populate_audit_state(context, report)

        self.report(
            {"INFO"},
            f"Poly Gone Audit ({report.object_name}): Health {report.health_score}/100 | "
            f"{report.tri_count:,} tris | Recommended: {report.recommended_mode}",
        )
        return {"FINISHED"}


class POLYGONE_OT_large_mesh_prompt(Operator):
    """Choose what to do with a very large model"""

    bl_idname = "poly_gone.large_mesh_prompt"
    bl_label = "This Model Is Very Large"
    bl_options = {"REGISTER"}

    large_mesh_action: EnumProperty(
        name="Action",
        description="What to do with this large model",
        items=[
            (
                "AUTO_SEPARATE",
                "Split It into Parts for Me",
                "Fastest. Makes a new collection of parts and keeps the original safe",
            ),
            (
                "MANUAL_SEPARATE",
                "Stop, I Will Split It Myself",
                "Nothing is changed. In Edit Mode press P to split the model",
            ),
            (
                "PROCEED_SINGLE",
                "Continue with the Whole Model",
                "Can take several minutes, and Blender may stop responding while it works",
            ),
        ],
        default="AUTO_SEPARATE",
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

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None and not get_progress_state().active

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        settings = context.scene.poly_gone
        self.separation_surface_type = settings.separation_surface_type
        return context.window_manager.invoke_props_dialog(self, width=440)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.poly_gone
        obj = _active_mesh_object(context)
        tri_count = _count_mesh_tris_fast(obj) if obj is not None else 0
        obj_name = obj.name if obj is not None else "<None>"

        info_box = layout.box()
        info_box.label(
            text=f"{obj_name}: {tri_count:,} tris (limit: {settings.large_mesh_threshold_tris:,})",
            icon="INFO",
        )

        warn_box = layout.box()
        warn_box.alert = True
        warn_box.label(text="Before you split:", icon="ERROR")
        for line in textwrap.wrap(_SEPARATION_ACCURACY_WARNING, width=62):
            warn_box.label(text=line)

        layout.label(text="Model type (used when splitting):")
        row = layout.row(align=True)
        row.prop(self, "separation_surface_type", expand=True)

        layout.separator(factor=0.5)
        layout.label(text="What do you want to do?")
        col = layout.column(align=True)
        col.prop(self, "large_mesh_action", expand=True)

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.poly_gone
        settings.separation_surface_type = self.separation_surface_type

        if self.large_mesh_action == "MANUAL_SEPARATE":
            self.report(
                {"INFO"},
                "Cancelled optimization so you can separate parts manually (Edit Mode -> P).",
            )
            return {"CANCELLED"}

        if self.large_mesh_action == "AUTO_SEPARATE":
            ctx_mode = (
                "INVOKE_DEFAULT"
                if (getattr(context, "window", None) is not None and not bpy.app.background)
                else "EXEC_DEFAULT"
            )
            return bpy.ops.poly_gone.separate_mesh(ctx_mode)

        ctx_mode = (
            "INVOKE_DEFAULT"
            if (getattr(context, "window", None) is not None and not bpy.app.background)
            else "EXEC_DEFAULT"
        )
        res = bpy.ops.poly_gone.optimize_budget(ctx_mode, skip_large_prompt=True)
        # Never return {"RUNNING_MODAL"} from a dialog's execute() — return FINISHED so wmOperator frees cleanly.
        if "CANCELLED" in res:
            return {"CANCELLED"}
        return {"FINISHED"}


class POLYGONE_OT_separate_mesh(_ShowsProgress, Operator):
    """Split the model into smaller parts in a new collection. The original is kept safe"""

    bl_idname = "poly_gone.separate_mesh"
    bl_label = "Split Model into Parts"
    bl_options = {"REGISTER", "UNDO"}
    busy_text = "Splitting"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None and not get_progress_state().active

    def _make_config(self, context: bpy.types.Context) -> SeparateConfig:
        settings = context.scene.poly_gone
        return SeparateConfig(
            separation_mode=settings.separation_mode,
            separation_surface_type=settings.separation_surface_type,
            keep_backup=settings.keep_backup,
            max_chunk_tris=settings.max_chunk_tris,
            crease_angle_rad=settings.crease_angle,
            coplanar_angle_rad=settings.coplanar_angle,
        )

    def _make_session(self, context: bpy.types.Context, obj: bpy.types.Object) -> Any:
        tris = _count_mesh_tris_fast(obj)
        if tris < self.busy_min_tris:
            return None
        return StepwiseSession(iter_separate_mesh_object(context, obj, self._make_config(context)), tris)

    def _finish_session(self, context: bpy.types.Context, session: Any) -> set[str]:
        return self._show_report(context, session.report)

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"WARNING"}, "Select a Mesh object to separate")
            return {"CANCELLED"}
        return self._show_report(context, separate_mesh_object(context, obj, self._make_config(context)))

    def _show_report(self, context: bpy.types.Context, report: SeparateReport) -> set[str]:
        settings = context.scene.poly_gone
        if not report.created_objects:
            for warn in report.warnings:
                self.report({"WARNING"}, warn)
            if not report.warnings:
                self.report({"WARNING"}, "No mesh parts were created")
            return {"CANCELLED"}

        root_col = bpy.data.collections.get(report.root_collection_name)
        if root_col is not None:
            settings.batch_collection = root_col
            settings.batch_scope = "COLLECTION"

        for sel_obj in list(getattr(context, "selected_objects", ())):
            try:
                sel_obj.select_set(False)
            except Exception:
                pass

        first_part: bpy.types.Object | None = None
        for part_name in report.created_objects:
            part_obj = bpy.data.objects.get(part_name)
            if part_obj is not None:
                part_obj.select_set(True)
                if first_part is None:
                    first_part = part_obj

        view_layer = getattr(context, "view_layer", None)
        if view_layer is not None and first_part is not None and first_part.name in view_layer.objects:
            view_layer.objects.active = first_part

        for warn in report.warnings:
            self.report({"WARNING"}, warn)

        self.report(
            {"INFO"},
            f"Separated {report.source_object_name} into {len(report.created_objects)} part(s) "
            f"in '{report.root_collection_name}' "
            f"(HS: {report.hard_surface_parts}, Org: {report.organic_parts}, "
            f"Chunks: {report.spatial_chunks_created})",
        )
        return {"FINISHED"}


class POLYGONE_OT_merge_parts(_ShowsProgress, Operator):
    """Join the split parts back into one model"""

    bl_idname = "poly_gone.merge_parts"
    bl_label = "Join Parts Again"
    bl_options = {"REGISTER", "UNDO"}
    busy_text = "Joining"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if get_progress_state().active:
            return False
        return _has_batch_source(context) or _active_mesh_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.poly_gone
        if settings.batch_scope == "COLLECTION" and settings.batch_collection is not None:
            source: Any = settings.batch_collection
        else:
            targets = collect_target_mesh_objects(context, scope="SELECTED")
            if not targets:
                active = _active_mesh_object(context)
                targets = [active] if active is not None else []
            source = targets

        report = merge_separated_parts(
            context,
            source,
            config=MergeConfig(
                delete_source_parts=False,
                hide_source_parts=True,
                apply_transforms=True,
                preserve_sharp_seams=True,
                link_to_scene=True,
            ),
        )
        if not report.merged_object_name:
            msg = "; ".join(report.warnings) if report.warnings else "No valid parts found to merge"
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}

        merged_obj = bpy.data.objects.get(report.merged_object_name)
        if merged_obj is not None:
            _refresh_overlay_if_enabled(context, merged_obj)

        for warn in report.warnings:
            self.report({"WARNING"}, warn)

        self.report(
            {"INFO"},
            f"Merged {report.source_part_count} part(s) into '{report.merged_object_name}' "
            f"({report.total_tris:,} tris, {report.material_count} materials)",
        )
        return {"FINISHED"}


class POLYGONE_OT_backup_snapshot(Operator):
    """Save a hidden copy of the model as it is now"""

    bl_idname = "poly_gone.backup_snapshot"
    bl_label = "Save Copy"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None and not get_progress_state().active

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}
        backup_obj = backup_original_object(context, obj)
        self.report({"INFO"}, f"Saved backup snapshot: {backup_obj.name}")
        return {"FINISHED"}


class POLYGONE_OT_restore_backup(_ShowsProgress, Operator):
    """Bring back the model as it was before Poly Gone changed it"""

    bl_idname = "poly_gone.restore_backup"
    bl_label = "Restore Original"
    bl_options = {"REGISTER", "UNDO"}
    busy_text = "Restoring"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if get_progress_state().active:
            return False
        obj = _active_mesh_object(context)
        if obj is None:
            return False
        backup_name = obj.get(BACKUP_PROP_KEY)
        if backup_name:
            backup_obj = bpy.data.objects.get(backup_name)
            if backup_obj is not None and backup_obj.get("poly_gone_source_name") == obj.name:
                return True
        split_col = obj.get(SPLIT_COLLECTION_PROP_KEY)
        if split_col and bpy.data.collections.get(split_col) is not None:
            return True
        split_src = obj.get(SPLIT_SOURCE_PROP_KEY)
        if split_src and bpy.data.objects.get(split_src) is not None:
            return True
        return False

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}
        target_name = str(obj.get(SPLIT_SOURCE_PROP_KEY) or obj.name)
        if not restore_original_object(context, obj, remove_backup=True):
            self.report({"WARNING"}, "Backup snapshot not found")
            return {"CANCELLED"}
        view_layer = getattr(context, "view_layer", None)
        vl_active = getattr(getattr(view_layer, "objects", None), "active", None)
        restored = bpy.data.objects.get(target_name) or vl_active or _active_mesh_object(context)
        restored_name = restored.name if restored is not None else target_name
        _refresh_overlay_if_enabled(context, restored)
        self.report({"INFO"}, f"Restored original mesh for {restored_name}")
        return {"FINISHED"}


class POLYGONE_OT_repair_mesh(_ShowsProgress, Operator):
    """Only repair the model: remove loose bits and fix badly connected edges"""

    bl_idname = "poly_gone.repair_mesh"
    bl_label = "Repair Mesh"
    bl_options = {"REGISTER", "UNDO"}
    busy_text = "Repairing"

    _obj_name: str = ""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None and not get_progress_state().active

    def _make_session(self, context: bpy.types.Context, obj: bpy.types.Object) -> Any:
        if _count_mesh_tris_fast(obj) < _BACKGROUND_TOOL_TRIS:
            return None
        self._obj_name = obj.name
        settings = context.scene.poly_gone
        cfg = RepairConfig(force_watertight=settings.force_watertight)
        return BackgroundSession(context, obj, cfg, keep_backup=settings.keep_backup)

    def _finish_session(self, context: bpy.types.Context, session: Any) -> set[str]:
        return self._show_report(context, bpy.data.objects[self._obj_name], session.report)

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}

        _ensure_backup_if_enabled(context, obj)
        cfg = RepairConfig(force_watertight=context.scene.poly_gone.force_watertight)
        return self._show_report(context, obj, repair_mesh_object(obj, cfg))

    def _show_report(
        self,
        context: bpy.types.Context,
        obj: bpy.types.Object,
        report: RepairReport,
    ) -> set[str]:
        _refresh_overlay_if_enabled(context, obj)
        self.report(
            {"INFO"},
            f"Poly Gone Heal ({obj.name}): welded {report.welded_verts} verts, "
            f"purged {report.purged_debris_faces} debris faces, filled {report.filled_holes} holes, "
            f"manifold_repaired={report.manifold_repaired}, non_manifold={report.final_non_manifold_edges}",
        )
        return {"FINISHED"}


class POLYGONE_OT_cull_occluded(_ShowsProgress, Operator):
    """Only delete parts hidden inside the model that nobody can see"""

    bl_idname = "poly_gone.cull_occluded"
    bl_label = "Remove Hidden Parts"
    bl_options = {"REGISTER", "UNDO"}
    busy_text = "Removing hidden parts from"

    _obj_name: str = ""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None and not get_progress_state().active

    def _make_session(self, context: bpy.types.Context, obj: bpy.types.Object) -> Any:
        if _count_mesh_tris_fast(obj) < _BACKGROUND_TOOL_TRIS:
            return None
        self._obj_name = obj.name
        keep_backup = context.scene.poly_gone.keep_backup
        return BackgroundSession(context, obj, OcclusionConfig(), keep_backup=keep_backup)

    def _finish_session(self, context: bpy.types.Context, session: Any) -> set[str]:
        return self._show_report(context, bpy.data.objects[self._obj_name], session.report)

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}

        _ensure_backup_if_enabled(context, obj)
        return self._show_report(context, obj, cull_occluded_object(obj))

    def _show_report(
        self,
        context: bpy.types.Context,
        obj: bpy.types.Object,
        report: OcclusionReport,
    ) -> set[str]:
        _refresh_overlay_if_enabled(context, obj)
        self.report(
            {"INFO"},
            f"Poly Gone Cull ({obj.name}): removed {report.culled_faces} faces "
            f"({report.culled_islands} hidden islands), {report.remaining_faces} faces remaining",
        )
        return {"FINISHED"}


class POLYGONE_OT_optimize_budget(Operator):
    """Clean up and reduce the selected model using the choices above"""

    bl_idname = "poly_gone.optimize_budget"
    bl_label = "Optimize Mesh"
    bl_options = {"REGISTER"}

    skip_large_prompt: BoolProperty(
        name="Skip Large Mesh Prompt",
        default=False,
        options={"SKIP_SAVE"},
    )

    _timer: Any = None
    _window: Any = None
    _session: OptimizePipelineSession | None = None
    _target_obj_name: str = ""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None and not get_progress_state().active

    def _abort_modal(self, context: bpy.types.Context | None) -> None:
        if self._session is not None:
            try:
                self._session.abort()
            except Exception:
                pass
            self._session = None
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is None:
            wm = getattr(bpy.context, "window_manager", None)
        _remove_timer_safe(wm, self._timer)
        self._timer = None
        self._window = None
        _set_active_modal_abort(None)
        cancel_active_progress(context)
        trigger_ui_redraw(context)

    def _cleanup_modal_finished(self, context: bpy.types.Context | None) -> None:
        self._session = None
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is None:
            wm = getattr(bpy.context, "window_manager", None)
        _remove_timer_safe(wm, self._timer)
        self._timer = None
        self._window = None
        _set_active_modal_abort(None)
        _finish_progress_cleanly(context)

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if getattr(context, "window", None) is None or bpy.app.background:
            return self.execute(context)

        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"WARNING"}, "Select a Mesh object to optimize")
            return {"CANCELLED"}

        progress = get_progress_state()
        if progress.active:
            self.report({"WARNING"}, "Another Poly Gone operation is already running")
            return {"CANCELLED"}

        settings = context.scene.poly_gone
        tri_count = _count_mesh_tris_fast(obj)
        if not self.skip_large_prompt and tri_count > settings.large_mesh_threshold_tris:
            return bpy.ops.poly_gone.large_mesh_prompt("INVOKE_DEFAULT")

        cfg = build_pipeline_config_from_settings(
            settings,
            quadwild_executable=_get_quadwild_executable(context),
            source_tris=tri_count,
        )
        session = create_responsive_session(context, obj, cfg, tri_count)
        self._session = session
        self._target_obj_name = obj.name

        progress.start(
            title=f"Optimizing {obj.name} ({tri_count:,} triangles)",
            stage_total=session.stage_total,
            target_obj_name=obj.name,
            stage_label=session.stage_label,
            stage_index=1,
        )
        progress.follow_mouse(_event)
        enable_progress_hud()
        begin_wm_progress(context, 0, 100)
        update_wm_progress(0.0, context)
        trigger_ui_redraw(context)

        _set_active_modal_abort(lambda: self._abort_modal(None))
        self._window = context.window
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type == "ESC" and event.value in {"PRESS", "ANY"}:
            self._abort_modal(context)
            self.report({"WARNING"}, "Poly Gone optimization cancelled (ESC)")
            return {"CANCELLED"}

        progress = get_progress_state()
        progress.follow_mouse(event)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if progress.cancel_requested or not progress.active or self._session is None:
            self._abort_modal(context)
            return {"CANCELLED"}

        status = self._session.step()
        stage_idx = min(self._session.stage_total, self._session.step_index + (0 if status == "finished" else 1))
        progress.update(
            fraction=self._session.fraction,
            stage_label=self._session.stage_label,
            stage_index=stage_idx,
            stage_total=self._session.stage_total,
        )
        update_wm_progress(self._session.fraction, context)
        trigger_ui_redraw(context)

        if status == "running":
            return {"RUNNING_MODAL"}

        if status == "error":
            err_msg = self._session.error or "Optimization failed"
            self._abort_modal(context)
            self.report({"ERROR"}, err_msg)
            return {"CANCELLED"}

        report = self._session.report
        self._cleanup_modal_finished(context)
        if report is None:
            self.report({"ERROR"}, "Optimization finished without a report")
            return {"CANCELLED"}

        target_obj = bpy.data.objects.get(self._target_obj_name) or _active_mesh_object(context)
        face_count = (
            len(target_obj.data.polygons)
            if (target_obj is not None and target_obj.type == "MESH" and target_obj.data is not None)
            else None
        )
        _populate_optimize_state(context, report, face_count=face_count)
        if target_obj is not None:
            _refresh_overlay_if_enabled(context, target_obj)
        if not report.kept_original:
            _push_undo_safe("Poly Gone Optimize")

        for warn in report.warnings:
            self.report({"WARNING"}, warn)
        if report.kept_original:
            return {"FINISHED"}

        opt_state = context.scene.poly_gone_opt
        self.report(
            {"INFO"},
            f"Poly Gone Optimized ({report.object_name}, {report.engine_used}): "
            f"{report.initial_tris:,} -> {report.final_tris:,} tris | "
            f"Quads: {report.quad_ratio * 100.0:.1f}% | "
            f"Culled: {opt_state.culled_faces} faces | Max Drift: {opt_state.max_error_pct:.2f}%",
        )
        return {"FINISHED"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}

        settings = context.scene.poly_gone
        src_tris = _count_mesh_tris_fast(obj)
        cfg = build_pipeline_config_from_settings(
            settings,
            quadwild_executable=_get_quadwild_executable(context),
            source_tris=src_tris,
        )
        report = run_optimize_pipeline(context, obj, cfg)
        face_count = len(obj.data.polygons) if obj.data is not None else None
        _populate_optimize_state(context, report, face_count=face_count)

        if settings.show_overlay:
            _refresh_overlay_if_enabled(context, obj)

        for warn in report.warnings:
            self.report({"WARNING"}, warn)
        if report.kept_original:
            return {"FINISHED"}

        opt_state = context.scene.poly_gone_opt
        self.report(
            {"INFO"},
            f"Poly Gone Optimized ({report.object_name}, {report.engine_used}): "
            f"{report.initial_tris:,} -> {report.final_tris:,} tris | "
            f"Quads: {report.quad_ratio * 100.0:.1f}% | "
            f"Culled: {opt_state.culled_faces} faces | Max Drift: {opt_state.max_error_pct:.2f}%",
        )
        return {"FINISHED"}


class POLYGONE_OT_rearrange_topo(_ShowsProgress, Operator):
    """Lay out new faces at about the same count. Use this when the faces look messy"""

    bl_idname = "poly_gone.rearrange_topo"
    bl_label = "Rebuild Faces"
    bl_options = {"REGISTER", "UNDO"}
    busy_text = "Rebuilding faces of"

    mode: EnumProperty(
        name="Rebuild Style",
        description="How the new faces should be laid out",
        items=[
            ("DEFAULT", "Use Panel Setting", "Use the style chosen in the panel"),
            ("CLEAN_QUADS", "Neat Quads", "New four-sided faces that follow the sharp edges"),
            ("REBUILD_FLAT", "Flat Faces", "Only tidy flat surfaces. The shape does not change"),
            ("SMOOTH_REFLOW", "Smooth", "Rebuild and smooth the whole surface. For closed, rounded models"),
        ],
        default="DEFAULT",
        options={"SKIP_SAVE"},
    )
    target_faces: IntProperty(
        name="Target Faces",
        description="How many faces to make. 0 keeps about the same number",
        default=0,
        min=0,
        soft_max=500000,
        options={"SKIP_SAVE"},
    )

    _initial_tris: int = 0
    _obj_name: str = ""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _active_mesh_object(context) is not None and not get_progress_state().active

    def _make_config(self, context: bpy.types.Context) -> RearrangeConfig:
        settings = context.scene.poly_gone
        resolved_mode = (
            str(settings.rearrange_mode).upper()
            if self.mode == "DEFAULT"
            else str(self.mode).upper()
        )
        return RearrangeConfig(
            mode=resolved_mode,
            target_faces=int(self.target_faces),
            crease_angle_rad=float(settings.crease_angle),
            project_to_backup=bool(settings.project_to_backup),
            max_deviation_pct=max(float(settings.max_deviation_pct), 2.5),
            quadwild_executable=_get_quadwild_executable(context),
        )

    def _make_session(self, context: bpy.types.Context, obj: bpy.types.Object) -> Any:
        self._initial_tris = _count_mesh_tris_fast(obj)
        self._obj_name = obj.name
        keep_backup = context.scene.poly_gone.keep_backup
        return BackgroundSession(context, obj, self._make_config(context), keep_backup=keep_backup)

    def _finish_session(self, context: bpy.types.Context, session: Any) -> set[str]:
        return self._show_report(context, bpy.data.objects[self._obj_name], session.report)

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"WARNING"}, "Select a Mesh object to rearrange")
            return {"CANCELLED"}
        _ensure_backup_if_enabled(context, obj)
        self._initial_tris = _count_mesh_tris_fast(obj)
        return self._show_report(context, obj, rearrange_mesh_object(context, obj, self._make_config(context)))

    def _show_report(
        self,
        context: bpy.types.Context,
        obj: bpy.types.Object,
        report: RearrangeReport,
    ) -> set[str]:
        initial_tris = self._initial_tris
        final_tris = _count_mesh_tris_fast(obj)

        _populate_rearrange_state(
            context,
            report,
            initial_tris=initial_tris,
            final_tris=final_tris,
        )
        _refresh_overlay_if_enabled(context, obj)

        for warn in report.warnings:
            self.report({"WARNING"}, warn)
        for warn in report.uv_warnings:
            self.report({"WARNING"}, warn)

        if not report.success:
            if not report.warnings and not report.uv_warnings:
                self.report({"WARNING"}, f"Rearrange Topo kept original mesh for {obj.name}")
            return {"CANCELLED"}

        after = report.after_metrics
        val4_str = "N/A" if after.val4_ratio is None else f"{after.val4_ratio * 100.0:.1f}%"
        self.report(
            {"INFO"},
            f"Poly Gone Rearrange Topo ({report.object_name}, {report.mode_used}/{report.backend_used}): "
            f"{initial_tris:,} -> {final_tris:,} tris | "
            f"Q: {after.quad_ratio * 100.0:.1f}% | val4: {val4_str}",
        )
        return {"FINISHED"}


class POLYGONE_OT_toggle_overlay(_ShowsProgress, Operator):
    """Show or hide colours on the model that point out problems"""

    bl_idname = "poly_gone.toggle_overlay"
    bl_label = "Show Check View"
    bl_options = {"REGISTER"}
    busy_text = "Coloring"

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


class POLYGONE_OT_refresh_overlay(_ShowsProgress, Operator):
    """Update the check view after the model has changed"""

    bl_idname = "poly_gone.refresh_overlay"
    bl_label = "Update Check View"
    bl_options = {"REGISTER"}
    busy_text = "Coloring"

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
    """Protect the selected edges so they stay sharp. Works in Edit Mode"""

    bl_idname = "poly_gone.mark_guide_crease"
    bl_label = "Protect Edges"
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
    """Stop protecting the selected edges. Works in Edit Mode"""

    bl_idname = "poly_gone.clear_guide_crease"
    bl_label = "Unprotect Edges"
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
    """Optimize all the chosen models one after another"""

    bl_idname = "poly_gone.batch_optimize"
    bl_label = "Optimize All"
    bl_options = {"REGISTER"}

    _timer: Any = None
    _window: Any = None
    _target_names: list[str]
    _target_configs: list[OptimizePipelineConfig]
    _current_idx: int = 0
    _current_session: OptimizePipelineSession | None = None
    _total_objects: int = 0
    _succeeded: int = 0
    _skipped: int = 0
    _failed: int = 0
    _total_initial_tris: int = 0
    _total_final_tris: int = 0
    _object_reports: list[OptimizePipelineReport]
    _errors: list[tuple[str, str]]
    _allocated_budgets: dict[str, int]
    _alloc_mode: str = "TOTAL_BUDGET"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _has_batch_source(context) and not get_progress_state().active

    def _abort_modal(self, context: bpy.types.Context | None) -> None:
        if self._current_session is not None:
            try:
                self._current_session.abort()
            except Exception:
                pass
            self._current_session = None
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is None:
            wm = getattr(bpy.context, "window_manager", None)
        _remove_timer_safe(wm, self._timer)
        self._timer = None
        self._window = None
        _set_active_modal_abort(None)
        cancel_active_progress(context)
        trigger_ui_redraw(context)

    def _cleanup_modal_finished(self, context: bpy.types.Context | None) -> None:
        self._current_session = None
        wm = getattr(context, "window_manager", None) if context is not None else None
        if wm is None:
            wm = getattr(bpy.context, "window_manager", None)
        _remove_timer_safe(wm, self._timer)
        self._timer = None
        self._window = None
        _set_active_modal_abort(None)
        _finish_progress_cleanly(context)

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if getattr(context, "window", None) is None or bpy.app.background:
            return self.execute(context)

        progress = get_progress_state()
        if progress.active:
            self.report({"WARNING"}, "Another Poly Gone operation is already running")
            return {"CANCELLED"}

        settings = context.scene.poly_gone
        targets = collect_target_mesh_objects(
            context,
            scope=settings.batch_scope,
            collection=settings.batch_collection,
        )
        if not targets:
            self.report({"WARNING"}, "No eligible mesh objects found for batch optimization")
            return {"CANCELLED"}

        qw_exe = _get_quadwild_executable(context)
        alloc_mode = str(settings.batch_budget_mode).upper()
        part_tris = [_count_mesh_tris_fast(obj) for obj in targets]
        if alloc_mode == "TOTAL_BUDGET":
            base_cfg = build_pipeline_config_from_settings(
                settings,
                quadwild_executable=qw_exe,
                source_tris=sum(part_tris),
            )
            budgets = allocate_proportional_budgets(part_tris, base_cfg.target_tris, min_per_part=12)
        else:
            base_cfg = build_pipeline_config_from_settings(settings, quadwild_executable=qw_exe)
            budgets = [
                build_pipeline_config_from_settings(
                    settings,
                    quadwild_executable=qw_exe,
                    source_tris=tris,
                ).target_tris
                for tris in part_tris
            ]

        self._target_names = [obj.name for obj in targets]
        self._target_configs = [
            _build_per_object_batch_config(
                obj,
                base_cfg,
                budget,
                settings.batch_honor_engine_override,
            )
            for obj, budget in zip(targets, budgets)
        ]
        self._allocated_budgets = {obj.name: b for obj, b in zip(targets, budgets)}
        self._alloc_mode = alloc_mode
        self._current_idx = 0
        self._current_session = None
        self._total_objects = len(targets)
        self._succeeded = 0
        self._skipped = 0
        self._failed = 0
        self._total_initial_tris = 0
        self._total_final_tris = 0
        self._object_reports = []
        self._errors = []

        progress.start(
            title=f"Optimizing {self._total_objects} models",
            stage_total=self._total_objects,
            target_obj_name=self._target_names[0],
            stage_label=f"Preparing {self._target_names[0]}",
            stage_index=1,
        )
        progress.follow_mouse(_event)
        enable_progress_hud()
        begin_wm_progress(context, 0, 100)
        update_wm_progress(0.0, context)
        trigger_ui_redraw(context)

        _set_active_modal_abort(lambda: self._abort_modal(None))
        self._window = context.window
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type == "ESC" and event.value in {"PRESS", "ANY"}:
            self._abort_modal(context)
            self.report({"WARNING"}, "Poly Gone batch optimization cancelled (ESC)")
            return {"CANCELLED"}

        progress = get_progress_state()
        progress.follow_mouse(event)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if progress.cancel_requested or not progress.active:
            self._abort_modal(context)
            return {"CANCELLED"}

        total = max(1, self._total_objects)
        while self._current_session is None and self._current_idx < self._total_objects:
            name = self._target_names[self._current_idx]
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "MESH" or obj.data is None:
                self._skipped += 1
                self._current_idx += 1
                continue
            part_cfg = self._target_configs[self._current_idx]
            try:
                self._current_session = create_responsive_session(
                    context, obj, part_cfg, _count_mesh_tris_fast(obj)
                )
            except Exception as exc:
                self._failed += 1
                self._errors.append((name, f"{type(exc).__name__}: {exc}"))
                self._current_idx += 1
                continue
            progress.update(
                fraction=self._current_idx / total,
                stage_label=f"{name} ({self._current_idx + 1}/{self._total_objects})",
                stage_index=self._current_idx + 1,
                stage_total=self._total_objects,
                detail=self._current_session.stage_label,
            )

        if self._current_session is not None:
            name = self._target_names[self._current_idx]
            status = self._current_session.step()
            overall = (self._current_idx + self._current_session.fraction) / total
            progress.update(
                fraction=overall,
                stage_label=f"{name} ({self._current_idx + 1}/{self._total_objects})",
                stage_index=self._current_idx + 1,
                stage_total=self._total_objects,
                detail=self._current_session.stage_label,
            )
            update_wm_progress(overall, context)
            trigger_ui_redraw(context)

            if status == "running":
                return {"RUNNING_MODAL"}
            if status == "finished" and self._current_session.report is not None:
                rep = self._current_session.report
                self._succeeded += 1
                self._total_initial_tris += rep.initial_tris
                self._total_final_tris += rep.final_tris
                self._object_reports.append(rep)
            else:
                self._failed += 1
                self._errors.append((name, self._current_session.error or "Failed"))
            self._current_session = None
            self._current_idx += 1
            if self._current_idx < self._total_objects:
                return {"RUNNING_MODAL"}

        batch_report = BatchOptimizeReport(
            total_objects=self._total_objects,
            succeeded=self._succeeded,
            skipped=self._skipped,
            failed=self._failed,
            total_initial_tris=self._total_initial_tris,
            total_final_tris=self._total_final_tris,
            object_reports=self._object_reports,
            errors=self._errors,
            budget_allocation_mode=self._alloc_mode,
            allocated_budgets=self._allocated_budgets,
        )
        _populate_batch_state(context, batch_report)
        self._cleanup_modal_finished(context)
        _refresh_overlay_if_enabled(context, _active_mesh_object(context))
        _push_undo_safe("Poly Gone Batch Optimize")

        level = "WARNING" if batch_report.failed > 0 else "INFO"
        self.report(
            {level},
            f"Poly Gone Batch: {batch_report.succeeded}/{batch_report.total_objects} optimized | "
            f"{batch_report.total_initial_tris:,} -> {batch_report.total_final_tris:,} tris | "
            f"Failed: {batch_report.failed}",
        )
        return {"FINISHED"}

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

        qw_exe = _get_quadwild_executable(context)
        alloc_mode = str(settings.batch_budget_mode).upper()
        if alloc_mode == "PER_OBJECT" and (
            settings.budget_input_mode == "RATIO" or settings.ui_mode == "SIMPLE"
        ):
            total_init = 0
            total_final = 0
            succeeded = 0
            skipped = 0
            failed = 0
            reports: list[OptimizePipelineReport] = []
            errors: list[tuple[str, str]] = []
            allocs: dict[str, int] = {}
            for target in targets:
                src_tris = _count_mesh_tris_fast(target)
                per_cfg = build_pipeline_config_from_settings(
                    settings,
                    quadwild_executable=qw_exe,
                    source_tris=src_tris,
                )
                allocs[target.name] = per_cfg.target_tris
                sub_rep = run_batch_optimize(
                    context,
                    [target],
                    per_cfg,
                    budget_allocation_mode="PER_OBJECT",
                    honor_engine_override=settings.batch_honor_engine_override,
                )
                succeeded += sub_rep.succeeded
                skipped += sub_rep.skipped
                failed += sub_rep.failed
                total_init += sub_rep.total_initial_tris
                total_final += sub_rep.total_final_tris
                reports.extend(sub_rep.object_reports)
                errors.extend(sub_rep.errors)
            report = BatchOptimizeReport(
                total_objects=len(targets),
                succeeded=succeeded,
                skipped=skipped,
                failed=failed,
                total_initial_tris=total_init,
                total_final_tris=total_final,
                object_reports=reports,
                errors=errors,
                budget_allocation_mode="PER_OBJECT",
                allocated_budgets=allocs,
            )
        else:
            total_src = (
                sum(_count_mesh_tris_fast(obj) for obj in targets)
                if alloc_mode == "TOTAL_BUDGET"
                else None
            )
            cfg = build_pipeline_config_from_settings(
                settings,
                quadwild_executable=qw_exe,
                source_tris=total_src,
            )
            report = run_batch_optimize(
                context,
                targets,
                cfg,
                budget_allocation_mode=alloc_mode,
                honor_engine_override=settings.batch_honor_engine_override,
            )

        _populate_batch_state(context, report)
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
    """Bring back the originals of all the chosen models"""

    bl_idname = "poly_gone.batch_restore"
    bl_label = "Restore All"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _has_batch_source(context) and not get_progress_state().active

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
    """Save your current settings to a file"""

    bl_idname = "poly_gone.export_preset"
    bl_label = "Save Settings"
    bl_options = {"REGISTER"}

    filepath: StringProperty(
        name="File Path",
        description="Where to save the settings file",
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
    """Load settings from a saved file"""

    bl_idname = "poly_gone.import_preset"
    bl_label = "Load Settings"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(
        name="File Path",
        description="The settings file to load",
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
    POLYGONE_OT_large_mesh_prompt,
    POLYGONE_OT_separate_mesh,
    POLYGONE_OT_merge_parts,
    POLYGONE_OT_repair_mesh,
    POLYGONE_OT_cull_occluded,
    POLYGONE_OT_optimize_budget,
    POLYGONE_OT_rearrange_topo,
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
    abort_active_modal_operator()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

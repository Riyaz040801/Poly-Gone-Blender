"""3D Viewport N-Panel hierarchy for Poly Gone."""

from __future__ import annotations

import bpy
from bpy.types import Panel
import numpy as np

from ..pipeline.runner import (
    BACKUP_PROP_KEY,
    ENGINE_OVERRIDE_PROP_KEY,
    SOURCE_PROP_KEY,
    SPLIT_COLLECTION_PROP_KEY,
    SPLIT_SOURCE_PROP_KEY,
)
from .overlay import OverlayManager
from .progress import get_progress_state

_ENGINE_LABELS = {
    "HYBRID_AUTO": "Hybrid Auto",
    "HARD_SURFACE": "Hard-Surface",
    "ORGANIC": "Organic Quad",
}


def _fmt_compact_count(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return f"{count:,}"


def _read_mesh_tri_count_readonly(mesh: bpy.types.Mesh) -> int:
    """Read triangle count safely inside Panel.draw() without mutating mesh caches."""
    loop_tris = getattr(mesh, "loop_triangles", None)
    if loop_tris is not None and len(loop_tris) > 0:
        return len(loop_tris)
    polys = getattr(mesh, "polygons", None)
    if polys is None or len(polys) == 0:
        return 0
    n_p = len(polys)
    if hasattr(polys, "foreach_get"):
        totals = np.empty(n_p, dtype=np.int32)
        polys.foreach_get("loop_total", totals)
        return int(np.maximum(1, totals - 2).sum())
    return sum(max(1, len(getattr(p, "vertices", ())) - 2) for p in polys)


def _draw_kv_row(
    layout: bpy.types.UILayout,
    key: str,
    value: str,
    factor: float = 0.48,
    icon: str = "NONE",
) -> None:
    split = layout.split(factor=factor, align=True)
    left = split.row(align=True)
    left.label(text=key)
    right = split.row(align=True)
    right.alignment = "RIGHT"
    if icon != "NONE":
        right.label(text=value, icon=icon)
    else:
        right.label(text=value)


def _has_restore_target(obj: bpy.types.Object | None) -> bool:
    if obj is None or obj.type != "MESH":
        return False
    return bool(
        obj.get(BACKUP_PROP_KEY)
        or obj.get(SPLIT_COLLECTION_PROP_KEY)
        or obj.get(SPLIT_SOURCE_PROP_KEY)
    )


def _has_owned_backup(obj: bpy.types.Object | None) -> bool:
    if obj is None or obj.type != "MESH":
        return False
    backup_name = obj.get(BACKUP_PROP_KEY)
    if not backup_name:
        return False
    backup_obj = bpy.data.objects.get(backup_name)
    return backup_obj is not None and backup_obj.get(SOURCE_PROP_KEY) == obj.name


def _get_addon_preferences(context: bpy.types.Context) -> bpy.types.AddonPreferences | None:
    addon_key = (__package__ or "poly_gone.ui").rsplit(".", 1)[0]
    prefs_map = getattr(context, "preferences", None)
    if prefs_map is None:
        return None
    entry = prefs_map.addons.get(addon_key)
    if entry is None:
        return None
    return entry.preferences


def _format_easy_result_line(opt: bpy.types.PropertyGroup, mesh_obj: bpy.types.Object | None) -> str:
    goal = str(getattr(opt, "topology_goal", "CLEAN_QUADS") or "CLEAN_QUADS").upper()
    src = _fmt_compact_count(int(opt.initial_tris))
    dst = _fmt_compact_count(int(opt.final_tris))
    if goal == "KEEP_FLAT":
        faces = int(getattr(opt, "face_count", 0))
        ngons = int(getattr(opt, "ngon_count", 0))
        line = f"{src} -> {dst} | {faces:,} Flat Panels ({ngons:,} N-gons)"
    elif goal == "ULTRA_LOW":
        line = f"{src} -> {dst} | Game Tris"
    else:
        line = f"{src} -> {dst} | {opt.quad_ratio:.0f}% Quads"
    if mesh_obj is not None and opt.object_name and opt.object_name != mesh_obj.name:
        line = f"[{opt.object_name}] {line}"
    return line


def _draw_progress_card(layout: bpy.types.UILayout, progress: object) -> None:
    prog_box = layout.box()
    prog_box.label(text=progress.title or "Poly Gone — Processing...", icon="TIME")
    if progress.stage_total > 1 and progress.stage_index > 0:
        stage_txt = f"Stage {progress.stage_index}/{progress.stage_total}: {progress.stage_label}"
    else:
        stage_txt = progress.stage_label or "Working..."
    if progress.detail:
        stage_txt = f"{stage_txt} — {progress.detail}"
    prog_box.label(text=stage_txt)
    pct = int(round(max(0.0, min(1.0, progress.fraction)) * 100.0))
    _draw_kv_row(
        prog_box,
        f"{pct}% ({progress.elapsed_sec:.1f}s)",
        "ESC to cancel",
        factor=0.52,
        icon="CANCEL",
    )


def _draw_heavy_mesh_banner(
    layout: bpy.types.UILayout,
    tri_count: int,
    threshold_tris: int,
    *,
    is_busy: bool,
) -> None:
    warn_box = layout.box()
    warn_box.alert = True
    warn_box.label(
        text=f"Heavy mesh ({_fmt_compact_count(tri_count)} tris > {_fmt_compact_count(threshold_tris)})",
        icon="ERROR",
    )
    warn_box.label(text="Separate into parts for faster, cleaner results.")
    sep_row = warn_box.row(align=True)
    sep_row.enabled = not is_busy
    sep_row.operator(
        "poly_gone.separate_mesh",
        text="Separate Mesh into Parts",
        icon="OUTLINER_COLLECTION",
    )


class POLYGONE_PT_main(Panel):
    """Overview and primary actions N-Panel for Poly Gone."""

    bl_label = "Poly Gone"
    bl_idname = "POLYGONE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Poly Gone"
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.poly_gone
        audit = context.scene.poly_gone_audit
        opt = context.scene.poly_gone_opt
        obj = context.active_object
        mesh_obj = obj if (obj is not None and obj.type == "MESH" and obj.data is not None) else None
        progress = get_progress_state().snapshot()
        tri_count = _read_mesh_tri_count_readonly(mesh_obj.data) if mesh_obj is not None else 0
        is_heavy = mesh_obj is not None and tri_count > settings.large_mesh_threshold_tris

        if progress.active:
            _draw_progress_card(layout, progress)

        if settings.ui_mode == "SIMPLE":
            _draw_main_simple(layout, settings, opt, mesh_obj, tri_count, is_heavy, progress)
        else:
            _draw_main_advanced(layout, settings, audit, opt, mesh_obj, tri_count, is_heavy, progress)


def _draw_main_simple(
    layout: bpy.types.UILayout,
    settings: bpy.types.PropertyGroup,
    opt: bpy.types.PropertyGroup,
    mesh_obj: bpy.types.Object | None,
    tri_count: int,
    is_heavy: bool,
    progress: object,
) -> None:
    # Compact Header Card
    header_box = layout.box()
    if mesh_obj is None:
        header_box.label(text="No Active Mesh Selected", icon="OBJECT_DATAMODE")
    else:
        split = header_box.split(factor=0.60, align=True)
        split.label(text=mesh_obj.name, icon="MESH_DATA")
        count_row = split.row(align=True)
        count_row.alignment = "RIGHT"
        count_row.label(
            text=f"Mesh: {_fmt_compact_count(tri_count)}",
            icon="ERROR" if is_heavy else "NONE",
        )

    if is_heavy:
        _draw_heavy_mesh_banner(
            layout,
            tri_count,
            settings.large_mesh_threshold_tris,
            is_busy=progress.active,
        )

    # Controls block (dimmed when busy, keeping progress card above bright)
    ctrl = layout.column(align=False)
    ctrl.enabled = not progress.active

    # 1. Shape Type
    shape_col = ctrl.column(align=True)
    shape_col.label(text="1. Shape Type")
    shape_row = shape_col.row(align=True)
    shape_row.prop_enum(settings, "engine_mode", "HARD_SURFACE", text="Hard-Surface")
    shape_row.prop_enum(settings, "engine_mode", "ORGANIC", text="Organic")
    shape_row.prop_enum(settings, "engine_mode", "HYBRID_AUTO", text="Auto")

    # 2. Goal + Detail
    goal_col = ctrl.column(align=True)
    goal_col.label(text="2. Goal")
    goal_row = goal_col.row(align=True)
    goal_row.prop(settings, "topology_goal", expand=True)

    detail_row = goal_col.row(align=True)
    detail_row.label(text="Detail:")
    detail_btns = detail_row.row(align=True)
    detail_btns.prop(settings, "quality_level", expand=True)

    # 3. Primary CTA
    cta_row = ctrl.row(align=True)
    cta_row.scale_y = 1.5
    cta_row.operator(
        "poly_gone.optimize_budget",
        text="Optimize & Clean Topo",
        icon="MOD_REMESH",
    )

    # 4. Rescue Row
    rescue_row = ctrl.row(align=True)
    rescue_row.operator(
        "poly_gone.rearrange_topo",
        text="Rearrange Topo",
        icon="FILE_REFRESH",
    )
    restore_row = rescue_row.row(align=True)
    restore_row.enabled = (not progress.active) and _has_restore_target(mesh_obj)
    restore_row.operator(
        "poly_gone.restore_backup",
        text="Restore Original",
        icon="LOOP_BACK",
    )

    # Goal-Aware Last Result Line
    if opt.has_result:
        res_box = layout.box()
        res_box.label(
            text=_format_easy_result_line(opt, mesh_obj),
            icon="CHECKMARK" if opt.budget_met else "INFO",
        )


def _draw_main_advanced(
    layout: bpy.types.UILayout,
    settings: bpy.types.PropertyGroup,
    audit: bpy.types.PropertyGroup,
    opt: bpy.types.PropertyGroup,
    mesh_obj: bpy.types.Object | None,
    tri_count: int,
    is_heavy: bool,
    progress: object,
) -> None:
    # Active Mesh Status Card
    card = layout.box()
    if mesh_obj is None:
        card.label(text="No Active Mesh Selected", icon="OBJECT_DATAMODE")
    else:
        override = str(mesh_obj.get(ENGINE_OVERRIDE_PROP_KEY, "") or "").upper()
        eff_mode = override if override in _ENGINE_LABELS else settings.engine_mode
        badge = _ENGINE_LABELS.get(eff_mode, eff_mode)
        header = card.split(factor=0.62, align=True)
        header.label(text=mesh_obj.name, icon="MESH_DATA")
        badge_row = header.row(align=True)
        badge_row.alignment = "RIGHT"
        badge_row.label(text=badge)

        _draw_kv_row(
            card,
            "Triangles:",
            f"{tri_count:,}",
            factor=0.48,
            icon="ERROR" if is_heavy else "NONE",
        )

        if audit.has_result and audit.object_name == mesh_obj.name:
            topo_val = f"N-Gons: {audit.ngon_faces} | NM: {audit.non_manifold_edges}"
        else:
            topo_val = f"Faces: {len(mesh_obj.data.polygons):,} | Verts: {len(mesh_obj.data.vertices):,}"
        _draw_kv_row(card, "Topology:", topo_val, factor=0.40)

        if opt.has_result:
            res_val = opt.summary_text or _format_easy_result_line(opt, mesh_obj)
            if opt.object_name and opt.object_name != mesh_obj.name and not res_val.startswith("["):
                res_val = f"[{opt.object_name}] {res_val}"
            _draw_kv_row(
                card,
                "Last Result:",
                res_val,
                factor=0.38,
                icon="CHECKMARK" if opt.budget_met else "INFO",
            )

        if is_heavy:
            _draw_heavy_mesh_banner(
                layout,
                tri_count,
                settings.large_mesh_threshold_tris,
                is_busy=progress.active,
            )

    # Target & Preset Strip
    setup_box = layout.box()
    setup_box.enabled = not progress.active
    setup_box.prop(settings, "preset")

    mode_row = setup_box.row(align=True)
    mode_row.prop(settings, "budget_input_mode", expand=True)

    if settings.budget_input_mode == "TRIS":
        setup_box.prop(settings, "target_tris")
    else:
        setup_box.prop(settings, "target_ratio")
        if mesh_obj is not None and tri_count > 0:
            est_target = max(12, int(round(tri_count * settings.target_ratio)))
            _draw_kv_row(setup_box, "Resolved Target:", f"~{est_target:,} tris", factor=0.52)

    setup_box.prop(settings, "engine_mode")

    # Primary CTA Row
    cta_row = layout.row(align=True)
    cta_row.scale_y = 1.4
    cta_row.enabled = not progress.active
    cta_row.operator("poly_gone.audit_mesh", text="Audit", icon="VIEWZOOM")
    cta_row.operator("poly_gone.optimize_budget", text="Optimize", icon="MOD_DECIM")

    rescue_row = layout.row(align=True)
    rescue_row.enabled = not progress.active
    rescue_row.operator("poly_gone.rearrange_topo", text="Rearrange Topo", icon="FILE_REFRESH")
    restore_row = rescue_row.row(align=True)
    restore_row.enabled = (not progress.active) and _has_restore_target(mesh_obj)
    restore_row.operator("poly_gone.restore_backup", text="Restore Original", icon="LOOP_BACK")


class POLYGONE_PT_diagnostics(Panel):
    """Collapsible topology diagnostics sub-panel."""

    bl_label = "Diagnostics"
    bl_idname = "POLYGONE_PT_diagnostics"
    bl_parent_id = "POLYGONE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Poly Gone"
    bl_order = 10
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        audit = context.scene.poly_gone_audit
        opt = context.scene.poly_gone_opt
        obj = context.active_object
        progress = get_progress_state().snapshot()

        audit_row = layout.row(align=True)
        audit_row.enabled = not progress.active
        audit_row.operator("poly_gone.audit_mesh", text="Audit Mesh", icon="VIEWZOOM")

        if not audit.has_result and not opt.has_result:
            layout.label(text="Run Audit or Optimize for metrics.", icon="INFO")
            return

        if audit.has_result:
            stale = obj is None or obj.name != audit.object_name
            score_label = f"Health: {audit.health_score}/100 ({audit.recommended_mode})"
            if stale:
                score_label = f"[{audit.object_name}] {score_label}"
            layout.label(
                text=score_label,
                icon="CHECKMARK" if audit.health_score >= 75 else "ERROR",
            )

        grid = layout.box()
        if opt.has_result:
            val4_txt = "N/A" if opt.val4_ratio < 0.0 else f"{opt.val4_ratio * 100.0:.1f}%"
            _draw_kv_row(grid, "Q%:", f"{opt.quad_ratio:.1f}%", factor=0.52)
            _draw_kv_row(grid, "val4%:", val4_txt, factor=0.52)
            _draw_kv_row(
                grid,
                "6+ Poles:",
                f"{opt.pole_6p:,} ({opt.pole_6p_ratio * 100.0:.1f}%)",
                factor=0.52,
            )
            _draw_kv_row(grid, "Slivers %:", f"{opt.sliver_ratio * 100.0:.1f}%", factor=0.52)
            _draw_kv_row(grid, "Folded Quads:", f"{opt.folded_quad_count:,}", factor=0.52)
            _draw_kv_row(grid, "N-gons:", f"{opt.ngon_count:,}", factor=0.52)

        if audit.has_result:
            _draw_kv_row(grid, "Islands:", f"{audit.island_count:,}", factor=0.52)
            _draw_kv_row(grid, "Non-Manifold:", f"{audit.non_manifold_edges:,}", factor=0.52)
            _draw_kv_row(grid, "Open Borders:", f"{audit.boundary_edges:,}", factor=0.52)
            _draw_kv_row(grid, "Degenerate Faces:", f"{audit.degenerate_faces:,}", factor=0.52)
            _draw_kv_row(grid, "Poles (5 / 6+):", f"{audit.e_poles:,} / {audit.high_poles:,}", factor=0.52)
            _draw_kv_row(grid, "Occluded Est.:", f"~{audit.estimated_occluded_pct:.1f}%", factor=0.52)

        if opt.has_result:
            hs_pct = opt.hard_surface_pct
            org_pct = max(0.0, 100.0 - hs_pct)
            _draw_kv_row(grid, "Hard / Organic:", f"{hs_pct:.0f}% / {org_pct:.0f}%", factor=0.52)
            _draw_kv_row(
                grid,
                "Hausdorff Max / Mean:",
                f"{opt.max_error_pct:.2f}% / {opt.mean_error_pct:.2f}%",
                factor=0.54,
            )
            _draw_kv_row(
                grid,
                "Backend Used:",
                opt.backend_used or opt.engine_used or "N/A",
                factor=0.48,
            )
            _draw_kv_row(
                grid,
                "Funnel Used:",
                "Yes" if opt.coarse_funnel_used else "No",
                factor=0.52,
            )
        elif audit.has_result:
            _draw_kv_row(grid, "Q%:", f"{audit.quad_ratio:.1f}%", factor=0.52)
            _draw_kv_row(
                grid,
                "Sharp / Coplanar:",
                f"{audit.sharp_edges:,} / {audit.coplanar_redundant_edges:,}",
                factor=0.52,
            )


class POLYGONE_PT_separator(Panel):
    """Collapsible large-mesh separator and part-merging sub-panel."""

    bl_label = "Mesh Separator"
    bl_idname = "POLYGONE_PT_separator"
    bl_parent_id = "POLYGONE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Poly Gone"
    bl_order = 20
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.poly_gone
        progress = get_progress_state().snapshot()
        layout.enabled = not progress.active

        layout.label(text="Surface Profile:")
        surf_row = layout.row(align=True)
        surf_row.prop(settings, "separation_surface_type", expand=True)

        props_col = layout.column(align=True)
        props_col.use_property_split = True
        props_col.use_property_decorate = False
        props_col.prop(settings, "large_mesh_threshold_tris")
        props_col.prop(settings, "separation_mode")
        props_col.prop(settings, "max_chunk_tris")

        note_box = layout.box()
        note_box.label(text="Separation Accuracy Note:", icon="INFO")
        note_box.label(text="Separated parts do not share seams")
        note_box.label(text="or cross-part occlusion during remesh.")

        btn_col = layout.column(align=True)
        btn_col.operator(
            "poly_gone.separate_mesh",
            text="Separate into Sub-Collections",
            icon="OUTLINER_COLLECTION",
        )
        btn_col.operator(
            "poly_gone.merge_parts",
            text="Merge Optimized Parts",
            icon="AUTOMERGE_ON",
        )


class POLYGONE_PT_advanced(Panel):
    """Collapsible advanced solver, feature, symmetry, and preset I/O sub-panel."""

    bl_label = "Advanced Settings"
    bl_idname = "POLYGONE_PT_advanced"
    bl_parent_id = "POLYGONE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Poly Gone"
    bl_order = 30
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.poly_gone
        obj = context.active_object
        mesh_obj = obj if (obj is not None and obj.type == "MESH" and obj.data is not None) else None
        progress = get_progress_state().snapshot()
        layout.enabled = not progress.active

        # UI Mode toggle right at top of Advanced
        mode_box = layout.box()
        mode_box.label(text="Show Expert Controls", icon="PREFERENCES")
        mode_row = mode_box.row(align=True)
        mode_row.prop(settings, "ui_mode", expand=True)

        # Rearrange Topo settings
        rearrange_box = layout.box()
        rearrange_box.label(text="Rearrange Topo", icon="FILE_REFRESH")
        rmode_row = rearrange_box.row(align=True)
        rmode_row.prop(settings, "rearrange_mode", expand=True)
        rearrange_box.prop(settings, "project_to_backup")
        if settings.project_to_backup and not _has_owned_backup(mesh_obj):
            rearrange_box.label(
                text="No backup found; detail limited to current mesh.",
                icon="INFO",
            )

        pipe_box = layout.box()
        pipe_box.use_property_split = False
        pipe_box.label(text="Pipeline & Structure", icon="MOD_REMESH")
        pipe_col = pipe_box.column(align=True)
        pipe_col.prop(settings, "heal_non_manifold")
        pipe_col.prop(settings, "force_watertight")
        pipe_col.prop(settings, "cull_internals")
        pipe_col.prop(settings, "cull_interior_faces")
        pipe_col.prop(settings, "coarse_to_fine_enabled")
        pipe_col.prop(settings, "lock_features")
        pipe_col.prop(settings, "lock_circular_holes")
        pipe_col.prop(settings, "dissolve_coplanar")
        pipe_col.prop(settings, "join_quads")
        pipe_col.prop(settings, "strict_budget")
        pipe_col.prop(settings, "keep_backup")

        thresh_box = layout.box()
        thresh_box.label(text="Thresholds & Deviation", icon="PREFERENCES")
        thresh_col = thresh_box.column(align=True)
        thresh_col.use_property_split = True
        thresh_col.use_property_decorate = False
        thresh_col.prop(settings, "crease_angle")
        thresh_col.prop(settings, "coplanar_angle")
        thresh_col.prop(settings, "aggressiveness")
        thresh_col.prop(settings, "max_deviation_pct")

        sym_box = layout.box()
        sym_box.label(text="Symmetry & Guide Creases", icon="MOD_MIRROR")
        sym_row = sym_box.row(align=True)
        sym_row.label(text="Symmetry:")
        sym_row.prop(settings, "symmetry_x", toggle=True)
        sym_row.prop(settings, "symmetry_y", toggle=True)
        sym_row.prop(settings, "symmetry_z", toggle=True)

        guide_row = sym_box.row(align=True)
        guide_row.enabled = mesh_obj is not None and mesh_obj.mode == "EDIT"
        guide_row.label(text="Guides:")
        guide_row.operator("poly_gone.mark_guide_crease", text="Mark", icon="EDGESEL")
        guide_row.operator("poly_gone.clear_guide_crease", text="Clear", icon="X")

        util_row = sym_box.row(align=True)
        util_row.operator("poly_gone.repair_mesh", text="Heal Only", icon="TOOL_SETTINGS")
        util_row.operator("poly_gone.cull_occluded", text="Cull", icon="XRAY")
        util_row.operator("poly_gone.backup_snapshot", text="Snapshot", icon="DUPLICATE")

        prefs = _get_addon_preferences(context)
        if prefs is not None and hasattr(prefs, "quadwild_executable"):
            ext_box = layout.box()
            ext_box.label(text="External Solver (Optional)", icon="CONSOLE")
            ext_box.prop(prefs, "quadwild_executable")

        io_box = layout.box()
        io_box.label(text="Preset JSON", icon="FILE_TEXT")
        io_row = io_box.row(align=True)
        io_row.operator("poly_gone.export_preset", text="Export JSON", icon="EXPORT")
        io_row.operator("poly_gone.import_preset", text="Import JSON", icon="IMPORT")


class POLYGONE_PT_overlay(Panel):
    """Collapsible viewport overlay and surface deviation heatmap legend sub-panel."""

    bl_label = "Overlay & Heatmap"
    bl_idname = "POLYGONE_PT_overlay"
    bl_parent_id = "POLYGONE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Poly Gone"
    bl_order = 40
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.poly_gone
        progress = get_progress_state().snapshot()
        layout.enabled = not progress.active
        overlay_active = OverlayManager.is_enabled()

        ov_row = layout.row(align=True)
        ov_row.operator(
            "poly_gone.toggle_overlay",
            text="Hide Overlay" if overlay_active else "Show Overlay",
            icon="HIDE_OFF" if overlay_active else "HIDE_ON",
            depress=overlay_active,
        )
        ov_row.operator("poly_gone.refresh_overlay", text="", icon="FILE_REFRESH")

        flags_row = layout.row(align=True)
        flags_row.prop(settings, "overlay_creases", toggle=True)
        flags_row.prop(settings, "overlay_defects", toggle=True)
        flags_row.prop(settings, "overlay_heatmap", toggle=True)

        slider_col = layout.column(align=True)
        slider_col.use_property_split = True
        slider_col.use_property_decorate = False
        slider_col.prop(settings, "heatmap_max_pct")

        legend = layout.box()
        legend.label(text="Heatmap & Diagnostic Legend", icon="COLOR")
        _draw_kv_row(legend, "Green:", "0% Drift / Accurate", factor=0.35, icon="KEYTYPE_JITTER_VEC")
        _draw_kv_row(legend, "Yellow:", "Moderate (~50% Max)", factor=0.35, icon="KEYTYPE_KEYFRAME_VEC")
        _draw_kv_row(legend, "Red:", ">= Max Drift / Non-Manifold", factor=0.35, icon="KEYTYPE_EXTREME_VEC")
        _draw_kv_row(legend, "Cyan / Orange:", "Creases / 6+ Poles", factor=0.45)

        ov_data = OverlayManager.get_cached_data() if overlay_active else None
        if ov_data is not None:
            stats = layout.box()
            _draw_kv_row(stats, "Overlay Target:", ov_data.object_name, factor=0.48)
            _draw_kv_row(
                stats,
                "Creases / Defects:",
                f"{len(ov_data.crease_lines) // 2:,} / {len(ov_data.non_manifold_lines) // 2:,}",
                factor=0.52,
            )
            _draw_kv_row(stats, "High Poles:", f"{len(ov_data.high_pole_points):,}", factor=0.52)
            if ov_data.has_backup_ref:
                _draw_kv_row(stats, "Max Drift:", f"{ov_data.max_drift_pct:.2f}%", factor=0.52)


class POLYGONE_PT_batch(Panel):
    """Collapsible batch optimization and restoration sub-panel."""

    bl_label = "Batch Processing"
    bl_idname = "POLYGONE_PT_batch"
    bl_parent_id = "POLYGONE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Poly Gone"
    bl_order = 50
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.poly_gone
        batch = context.scene.poly_gone_batch
        progress = get_progress_state().snapshot()
        layout.enabled = not progress.active

        scope_row = layout.row(align=True)
        scope_row.prop(settings, "batch_scope", expand=True)
        if settings.batch_scope == "COLLECTION":
            layout.prop(settings, "batch_collection")

        layout.label(text="Budget Allocation:")
        bmode_row = layout.row(align=True)
        bmode_row.prop(settings, "batch_budget_mode", expand=True)

        chk_row = layout.row()
        chk_row.use_property_split = False
        chk_row.prop(settings, "batch_honor_engine_override")

        btn_row = layout.row(align=True)
        btn_row.operator("poly_gone.batch_optimize", text="Batch Optimize", icon="PLAY")
        btn_row.operator("poly_gone.batch_restore", text="Batch Restore", icon="LOOP_BACK")

        if batch.has_result:
            res_box = layout.box()
            _draw_kv_row(
                res_box,
                "Processed:",
                f"{batch.succeeded}/{batch.total_objects} OK (Failed: {batch.failed})",
                factor=0.42,
            )
            _draw_kv_row(
                res_box,
                "Total Tris:",
                f"{batch.total_initial_tris:,} -> {batch.total_final_tris:,}",
                factor=0.42,
            )
            _draw_kv_row(
                res_box,
                "Budget Mode:",
                batch.budget_allocation_mode or "TOTAL_BUDGET",
                factor=0.48,
            )
            if batch.error_summary:
                res_box.label(text=batch.error_summary, icon="ERROR")


# Parent-first registration order is required for bl_parent_id collapsible sub-panels.
_CLASSES = (
    POLYGONE_PT_main,
    POLYGONE_PT_diagnostics,
    POLYGONE_PT_separator,
    POLYGONE_PT_advanced,
    POLYGONE_PT_overlay,
    POLYGONE_PT_batch,
)


def register() -> None:
    """Register Poly Gone UI panels in parent-first order."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    """Unregister Poly Gone UI panels in child-first reverse order."""
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

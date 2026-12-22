"""3D Viewport N-Panel hierarchy for Poly Gone."""

from __future__ import annotations

import bpy
from bpy.types import Panel
import numpy as np

from ..core.carry_over import is_rigged
from ..pipeline.runner import (
    BACKUP_PROP_KEY,
    ENGINE_OVERRIDE_PROP_KEY,
    SOURCE_PROP_KEY,
    SPLIT_COLLECTION_PROP_KEY,
    SPLIT_SOURCE_PROP_KEY,
    resolve_quality_target_tris,
)
from .overlay import OverlayManager
from .progress import get_progress_state, plain_stage

_ENGINE_LABELS = {
    "HYBRID_AUTO": "Not Sure",
    "HARD_SURFACE": "Mechanical",
    "ORGANIC": "Organic",
}

# Largest surface movement (% of model size) still shown as a good result.
MAX_GOOD_SHAPE_CHANGE_PCT = 2.5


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
    """Return ``before -> after`` in plain words for the last run."""
    goal = str(getattr(opt, "topology_goal", "CLEAN_QUADS") or "CLEAN_QUADS").upper()
    src = _fmt_compact_count(int(opt.initial_tris))
    dst = _fmt_compact_count(int(opt.final_tris))
    line = f"{src} -> {dst} triangles"
    if goal == "CLEAN_QUADS":
        line = f"{line}, {opt.quad_ratio:.0f}% quads"
    if mesh_obj is not None and opt.object_name and opt.object_name != mesh_obj.name:
        line = f"[{opt.object_name}] {line}"
    return line


def _describe_shape_change(max_error_pct: float) -> tuple[bool, str]:
    """Return ``(is_ok, text)`` for the largest surface movement of the last run."""
    pct = float(max_error_pct)
    if not pct <= MAX_GOOD_SHAPE_CHANGE_PCT:  # also catches NaN
        return (False, f"Shape changed too much ({pct:.1f}%)")
    return (True, f"Shape kept well ({pct:.1f}% change)")


def _draw_result_card(
    layout: bpy.types.UILayout,
    opt: bpy.types.PropertyGroup,
    mesh_obj: bpy.types.Object | None,
) -> None:
    """Show size and shape accuracy of the last run; never a checkmark on a damaged shape."""
    if not opt.has_result:
        return
    box = layout.box()
    if opt.kept_original:
        box.label(text="Your model was not changed", icon="INFO")
        col = box.column(align=True)
        col.label(text=opt.keep_reason)
        # Fewest Faces only removes faces, so it keeps small or thin shapes the other goals cannot.
        can_switch = opt.topology_goal != "ULTRA_LOW"
        col.label(text='Try "Fewest Faces" or more detail.' if can_switch else "Try more detail.")
        return
    is_ok, shape_text = _describe_shape_change(opt.max_error_pct)
    box.label(text=_format_easy_result_line(opt, mesh_obj), icon="MESH_DATA")
    shape_col = box.column(align=True)
    shape_col.alert = not is_ok
    shape_col.label(text=shape_text, icon="CHECKMARK" if is_ok else "ERROR")
    if "SIMPLIFIED_QUADS" in opt.backend_used:
        box.label(text="Some triangles stay, to keep the shape", icon="INFO")
    if opt.raised_from_tris:
        box.label(text=f"Used more than {opt.raised_from_tris:,} triangles to keep the shape", icon="INFO")
    if not is_ok:
        shape_col.label(text="Click Restore Original, then")
        shape_col.label(text="try more detail or another type.")


def _describe_rig_data(mesh_obj: bpy.types.Object | None) -> str:
    """Name the animation data on the model in plain words, or return an empty string."""
    if mesh_obj is None:
        return ""
    found = []
    if len(mesh_obj.vertex_groups) > 0:
        found.append("bone weights" if is_rigged(mesh_obj) else "vertex groups")
    if mesh_obj.data.shape_keys is not None:
        found.append("shape keys")
    return " and ".join(found)


def _draw_rig_note(layout: bpy.types.UILayout, mesh_obj: bpy.types.Object | None) -> None:
    """Tell animators that their data is carried over, so they need not wonder."""
    rig_data = _describe_rig_data(mesh_obj)
    if rig_data:
        layout.label(text=f"Keeps {rig_data}", icon="CHECKMARK")


def _draw_progress_card(layout: bpy.types.UILayout, progress: object) -> None:
    prog_box = layout.box()
    prog_box.label(text=progress.title or "Poly Gone — Processing...", icon="TIME")
    if progress.stage_total > 1 and progress.stage_index > 0:
        stage_txt = f"Step {progress.stage_index} of {progress.stage_total}: {plain_stage(progress.stage_label)}"
    else:
        stage_txt = plain_stage(progress.stage_label) or "Working..."
    if progress.detail:
        stage_txt = f"{stage_txt} - {plain_stage(progress.detail)}"
    prog_box.label(text=stage_txt)
    pct = int(round(max(0.0, min(1.0, progress.fraction)) * 100.0))
    _draw_kv_row(
        prog_box,
        f"{pct}% ({progress.elapsed_sec:.0f} s)",
        "Esc to stop",
        factor=0.52,
        icon="CANCEL",
    )


def _draw_heavy_mesh_banner(
    layout: bpy.types.UILayout,
    tri_count: int,
    *,
    is_busy: bool,
) -> None:
    warn_box = layout.box()
    warn_box.alert = True
    warn_box.label(
        text=f"Very large model ({_fmt_compact_count(tri_count)} triangles)",
        icon="ERROR",
    )
    warn_box.label(text="Splitting it first is much faster.")
    sep_row = warn_box.row(align=True)
    sep_row.enabled = not is_busy
    sep_row.operator(
        "poly_gone.separate_mesh",
        text="Split into Parts",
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

        mode_row = layout.row(align=True)
        mode_row.enabled = not progress.active
        mode_row.prop(settings, "ui_mode", expand=True)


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
        header_box.label(text="Select a model first", icon="OBJECT_DATAMODE")
    else:
        split = header_box.split(factor=0.60, align=True)
        split.label(text=mesh_obj.name, icon="MESH_DATA")
        count_row = split.row(align=True)
        count_row.alignment = "RIGHT"
        count_row.label(
            text=f"{_fmt_compact_count(tri_count)} tris",
            icon="ERROR" if is_heavy else "NONE",
        )

    if is_heavy:
        _draw_heavy_mesh_banner(
            layout,
            tri_count,
            is_busy=progress.active,
        )

    _draw_rig_note(layout, mesh_obj)

    # Controls block (dimmed when busy, keeping progress card above bright)
    ctrl = layout.column(align=False)
    ctrl.enabled = not progress.active

    shape_col = ctrl.column(align=True)
    shape_col.label(text="1. What is it?")
    shape_row = shape_col.row(align=True)
    for mode in ("HARD_SURFACE", "ORGANIC", "HYBRID_AUTO"):
        shape_row.prop_enum(settings, "engine_mode", mode)

    # Stacked, not side by side, so the names stay readable in a narrow sidebar.
    goal_col = ctrl.column(align=True)
    goal_col.label(text="2. What do you need?")
    goal_col.prop(settings, "topology_goal", expand=True)

    # Flat clean-up on mechanical models removes only needless faces and has no target size.
    if not (settings.topology_goal == "KEEP_FLAT" and settings.engine_mode == "HARD_SURFACE"):
        detail_col = ctrl.column(align=True)
        detail_col.label(text="3. How much detail to keep?")
        detail_col.row(align=True).prop(settings, "quality_level", expand=True)
        if mesh_obj is not None and tri_count > 0:
            target = resolve_quality_target_tris(tri_count, settings.quality_level)
            detail_col.label(
                text=f"{_fmt_compact_count(tri_count)} -> about {_fmt_compact_count(target)} triangles"
            )

    cta_row = ctrl.row(align=True)
    cta_row.scale_y = 1.5
    cta_row.operator("poly_gone.optimize_budget", text="Optimize Model", icon="MOD_REMESH")

    if _has_restore_target(mesh_obj):
        ctrl.operator("poly_gone.restore_backup", text="Restore Original", icon="LOOP_BACK")
    if mesh_obj is not None and (
        mesh_obj.get(SPLIT_COLLECTION_PROP_KEY) or mesh_obj.get(SPLIT_SOURCE_PROP_KEY)
    ):
        ctrl.operator("poly_gone.merge_parts", text="Join Parts Again", icon="AUTOMERGE_ON")

    _draw_result_card(layout, opt, mesh_obj)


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
        card.label(text="Select a model first", icon="OBJECT_DATAMODE")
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
            topo_val = f"{audit.non_manifold_edges:,} broken edges"
        else:
            topo_val = f"{len(mesh_obj.data.polygons):,}"
        _draw_kv_row(card, "Faces:" if "broken" not in topo_val else "Problems:", topo_val, factor=0.40)

        if is_heavy:
            _draw_heavy_mesh_banner(
                layout,
                tri_count,
                is_busy=progress.active,
            )

    _draw_rig_note(layout, mesh_obj)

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
            _draw_kv_row(setup_box, "Result:", f"about {est_target:,}", factor=0.52)

    setup_box.prop(settings, "engine_mode", text="Type")

    # Primary CTA Row
    cta_row = layout.row(align=True)
    cta_row.scale_y = 1.4
    cta_row.enabled = not progress.active
    cta_row.operator("poly_gone.audit_mesh", text="Check", icon="VIEWZOOM")
    cta_row.operator("poly_gone.optimize_budget", text="Optimize", icon="MOD_DECIM")

    rescue_row = layout.row(align=True)
    rescue_row.enabled = not progress.active
    rescue_row.operator("poly_gone.rearrange_topo", text="Rebuild Faces", icon="FILE_REFRESH")
    restore_row = rescue_row.row(align=True)
    restore_row.enabled = (not progress.active) and _has_restore_target(mesh_obj)
    restore_row.operator("poly_gone.restore_backup", text="Restore Original", icon="LOOP_BACK")

    _draw_result_card(layout, opt, mesh_obj)


class _ExpertPanel:
    """Mixin: show a section only after the user chooses Expert."""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.scene.poly_gone.ui_mode == "ADVANCED"


class POLYGONE_PT_diagnostics(_ExpertPanel, Panel):
    """Collapsible topology diagnostics sub-panel."""

    bl_label = "Mesh Report"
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
        audit_row.operator("poly_gone.audit_mesh", text="Check Model", icon="VIEWZOOM")

        if not audit.has_result and not opt.has_result:
            layout.label(text="Click Check Model to see a report.", icon="INFO")
            return

        if audit.has_result:
            stale = obj is None or obj.name != audit.object_name
            score_label = f"Score {audit.health_score}/100, looks {_ENGINE_LABELS.get(audit.recommended_mode, audit.recommended_mode)}"
            if stale:
                score_label = f"[{audit.object_name}] {score_label}"
            layout.label(
                text=score_label,
                icon="CHECKMARK" if audit.health_score >= 75 else "ERROR",
            )

        grid = layout.box()
        if opt.has_result:
            val4_txt = "N/A" if opt.val4_ratio < 0.0 else f"{opt.val4_ratio * 100.0:.1f}%"
            _draw_kv_row(grid, "Quads:", f"{opt.quad_ratio:.1f}%", factor=0.52)
            _draw_kv_row(grid, "Neat Flow:", val4_txt, factor=0.52)
            _draw_kv_row(
                grid,
                "Messy Points:",
                f"{opt.pole_6p:,} ({opt.pole_6p_ratio * 100.0:.1f}%)",
                factor=0.52,
            )
            _draw_kv_row(grid, "Thin Faces:", f"{opt.sliver_ratio * 100.0:.1f}%", factor=0.52)
            _draw_kv_row(grid, "Folded Faces:", f"{opt.folded_quad_count:,}", factor=0.52)
            _draw_kv_row(grid, "5+ Sided Faces:", f"{opt.ngon_count:,}", factor=0.52)

        if audit.has_result:
            _draw_kv_row(grid, "Separate Parts:", f"{audit.island_count:,}", factor=0.52)
            _draw_kv_row(grid, "Broken Edges:", f"{audit.non_manifold_edges:,}", factor=0.52)
            _draw_kv_row(grid, "Open Edges:", f"{audit.boundary_edges:,}", factor=0.52)
            _draw_kv_row(grid, "Zero-Size Faces:", f"{audit.degenerate_faces:,}", factor=0.52)
            _draw_kv_row(grid, "Uneven Points:", f"{audit.e_poles:,} / {audit.high_poles:,}", factor=0.52)
            _draw_kv_row(grid, "Hidden Inside:", f"~{audit.estimated_occluded_pct:.1f}%", factor=0.52)

        if opt.has_result:
            hs_pct = opt.hard_surface_pct
            org_pct = max(0.0, 100.0 - hs_pct)
            _draw_kv_row(grid, "Mech. / Organic:", f"{hs_pct:.0f}% / {org_pct:.0f}%", factor=0.52)
            _draw_kv_row(
                grid,
                "Shape Change:",
                f"{opt.max_error_pct:.2f}%",
                factor=0.54,
            )
            _draw_kv_row(
                grid,
                "Method:",
                opt.backend_used or opt.engine_used or "N/A",
                factor=0.48,
            )
        elif audit.has_result:
            _draw_kv_row(grid, "Quads:", f"{audit.quad_ratio:.1f}%", factor=0.52)
            _draw_kv_row(
                grid,
                "Sharp / Flat Edges:",
                f"{audit.sharp_edges:,} / {audit.coplanar_redundant_edges:,}",
                factor=0.52,
            )


class POLYGONE_PT_separator(_ExpertPanel, Panel):
    """Collapsible large-mesh separator and part-merging sub-panel."""

    bl_label = "Split Large Model"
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

        layout.label(text="Model type:")
        surf_row = layout.row(align=True)
        surf_row.prop(settings, "separation_surface_type", expand=True)

        props_col = layout.column(align=True)
        props_col.use_property_split = True
        props_col.use_property_decorate = False
        props_col.prop(settings, "large_mesh_threshold_tris")
        props_col.prop(settings, "separation_mode")
        props_col.prop(settings, "max_chunk_tris")

        note_box = layout.box()
        note_box.label(text="Good to know", icon="INFO")
        note_box.label(text="Each part is optimized alone, so")
        note_box.label(text="small gaps can appear between them.")
        obj = context.active_object
        rig_data = _describe_rig_data(obj if obj is not None and obj.type == "MESH" else None)
        if rig_data:
            lost_box = layout.box()
            lost_box.alert = True
            lost_box.label(text=f"Splitting loses {rig_data}", icon="ERROR")

        btn_col = layout.column(align=True)
        btn_col.operator(
            "poly_gone.separate_mesh",
            text="Split into Parts",
            icon="OUTLINER_COLLECTION",
        )
        btn_col.operator(
            "poly_gone.merge_parts",
            text="Join Parts Again",
            icon="AUTOMERGE_ON",
        )


class POLYGONE_PT_advanced(_ExpertPanel, Panel):
    """Collapsible advanced solver, feature, symmetry, and preset I/O sub-panel."""

    bl_label = "More Settings"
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

        # Rearrange Topo settings
        rearrange_box = layout.box()
        rearrange_box.label(text="Rebuild Faces", icon="FILE_REFRESH")
        rmode_row = rearrange_box.row(align=True)
        rmode_row.prop(settings, "rearrange_mode", expand=True)
        rearrange_box.prop(settings, "project_to_backup")
        if settings.project_to_backup and not _has_owned_backup(mesh_obj):
            rearrange_box.label(
                text="No saved original yet.",
                icon="INFO",
            )

        pipe_col = layout.column(align=True)
        pipe_col.prop(settings, "keep_backup")
        pipe_col.prop(settings, "heal_non_manifold")
        pipe_col.prop(settings, "lock_features")
        pipe_col.prop(settings, "cull_internals")
        pipe_col.prop(settings, "force_watertight")

        angle_col = layout.column(align=True)
        angle_col.use_property_split = True
        angle_col.use_property_decorate = False
        angle_col.prop(settings, "crease_angle")

        sym_box = layout.box()
        sym_box.label(text="Mirror & Protected Edges", icon="MOD_MIRROR")
        sym_row = sym_box.row(align=True)
        sym_row.label(text="Mirror:")
        sym_row.prop(settings, "symmetry_x", toggle=True)
        sym_row.prop(settings, "symmetry_y", toggle=True)
        sym_row.prop(settings, "symmetry_z", toggle=True)

        guide_row = sym_box.row(align=True)
        guide_row.enabled = mesh_obj is not None and mesh_obj.mode == "EDIT"
        guide_row.label(text="Edges:")
        guide_row.operator("poly_gone.mark_guide_crease", text="Protect", icon="EDGESEL")
        guide_row.operator("poly_gone.clear_guide_crease", text="Clear", icon="X")

        tool_box = layout.box()
        tool_box.label(text="Do One Step Only", icon="TOOL_SETTINGS")
        util_row = tool_box.row(align=True)
        util_row.operator("poly_gone.repair_mesh", text="Repair", icon="TOOL_SETTINGS")
        util_row.operator("poly_gone.cull_occluded", text="Hidden Parts", icon="XRAY")
        util_row.operator("poly_gone.backup_snapshot", text="Save Copy", icon="DUPLICATE")


class POLYGONE_PT_rare(_ExpertPanel, Panel):
    """Rarely changed switches, external solver path and settings files."""

    bl_label = "Rarely Needed"
    bl_idname = "POLYGONE_PT_rare"
    bl_parent_id = "POLYGONE_PT_advanced"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Poly Gone"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.poly_gone
        layout.enabled = not get_progress_state().snapshot().active

        switch_col = layout.column(align=True)
        switch_col.prop(settings, "strict_budget")
        switch_col.prop(settings, "lock_circular_holes")
        switch_col.prop(settings, "dissolve_coplanar")
        switch_col.prop(settings, "join_quads")
        switch_col.prop(settings, "cull_interior_faces")
        switch_col.prop(settings, "coarse_to_fine_enabled")

        value_col = layout.column(align=True)
        value_col.use_property_split = True
        value_col.use_property_decorate = False
        value_col.prop(settings, "coplanar_angle")
        value_col.prop(settings, "aggressiveness")
        value_col.prop(settings, "max_deviation_pct")

        prefs = _get_addon_preferences(context)
        if prefs is not None and hasattr(prefs, "quadwild_executable"):
            layout.prop(prefs, "quadwild_executable")

        io_row = layout.row(align=True)
        io_row.operator("poly_gone.export_preset", text="Save Settings", icon="EXPORT")
        io_row.operator("poly_gone.import_preset", text="Load Settings", icon="IMPORT")


class POLYGONE_PT_overlay(_ExpertPanel, Panel):
    """Collapsible viewport overlay and surface deviation heatmap legend sub-panel."""

    bl_label = "Check View"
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
            text="Hide Check View" if overlay_active else "Show Check View",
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
        legend.label(text="What the colours mean", icon="COLOR")
        _draw_kv_row(legend, "Green:", "Same as original", factor=0.35, icon="KEYTYPE_JITTER_VEC")
        _draw_kv_row(legend, "Yellow:", "Moved a little", factor=0.35, icon="KEYTYPE_KEYFRAME_VEC")
        _draw_kv_row(legend, "Red:", "Moved a lot, or broken", factor=0.35, icon="KEYTYPE_EXTREME_VEC")
        _draw_kv_row(legend, "Cyan / Orange:", "Sharp / messy points", factor=0.45)

        ov_data = OverlayManager.get_cached_data() if overlay_active else None
        if ov_data is not None:
            stats = layout.box()
            _draw_kv_row(stats, "Model:", ov_data.object_name, factor=0.48)
            _draw_kv_row(
                stats,
                "Sharp / Broken:",
                f"{len(ov_data.crease_lines) // 2:,} / {len(ov_data.non_manifold_lines) // 2:,}",
                factor=0.52,
            )
            _draw_kv_row(stats, "Messy Points:", f"{len(ov_data.high_pole_points):,}", factor=0.52)
            if ov_data.has_backup_ref:
                _draw_kv_row(stats, "Shape Change:", f"{ov_data.max_drift_pct:.2f}%", factor=0.52)


class POLYGONE_PT_batch(_ExpertPanel, Panel):
    """Collapsible batch optimization and restoration sub-panel."""

    bl_label = "Several Models"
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

        layout.label(text="Triangle limit:")
        bmode_row = layout.row(align=True)
        bmode_row.prop(settings, "batch_budget_mode", expand=True)

        chk_row = layout.row()
        chk_row.use_property_split = False
        chk_row.prop(settings, "batch_honor_engine_override")

        btn_row = layout.row(align=True)
        btn_row.operator("poly_gone.batch_optimize", text="Optimize All", icon="PLAY")
        btn_row.operator("poly_gone.batch_restore", text="Restore All", icon="LOOP_BACK")

        if batch.has_result:
            res_box = layout.box()
            _draw_kv_row(
                res_box,
                "Done:",
                f"{batch.succeeded}/{batch.total_objects} ({batch.failed} failed)",
                factor=0.42,
            )
            _draw_kv_row(
                res_box,
                "Triangles:",
                f"{batch.total_initial_tris:,} -> {batch.total_final_tris:,}",
                factor=0.42,
            )
            if batch.error_summary:
                res_box.label(text=batch.error_summary, icon="ERROR")


# Parent-first registration order is required for bl_parent_id collapsible sub-panels.
_CLASSES = (
    POLYGONE_PT_main,
    POLYGONE_PT_diagnostics,
    POLYGONE_PT_separator,
    POLYGONE_PT_advanced,
    POLYGONE_PT_rare,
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

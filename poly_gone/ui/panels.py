"""3D Viewport N-Panel for Poly Gone."""

from __future__ import annotations

import bpy
from bpy.types import Panel

from ..pipeline.runner import BACKUP_PROP_KEY


class POLYGONE_PT_main(Panel):
    """Main Poly Gone N-Panel inside the 3D Viewport."""

    bl_label = "Poly Gone"
    bl_idname = "POLYGONE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Poly Gone"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.poly_gone
        audit = context.scene.poly_gone_audit
        opt = context.scene.poly_gone_opt
        obj = context.active_object

        # Top mode switcher (Simple vs Advanced)
        row = layout.row(align=True)
        row.prop(settings, "ui_mode", expand=True)

        # 1. Mesh Diagnostic Audit
        audit_box = layout.box()
        header = audit_box.row()
        header.label(text="1. Mesh Audit", icon="VIEWZOOM")
        audit_box.operator("poly_gone.audit_mesh", text="Audit Active Mesh", icon="MESH_DATA")

        if audit.has_result:
            stale = obj is None or obj.name != audit.object_name
            score_row = audit_box.row()
            score_label = f"Health: {audit.health_score}/100 ({audit.recommended_mode})"
            if stale:
                score_label = f"[{audit.object_name}] " + score_label
            score_row.label(text=score_label, icon="CHECKMARK" if audit.health_score >= 75 else "ERROR")

            col = audit_box.column(align=True)
            col.label(text=f"Tris: {audit.tri_count:,} | Faces: {audit.face_count:,} | Quads: {audit.quad_ratio:.1f}%")
            col.label(text=f"Non-Manifold: {audit.non_manifold_edges} | Islands: {audit.island_count} | Poles (6+): {audit.high_poles}")
            col.label(text=f"Coplanar Bloat Edges: {audit.coplanar_redundant_edges} | Hidden Interior: ~{audit.estimated_occluded_pct:.1f}%")

        # 2. Optimization Configuration
        opt_box = layout.box()
        opt_box.label(text="2. Optimization Setup", icon="MOD_REMESH")
        if settings.ui_mode == "SIMPLE":
            opt_box.prop(settings, "preset")
            opt_box.prop(settings, "target_tris")
            opt_box.prop(settings, "strict_budget")
        else:
            opt_box.prop(settings, "target_tris")
            opt_box.prop(settings, "strict_budget")
            opt_box.prop(settings, "crease_angle")
            opt_box.prop(settings, "aggressiveness")
            opt_box.prop(settings, "lock_features")
            opt_box.prop(settings, "dissolve_coplanar")
            opt_box.prop(settings, "heal_non_manifold")
            opt_box.prop(settings, "force_watertight")
            opt_box.prop(settings, "cull_internals")
            p3_box = opt_box.box()
            p3_box.label(text="Engine & Symmetry", icon="MOD_MIRROR")
            p3_box.prop(settings, "engine_mode")
            sym_row = p3_box.row(align=True)
            sym_row.label(text="Symmetry:")
            sym_row.prop(settings, "symmetry_x", toggle=True)
            sym_row.prop(settings, "symmetry_y", toggle=True)
            sym_row.prop(settings, "symmetry_z", toggle=True)

        # 3. Execute & Results
        run_box = layout.box()
        run_box.label(text="3. Optimize & Repair", icon="PLAY")
        primary_col = run_box.column(align=True)
        primary_col.scale_y = 1.3
        primary_col.operator("poly_gone.optimize_budget", text="Optimize Mesh", icon="MOD_DECIM")

        if settings.ui_mode == "ADVANCED":
            util_row = run_box.row(align=True)
            util_row.operator("poly_gone.repair_mesh", text="Heal Only", icon="TOOL_SETTINGS")
            util_row.operator("poly_gone.cull_occluded", text="Cull Internals", icon="XRAY")

        if opt.has_result:
            opt_stale = obj is None or obj.name != opt.object_name
            res_row = run_box.row()
            status_word = "Budget Met" if opt.budget_met else "Over Budget"
            res_label = f"{opt.initial_tris:,} -> {opt.final_tris:,} tris ({status_word})"
            if opt_stale:
                res_label = f"[{opt.object_name}] " + res_label
            res_row.label(text=res_label, icon="CHECKMARK" if opt.budget_met else "ERROR")

            active_sym = "".join(
                axis
                for axis, enabled in (
                    ("X", settings.symmetry_x),
                    ("Y", settings.symmetry_y),
                    ("Z", settings.symmetry_z),
                )
                if enabled
            ) or "Off"
            res_col = run_box.column(align=True)
            engine_lbl = opt.engine_used or settings.engine_mode
            if opt.backend_used:
                engine_lbl = f"{engine_lbl} ({opt.backend_used})"
            res_col.label(text=f"Engine: {engine_lbl} | Symmetry: {active_sym}")
            res_col.label(
                text=(
                    f"Culled: {opt.culled_faces:,} faces ({opt.culled_islands} islands) | "
                    f"Manifold Heal: {'Yes' if opt.manifold_repaired else 'No'}"
                )
            )
            res_col.label(text=f"Surface Drift: Mean {opt.mean_error_pct:.2f}% | Max {opt.max_error_pct:.2f}%")

        # 4. Non-Destructive Backup Stack
        stack_box = layout.box()
        stack_box.label(text="4. Non-Destructive Stack", icon="FILE_BACKUP")
        stack_box.prop(settings, "keep_backup")
        btn_row = stack_box.row(align=True)
        btn_row.operator("poly_gone.backup_snapshot", text="Snapshot", icon="DUPLICATE")
        has_backup = obj is not None and obj.type == "MESH" and bool(obj.get(BACKUP_PROP_KEY))
        restore_col = btn_row.column(align=True)
        restore_col.enabled = has_backup
        restore_col.operator("poly_gone.restore_backup", text="Restore", icon="LOOP_BACK")


_CLASSES = (POLYGONE_PT_main,)


def register() -> None:
    """Register Poly Gone UI panels."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    """Unregister Poly Gone UI panels."""
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

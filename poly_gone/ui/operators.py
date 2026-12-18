"""Blender operators for Poly Gone mesh auditing and non-destructive backup/restore."""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core.audit import audit_mesh
from ..pipeline.runner import BACKUP_PROP_KEY, backup_original_object, restore_original_object


def _active_mesh_object(context: bpy.types.Context) -> bpy.types.Object | None:
    obj = context.active_object
    if obj is not None and obj.type == "MESH" and obj.data is not None:
        return obj
    return None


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


_CLASSES = (
    POLYGONE_OT_audit_mesh,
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

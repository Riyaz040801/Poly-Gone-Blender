"""Non-destructive backup stack, rollback helpers, and Phase 2 optimization pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy

from ..core._mesh_utils import (
    count_bmesh_tris,
    ensure_single_user_mesh,
    temporary_object_mode,
)
from ..core.budget import BudgetConfig, BudgetResult, enforce_triangle_budget
from ..core.occlusion import OcclusionConfig, OcclusionReport, cull_occluded_bmesh
from ..core.repair import RepairConfig, RepairReport, repair_bmesh

BACKUP_COLLECTION_NAME = "_PolyGone_Backups"
BACKUP_PROP_KEY = "poly_gone_backup_name"
SOURCE_PROP_KEY = "poly_gone_source_name"


@dataclass(frozen=True, slots=True)
class OptimizePipelineConfig:
    """End-to-end configuration for healing, internal culling, and budget simplification."""

    target_tris: int = 10000
    strict_budget: bool = True
    crease_angle_rad: float = math.radians(35.0)
    coplanar_angle_rad: float = math.radians(1.5)
    heal_non_manifold: bool = True
    force_watertight: bool = False
    cull_internals: bool = True
    dissolve_coplanar: bool = True
    lock_features: bool = True
    aggressiveness: float = 7.0
    keep_backup: bool = True


@dataclass(frozen=True, slots=True)
class OptimizePipelineReport:
    """Combined diagnostic summary across repair, culling, and budget simplification."""

    object_name: str
    initial_tris: int
    final_tris: int
    repair: RepairReport | None
    occlusion: OcclusionReport | None
    budget: BudgetResult


def _get_or_create_backup_collection(scene: bpy.types.Scene) -> bpy.types.Collection:
    """Return the hidden backup collection, creating and linking it if missing."""
    collection = bpy.data.collections.get(BACKUP_COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(BACKUP_COLLECTION_NAME)
        scene.collection.children.link(collection)
    collection.hide_viewport = True
    collection.hide_render = True
    return collection


def _get_owned_backup(obj: bpy.types.Object) -> bpy.types.Object | None:
    """Return the backup object owned specifically by ``obj``, or None."""
    backup_name = obj.get(BACKUP_PROP_KEY)
    if not backup_name:
        return None
    backup_obj = bpy.data.objects.get(backup_name)
    if backup_obj is None or backup_obj.data is None:
        return None
    if backup_obj.get(SOURCE_PROP_KEY) != obj.name:
        return None
    return backup_obj


def _remove_backup_object(backup_obj: bpy.types.Object) -> None:
    backup_data = backup_obj.data
    bpy.data.objects.remove(backup_obj, do_unlink=True)
    if backup_data is not None and backup_data.users == 0:
        bpy.data.meshes.remove(backup_data)


def backup_original_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
) -> bpy.types.Object:
    """Create a hidden non-destructive backup snapshot of ``obj`` and link metadata."""
    if obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {obj.type!r}")

    if obj.mode == "EDIT":
        obj.update_from_editmode()

    old_backup = _get_owned_backup(obj)
    if old_backup is not None:
        _remove_backup_object(old_backup)

    backup_col = _get_or_create_backup_collection(context.scene)

    backup_mesh = obj.data.copy()
    backup_mesh.name = f"{obj.data.name}_PG_Backup"

    backup_obj = obj.copy()
    backup_obj.data = backup_mesh
    backup_obj.name = f"{obj.name}_PG_Backup"
    backup_obj[SOURCE_PROP_KEY] = obj.name

    backup_col.objects.link(backup_obj)
    obj[BACKUP_PROP_KEY] = backup_obj.name
    return backup_obj


def restore_original_object(
    _context: bpy.types.Context,
    obj: bpy.types.Object,
    remove_backup: bool = True,
) -> bool:
    """Restore mesh data on ``obj`` from its recorded non-destructive backup."""
    backup_name = obj.get(BACKUP_PROP_KEY)
    if not backup_name:
        return False

    backup_obj = bpy.data.objects.get(backup_name)
    if backup_obj is None or backup_obj.data is None:
        return False

    owns_backup = backup_obj.get(SOURCE_PROP_KEY) == obj.name

    with temporary_object_mode(obj):
        old_mesh = obj.data
        target_name = old_mesh.name if old_mesh else f"{obj.name}_Mesh"

        restored_mesh = backup_obj.data.copy()
        obj.data = restored_mesh

        if old_mesh is not None and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        restored_mesh.name = target_name

        if remove_backup:
            if owns_backup:
                _remove_backup_object(backup_obj)
            if BACKUP_PROP_KEY in obj:
                del obj[BACKUP_PROP_KEY]

    return True


def run_optimize_pipeline(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    config: OptimizePipelineConfig | None = None,
) -> OptimizePipelineReport:
    """Run backup -> heal -> occlusion cull -> exact budget simplification on ``obj``."""
    if obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {obj.type!r}")

    cfg = config or OptimizePipelineConfig()

    with temporary_object_mode(obj):
        if cfg.keep_backup and _get_owned_backup(obj) is None:
            backup_original_object(context, obj)

        ensure_single_user_mesh(obj)

        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            initial_tris = count_bmesh_tris(bm)

            repair_rep: RepairReport | None = None
            if cfg.heal_non_manifold:
                repair_rep = repair_bmesh(
                    bm,
                    RepairConfig(force_watertight=cfg.force_watertight),
                )

            occlusion_rep: OcclusionReport | None = None
            if cfg.cull_internals:
                occlusion_rep = cull_occluded_bmesh(bm, OcclusionConfig())

            budget_res = enforce_triangle_budget(
                bm,
                BudgetConfig(
                    target_tris=cfg.target_tris,
                    strict_budget=cfg.strict_budget,
                    crease_angle_rad=cfg.crease_angle_rad,
                    coplanar_angle_rad=cfg.coplanar_angle_rad,
                    dissolve_coplanar=cfg.dissolve_coplanar,
                    lock_features=cfg.lock_features,
                    aggressiveness=cfg.aggressiveness,
                ),
            )

            bm.to_mesh(obj.data)
            obj.data.update()

            return OptimizePipelineReport(
                object_name=obj.name,
                initial_tris=initial_tris,
                final_tris=budget_res.final_tris,
                repair=repair_rep,
                occlusion=occlusion_rep,
                budget=budget_res,
            )
        finally:
            bm.free()

"""Non-destructive backup stack, rollback helpers, and Phase 2/3 optimization pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy

from ..core._mesh_utils import (
    collect_face_islands,
    count_bmesh_tris,
    ensure_single_user_mesh,
    temporary_object_mode,
)
from ..core.budget import (
    BudgetConfig,
    BudgetResult,
    DeviationMetrics,
    compute_deviation_metrics,
    enforce_triangle_budget,
)
from ..core.classify import ClassifyConfig, MeshZoneClassification, classify_bmesh
from ..core.occlusion import OcclusionConfig, OcclusionReport, cull_occluded_bmesh
from ..core.remesh_hardsurface import HardSurfaceConfig, remesh_hardsurface_bmesh
from ..core.repair import RepairConfig, RepairReport, repair_bmesh
from ..core.symmetry import (
    SymmetryConfig,
    bisect_for_symmetry,
    has_any_axis,
    mirror_and_weld_symmetry,
)

BACKUP_COLLECTION_NAME = "_PolyGone_Backups"
BACKUP_PROP_KEY = "poly_gone_backup_name"
SOURCE_PROP_KEY = "poly_gone_source_name"
_VALID_ENGINE_MODES = frozenset({"HYBRID_AUTO", "HARD_SURFACE", "ORGANIC"})


@dataclass(frozen=True, slots=True)
class OptimizePipelineConfig:
    """End-to-end configuration for healing, internal culling, classification, and remeshing."""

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
    engine_mode: str = "HYBRID_AUTO"
    symmetry_x: bool = False
    symmetry_y: bool = False
    symmetry_z: bool = False
    quadwild_executable: str = ""
    join_quads: bool = True
    lock_circular_holes: bool = True


@dataclass(frozen=True, slots=True)
class OptimizePipelineReport:
    """Combined diagnostic summary across repair, culling, routing, and budget enforcement."""

    object_name: str
    initial_tris: int
    final_tris: int
    repair: RepairReport | None
    occlusion: OcclusionReport | None
    budget: BudgetResult
    engine_used: str = "HYBRID_AUTO"
    backend_used: str = ""
    quad_faces: int = 0
    quad_ratio: float = 0.0
    symmetry_axes: tuple[str, ...] = ()
    classification: MeshZoneClassification | None = None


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


def _run_strict_budget_cap(
    bm: bmesh.types.BMesh,
    target_tris: int,
    cfg: OptimizePipelineConfig,
) -> BudgetResult | None:
    """Enforce ``target_tris`` if ``cfg.strict_budget`` is enabled and ``bm`` still exceeds budget."""
    if not cfg.strict_budget or count_bmesh_tris(bm) <= target_tris:
        return None
    return enforce_triangle_budget(
        bm,
        BudgetConfig(
            target_tris=target_tris,
            strict_budget=True,
            crease_angle_rad=cfg.crease_angle_rad,
            coplanar_angle_rad=cfg.coplanar_angle_rad,
            dissolve_coplanar=False,
            lock_features=cfg.lock_features,
            aggressiveness=cfg.aggressiveness,
        ),
    )


def _run_hardsurface_route(
    bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    target_tris: int,
) -> tuple[str, tuple[str, ...], BudgetResult | None]:
    """Execute hard-surface remeshing with optional origin-plane symmetry and strict budget cap."""
    sym_cfg = SymmetryConfig(
        axis_x=cfg.symmetry_x,
        axis_y=cfg.symmetry_y,
        axis_z=cfg.symmetry_z,
    )
    sym_axes: tuple[str, ...] = ()
    if has_any_axis(sym_cfg):
        sym_axes = bisect_for_symmetry(bm, sym_cfg)

    sym_factor = 2 ** len(sym_axes)
    local_target = max(1, round(target_tris / sym_factor)) if sym_axes else max(1, target_tris)

    remesh_hardsurface_bmesh(
        bm,
        HardSurfaceConfig(
            target_tris=local_target,
            strict_budget=cfg.strict_budget,
            crease_angle_rad=cfg.crease_angle_rad,
            coplanar_angle_rad=cfg.coplanar_angle_rad,
            lock_circular_holes=cfg.lock_circular_holes,
            join_quads=cfg.join_quads,
            aggressiveness=cfg.aggressiveness,
        ),
    )
    if sym_axes and bm.faces:
        mirror_and_weld_symmetry(bm, sym_axes)

    post_budget = _run_strict_budget_cap(bm, target_tris, cfg)
    return ("HARD_SURFACE", sym_axes, post_budget)


def _run_organic_route(
    bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    target_tris: int,
) -> tuple[str, tuple[str, ...], BudgetResult | None]:
    """Execute organic quad-flow remeshing with optional symmetry and strict budget cap."""
    from ..core.remesh_organic import OrganicRemeshConfig, remesh_organic_bmesh

    sym_cfg = SymmetryConfig(
        axis_x=cfg.symmetry_x,
        axis_y=cfg.symmetry_y,
        axis_z=cfg.symmetry_z,
    )

    def _make_org_cfg(tris_budget: int) -> OrganicRemeshConfig:
        return OrganicRemeshConfig(
            target_tris=max(4, tris_budget),
            crease_angle_rad=cfg.crease_angle_rad,
            preserve_sharp=cfg.lock_features,
            preserve_boundary=True,
            symmetry=sym_cfg,
            shrinkwrap_project=True,
            clean_poles=True,
            quadwild_executable=cfg.quadwild_executable,
        )

    source_bm = bm.copy() if cfg.strict_budget else None
    try:
        org_rep = remesh_organic_bmesh(bm, _make_org_cfg(target_tris))
        current_tris = count_bmesh_tris(bm)

        # QuadriFlow targets approximate face counts; retry with a scaled budget when it overshoots
        # so strict budgets stay pure quad-flow instead of dropping into triangle decimation.
        if cfg.strict_budget and current_tris > target_tris and source_bm is not None:
            requested = target_tris
            for damp in (0.90, 0.78):
                if current_tris <= target_tris:
                    break
                scaled = max(4, int(requested * (target_tris / max(1, current_tris)) * damp))
                if scaled >= requested:
                    scaled = max(4, requested - max(2, requested // 5))
                requested = scaled

                retry_bm = source_bm.copy()
                try:
                    retry_rep = remesh_organic_bmesh(retry_bm, _make_org_cfg(requested))
                    retry_tris = count_bmesh_tris(retry_bm)
                    if retry_tris > 0 and retry_tris < current_tris:
                        bm.clear()
                        _append_bmesh(bm, retry_bm)
                        org_rep = retry_rep
                        current_tris = retry_tris
                finally:
                    retry_bm.free()

        post_budget = _run_strict_budget_cap(bm, target_tris, cfg)
        if post_budget is not None and cfg.join_quads and bm.faces:
            tris = [f for f in bm.faces if len(f.verts) == 3]
            if tris:
                bmesh.ops.join_triangles(
                    bm,
                    faces=tris,
                    cmp_seam=True,
                    cmp_sharp=cfg.lock_features,
                    cmp_materials=True,
                    angle_face_threshold=math.radians(40.0),
                    angle_shape_threshold=math.radians(40.0),
                )
                bm.normal_update()
        return (org_rep.backend_used, org_rep.symmetry_axes, post_budget)
    finally:
        if source_bm is not None:
            source_bm.free()


def _extract_face_subset_bmesh(
    src_bm: bmesh.types.BMesh,
    keep_face_indices: set[int],
) -> bmesh.types.BMesh:
    """Return a copy of ``src_bm`` containing only faces at indices in ``keep_face_indices``."""
    sub_bm = src_bm.copy()
    sub_bm.faces.ensure_lookup_table()
    del_faces = [f for i, f in enumerate(sub_bm.faces) if i not in keep_face_indices]
    if del_faces:
        bmesh.ops.delete(sub_bm, geom=del_faces, context="FACES")
    wire_edges = [e for e in sub_bm.edges if len(e.link_faces) == 0]
    if wire_edges:
        bmesh.ops.delete(sub_bm, geom=wire_edges, context="EDGES")
    loose_verts = [v for v in sub_bm.verts if len(v.link_edges) == 0]
    if loose_verts:
        bmesh.ops.delete(sub_bm, geom=loose_verts, context="VERTS")
    sub_bm.normal_update()
    return sub_bm


def _append_bmesh(dst_bm: bmesh.types.BMesh, src_bm: bmesh.types.BMesh) -> None:
    """Append vertices, faces, materials, and edge flags from ``src_bm`` into ``dst_bm``."""
    if not src_bm.verts or not src_bm.faces:
        return
    src_bm.verts.ensure_lookup_table()
    src_bm.verts.index_update()
    vert_map = {v.index: dst_bm.verts.new(v.co) for v in src_bm.verts}
    for face in src_bm.faces:
        try:
            nf = dst_bm.faces.new([vert_map[v.index] for v in face.verts])
            nf.smooth = face.smooth
            nf.material_index = face.material_index
        except ValueError:
            pass
    for edge in src_bm.edges:
        v0 = vert_map.get(edge.verts[0].index)
        v1 = vert_map.get(edge.verts[1].index)
        if v0 is not None and v1 is not None:
            ne = dst_bm.edges.get((v0, v1))
            if ne is not None:
                ne.smooth = edge.smooth
                ne.seam = edge.seam
    dst_bm.normal_update()


def _run_mixed_island_route(
    bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    classification: MeshZoneClassification,
    target_tris: int,
) -> tuple[str, tuple[str, ...], BudgetResult | None]:
    """Split mixed islands by zone, remesh each with its specialized engine, and stitch back."""
    islands = collect_face_islands(bm)
    hs_face_indices: set[int] = set()
    org_face_indices: set[int] = set()
    hs_tris = 0
    org_tris = 0

    for island_faces, zone in zip(islands, classification.island_zones):
        island_tris = sum(max(1, len(f.verts) - 2) for f in island_faces)
        if zone == "HARD_SURFACE":
            hs_face_indices.update(f.index for f in island_faces)
            hs_tris += island_tris
        else:
            org_face_indices.update(f.index for f in island_faces)
            org_tris += island_tris

    total_zone_tris = max(1, hs_tris + org_tris)
    if target_tris >= 24:
        prop_hs = round(target_tris * (hs_tris / total_zone_tris))
        hs_target = min(hs_tris, max(12, prop_hs), max(1, target_tris - 8))
    elif target_tris >= 2:
        hs_target = max(1, min(target_tris - 1, round(target_tris * (hs_tris / total_zone_tris))))
    else:
        hs_target = 1
    org_target = max(1, target_tris - hs_target)

    hs_bm = _extract_face_subset_bmesh(bm, hs_face_indices)
    org_bm = _extract_face_subset_bmesh(bm, org_face_indices)
    hs_fallback = hs_bm.copy()
    org_fallback = org_bm.copy()
    try:
        hs_backend, hs_axes, _ = _run_hardsurface_route(hs_bm, cfg, hs_target)
        org_backend, org_axes, _ = _run_organic_route(org_bm, cfg, org_target)

        bm.clear()
        _append_bmesh(bm, hs_bm if hs_bm.faces else hs_fallback)
        _append_bmesh(bm, org_bm if org_bm.faces else org_fallback)

        post_budget = _run_strict_budget_cap(bm, target_tris, cfg)
        sym_axes = tuple(ax for ax in ("X", "Y", "Z") if ax in set(hs_axes) | set(org_axes))
        return (f"{hs_backend}+{org_backend}", sym_axes, post_budget)
    finally:
        hs_bm.free()
        org_bm.free()
        hs_fallback.free()
        org_fallback.free()


def run_optimize_pipeline(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    config: OptimizePipelineConfig | None = None,
) -> OptimizePipelineReport:
    """Run backup -> heal -> occlusion cull -> classify/route remeshing -> budget verification."""
    if obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {obj.type!r}")

    cfg = config or OptimizePipelineConfig()
    mode = cfg.engine_mode.upper()
    if mode not in _VALID_ENGINE_MODES:
        raise ValueError(f"Unsupported engine_mode {cfg.engine_mode!r}; expected one of {sorted(_VALID_ENGINE_MODES)}")
    safe_target = max(1, cfg.target_tris)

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

            pre_remesh_tris = count_bmesh_tris(bm)
            if pre_remesh_tris == 0 or not bm.faces:
                bm.to_mesh(obj.data)
                obj.data.update()
                return OptimizePipelineReport(
                    object_name=obj.name,
                    initial_tris=initial_tris,
                    final_tris=0,
                    repair=repair_rep,
                    occlusion=occlusion_rep,
                    budget=BudgetResult(
                        initial_tris=0,
                        final_tris=0,
                        target_tris=safe_target,
                        budget_met=True,
                        passes_run=0,
                        features_relaxed=False,
                        deviation=DeviationMetrics(0.0, 0.0, 0.0),
                    ),
                    engine_used=mode,
                    backend_used="NONE",
                    quad_faces=0,
                    quad_ratio=0.0,
                    symmetry_axes=(),
                    classification=None,
                )

            pre_remesh_bm = bm.copy()
            try:
                classification: MeshZoneClassification | None = None
                engine_used = mode
                backend_used = ""
                sym_axes: tuple[str, ...] = ()
                post_budget: BudgetResult | None = None

                if mode == "HARD_SURFACE":
                    backend_used, sym_axes, post_budget = _run_hardsurface_route(bm, cfg, safe_target)
                elif mode == "ORGANIC":
                    backend_used, sym_axes, post_budget = _run_organic_route(bm, cfg, safe_target)
                else:
                    classification = classify_bmesh(
                        bm,
                        ClassifyConfig(crease_angle_rad=cfg.crease_angle_rad),
                    )
                    if classification.recommended_mode == "HARD_SURFACE":
                        engine_used = "HARD_SURFACE"
                        backend_used, sym_axes, post_budget = _run_hardsurface_route(bm, cfg, safe_target)
                    elif classification.recommended_mode == "ORGANIC":
                        engine_used = "ORGANIC"
                        backend_used, sym_axes, post_budget = _run_organic_route(bm, cfg, safe_target)
                    else:
                        has_hs_islands = any(z == "HARD_SURFACE" for z in classification.island_zones)
                        has_org_islands = any(z == "ORGANIC" for z in classification.island_zones)
                        if has_hs_islands and has_org_islands:
                            engine_used = "HYBRID_AUTO"
                            backend_used, sym_axes, post_budget = _run_mixed_island_route(
                                bm, cfg, classification, safe_target
                            )
                        elif classification.hard_surface_ratio >= 0.5:
                            engine_used = "HARD_SURFACE"
                            backend_used, sym_axes, post_budget = _run_hardsurface_route(bm, cfg, safe_target)
                        else:
                            engine_used = "ORGANIC"
                            backend_used, sym_axes, post_budget = _run_organic_route(bm, cfg, safe_target)

                final_tris = count_bmesh_tris(bm)
                face_count = len(bm.faces)
                quad_faces = sum(1 for f in bm.faces if len(f.verts) == 4)
                quad_ratio = (quad_faces / face_count) if face_count > 0 else 0.0
                deviation = compute_deviation_metrics(pre_remesh_bm, bm)
                passes_run = 1 + (post_budget.passes_run if post_budget is not None else 0)
                features_relaxed = post_budget.features_relaxed if post_budget is not None else False

                budget_res = BudgetResult(
                    initial_tris=pre_remesh_tris,
                    final_tris=final_tris,
                    target_tris=safe_target,
                    budget_met=(final_tris <= safe_target),
                    passes_run=passes_run,
                    features_relaxed=features_relaxed,
                    deviation=deviation,
                )
            finally:
                pre_remesh_bm.free()

            bm.to_mesh(obj.data)
            obj.data.update()

            return OptimizePipelineReport(
                object_name=obj.name,
                initial_tris=initial_tris,
                final_tris=final_tris,
                repair=repair_rep,
                occlusion=occlusion_rep,
                budget=budget_res,
                engine_used=engine_used,
                backend_used=backend_used,
                quad_faces=quad_faces,
                quad_ratio=quad_ratio,
                symmetry_axes=sym_axes,
                classification=classification,
            )
        finally:
            bm.free()

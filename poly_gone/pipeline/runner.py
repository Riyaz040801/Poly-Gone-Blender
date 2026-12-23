"""Non-destructive backup stack, modal coarse-to-fine runner, and optimization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import inspect
import json
import math
import time
from typing import Any, Callable

import bmesh
import bpy
from mathutils.kdtree import KDTree
import numpy as np

from ..core._deps import import_optional
from ..core._mesh_utils import (
    bmesh_bbox_diag,
    collect_face_islands,
    count_bmesh_tris,
    ensure_single_user_mesh,
    island_flat_area_ratio,
    face_area_epsilon,
    temporary_object_mode,
    weld_distance_epsilon,
)
from ..core.attr_transfer import (
    SourceAttributeData,
    extract_mesh_transfer_source,
    transfer_attributes_bvh_from_bmesh,
)
from ..core.budget import (
    BudgetConfig,
    BudgetResult,
    DeviationMetrics,
    enforce_triangle_budget,
)
from ..core.carry_over import plan_carry_over, write_mesh_with_carry_over
from ..core.classify import ClassifyConfig, MeshZoneClassification, classify_bmesh
from ..core.loop_reduce import merge_flat_sides, rate_faces, recover_quads, reduce_loops
from ..core.occlusion import OcclusionConfig, OcclusionReport, cull_occluded_bmesh
from ..core.remesh_hardsurface import HardSurfaceConfig, remesh_hardsurface_bmesh
from ..core.repair import RepairConfig, RepairReport, repair_bmesh
from ..core.result_gate import DEFAULT_MAX_ERROR_PCT, ResultVerdict, evaluate_result, match_face_sides
from ..core.simplify import decimate_collapse_bmesh
from ..core.symmetry import (
    SymmetryConfig,
    bisect_for_symmetry,
    has_any_axis,
    mirror_and_weld_symmetry,
)
from ..core.topology_metrics import (
    compute_output_face_cap,
    evaluate_topology_gate,
    measure_bmesh_topology,
)
from ..ui.progress import SubprocessQEMJob, run_qem_sync_fallback
from .feature_quad_backend import (
    QuadLoomConfig,
    QuadLoomResult,
    SubprocessQuadLoomJob,
    _extract_edge_pairs_for_quadloom,
    apply_quadloom_result_to_mesh,
    is_quadloom_available,
)
from .solver_backends import (
    OrganicSolverConfig,
    _try_quadriflow_backend,
    _try_quadwild_backend,
    run_planar_dissolve_bmesh,
)

BACKUP_COLLECTION_NAME = "_PolyGone_Backups"
BACKUP_PROP_KEY = "poly_gone_backup_name"
SOURCE_PROP_KEY = "poly_gone_source_name"
SPLIT_COLLECTION_PROP_KEY = "poly_gone_split_collection"
SPLIT_SOURCE_PROP_KEY = "poly_gone_split_source"
SPLIT_SOURCE_COLLECTIONS_KEY = "poly_gone_split_source_collections"
ENGINE_OVERRIDE_PROP_KEY = "poly_gone_engine_override"
OPEN_CUT_PROP_KEY = "poly_gone_has_open_cut"
OFF_ORIGIN_PROP_KEY = "poly_gone_off_origin_part"
_VALID_ENGINE_MODES = frozenset({"HYBRID_AUTO", "HARD_SURFACE", "ORGANIC"})
_VALID_TOPOLOGY_GOALS = frozenset({"LEGACY", "CLEAN_QUADS", "KEEP_FLAT", "ULTRA_LOW"})
_QUALITY_LEVEL_RATIOS: dict[str, float] = {
    "LOW": 0.10,
    "MEDIUM": 0.25,
    "HIGH": 0.50,
}
_VALID_QUALITY_LEVELS = frozenset(_QUALITY_LEVEL_RATIOS.keys())
_MAX_KDTREE_REF_TRIS = 250_000
# QuadLoom refuses larger inputs. More input would not help: it lays out new faces anyway.
_MAX_QUADLOOM_INPUT_TRIS = 120_000
# Loop removal needs a readable layout, and a result close to what was asked.
_MIN_LOOP_FACE_QUALITY = 0.8
_MAX_LOOP_TARGET_FACTOR = 3.0
# Clean Flat Faces keeps holes and bevels of machine parts as round as they were.
# The limit is only raised when the result would stay far too heavy.
_FLAT_GOAL_HARD_COST = 2e-4
_MAX_LOOP_COST = 0.012
_SMALL_LOOP_TRIS = 1500
_MAX_LOOP_TRIS = 600_000
# Easy to Edit keeps a boxy part's own sides when that gives mostly quads and few enough faces.
_MIN_PANEL_QUAD_RATIO = 0.7
_MAX_PANEL_TARGET_FACTOR = 1.5
# Every face of a rounded model this light is a shape of its own. QuadLoom only makes it heavier.
_MIN_ROUND_INPUT_TRIS = 2_000
_MAX_QUAD_CORNER_RAD = math.radians(160.0)
_MAX_QUADLOOM_RETRIES = 2
_MAX_RETRY_SOLVE_SEC = 30.0


def resolve_quality_target_tris(source_tris: int, quality_level: str) -> int:
    """Map Easy-Mode ``quality_level`` (``LOW`` | ``MEDIUM`` | ``HIGH``) to target tris."""
    key = str(quality_level or "MEDIUM").upper()
    ratio = _QUALITY_LEVEL_RATIOS.get(key)
    if ratio is None:
        raise ValueError(
            f"Unsupported quality_level {quality_level!r}; expected one of {sorted(_VALID_QUALITY_LEVELS)}"
        )
    return max(12, int(round(max(0, int(source_tris)) * ratio)))


@dataclass(frozen=True, slots=True)
class OptimizePipelineConfig:
    """End-to-end configuration for healing, internal culling, classification, and remeshing."""

    target_tris: int = 10000
    strict_budget: bool = False
    crease_angle_rad: float = math.radians(35.0)
    coplanar_angle_rad: float = math.radians(1.5)
    heal_non_manifold: bool = True
    force_watertight: bool = False
    cull_internals: bool = True
    dissolve_coplanar: bool = True
    lock_features: bool = True
    aggressiveness: float = 3.0
    keep_backup: bool = True
    engine_mode: str = "HYBRID_AUTO"
    symmetry_x: bool = False
    symmetry_y: bool = False
    symmetry_z: bool = False
    quadwild_executable: str = ""
    join_quads: bool = True
    lock_circular_holes: bool = True
    max_deviation_pct: float = 1.5
    cull_interior_faces: bool = False
    coarse_to_fine_enabled: bool = True
    coarse_threshold_tris: int = 200_000
    coarse_stage1_target: int = 400_000
    coarse_stage2_target: int = 160_000
    overlay_proxy_max_tris: int = 250_000
    topology_goal: str = "LEGACY"
    quality_level: str = "MEDIUM"
    source_tris: int = 0  # Set by the session: no result may have more triangles than this.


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
    proxy_ref_tris: int = 0
    coarse_funnel_used: bool = False
    warnings: tuple[str, ...] = ()
    topology_goal: str = "LEGACY"
    val4_ratio: float | None = None
    pole_6p: int = 0
    pole_6p_ratio: float = 0.0
    sliver_ratio: float = 0.0
    folded_quad_count: int = 0
    ngon_count: int = 0
    kept_original: bool = False
    keep_reason: str = ""
    raised_from_tris: int = 0


def _get_obj_prop(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read a Blender ID-property or dict-like attribute from ``obj``."""
    get_fn = getattr(obj, "get", None)
    if callable(get_fn):
        try:
            return get_fn(key, default)
        except TypeError:
            try:
                val = get_fn(key)
                return default if val is None else val
            except Exception:
                return default
    return default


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
    backup_name = _get_obj_prop(obj, BACKUP_PROP_KEY)
    if not backup_name:
        return None
    backup_obj = bpy.data.objects.get(backup_name)
    if backup_obj is None or backup_obj.data is None:
        return None
    if _get_obj_prop(backup_obj, SOURCE_PROP_KEY) != obj.name:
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


def _collect_descendant_collections(root: bpy.types.Collection) -> list[bpy.types.Collection]:
    """Return all descendant collections of ``root`` in breadth-first order."""
    out: list[bpy.types.Collection] = []
    queue = list(root.children)
    seen: set[str] = set()
    while queue:
        col = queue.pop(0)
        if col.name in seen:
            continue
        seen.add(col.name)
        out.append(col)
        queue.extend(col.children)
    return out


def _cleanup_split_parts_collection(split_col: bpy.types.Collection, source_name: str) -> None:
    """Remove part objects owned by ``source_name`` and prune empty split collections."""
    owned_objs = [
        o
        for o in list(split_col.all_objects)
        if _get_obj_prop(o, SPLIT_SOURCE_PROP_KEY) == source_name
    ]
    child_cols = _collect_descendant_collections(split_col)

    for part_obj in owned_objs:
        part_backup = _get_owned_backup(part_obj)
        if part_backup is not None:
            _remove_backup_object(part_backup)
        part_data = part_obj.data
        bpy.data.objects.remove(part_obj, do_unlink=True)
        if part_data is not None and part_data.users == 0:
            bpy.data.meshes.remove(part_data)

    for sub in reversed(child_cols):
        if len(sub.objects) == 0 and len(sub.children) == 0:
            for parent_col in list(bpy.data.collections):
                if sub.name in parent_col.children:
                    parent_col.children.unlink(sub)
            bpy.data.collections.remove(sub)

    if len(split_col.objects) == 0 and len(split_col.children) == 0:
        for parent_col in list(bpy.data.collections):
            if split_col.name in parent_col.children:
                parent_col.children.unlink(split_col)
        for scene in bpy.data.scenes:
            if split_col.name in scene.collection.children:
                scene.collection.children.unlink(split_col)
        bpy.data.collections.remove(split_col)


def _relink_restored_split_object(
    context: bpy.types.Context,
    target_obj: bpy.types.Object,
    orig_col_names: list[str],
) -> None:
    """Relink ``target_obj`` into its original scene collections and restore visibility."""
    linked_any = False
    for col_name in orig_col_names:
        col = bpy.data.collections.get(col_name)
        if col is not None and col.name != BACKUP_COLLECTION_NAME:
            if target_obj.name not in col.objects:
                col.objects.link(target_obj)
            linked_any = True

    if not linked_any:
        has_scene_col = any(
            col.name != BACKUP_COLLECTION_NAME
            for col in getattr(target_obj, "users_collection", ())
        )
        if not has_scene_col and getattr(context, "scene", None) is not None:
            if target_obj.name not in context.scene.collection.objects:
                context.scene.collection.objects.link(target_obj)

    target_obj.hide_viewport = False
    target_obj.hide_render = False
    target_obj.use_fake_user = False

    view_layer = getattr(context, "view_layer", None)
    if view_layer is not None and target_obj.name in view_layer.objects:
        view_layer.objects.active = target_obj


def restore_original_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    remove_backup: bool = True,
) -> bool:
    """Restore mesh data (and pre-split scene links if separated) from backup."""
    if obj is None:
        return False

    target_obj = obj
    # If invoked on a separated part without its own backup, resolve its split source object.
    if (
        _get_obj_prop(target_obj, BACKUP_PROP_KEY) is None
        and _get_obj_prop(target_obj, SPLIT_COLLECTION_PROP_KEY) is None
    ):
        split_src_name = _get_obj_prop(target_obj, SPLIT_SOURCE_PROP_KEY)
        if isinstance(split_src_name, str) and split_src_name:
            src_obj = bpy.data.objects.get(split_src_name)
            if src_obj is not None and (
                _get_obj_prop(src_obj, SPLIT_COLLECTION_PROP_KEY) is not None
                or _get_obj_prop(src_obj, BACKUP_PROP_KEY) is not None
            ):
                target_obj = src_obj

    backup_name = _get_obj_prop(target_obj, BACKUP_PROP_KEY)
    split_col_name = _get_obj_prop(target_obj, SPLIT_COLLECTION_PROP_KEY)
    backup_obj = bpy.data.objects.get(backup_name) if backup_name else None
    has_valid_backup = backup_obj is not None and backup_obj.data is not None

    if not has_valid_backup and not split_col_name:
        return False

    if has_valid_backup:
        owns_backup = _get_obj_prop(backup_obj, SOURCE_PROP_KEY) == target_obj.name
        if not owns_backup and not split_col_name:
            return False
        if owns_backup:
            with temporary_object_mode(target_obj):
                old_mesh = target_obj.data
                target_name = old_mesh.name if old_mesh else f"{target_obj.name}_Mesh"

                restored_mesh = backup_obj.data.copy()
                target_obj.data = restored_mesh

                if old_mesh is not None and old_mesh.users == 0:
                    bpy.data.meshes.remove(old_mesh)
                restored_mesh.name = target_name

                if remove_backup:
                    _remove_backup_object(backup_obj)
                    if BACKUP_PROP_KEY in target_obj:
                        del target_obj[BACKUP_PROP_KEY]

    if isinstance(split_col_name, str) and split_col_name:
        orig_col_names: list[str] = []
        split_col = bpy.data.collections.get(split_col_name)
        if split_col is not None:
            raw_cols = _get_obj_prop(split_col, SPLIT_SOURCE_COLLECTIONS_KEY)
            if isinstance(raw_cols, str) and raw_cols:
                try:
                    parsed = json.loads(raw_cols)
                    if isinstance(parsed, list):
                        orig_col_names = [str(c) for c in parsed if isinstance(c, str)]
                except (json.JSONDecodeError, TypeError):
                    orig_col_names = []
            _cleanup_split_parts_collection(split_col, target_obj.name)

        _relink_restored_split_object(context, target_obj, orig_col_names)
        if SPLIT_COLLECTION_PROP_KEY in target_obj:
            del target_obj[SPLIT_COLLECTION_PROP_KEY]

    return True


def _read_poly_sizes(mesh: bpy.types.Mesh) -> np.ndarray:
    sizes = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    return sizes


def _count_mesh_tris(mesh: bpy.types.Mesh) -> int:
    """Count triangulated triangles on ``mesh`` without constructing a BMesh."""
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
            max_deviation_pct=cfg.max_deviation_pct,
        ),
    )


def _run_hardsurface_route(
    bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    target_tris: int,
    open_cut: bool = False,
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
            dissolve_coplanar=cfg.dissolve_coplanar,
            skip_open_cut_dissolve=open_cut,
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
    org_max_dev = max(cfg.max_deviation_pct, 2.5) if cfg.max_deviation_pct > 0.0 else 0.0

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
            force_watertight=cfg.force_watertight,
            max_deviation_pct=org_max_dev,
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
                    angle_face_threshold=min(cfg.crease_angle_rad, math.radians(5.0)),
                    angle_shape_threshold=math.radians(90.0),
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
    """Append vertices, faces, materials, UVs, and edge flags from ``src_bm`` into ``dst_bm``."""
    if not src_bm.verts or not src_bm.faces:
        return
    src_bm.verts.ensure_lookup_table()
    src_bm.verts.index_update()
    uv_pairs = []
    for src_layer in src_bm.loops.layers.uv:
        dst_layer = dst_bm.loops.layers.uv.get(src_layer.name)
        if dst_layer is None:
            if len(dst_bm.loops.layers.uv) >= 8:
                continue
            dst_layer = dst_bm.loops.layers.uv.new(src_layer.name)
        uv_pairs.append((src_layer, dst_layer))
    vert_map = {v.index: dst_bm.verts.new(v.co) for v in src_bm.verts}
    for face in src_bm.faces:
        try:
            nf = dst_bm.faces.new([vert_map[v.index] for v in face.verts])
            nf.smooth = face.smooth
            nf.material_index = face.material_index
            for src_uv, dst_uv in uv_pairs:
                for s_loop, d_loop in zip(face.loops, nf.loops):
                    d_loop[dst_uv].uv = s_loop[src_uv].uv.copy()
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
    open_cut: bool = False,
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
        hs_backend, hs_axes, _ = _run_hardsurface_route(hs_bm, cfg, hs_target, open_cut=open_cut)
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


def _mark_sharp_edges_on_mesh_numpy(
    mesh: bpy.types.Mesh,
    crease_angle_rad: float,
    coplanar_angle_rad: float,
) -> float:
    """Compute mesh bbox diag and mark dihedral edges >= ``crease_angle_rad`` on ``sharp_edge``."""
    n_v = len(mesh.vertices)
    n_p = len(mesh.polygons)
    n_e = len(mesh.edges)
    n_l = len(mesh.loops)
    if n_v == 0:
        return 0.0

    coords = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape((-1, 3))
    finite = np.isfinite(coords).all(axis=1)
    if not np.any(finite):
        return 0.0
    f_co = coords[finite] if not np.all(finite) else coords
    diag = float(np.linalg.norm(f_co.max(axis=0).astype(np.float64) - f_co.min(axis=0).astype(np.float64)))

    if n_p == 0 or n_e == 0 or n_l == 0:
        return diag

    mesh.calc_loop_triangles()
    n_lt = len(mesh.loop_triangles)
    if n_lt == 0:
        return diag

    lt_verts = np.empty(n_lt * 3, dtype=np.int32)
    lt_poly = np.empty(n_lt, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", lt_verts)
    mesh.loop_triangles.foreach_get("polygon_index", lt_poly)
    lt_verts = lt_verts.reshape((-1, 3))

    v0 = coords[lt_verts[:, 0]].astype(np.float64, copy=False)
    v1 = coords[lt_verts[:, 1]].astype(np.float64, copy=False)
    v2 = coords[lt_verts[:, 2]].astype(np.float64, copy=False)
    cross = np.cross(v1 - v0, v2 - v0)
    poly_normals = np.zeros((n_p, 3), dtype=np.float64)
    poly_normals[:, 0] = np.bincount(lt_poly, weights=cross[:, 0], minlength=n_p)
    poly_normals[:, 1] = np.bincount(lt_poly, weights=cross[:, 1], minlength=n_p)
    poly_normals[:, 2] = np.bincount(lt_poly, weights=cross[:, 2], minlength=n_p)
    n_lens = np.linalg.norm(poly_normals, axis=1)
    valid_n = n_lens > 1e-18
    poly_normals[valid_n] /= n_lens[valid_n, None]

    loop_edges = np.empty(n_l, dtype=np.int32)
    mesh.loops.foreach_get("edge_index", loop_edges)
    loop_totals = np.empty(n_p, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", loop_totals)
    loop_poly = np.repeat(np.arange(n_p, dtype=np.int32), loop_totals)

    edge_deg = np.bincount(loop_edges, minlength=n_e)
    two_mask = edge_deg[loop_edges] == 2
    if not np.any(two_mask):
        return diag

    e2 = loop_edges[two_mask]
    p2 = loop_poly[two_mask]
    order = np.argsort(e2)
    e2_s = e2[order]
    p2_s = p2[order]
    edges_2 = e2_s[0::2]
    pa = p2_s[0::2]
    pb = p2_s[1::2]

    dots = np.clip(np.einsum("ij,ij->i", poly_normals[pa], poly_normals[pb]), -1.0, 1.0)
    valid_pair = valid_n[pa] & valid_n[pb]
    cos_crease = math.cos(max(0.0, min(math.pi, crease_angle_rad)))
    cos_coplanar = math.cos(max(0.0, min(math.pi, coplanar_angle_rad)))

    sharp_attr = mesh.attributes.get("sharp_edge")
    if sharp_attr is not None and sharp_attr.domain == "EDGE" and sharp_attr.data_type == "BOOLEAN":
        sharp_flags = np.empty(n_e, dtype=bool)
        sharp_attr.data.foreach_get("value", sharp_flags)
    else:
        sharp_flags = np.zeros(n_e, dtype=bool)
        if sharp_attr is None:
            sharp_attr = mesh.attributes.new(name="sharp_edge", type="BOOLEAN", domain="EDGE")

    new_sharp = valid_pair & (dots <= cos_crease)
    existing_kept = sharp_flags[edges_2] & (~valid_pair | (dots < cos_coplanar))
    sharp_flags[edges_2] = new_sharp | existing_kept
    sharp_attr.data.foreach_set("value", sharp_flags)
    return diag


def _apply_decimate_modifier_to_object(
    context: bpy.types.Context,
    tmp_obj: bpy.types.Object,
    target_tris: int,
    lock_features: bool,
    strict_cap: bool = False,
) -> int:
    """Run C++ DECIMATE(COLLAPSE) on ``tmp_obj`` in place; return resulting triangle count."""
    safe_target = max(4, int(target_tris))
    cur_tris = _count_mesh_tris(tmp_obj.data)
    if cur_tris <= safe_target:
        return cur_tris

    delimit = {"SEAM", "MATERIAL"}
    if lock_features:
        delimit.add("SHARP")

    for _ in range(3):
        cur_tris = _count_mesh_tris(tmp_obj.data)
        if cur_tris <= safe_target:
            break
        mod = tmp_obj.modifiers.new(name="PG_CoarseDecimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(1e-4, min(1.0, float(safe_target) / float(cur_tris)))
        if hasattr(mod, "use_collapse_triangulate"):
            mod.use_collapse_triangulate = True
        mod.delimit = delimit

        depsgraph = context.evaluated_depsgraph_get()
        depsgraph.update()
        eval_obj = tmp_obj.evaluated_get(depsgraph)
        new_mesh = bpy.data.meshes.new_from_object(
            eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph
        )
        if mod.name in tmp_obj.modifiers:
            tmp_obj.modifiers.remove(mod)

        if len(new_mesh.polygons) > 0:
            old_mesh = tmp_obj.data
            tmp_obj.data = new_mesh
            if old_mesh is not None and old_mesh.users == 0:
                bpy.data.meshes.remove(old_mesh)
        else:
            bpy.data.meshes.remove(new_mesh)
            break

        next_tris = _count_mesh_tris(tmp_obj.data)
        if next_tris >= cur_tris:
            break
        if next_tris <= safe_target:
            break
        if not strict_cap and next_tris <= int(safe_target * 1.15):
            break

    return _count_mesh_tris(tmp_obj.data)


def _scale_mesh_coords(mesh: bpy.types.Mesh, scale: float) -> None:
    """Scale all vertex coordinates of ``mesh`` in place via foreach_get/foreach_set."""
    n_v = len(mesh.vertices)
    if n_v == 0 or scale == 1.0:
        return
    co = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co *= np.float32(scale)
    mesh.vertices.foreach_set("co", co)
    mesh.update()


def _scale_bmesh_coords(bm: bmesh.types.BMesh, scale: float) -> None:
    """Scale all vertex coordinates of ``bm`` in place."""
    if scale == 1.0 or not bm.verts:
        return
    for v in bm.verts:
        v.co *= scale
    bm.normal_update()


def _extract_organic_arrays(
    mesh: bpy.types.Mesh,
    max_kd_tris: int = _MAX_KDTREE_REF_TRIS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Extract points, loop_triangles, tri materials, edge sharp/seam flags, and KDTree refs."""
    mesh.calc_loop_triangles()
    n_v = len(mesh.vertices)
    n_lt = len(mesh.loop_triangles)
    n_p = len(mesh.polygons)
    n_e = len(mesh.edges)

    pts = np.empty(n_v * 3, dtype=np.float64)
    if n_v > 0:
        mesh.vertices.foreach_get("co", pts)
    pts = pts.reshape((-1, 3))

    tris = np.empty(n_lt * 3, dtype=np.int32)
    lt_poly = np.empty(n_lt, dtype=np.int32)
    if n_lt > 0:
        mesh.loop_triangles.foreach_get("vertices", tris)
        mesh.loop_triangles.foreach_get("polygon_index", lt_poly)
    tris = tris.reshape((-1, 3))

    p_mat = np.empty(n_p, dtype=np.int32)
    if n_p > 0:
        mesh.polygons.foreach_get("material_index", p_mat)
    tri_mats = p_mat[lt_poly] if (n_lt > 0 and n_p > 0) else np.zeros(n_lt, dtype=np.int32)

    e_verts = np.empty(n_e * 2, dtype=np.int32)
    e_seam = np.zeros(n_e, dtype=bool)
    e_sharp = np.zeros(n_e, dtype=bool)
    if n_e > 0:
        mesh.edges.foreach_get("vertices", e_verts)
        mesh.edges.foreach_get("use_seam", e_seam)
        sharp_attr = mesh.attributes.get("sharp_edge")
        if sharp_attr is not None and sharp_attr.domain == "EDGE" and sharp_attr.data_type == "BOOLEAN":
            sharp_attr.data.foreach_get("value", e_sharp)
    e_verts = e_verts.reshape((-1, 2))

    # Build compact KDTree reference centroids only when multiple materials exist.
    unique_mats = np.unique(tri_mats) if n_lt > 0 else np.empty(0, dtype=np.int32)
    if unique_mats.size > 1:
        if n_lt > max_kd_tris:
            sample_idx = np.linspace(0, n_lt - 1, max_kd_tris, dtype=np.int64)
            s_tris = tris[sample_idx]
            kd_mats = tri_mats[sample_idx]
        else:
            s_tris = tris
            kd_mats = tri_mats
        kd_centroids = (pts[s_tris[:, 0]] + pts[s_tris[:, 1]] + pts[s_tris[:, 2]]) / 3.0
    else:
        kd_centroids = None
        kd_mats = None

    return (pts, tris, tri_mats, e_verts, e_seam | e_sharp, kd_centroids, kd_mats)


def _split_crease_edges_numpy(
    pts: np.ndarray,
    tris: np.ndarray,
    tri_mats: np.ndarray,
    e_verts: np.ndarray,
    e_flagged: np.ndarray,
    crease_angle_rad: float,
    lock_features: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Duplicate vertices across sharp/seam/material chains in NumPy so QEM preserves borders."""
    n_t = int(tris.shape[0])
    n_v = int(pts.shape[0])
    if n_t == 0 or n_v == 0:
        return (pts, tris, False)

    stride = max(1, n_v + 1)

    def _ekey(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        a = np.minimum(u, v).astype(np.int64, copy=False)
        b = np.maximum(u, v).astype(np.int64, copy=False)
        return a * stride + b

    # Build half-edges (3 per triangle) with corner indices.
    he_u = tris.ravel()
    he_v = tris[:, (1, 2, 0)].ravel()
    he_tri = np.repeat(np.arange(n_t, dtype=np.int32), 3)
    he_cu = np.arange(n_t * 3, dtype=np.int32)
    he_cv = (he_tri * 3) + np.tile(np.array([1, 2, 0], dtype=np.int32), n_t)
    he_dir = he_u < he_v
    he_keys = _ekey(he_u, he_v)

    order = np.argsort(he_keys, kind="mergesort")
    s_keys = he_keys[order]
    s_tri = he_tri[order]
    s_dir = he_dir[order]
    s_cu = he_cu[order]
    s_cv = he_cv[order]

    diff_prev = np.empty(s_keys.shape[0], dtype=bool)
    diff_prev[0] = True
    diff_prev[1:] = s_keys[1:] != s_keys[:-1]
    run_starts = np.flatnonzero(diff_prev)
    run_ends = np.empty_like(run_starts)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = s_keys.shape[0]
    two_mask = (run_ends - run_starts) == 2

    i0 = run_starts[two_mask]
    i1 = i0 + 1
    manifold = s_dir[i0] != s_dir[i1]
    i0 = i0[manifold]
    i1 = i1[manifold]
    if i0.size == 0:
        return (pts, tris, False)

    t0 = s_tri[i0]
    t1 = s_tri[i1]
    ek = s_keys[i0]

    is_split = tri_mats[t0] != tri_mats[t1]
    if lock_features:
        v0 = pts[tris[:, 0]]
        v1 = pts[tris[:, 1]]
        v2 = pts[tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        nlen = np.linalg.norm(cross, axis=1)
        valid_n = nlen > 1e-18
        normals = np.zeros_like(cross)
        normals[valid_n] = cross[valid_n] / nlen[valid_n, None]
        dots = np.clip(np.einsum("ij,ij->i", normals[t0], normals[t1]), -1.0, 1.0)
        cos_crease = math.cos(max(0.0, min(math.pi, crease_angle_rad)))
        is_split = is_split | (valid_n[t0] & valid_n[t1] & (dots <= cos_crease))

    if e_verts.shape[0] > 0 and np.any(e_flagged):
        flagged_keys = np.sort(_ekey(e_verts[e_flagged, 0], e_verts[e_flagged, 1]))
        if flagged_keys.size > 0:
            pos = np.searchsorted(flagged_keys, ek)
            pos_c = np.minimum(pos, flagged_keys.size - 1)
            is_split = is_split | (flagged_keys[pos_c] == ek)

    if not np.any(is_split):
        return (pts, tris, False)

    # Only vertices NOT touching any split edge stay unified; split-touching corners union across non-split edges.
    non_split = ~is_split
    c_u0 = s_cu[i0[non_split]]
    c_v0 = s_cv[i0[non_split]]
    # s_dir[i0] != s_dir[i1], so u0 matches v1 and v0 matches u1.
    c_u1 = s_cv[i1[non_split]]
    c_v1 = s_cu[i1[non_split]]

    pair_a = np.concatenate((c_u0, c_v0))
    pair_b = np.concatenate((c_u1, c_v1))

    # Also union all corners belonging to vertices that do NOT touch any split edge.
    split_verts = np.zeros(n_v, dtype=bool)
    split_u = he_u[order[i0[is_split]]]
    split_v = he_v[order[i0[is_split]]]
    split_verts[split_u] = True
    split_verts[split_v] = True

    flat_verts = tris.ravel()
    unsplit_mask = ~split_verts[flat_verts]
    if np.any(unsplit_mask):
        u_corners = np.flatnonzero(unsplit_mask).astype(np.int32, copy=False)
        u_verts = flat_verts[u_corners]
        vo = np.argsort(u_verts, kind="mergesort")
        uv_s = u_verts[vo]
        uc_s = u_corners[vo]
        same_v = uv_s[:-1] == uv_s[1:]
        if np.any(same_v):
            pair_a = np.concatenate((pair_a, uc_s[:-1][same_v]))
            pair_b = np.concatenate((pair_b, uc_s[1:][same_v]))

    parent = np.arange(n_t * 3, dtype=np.int32)
    u = pair_a
    v = pair_b
    while u.size > 0:
        pu = parent[u]
        pv = parent[v]
        diff = pu != pv
        if not np.any(diff):
            break
        pu_d = pu[diff]
        pv_d = pv[diff]
        hi = np.maximum(pu_d, pv_d)
        lo = np.minimum(pu_d, pv_d)
        np.minimum.at(parent, hi, lo)
        parent = parent[parent]
        parent = parent[parent]
        u = u[diff]
        v = v[diff]

    while True:
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt

    uniq_roots, inv = np.unique(parent, return_inverse=True)
    new_pts = pts[flat_verts[uniq_roots]]
    new_tris = inv.astype(np.int32, copy=False).reshape((-1, 3))
    return (new_pts, new_tris, True)


def _build_bmesh_from_arrays(
    pts: np.ndarray,
    tris: np.ndarray,
    weld_split_borders: bool = False,
    crease_angle_rad: float = math.radians(35.0),
    kd_centroids: np.ndarray | None = None,
    kd_mats: np.ndarray | None = None,
    default_mat_index: int = 0,
) -> bmesh.types.BMesh:
    """Reconstruct a clean ``BMesh`` from ``(pts, tris)`` with optional KDTree material transfer."""
    bm = bmesh.new()
    if len(pts) == 0 or len(tris) == 0:
        return bm

    verts = [bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in pts]
    n_v = len(verts)
    for tri in tris:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        if 0 <= i0 < n_v and 0 <= i1 < n_v and 0 <= i2 < n_v:
            try:
                bm.faces.new((verts[i0], verts[i1], verts[i2]))
            except ValueError:
                pass

    if not bm.faces:
        return bm

    diag = bmesh_bbox_diag(bm)
    weld_dist = weld_distance_epsilon(diag)
    area_eps = face_area_epsilon(diag)

    if weld_split_borders and bm.verts:
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        bnd_verts = [v for v in bm.verts if v.is_boundary]
        if bnd_verts:
            bmesh.ops.remove_doubles(bm, verts=bnd_verts, dist=weld_dist)

    degen = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
    if degen:
        bmesh.ops.delete(bm, geom=degen, context="FACES")
    loose = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    if bm.faces:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.normal_update()

        if kd_centroids is not None and kd_mats is not None and len(kd_centroids) > 0:
            kd = KDTree(len(kd_centroids))
            for idx, co in enumerate(kd_centroids):
                kd.insert((float(co[0]), float(co[1]), float(co[2])), idx)
            kd.balance()
            for face in bm.faces:
                _, hit_idx, _ = kd.find(face.calc_center_median())
                if hit_idx is not None:
                    face.material_index = int(kd_mats[hit_idx])
        elif default_mat_index != 0:
            for face in bm.faces:
                face.material_index = int(default_mat_index)

        for edge in bm.edges:
            if len(edge.link_faces) == 2 and edge.is_contiguous:
                n0 = edge.link_faces[0].normal
                n1 = edge.link_faces[1].normal
                if n0.length > 0.0 and n1.length > 0.0:
                    edge.smooth = n0.angle(n1, 0.0) < crease_angle_rad

    return bm


def _make_temp_mesh_from_bmesh(
    bm: bmesh.types.BMesh,
    name: str,
    materials: Any = None,
) -> bpy.types.Mesh:
    """Create a temporary ``Mesh`` from ``bm`` optionally preserving material slots."""
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    if materials:
        for mat in materials:
            mesh.materials.append(mat)
    mesh.update()
    return mesh


def _material_border_verts(bm: bmesh.types.BMesh) -> list[int]:
    """Return the vertices where two materials meet."""
    bm.verts.index_update()
    return sorted(
        {
            vert.index
            for edge in bm.edges
            if len(edge.link_faces) > 1 and len({f.material_index for f in edge.link_faces}) > 1
            for vert in edge.verts
        }
    )


def _run_delimited_decimate_modifier_on_bmesh(
    context: bpy.types.Context,
    bm: bmesh.types.BMesh,
    target_tris: int,
    lock_features: bool = True,
    delimit_seams: bool = True,
    delimit_materials: bool = True,
) -> bool:
    """Run C++ ``DECIMATE(COLLAPSE)`` on ``bm`` preserving UVs, seams, and materials."""
    if not bm.faces or not bm.verts:
        return False
    safe_target = max(4, int(target_tris))
    if count_bmesh_tris(bm) <= safe_target:
        return True

    tmp_mesh = bpy.data.meshes.new("_PolyGone_UltraLow_Tmp")
    tmp_obj = bpy.data.objects.new("_PolyGone_UltraLow_Tmp", tmp_mesh)
    new_mesh: bpy.types.Mesh | None = None
    try:
        border = _material_border_verts(bm) if delimit_materials else []
        if border:
            # The modifier ignores materials when it collapses edges, so make their borders costly.
            # Any vertex groups here are only leftovers: the real ones are carried over at the end.
            while len(bm.verts.layers.deform):
                bm.verts.layers.deform.remove(bm.verts.layers.deform[0])
        bm.to_mesh(tmp_mesh)
        tmp_mesh.update()
        context.scene.collection.objects.link(tmp_obj)
        if border:
            group = tmp_obj.vertex_groups.new(name="PG_Free")
            group.add(range(len(tmp_mesh.vertices)), 1.0, "REPLACE")
            group.add(border, 0.0, "REPLACE")

        delimit: set[str] = set()
        if lock_features:
            delimit.add("SHARP")
        if delimit_seams:
            delimit.add("SEAM")
        if delimit_materials:
            delimit.add("MATERIAL")

        for _ in range(3):
            cur_tris = _count_mesh_tris(tmp_obj.data)
            if cur_tris <= safe_target:
                break
            mod = tmp_obj.modifiers.new(name="PG_UltraLowDecimate", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = max(1e-4, min(1.0, float(safe_target) / float(cur_tris)))
            if hasattr(mod, "use_collapse_triangulate"):
                mod.use_collapse_triangulate = False
            mod.delimit = delimit
            if border:
                mod.vertex_group = "PG_Free"
                mod.vertex_group_factor = 1000.0

            depsgraph = context.evaluated_depsgraph_get()
            depsgraph.update()
            eval_obj = tmp_obj.evaluated_get(depsgraph)
            new_mesh = bpy.data.meshes.new_from_object(
                eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph
            )
            if mod.name in tmp_obj.modifiers:
                tmp_obj.modifiers.remove(mod)

            if len(new_mesh.polygons) > 0:
                old_mesh = tmp_obj.data
                tmp_obj.data = new_mesh
                if old_mesh is not None and old_mesh.users == 0:
                    bpy.data.meshes.remove(old_mesh)
                new_mesh = None
            else:
                bpy.data.meshes.remove(new_mesh)
                new_mesh = None
                break

            next_tris = _count_mesh_tris(tmp_obj.data)
            if next_tris >= cur_tris or next_tris <= safe_target:
                break

        if len(tmp_obj.data.polygons) == 0:
            return False

        bm.clear()
        bm.from_mesh(tmp_obj.data)
        if border and len(bm.verts.layers.deform):
            bm.verts.layers.deform.remove(bm.verts.layers.deform[0])
        bm.normal_update()
        return len(bm.faces) > 0
    except Exception:
        return False
    finally:
        if new_mesh is not None:
            try:
                if new_mesh.name in bpy.data.meshes and new_mesh.users == 0:
                    bpy.data.meshes.remove(new_mesh)
            except ReferenceError:
                pass
        obj_data: bpy.types.Mesh | None = None
        try:
            if tmp_obj.name in bpy.data.objects:
                obj_data = tmp_obj.data
                bpy.data.objects.remove(tmp_obj, do_unlink=True)
        except ReferenceError:
            pass
        if obj_data is not None:
            try:
                if obj_data.name in bpy.data.meshes and obj_data.users == 0:
                    bpy.data.meshes.remove(obj_data)
            except ReferenceError:
                pass
        try:
            if tmp_mesh.name in bpy.data.meshes and tmp_mesh.users == 0:
                bpy.data.meshes.remove(tmp_mesh)
        except ReferenceError:
            pass


def _max_allowed_error_pct(cfg: OptimizePipelineConfig) -> float:
    return max(float(cfg.max_deviation_pct), DEFAULT_MAX_ERROR_PCT)


def _check_candidate(
    solver: str,
    ref_bm: bmesh.types.BMesh,
    cand_bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    warnings: list[str],
) -> bool:
    """Run the shared quality gate on one solver candidate, recording why it was refused."""
    match_face_sides(ref_bm, cand_bm)
    verdict = evaluate_result(
        ref_bm, cand_bm, _max_allowed_error_pct(cfg), cfg.source_tris, cfg.topology_goal.upper() != "LEGACY"
    )
    if not verdict.ok:
        warnings.append(f"{solver} result not used: " + "; ".join(verdict.reasons))
    return verdict.ok


def _start_quadloom_job_for_bmesh(
    bm: bmesh.types.BMesh,
    materials: Any,
    cfg: OptimizePipelineConfig,
    target_quads: int,
) -> tuple[SubprocessQuadLoomJob | None, SourceAttributeData | None, int, int, list[str]]:
    """Prepare arrays from ``bm`` and launch an isolated ``SubprocessQuadLoomJob``."""
    warnings: list[str] = []
    if not is_quadloom_available():
        return (None, None, 0, 0, ["quadloom_native or bundled Python is unavailable."])
    if count_bmesh_tris(bm) < _MIN_ROUND_INPUT_TRIS and not _split_by_flatness(bm)[0]:
        return (None, None, 0, 0, [])

    safe_target_quads = max(12, int(target_quads))
    if count_bmesh_tris(bm) > _MAX_QUADLOOM_INPUT_TRIS:
        lighter = bm.copy()
        try:
            _run_delimited_decimate_modifier_on_bmesh(
                bpy.context, lighter, target_tris=_MAX_QUADLOOM_INPUT_TRIS, lock_features=cfg.lock_features
            )
            if count_bmesh_tris(lighter) > _MAX_QUADLOOM_INPUT_TRIS:
                return (None, None, 0, 0, ["The model is too dense for QuadLoom."])
            return _start_quadloom_job_for_bmesh(lighter, materials, cfg, target_quads)
        finally:
            lighter.free()
    tmp_src_mesh = _make_temp_mesh_from_bmesh(bm, "_PolyGone_QL_Src_Tmp", materials=materials)
    try:
        src_attr = extract_mesh_transfer_source(tmp_src_mesh)
        input_tris = int(src_attr.tri_indices.shape[0])
        if input_tris == 0:
            return (None, None, 0, 0, ["Source mesh contains zero triangles."])

        bnd_before = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        sharp_edges, seam_edges = _extract_edge_pairs_for_quadloom(
            tmp_src_mesh,
            detect_sharp=cfg.lock_features,
            use_seams=True,
        )
        material: np.ndarray | None = None
        if (
            len(src_attr.material_slots) > 1
            and src_attr.tri_poly_idx.size == input_tris
            and src_attr.poly_material_idx.size > 0
        ):
            tri_mats = src_attr.poly_material_idx[src_attr.tri_poly_idx]
            if np.unique(tri_mats).size > 1:
                material = np.ascontiguousarray(tri_mats, dtype=np.int32)

        ql_cfg = QuadLoomConfig(
            target_quads=safe_target_quads,
            crease_angle_deg=math.degrees(cfg.crease_angle_rad),
            detect_sharp=cfg.lock_features,
            use_seams=True,
            timeout_sec=90.0,
            max_input_tris=_MAX_QUADLOOM_INPUT_TRIS,
            transfer_attributes=True,
        )
        job = SubprocessQuadLoomJob(
            src_attr.positions,
            src_attr.tri_indices,
            ql_cfg,
            sharp_edges=sharp_edges,
            seam_edges=seam_edges,
            material=material,
        )
        return (job, src_attr, input_tris, bnd_before, warnings)
    finally:
        if tmp_src_mesh.name in bpy.data.meshes:
            bpy.data.meshes.remove(tmp_src_mesh, do_unlink=True)


def _evaluate_and_apply_quadloom_result(
    src_attr: SourceAttributeData,
    result: QuadLoomResult,
    ref_bm: bmesh.types.BMesh,
    input_tris: int,
    target_quads: int,
    bnd_before: int,
    cfg: OptimizePipelineConfig,
) -> tuple[bmesh.types.BMesh | None, list[str], float]:
    """Apply a ``QuadLoomResult`` and verify it passes the safety topology gate.

    Also returns the shape error, or 0.0 when there was no usable result to measure.
    """
    warnings: list[str] = list(result.warnings)
    error_pct = 0.0
    if not result.success:
        if result.error and result.error not in warnings:
            warnings.append(result.error)
        return (None, warnings, error_pct)

    face_cap = compute_output_face_cap(input_tris, target_quads)
    if result.face_count > face_cap:
        warnings.append(
            f"QuadLoom output ({result.face_count:,} faces) exceeded safety face cap "
            f"({face_cap:,}); falling back."
        )
        return (None, warnings, error_pct)

    dst_mesh = bpy.data.meshes.new("_PolyGone_QL_Dst_Tmp")
    cand_bm: bmesh.types.BMesh | None = None
    try:
        ok_apply, apply_warnings = apply_quadloom_result_to_mesh(
            src_attr,
            result,
            dst_mesh,
            crease_angle_rad=cfg.crease_angle_rad,
        )
        for w in apply_warnings:
            if w not in warnings:
                warnings.append(w)
        if not ok_apply or len(dst_mesh.polygons) == 0:
            return (None, warnings, error_pct)

        cand_bm = bmesh.new()
        cand_bm.from_mesh(dst_mesh)
        cand_bm.normal_update()

        max_dev = max(cfg.max_deviation_pct, 2.5)
        metrics = measure_bmesh_topology(
            cand_bm,
            ref_bm=ref_bm,
            target_faces=target_quads,
            face_cap=face_cap,
        )
        error_pct = float(metrics.max_error_pct)
        gate_ok, gate_reasons = evaluate_topology_gate(
            metrics,
            min_quad_ratio=0.5,
            min_val4_ratio=None,
            max_pole_6p_ratio=1.0,
            max_sliver_ratio=1.0,
            max_error_pct=max_dev,
            bnd_before=bnd_before,
        )
        if not gate_ok:
            warnings.append("QuadLoom rejected by quality gate: " + "; ".join(gate_reasons))
            cand_bm.free()
            cand_bm = None
            return (None, warnings, error_pct)
        if not _check_candidate("QuadLoom", ref_bm, cand_bm, cfg, warnings):
            cand_bm.free()
            cand_bm = None
            return (None, warnings, error_pct)

        return (cand_bm, warnings, error_pct)
    except Exception as exc:
        warnings.append(f"QuadLoom apply/gate failed: {type(exc).__name__}: {exc}")
        if cand_bm is not None:
            cand_bm.free()
        return (None, warnings, error_pct)
    finally:
        if dst_mesh.name in bpy.data.meshes:
            bpy.data.meshes.remove(dst_mesh, do_unlink=True)


def _denser_quad_target(
    target_quads: int,
    error_pct: float,
    previous_error_pct: float,
    source_tris: int,
    cfg: OptimizePipelineConfig,
) -> int:
    """Return a higher quad count worth trying after a refused result, or 0 to stop.

    Never asks for more faces than the model already has.
    """
    if not math.isfinite(error_pct) or error_pct <= 0.0:
        return 0
    if previous_error_pct > 0.0 and error_pct > previous_error_pct * 0.7:
        return 0  # More faces are not helping.
    factor = max(1.5, min(4.0, 1.2 * error_pct / _max_allowed_error_pct(cfg)))
    denser = min(round(target_quads * factor), int(source_tris * 0.45))
    return denser if denser >= target_quads * 1.25 else 0


def _solve_with_quadloom(
    bm: bmesh.types.BMesh,
    ref_bm: bmesh.types.BMesh,
    materials: Any,
    cfg: OptimizePipelineConfig,
    target_quads: int,
    warnings: list[str],
) -> bool:
    """Replace ``bm`` with a QuadLoom result, trying more faces when the shape would suffer."""
    source_tris = count_bmesh_tris(ref_bm)
    previous_error = 0.0
    for _ in range(1 + _MAX_QUADLOOM_RETRIES):
        started = time.monotonic()
        job, src_attr, input_tris, bnd_before, start_warnings = _start_quadloom_job_for_bmesh(
            bm, materials, cfg, target_quads
        )
        warnings.extend(start_warnings)
        if job is None or src_attr is None:
            return False
        try:
            if job.wait() == "running":
                job.cancel()
                warnings.append("QuadLoom timed out.")
                return False
            cand_bm, ql_warnings, error_pct = _evaluate_and_apply_quadloom_result(
                src_attr, job.read_result(), ref_bm, input_tris, target_quads, bnd_before, cfg
            )
        finally:
            job.cleanup()
        warnings.extend(ql_warnings)
        if cand_bm is not None:
            bm.clear()
            _append_bmesh(bm, cand_bm)
            cand_bm.free()
            return True
        if time.monotonic() - started > _MAX_RETRY_SOLVE_SEC:
            return False
        target_quads = _denser_quad_target(target_quads, error_pct, previous_error, source_tris, cfg)
        previous_error = error_pct
        if not target_quads:
            return False
    return False


def _is_well_shaped_quad(face: bmesh.types.BMFace) -> bool:
    """Return False for quads with an inward or nearly straight corner, which edit badly."""
    for loop in face.loops:
        before = loop.link_loop_prev.vert.co - loop.vert.co
        after = loop.link_loop_next.vert.co - loop.vert.co
        if after.cross(before).dot(face.normal) <= 0.0 or before.angle(after, math.pi) > _MAX_QUAD_CORNER_RAD:
            return False
    return True


def _pair_into_quads(bm: bmesh.types.BMesh) -> None:
    """Split many-sided faces and join the triangles into well shaped quads."""
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bmesh.ops.join_triangles(
        bm,
        faces=bm.faces[:],
        cmp_seam=True,
        cmp_sharp=True,
        cmp_materials=True,
        angle_face_threshold=math.radians(25.0),
        angle_shape_threshold=math.pi,
    )
    bad_quads = [f for f in bm.faces if len(f.verts) == 4 and not _is_well_shaped_quad(f)]
    bmesh.ops.triangulate(bm, faces=bad_quads)
    bm.normal_update()


def _merge_flat_faces(bm: bmesh.types.BMesh) -> None:
    run_planar_dissolve_bmesh(
        bm,
        angle_limit_rad=math.radians(1.0),
        delimit_sharp=True,
        delimit_seam=True,
        delimit_materials=True,
    )


def _find_layout(bm: bmesh.types.BMesh) -> bmesh.types.BMesh | None:
    """Return a copy of ``bm`` with its quads or flat sides restored, or None if it has no layout."""
    if count_bmesh_tris(bm) > _MAX_LOOP_TRIS:
        return None
    for restore in (recover_quads, merge_flat_sides):
        base_bm = bm.copy()
        restore(base_bm)
        if rate_faces(base_bm) >= _MIN_LOOP_FACE_QUALITY:
            return base_bm
        base_bm.free()
    return None


def _has_layout(mesh: bpy.types.Mesh) -> bool:
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        base_bm = _find_layout(bm)
        if base_bm is not None:
            base_bm.free()
        return base_bm is not None
    finally:
        bm.free()


def _solve_with_loops(
    bm: bmesh.types.BMesh,
    ref_bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    target_tris: int,
    warnings: list[str],
) -> bool:
    """Follow the layout the model already has: remove whole edge loops and merge flat sides.

    Works for models built from quads, their triangulated exports, and machine parts. Scans and
    sculpts without a usable layout are left to the solvers that draw a new one.
    """
    source_tris = count_bmesh_tris(bm)
    base_bm = _find_layout(bm)
    if base_bm is None:
        return False
    try:
        hard_cost = _FLAT_GOAL_HARD_COST if cfg.topology_goal.upper() == "KEEP_FLAT" else _MAX_LOOP_COST
        budget = max(12, int(target_tris))
        limit = max(budget * _MAX_LOOP_TARGET_FACTOR, _SMALL_LOOP_TRIS)
        while True:
            work_bm = base_bm.copy()
            try:
                reduce_loops(work_bm, budget, _MAX_LOOP_COST, hard_cost)
                tris = count_bmesh_tris(work_bm)
                if tris > min(limit, source_tris * 0.9):
                    if tris > limit and hard_cost < _MAX_LOOP_COST:
                        hard_cost = min(hard_cost * 8.0, _MAX_LOOP_COST)
                        continue
                    return False
                if _check_candidate("Loops", ref_bm, work_bm, cfg, warnings):
                    bm.clear()
                    _append_bmesh(bm, work_bm)
                    return True
            finally:
                work_bm.free()
            if budget >= limit or tris < budget * 0.5:
                return False  # More detail is not allowed, or would not change this result.
            budget = round(budget * 1.5)
    finally:
        base_bm.free()


def _solve_with_panels(
    bm: bmesh.types.BMesh,
    ref_bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    target_tris: int,
    warnings: list[str],
) -> bool:
    """Rebuild boxy parts from their own flat sides, so every straight edge stays straight."""
    work_bm = bm.copy()
    try:
        _merge_flat_faces(work_bm)
        _pair_into_quads(work_bm)
        tris = count_bmesh_tris(work_bm)
        quads = sum(len(f.verts) == 4 for f in work_bm.faces)
        if quads < len(work_bm.faces) * _MIN_PANEL_QUAD_RATIO or tris > max(
            target_tris * _MAX_PANEL_TARGET_FACTOR, count_bmesh_tris(ref_bm) * 0.5
        ):
            return False
        if not _check_candidate("Flat sides", ref_bm, work_bm, cfg, warnings):
            return False
        bm.clear()
        _append_bmesh(bm, work_bm)
        return True
    finally:
        work_bm.free()


def _simplify_into_quads(
    bm: bmesh.types.BMesh,
    ref_bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    target_tris: int,
    warnings: list[str],
) -> bool:
    """Last resort when no solver can rebuild the surface: remove faces, then pair the rest.

    Keeps the model's own edges, so small parts with holes and bevels and thin walls survive.
    Uses more triangles than asked when the shape needs them.
    """
    source_tris = count_bmesh_tris(bm)
    budget = max(12, int(target_tris))
    while True:
        work_bm = bm.copy()
        try:
            if budget < source_tris:
                _run_delimited_decimate_modifier_on_bmesh(
                    bpy.context, work_bm, target_tris=budget, lock_features=cfg.lock_features
                )
            _pair_into_quads(work_bm)
            if _check_candidate("Simplified", ref_bm, work_bm, cfg, warnings):
                bm.clear()
                _append_bmesh(bm, work_bm)
                return True
        finally:
            work_bm.free()
        if budget >= source_tris:
            return False
        budget = min(source_tris, budget * 2)


def _run_hs_clean_quads_fallback(
    bm: bmesh.types.BMesh,
    ref_bm: bmesh.types.BMesh,
    cfg: OptimizePipelineConfig,
    target_quads: int,
) -> tuple[str, list[str]]:
    """Fallback cascade for HS CLEAN_QUADS: QuadWild CLI -> QuadriFlow(preserve_sharp) + Safe Project."""
    from ..core.remesh_organic import safe_project_bmesh_to_ref

    warnings: list[str] = []
    bnd_before = sum(1 for e in ref_bm.edges if len(e.link_faces) == 1)
    diag = bmesh_bbox_diag(ref_bm)

    exe_raw = cfg.quadwild_executable.strip()
    if exe_raw:
        work_bm = bm.copy()
        try:
            ok_qw, qw_reason = _try_quadwild_backend(work_bm, exe_raw)
            if ok_qw and work_bm.faces:
                safe_project_bmesh_to_ref(work_bm, ref_bm)
                if _check_candidate("QuadWild", ref_bm, work_bm, cfg, warnings):
                    warnings.extend(transfer_attributes_bvh_from_bmesh(ref_bm, work_bm))
                    bm.clear()
                    _append_bmesh(bm, work_bm)
                    return ("QUADWILD", warnings)
            elif qw_reason:
                warnings.append(qw_reason)
        finally:
            work_bm.free()

    work_bm = bm.copy()
    try:
        qf_cfg = OrganicSolverConfig(
            target_faces=max(12, int(target_quads)),
            preserve_sharp=True,
            preserve_boundary=True,
            seed=0,
            quadwild_executable="",
        )
        backend_name, qf_reason = _try_quadriflow_backend(
            work_bm,
            qf_cfg,
            diag=diag,
            allow_voxel_fallback=(bnd_before == 0),
        )
        if qf_reason:
            warnings.append(qf_reason)
        if backend_name and work_bm.faces:
            safe_project_bmesh_to_ref(work_bm, ref_bm)
            if _check_candidate("QuadriFlow", ref_bm, work_bm, cfg, warnings):
                warnings.extend(transfer_attributes_bvh_from_bmesh(ref_bm, work_bm))
                bm.clear()
                _append_bmesh(bm, work_bm)
                return (backend_name, warnings)
    finally:
        work_bm.free()

    if _simplify_into_quads(bm, ref_bm, cfg, target_quads * 2, warnings):
        return ("SIMPLIFIED_QUADS", warnings)
    return ("", warnings)


def _run_organic_clean_quads_sync(
    bm: bmesh.types.BMesh,
    materials: Any,
    cfg: OptimizePipelineConfig,
    target_quads: int,
    is_dense: bool = False,
) -> tuple[str, list[str]]:
    """Organic CLEAN_QUADS: QuadriFlow(smooth_normals) + Safe Project -> QuadLoom fallback.

    On dense models QuadLoom goes first, because QuadriFlow takes minutes there.
    """
    from ..core.remesh_organic import safe_project_bmesh_to_ref

    warnings: list[str] = []
    ref_bm = bm.copy()
    try:
        bnd_before = sum(1 for e in ref_bm.edges if len(e.link_faces) == 1)
        diag = bmesh_bbox_diag(ref_bm)

        # The whole model was tried before; a single part can still have a layout to follow.
        is_part = count_bmesh_tris(bm) < cfg.source_tris * 0.9
        if is_part and _solve_with_loops(bm, ref_bm, cfg, target_quads * 2, warnings):
            return ("LOOPS", warnings)
        if is_dense and _solve_with_quadloom(bm, ref_bm, materials, cfg, target_quads, warnings):
            return ("QUADLOOM", warnings)

        work_bm = bm.copy()
        try:
            for f in work_bm.faces:
                f.smooth = True
            work_bm.normal_update()

            qf_cfg = OrganicSolverConfig(
                target_faces=max(12, int(target_quads)),
                preserve_sharp=False,
                preserve_boundary=True,
                seed=0,
                quadwild_executable="",
            )
            backend_name, qf_reason = _try_quadriflow_backend(
                work_bm,
                qf_cfg,
                diag=diag,
                allow_voxel_fallback=(bnd_before == 0),
            )
            if qf_reason:
                warnings.append(qf_reason)
            if backend_name and work_bm.faces:
                safe_project_bmesh_to_ref(work_bm, ref_bm)
                if _check_candidate("QuadriFlow", ref_bm, work_bm, cfg, warnings):
                    warnings.extend(transfer_attributes_bvh_from_bmesh(ref_bm, work_bm))
                    bm.clear()
                    _append_bmesh(bm, work_bm)
                    return (backend_name, warnings)
        finally:
            work_bm.free()

        if not is_dense and _solve_with_quadloom(bm, ref_bm, materials, cfg, target_quads, warnings):
            return ("QUADLOOM", warnings)
        if _simplify_into_quads(bm, ref_bm, cfg, target_quads * 2, warnings):
            return ("SIMPLIFIED_QUADS", warnings)
        return ("NONE", warnings)
    finally:
        ref_bm.free()


def _split_by_flatness(bm: bmesh.types.BMesh) -> tuple[set[int], set[int]]:
    """Return the face indices of parts made mostly of flat sides, and of all other parts."""
    bm.faces.index_update()
    flat: set[int] = set()
    rest: set[int] = set()
    for island in collect_face_islands(bm):
        (flat if island_flat_area_ratio(island) > 0.6 else rest).update(f.index for f in island)
    bm.faces.ensure_lookup_table()
    return (flat, rest)


def _run_hs_clean_quads_sync(
    bm: bmesh.types.BMesh,
    materials: Any,
    cfg: OptimizePipelineConfig,
    target_quads: int,
) -> tuple[str, list[str]]:
    """Synchronous HS CLEAN_QUADS: boxy parts from their flat sides, the rest QuadLoom -> QW -> QF."""
    warnings: list[str] = []
    flat, rest = _split_by_flatness(bm)
    if flat and rest:
        flat_bm, rest_bm = _extract_face_subset_bmesh(bm, flat), _extract_face_subset_bmesh(bm, rest)
        try:
            flat_share = count_bmesh_tris(flat_bm) / max(1, count_bmesh_tris(bm))
            names: list[str] = []
            for part_bm, share in ((flat_bm, flat_share), (rest_bm, 1.0 - flat_share)):
                name, part_warnings = _run_hs_clean_quads_sync(
                    part_bm, materials, cfg, max(12, round(target_quads * share))
                )
                names.append(name)
                warnings.extend(part_warnings)
            bm.clear()
            _append_bmesh(bm, flat_bm)
            _append_bmesh(bm, rest_bm)
            return ("+".join(dict.fromkeys(names)), warnings)
        finally:
            flat_bm.free()
            rest_bm.free()
    ref_bm = bm.copy()
    try:
        # The whole model was tried before; a single part can still have a layout to follow.
        is_part = count_bmesh_tris(bm) < cfg.source_tris * 0.9
        if is_part and _solve_with_loops(bm, ref_bm, cfg, target_quads * 2, warnings):
            return ("LOOPS", warnings)
        if flat and _solve_with_panels(bm, ref_bm, cfg, target_quads * 2, warnings):
            return ("PLANAR_QUADS", warnings)
        if _solve_with_quadloom(bm, ref_bm, materials, cfg, target_quads, warnings):
            return ("QUADLOOM", warnings)

        fb_backend, fb_warnings = _run_hs_clean_quads_fallback(bm, ref_bm, cfg, target_quads)
        warnings.extend(fb_warnings)
        return (fb_backend or "NONE", warnings)
    finally:
        ref_bm.free()


class OptimizePipelineSession:
    """Discrete modal-tick optimization session with non-blocking QEM subprocess support."""

    def __init__(
        self,
        context: bpy.types.Context,
        obj: bpy.types.Object,
        config: OptimizePipelineConfig | None = None,
        use_subprocess_qem: bool = True,
    ) -> None:
        if obj is None or obj.type != "MESH" or obj.data is None:
            raise TypeError(f"Expected MESH object, got {getattr(obj, 'type', None)!r}")

        raw_cfg = config or OptimizePipelineConfig()
        raw_mode = str(raw_cfg.engine_mode or "HYBRID_AUTO").upper()
        mode = "HYBRID_AUTO" if raw_mode == "AUTO" else raw_mode
        if mode not in _VALID_ENGINE_MODES:
            raise ValueError(
                f"Unsupported engine_mode {raw_cfg.engine_mode!r}; expected one of {sorted(_VALID_ENGINE_MODES)}"
            )

        topology_goal = str(raw_cfg.topology_goal or "LEGACY").upper()
        if topology_goal not in _VALID_TOPOLOGY_GOALS:
            raise ValueError(
                f"Unsupported topology_goal {raw_cfg.topology_goal!r}; "
                f"expected one of {sorted(_VALID_TOPOLOGY_GOALS)}"
            )

        self.context = context
        self.obj = obj
        self.raw_cfg = raw_cfg
        self.topology_goal = topology_goal
        self._use_subprocess_qem = bool(use_subprocess_qem)

        self.open_cut = bool(_get_obj_prop(obj, OPEN_CUT_PROP_KEY, False))
        self.off_origin = bool(_get_obj_prop(obj, OFF_ORIGIN_PROP_KEY, False))
        engine_override = str(_get_obj_prop(obj, ENGINE_OVERRIDE_PROP_KEY, "") or "").upper()
        if mode == "HYBRID_AUTO" and engine_override in ("HARD_SURFACE", "ORGANIC"):
            mode = engine_override
        self.mode = mode

        if self.off_origin and (raw_cfg.symmetry_x or raw_cfg.symmetry_y or raw_cfg.symmetry_z):
            self.cfg = replace(raw_cfg, symmetry_x=False, symmetry_y=False, symmetry_z=False)
        else:
            self.cfg = raw_cfg

        if obj.mode == "EDIT":
            obj.update_from_editmode()

        self.initial_tris = _count_mesh_tris(obj.data)
        self.cfg = replace(self.cfg, source_tris=self.initial_tris)
        self.safe_target = max(1, min(int(self.cfg.target_tris), max(1, self.initial_tris)))
        self._is_dense = self.initial_tris > _MAX_QUADLOOM_INPUT_TRIS
        self.created_backup_for_cancel: bool = False
        self.active_qem_job: SubprocessQEMJob | None = None
        self.active_quadloom_job: SubprocessQuadLoomJob | None = None
        self._ql_src_attr: SourceAttributeData | None = None
        self._ql_input_tris: int = 0
        self._ql_target_quads: int = 0
        self._ql_bnd_before: int = 0
        self._ql_started: float = 0.0
        self._ql_retries: int = 0
        self._ql_last_error: float = 0.0
        self.report: OptimizePipelineReport | None = None
        self.error: str | None = None
        self._last_exception: BaseException | None = None

        self.step_index: int = 0
        self.stage_label: str = "Initializing"
        self.fraction: float = 0.0

        self._warnings: list[str] = []
        self._bm: bmesh.types.BMesh | None = None
        self._pre_remesh_bm: bmesh.types.BMesh | None = None
        self._proxy_bm: bmesh.types.BMesh | None = None
        self._tmp_coarse_obj: bpy.types.Object | None = None
        self._tmp_coarse_mesh: bpy.types.Mesh | None = None
        self._tmp_proxy_mesh: bpy.types.Mesh | None = None

        self._repair_rep: RepairReport | None = None
        self._occlusion_rep: OcclusionReport | None = None
        self._classification: MeshZoneClassification | None = None
        self._pre_remesh_tris: int = self.initial_tris
        self._engine_used: str = mode
        self._backend_used: str = ""
        self._sym_axes: tuple[str, ...] = ()
        self._post_budget: BudgetResult | None = None
        self._deviation: DeviationMetrics = DeviationMetrics(0.0, 0.0, 0.0)
        self._keep_reason: str = ""
        self._proxy_ref_tris: int = 0
        self._coarse_funnel_used: bool = False

        # Coarse funnel scratch state
        self._hs_scale: float = 1.0
        self._org_center: np.ndarray | None = None
        self._org_diag: float = 1.0
        self._org_split_done: bool = False
        self._org_kd_centroids: np.ndarray | None = None
        self._org_kd_mats: np.ndarray | None = None
        self._org_default_mat: int = 0
        self._org_work_pts: np.ndarray | None = None
        self._org_work_tris: np.ndarray | None = None
        self._org_proxy_pts: np.ndarray | None = None
        self._org_proxy_tris: np.ndarray | None = None
        self._org_out_pts: np.ndarray | None = None
        self._org_out_tris: np.ndarray | None = None
        self._org_phase: str = ""
        self._finished: bool = False
        self._aborted: bool = False

        has_fast_simp = import_optional("fast_simplification") is not None
        if self.topology_goal == "LEGACY":
            if self.cfg.coarse_to_fine_enabled:
                if mode == "ORGANIC" and self.initial_tris > self.cfg.coarse_threshold_tris:
                    if has_fast_simp:
                        self._funnel_kind = "ORGANIC"
                    else:
                        self._funnel_kind = "HS_DECIMATE"
                        self._warnings.append("fast_simplification unavailable; used DECIMATE coarse funnel.")
                    self._coarse_funnel_used = True
                elif mode != "ORGANIC" and self.initial_tris > max(
                    self.cfg.coarse_threshold_tris, self.safe_target * 4
                ):
                    self._funnel_kind = "HS_DECIMATE"
                    self._coarse_funnel_used = True
                else:
                    self._funnel_kind = "STANDARD"
            else:
                self._funnel_kind = "STANDARD"
        elif (
            self.topology_goal == "CLEAN_QUADS"
            and self.cfg.coarse_to_fine_enabled
            and not (self._is_dense and _has_layout(obj.data))  # Thinning it out would destroy the loops.
        ):
            if mode == "HARD_SURFACE" and self.initial_tris > 120_000:
                self._funnel_kind = "HS_DECIMATE"
                self._coarse_funnel_used = True
            elif mode == "ORGANIC" and self._is_dense:
                if has_fast_simp:
                    self._funnel_kind = "ORGANIC"
                else:
                    self._funnel_kind = "HS_DECIMATE"
                    self._warnings.append("fast_simplification unavailable; used DECIMATE coarse funnel.")
                self._coarse_funnel_used = True
            elif mode not in {"HARD_SURFACE", "ORGANIC"} and self.initial_tris > 120_000:
                # Default Easy Mode (HYBRID_AUTO) uses HS_DECIMATE funnel so creases survive and QuadLoom receives <=120k tris.
                self._funnel_kind = "HS_DECIMATE"
                self._coarse_funnel_used = True
            else:
                self._funnel_kind = "STANDARD"
        elif self.topology_goal == "ULTRA_LOW" and self.cfg.coarse_to_fine_enabled:
            if mode == "ORGANIC" and self.initial_tris > self.cfg.coarse_threshold_tris:
                if has_fast_simp:
                    self._funnel_kind = "ORGANIC"
                else:
                    self._funnel_kind = "HS_DECIMATE"
                    self._warnings.append("fast_simplification unavailable; used DECIMATE coarse funnel.")
                self._coarse_funnel_used = True
            elif mode != "ORGANIC" and self.initial_tris > max(
                self.cfg.coarse_threshold_tris, self.safe_target * 4
            ):
                self._funnel_kind = "HS_DECIMATE"
                self._coarse_funnel_used = True
            else:
                self._funnel_kind = "STANDARD"
        else:
            self._funnel_kind = "STANDARD"

        self.stage_total: int = 6 if self._coarse_funnel_used else 4

    def _ensure_backup(self) -> None:
        if self.cfg.keep_backup and _get_owned_backup(self.obj) is None:
            backup_original_object(self.context, self.obj)
            self.created_backup_for_cancel = True

    def _object_alive(self) -> bool:
        try:
            return (
                self.obj is not None
                and self.obj.name in bpy.data.objects
                and self.obj.data is not None
            )
        except ReferenceError:
            return False

    def _cleanup_temp_resources(self) -> None:
        """Free all working BMeshes, temp Blender objects/meshes, and numpy scratch arrays."""
        if self.active_qem_job is not None:
            try:
                self.active_qem_job.cancel()
            except Exception:
                pass
            self.active_qem_job = None

        if self.active_quadloom_job is not None:
            try:
                self.active_quadloom_job.cancel()
            except Exception:
                pass
            self.active_quadloom_job = None
        self._ql_src_attr = None

        for attr in ("_pre_remesh_bm", "_proxy_bm", "_bm"):
            bm_ref = getattr(self, attr)
            if bm_ref is not None:
                try:
                    if getattr(bm_ref, "is_valid", True):
                        bm_ref.free()
                except Exception:
                    pass
                setattr(self, attr, None)

        if self._tmp_coarse_obj is not None:
            try:
                if self._tmp_coarse_obj.name in bpy.data.objects:
                    tmp_data = self._tmp_coarse_obj.data
                    bpy.data.objects.remove(self._tmp_coarse_obj, do_unlink=True)
                    if tmp_data is not None and tmp_data.users == 0:
                        bpy.data.meshes.remove(tmp_data)
            except Exception:
                pass
            self._tmp_coarse_obj = None

        for mesh_attr in ("_tmp_coarse_mesh", "_tmp_proxy_mesh"):
            m_ref = getattr(self, mesh_attr)
            if m_ref is not None:
                try:
                    if m_ref.name in bpy.data.meshes and m_ref.users == 0:
                        bpy.data.meshes.remove(m_ref)
                except Exception:
                    pass
                setattr(self, mesh_attr, None)

        self._org_work_pts = None
        self._org_work_tris = None
        self._org_proxy_pts = None
        self._org_proxy_tris = None
        self._org_out_pts = None
        self._org_out_tris = None
        self._org_kd_centroids = None
        self._org_kd_mats = None

        if self.initial_tris > 200_000:
            gc.collect()

    def abort(self) -> None:
        """Cancel any active subprocess job and clean up all temporary allocations and fresh backups."""
        if self._aborted:
            return
        self._aborted = True
        self._cleanup_temp_resources()
        self._discard_fresh_backup()

    def _discard_fresh_backup(self) -> None:
        """Remove the backup made by this run when the mesh was not changed."""
        if self.created_backup_for_cancel and self._object_alive():
            fresh_backup = _get_owned_backup(self.obj)
            if fresh_backup is not None:
                _remove_backup_object(fresh_backup)
            if BACKUP_PROP_KEY in self.obj:
                del self.obj[BACKUP_PROP_KEY]
            b_col = bpy.data.collections.get(BACKUP_COLLECTION_NAME)
            if b_col is not None and len(b_col.objects) == 0 and len(b_col.children) == 0:
                for scene in bpy.data.scenes:
                    if b_col.name in scene.collection.children:
                        scene.collection.children.unlink(b_col)
                bpy.data.collections.remove(b_col)
            self.created_backup_for_cancel = False

    def _run_repair_and_cull(self) -> None:
        assert self._bm is not None
        self._repair_rep, self._occlusion_rep = self._repair_and_cull_bmesh(self._bm)
        if self._pre_remesh_bm is not None:
            # The reference must match, or healed holes and culled parts look like solver damage.
            self._repair_and_cull_bmesh(self._pre_remesh_bm)
        self._pre_remesh_tris = count_bmesh_tris(self._bm)

    def _repair_and_cull_bmesh(
        self,
        bm: bmesh.types.BMesh,
    ) -> tuple[RepairReport | None, OcclusionReport | None]:
        repair_rep: RepairReport | None = None
        occlusion_rep: OcclusionReport | None = None
        if self.cfg.heal_non_manifold:
            repair_rep = repair_bmesh(
                bm,
                RepairConfig(
                    force_watertight=self.cfg.force_watertight,
                    skip_open_cut_fill=self.open_cut,
                ),
            )
        if self.cfg.cull_internals:
            occlusion_rep = cull_occluded_bmesh(
                bm,
                OcclusionConfig(
                    cull_interior_faces=self.cfg.cull_interior_faces,
                    skip_if_open_cut=self.open_cut,
                ),
            )
        return (repair_rep, occlusion_rep)

    def _measure_and_gate(self) -> None:
        """Final check on the assembled result, then release the reference mesh."""
        assert self._bm is not None
        assert self._pre_remesh_bm is not None
        match_face_sides(self._pre_remesh_bm, self._bm)
        verdict: ResultVerdict = evaluate_result(
            self._pre_remesh_bm, self._bm, _max_allowed_error_pct(self.cfg), self.initial_tris, self.topology_goal != "LEGACY"
        )
        self._deviation = verdict.deviation
        solvers = {name for name in self._backend_used.split("+") if name}
        if not verdict.ok:
            self._keep_reason = verdict.reasons[0]
        elif self.topology_goal != "LEGACY" and not solvers - {"NONE"}:
            refused = [w.split(": ", 1)[1] for w in self._warnings if " result not used: " in w]
            self._keep_reason = refused[-1].split("; ")[0] if refused else "No clean result was found"
        elif self.topology_goal != "LEGACY" and "NONE" in solvers:
            self._warnings.append("Some parts were left as they were because no clean result was found.")
        if not self._keep_reason and self.topology_goal != "LEGACY" and not self._is_improvement():
            self._keep_reason = "It is already as light as it can be without losing its shape"
        self._pre_remesh_bm.free()
        self._pre_remesh_bm = None

    def _is_improvement(self) -> bool:
        """Return False when the result is neither lighter nor tidier than the original."""
        assert self._bm is not None
        if count_bmesh_tris(self._bm) <= self.initial_tris * 0.95:
            return True
        totals = _read_poly_sizes(self.obj.data)
        old_quads = float(np.count_nonzero(totals == 4)) / max(1, totals.size)
        new_quads = sum(len(f.verts) == 4 for f in self._bm.faces) / max(1, len(self._bm.faces))
        return new_quads >= old_quads + 0.2

    def _finalize_pending_quadloom_job(self) -> bool:
        """Poll ``self.active_quadloom_job``; return True if still running, False once resolved."""
        job = self.active_quadloom_job
        if job is None:
            return False

        status = job.poll()
        if status == "running":
            return True

        assert self._bm is not None
        assert self._pre_remesh_bm is not None
        src_attr = self._ql_src_attr
        input_tris = self._ql_input_tris
        target_quads = self._ql_target_quads
        bnd_before = self._ql_bnd_before
        self.active_quadloom_job = None
        self._ql_src_attr = None

        ql_res = job.read_result()
        cand_bm: bmesh.types.BMesh | None = None
        error_pct = 0.0
        if src_attr is not None:
            cand_bm, ql_warnings, error_pct = _evaluate_and_apply_quadloom_result(
                src_attr,
                ql_res,
                self._pre_remesh_bm,
                input_tris,
                target_quads,
                bnd_before,
                self.cfg,
            )
            self._warnings.extend(ql_warnings)
        elif ql_res.error:
            self._warnings.append(ql_res.error)

        if cand_bm is not None:
            try:
                self._bm.clear()
                _append_bmesh(self._bm, cand_bm)
                self._backend_used = "QUADLOOM"
            finally:
                cand_bm.free()
        elif self._retry_quadloom(target_quads, error_pct):
            return True
        else:
            fb_backend, fb_warnings = _run_hs_clean_quads_fallback(
                self._bm,
                self._pre_remesh_bm,
                self.cfg,
                max(12, round(self.safe_target / 2)),
            )
            self._warnings.extend(fb_warnings)
            self._backend_used = fb_backend or "NONE"

        self._measure_and_gate()
        return False

    def _launch_quadloom(self, target_quads: int) -> bool:
        """Start QuadLoom without blocking. Returns False when it cannot run."""
        assert self._bm is not None
        materials = list(self.obj.data.materials) if self._object_alive() else []
        job, src_attr, input_tris, bnd_before, warnings = _start_quadloom_job_for_bmesh(
            self._bm, materials, self.cfg, target_quads
        )
        self._warnings.extend(warnings)
        if job is None or src_attr is None:
            return False
        self.active_quadloom_job = job
        self._ql_src_attr = src_attr
        self._ql_input_tris = input_tris
        self._ql_target_quads = target_quads
        self._ql_bnd_before = bnd_before
        self._ql_started = time.monotonic()
        return True

    def _retry_quadloom(self, target_quads: int, error_pct: float) -> bool:
        """Start QuadLoom again with more faces after a refused result, when that could help."""
        assert self._pre_remesh_bm is not None
        if self._ql_retries >= _MAX_QUADLOOM_RETRIES:
            return False
        if time.monotonic() - self._ql_started > _MAX_RETRY_SOLVE_SEC:
            return False
        denser = _denser_quad_target(
            target_quads, error_pct, self._ql_last_error, count_bmesh_tris(self._pre_remesh_bm), self.cfg
        )
        self._ql_last_error = error_pct
        self._ql_retries += 1
        return denser > 0 and self._launch_quadloom(denser)

    def _run_goal_driven_remesh_and_deviation(self) -> bool:
        """Run non-LEGACY goal-driven cascade. Returns True when waiting on async QuadLoom."""
        assert self._bm is not None
        if self._pre_remesh_tris == 0 or not self._bm.faces:
            self._backend_used = "NONE"
            self._deviation = DeviationMetrics(0.0, 0.0, 0.0)
            return False

        if self._pre_remesh_bm is None:
            self._pre_remesh_bm = self._bm.copy()

        materials = list(self.obj.data.materials) if self._object_alive() else []
        target_quads = max(12, round(self.safe_target / 2))

        if self.topology_goal == "ULTRA_LOW":
            self._engine_used = self.mode
            source_tris = count_bmesh_tris(self._bm)
            budget = self.safe_target
            while True:
                work_bm = self._bm.copy()
                try:
                    ok = _run_delimited_decimate_modifier_on_bmesh(
                        self.context,
                        work_bm,
                        target_tris=budget,
                        lock_features=self.cfg.lock_features,
                    )
                    if not ok and count_bmesh_tris(work_bm) > budget:
                        ok = decimate_collapse_bmesh(
                            work_bm,
                            target_tris=budget,
                            lock_features=self.cfg.lock_features,
                            delimit_materials=True,
                            delimit_seams=True,
                        )
                    enough = budget * 2 >= source_tris or _check_candidate(
                        "Fewest Faces", self._pre_remesh_bm, work_bm, self.cfg, self._warnings
                    )
                    if enough:
                        self._bm.clear()
                        _append_bmesh(self._bm, work_bm)
                        break
                finally:
                    work_bm.free()
                budget *= 2  # The shape needs more triangles than asked.
            self._backend_used = "DECIMATE_COLLAPSE" if ok else "NONE"
            self._measure_and_gate()
            return False

        if _solve_with_loops(self._bm, self._pre_remesh_bm, self.cfg, self.safe_target, self._warnings):
            self._engine_used = self.mode
            self._backend_used = "LOOPS"
            self._measure_and_gate()
            return False

        if self.topology_goal == "KEEP_FLAT":
            self._engine_used = self.mode
            if self.mode == "HARD_SURFACE":
                ok = run_planar_dissolve_bmesh(
                    self._bm,
                    angle_limit_rad=math.radians(1.0),
                    delimit_sharp=True,
                    delimit_seam=True,
                    delimit_materials=True,
                )
                self._backend_used = "PLANAR_DISSOLVE" if ok else "NONE"
            else:
                islands = collect_face_islands(self._bm)
                self._bm.faces.ensure_lookup_table()
                self._bm.faces.index_update()
                flat_indices: set[int] = set()
                curved_indices: set[int] = set()
                curved_tris = 0
                for isl in islands:
                    ratio = island_flat_area_ratio(isl)
                    if ratio > 0.6:
                        flat_indices.update(f.index for f in isl)
                    else:
                        curved_indices.update(f.index for f in isl)
                        curved_tris += sum(max(1, len(f.verts) - 2) for f in isl)

                if not curved_indices:
                    ok = run_planar_dissolve_bmesh(
                        self._bm,
                        angle_limit_rad=math.radians(1.0),
                        delimit_sharp=True,
                        delimit_seam=True,
                        delimit_materials=True,
                    )
                    self._backend_used = "PLANAR_DISSOLVE" if ok else "NONE"
                elif not flat_indices:
                    if self.mode == "ORGANIC":
                        ok = _run_delimited_decimate_modifier_on_bmesh(
                            self.context,
                            self._bm,
                            target_tris=self.safe_target,
                            lock_features=self.cfg.lock_features,
                            delimit_seams=True,
                            delimit_materials=True,
                        )
                        self._backend_used = "DECIMATE_COLLAPSE" if ok else "NONE"
                    else:
                        fb_backend, fb_warnings = _run_organic_clean_quads_sync(self._bm, materials, self.cfg, target_quads, self._is_dense
                        )
                        self._warnings.extend(fb_warnings)
                        self._backend_used = fb_backend
                else:
                    flat_bm = _extract_face_subset_bmesh(self._bm, flat_indices)
                    curved_bm = _extract_face_subset_bmesh(self._bm, curved_indices)
                    try:
                        run_planar_dissolve_bmesh(
                            flat_bm,
                            angle_limit_rad=math.radians(1.0),
                            delimit_sharp=True,
                            delimit_seam=True,
                            delimit_materials=True,
                        )
                        if self.mode == "ORGANIC":
                            _run_delimited_decimate_modifier_on_bmesh(
                                self.context,
                                curved_bm,
                                target_tris=max(12, min(curved_tris, self.safe_target)),
                                lock_features=self.cfg.lock_features,
                                delimit_seams=True,
                                delimit_materials=True,
                            )
                            curved_backend = "DECIMATE_COLLAPSE"
                        else:
                            c_quads = max(12, round(max(12, min(curved_tris, self.safe_target)) / 2))
                            curved_backend, c_warnings = _run_organic_clean_quads_sync(curved_bm, materials, self.cfg, c_quads, self._is_dense
                            )
                            self._warnings.extend(c_warnings)
                        self._bm.clear()
                        _append_bmesh(self._bm, flat_bm)
                        _append_bmesh(self._bm, curved_bm)
                        self._backend_used = f"PLANAR_DISSOLVE+{curved_backend}"
                    finally:
                        flat_bm.free()
                        curved_bm.free()

            self._measure_and_gate()
            return False

        # CLEAN_QUADS goal cascade.
        if self.mode == "HARD_SURFACE":
            self._engine_used = "HARD_SURFACE"
            if _split_by_flatness(self._bm)[0]:
                self._backend_used, w_list = _run_hs_clean_quads_sync(
                    self._bm, materials, self.cfg, target_quads
                )
                self._warnings.extend(w_list)
                self._measure_and_gate()
                return False
            if self._launch_quadloom(target_quads):
                if self._use_subprocess_qem:
                    return True
                while self.active_quadloom_job is not None:
                    self.active_quadloom_job.wait()
                    self._finalize_pending_quadloom_job()
                return False

            fb_backend, fb_warnings = _run_hs_clean_quads_fallback(
                self._bm, self._pre_remesh_bm, self.cfg, target_quads
            )
            self._warnings.extend(fb_warnings)
            self._backend_used = fb_backend or "NONE"
            self._measure_and_gate()
            return False

        if self.mode == "ORGANIC":
            self._engine_used = "ORGANIC"
            backend, org_warnings = _run_organic_clean_quads_sync(self._bm, materials, self.cfg, target_quads, self._is_dense
            )
            self._warnings.extend(org_warnings)
            self._backend_used = backend
            self._measure_and_gate()
            return False

        # HYBRID_AUTO / AUTO: area-weighted per-island classify_bmesh() routing.
        self._classification = classify_bmesh(
            self._bm,
            ClassifyConfig(crease_angle_rad=self.cfg.crease_angle_rad),
        )
        islands = collect_face_islands(self._bm)
        self._bm.faces.ensure_lookup_table()
        self._bm.faces.index_update()
        hs_indices: set[int] = set()
        org_indices: set[int] = set()
        hs_area = 0.0
        org_area = 0.0
        for isl, zone in zip(islands, self._classification.island_zones):
            area = sum(max(0.0, f.calc_area()) for f in isl)
            if zone == "HARD_SURFACE":
                hs_indices.update(f.index for f in isl)
                hs_area += area
            else:
                org_indices.update(f.index for f in isl)
                org_area += area

        if hs_indices and not org_indices:
            self._engine_used = "HARD_SURFACE"
            backend, w_list = _run_hs_clean_quads_sync(self._bm, materials, self.cfg, target_quads)
            self._warnings.extend(w_list)
            self._backend_used = backend
        elif org_indices and not hs_indices:
            self._engine_used = "ORGANIC"
            backend, w_list = _run_organic_clean_quads_sync(self._bm, materials, self.cfg, target_quads, self._is_dense)
            self._warnings.extend(w_list)
            self._backend_used = backend
        elif hs_indices and org_indices:
            self._engine_used = "HYBRID_AUTO"
            total_area = max(1e-12, hs_area + org_area)
            hs_quads = max(12, round(target_quads * (hs_area / total_area)))
            org_quads = max(12, round(target_quads * (org_area / total_area)))
            hs_bm = _extract_face_subset_bmesh(self._bm, hs_indices)
            org_bm = _extract_face_subset_bmesh(self._bm, org_indices)
            try:
                hs_backend, hs_warnings = _run_hs_clean_quads_sync(hs_bm, materials, self.cfg, hs_quads)
                org_backend, org_warnings = _run_organic_clean_quads_sync(org_bm, materials, self.cfg, org_quads, self._is_dense)
                self._warnings.extend(hs_warnings)
                self._warnings.extend(org_warnings)
                self._bm.clear()
                _append_bmesh(self._bm, hs_bm)
                _append_bmesh(self._bm, org_bm)
                self._backend_used = f"{hs_backend}+{org_backend}"
            finally:
                hs_bm.free()
                org_bm.free()
        else:
            rec = self._classification.recommended_mode
            if rec == "HARD_SURFACE" or (
                rec != "ORGANIC" and self._classification.hard_surface_ratio >= 0.5
            ):
                self._engine_used = "HARD_SURFACE"
                backend, w_list = _run_hs_clean_quads_sync(self._bm, materials, self.cfg, target_quads)
            else:
                self._engine_used = "ORGANIC"
                backend, w_list = _run_organic_clean_quads_sync(self._bm, materials, self.cfg, target_quads, self._is_dense)
            self._warnings.extend(w_list)
            self._backend_used = backend

        self._measure_and_gate()
        return False

    def _run_fine_remesh_and_deviation(self) -> bool:
        if self.topology_goal != "LEGACY":
            return self._run_goal_driven_remesh_and_deviation()

        assert self._bm is not None
        if self._pre_remesh_tris == 0 or not self._bm.faces:
            self._backend_used = "NONE"
            self._deviation = DeviationMetrics(0.0, 0.0, 0.0)
            return False

        if self._pre_remesh_bm is None:
            self._pre_remesh_bm = self._bm.copy()

        try:
            if self.mode == "HARD_SURFACE":
                self._engine_used = "HARD_SURFACE"
                self._backend_used, self._sym_axes, self._post_budget = _run_hardsurface_route(
                    self._bm, self.cfg, self.safe_target, open_cut=self.open_cut
                )
            elif self.mode == "ORGANIC":
                self._engine_used = "ORGANIC"
                self._backend_used, self._sym_axes, self._post_budget = _run_organic_route(
                    self._bm, self.cfg, self.safe_target
                )
            else:
                self._classification = classify_bmesh(
                    self._bm,
                    ClassifyConfig(crease_angle_rad=self.cfg.crease_angle_rad),
                )
                rec = self._classification.recommended_mode
                if rec == "HARD_SURFACE":
                    self._engine_used = "HARD_SURFACE"
                    self._backend_used, self._sym_axes, self._post_budget = _run_hardsurface_route(
                        self._bm, self.cfg, self.safe_target, open_cut=self.open_cut
                    )
                elif rec == "ORGANIC":
                    self._engine_used = "ORGANIC"
                    self._backend_used, self._sym_axes, self._post_budget = _run_organic_route(
                        self._bm, self.cfg, self.safe_target
                    )
                else:
                    has_hs = any(z == "HARD_SURFACE" for z in self._classification.island_zones)
                    has_org = any(z == "ORGANIC" for z in self._classification.island_zones)
                    if has_hs and has_org:
                        self._engine_used = "HYBRID_AUTO"
                        self._backend_used, self._sym_axes, self._post_budget = _run_mixed_island_route(
                            self._bm,
                            self.cfg,
                            self._classification,
                            self.safe_target,
                            open_cut=self.open_cut,
                        )
                    elif has_hs and not has_org:
                        self._engine_used = "HARD_SURFACE"
                        self._backend_used, self._sym_axes, self._post_budget = _run_hardsurface_route(
                            self._bm, self.cfg, self.safe_target, open_cut=self.open_cut
                        )
                    elif has_org and not has_hs:
                        self._engine_used = "ORGANIC"
                        self._backend_used, self._sym_axes, self._post_budget = _run_organic_route(
                            self._bm, self.cfg, self.safe_target
                        )
                    elif self._classification.hard_surface_ratio >= 0.5:
                        self._engine_used = "HARD_SURFACE"
                        self._backend_used, self._sym_axes, self._post_budget = _run_hardsurface_route(
                            self._bm, self.cfg, self.safe_target, open_cut=self.open_cut
                        )
                    else:
                        self._engine_used = "ORGANIC"
                        self._backend_used, self._sym_axes, self._post_budget = _run_organic_route(
                            self._bm, self.cfg, self.safe_target
                        )

            self._measure_and_gate()
            return False
        finally:
            if self._pre_remesh_bm is not None:
                self._pre_remesh_bm.free()
                self._pre_remesh_bm = None

    def _build_kept_original_report(self) -> None:
        """Leave the user's mesh exactly as it was and explain why."""
        self._discard_fresh_backup()
        bm = bmesh.new()
        try:
            bm.from_mesh(self.obj.data)
            topo = measure_bmesh_topology(bm, max_error_pct=0.0)
        finally:
            bm.free()
        self.report = OptimizePipelineReport(
            object_name=self.obj.name,
            initial_tris=self.initial_tris,
            final_tris=self.initial_tris,
            repair=None,
            occlusion=None,
            budget=BudgetResult(
                initial_tris=self.initial_tris,
                final_tris=self.initial_tris,
                target_tris=self.safe_target,
                budget_met=(self.initial_tris <= self.safe_target),
                passes_run=0,
                features_relaxed=False,
                deviation=DeviationMetrics(0.0, 0.0, 0.0),
            ),
            engine_used=self._engine_used,
            backend_used="KEPT_ORIGINAL",
            quad_faces=topo.quad_count,
            quad_ratio=topo.quad_ratio,
            classification=self._classification,
            proxy_ref_tris=self._proxy_ref_tris,
            coarse_funnel_used=self._coarse_funnel_used,
            warnings=(
                f"{self.obj.name} was not changed. {self._keep_reason}",
                *self._warnings,
            ),
            topology_goal=self.topology_goal,
            val4_ratio=topo.val4_ratio,
            pole_6p=topo.pole_6p,
            pole_6p_ratio=topo.pole_6p_ratio,
            sliver_ratio=topo.sliver_ratio,
            folded_quad_count=topo.folded_quad_count,
            ngon_count=topo.ngon_count,
            kept_original=True,
            keep_reason=self._keep_reason,
        )
        self._cleanup_temp_resources()
        self._finished = True

    def _commit_and_build_report(self) -> None:
        assert self._bm is not None
        if not self._bm.faces and not self._keep_reason:
            self._keep_reason = "Nothing would be left" if self.initial_tris > 0 else "It has no faces"
        carry_plan = None
        if not self._keep_reason:
            carry_plan = plan_carry_over(self.obj, self._bm, _max_allowed_error_pct(self.cfg))
            if carry_plan is not None:
                self._warnings.extend(carry_plan.warnings)
                self._keep_reason = carry_plan.reasons[0] if carry_plan.reasons else ""
        if self._keep_reason:
            self._build_kept_original_report()
            return
        write_mesh_with_carry_over(self.obj, self._bm, carry_plan)

        final_tris = count_bmesh_tris(self._bm)
        face_count = len(self._bm.faces)
        topo_metrics = measure_bmesh_topology(
            self._bm,
            max_error_pct=self._deviation.max_error_pct,
        )
        quad_faces = topo_metrics.quad_count
        quad_ratio = topo_metrics.quad_ratio
        passes_run = (
            0
            if (self._pre_remesh_tris == 0 or not self._bm.faces)
            else 1 + (self._post_budget.passes_run if self._post_budget is not None else 0)
        )
        features_relaxed = (
            self._post_budget.features_relaxed if self._post_budget is not None else False
        )

        budget_res = BudgetResult(
            initial_tris=self._pre_remesh_tris,
            final_tris=final_tris,
            target_tris=self.safe_target,
            budget_met=(final_tris <= self.safe_target),
            passes_run=passes_run,
            features_relaxed=features_relaxed,
            deviation=self._deviation,
        )

        self.report = OptimizePipelineReport(
            object_name=self.obj.name,
            initial_tris=self.initial_tris,
            final_tris=final_tris,
            repair=self._repair_rep,
            occlusion=self._occlusion_rep,
            budget=budget_res,
            engine_used=self._engine_used,
            backend_used=self._backend_used,
            quad_faces=quad_faces,
            quad_ratio=quad_ratio,
            symmetry_axes=self._sym_axes,
            classification=self._classification,
            proxy_ref_tris=self._proxy_ref_tris,
            coarse_funnel_used=self._coarse_funnel_used,
            warnings=tuple(self._warnings),
            topology_goal=self.topology_goal,
            val4_ratio=topo_metrics.val4_ratio,
            pole_6p=topo_metrics.pole_6p,
            pole_6p_ratio=topo_metrics.pole_6p_ratio,
            sliver_ratio=topo_metrics.sliver_ratio,
            folded_quad_count=topo_metrics.folded_quad_count,
            ngon_count=topo_metrics.ngon_count,
            raised_from_tris=(
                self.safe_target
                if self.topology_goal in ("CLEAN_QUADS", "ULTRA_LOW") and final_tris > self.safe_target * 1.25
                else 0
            ),
        )
        self._cleanup_temp_resources()
        self._finished = True

    def _step_standard(self) -> str:
        if self.step_index == 0:
            self.stage_label = "Backup & Repair"
            self._ensure_backup()
            self._bm = bmesh.new()
            self._bm.from_mesh(self.obj.data)
            if self.cfg.heal_non_manifold:
                self._repair_rep = repair_bmesh(
                    self._bm,
                    RepairConfig(
                        force_watertight=self.cfg.force_watertight,
                        skip_open_cut_fill=self.open_cut,
                    ),
                )
            self.step_index = 1
            self.fraction = 0.25
            return "running"

        if self.step_index == 1:
            self.stage_label = "Occlusion Culling"
            assert self._bm is not None
            if self.cfg.cull_internals:
                self._occlusion_rep = cull_occluded_bmesh(
                    self._bm,
                    OcclusionConfig(
                        cull_interior_faces=self.cfg.cull_interior_faces,
                        skip_if_open_cut=self.open_cut,
                    ),
                )
            self._pre_remesh_tris = count_bmesh_tris(self._bm)
            self.step_index = 2
            self.fraction = 0.50
            return "running"

        if self.step_index == 2:
            if self.active_quadloom_job is not None:
                self.stage_label = "Solving Clean Quads (QuadLoom)"
                if self._finalize_pending_quadloom_job():
                    return "running"
                self.step_index = 3
                self.fraction = 0.85
                return "running"
            self.stage_label = "Classifying & Remeshing"
            if self._run_fine_remesh_and_deviation():
                self.stage_label = "Solving Clean Quads (QuadLoom)"
                return "running"
            self.step_index = 3
            self.fraction = 0.85
            return "running"

        self.stage_label = "Committing Mesh"
        self._commit_and_build_report()
        self.step_index = self.stage_total
        self.fraction = 1.0
        self.stage_label = "Done"
        return "finished"

    def _step_hs_decimate_funnel(self) -> str:
        if self.step_index == 0:
            self.stage_label = "Preparing Coarse Decimate"
            self._ensure_backup()
            tmp_mesh = self.obj.data.copy()
            tmp_mesh.name = "_PolyGone_CoarseHS_Tmp"
            tmp_obj = bpy.data.objects.new("_PolyGone_CoarseHS_Tmp", tmp_mesh)
            self.context.scene.collection.objects.link(tmp_obj)
            self._tmp_coarse_mesh = tmp_mesh
            self._tmp_coarse_obj = tmp_obj

            diag = _mark_sharp_edges_on_mesh_numpy(
                tmp_mesh,
                crease_angle_rad=self.cfg.crease_angle_rad,
                coplanar_angle_rad=self.cfg.coplanar_angle_rad,
            )
            if diag > 0.0 and (diag < 1e-3 or diag > 1e4):
                self._hs_scale = 1.0 / diag
                _scale_mesh_coords(tmp_mesh, self._hs_scale)
            else:
                self._hs_scale = 1.0

            self.step_index = 1
            self.fraction = 1.0 / 6.0
            return "running"

        if self.step_index == 1:
            self.stage_label = "Coarse Decimate Pass 1"
            assert self._tmp_coarse_obj is not None
            stage1_target = max(self.safe_target * 4, self.cfg.coarse_stage1_target)
            _apply_decimate_modifier_to_object(
                self.context,
                self._tmp_coarse_obj,
                stage1_target,
                lock_features=self.cfg.lock_features,
            )

            # Capture compact Stage-1 proxy (<= overlay_proxy_max_tris) for Hausdorff checks.
            proxy_mesh = self._tmp_coarse_obj.data.copy()
            proxy_mesh.name = "_PolyGone_Stage1_Proxy"
            self._tmp_proxy_mesh = proxy_mesh
            proxy_tris = _count_mesh_tris(proxy_mesh)
            if proxy_tris > self.cfg.overlay_proxy_max_tris:
                px_obj = bpy.data.objects.new("_PolyGone_Proxy_Tmp", proxy_mesh)
                self.context.scene.collection.objects.link(px_obj)
                try:
                    proxy_tris = _apply_decimate_modifier_to_object(
                        self.context,
                        px_obj,
                        self.cfg.overlay_proxy_max_tris,
                        lock_features=self.cfg.lock_features,
                        strict_cap=True,
                    )
                    self._tmp_proxy_mesh = px_obj.data
                finally:
                    bpy.data.objects.remove(px_obj, do_unlink=True)
            self._proxy_ref_tris = proxy_tris

            self.step_index = 2
            self.fraction = 2.0 / 6.0
            return "running"

        if self.step_index == 2:
            self.stage_label = "Coarse Decimate Pass 2"
            assert self._tmp_coarse_obj is not None
            stage2_target = max(self.safe_target * 2, self.cfg.coarse_stage2_target)
            if self.topology_goal == "CLEAN_QUADS":
                stage2_target = max(self.safe_target, _MAX_QUADLOOM_INPUT_TRIS)
            elif self.mode == "ORGANIC":
                stage2_target = min(stage2_target, max(4, self.cfg.coarse_stage2_target))

            _apply_decimate_modifier_to_object(
                self.context,
                self._tmp_coarse_obj,
                stage2_target,
                lock_features=self.cfg.lock_features,
            )

            self._bm = bmesh.new()
            self._bm.from_mesh(self._tmp_coarse_obj.data)
            self._pre_remesh_bm = bmesh.new()
            if self._tmp_proxy_mesh is not None:
                self._pre_remesh_bm.from_mesh(self._tmp_proxy_mesh)

            if self._hs_scale != 1.0:
                inv_scale = 1.0 / self._hs_scale
                _scale_bmesh_coords(self._bm, inv_scale)
                _scale_bmesh_coords(self._pre_remesh_bm, inv_scale)

            # Release temporary coarse meshes before repair & remeshing.
            tmp_data = self._tmp_coarse_obj.data
            bpy.data.objects.remove(self._tmp_coarse_obj, do_unlink=True)
            self._tmp_coarse_obj = None
            if tmp_data is not None and tmp_data.users == 0:
                bpy.data.meshes.remove(tmp_data)
            self._tmp_coarse_mesh = None
            if self._tmp_proxy_mesh is not None and self._tmp_proxy_mesh.users == 0:
                bpy.data.meshes.remove(self._tmp_proxy_mesh)
            self._tmp_proxy_mesh = None
            gc.collect()

            self.step_index = 3
            self.fraction = 3.0 / 6.0
            return "running"

        if self.step_index == 3:
            self.stage_label = "Repair & Occlusion Culling"
            self._run_repair_and_cull()
            self.step_index = 4
            self.fraction = 4.0 / 6.0
            return "running"

        if self.step_index == 4:
            if self.active_quadloom_job is not None:
                self.stage_label = "Solving Clean Quads (QuadLoom)"
                if self._finalize_pending_quadloom_job():
                    return "running"
                self.step_index = 5
                self.fraction = 5.0 / 6.0
                return "running"
            self.stage_label = "Fine Topology Remesh"
            if self._run_fine_remesh_and_deviation():
                self.stage_label = "Solving Clean Quads (QuadLoom)"
                return "running"
            self.step_index = 5
            self.fraction = 5.0 / 6.0
            return "running"

        self.stage_label = "Committing Mesh"
        self._commit_and_build_report()
        self.step_index = self.stage_total
        self.fraction = 1.0
        self.stage_label = "Done"
        return "finished"

    def _launch_or_run_qem(
        self,
        pts: np.ndarray,
        tris: np.ndarray,
        target_tris: int,
        agg: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        preserve_border = bool(self.cfg.lock_features or self._org_split_done)
        if self._use_subprocess_qem:
            self.active_qem_job = SubprocessQEMJob(
                pts,
                tris,
                target_tris=target_tris,
                agg=agg,
                preserve_border=preserve_border,
            )
            return None
        return run_qem_sync_fallback(
            pts,
            tris,
            target_tris=target_tris,
            agg=agg,
            preserve_border=preserve_border,
        )

    def _build_organic_proxy_from_arrays(self, pts: np.ndarray, tris: np.ndarray) -> None:
        if len(tris) > self.cfg.overlay_proxy_max_tris:
            px_pts, px_tris = run_qem_sync_fallback(
                pts,
                tris,
                target_tris=self.cfg.overlay_proxy_max_tris,
                agg=2.0,
                preserve_border=bool(self.cfg.lock_features or self._org_split_done),
            )
            if len(px_tris) > self.cfg.overlay_proxy_max_tris:
                px_pts, px_tris = run_qem_sync_fallback(
                    px_pts,
                    px_tris,
                    target_tris=self.cfg.overlay_proxy_max_tris,
                    agg=4.0,
                    preserve_border=False,
                )
        else:
            px_pts, px_tris = pts, tris
        assert self._org_center is not None
        self._org_proxy_pts = (px_pts * self._org_diag) + self._org_center
        self._org_proxy_tris = px_tris
        self._proxy_ref_tris = int(len(px_tris))

    def _step_organic_funnel(self) -> str:
        # Poll any active subprocess QEM job non-blockingly first.
        if self.active_qem_job is not None:
            status = self.active_qem_job.poll()
            if status == "running":
                return "running"
            if status == "error":
                msg = self.active_qem_job.error_message or "Subprocess QEM failed"
                raise RuntimeError(msg)
            out_pts, out_tris = self.active_qem_job.read_result()
            self.active_qem_job = None
            if self._org_phase == "PASS1":
                self._org_work_pts = out_pts
                self._org_work_tris = out_tris
                self._build_organic_proxy_from_arrays(out_pts, out_tris)
                self._org_phase = "PASS1_DONE"
            else:
                self._org_out_pts = out_pts
                self._org_out_tris = out_tris
                self._org_phase = "PASS2_DONE"

        if self.step_index == 0:
            self.stage_label = "Coarse QEM Pass 1"
            self._ensure_backup()

            pts, tris, tri_mats, e_verts, e_flagged, kd_c, kd_m = _extract_organic_arrays(self.obj.data)
            if kd_c is not None and len(kd_c) > 0:
                finite_kd = np.isfinite(kd_c).all(axis=1) & (np.abs(kd_c).max(axis=1) < 1e30)
                if not np.all(finite_kd):
                    kd_c = kd_c[finite_kd]
                    if kd_m is not None and len(kd_m) == len(finite_kd):
                        kd_m = kd_m[finite_kd]
            self._org_kd_centroids = kd_c
            self._org_kd_mats = kd_m
            self._org_default_mat = int(tri_mats[0]) if len(tri_mats) > 0 else 0

            if len(pts) > 0:
                # Filter NaN/Inf and Blender's FLT_MAX-clamped Inf vertices (~3.4e38).
                finite_v = np.isfinite(pts).all(axis=1) & (np.abs(pts).max(axis=1) < 1e30)
                if not np.all(finite_v):
                    # Remap valid finite vertices and drop degenerate/non-finite triangles cleanly.
                    valid_idx = np.flatnonzero(finite_v)
                    if len(valid_idx) == 0:
                        pts = np.zeros((0, 3), dtype=np.float64)
                        tris = np.zeros((0, 3), dtype=np.int32)
                    else:
                        remap = np.full(len(pts), -1, dtype=np.int32)
                        remap[valid_idx] = np.arange(len(valid_idx), dtype=np.int32)
                        pts = pts[valid_idx]
                        if len(tris) > 0:
                            tri_keep = finite_v[tris[:, 0]] & finite_v[tris[:, 1]] & finite_v[tris[:, 2]]
                            tris = remap[tris[tri_keep]]
                            if len(tri_mats) == len(tri_keep):
                                tri_mats = tri_mats[tri_keep]
                        if len(e_verts) > 0:
                            e_keep = finite_v[e_verts[:, 0]] & finite_v[e_verts[:, 1]]
                            e_verts = remap[e_verts[e_keep]]
                            if len(e_flagged) == len(e_keep):
                                e_flagged = e_flagged[e_keep]

            if len(pts) > 0:
                bmin = pts.min(axis=0)
                bmax = pts.max(axis=0)
                center = 0.5 * (bmin + bmax)
                diag = float(np.linalg.norm(bmax - bmin))
                if not math.isfinite(diag) or diag <= 1e-12:
                    diag = 1.0
                scaled_pts = (pts - center) / diag
            else:
                center = np.zeros(3, dtype=np.float64)
                diag = 1.0
                scaled_pts = pts

            self._org_center = center
            self._org_diag = diag

            work_pts, work_tris, split_done = _split_crease_edges_numpy(
                scaled_pts,
                tris,
                tri_mats,
                e_verts,
                e_flagged,
                crease_angle_rad=self.cfg.crease_angle_rad,
                lock_features=self.cfg.lock_features,
            )
            self._org_split_done = split_done
            self._org_work_pts = work_pts
            self._org_work_tris = work_tris

            stage1_target = max(self.safe_target * 4, self.cfg.coarse_stage1_target)
            if len(work_tris) > stage1_target:
                self._org_phase = "PASS1"
                res = self._launch_or_run_qem(work_pts, work_tris, target_tris=stage1_target, agg=2.0)
                if res is None:
                    self.step_index = 1
                    self.fraction = 1.0 / 6.0
                    return "running"
                self._org_work_pts, self._org_work_tris = res
                self._build_organic_proxy_from_arrays(res[0], res[1])
                self._org_phase = "PASS1_DONE"
            else:
                self._build_organic_proxy_from_arrays(work_pts, work_tris)
                self._org_phase = "PASS1_DONE"

            self.step_index = 1
            self.fraction = 1.0 / 6.0
            return "running"

        if self.step_index == 1:
            self.stage_label = "Coarse QEM Pass 2"
            assert self._org_work_pts is not None and self._org_work_tris is not None
            stage2_target = max(4, int(self.cfg.coarse_stage2_target))
            if len(self._org_work_tris) > stage2_target:
                if self._org_phase != "PASS2_DONE":
                    self._org_phase = "PASS2"
                    res = self._launch_or_run_qem(
                        self._org_work_pts,
                        self._org_work_tris,
                        target_tris=stage2_target,
                        agg=4.0,
                    )
                    if res is None:
                        self.step_index = 2
                        self.fraction = 2.0 / 6.0
                        return "running"
                    self._org_out_pts, self._org_out_tris = res
                    self._org_phase = "PASS2_DONE"
            else:
                self._org_out_pts = self._org_work_pts
                self._org_out_tris = self._org_work_tris
                self._org_phase = "PASS2_DONE"

            self.step_index = 2
            self.fraction = 2.0 / 6.0
            return "running"

        if self.step_index == 2:
            self.stage_label = "Reconstructing Coarse BMesh"
            assert self._org_center is not None
            assert self._org_out_pts is not None and self._org_out_tris is not None
            assert self._org_proxy_pts is not None and self._org_proxy_tris is not None

            world_out_pts = (self._org_out_pts * self._org_diag) + self._org_center
            self._bm = _build_bmesh_from_arrays(
                world_out_pts,
                self._org_out_tris,
                weld_split_borders=self._org_split_done,
                crease_angle_rad=self.cfg.crease_angle_rad,
                kd_centroids=self._org_kd_centroids,
                kd_mats=self._org_kd_mats,
                default_mat_index=self._org_default_mat,
            )

            stage2_target = max(4, int(self.cfg.coarse_stage2_target))
            if count_bmesh_tris(self._bm) > stage2_target:
                decimate_collapse_bmesh(
                    self._bm,
                    target_tris=stage2_target,
                    lock_features=self.cfg.lock_features,
                    delimit_materials=True,
                    delimit_seams=True,
                )

            self._pre_remesh_bm = _build_bmesh_from_arrays(
                self._org_proxy_pts,
                self._org_proxy_tris,
                weld_split_borders=self._org_split_done,
                crease_angle_rad=self.cfg.crease_angle_rad,
            )
            self._proxy_bm = self._pre_remesh_bm

            # Free large NumPy arrays before QuadriFlow runs.
            self._org_work_pts = None
            self._org_work_tris = None
            self._org_proxy_pts = None
            self._org_proxy_tris = None
            self._org_out_pts = None
            self._org_out_tris = None
            self._org_kd_centroids = None
            self._org_kd_mats = None
            gc.collect()

            self.step_index = 3
            self.fraction = 3.0 / 6.0
            return "running"

        if self.step_index == 3:
            self.stage_label = "Repair & Occlusion Culling"
            self._run_repair_and_cull()
            self.step_index = 4
            self.fraction = 4.0 / 6.0
            return "running"

        if self.step_index == 4:
            self.stage_label = "Organic Quad Remesh"
            self._run_fine_remesh_and_deviation()
            self._proxy_bm = None
            self.step_index = 5
            self.fraction = 5.0 / 6.0
            return "running"

        self.stage_label = "Committing Mesh"
        self._commit_and_build_report()
        self.step_index = self.stage_total
        self.fraction = 1.0
        self.stage_label = "Done"
        return "finished"

    def step(self) -> str:
        """Execute one discrete pipeline stage or poll an active QEM worker job."""
        if self._finished:
            return "finished"
        if self._aborted or self.error is not None:
            return "error"
        if not self._object_alive():
            self.error = "Target object was deleted or lost mesh data during optimization."
            self.abort()
            return "error"

        try:
            if self._funnel_kind == "HS_DECIMATE":
                return self._step_hs_decimate_funnel()
            if self._funnel_kind == "ORGANIC":
                return self._step_organic_funnel()
            return self._step_standard()
        except Exception as exc:
            self._last_exception = exc
            self.error = f"{type(exc).__name__}: {exc}"
            self.abort()
            return "error"


def create_optimize_session(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    config: OptimizePipelineConfig | None = None,
) -> OptimizePipelineSession:
    """Create a modal-ready ``OptimizePipelineSession`` for non-blocking execution."""
    return OptimizePipelineSession(context, obj, config=config, use_subprocess_qem=True)


def _emit_progress_cb(
    progress_cb: Callable[..., Any] | None,
    stage_index: int,
    stage_total: int,
    stage_label: str,
    fraction: float,
) -> None:
    """Invoke synchronous ``progress_cb`` supporting 1-, 2-, 3-, or 4-argument signatures."""
    if progress_cb is None:
        return
    try:
        params = [
            p
            for p in inspect.signature(progress_cb).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        n_pos = len(params)
    except (TypeError, ValueError):
        n_pos = 3

    if n_pos >= 4:
        progress_cb(stage_index, stage_total, stage_label, fraction)
    elif n_pos == 2:
        progress_cb(fraction, stage_label)
    elif n_pos == 1:
        progress_cb(fraction)
    else:
        progress_cb(stage_index, stage_total, stage_label)


def run_optimize_pipeline(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    config: OptimizePipelineConfig | None = None,
    progress_cb: Callable[..., Any] | None = None,
) -> OptimizePipelineReport:
    """Run backup -> coarse funnel -> heal -> cull -> classify/remesh -> budget synchronously."""
    session = OptimizePipelineSession(
        context,
        obj,
        config=config,
        use_subprocess_qem=False,
    )
    with temporary_object_mode(obj):
        try:
            last_step = -1
            while True:
                status = session.step()
                if progress_cb is not None and session.step_index != last_step:
                    last_step = session.step_index
                    _emit_progress_cb(
                        progress_cb,
                        session.step_index,
                        session.stage_total,
                        session.stage_label,
                        session.fraction,
                    )
                if status == "finished":
                    assert session.report is not None
                    return session.report
                if status == "error":
                    if session._last_exception is not None:
                        raise session._last_exception
                    raise RuntimeError(session.error or "Optimization pipeline failed")
                if session.active_quadloom_job is not None:
                    session.active_quadloom_job.wait(timeout=0.05)
        except BaseException:
            session.abort()
            raise

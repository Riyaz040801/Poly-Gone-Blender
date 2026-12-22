"""Iterative exact triangle-budget convergence and geometric deviation metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy
from mathutils.bvhtree import BVHTree

from ._mesh_utils import (
    apply_bmesh_to_object,
    bmesh_bbox_diag,
    count_bmesh_tris,
    recentered_bmesh,
)
from .simplify import (
    SimplifyConfig,
    _run_blender_decimate_fallback,
    _run_fast_simplification,
    decimate_collapse_bmesh,
    simplify_bmesh,
)


@dataclass(frozen=True, slots=True)
class BudgetConfig:
    """Configuration for exact polygon budget convergence."""

    target_tris: int = 10000
    strict_budget: bool = False
    crease_angle_rad: float = math.radians(35.0)
    coplanar_angle_rad: float = math.radians(1.5)
    dissolve_coplanar: bool = False
    lock_features: bool = True
    aggressiveness: float = 3.0
    max_deviation_samples: int = 10000
    max_deviation_pct: float = 1.5


@dataclass(frozen=True, slots=True)
class DeviationMetrics:
    """Bidirectional surface deviation relative to bounding-box diagonal."""

    mean_error_pct: float
    rms_error_pct: float
    max_error_pct: float


@dataclass(frozen=True, slots=True)
class BudgetResult:
    """Output summary from budget-enforced simplification."""

    initial_tris: int
    final_tris: int
    target_tris: int
    budget_met: bool
    passes_run: int
    features_relaxed: bool
    deviation: DeviationMetrics


def compute_deviation_metrics(
    ref_bm: bmesh.types.BMesh,
    out_bm: bmesh.types.BMesh,
    max_samples: int = 10000,
) -> DeviationMetrics:
    """Measure bidirectional surface drift (vertices + face centroids) normalized by bbox diagonal (%)."""
    if not ref_bm.faces or not out_bm.faces or not out_bm.verts:
        return DeviationMetrics(0.0, 0.0, 0.0)

    diag = bmesh_bbox_diag(ref_bm)
    if diag <= 1e-12:
        return DeviationMetrics(0.0, 0.0, 0.0)

    ref_bm.verts.ensure_lookup_table()
    ref_bm.faces.ensure_lookup_table()
    out_bm.verts.ensure_lookup_table()
    out_bm.faces.ensure_lookup_table()

    bvh_eps = max(1e-9, diag * 1e-6)
    ref_bvh: BVHTree | None = None
    out_bvh: BVHTree | None = None
    try:
        ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=bvh_eps)
        out_bvh = BVHTree.FromBMesh(out_bm, epsilon=bvh_eps)

        distances: list[float] = []
        half_samples = max(1, int(max_samples) // 2)

        out_verts = out_bm.verts
        step_ov = max(1, len(out_verts) // half_samples)
        for idx in range(0, len(out_verts), step_ov):
            _, _, _, dist = ref_bvh.find_nearest(out_verts[idx].co)
            if dist is not None and math.isfinite(dist):
                distances.append(dist)

        out_faces = out_bm.faces
        step_of = max(1, len(out_faces) // half_samples)
        for idx in range(0, len(out_faces), step_of):
            face = out_faces[idx]
            # Concave >4-gons (e.g. dissolved holed plates) place calc_center_median() in empty hole space.
            if len(face.verts) > 4:
                continue
            _, _, _, dist = ref_bvh.find_nearest(face.calc_center_median())
            if dist is not None and math.isfinite(dist):
                distances.append(dist)

        ref_verts = ref_bm.verts
        step_rv = max(1, len(ref_verts) // half_samples)
        for idx in range(0, len(ref_verts), step_rv):
            _, _, _, dist = out_bvh.find_nearest(ref_verts[idx].co)
            if dist is not None and math.isfinite(dist):
                distances.append(dist)

        ref_faces = ref_bm.faces
        step_rf = max(1, len(ref_faces) // half_samples)
        for idx in range(0, len(ref_faces), step_rf):
            face = ref_faces[idx]
            if len(face.verts) > 4:
                continue
            _, _, _, dist = out_bvh.find_nearest(face.calc_center_median())
            if dist is not None and math.isfinite(dist):
                distances.append(dist)

        if not distances:
            return DeviationMetrics(0.0, 0.0, 0.0)

        n = len(distances)
        mean_d = sum(distances) / n
        rms_d = math.sqrt(sum(d * d for d in distances) / n)
        max_d = max(distances)

        scale = 100.0 / diag
        return DeviationMetrics(
            mean_error_pct=mean_d * scale,
            rms_error_pct=rms_d * scale,
            max_error_pct=max_d * scale,
        )
    finally:
        if ref_bvh is not None:
            del ref_bvh
        if out_bvh is not None:
            del out_bvh


def _copy_bmesh_into(src_bm: bmesh.types.BMesh, dst_bm: bmesh.types.BMesh) -> None:
    """Replace ``dst_bm`` geometry with a clean copy of ``src_bm``."""
    dst_bm.clear()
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


def _relax_minor_interior_sharps(bm: bmesh.types.BMesh, max_angle_rad: float) -> None:
    """Smooth minor non-seam, same-material interior edges below ``max_angle_rad``."""
    bm.edges.ensure_lookup_table()
    bm.normal_update()
    for edge in bm.edges:
        if len(edge.link_faces) != 2 or edge.seam or not edge.is_contiguous:
            continue
        f0, f1 = edge.link_faces[0], edge.link_faces[1]
        if f0.material_index != f1.material_index:
            continue
        n0, n1 = f0.normal, f1.normal
        if n0.length > 0.0 and n1.length > 0.0 and n0.angle(n1, 0.0) < max_angle_rad:
            edge.smooth = True


def enforce_triangle_budget(bm: bmesh.types.BMesh, config: BudgetConfig | None = None) -> BudgetResult:
    """Simplify ``bm`` in place to meet ``config.target_tris`` while guarding silhouette drift."""
    cfg = config or BudgetConfig()
    safe_target = max(1, cfg.target_tris)
    initial_tris = count_bmesh_tris(bm)
    if initial_tris == 0:
        return BudgetResult(0, 0, safe_target, True, 0, False, DeviationMetrics(0.0, 0.0, 0.0))

    if initial_tris <= safe_target:
        return BudgetResult(
            initial_tris=initial_tris,
            final_tris=initial_tris,
            target_tris=safe_target,
            budget_met=True,
            passes_run=0,
            features_relaxed=False,
            deviation=DeviationMetrics(0.0, 0.0, 0.0),
        )

    with recentered_bmesh(bm):
        ref_bm = bm.copy()
        best_bm: bmesh.types.BMesh | None = None
        cand_bm: bmesh.types.BMesh | None = None
        try:
            ref_bm.verts.ensure_lookup_table()
            ref_bm.faces.ensure_lookup_table()

            passes = 1
            features_relaxed = False

            # Tier 1: Strict feature-locked simplification (preserves SHARP, SEAM, MATERIAL, boundaries).
            simplify_bmesh(
                bm,
                SimplifyConfig(
                    target_tris=safe_target,
                    crease_angle_rad=cfg.crease_angle_rad,
                    coplanar_angle_rad=cfg.coplanar_angle_rad,
                    dissolve_coplanar=cfg.dissolve_coplanar,
                    lock_features=cfg.lock_features,
                    aggressiveness=cfg.aggressiveness,
                ),
            )

            best_tris = count_bmesh_tris(bm)
            best_dev = compute_deviation_metrics(ref_bm, bm, max_samples=cfg.max_deviation_samples)

            # Tier 2: Safe relaxation when strict_budget is enabled and Tier 1 stopped above budget.
            # Never disable boundary, circular-hole seam, or material locks.
            if cfg.strict_budget and best_tris > safe_target:
                best_bm = bm.copy()
                tier_angles = (
                    min(cfg.crease_angle_rad, math.radians(35.0)),
                    max(cfg.crease_angle_rad, math.radians(50.0)),
                )
                for tier_angle in tier_angles:
                    if best_tris <= safe_target:
                        break
                    cand_bm = best_bm.copy()
                    try:
                        _relax_minor_interior_sharps(cand_bm, tier_angle)
                        used_decimate = False
                        if safe_target >= 4 and getattr(bpy.context, "scene", None) is not None:
                            used_decimate = decimate_collapse_bmesh(
                                cand_bm,
                                target_tris=safe_target,
                                lock_features=True,
                                delimit_materials=True,
                                delimit_seams=True,
                            )
                        if not used_decimate:
                            used_fast = _run_fast_simplification(
                                cand_bm,
                                target_tris=safe_target,
                                lock_features=True,
                                crease_angle_rad=tier_angle,
                                coplanar_angle_rad=cfg.coplanar_angle_rad,
                                agg=min(6.0, cfg.aggressiveness + 1.5),
                            )
                            if not used_fast:
                                _run_blender_decimate_fallback(
                                    cand_bm,
                                    target_tris=safe_target,
                                    lock_features=True,
                                )

                        passes += 1
                        cand_tris = count_bmesh_tris(cand_bm)
                        cand_dev = compute_deviation_metrics(
                            ref_bm,
                            cand_bm,
                            max_samples=cfg.max_deviation_samples,
                        )

                        # Abort relaxation if Hausdorff max error exceeds structural guardrail.
                        if cfg.max_deviation_pct > 0.0 and cand_dev.max_error_pct > cfg.max_deviation_pct:
                            break

                        if cand_tris < best_tris:
                            best_bm.free()
                            best_bm = cand_bm.copy()
                            best_tris = cand_tris
                            best_dev = cand_dev
                            features_relaxed = True
                    finally:
                        if cand_bm is not None:
                            cand_bm.free()
                            cand_bm = None

                if features_relaxed and best_bm is not None:
                    _copy_bmesh_into(best_bm, bm)

            return BudgetResult(
                initial_tris=initial_tris,
                final_tris=best_tris,
                target_tris=safe_target,
                budget_met=(best_tris <= safe_target),
                passes_run=passes,
                features_relaxed=features_relaxed,
                deviation=best_dev,
            )
        finally:
            if cand_bm is not None:
                cand_bm.free()
            if best_bm is not None:
                best_bm.free()
            ref_bm.free()


def optimize_mesh_budget_object(
    obj: bpy.types.Object,
    config: BudgetConfig | None = None,
) -> BudgetResult:
    """Enforce exact triangle budget on a Blender MESH object in place."""
    return apply_bmesh_to_object(obj, lambda bm: enforce_triangle_budget(bm, config=config))

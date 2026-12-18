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
from .simplify import SimplifyConfig, _run_blender_decimate_fallback, simplify_bmesh


@dataclass(frozen=True, slots=True)
class BudgetConfig:
    """Configuration for exact polygon budget convergence."""

    target_tris: int = 10000
    strict_budget: bool = True
    crease_angle_rad: float = math.radians(35.0)
    coplanar_angle_rad: float = math.radians(1.5)
    dissolve_coplanar: bool = True
    lock_features: bool = True
    aggressiveness: float = 7.0
    max_deviation_samples: int = 2000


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
    max_samples: int = 2000,
) -> DeviationMetrics:
    """Measure surface drift between ``ref_bm`` and ``out_bm`` normalized by bbox diagonal (%)."""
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
    ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=bvh_eps)
    out_bvh = BVHTree.FromBMesh(out_bm, epsilon=bvh_eps)

    distances: list[float] = []

    out_verts = out_bm.verts
    step_out = max(1, len(out_verts) // max_samples)
    for idx in range(0, len(out_verts), step_out):
        _, _, _, dist = ref_bvh.find_nearest(out_verts[idx].co)
        if dist is not None and math.isfinite(dist):
            distances.append(dist)

    ref_verts = ref_bm.verts
    step_ref = max(1, len(ref_verts) // max_samples)
    for idx in range(0, len(ref_verts), step_ref):
        _, _, _, dist = out_bvh.find_nearest(ref_verts[idx].co)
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


def enforce_triangle_budget(bm: bmesh.types.BMesh, config: BudgetConfig | None = None) -> BudgetResult:
    """Simplify ``bm`` in place to meet ``config.target_tris`` while tracking shape drift."""
    cfg = config or BudgetConfig()
    safe_target = max(1, cfg.target_tris)
    initial_tris = count_bmesh_tris(bm)
    if initial_tris == 0:
        return BudgetResult(0, 0, safe_target, True, 0, False, DeviationMetrics(0.0, 0.0, 0.0))

    with recentered_bmesh(bm):
        ref_bm = bm.copy()
        try:
            ref_bm.verts.ensure_lookup_table()
            ref_bm.faces.ensure_lookup_table()

            passes = 1
            features_relaxed = False

            # Pass 1: Feature-locked simplification (dissolve coplanar + lock creases).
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

            current_tris = count_bmesh_tris(bm)

            # Pass 2+: If strict budget is enabled and locked borders blocked reaching target_tris,
            # progressively relax border locking and step up aggressiveness until target is met.
            if cfg.strict_budget and current_tris > safe_target:
                features_relaxed = True
                agg_schedule = (cfg.aggressiveness, min(10.0, cfg.aggressiveness + 2.0), 10.0)
                for agg_val in agg_schedule:
                    if current_tris <= safe_target:
                        break
                    passes += 1
                    simplify_bmesh(
                        bm,
                        SimplifyConfig(
                            target_tris=safe_target,
                            crease_angle_rad=cfg.crease_angle_rad,
                            coplanar_angle_rad=cfg.coplanar_angle_rad,
                            dissolve_coplanar=False,
                            lock_features=False,
                            aggressiveness=agg_val,
                        ),
                    )
                    current_tris = count_bmesh_tris(bm)

                # Final exact guarantee via Blender C-level Decimate / edge collapse.
                if current_tris > safe_target:
                    passes += 1
                    _run_blender_decimate_fallback(bm, target_tris=safe_target, lock_features=False)
                    current_tris = count_bmesh_tris(bm)

            deviation = compute_deviation_metrics(ref_bm, bm, max_samples=cfg.max_deviation_samples)
            return BudgetResult(
                initial_tris=initial_tris,
                final_tris=current_tris,
                target_tris=safe_target,
                budget_met=(current_tris <= safe_target),
                passes_run=passes,
                features_relaxed=features_relaxed,
                deviation=deviation,
            )
        finally:
            ref_bm.free()


def optimize_mesh_budget_object(
    obj: bpy.types.Object,
    config: BudgetConfig | None = None,
) -> BudgetResult:
    """Enforce exact triangle budget on a Blender MESH object in place."""
    return apply_bmesh_to_object(obj, lambda bm: enforce_triangle_budget(bm, config=config))

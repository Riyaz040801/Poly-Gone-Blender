"""Batch optimization and backup restoration across selected or collection mesh objects."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Iterable

import bpy
import numpy as np

from .runner import (
    BACKUP_COLLECTION_NAME,
    SOURCE_PROP_KEY,
    OptimizePipelineConfig,
    OptimizePipelineReport,
    restore_original_object,
    run_optimize_pipeline,
)

_BACKUP_NAME_SUFFIX = "_PG_Backup"
_SPLIT_COLLECTION_PROP_KEY = "poly_gone_split_collection"
_ENGINE_OVERRIDE_PROP_KEY = "poly_gone_engine_override"
_OFF_ORIGIN_PROP_KEY = "poly_gone_off_origin_part"
_VALID_SCOPES = frozenset({"SELECTED", "COLLECTION"})
_VALID_BUDGET_MODES = frozenset({"PER_OBJECT", "TOTAL_BUDGET"})
_VALID_ENGINE_OVERRIDES = frozenset({"HARD_SURFACE", "ORGANIC"})


@dataclass(frozen=True, slots=True)
class BatchOptimizeReport:
    """Aggregated diagnostic summary for a multi-object optimization batch."""

    total_objects: int
    succeeded: int
    skipped: int
    failed: int
    total_initial_tris: int
    total_final_tris: int
    object_reports: list[OptimizePipelineReport] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)
    budget_allocation_mode: str = "PER_OBJECT"
    allocated_budgets: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchRestoreReport:
    """Aggregated diagnostic summary for a multi-object backup restoration batch."""

    total_objects: int
    restored: int
    skipped: int
    failed: int
    errors: list[tuple[str, str]] = field(default_factory=list)


def _is_backup_object(obj: bpy.types.Object) -> bool:
    """Return True when ``obj`` is a Poly Gone backup or hidden split source."""
    try:
        if obj.get(SOURCE_PROP_KEY) is not None:
            return True
        if obj.get(_SPLIT_COLLECTION_PROP_KEY) is not None:
            return True
    except Exception:
        pass
    if obj.name.endswith(_BACKUP_NAME_SUFFIX):
        return True
    for col in getattr(obj, "users_collection", ()):
        if getattr(col, "name", "") == BACKUP_COLLECTION_NAME:
            return True
    return False


def _is_valid_target_mesh(obj: bpy.types.Object | None) -> bool:
    """Return True when ``obj`` is a non-backup MESH object with mesh data."""
    if obj is None:
        return False
    if getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return False
    return not _is_backup_object(obj)


def _object_identity(obj: bpy.types.Object) -> int:
    as_ptr = getattr(obj, "as_pointer", None)
    if callable(as_ptr):
        return int(as_ptr())
    return id(obj)


def collect_target_mesh_objects(
    context: bpy.types.Context,
    scope: str = "SELECTED",
    collection: bpy.types.Collection | None = None,
) -> list[bpy.types.Object]:
    """Collect deduplicated target ``MESH`` objects from selection or a collection."""
    scope_key = scope.upper()
    if scope_key not in _VALID_SCOPES:
        raise ValueError(f"Unsupported batch scope {scope!r}; expected one of {sorted(_VALID_SCOPES)}")

    if scope_key == "SELECTED":
        candidates = getattr(context, "selected_objects", None) or ()
    else:
        if collection is None:
            return []
        candidates = getattr(collection, "all_objects", None)
        if candidates is None:
            candidates = getattr(collection, "objects", ())

    targets: list[bpy.types.Object] = []
    seen_ids: set[int] = set()
    for obj in candidates:
        if not _is_valid_target_mesh(obj):
            continue
        ident = _object_identity(obj)
        if ident in seen_ids:
            continue
        seen_ids.add(ident)
        targets.append(obj)
    return targets


def _count_object_tris(obj: bpy.types.Object) -> int:
    """Estimate triangulated triangle count for ``obj`` without building a BMesh."""
    mesh = getattr(obj, "data", None)
    if mesh is None:
        return 0
    polys = getattr(mesh, "polygons", None)
    if polys is None:
        return 0
    n_p = len(polys)
    if n_p == 0:
        return 0
    if hasattr(polys, "foreach_get"):
        totals = np.empty(n_p, dtype=np.int32)
        polys.foreach_get("loop_total", totals)
        return int(np.maximum(1, totals - 2).sum())
    return sum(max(1, len(getattr(p, "vertices", ())) - 2) for p in polys)


def allocate_proportional_budgets(
    part_tris: list[int],
    total_budget: int,
    min_per_part: int = 12,
) -> list[int]:
    """Split ``total_budget`` across parts proportionally to ``part_tris``.

    Applies ``max(min_per_part, round(total_budget * (t / total_tris)))`` (clamping
    ``min_per_part`` down only when ``total_budget < min_per_part * len(part_tris)``)
    and adjusts the largest parts so the sum matches ``total_budget`` closely.
    """
    n = len(part_tris)
    if n == 0:
        return []
    budget = max(1, int(total_budget))
    if n == 1:
        return [budget]

    eff_min = min(max(1, int(min_per_part)), max(1, budget // n))
    clean_tris = [max(0, int(t)) for t in part_tris]
    total_tris = sum(clean_tris)

    if total_tris <= 0:
        base = max(eff_min, budget // n)
        allocs = [base] * n
    else:
        allocs = [max(eff_min, round(budget * (t / total_tris))) for t in clean_tris]

    # Sort part indices largest-first so rounding adjustments affect major parts minimally.
    order = sorted(range(n), key=lambda i: (clean_tris[i], allocs[i]), reverse=True)
    diff = budget - sum(allocs)

    if diff > 0:
        q, rem = divmod(diff, n)
        if q > 0:
            for i in range(n):
                allocs[i] += q
        for idx in order[:rem]:
            allocs[idx] += 1
    elif diff < 0:
        excess = -diff
        for idx in order:
            if excess <= 0:
                break
            headroom = allocs[idx] - eff_min
            if headroom > 0:
                take = min(headroom, excess)
                allocs[idx] -= take
                excess -= take

    return allocs


def _build_per_object_config(
    obj: bpy.types.Object,
    base_cfg: OptimizePipelineConfig,
    target_tris: int,
    honor_engine_override: bool,
) -> OptimizePipelineConfig:
    """Build per-object ``OptimizePipelineConfig`` honoring overrides and off-origin guards."""
    updates: dict[str, object] = {}
    if target_tris != base_cfg.target_tris:
        updates["target_tris"] = max(1, int(target_tris))

    get_fn = getattr(obj, "get", None)
    if callable(get_fn):
        if honor_engine_override:
            override = get_fn(_ENGINE_OVERRIDE_PROP_KEY)
            if isinstance(override, str):
                override_key = override.upper()
                if override_key in _VALID_ENGINE_OVERRIDES and override_key != base_cfg.engine_mode:
                    updates["engine_mode"] = override_key

        if bool(get_fn(_OFF_ORIGIN_PROP_KEY, False)):
            if base_cfg.symmetry_x or base_cfg.symmetry_y or base_cfg.symmetry_z:
                updates["symmetry_x"] = False
                updates["symmetry_y"] = False
                updates["symmetry_z"] = False

    return replace(base_cfg, **updates) if updates else base_cfg


def run_batch_optimize(
    context: bpy.types.Context,
    objects: Iterable[bpy.types.Object],
    config: OptimizePipelineConfig | None = None,
    budget_allocation_mode: str = "PER_OBJECT",
    honor_engine_override: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> BatchOptimizeReport:
    """Optimize each target mesh object independently, recording failures without aborting."""
    obj_list = list(objects)
    cfg = config or OptimizePipelineConfig()
    alloc_mode = budget_allocation_mode.upper()
    if alloc_mode not in _VALID_BUDGET_MODES:
        raise ValueError(
            f"Unsupported budget_allocation_mode {budget_allocation_mode!r}; "
            f"expected one of {sorted(_VALID_BUDGET_MODES)}"
        )

    valid_targets = [obj for obj in obj_list if _is_valid_target_mesh(obj)]
    skipped = len(obj_list) - len(valid_targets)

    allocated_budgets: dict[str, int] = {}
    if alloc_mode == "TOTAL_BUDGET" and valid_targets:
        part_tris = [_count_object_tris(obj) for obj in valid_targets]
        per_part_budgets = allocate_proportional_budgets(part_tris, cfg.target_tris, min_per_part=12)
    else:
        per_part_budgets = [max(1, int(cfg.target_tris))] * len(valid_targets)

    succeeded = 0
    failed = 0
    total_initial_tris = 0
    total_final_tris = 0
    object_reports: list[OptimizePipelineReport] = []
    errors: list[tuple[str, str]] = []
    total_valid = len(valid_targets)

    for idx, (obj, part_budget) in enumerate(zip(valid_targets, per_part_budgets)):
        obj_name = getattr(obj, "name", "<unknown>")
        allocated_budgets[obj_name] = part_budget
        if progress_cb is not None:
            progress_cb(idx, total_valid, obj_name)

        part_cfg = _build_per_object_config(obj, cfg, part_budget, honor_engine_override)
        try:
            report = run_optimize_pipeline(context, obj, part_cfg)
        except Exception as exc:
            failed += 1
            errors.append((obj_name, f"{type(exc).__name__}: {exc}"))
        else:
            succeeded += 1
            total_initial_tris += report.initial_tris
            total_final_tris += report.final_tris
            object_reports.append(report)

    if progress_cb is not None:
        progress_cb(total_valid, total_valid, "Done")

    return BatchOptimizeReport(
        total_objects=len(obj_list),
        succeeded=succeeded,
        skipped=skipped,
        failed=failed,
        total_initial_tris=total_initial_tris,
        total_final_tris=total_final_tris,
        object_reports=object_reports,
        errors=errors,
        budget_allocation_mode=alloc_mode,
        allocated_budgets=allocated_budgets,
    )


def run_batch_restore(
    context: bpy.types.Context,
    objects: Iterable[bpy.types.Object],
) -> BatchRestoreReport:
    """Restore recorded Poly Gone backups for ``objects`` and return structured summary."""
    obj_list = list(objects)
    restored = 0
    skipped = 0
    failed = 0
    errors: list[tuple[str, str]] = []
    seen_ids: set[int] = set()

    for obj in obj_list:
        if not _is_valid_target_mesh(obj):
            skipped += 1
            continue
        ident = _object_identity(obj)
        if ident in seen_ids:
            skipped += 1
            continue
        seen_ids.add(ident)
        obj_name = getattr(obj, "name", "<unknown>")
        try:
            if restore_original_object(context, obj, remove_backup=True):
                restored += 1
            else:
                skipped += 1
        except Exception as exc:
            failed += 1
            errors.append((obj_name, f"{type(exc).__name__}: {exc}"))

    return BatchRestoreReport(
        total_objects=len(obj_list),
        restored=restored,
        skipped=skipped,
        failed=failed,
        errors=errors,
    )


def restore_batch_backups(
    context: bpy.types.Context,
    objects: Iterable[bpy.types.Object],
) -> int:
    """Restore recorded Poly Gone backups for ``objects`` and return count restored."""
    return run_batch_restore(context, objects).restored

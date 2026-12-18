"""Batch optimization and backup restoration across selected or collection mesh objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import bpy

from .runner import (
    BACKUP_COLLECTION_NAME,
    SOURCE_PROP_KEY,
    OptimizePipelineConfig,
    OptimizePipelineReport,
    restore_original_object,
    run_optimize_pipeline,
)

_BACKUP_NAME_SUFFIX = "_PG_Backup"
_VALID_SCOPES = frozenset({"SELECTED", "COLLECTION"})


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


def _is_backup_object(obj: bpy.types.Object) -> bool:
    """Return True when ``obj`` is a Poly Gone backup snapshot that must never be processed."""
    try:
        if obj.get(SOURCE_PROP_KEY) is not None:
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


def run_batch_optimize(
    context: bpy.types.Context,
    objects: Iterable[bpy.types.Object],
    config: OptimizePipelineConfig | None = None,
) -> BatchOptimizeReport:
    """Optimize each target mesh object independently, recording failures without aborting."""
    obj_list = list(objects)
    cfg = config or OptimizePipelineConfig()

    succeeded = 0
    skipped = 0
    failed = 0
    total_initial_tris = 0
    total_final_tris = 0
    object_reports: list[OptimizePipelineReport] = []
    errors: list[tuple[str, str]] = []

    for obj in obj_list:
        if not _is_valid_target_mesh(obj):
            skipped += 1
            continue

        obj_name = getattr(obj, "name", "<unknown>")
        try:
            report = run_optimize_pipeline(context, obj, cfg)
        except Exception as exc:
            failed += 1
            errors.append((obj_name, f"{type(exc).__name__}: {exc}"))
        else:
            succeeded += 1
            total_initial_tris += report.initial_tris
            total_final_tris += report.final_tris
            object_reports.append(report)

    return BatchOptimizeReport(
        total_objects=len(obj_list),
        succeeded=succeeded,
        skipped=skipped,
        failed=failed,
        total_initial_tris=total_initial_tris,
        total_final_tris=total_final_tris,
        object_reports=object_reports,
        errors=errors,
    )


def restore_batch_backups(
    context: bpy.types.Context,
    objects: Iterable[bpy.types.Object],
) -> int:
    """Restore recorded Poly Gone backups for ``objects`` and return count restored."""
    restored = 0
    seen_ids: set[int] = set()
    for obj in objects:
        if not _is_valid_target_mesh(obj):
            continue
        ident = _object_identity(obj)
        if ident in seen_ids:
            continue
        seen_ids.add(ident)
        try:
            if restore_original_object(context, obj, remove_backup=True):
                restored += 1
        except Exception:
            continue
    return restored

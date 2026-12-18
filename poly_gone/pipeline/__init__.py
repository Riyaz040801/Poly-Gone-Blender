"""High-level Poly Gone pipeline orchestration, presets, and non-destructive history."""

from .runner import (
    BACKUP_COLLECTION_NAME,
    BACKUP_PROP_KEY,
    SOURCE_PROP_KEY,
    OptimizePipelineConfig,
    OptimizePipelineReport,
    backup_original_object,
    restore_original_object,
    run_optimize_pipeline,
)

__all__ = [
    "BACKUP_COLLECTION_NAME",
    "BACKUP_PROP_KEY",
    "SOURCE_PROP_KEY",
    "OptimizePipelineConfig",
    "OptimizePipelineReport",
    "backup_original_object",
    "restore_original_object",
    "run_optimize_pipeline",
]

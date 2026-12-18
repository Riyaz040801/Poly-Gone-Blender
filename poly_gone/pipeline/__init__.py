"""High-level Poly Gone pipeline orchestration, solver backends, and non-destructive history."""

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
from .solver_backends import (
    OrganicSolverConfig,
    OrganicSolverResult,
    solve_organic_quads,
)

__all__ = [
    "BACKUP_COLLECTION_NAME",
    "BACKUP_PROP_KEY",
    "SOURCE_PROP_KEY",
    "OptimizePipelineConfig",
    "OptimizePipelineReport",
    "OrganicSolverConfig",
    "OrganicSolverResult",
    "backup_original_object",
    "restore_original_object",
    "run_optimize_pipeline",
    "solve_organic_quads",
]

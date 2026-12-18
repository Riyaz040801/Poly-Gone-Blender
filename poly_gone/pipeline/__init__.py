"""High-level Poly Gone pipeline orchestration, presets, batching, solver backends, and history."""

from .batch import (
    BatchOptimizeReport,
    collect_target_mesh_objects,
    restore_batch_backups,
    run_batch_optimize,
)
from .presets import (
    PRESETS,
    PRESET_ENUM_ITEMS,
    PresetProfile,
    apply_preset_to_settings,
    build_pipeline_config_from_settings,
    export_settings_json,
    import_settings_json,
)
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
    "PRESETS",
    "PRESET_ENUM_ITEMS",
    "SOURCE_PROP_KEY",
    "BatchOptimizeReport",
    "OptimizePipelineConfig",
    "OptimizePipelineReport",
    "OrganicSolverConfig",
    "OrganicSolverResult",
    "PresetProfile",
    "apply_preset_to_settings",
    "backup_original_object",
    "build_pipeline_config_from_settings",
    "collect_target_mesh_objects",
    "export_settings_json",
    "import_settings_json",
    "restore_batch_backups",
    "restore_original_object",
    "run_batch_optimize",
    "run_optimize_pipeline",
    "solve_organic_quads",
]

"""Core geometry analysis, healing, occlusion culling, simplification, and budget modules."""

from .audit import MeshAuditReport, audit_mesh
from .budget import (
    BudgetConfig,
    BudgetResult,
    DeviationMetrics,
    compute_deviation_metrics,
    enforce_triangle_budget,
    optimize_mesh_budget_object,
)
from .occlusion import (
    OcclusionConfig,
    OcclusionReport,
    cull_occluded_bmesh,
    cull_occluded_object,
)
from .repair import (
    RepairConfig,
    RepairReport,
    repair_bmesh,
    repair_mesh_object,
)
from .simplify import (
    SimplifyConfig,
    SimplifyReport,
    simplify_bmesh,
)

__all__ = [
    "BudgetConfig",
    "BudgetResult",
    "DeviationMetrics",
    "MeshAuditReport",
    "OcclusionConfig",
    "OcclusionReport",
    "RepairConfig",
    "RepairReport",
    "SimplifyConfig",
    "SimplifyReport",
    "audit_mesh",
    "compute_deviation_metrics",
    "cull_occluded_bmesh",
    "cull_occluded_object",
    "enforce_triangle_budget",
    "optimize_mesh_budget_object",
    "repair_bmesh",
    "repair_mesh_object",
    "simplify_bmesh",
]

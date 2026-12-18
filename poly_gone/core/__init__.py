"""Core geometry analysis, healing, occlusion culling, classification, remeshing, and budget modules."""

from .audit import MeshAuditReport, audit_mesh
from .budget import (
    BudgetConfig,
    BudgetResult,
    DeviationMetrics,
    compute_deviation_metrics,
    enforce_triangle_budget,
    optimize_mesh_budget_object,
)
from .classify import (
    ClassifyConfig,
    MeshZoneClassification,
    classify_bmesh,
)
from .occlusion import (
    OcclusionConfig,
    OcclusionReport,
    cull_occluded_bmesh,
    cull_occluded_object,
)
from .remesh_hardsurface import (
    HardSurfaceConfig,
    HardSurfaceReport,
    remesh_hardsurface_bmesh,
    remesh_hardsurface_object,
)
from .remesh_organic import (
    OrganicRemeshConfig,
    OrganicRemeshReport,
    remesh_organic_bmesh,
    remesh_organic_object,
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
from .symmetry import (
    SymmetryConfig,
    SymmetryReport,
    bisect_for_symmetry,
    has_any_axis,
    mirror_and_weld_symmetry,
)

__all__ = [
    "BudgetConfig",
    "BudgetResult",
    "ClassifyConfig",
    "DeviationMetrics",
    "HardSurfaceConfig",
    "HardSurfaceReport",
    "MeshAuditReport",
    "MeshZoneClassification",
    "OcclusionConfig",
    "OcclusionReport",
    "OrganicRemeshConfig",
    "OrganicRemeshReport",
    "RepairConfig",
    "RepairReport",
    "SimplifyConfig",
    "SimplifyReport",
    "SymmetryConfig",
    "SymmetryReport",
    "audit_mesh",
    "bisect_for_symmetry",
    "classify_bmesh",
    "compute_deviation_metrics",
    "cull_occluded_bmesh",
    "cull_occluded_object",
    "enforce_triangle_budget",
    "has_any_axis",
    "mirror_and_weld_symmetry",
    "optimize_mesh_budget_object",
    "remesh_hardsurface_bmesh",
    "remesh_hardsurface_object",
    "remesh_organic_bmesh",
    "remesh_organic_object",
    "repair_bmesh",
    "repair_mesh_object",
    "simplify_bmesh",
]

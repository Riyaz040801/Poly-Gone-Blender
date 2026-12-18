"""Core geometry analysis, healing, simplification, and remeshing modules."""

from .audit import MeshAuditReport, audit_mesh

__all__ = ["MeshAuditReport", "audit_mesh"]

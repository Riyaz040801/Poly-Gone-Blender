"""Fast mesh diagnostic audit for topology, integrity, features, and occlusion risk."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy

from ._mesh_utils import (
    bmesh_bbox_diag,
    collect_face_islands,
    compute_face_visibility,
    face_area_epsilon,
    recentered_bmesh,
)


@dataclass(frozen=True, slots=True)
class MeshAuditReport:
    """Structured diagnostic report produced for a single mesh object."""

    object_name: str
    vertex_count: int
    edge_count: int
    face_count: int
    tri_count: int
    pure_tri_faces: int
    quad_faces: int
    ngon_faces: int
    quad_ratio: float
    non_manifold_edges: int
    boundary_edges: int
    loose_verts: int
    island_count: int
    degenerate_faces: int
    e_poles: int
    high_poles: int
    sharp_edges: int
    coplanar_redundant_edges: int
    estimated_occluded_ratio: float
    recommended_mode: str
    health_score: int


def _estimate_occluded_ratio(
    bm: bmesh.types.BMesh,
    diag: float,
    max_sampled_faces: int = 1200,
) -> float:
    """Estimate fraction of faces hidden inside outer shells via outward BVH raycasts."""
    if len(bm.faces) < 4:
        return 0.0
    _, sampled, occluded = compute_face_visibility(
        bm,
        diag=diag,
        max_sampled_faces=max_sampled_faces,
        min_hemisphere_dot=0.05,
    )
    return (occluded / sampled) if sampled > 0 else 0.0


def _classify_recommended_mode(
    sharp_ratio: float,
    coplanar_ratio: float,
    quad_ratio: float,
    non_manifold_edges: int,
) -> str:
    """Suggest the best Poly Gone pipeline mode from structural signals."""
    if non_manifold_edges > 0:
        return "HYBRID_AUTO"
    if sharp_ratio >= 0.08 or coplanar_ratio >= 0.35:
        return "HARD_SURFACE"
    if quad_ratio < 0.75 and sharp_ratio < 0.03:
        return "ORGANIC"
    return "HYBRID_AUTO"


def _compute_health_score(
    edge_count: int,
    face_count: int,
    quad_ratio: float,
    non_manifold_edges: int,
    loose_verts: int,
    degenerate_faces: int,
    coplanar_ratio: float,
    occluded_ratio: float,
    high_pole_ratio: float,
) -> int:
    """Compute a 0-100 topology health score (100 = clean, efficient, manifold)."""
    if face_count == 0:
        if edge_count == 0 and loose_verts == 0:
            return 100
        wire_penalty = min(60.0, non_manifold_edges * 15.0 + loose_verts * 5.0)
        return max(0, int(round(100.0 - wire_penalty)))

    penalty = 0.0
    penalty += min(30.0, (non_manifold_edges / max(1, face_count)) * 300.0)
    penalty += min(15.0, (degenerate_faces / max(1, face_count)) * 200.0)
    penalty += min(20.0, occluded_ratio * 35.0)
    penalty += min(15.0, coplanar_ratio * 22.0)
    penalty += min(12.0, (1.0 - quad_ratio) * 15.0)
    penalty += min(8.0, high_pole_ratio * 120.0)
    return max(0, min(100, int(round(100.0 - penalty))))


def audit_mesh(
    obj: bpy.types.Object,
    crease_angle_rad: float = math.radians(35.0),
    coplanar_angle_rad: float = math.radians(2.0),
) -> MeshAuditReport:
    """Run a non-destructive diagnostic audit on a Blender MESH object."""
    if obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {obj.type!r}")

    if obj.mode == "EDIT":
        obj.update_from_editmode()

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        with recentered_bmesh(bm):
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.normal_update()

            for i, face in enumerate(bm.faces):
                face.index = i

            vertex_count = len(bm.verts)
            edge_count = len(bm.edges)
            face_count = len(bm.faces)

            pure_tri_faces = 0
            quad_faces = 0
            ngon_faces = 0
            tri_count = 0
            degenerate_faces = 0

            diag = bmesh_bbox_diag(bm)
            area_eps = face_area_epsilon(diag)

            for face in bm.faces:
                n_verts = len(face.verts)
                if n_verts == 3:
                    pure_tri_faces += 1
                    tri_count += 1
                elif n_verts == 4:
                    quad_faces += 1
                    tri_count += 2
                else:
                    ngon_faces += 1
                    tri_count += max(1, n_verts - 2)
                if face.calc_area() <= area_eps:
                    degenerate_faces += 1

            quad_ratio = (quad_faces / face_count) if face_count > 0 else 1.0

            non_manifold_edges = 0
            boundary_edges = 0
            sharp_edges = 0
            coplanar_redundant_edges = 0

            for edge in bm.edges:
                linked = edge.link_faces
                n_linked = len(linked)
                if n_linked == 0 or n_linked > 2:
                    non_manifold_edges += 1
                elif n_linked == 1:
                    boundary_edges += 1
                else:
                    if not edge.is_contiguous:
                        # Two faces with inconsistent/flipped winding across shared edge.
                        non_manifold_edges += 1
                        continue
                    n0 = linked[0].normal
                    n1 = linked[1].normal
                    angle = n0.angle(n1, 0.0) if (n0.length > 0.0 and n1.length > 0.0) else 0.0
                    if angle >= crease_angle_rad or edge.seam or (not edge.smooth and angle > coplanar_angle_rad):
                        sharp_edges += 1
                    elif angle <= coplanar_angle_rad:
                        coplanar_redundant_edges += 1

            loose_verts = 0
            e_poles = 0
            high_poles = 0
            for vert in bm.verts:
                deg = len(vert.link_edges)
                if deg == 0:
                    loose_verts += 1
                elif len(vert.link_faces) > 0 and not vert.is_boundary:
                    if deg == 5:
                        e_poles += 1
                    elif deg >= 6:
                        high_poles += 1

            island_count = len(collect_face_islands(bm))
            occluded_ratio = _estimate_occluded_ratio(bm, diag=diag)

            sharp_ratio = (sharp_edges / edge_count) if edge_count > 0 else 0.0
            coplanar_ratio = (coplanar_redundant_edges / edge_count) if edge_count > 0 else 0.0
            high_pole_ratio = (high_poles / vertex_count) if vertex_count > 0 else 0.0

            recommended_mode = _classify_recommended_mode(
                sharp_ratio=sharp_ratio,
                coplanar_ratio=coplanar_ratio,
                quad_ratio=quad_ratio,
                non_manifold_edges=non_manifold_edges,
            )
            health_score = _compute_health_score(
                edge_count=edge_count,
                face_count=face_count,
                quad_ratio=quad_ratio,
                non_manifold_edges=non_manifold_edges,
                loose_verts=loose_verts,
                degenerate_faces=degenerate_faces,
                coplanar_ratio=coplanar_ratio,
                occluded_ratio=occluded_ratio,
                high_pole_ratio=high_pole_ratio,
            )

            return MeshAuditReport(
                object_name=obj.name,
                vertex_count=vertex_count,
                edge_count=edge_count,
                face_count=face_count,
                tri_count=tri_count,
                pure_tri_faces=pure_tri_faces,
                quad_faces=quad_faces,
                ngon_faces=ngon_faces,
                quad_ratio=quad_ratio,
                non_manifold_edges=non_manifold_edges,
                boundary_edges=boundary_edges,
                loose_verts=loose_verts,
                island_count=island_count,
                degenerate_faces=degenerate_faces,
                e_poles=e_poles,
                high_poles=high_poles,
                sharp_edges=sharp_edges,
                coplanar_redundant_edges=coplanar_redundant_edges,
                estimated_occluded_ratio=occluded_ratio,
                recommended_mode=recommended_mode,
                health_score=health_score,
            )
    finally:
        bm.free()

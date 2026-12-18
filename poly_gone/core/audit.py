"""Fast mesh diagnostic audit for topology, integrity, features, and occlusion risk."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Iterable

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


# 26 uniform directions (6 axis + 12 edge-diag + 8 corner-diag) for exterior visibility sampling.
_SAMPLE_DIRS: tuple[Vector, ...] = tuple(
    Vector((x, y, z)).normalized()
    for x in (-1.0, 0.0, 1.0)
    for y in (-1.0, 0.0, 1.0)
    for z in (-1.0, 0.0, 1.0)
    if (x, y, z) != (0.0, 0.0, 0.0)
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


def _count_islands(bm: bmesh.types.BMesh) -> int:
    """Count connected face components using BFS over shared edges."""
    if not bm.faces:
        return 0
    visited = set()
    islands = 0
    for start_face in bm.faces:
        if start_face.index in visited:
            continue
        islands += 1
        queue = deque([start_face])
        visited.add(start_face.index)
        while queue:
            face = queue.popleft()
            for edge in face.edges:
                for linked_face in edge.link_faces:
                    if linked_face.index not in visited:
                        visited.add(linked_face.index)
                        queue.append(linked_face)
    return islands


def _estimate_occluded_ratio(
    bm: bmesh.types.BMesh,
    max_sampled_faces: int = 1200,
) -> float:
    """Estimate fraction of faces hidden inside outer shells via outward BVH raycasts."""
    face_count = len(bm.faces)
    if face_count < 4:
        return 0.0

    bvh = BVHTree.FromBMesh(bm, epsilon=1e-6)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    coords = [v.co for v in bm.verts]
    min_co = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    max_co = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    diag = (max_co - min_co).length
    if diag <= 1e-7:
        return 0.0

    ray_offset = diag * 1e-4
    step = max(1, face_count // max_sampled_faces)
    sampled = 0
    occluded = 0

    for idx in range(0, face_count, step):
        face = bm.faces[idx]
        if face.calc_area() <= 1e-10:
            continue
        sampled += 1
        center = face.calc_center_median()
        normal = face.normal
        # Test face normal + all uniform hemisphere directions (>15 deg clear of grazing).
        visible = False
        probe_dirs: Iterable[Vector] = (normal,) + tuple(
            d for d in _SAMPLE_DIRS if d.dot(normal) > 0.25
        )
        for direction in probe_dirs:
            origin = center + normal * ray_offset
            hit_loc, _, hit_idx, _ = bvh.ray_cast(origin, direction, diag * 2.0)
            if hit_loc is None or hit_idx == face.index:
                visible = True
                break
        if not visible:
            occluded += 1

    if sampled == 0:
        return 0.0
    return occluded / sampled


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
    face_count: int,
    quad_ratio: float,
    non_manifold_edges: int,
    degenerate_faces: int,
    coplanar_ratio: float,
    occluded_ratio: float,
    high_pole_ratio: float,
) -> int:
    """Compute a 0-100 topology health score (100 = clean, efficient, manifold)."""
    if face_count == 0:
        return 100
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

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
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
            if face.calc_area() <= 1e-10:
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
                if not edge.is_manifold:
                    # Two faces with inconsistent/flipped winding across shared edge.
                    non_manifold_edges += 1
                n0 = linked[0].normal
                n1 = linked[1].normal
                angle = n0.angle(n1, 0.0) if (n0.length > 0.0 and n1.length > 0.0) else 0.0
                if angle >= crease_angle_rad or (not edge.smooth and angle > coplanar_angle_rad):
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
            elif not vert.is_boundary:
                if deg == 5:
                    e_poles += 1
                elif deg >= 6:
                    high_poles += 1

        island_count = _count_islands(bm)
        occluded_ratio = _estimate_occluded_ratio(bm)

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
            face_count=face_count,
            quad_ratio=quad_ratio,
            non_manifold_edges=non_manifold_edges,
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

"""Hard-surface coplanar decimation, circular-hole protection, and quad-panel joiner."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy
from mathutils import Vector

from ._mesh_utils import (
    apply_bmesh_to_object,
    count_bmesh_tris,
    recentered_bmesh,
)
from .budget import BudgetConfig, enforce_triangle_budget
from .simplify import _dissolve_coplanar_interior_edges, _mark_sharp_edges


@dataclass(frozen=True, slots=True)
class HardSurfaceConfig:
    """Configuration for hard-surface simplification and quad-panel generation."""

    target_tris: int = 10000
    strict_budget: bool = False
    crease_angle_rad: float = math.radians(35.0)
    coplanar_angle_rad: float = math.radians(1.5)
    lock_circular_holes: bool = True
    join_quads: bool = True
    aggressiveness: float = 3.0
    dissolve_coplanar: bool = True
    skip_open_cut_dissolve: bool = False


@dataclass(frozen=True, slots=True)
class HardSurfaceReport:
    """Summary of hard-surface remeshing pass."""

    initial_tris: int
    final_tris: int
    coplanar_dissolved_edges: int
    circular_hole_loops_locked: int
    quad_faces: int
    quad_ratio: float
    budget_met: bool


def _collect_boundary_loops(bm: bmesh.types.BMesh) -> list[tuple[list[bmesh.types.BMVert], list[bmesh.types.BMEdge]]]:
    """Walk simple closed boundary edge loops in ``bm``."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    for i, vert in enumerate(bm.verts):
        vert.index = i
    for i, edge in enumerate(bm.edges):
        edge.index = i

    boundary_adj: dict[int, list[bmesh.types.BMEdge]] = {}
    for edge in bm.edges:
        if len(edge.link_faces) == 1:
            boundary_adj.setdefault(edge.verts[0].index, []).append(edge)
            boundary_adj.setdefault(edge.verts[1].index, []).append(edge)

    visited_edges: set[int] = set()
    loops: list[tuple[list[bmesh.types.BMVert], list[bmesh.types.BMEdge]]] = []

    for start_v_idx, adj_edges in boundary_adj.items():
        if len(adj_edges) != 2:
            continue
        for first_edge in adj_edges:
            if first_edge.index in visited_edges:
                continue

            loop_edges: list[bmesh.types.BMEdge] = []
            loop_verts: list[bmesh.types.BMVert] = []
            curr_edge = first_edge
            curr_v = bm.verts[start_v_idx]
            closed = False

            while True:
                if curr_edge.index in visited_edges:
                    break
                visited_edges.add(curr_edge.index)
                loop_edges.append(curr_edge)
                loop_verts.append(curr_v)

                next_v = curr_edge.other_vert(curr_v)
                if next_v.index == start_v_idx:
                    closed = True
                    break

                next_adj = boundary_adj.get(next_v.index, [])
                if len(next_adj) != 2:
                    break
                next_edge = next_adj[0] if next_adj[1].index == curr_edge.index else next_adj[1]
                curr_v = next_v
                curr_edge = next_edge

            if closed and len(loop_verts) >= 6:
                loops.append((loop_verts, loop_edges))

    return loops


def _is_circular_hole_loop(
    verts: list[bmesh.types.BMVert],
    edges: list[bmesh.types.BMEdge],
    max_radial_cv: float = 0.06,
    max_out_of_plane_ratio: float = 0.15,
) -> bool:
    """Return True when a closed boundary loop is planar, circular, and not an outer disk rim."""
    n = len(verts)
    if n < 6:
        return False

    centroid = sum((v.co for v in verts), Vector((0.0, 0.0, 0.0))) / float(n)
    radii = [(v.co - centroid).length for v in verts]
    mean_r = sum(radii) / float(n)
    if mean_r <= 1e-8:
        return False

    variance = sum((r - mean_r) ** 2 for r in radii) / float(n)
    cv = math.sqrt(variance) / mean_r
    if cv > max_radial_cv:
        return False

    loop_normal = Vector((0.0, 0.0, 0.0))
    for i in range(n):
        p0 = verts[i].co - centroid
        p1 = verts[(i + 1) % n].co - centroid
        loop_normal += p0.cross(p1)

    if loop_normal.length > 1e-8:
        unit_n = loop_normal.normalized()
        max_plane_err = max(abs((v.co - centroid).dot(unit_n)) for v in verts)
        if (max_plane_err / mean_r) > max_out_of_plane_ratio:
            return False

    # Distinguish interior holes (faces lie outside/perpendicular to loop) from outer disc perimeters.
    dot_sum = 0.0
    dot_count = 0
    for edge in edges:
        if len(edge.link_faces) != 1:
            continue
        face = edge.link_faces[0]
        e_mid = (edge.verts[0].co + edge.verts[1].co) * 0.5
        radial = e_mid - centroid
        to_face = face.calc_center_median() - e_mid
        if radial.length > 1e-8 and to_face.length > 1e-8:
            dot_sum += radial.normalized().dot(to_face.normalized())
            dot_count += 1

    if dot_count > 0 and (dot_sum / float(dot_count)) < -0.15:
        return False

    return True


def _lock_circular_hole_loops(bm: bmesh.types.BMesh) -> int:
    """Detect circular interior boundary loops and mark their edges as seams."""
    locked = 0
    for verts, edges in _collect_boundary_loops(bm):
        if _is_circular_hole_loop(verts, edges):
            for edge in edges:
                edge.seam = True
            locked += 1
    return locked


def _dissolve_collinear_boundary_verts(
    bm: bmesh.types.BMesh,
    coplanar_angle_rad: float,
) -> None:
    """Dissolve redundant collinear vertices on non-seam straight outer boundaries."""
    bm.verts.ensure_lookup_table()
    bm.normal_update()
    cos_thresh = math.cos(coplanar_angle_rad)

    candidates: list[bmesh.types.BMVert] = []
    for vert in bm.verts:
        if not vert.is_boundary or not vert.link_faces:
            continue
        b_edges = [e for e in vert.link_edges if len(e.link_faces) == 1]
        if len(b_edges) != 2:
            continue
        if any(e.seam or not e.smooth for e in vert.link_edges):
            continue

        other0 = b_edges[0].other_vert(vert)
        other1 = b_edges[1].other_vert(vert)
        if other0 == other1 or bm.edges.get((other0, other1)) is not None:
            continue

        ref_face = vert.link_faces[0]
        n0 = ref_face.normal
        m0 = ref_face.material_index
        if n0.length <= 1e-8:
            continue
        if any(
            f.material_index != m0 or f.normal.length <= 1e-8 or n0.angle(f.normal, 0.0) > coplanar_angle_rad
            for f in vert.link_faces
        ):
            continue

        d0 = other0.co - vert.co
        d1 = other1.co - vert.co
        if d0.length > 1e-8 and d1.length > 1e-8:
            if d0.normalized().dot(d1.normalized()) <= -cos_thresh:
                candidates.append(vert)

    for vert in candidates:
        if not vert.is_valid or not vert.link_faces or len(bm.verts) <= 4:
            continue
        try:
            bmesh.ops.dissolve_verts(bm, verts=[vert], use_face_split=False, use_boundary_tear=False)
        except Exception:
            pass

    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)


def _clear_coplanar_false_sharps(bm: bmesh.types.BMesh, coplanar_angle_rad: float) -> None:
    """Allow quad joining across flat interior edges that were only flat-shaded, not creases."""
    bm.edges.ensure_lookup_table()
    bm.normal_update()
    for edge in bm.edges:
        if len(edge.link_faces) != 2 or edge.seam or edge.smooth:
            continue
        n0 = edge.link_faces[0].normal
        n1 = edge.link_faces[1].normal
        if n0.length > 1e-8 and n1.length > 1e-8 and n0.angle(n1, 0.0) <= coplanar_angle_rad:
            edge.smooth = True


def remesh_hardsurface_bmesh(
    bm: bmesh.types.BMesh,
    config: HardSurfaceConfig | None = None,
) -> HardSurfaceReport:
    """Simplify hard-surface ``bm`` in place with circular-hole protection and quad joining."""
    cfg = config or HardSurfaceConfig()
    safe_target = max(1, cfg.target_tris)
    initial_tris = count_bmesh_tris(bm)
    if initial_tris == 0:
        return HardSurfaceReport(
            initial_tris=0,
            final_tris=0,
            coplanar_dissolved_edges=0,
            circular_hole_loops_locked=0,
            quad_faces=0,
            quad_ratio=1.0,
            budget_met=True,
        )

    with recentered_bmesh(bm):
        circular_loops_locked = 0
        if cfg.lock_circular_holes:
            circular_loops_locked = _lock_circular_hole_loops(bm)

        if bm.edges:
            _mark_sharp_edges(bm, cfg.crease_angle_rad)

        coplanar_dissolved = 0
        if initial_tris > safe_target:
            enforce_triangle_budget(
                bm,
                BudgetConfig(
                    target_tris=safe_target,
                    strict_budget=cfg.strict_budget,
                    crease_angle_rad=cfg.crease_angle_rad,
                    coplanar_angle_rad=cfg.coplanar_angle_rad,
                    dissolve_coplanar=False,
                    lock_features=True,
                    aggressiveness=cfg.aggressiveness,
                ),
            )

            if cfg.lock_circular_holes:
                _lock_circular_hole_loops(bm)

            # Dissolve coplanar edges / collinear boundary verts only AFTER simplification,
            # and skip on open-cut meshes so cut borders are never altered.
            if cfg.dissolve_coplanar and not cfg.skip_open_cut_dissolve and bm.faces:
                edges_before = len(bm.edges)
                _dissolve_coplanar_interior_edges(
                    bm,
                    coplanar_angle_rad=cfg.coplanar_angle_rad,
                    crease_angle_rad=cfg.crease_angle_rad,
                )
                _dissolve_collinear_boundary_verts(bm, coplanar_angle_rad=cfg.coplanar_angle_rad)
                coplanar_dissolved = max(0, edges_before - len(bm.edges))

        if bm.edges:
            _mark_sharp_edges(bm, cfg.crease_angle_rad)

        if cfg.join_quads and bm.faces:
            _clear_coplanar_false_sharps(bm, cfg.coplanar_angle_rad)
            tris = [f for f in bm.faces if len(f.verts) == 3]
            if tris:
                bmesh.ops.join_triangles(
                    bm,
                    faces=tris,
                    cmp_seam=True,
                    cmp_sharp=True,
                    cmp_materials=True,
                    angle_face_threshold=min(cfg.crease_angle_rad, math.radians(5.0)),
                    angle_shape_threshold=math.radians(90.0),
                )

        bm.normal_update()

    final_tris = count_bmesh_tris(bm)
    face_count = len(bm.faces)
    quad_faces = sum(1 for f in bm.faces if len(f.verts) == 4)
    quad_ratio = (quad_faces / face_count) if face_count > 0 else 1.0
    return HardSurfaceReport(
        initial_tris=initial_tris,
        final_tris=final_tris,
        coplanar_dissolved_edges=coplanar_dissolved,
        circular_hole_loops_locked=circular_loops_locked,
        quad_faces=quad_faces,
        quad_ratio=quad_ratio,
        budget_met=(final_tris <= safe_target),
    )


def remesh_hardsurface_object(
    obj: bpy.types.Object,
    config: HardSurfaceConfig | None = None,
) -> HardSurfaceReport:
    """Run hard-surface remeshing on a Blender MESH object in place."""
    return apply_bmesh_to_object(obj, lambda bm: remesh_hardsurface_bmesh(bm, config=config))

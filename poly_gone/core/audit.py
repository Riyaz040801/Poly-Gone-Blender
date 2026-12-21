"""Fast mesh diagnostic audit for topology, integrity, features, and occlusion risk."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from ._mesh_utils import (
    SAMPLE_DIRS,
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


def _count_islands_from_pairs(
    f_count: int,
    u: np.ndarray,
    v: np.ndarray,
) -> int:
    """Count connected face components from polygon adjacency pairs ``(u, v)`` (pure NumPy)."""
    if f_count == 0:
        return 0
    if len(u) == 0:
        return f_count

    parent = np.arange(f_count, dtype=np.int32)

    # Shiloach-Vishkin iterative hooking (hi -> lo prevents cycles) + pointer jumping.
    while len(u) > 0:
        pu = parent[u]
        pv = parent[v]
        diff = pu != pv
        if not np.any(diff):
            break
        pu_d = pu[diff]
        pv_d = pv[diff]
        hi = np.maximum(pu_d, pv_d)
        lo = np.minimum(pu_d, pv_d)
        np.minimum.at(parent, hi, lo)
        parent = parent[parent]
        parent = parent[parent]
        parent = parent[parent]
        u = u[diff]
        v = v[diff]

    while True:
        gp = parent[parent]
        if np.array_equal(gp, parent):
            break
        parent = gp

    return int(np.count_nonzero(parent == np.arange(f_count, dtype=np.int32)))


def _estimate_occluded_ratio_numpy(
    obj: bpy.types.Object,
    coords: np.ndarray,
    lt_verts: np.ndarray,
    lt_poly: np.ndarray,
    poly_areas: np.ndarray,
    poly_normals: np.ndarray,
    valid_n: np.ndarray,
    loop_verts: np.ndarray,
    loop_start: np.ndarray,
    loop_total: np.ndarray,
    work_diag: float,
    area_eps: float,
    recentered: bool,
    diag_override: float | None,
) -> float:
    """Estimate occluded face fraction using BVHTree without constructing a BMesh."""
    f_count = len(poly_areas)
    if f_count < 4 or work_diag <= 1e-12 or len(lt_verts) == 0:
        return 0.0

    bvh: BVHTree | None = None
    hit_is_poly = False
    try:
        bvh_eps = max(1e-9, work_diag * 1e-6)
        can_use_obj = (
            not obj.modifiers
            and not recentered
            and diag_override is None
            and getattr(bpy.context, "view_layer", None) is not None
            and obj.name in bpy.context.view_layer.objects
        )
        if can_use_obj:
            try:
                depsgraph = bpy.context.evaluated_depsgraph_get()
                bvh = BVHTree.FromObject(obj, depsgraph)
                hit_is_poly = True
            except Exception:
                bvh = None
                hit_is_poly = False

        if bvh is None:
            bvh = BVHTree.FromPolygons(
                coords.tolist(),
                lt_verts.tolist(),
                all_triangles=True,
                epsilon=bvh_eps,
            )
            hit_is_poly = False

        max_samples = 64 if f_count > 500_000 else (200 if f_count > 200_000 else 1200)
        step = max(1, f_count // max_samples)
        ray_offset = work_diag * 1e-4
        max_dist = work_diag * 2.5

        sampled = 0
        occluded = 0
        probe_pool = SAMPLE_DIRS[:10] if f_count > 250_000 else SAMPLE_DIRS
        for idx in range(0, f_count, step):
            if poly_areas[idx] <= area_eps or not valid_n[idx]:
                continue
            l_start = int(loop_start[idx])
            l_tot = int(loop_total[idx])
            if l_tot < 3:
                continue
            sampled += 1
            v_ids = loop_verts[l_start : l_start + l_tot]
            c_arr = coords[v_ids].mean(axis=0)
            center = Vector((float(c_arr[0]), float(c_arr[1]), float(c_arr[2])))
            n_arr = poly_normals[idx]
            normal = Vector((float(n_arr[0]), float(n_arr[1]), float(n_arr[2])))
            origin = center + normal * ray_offset

            hit_loc, _, hit_idx, _ = bvh.ray_cast(origin, normal, max_dist)
            if hit_loc is None or (hit_idx if hit_is_poly else int(lt_poly[hit_idx])) == idx:
                continue
            visible = False
            for direction in probe_pool:
                if direction.dot(normal) <= 0.05:
                    continue
                hit_loc, _, hit_idx, _ = bvh.ray_cast(origin, direction, max_dist)
                if hit_loc is None:
                    visible = True
                    break
                hit_poly = hit_idx if hit_is_poly else int(lt_poly[hit_idx])
                if hit_poly == idx:
                    visible = True
                    break
            if not visible:
                occluded += 1

        return (occluded / sampled) if sampled > 0 else 0.0
    finally:
        if bvh is not None:
            del bvh


def _audit_mesh_bmesh_fallback(
    obj: bpy.types.Object,
    crease_angle_rad: float,
    coplanar_angle_rad: float,
    diag_override: float | None,
) -> MeshAuditReport:
    """BMesh fallback for non-standard mock objects whose data is not a ``bpy.types.Mesh``."""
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

            diag = (
                float(diag_override)
                if (diag_override is not None and diag_override > 0.0)
                else bmesh_bbox_diag(bm)
            )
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


def audit_mesh(
    obj: bpy.types.Object,
    crease_angle_rad: float = math.radians(35.0),
    coplanar_angle_rad: float = math.radians(2.0),
    diag_override: float | None = None,
) -> MeshAuditReport:
    """Run a fast, non-destructive diagnostic audit on a Blender MESH object."""
    if obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {obj.type!r}")

    if obj.mode == "EDIT":
        obj.update_from_editmode()

    if not isinstance(obj.data, bpy.types.Mesh):
        return _audit_mesh_bmesh_fallback(
            obj,
            crease_angle_rad=crease_angle_rad,
            coplanar_angle_rad=coplanar_angle_rad,
            diag_override=diag_override,
        )

    mesh = obj.data
    vertex_count = len(mesh.vertices)
    edge_count = len(mesh.edges)
    face_count = len(mesh.polygons)

    if vertex_count == 0 and edge_count == 0 and face_count == 0:
        return MeshAuditReport(
            object_name=obj.name,
            vertex_count=0,
            edge_count=0,
            face_count=0,
            tri_count=0,
            pure_tri_faces=0,
            quad_faces=0,
            ngon_faces=0,
            quad_ratio=1.0,
            non_manifold_edges=0,
            boundary_edges=0,
            loose_verts=0,
            island_count=0,
            degenerate_faces=0,
            e_poles=0,
            high_poles=0,
            sharp_edges=0,
            coplanar_redundant_edges=0,
            estimated_occluded_ratio=0.0,
            recommended_mode="HYBRID_AUTO",
            health_score=100,
        )

    if vertex_count > 0:
        if "position" in mesh.attributes:
            coords = np.empty(vertex_count * 3, dtype=np.float32)
            mesh.attributes["position"].data.foreach_get("vector", coords)
            coords = coords.reshape((vertex_count, 3))
        else:
            coords = np.empty(vertex_count * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", coords)
            coords = coords.reshape((vertex_count, 3))
    else:
        coords = np.empty((0, 3), dtype=np.float32)

    finite_mask = np.isfinite(coords).all(axis=1)
    all_finite = bool(np.all(finite_mask))
    if all_finite and vertex_count > 0:
        bbox_min = coords.min(axis=0).astype(np.float64)
        bbox_max = coords.max(axis=0).astype(np.float64)
        bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
        raw_center_len = float(np.linalg.norm((bbox_min + bbox_max) * 0.5))
    elif np.any(finite_mask):
        finite_coords = coords[finite_mask]
        bbox_min = finite_coords.min(axis=0).astype(np.float64)
        bbox_max = finite_coords.max(axis=0).astype(np.float64)
        bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
        raw_center_len = float(np.linalg.norm((bbox_min + bbox_max) * 0.5))
    else:
        bbox_min = np.zeros(3, dtype=np.float64)
        bbox_max = np.zeros(3, dtype=np.float64)
        bbox_diag = 0.0
        raw_center_len = 0.0

    diag = float(diag_override) if (diag_override is not None and diag_override > 0.0) else bbox_diag
    needs_shift = diag > 1e-24 and raw_center_len > max(10.0, diag * 10.0)
    needs_scale = diag > 1e-24 and (diag < 1e-4 or diag > 1e4)
    recentered = needs_shift or needs_scale

    if recentered and np.any(finite_mask):
        coords_f = coords.astype(np.float64, copy=True)
        if needs_shift:
            coords_f -= (bbox_min + bbox_max) * 0.5
        if needs_scale:
            coords_f *= 1.0 / diag
        coords = coords_f
        work_diag = 1.0 if needs_scale else diag
    else:
        work_diag = diag

    area_eps = face_area_epsilon(work_diag)

    edge_verts = np.empty(edge_count * 2, dtype=np.int32)
    if edge_count > 0:
        if ".edge_verts" in mesh.attributes:
            mesh.attributes[".edge_verts"].data.foreach_get("value", edge_verts)
        else:
            mesh.edges.foreach_get("vertices", edge_verts)
    edge_verts = edge_verts.reshape((edge_count, 2))

    edge_is_sharp = np.zeros(edge_count, dtype=bool)
    if edge_count > 0 and "sharp_edge" in mesh.attributes:
        sharp_attr = mesh.attributes["sharp_edge"]
        if sharp_attr.domain == "EDGE" and sharp_attr.data_type == "BOOLEAN" and len(sharp_attr.data) == edge_count:
            sharp_attr.data.foreach_get("value", edge_is_sharp)

    edge_is_seam = np.zeros(edge_count, dtype=bool)
    if edge_count > 0 and "uv_seam" in mesh.attributes:
        seam_attr = mesh.attributes["uv_seam"]
        if seam_attr.domain == "EDGE" and seam_attr.data_type == "BOOLEAN" and len(seam_attr.data) == edge_count:
            seam_attr.data.foreach_get("value", edge_is_seam)

    vert_deg = (
        np.bincount(edge_verts.ravel(), minlength=vertex_count)
        if (edge_count > 0 and vertex_count > 0)
        else np.zeros(vertex_count, dtype=np.int32)
    )
    loose_verts = int(np.count_nonzero(vert_deg == 0))

    if face_count == 0:
        non_manifold_edges = edge_count
        sharp_ratio = 0.0
        coplanar_ratio = 0.0
        high_pole_ratio = 0.0
        recommended_mode = _classify_recommended_mode(
            sharp_ratio=sharp_ratio,
            coplanar_ratio=coplanar_ratio,
            quad_ratio=1.0,
            non_manifold_edges=non_manifold_edges,
        )
        health_score = _compute_health_score(
            edge_count=edge_count,
            face_count=0,
            quad_ratio=1.0,
            non_manifold_edges=non_manifold_edges,
            loose_verts=loose_verts,
            degenerate_faces=0,
            coplanar_ratio=0.0,
            occluded_ratio=0.0,
            high_pole_ratio=high_pole_ratio,
        )
        return MeshAuditReport(
            object_name=obj.name,
            vertex_count=vertex_count,
            edge_count=edge_count,
            face_count=0,
            tri_count=0,
            pure_tri_faces=0,
            quad_faces=0,
            ngon_faces=0,
            quad_ratio=1.0,
            non_manifold_edges=non_manifold_edges,
            boundary_edges=0,
            loose_verts=loose_verts,
            island_count=0,
            degenerate_faces=0,
            e_poles=0,
            high_poles=0,
            sharp_edges=0,
            coplanar_redundant_edges=0,
            estimated_occluded_ratio=0.0,
            recommended_mode=recommended_mode,
            health_score=health_score,
        )

    mesh.calc_loop_triangles()
    n_lt = len(mesh.loop_triangles)

    loop_total = np.empty(face_count, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", loop_total)
    loop_start = np.empty(face_count, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)

    pure_tri_faces = int(np.count_nonzero(loop_total == 3))
    quad_faces = int(np.count_nonzero(loop_total == 4))
    ngon_faces = int(np.count_nonzero(loop_total > 4))
    quad_ratio = quad_faces / face_count
    tri_count = n_lt if n_lt > 0 else int(np.maximum(1, loop_total - 2).sum())

    n_loops = len(mesh.loops)
    loop_verts = np.empty(n_loops, dtype=np.int32)
    loop_edges = np.empty(n_loops, dtype=np.int32)
    if n_loops > 0:
        if ".corner_vert" in mesh.attributes and ".corner_edge" in mesh.attributes:
            mesh.attributes[".corner_vert"].data.foreach_get("value", loop_verts)
            mesh.attributes[".corner_edge"].data.foreach_get("value", loop_edges)
        else:
            mesh.loops.foreach_get("vertex_index", loop_verts)
            mesh.loops.foreach_get("edge_index", loop_edges)

    contiguous_loops = (
        n_loops > 0
        and loop_start[0] == 0
        and int(loop_total.sum()) == n_loops
        and (face_count <= 1 or np.array_equal(loop_start[1:], loop_start[:-1] + loop_total[:-1]))
    )
    if contiguous_loops:
        loop_poly = np.repeat(np.arange(face_count, dtype=np.int32), loop_total)
    else:
        loop_poly = np.zeros(n_loops, dtype=np.int32)
        for p_idx in range(face_count):
            s = int(loop_start[p_idx])
            t = int(loop_total[p_idx])
            loop_poly[s : s + t] = p_idx

    if pure_tri_faces == face_count and contiguous_loops and n_lt == face_count:
        lt_verts = loop_verts.reshape((face_count, 3))
        lt_poly = np.arange(face_count, dtype=np.int32)
    elif n_lt > 0:
        lt_verts = np.empty(n_lt * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", lt_verts)
        lt_verts = lt_verts.reshape((n_lt, 3))
        lt_poly = np.empty(n_lt, dtype=np.int32)
        mesh.loop_triangles.foreach_get("polygon_index", lt_poly)
    else:
        lt_verts = np.empty((0, 3), dtype=np.int32)
        lt_poly = np.empty(0, dtype=np.int32)

    if len(lt_verts) > 0:
        v0 = coords[lt_verts[:, 0]]
        v1 = coords[lt_verts[:, 1]]
        v2 = coords[lt_verts[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        if not all_finite:
            np.nan_to_num(cross, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        n_lt_norms = np.linalg.norm(cross, axis=1)
        tri_areas = 0.5 * n_lt_norms
        if pure_tri_faces == face_count and contiguous_loops and n_lt == face_count:
            poly_areas = tri_areas
            poly_normals = cross
            n_norms = n_lt_norms
        else:
            poly_areas = np.bincount(lt_poly, weights=tri_areas, minlength=face_count)
            poly_normals = np.zeros((face_count, 3), dtype=coords.dtype)
            poly_normals[:, 0] = np.bincount(lt_poly, weights=cross[:, 0], minlength=face_count)
            poly_normals[:, 1] = np.bincount(lt_poly, weights=cross[:, 1], minlength=face_count)
            poly_normals[:, 2] = np.bincount(lt_poly, weights=cross[:, 2], minlength=face_count)
            n_norms = np.linalg.norm(poly_normals, axis=1)
        valid_n = n_norms > 0.0
        all_valid_n = bool(np.all(valid_n))
        if all_valid_n:
            poly_normals /= n_norms[:, None]
        else:
            poly_normals[valid_n] /= n_norms[valid_n, None]
    else:
        poly_areas = np.zeros(face_count, dtype=np.float64)
        poly_normals = np.zeros((face_count, 3), dtype=coords.dtype)
        valid_n = np.zeros(face_count, dtype=bool)
        all_valid_n = False

    degenerate_faces = int(np.count_nonzero((loop_total < 3) | (poly_areas <= area_eps)))

    edge_deg_faces = (
        np.bincount(loop_edges, minlength=edge_count)
        if (edge_count > 0 and n_loops > 0)
        else np.zeros(edge_count, dtype=np.int32)
    )
    wire_or_fin_count = int(np.count_nonzero((edge_deg_faces == 0) | (edge_deg_faces > 2)))
    boundary_mask = edge_deg_faces == 1
    boundary_edges = int(np.count_nonzero(boundary_mask))

    sharp_edges = 0
    coplanar_redundant_edges = 0
    flipped_count = 0
    island_count = face_count

    uf_u_parts: list[np.ndarray] = []
    uf_v_parts: list[np.ndarray] = []

    all_two_edges = (wire_or_fin_count == 0 and boundary_edges == 0 and edge_count > 0 and n_loops > 0)
    two_edges = (
        np.arange(edge_count, dtype=np.int32)
        if all_two_edges
        else (np.flatnonzero(edge_deg_faces == 2) if (edge_count > 0 and n_loops > 0) else np.empty(0, dtype=np.int32))
    )
    if len(two_edges) > 0:
        if all_two_edges:
            e2, p2, v2 = loop_edges, loop_poly, loop_verts
        else:
            two_mask = edge_deg_faces[loop_edges] == 2
            e2 = loop_edges[two_mask]
            p2 = loop_poly[two_mask]
            v2 = loop_verts[two_mask]
        n2 = len(e2)
        pos_first = np.empty(edge_count, dtype=np.int32)
        pos_last = np.empty(edge_count, dtype=np.int32)
        pos_last[e2] = np.arange(n2, dtype=np.int32)
        pos_first[e2[::-1]] = np.arange(n2 - 1, -1, -1, dtype=np.int32)

        idx_a = pos_first if all_two_edges else pos_first[two_edges]
        idx_b = pos_last if all_two_edges else pos_last[two_edges]
        poly_a = p2[idx_a]
        poly_b = p2[idx_b]
        vert_a = v2[idx_a]
        vert_b = v2[idx_b]

        diff_poly = poly_a != poly_b
        if np.all(diff_poly):
            uf_u_parts.append(poly_a)
            uf_v_parts.append(poly_b)
        elif np.any(diff_poly):
            uf_u_parts.append(poly_a[diff_poly])
            uf_v_parts.append(poly_b[diff_poly])

        contiguous = (vert_a != vert_b) & diff_poly
        flipped_count = int(np.count_nonzero(~contiguous))

        if np.any(contiguous):
            if np.all(contiguous):
                c_edges, pa, pb = two_edges, poly_a, poly_b
            else:
                c_edges = two_edges[contiguous]
                pa = poly_a[contiguous]
                pb = poly_b[contiguous]
            na = poly_normals[pa]
            nb = poly_normals[pb]
            dots = np.einsum("ij,ij->i", na, nb)
            cos_crease = math.cos(max(0.0, min(math.pi, crease_angle_rad)))
            cos_coplanar = math.cos(max(0.0, min(math.pi, coplanar_angle_rad)))

            s_flag = edge_is_sharp[c_edges]
            seam_flag = edge_is_seam[c_edges]
            if all_valid_n:
                is_sharp_out = (dots <= cos_crease) | seam_flag | (s_flag & (dots < cos_coplanar))
                is_coplanar_out = (~is_sharp_out) & (dots >= cos_coplanar)
            else:
                va = valid_n[pa] & valid_n[pb]
                is_sharp_out = (
                    (va & (dots <= cos_crease))
                    | seam_flag
                    | (s_flag & va & (dots < cos_coplanar))
                )
                is_coplanar_out = (~is_sharp_out) & ((~va) | (dots >= cos_coplanar))
            sharp_edges = int(np.count_nonzero(is_sharp_out))
            coplanar_redundant_edges = int(np.count_nonzero(is_coplanar_out))

    fin_mask = (edge_deg_faces[loop_edges] > 2) if n_loops > 0 else np.zeros(0, dtype=bool)
    if np.any(fin_mask):
        ef = loop_edges[fin_mask]
        pf = loop_poly[fin_mask]
        ord_f = np.argsort(ef)
        ef_s = ef[ord_f]
        pf_s = pf[ord_f]
        adj_f = (ef_s[:-1] == ef_s[1:]) & (pf_s[:-1] != pf_s[1:])
        if np.any(adj_f):
            uf_u_parts.append(pf_s[:-1][adj_f])
            uf_v_parts.append(pf_s[1:][adj_f])

    if uf_u_parts:
        uf_u = uf_u_parts[0] if len(uf_u_parts) == 1 else np.concatenate(uf_u_parts)
        uf_v = uf_v_parts[0] if len(uf_v_parts) == 1 else np.concatenate(uf_v_parts)
        island_count = _count_islands_from_pairs(face_count, uf_u, uf_v)

    non_manifold_edges = wire_or_fin_count + flipped_count

    if loose_verts == 0 and wire_or_fin_count == 0:
        if boundary_edges == 0:
            e_poles = int(np.count_nonzero(vert_deg == 5))
            high_poles = int(np.count_nonzero(vert_deg >= 6))
        else:
            is_bnd_v = np.zeros(vertex_count, dtype=bool)
            is_bnd_v[edge_verts[boundary_mask].ravel()] = True
            interior_v = ~is_bnd_v
            e_poles = int(np.count_nonzero(interior_v & (vert_deg == 5)))
            high_poles = int(np.count_nonzero(interior_v & (vert_deg >= 6)))
    else:
        has_face = np.zeros(vertex_count, dtype=bool)
        if n_loops > 0:
            has_face[loop_verts] = True
        is_bnd_v = np.zeros(vertex_count, dtype=bool)
        if boundary_edges > 0:
            is_bnd_v[edge_verts[boundary_mask].ravel()] = True
        interior_v = has_face & (~is_bnd_v)
        e_poles = int(np.count_nonzero(interior_v & (vert_deg == 5)))
        high_poles = int(np.count_nonzero(interior_v & (vert_deg >= 6)))

    occluded_ratio = _estimate_occluded_ratio_numpy(
        obj=obj,
        coords=coords,
        lt_verts=lt_verts,
        lt_poly=lt_poly,
        poly_areas=poly_areas,
        poly_normals=poly_normals,
        valid_n=valid_n,
        loop_verts=loop_verts,
        loop_start=loop_start,
        loop_total=loop_total,
        work_diag=work_diag,
        area_eps=area_eps,
        recentered=recentered,
        diag_override=diag_override,
    )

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

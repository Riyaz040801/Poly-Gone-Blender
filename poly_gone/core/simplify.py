"""Feature-locked QEM simplification and coplanar edge cleanup."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

from ._deps import import_optional
from ._mesh_utils import (
    bmesh_bbox_diag,
    count_bmesh_tris,
    face_area_epsilon,
    recentered_bmesh,
    transfer_material_indices,
    weld_distance_epsilon,
)


@dataclass(frozen=True, slots=True)
class SimplifyConfig:
    """Configuration for feature-preserving mesh simplification."""

    target_tris: int = 10000
    crease_angle_rad: float = math.radians(35.0)
    coplanar_angle_rad: float = math.radians(1.5)
    dissolve_coplanar: bool = False
    lock_features: bool = True
    aggressiveness: float = 3.0
    mark_sharp_by_angle: bool = True


@dataclass(frozen=True, slots=True)
class SimplifyReport:
    """Summary of simplification pass."""

    initial_tris: int
    coplanar_dissolved_edges: int
    final_tris: int
    used_fast_simplification: bool
    features_locked: bool


def _collect_feature_edges(
    bm: bmesh.types.BMesh,
    crease_angle_rad: float,
    coplanar_angle_rad: float,
) -> list[bmesh.types.BMEdge]:
    """Identify interior edges that represent sharp creases, seams, or high dihedral angles."""
    features: list[bmesh.types.BMEdge] = []
    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        n0 = edge.link_faces[0].normal
        n1 = edge.link_faces[1].normal
        angle = n0.angle(n1, 0.0) if (n0.length > 0.0 and n1.length > 0.0) else 0.0
        if angle >= crease_angle_rad or edge.seam or (not edge.smooth and angle > coplanar_angle_rad):
            features.append(edge)
    return features


def _dissolve_coplanar_interior_edges(
    bm: bmesh.types.BMesh,
    coplanar_angle_rad: float,
    crease_angle_rad: float,
) -> int:
    """Dissolve redundant interior edges between flat faces while protecting holes and features."""
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.ensure_lookup_table()
    bm.normal_update()

    # Protect vertices touching boundary loops or sharp feature edges so holes/corners stay intact.
    feature_edges = set(_collect_feature_edges(bm, crease_angle_rad, coplanar_angle_rad))
    protected_verts: set[int] = set()
    for edge in bm.edges:
        if len(edge.link_faces) != 2 or edge in feature_edges:
            for v in edge.verts:
                protected_verts.add(v.index)

    coplanar_edges: list[bmesh.types.BMEdge] = []
    for edge in bm.edges:
        if len(edge.link_faces) != 2 or edge in feature_edges:
            continue
        if edge.verts[0].index in protected_verts or edge.verts[1].index in protected_verts:
            continue
        n0 = edge.link_faces[0].normal
        n1 = edge.link_faces[1].normal
        if n0.length > 0.0 and n1.length > 0.0 and n0.angle(n1, 0.0) <= coplanar_angle_rad:
            coplanar_edges.append(edge)

    if not coplanar_edges:
        return 0

    before = len(bm.edges)
    bmesh.ops.dissolve_edges(bm, edges=coplanar_edges, use_verts=True, use_face_split=False)
    # Triangulate any >4-gon created by dissolution so topology stays predictable.
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    return max(0, before - len(bm.edges))


def _mark_sharp_edges(bm: bmesh.types.BMesh, crease_angle_rad: float) -> None:
    bm.edges.ensure_lookup_table()
    bm.normal_update()
    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        n0 = edge.link_faces[0].normal
        n1 = edge.link_faces[1].normal
        if n0.length > 0.0 and n1.length > 0.0:
            edge.smooth = edge.smooth and (n0.angle(n1, 0.0) < crease_angle_rad)


def _cleanup_degenerate_faces(bm: bmesh.types.BMesh, area_eps: float, dist_eps: float) -> None:
    """Remove zero-area or collapsed sliver faces after simplification/welding."""
    if not bm.faces:
        return
    if bm.edges:
        bmesh.ops.dissolve_degenerate(bm, dist=dist_eps, edges=bm.edges[:])
    degen = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
    if degen:
        bmesh.ops.delete(bm, geom=degen, context="FACES")
    loose = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")


def _run_fast_simplification(
    bm: bmesh.types.BMesh,
    target_tris: int,
    lock_features: bool,
    crease_angle_rad: float,
    coplanar_angle_rad: float,
    agg: float,
) -> bool:
    """Run fast_simplification QEM on ``bm`` in place. Returns False if unavailable or inapplicable."""
    if target_tris < 4:
        return False
    fast_simp = import_optional("fast_simplification")
    if fast_simp is None:
        return False

    diag = bmesh_bbox_diag(bm)
    weld_dist = weld_distance_epsilon(diag)
    area_eps = face_area_epsilon(diag)

    # Snapshot so any failure in fast_simplification leaves bm uncorrupted for fallback.
    work_bm = bm.copy()
    split_bvh: BVHTree | None = None
    try:
        split_done = False
        if lock_features:
            feature_edges = _collect_feature_edges(work_bm, crease_angle_rad, coplanar_angle_rad)
            if feature_edges:
                split_face_set: set[bmesh.types.BMFace] = set()
                for fe in feature_edges:
                    for lf in fe.link_faces:
                        split_face_set.add(lf)
                if split_face_set:
                    split_verts_list = [v.co.copy() for v in work_bm.verts]
                    work_bm.verts.ensure_lookup_table()
                    work_bm.verts.index_update()
                    split_polys = [[v.index for v in f.verts] for f in split_face_set]
                    split_bvh = BVHTree.FromPolygons(
                        split_verts_list,
                        split_polys,
                        all_triangles=False,
                        epsilon=max(1e-9, diag * 1e-6),
                    )
                bmesh.ops.split_edges(work_bm, edges=feature_edges)
                split_done = True

        bmesh.ops.triangulate(work_bm, faces=work_bm.faces[:])
        work_bm.verts.ensure_lookup_table()
        work_bm.verts.index_update()

        n_tris = len(work_bm.faces)
        if n_tris <= target_tris:
            return True

        points = np.array([v.co[:] for v in work_bm.verts], dtype=np.float64)
        tris = np.array([[v.index for v in f.verts] for f in work_bm.faces], dtype=np.int32)

        # Normalize to unit bounding-box scale so QEM quadric tolerances behave uniformly
        # across micro-scale (1e-10) and macro-scale meshes.
        inv_diag = (1.0 / diag) if diag > 0.0 else 1.0
        scaled_points = points * inv_diag if diag > 0.0 else points

        try:
            out_points, out_tris = fast_simp.simplify(
                scaled_points,
                tris,
                target_count=int(target_tris),
                agg=float(agg),
                preserve_border=bool(lock_features),
            )
        except Exception:
            return False

        if diag > 0.0:
            out_points = out_points * diag

        n_out_verts = len(out_points)
        if n_out_verts == 0 or len(out_tris) == 0:
            return False

        bm.clear()
        new_verts = [bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in out_points]
        for tri in out_tris:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            if i0 == i1 or i1 == i2 or i0 == i2:
                continue
            if 0 <= i0 < n_out_verts and 0 <= i1 < n_out_verts and 0 <= i2 < n_out_verts:
                try:
                    bm.faces.new((new_verts[i0], new_verts[i1], new_verts[i2]))
                except ValueError:
                    pass

        # Only weld boundary vertices adjacent to split creases; never blind-weld thin walls.
        if split_done and len(bm.verts) > 0:
            bm.edges.ensure_lookup_table()
            bm.verts.ensure_lookup_table()
            if split_bvh is not None:
                crease_tol = max(weld_dist * 4.0, diag * 1e-4)
                weld_candidates = [
                    v
                    for v in bm.verts
                    if v.is_boundary
                    and (d := split_bvh.find_nearest(v.co)[3]) is not None
                    and d <= crease_tol
                ]
            else:
                weld_candidates = [v for v in bm.verts if v.is_boundary]
            if weld_candidates:
                bmesh.ops.remove_doubles(bm, verts=weld_candidates, dist=weld_dist)

        _cleanup_degenerate_faces(bm, area_eps=area_eps, dist_eps=weld_dist)
        if not bm.faces and len(work_bm.faces) > 0:
            bm.clear()
            work_bm.verts.ensure_lookup_table()
            work_bm.verts.index_update()
            w_verts = [bm.verts.new(v.co) for v in work_bm.verts]
            for f in work_bm.faces:
                try:
                    bm.faces.new([w_verts[v.index] for v in f.verts])
                except ValueError:
                    pass
            return False
        transfer_material_indices(work_bm, bm)

        if bm.faces:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        return True
    finally:
        if split_bvh is not None:
            del split_bvh
        work_bm.free()


def decimate_collapse_bmesh(
    bm: bmesh.types.BMesh,
    target_tris: int,
    lock_features: bool = True,
    delimit_materials: bool = True,
    delimit_seams: bool = True,
) -> bool:
    """Simplify ``bm`` via Blender's C++ DECIMATE(COLLAPSE) with feature/seam/material delimiters."""
    safe_target = max(1, int(target_tris))
    if not bm.faces:
        return True
    cur_tris = count_bmesh_tris(bm)
    if cur_tris <= safe_target:
        return True
    if safe_target < 4 or getattr(bpy.context, "scene", None) is None:
        return False

    with recentered_bmesh(bm):
        non_tris = [f for f in bm.faces if len(f.verts) > 3]
        if non_tris:
            bmesh.ops.triangulate(bm, faces=non_tris)

        diag = bmesh_bbox_diag(bm)
        weld_dist = weld_distance_epsilon(diag)
        area_eps = face_area_epsilon(diag)
        scale_to_unit = (1.0 / diag) if (diag > 0.0 and (diag < 1e-3 or diag > 1e4)) else 1.0

        delimit: set[str] = set()
        if lock_features:
            delimit.add("SHARP")
        if delimit_seams:
            delimit.add("SEAM")
        if delimit_materials:
            delimit.add("MATERIAL")

        ran_ok = False
        for _ in range(3):
            cur_faces = len(bm.faces)
            if cur_faces <= safe_target or cur_faces <= 4:
                break

            tmp_mesh = bpy.data.meshes.new("_PolyGone_Decimate_Tmp")
            tmp_obj = bpy.data.objects.new("_PolyGone_Decimate_Tmp", tmp_mesh)
            try:
                if scale_to_unit != 1.0:
                    for v in bm.verts:
                        v.co *= scale_to_unit
                bm.to_mesh(tmp_mesh)
                if scale_to_unit != 1.0:
                    inv_scale = 1.0 / scale_to_unit
                    for v in bm.verts:
                        v.co *= inv_scale

                bpy.context.scene.collection.objects.link(tmp_obj)
                mod = tmp_obj.modifiers.new(name="PG_Decimate", type="DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = max(1e-4, min(1.0, float(safe_target) / float(cur_faces)))
                if hasattr(mod, "use_collapse_triangulate"):
                    mod.use_collapse_triangulate = True
                if delimit:
                    mod.delimit = delimit

                depsgraph = bpy.context.evaluated_depsgraph_get()
                eval_obj = tmp_obj.evaluated_get(depsgraph)
                eval_mesh = eval_obj.to_mesh()
                try:
                    if len(eval_mesh.polygons) > 0:
                        bm.clear()
                        bm.from_mesh(eval_mesh)
                        if scale_to_unit != 1.0:
                            inv_scale = 1.0 / scale_to_unit
                            for v in bm.verts:
                                v.co *= inv_scale
                        ran_ok = True
                    else:
                        break
                finally:
                    eval_obj.to_mesh_clear()
            finally:
                bpy.data.objects.remove(tmp_obj, do_unlink=True)
                bpy.data.meshes.remove(tmp_mesh)

            if len(bm.faces) >= cur_faces:
                break

        if ran_ok and bm.faces:
            _cleanup_degenerate_faces(bm, area_eps=area_eps, dist_eps=weld_dist)
            bm.normal_update()
        return ran_ok


def _run_blender_decimate_fallback(bm: bmesh.types.BMesh, target_tris: int, lock_features: bool) -> None:
    """Fallback using Blender's C-level DECIMATE modifier and edge collapse for extreme targets."""
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    safe_target = max(1, target_tris)
    diag = bmesh_bbox_diag(bm)
    weld_dist = weld_distance_epsilon(diag)
    area_eps = face_area_epsilon(diag)

    if safe_target >= 4 and len(bm.faces) > safe_target:
        decimate_collapse_bmesh(
            bm,
            target_tris=safe_target,
            lock_features=lock_features,
            delimit_materials=True,
            delimit_seams=True,
        )

    # Final shortest-edge collapse when target < 4 or DECIMATE hit its 4-face floor.
    while count_bmesh_tris(bm) > safe_target and len(bm.faces) > 1 and bm.edges:
        before_faces = len(bm.faces)
        shortest = min(bm.edges, key=lambda e: e.calc_length())
        bmesh.ops.collapse(bm, edges=[shortest])
        if len(bm.faces) >= before_faces:
            break

    _cleanup_degenerate_faces(bm, area_eps=area_eps, dist_eps=weld_dist)


def simplify_bmesh(bm: bmesh.types.BMesh, config: SimplifyConfig | None = None) -> SimplifyReport:
    """Simplify ``bm`` in place while respecting sharp features and optional coplanar cleanup."""
    cfg = config or SimplifyConfig()
    initial_tris = count_bmesh_tris(bm)
    if initial_tris == 0:
        return SimplifyReport(0, 0, 0, False, cfg.lock_features)

    if initial_tris <= cfg.target_tris and not cfg.dissolve_coplanar:
        return SimplifyReport(
            initial_tris=initial_tris,
            coplanar_dissolved_edges=0,
            final_tris=initial_tris,
            used_fast_simplification=False,
            features_locked=cfg.lock_features,
        )

    with recentered_bmesh(bm):
        used_fast = False
        if count_bmesh_tris(bm) > cfg.target_tris:
            if cfg.mark_sharp_by_angle and cfg.lock_features and bm.edges:
                _mark_sharp_edges(bm, cfg.crease_angle_rad)

            used_decimate = False
            if cfg.target_tris >= 4 and getattr(bpy.context, "scene", None) is not None:
                used_decimate = decimate_collapse_bmesh(
                    bm,
                    target_tris=cfg.target_tris,
                    lock_features=cfg.lock_features,
                    delimit_materials=True,
                    delimit_seams=True,
                )

            if not used_decimate:
                used_fast = _run_fast_simplification(
                    bm,
                    target_tris=cfg.target_tris,
                    lock_features=cfg.lock_features,
                    crease_angle_rad=cfg.crease_angle_rad,
                    coplanar_angle_rad=cfg.coplanar_angle_rad,
                    agg=cfg.aggressiveness,
                )
                if not used_fast:
                    _run_blender_decimate_fallback(
                        bm,
                        target_tris=cfg.target_tris,
                        lock_features=cfg.lock_features,
                    )

        coplanar_dissolved = 0
        if cfg.dissolve_coplanar and bm.faces:
            coplanar_dissolved = _dissolve_coplanar_interior_edges(
                bm,
                coplanar_angle_rad=cfg.coplanar_angle_rad,
                crease_angle_rad=cfg.crease_angle_rad,
            )

        if cfg.mark_sharp_by_angle and bm.edges:
            _mark_sharp_edges(bm, cfg.crease_angle_rad)

    final_tris = count_bmesh_tris(bm)
    return SimplifyReport(
        initial_tris=initial_tris,
        coplanar_dissolved_edges=coplanar_dissolved,
        final_tris=final_tris,
        used_fast_simplification=used_fast,
        features_locked=cfg.lock_features,
    )

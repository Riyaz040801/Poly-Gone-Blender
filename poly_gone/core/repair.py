"""Pre-pass mesh healing: debris purge, vertex weld, non-manifold cleanup, and Manifold repair."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy
import numpy as np

from ._deps import import_optional
from ._mesh_utils import (
    apply_bmesh_to_object,
    bmesh_bbox_diag,
    collect_face_islands,
    count_non_manifold_edges,
    face_area_epsilon,
    recentered_bmesh,
    transfer_material_indices,
    weld_distance_epsilon,
)


@dataclass(frozen=True, slots=True)
class RepairConfig:
    """Configuration for pre-pass mesh healing."""

    weld_distance: float = 0.0  # 0.0 -> auto-scale from bounding box diagonal
    purge_debris_islands: bool = True
    min_island_tris: int = 4
    min_island_area_ratio: float = 1e-4
    fill_small_holes: bool = True
    max_hole_sides: int = 4  # Tiny pinhole patch by default; force_watertight bumps to 4096
    use_manifold_boolean_union: bool = False
    force_watertight: bool = False
    skip_open_cut_fill: bool = False


@dataclass(frozen=True, slots=True)
class RepairReport:
    """Summary of repairs performed on a mesh."""

    removed_loose_verts: int
    removed_degenerate_faces: int
    welded_verts: int
    purged_debris_faces: int
    filled_holes: int
    manifold_repaired: bool
    final_non_manifold_edges: int


def _append_bmesh_triangles(
    dst_bm: bmesh.types.BMesh,
    verts_arr: np.ndarray,
    tris_arr: np.ndarray,
) -> None:
    """Append vertices and triangles from NumPy arrays into ``dst_bm``."""
    created_verts = [dst_bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in verts_arr]
    n_verts = len(created_verts)
    for tri in tris_arr:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if i0 == i1 or i1 == i2 or i0 == i2:
            continue
        if 0 <= i0 < n_verts and 0 <= i1 < n_verts and 0 <= i2 < n_verts:
            try:
                dst_bm.faces.new((created_verts[i0], created_verts[i1], created_verts[i2]))
            except ValueError:
                pass


def _try_manifold_union_or_clean(bm: bmesh.types.BMesh, force_watertight: bool) -> bool:
    """Boolean-union closed 2-manifold islands via manifold3d while keeping open shells intact."""
    manifold3d = import_optional("manifold3d")
    if manifold3d is None or not bm.faces:
        return False

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    islands = collect_face_islands(bm)
    if not islands:
        return False

    mesh_cls = getattr(manifold3d, "Mesh64", manifold3d.Mesh)
    v_dtype = np.float64 if mesh_cls is getattr(manifold3d, "Mesh64", None) else np.float32
    t_dtype = np.uint64 if mesh_cls is getattr(manifold3d, "Mesh64", None) else np.uint32

    manifolds = []
    preserved_open_islands: list[tuple[np.ndarray, np.ndarray]] = []

    for comp in islands:
        sub = bmesh.new()
        try:
            vert_map: dict[int, bmesh.types.BMVert] = {}
            for face in comp:
                new_verts = []
                for v in face.verts:
                    nv = vert_map.get(v.index)
                    if nv is None:
                        nv = sub.verts.new(v.co)
                        vert_map[v.index] = nv
                    new_verts.append(nv)
                try:
                    sub.faces.new(new_verts)
                except ValueError:
                    pass

            bmesh.ops.triangulate(sub, faces=sub.faces[:])
            sub.verts.ensure_lookup_table()
            sub.verts.index_update()
            sub.edges.ensure_lookup_table()
            if not sub.faces:
                continue

            verts_np = np.array([v.co[:] for v in sub.verts], dtype=v_dtype)
            tris_np = np.array(
                [[v.index for v in f.verts] for f in sub.faces if len(f.verts) == 3],
                dtype=t_dtype,
            )
            if len(tris_np) == 0:
                continue

            island_has_boundary = any(len(e.link_faces) == 1 for e in sub.edges)
            if island_has_boundary and not force_watertight:
                preserved_open_islands.append((verts_np, tris_np))
                continue

            try:
                m_mesh = mesh_cls(vert_properties=verts_np, tri_verts=tris_np).merge()
                mf = manifold3d.Manifold(m_mesh)
                if not mf.is_empty():
                    manifolds.append(mf)
                    continue
            except Exception:
                pass

            preserved_open_islands.append((verts_np, tris_np))
        finally:
            sub.free()

    # Only rewrite the mesh if we actually have >= 2 closed solids to union or forced cleanup.
    if not manifolds or (len(manifolds) == 1 and not force_watertight):
        return False

    ref_bm = bm.copy()
    try:
        if len(manifolds) == 1:
            combined = manifolds[0]
        else:
            combined = manifold3d.Manifold.batch_boolean(manifolds, manifold3d.OpType.Add)
        out_mesh = combined.to_mesh()
        out_verts = out_mesh.vert_properties
        out_tris = out_mesh.tri_verts
        if len(out_tris) == 0:
            return False

        bm.clear()
        _append_bmesh_triangles(bm, out_verts, out_tris)
        for s_verts, s_tris in preserved_open_islands:
            _append_bmesh_triangles(bm, s_verts, s_tris)
        _make_normals_consistent(bm)
        transfer_material_indices(ref_bm, bm)
        bm.normal_update()
        return True
    except Exception:
        return False
    finally:
        ref_bm.free()


def _remove_duplicate_faces(bm: bmesh.types.BMesh) -> int:
    """Delete faces that sit on exactly the same corners as another face."""
    seen: set[frozenset[bmesh.types.BMVert]] = set()
    extra: list[bmesh.types.BMFace] = []
    for face in bm.faces:
        corners = frozenset(face.verts)
        if corners in seen:
            extra.append(face)
        seen.add(corners)
    if extra:
        bmesh.ops.delete(bm, geom=extra, context="FACES_ONLY")
    return len(extra)


def _make_normals_consistent(bm: bmesh.types.BMesh) -> None:
    """Point the faces of closed parts outward, and give open parts one consistent side.

    An open sheet has no outside, so it keeps the side most of its area already faced.
    """
    bm.normal_update()
    before = {face: face.normal.copy() for face in bm.faces}
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    turned: list[bmesh.types.BMFace] = []
    for island in collect_face_islands(bm):
        if all(len(edge.link_faces) > 1 for face in island for edge in face.edges):
            continue
        if sum(face.normal.dot(before[face]) * face.calc_area() for face in island) < 0.0:
            turned.extend(island)
    if turned:
        bmesh.ops.reverse_faces(bm, faces=turned)
    bm.normal_update()


def repair_bmesh(bm: bmesh.types.BMesh, config: RepairConfig | None = None) -> RepairReport:
    """Repair a BMesh in place: purge debris/degenerates, weld, fix normals, and union solids."""
    cfg = config or RepairConfig()
    # Strip non-finite (NaN/Inf) vertices first so bounding-box math is never poisoned.
    non_finite_verts = [
        v for v in bm.verts if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z))
    ]
    if non_finite_verts:
        bmesh.ops.delete(bm, geom=non_finite_verts, context="VERTS")

    with recentered_bmesh(bm) as (_, scale):
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        diag = bmesh_bbox_diag(bm)
        area_eps = face_area_epsilon(diag)
        weld_dist = (cfg.weld_distance * scale) if cfg.weld_distance > 0.0 else weld_distance_epsilon(diag)

        # 1. Remove zero-area / degenerate faces and loose wire edges/verts.
        degen = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
        removed_degen = len(degen)
        if degen:
            bmesh.ops.delete(bm, geom=degen, context="FACES")

        loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
        removed_loose = len(loose_verts)
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

        # 2. Weld close vertices.
        before_weld = len(bm.verts)
        if before_weld > 0:
            # Join open edges only: closed parts that touch, or closed lips, must stay separate.
            open_verts = [v for v in bm.verts if not v.is_manifold or v.is_boundary]
            if open_verts:
                bmesh.ops.remove_doubles(bm, verts=open_verts, dist=weld_dist)
            tiny_edges = [e for e in bm.edges if e.calc_length() <= weld_dist]
            if tiny_edges:
                bmesh.ops.dissolve_degenerate(bm, edges=tiny_edges, dist=weld_dist)
        welded_verts = max(0, before_weld - len(bm.verts))

        # Re-clean any collapsed faces after welding.
        post_weld_degen = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
        if post_weld_degen:
            removed_degen += len(post_weld_degen)
            bmesh.ops.delete(bm, geom=post_weld_degen, context="FACES")
        removed_degen += _remove_duplicate_faces(bm)

        # 3. Purge tiny floating debris islands (never deleting the largest island or open-cut parts).
        purged_debris_faces = 0
        if cfg.purge_debris_islands and not cfg.skip_open_cut_fill and len(bm.faces) > 1:
            islands = collect_face_islands(bm)
            if len(islands) > 1:
                island_areas = [sum(f.calc_area() for f in comp) for comp in islands]
                total_area = sum(island_areas)
                largest_idx = max(range(len(islands)), key=lambda idx: island_areas[idx])
                to_delete: list[bmesh.types.BMFace] = []
                for idx, comp in enumerate(islands):
                    if idx == largest_idx:
                        continue
                    tri_est = sum(max(1, len(f.verts) - 2) for f in comp)
                    area_ratio = (island_areas[idx] / total_area) if total_area > 0.0 else 0.0
                    if tri_est <= cfg.min_island_tris and area_ratio <= cfg.min_island_area_ratio:
                        to_delete.extend(comp)
                if to_delete:
                    purged_debris_faces = len(to_delete)
                    bmesh.ops.delete(bm, geom=to_delete, context="FACES")

        # 4. Delete stray wire edges / remaining loose verts and split >2-face non-manifold fins.
        wire_edges = [e for e in bm.edges if len(e.link_faces) == 0]
        if wire_edges:
            bmesh.ops.delete(bm, geom=wire_edges, context="EDGES")
        stray_verts = [v for v in bm.verts if len(v.link_edges) == 0]
        if stray_verts:
            removed_loose += len(stray_verts)
            bmesh.ops.delete(bm, geom=stray_verts, context="VERTS")

        fin_edges = [e for e in bm.edges if len(e.link_faces) > 2]
        if fin_edges:
            bmesh.ops.split_edges(bm, edges=fin_edges)

        # 5. Recalculate consistent outward normals per component.
        _make_normals_consistent(bm)

        # 6. Fill boundary holes (tiny pinholes by default; up to 4096 edges when force_watertight=True).
        filled_holes = 0
        if not cfg.skip_open_cut_fill and (cfg.fill_small_holes or cfg.force_watertight) and bm.edges:
            boundary_edges = [e for e in bm.edges if len(e.link_faces) == 1]
            if boundary_edges:
                before_faces = len(bm.faces)
                hole_sides = max(cfg.max_hole_sides, 4096) if cfg.force_watertight else cfg.max_hole_sides
                bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=hole_sides)
                filled_holes = max(0, len(bm.faces) - before_faces)
                if filled_holes > 0:
                    _make_normals_consistent(bm)

        # 7. Optional Manifold boolean union across multiple closed shells / forced watertight pass.
        manifold_repaired = False
        if not cfg.skip_open_cut_fill and (cfg.use_manifold_boolean_union or cfg.force_watertight):
            islands_now = collect_face_islands(bm)
            nm_now = count_non_manifold_edges(bm)
            if cfg.force_watertight or len(islands_now) > 1 or nm_now > 0:
                manifold_repaired = _try_manifold_union_or_clean(bm, force_watertight=cfg.force_watertight)

        bm.edges.ensure_lookup_table()
        final_nm = count_non_manifold_edges(bm)

    return RepairReport(
        removed_loose_verts=removed_loose,
        removed_degenerate_faces=removed_degen,
        welded_verts=welded_verts,
        purged_debris_faces=purged_debris_faces,
        filled_holes=filled_holes,
        manifold_repaired=manifold_repaired,
        final_non_manifold_edges=final_nm,
    )


def repair_mesh_object(obj: bpy.types.Object, config: RepairConfig | None = None) -> RepairReport:
    """Repair a Blender MESH object's data in place and return a RepairReport."""
    return apply_bmesh_to_object(obj, lambda bm: repair_bmesh(bm, config=config))

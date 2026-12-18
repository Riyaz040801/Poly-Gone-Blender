"""Organic quad-dominant remeshing with symmetry, shrinkwrap re-projection, and pole cleanup."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..pipeline.solver_backends import OrganicSolverConfig, solve_organic_quads
from ._mesh_utils import (
    apply_bmesh_to_object,
    bmesh_bbox_diag,
    count_bmesh_tris,
    face_area_epsilon,
    transfer_material_indices,
    weld_distance_epsilon,
)
from .budget import DeviationMetrics, compute_deviation_metrics
from .symmetry import (
    SymmetryConfig,
    bisect_for_symmetry,
    has_any_axis,
    mirror_and_weld_symmetry,
)


_AXIS_INDEX: dict[str, int] = {"X": 0, "Y": 1, "Z": 2}
_AXIS_NORMAL: dict[str, Vector] = {
    "X": Vector((1.0, 0.0, 0.0)),
    "Y": Vector((0.0, 1.0, 0.0)),
    "Z": Vector((0.0, 0.0, 1.0)),
}


@dataclass(frozen=True, slots=True)
class OrganicRemeshConfig:
    """Configuration for organic field-aligned quad remeshing."""

    target_tris: int = 10000
    crease_angle_rad: float = math.radians(35.0)
    preserve_sharp: bool = True
    preserve_boundary: bool = True
    symmetry: SymmetryConfig = field(default_factory=SymmetryConfig)
    shrinkwrap_project: bool = True
    clean_poles: bool = True
    quadwild_executable: str = ""


@dataclass(frozen=True, slots=True)
class OrganicRemeshReport:
    """Summary of organic quad remeshing results and surface deviation."""

    initial_tris: int
    final_tris: int
    quad_faces: int
    quad_ratio: float
    backend_used: str
    symmetry_axes: tuple[str, ...]
    deviation: DeviationMetrics


def _mark_sharp_creases(bm: bmesh.types.BMesh, crease_angle_rad: float) -> None:
    """Mark edges exceeding ``crease_angle_rad`` as sharp so QuadriFlow preserves creases."""
    bm.edges.ensure_lookup_table()
    bm.normal_update()
    for edge in bm.edges:
        if len(edge.link_faces) == 2 and edge.is_contiguous:
            n0 = edge.link_faces[0].normal
            n1 = edge.link_faces[1].normal
            if n0.length > 0.0 and n1.length > 0.0:
                if n0.angle(n1, 0.0) >= crease_angle_rad:
                    edge.smooth = False


def _strip_symmetry_plane_caps(
    bm: bmesh.types.BMesh,
    symmetry_axes: tuple[str, ...],
    diag: float,
    weld_distance: float,
) -> None:
    """Re-bisect along ``symmetry_axes`` and strip solver-generated symmetry-plane cap faces."""
    if not symmetry_axes or not bm.faces or not bm.verts or diag <= 1e-12:
        return
    est_edge = diag / max(4.0, math.sqrt(max(4, len(bm.faces))))
    cap_tol = max(
        weld_distance_epsilon(diag),
        weld_distance,
        min(diag * 2e-3, est_edge * 0.25),
    )
    area_eps = face_area_epsilon(diag)

    for axis_name in symmetry_axes:
        axis_idx = _AXIS_INDEX.get(axis_name)
        plane_no = _AXIS_NORMAL.get(axis_name)
        if axis_idx is None or plane_no is None or not bm.faces:
            continue
        if not any(v.co[axis_idx] > cap_tol for v in bm.verts):
            continue

        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=cap_tol,
            plane_co=Vector((0.0, 0.0, 0.0)),
            plane_no=plane_no,
            use_snap_center=True,
            clear_outer=False,
            clear_inner=True,
        )
        cap_faces = [
            f for f in bm.faces if all(abs(v.co[axis_idx]) <= cap_tol for v in f.verts)
        ]
        if cap_faces and len(cap_faces) < len(bm.faces):
            bmesh.ops.delete(bm, geom=cap_faces, context="FACES")

        degen = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
        if degen:
            bmesh.ops.delete(bm, geom=degen, context="FACES")
        wire = [e for e in bm.edges if len(e.link_faces) == 0]
        if wire:
            bmesh.ops.delete(bm, geom=wire, context="EDGES")
        loose = [v for v in bm.verts if len(v.link_edges) == 0]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")

    if bm.faces:
        bm.normal_update()


def _project_verts_to_bvh(
    ref_bvh: BVHTree,
    verts: Iterable[bmesh.types.BMVert],
    symmetry_axes: tuple[str, ...],
    sym_snap_tol: float,
) -> None:
    """Project vertices onto ``ref_bvh`` while keeping symmetry seam vertices pinned."""
    sym_indices = [_AXIS_INDEX[ax] for ax in symmetry_axes if ax in _AXIS_INDEX]
    for v in verts:
        if not v.is_valid:
            continue
        pinned_axes = [
            idx for idx in sym_indices if v.is_boundary and abs(v.co[idx]) <= sym_snap_tol
        ]
        hit_loc, _, _, _ = ref_bvh.find_nearest(v.co)
        if hit_loc is not None:
            v.co = hit_loc.copy()
            for idx in pinned_axes:
                v.co[idx] = 0.0


def _clean_poles_and_degenerates(
    bm: bmesh.types.BMesh,
    ref_bvh: BVHTree | None,
    cfg: OrganicRemeshConfig,
    symmetry_axes: tuple[str, ...],
    diag: float,
) -> None:
    """Dissolve 2-edge interior verts, relax high-valence poles, and re-project."""
    area_eps = face_area_epsilon(diag)
    sym_snap_tol = max(weld_distance_epsilon(diag), cfg.symmetry.weld_distance)

    degen = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
    if degen:
        bmesh.ops.delete(bm, geom=degen, context="FACES")

    loose = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    two_edge_verts = [
        v
        for v in bm.verts
        if len(v.link_edges) == 2
        and not v.is_boundary
        and not any((not e.smooth or e.seam) for e in v.link_edges)
    ]
    if two_edge_verts:
        bmesh.ops.dissolve_verts(
            bm,
            verts=two_edge_verts,
            use_face_split=False,
            use_boundary_tear=False,
        )
        post_degen = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
        if post_degen:
            bmesh.ops.delete(bm, geom=post_degen, context="FACES")

    high_poles = [
        v
        for v in bm.verts
        if len(v.link_edges) >= 6
        and not v.is_boundary
        and not (cfg.preserve_sharp and any((not e.smooth or e.seam) for e in v.link_edges))
    ]
    if high_poles:
        for _ in range(2):
            bmesh.ops.smooth_vert(
                bm,
                verts=high_poles,
                factor=0.35,
                use_axis_x=True,
                use_axis_y=True,
                use_axis_z=True,
            )
        if ref_bvh is not None:
            _project_verts_to_bvh(ref_bvh, high_poles, symmetry_axes, sym_snap_tol)

    if bm.faces:
        bm.normal_update()


def remesh_organic_bmesh(
    bm: bmesh.types.BMesh,
    config: OrganicRemeshConfig | None = None,
) -> OrganicRemeshReport:
    """Remesh ``bm`` into clean quad-dominant organic topology in place."""
    cfg = config or OrganicRemeshConfig()
    initial_tris = count_bmesh_tris(bm)
    if initial_tris == 0 or not bm.verts or not bm.faces:
        return OrganicRemeshReport(
            initial_tris=0,
            final_tris=0,
            quad_faces=0,
            quad_ratio=0.0,
            backend_used="NONE",
            symmetry_axes=(),
            deviation=DeviationMetrics(0.0, 0.0, 0.0),
        )

    ref_bm = bm.copy()
    try:
        ref_bm.verts.ensure_lookup_table()
        ref_bm.faces.ensure_lookup_table()
        diag = bmesh_bbox_diag(ref_bm)
        bvh_eps = max(1e-9, diag * 1e-6)
        ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=bvh_eps) if diag > 1e-12 else None

        if cfg.preserve_sharp and bm.edges:
            _mark_sharp_creases(bm, cfg.crease_angle_rad)

        symmetry_axes: tuple[str, ...] = ()
        if has_any_axis(cfg.symmetry):
            symmetry_axes = bisect_for_symmetry(bm, cfg.symmetry)

        sym_factor = 2 ** len(symmetry_axes)
        # Quads count as 2 tris; divide by symmetry factor so mirrored output matches target_tris.
        half_target_quads = max(4, round(max(2, cfg.target_tris) / (2.0 * sym_factor)))

        pre_solve_bm = bm.copy()
        try:
            solver_result = solve_organic_quads(
                bm,
                OrganicSolverConfig(
                    target_faces=half_target_quads,
                    preserve_sharp=cfg.preserve_sharp,
                    preserve_boundary=cfg.preserve_boundary or bool(symmetry_axes),
                    seed=0,
                    quadwild_executable=cfg.quadwild_executable,
                ),
            )
            backend_used = solver_result.backend_used

            if symmetry_axes and bm.faces:
                _strip_symmetry_plane_caps(
                    bm,
                    symmetry_axes=symmetry_axes,
                    diag=diag,
                    weld_distance=cfg.symmetry.weld_distance,
                )

            sym_snap_tol = max(weld_distance_epsilon(diag), cfg.symmetry.weld_distance)
            if cfg.shrinkwrap_project and ref_bvh is not None and bm.verts:
                _project_verts_to_bvh(ref_bvh, bm.verts[:], symmetry_axes, sym_snap_tol)
                if bm.faces:
                    bm.normal_update()

            if cfg.clean_poles and bm.faces:
                _clean_poles_and_degenerates(
                    bm,
                    ref_bvh=ref_bvh,
                    cfg=cfg,
                    symmetry_axes=symmetry_axes,
                    diag=diag,
                )

            # Never wipe a non-empty mesh if solver + projection/cleanup collapsed all faces.
            if not bm.faces and pre_solve_bm.faces:
                bm.clear()
                fallback_copy = pre_solve_bm.copy()
                try:
                    tris = [f for f in fallback_copy.faces if len(f.verts) == 3]
                    if tris:
                        bmesh.ops.join_triangles(
                            fallback_copy,
                            faces=tris,
                            cmp_seam=True,
                            cmp_sharp=cfg.preserve_sharp,
                            cmp_materials=True,
                        )
                    fallback_copy.verts.ensure_lookup_table()
                    fallback_copy.verts.index_update()
                    vmap = {v.index: bm.verts.new(v.co) for v in fallback_copy.verts}
                    for f in fallback_copy.faces:
                        try:
                            bm.faces.new([vmap[v.index] for v in f.verts])
                        except ValueError:
                            pass
                    backend_used = "JOIN_TRIANGLES"
                finally:
                    fallback_copy.free()
        finally:
            pre_solve_bm.free()

        if symmetry_axes and bm.faces:
            _strip_symmetry_plane_caps(
                bm,
                symmetry_axes=symmetry_axes,
                diag=diag,
                weld_distance=cfg.symmetry.weld_distance,
            )
            mirror_and_weld_symmetry(
                bm,
                symmetry_axes,
                weld_distance=cfg.symmetry.weld_distance,
            )

        transfer_material_indices(ref_bm, bm)
        if bm.faces:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.normal_update()

        final_tris = count_bmesh_tris(bm)
        quad_faces = sum(1 for f in bm.faces if len(f.verts) == 4)
        quad_ratio = (quad_faces / len(bm.faces)) if bm.faces else 0.0
        deviation = compute_deviation_metrics(ref_bm, bm)

        return OrganicRemeshReport(
            initial_tris=initial_tris,
            final_tris=final_tris,
            quad_faces=quad_faces,
            quad_ratio=quad_ratio,
            backend_used=backend_used,
            symmetry_axes=symmetry_axes,
            deviation=deviation,
        )
    finally:
        ref_bm.free()


def remesh_organic_object(
    obj: bpy.types.Object,
    config: OrganicRemeshConfig | None = None,
) -> OrganicRemeshReport:
    """Remesh a Blender MESH object's data in place using the organic quad pipeline."""
    return apply_bmesh_to_object(obj, lambda bm: remesh_organic_bmesh(bm, config=config))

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
    count_non_manifold_edges,
    face_area_epsilon,
    transfer_material_indices,
    weld_distance_epsilon,
)
from .budget import DeviationMetrics, compute_deviation_metrics
from .simplify import SimplifyConfig, decimate_collapse_bmesh, simplify_bmesh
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
    force_watertight: bool = False
    max_deviation_pct: float = 2.5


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


def _restore_bmesh_from_copy(src_bm: bmesh.types.BMesh, dst_bm: bmesh.types.BMesh) -> None:
    """Restore ``dst_bm`` from ``src_bm`` preserving faces, materials, seams, and sharp flags."""
    dst_bm.clear()
    src_bm.verts.ensure_lookup_table()
    src_bm.verts.index_update()
    vmap = {v.index: dst_bm.verts.new(v.co) for v in src_bm.verts}
    for f in src_bm.faces:
        try:
            nf = dst_bm.faces.new([vmap[v.index] for v in f.verts])
            nf.smooth = f.smooth
            nf.material_index = f.material_index
        except ValueError:
            pass
    for e in src_bm.edges:
        v0 = vmap.get(e.verts[0].index)
        v1 = vmap.get(e.verts[1].index)
        if v0 is not None and v1 is not None:
            ne = dst_bm.edges.get((v0, v1))
            if ne is not None:
                ne.smooth = e.smooth
                ne.seam = e.seam
    dst_bm.normal_update()


def _max_ref_loss_or_vert_drift_pct(ref_bm: bmesh.types.BMesh, out_bm: bmesh.types.BMesh) -> float:
    """Measure max % drift of ref verts/centroids -> out and out verts -> ref."""
    if not ref_bm.faces or not out_bm.faces or not out_bm.verts:
        return 0.0
    diag = bmesh_bbox_diag(ref_bm)
    if diag <= 1e-12:
        return 0.0
    eps = max(1e-9, diag * 1e-6)
    ref_bvh: BVHTree | None = None
    out_bvh: BVHTree | None = None
    try:
        ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=eps)
        out_bvh = BVHTree.FromBMesh(out_bm, epsilon=eps)
        max_d = 0.0
        step_rv = max(1, len(ref_bm.verts) // 5000)
        ref_bm.verts.ensure_lookup_table()
        for idx in range(0, len(ref_bm.verts), step_rv):
            _, _, _, d = out_bvh.find_nearest(ref_bm.verts[idx].co)
            if d is not None and math.isfinite(d) and d > max_d:
                max_d = d
        step_rf = max(1, len(ref_bm.faces) // 5000)
        ref_bm.faces.ensure_lookup_table()
        for idx in range(0, len(ref_bm.faces), step_rf):
            _, _, _, d = out_bvh.find_nearest(ref_bm.faces[idx].calc_center_median())
            if d is not None and math.isfinite(d) and d > max_d:
                max_d = d
        step_ov = max(1, len(out_bm.verts) // 5000)
        out_bm.verts.ensure_lookup_table()
        for idx in range(0, len(out_bm.verts), step_ov):
            _, _, _, d = ref_bvh.find_nearest(out_bm.verts[idx].co)
            if d is not None and math.isfinite(d) and d > max_d:
                max_d = d
        return max_d * (100.0 / diag)
    finally:
        if ref_bvh is not None:
            del ref_bvh
        if out_bvh is not None:
            del out_bvh


def _quadriflow_structure_valid(
    pre_bm: bmesh.types.BMesh,
    out_bm: bmesh.types.BMesh,
    max_deviation_pct: float,
    half_target_quads: int,
    has_symmetry: bool = False,
) -> bool:
    """Reject QuadriFlow outputs that cap open boundaries or cause structural blowups."""
    if not out_bm.faces:
        return False

    pre_bm.edges.ensure_lookup_table()
    out_bm.edges.ensure_lookup_table()
    bnd_before = sum(1 for e in pre_bm.edges if e.is_boundary)
    bnd_after = sum(1 for e in out_bm.edges if e.is_boundary)
    if bnd_before > 0:
        if bnd_after == 0:
            return False
        if not has_symmetry and bnd_after < int(bnd_before * 0.4):
            return False

    if max_deviation_pct > 0.0:
        has_non_manifold = count_non_manifold_edges(pre_bm) > 0
        pre_tris = max(1, count_bmesh_tris(pre_bm))
        reduction_ratio = float(pre_tris) / float(max(1, half_target_quads * 2))
        if has_non_manifold:
            effective_limit = max_deviation_pct
        else:
            # High-ratio quad retopology (e.g., 5120 -> 300 tris) introduces normal chordal sag.
            effective_limit = max(
                max_deviation_pct,
                min(10.0, max_deviation_pct + 0.65 * max(0.0, reduction_ratio - 2.0)),
            )

        if has_non_manifold or half_target_quads >= 60:
            dev = compute_deviation_metrics(pre_bm, out_bm)
            if dev.max_error_pct > effective_limit:
                return False
        else:
            if _max_ref_loss_or_vert_drift_pct(pre_bm, out_bm) > effective_limit:
                return False

    return True


def _run_delimited_decimate_join_fallback(
    bm: bmesh.types.BMesh,
    target_tris: int,
    preserve_sharp: bool,
    crease_angle_rad: float,
) -> None:
    """Safe fallback: delimited DECIMATE(SHARP|SEAM|MATERIAL) + planar join_triangles(<=5 deg)."""
    safe_target = max(4, int(target_tris))
    if preserve_sharp and bm.edges:
        _mark_sharp_creases(bm, crease_angle_rad)

    if count_bmesh_tris(bm) > safe_target:
        ok = decimate_collapse_bmesh(
            bm,
            target_tris=safe_target,
            lock_features=preserve_sharp,
            delimit_materials=True,
            delimit_seams=True,
        )
        if not ok:
            simplify_bmesh(
                bm,
                SimplifyConfig(
                    target_tris=safe_target,
                    crease_angle_rad=crease_angle_rad,
                    dissolve_coplanar=False,
                    lock_features=preserve_sharp,
                    mark_sharp_by_angle=False,
                ),
            )

    if bm.faces:
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bmesh.ops.join_triangles(
            bm,
            faces=bm.faces[:],
            cmp_seam=True,
            cmp_sharp=bool(preserve_sharp),
            cmp_materials=True,
            angle_face_threshold=min(crease_angle_rad, math.radians(5.0)),
            angle_shape_threshold=math.radians(90.0),
        )
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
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
    ref_bvh: BVHTree | None = None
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

            # Forbid silent VOXEL_QUADRIFLOW fallback when force_watertight=False.
            reject_to_fallback = False
            if backend_used == "VOXEL_QUADRIFLOW" and not cfg.force_watertight:
                reject_to_fallback = True
            elif backend_used == "JOIN_TRIANGLES":
                reject_to_fallback = True

            if not reject_to_fallback:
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

                if backend_used in {"QUADRIFLOW", "VOXEL_QUADRIFLOW"}:
                    if not _quadriflow_structure_valid(
                        pre_solve_bm,
                        bm,
                        max_deviation_pct=cfg.max_deviation_pct,
                        half_target_quads=half_target_quads,
                        has_symmetry=bool(symmetry_axes),
                    ):
                        reject_to_fallback = True

            # Never commit collapsed, capped-boundary, or over-deviated solver outputs.
            if (reject_to_fallback or not bm.faces) and pre_solve_bm.faces:
                _restore_bmesh_from_copy(pre_solve_bm, bm)
                _run_delimited_decimate_join_fallback(
                    bm,
                    target_tris=max(4, half_target_quads * 2),
                    preserve_sharp=cfg.preserve_sharp,
                    crease_angle_rad=cfg.crease_angle_rad,
                )
                backend_used = "JOIN_TRIANGLES"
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
        if ref_bvh is not None:
            del ref_bvh
        ref_bm.free()


def remesh_organic_object(
    obj: bpy.types.Object,
    config: OrganicRemeshConfig | None = None,
) -> OrganicRemeshReport:
    """Remesh a Blender MESH object's data in place using the organic quad pipeline."""
    return apply_bmesh_to_object(obj, lambda bm: remesh_organic_bmesh(bm, config=config))

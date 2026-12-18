"""Origin-plane symmetry bisection, mirroring, and centerline welding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import bmesh
from mathutils import Matrix, Vector

from ._mesh_utils import bmesh_bbox_diag, face_area_epsilon, weld_distance_epsilon


_AXIS_SPECS: tuple[tuple[str, int, Vector], ...] = (
    ("X", 0, Vector((1.0, 0.0, 0.0))),
    ("Y", 1, Vector((0.0, 1.0, 0.0))),
    ("Z", 2, Vector((0.0, 0.0, 1.0))),
)
_AXIS_INDEX: dict[str, int] = {"X": 0, "Y": 1, "Z": 2}


@dataclass(frozen=True, slots=True)
class SymmetryConfig:
    """Configuration for origin-plane symmetry enforcement."""

    axis_x: bool = False
    axis_y: bool = False
    axis_z: bool = False
    weld_distance: float = 0.0  # 0.0 -> auto-scale from bounding box diagonal


@dataclass(frozen=True, slots=True)
class SymmetryReport:
    """Summary of symmetry mirror-and-weld operations."""

    axes_applied: tuple[str, ...]
    initial_faces: int
    final_faces: int


def has_any_axis(cfg: SymmetryConfig) -> bool:
    """Return True if at least one symmetry axis is enabled."""
    return bool(cfg.axis_x or cfg.axis_y or cfg.axis_z)


def _cleanup_stray_and_degenerate(bm: bmesh.types.BMesh, area_eps: float) -> None:
    """Remove degenerate faces, stray wire edges, and isolated vertices."""
    degen_faces = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
    if degen_faces:
        bmesh.ops.delete(bm, geom=degen_faces, context="FACES")
    wire_edges = [e for e in bm.edges if len(e.link_faces) == 0]
    if wire_edges:
        bmesh.ops.delete(bm, geom=wire_edges, context="EDGES")
    loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")


def _restore_bmesh(dst_bm: bmesh.types.BMesh, src_bm: bmesh.types.BMesh) -> None:
    """Replace ``dst_bm`` contents with a copy of ``src_bm`` via temporary mesh transfer."""
    dst_bm.clear()
    vert_map: dict[int, bmesh.types.BMVert] = {}
    src_bm.verts.ensure_lookup_table()
    src_bm.verts.index_update()
    for v in src_bm.verts:
        vert_map[v.index] = dst_bm.verts.new(v.co)
    for f in src_bm.faces:
        try:
            nf = dst_bm.faces.new([vert_map[v.index] for v in f.verts])
            nf.smooth = f.smooth
            nf.material_index = f.material_index
        except ValueError:
            pass
    dst_bm.verts.index_update()
    edge_map = {
        (min(e.verts[0].index, e.verts[1].index), max(e.verts[0].index, e.verts[1].index)): e
        for e in dst_bm.edges
    }
    for e in src_bm.edges:
        i0, i1 = e.verts[0].index, e.verts[1].index
        ne = edge_map.get((min(i0, i1), max(i0, i1)))
        if ne is not None:
            ne.smooth = e.smooth
            ne.seam = e.seam
    dst_bm.normal_update()


def bisect_for_symmetry(
    bm: bmesh.types.BMesh,
    config: SymmetryConfig | None = None,
) -> tuple[str, ...]:
    """Bisect ``bm`` across enabled X/Y/Z origin planes, keeping the ``+`` half.

    Returns the tuple of axes actually bisected/kept (e.g. ``("X", "Y")``).
    Guards empty meshes and single-sided ``-``/planar meshes so geometry is never wiped.
    """
    cfg = config or SymmetryConfig()
    if not has_any_axis(cfg) or not bm.verts or not bm.faces:
        return ()

    enabled = {
        "X": bool(cfg.axis_x),
        "Y": bool(cfg.axis_y),
        "Z": bool(cfg.axis_z),
    }

    applied: list[str] = []
    for axis_name, axis_idx, plane_no in _AXIS_SPECS:
        if not enabled[axis_name] or not bm.verts or not bm.faces:
            continue

        diag = bmesh_bbox_diag(bm)
        if diag <= 1e-12:
            break
        weld_dist = cfg.weld_distance if cfg.weld_distance > 0.0 else weld_distance_epsilon(diag)
        area_eps = face_area_epsilon(diag)

        # Skip axis if the mesh lies entirely on the plane or strictly in the `-` half.
        if not any(v.co[axis_idx] > weld_dist for v in bm.verts):
            continue

        snapshot = bm.copy()
        try:
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
            bmesh.ops.bisect_plane(
                bm,
                geom=geom,
                dist=weld_dist,
                plane_co=Vector((0.0, 0.0, 0.0)),
                plane_no=plane_no,
                use_snap_center=True,
                clear_outer=False,
                clear_inner=True,
            )

            # Remove any cap faces lying flat on the symmetry plane to avoid internal fins on mirror.
            plane_faces = [
                f for f in bm.faces if all(abs(v.co[axis_idx]) <= weld_dist for v in f.verts)
            ]
            if plane_faces:
                bmesh.ops.delete(bm, geom=plane_faces, context="FACES")

            _cleanup_stray_and_degenerate(bm, area_eps)

            if not bm.faces or not bm.verts:
                _restore_bmesh(bm, snapshot)
                continue

            applied.append(axis_name)
        finally:
            snapshot.free()

    if bm.faces:
        bm.normal_update()
    return tuple(applied)


def mirror_and_weld_symmetry(
    bm: bmesh.types.BMesh,
    axes: Iterable[str],
    weld_distance: float = 0.0,
) -> SymmetryReport:
    """Mirror ``bm`` across ``axes`` in reverse order, weld centerline verts, and fix normals."""
    initial_faces = len(bm.faces)
    valid_axes: list[str] = []
    for raw in axes:
        key = str(raw).upper()
        if key in _AXIS_INDEX and key not in valid_axes:
            valid_axes.append(key)

    if not valid_axes or not bm.verts or not bm.faces:
        return SymmetryReport(axes_applied=(), initial_faces=initial_faces, final_faces=initial_faces)

    identity = Matrix.Identity(4)
    for axis_name in reversed(valid_axes):
        axis_idx = _AXIS_INDEX[axis_name]
        diag = bmesh_bbox_diag(bm)
        weld_dist = weld_distance if weld_distance > 0.0 else weld_distance_epsilon(diag)
        area_eps = face_area_epsilon(diag)

        # Snap boundary seam vertices within weld_dist onto the origin plane so mirror welds cleanly.
        for v in bm.verts:
            if v.is_boundary and abs(v.co[axis_idx]) <= weld_dist:
                v.co[axis_idx] = 0.0

        before_faces = set(bm.faces[:])
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.mirror(
            bm,
            geom=geom,
            matrix=identity,
            merge_dist=weld_dist,
            axis=axis_name,
        )

        # Mirror flips winding of newly generated faces; restore consistent orientation per-half.
        new_faces = [f for f in bm.faces if f not in before_faces]
        if new_faces:
            bmesh.ops.reverse_faces(bm, faces=new_faces)

        # Weld any remaining centerline vertices within weld_dist.
        centerline = [v for v in bm.verts if abs(v.co[axis_idx]) <= weld_dist]
        if len(centerline) > 1:
            bmesh.ops.remove_doubles(bm, verts=centerline, dist=weld_dist)

        _cleanup_stray_and_degenerate(bm, area_eps)

    if bm.faces:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.normal_update()

    return SymmetryReport(
        axes_applied=tuple(valid_axes),
        initial_faces=initial_faces,
        final_faces=len(bm.faces),
    )

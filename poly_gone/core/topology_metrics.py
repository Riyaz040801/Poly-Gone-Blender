"""Objective quad/edge-flow topology metrics and quality gates for Poly Gone."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import bpy

from ._mesh_utils import count_bmesh_tris, count_non_manifold_edges
from .budget import compute_deviation_metrics


_FINITE_COORD_LIMIT = 1e30
_SLIVER_ASPECT_THRESHOLD = 4.0
_FOLDED_CORNER_ANGLE_RAD = math.radians(175.0)
_SHARP_CORNER_ANGLE_RAD = math.radians(60.0)


@dataclass(frozen=True, slots=True)
class TopologyMetrics:
    """Objective geometry and quad edge-flow metrics for a mesh or BMesh."""

    face_count: int
    quad_count: int
    tri_count: int
    ngon_count: int
    quad_ratio: float
    interior_vert_count: int
    val4_ratio: float | None
    pole_3: int
    pole_5: int
    pole_6p: int
    pole_6p_ratio: float
    sliver_ratio: float
    folded_quad_count: int
    boundary_edges: int
    non_manifold_edges: int
    max_error_pct: float
    output_face_cap_ok: bool


def _is_finite_xyz(x: float, y: float, z: float) -> bool:
    """Return True when all coordinates are finite and below Blender's FLT_MAX clamp."""
    return (
        math.isfinite(x)
        and math.isfinite(y)
        and math.isfinite(z)
        and abs(x) < _FINITE_COORD_LIMIT
        and abs(y) < _FINITE_COORD_LIMIT
        and abs(z) < _FINITE_COORD_LIMIT
    )


def _bmesh_all_verts_finite(bm: bmesh.types.BMesh) -> bool:
    """Return True when every vertex coordinate in ``bm`` is finite and sane."""
    for v in bm.verts:
        co = v.co
        if not _is_finite_xyz(co.x, co.y, co.z):
            return False
    return True


def _is_sharp_corner_vert(vert: bmesh.types.BMVert) -> bool:
    """Return True for pure sharp valence-3 CAD corners (e.g., 6-quad cube corners).

    Such corners are mathematically constrained to valence 3 by three meeting crease
    edges and must not be penalized as bad interior flow. Higher-valence poles
    (``deg >= 6``) are never excluded so boolean bevel corners stay visible.
    """
    link_edges = vert.link_edges
    if len(link_edges) != 3:
        return False
    for edge in link_edges:
        if len(edge.link_faces) != 2:
            return False
        if not edge.smooth:
            continue
        f0, f1 = edge.link_faces[0], edge.link_faces[1]
        n0, n1 = f0.normal, f1.normal
        if n0.length <= 1e-12 or n1.length <= 1e-12:
            return False
        if n0.angle(n1, 0.0) < _SHARP_CORNER_ANGLE_RAD:
            return False
    return True


def _is_sliver_face(face: bmesh.types.BMFace, threshold: float = _SLIVER_ASPECT_THRESHOLD) -> bool:
    """Return True when a face's ``max_edge / min_edge`` aspect ratio exceeds ``threshold``."""
    edges = face.edges
    if not edges:
        return False
    min_len = math.inf
    max_len = 0.0
    for edge in edges:
        c0 = edge.verts[0].co
        c1 = edge.verts[1].co
        if not (_is_finite_xyz(c0.x, c0.y, c0.z) and _is_finite_xyz(c1.x, c1.y, c1.z)):
            return True
        length = (c1 - c0).length
        if not math.isfinite(length):
            return True
        if length < min_len:
            min_len = length
        if length > max_len:
            max_len = length
    if min_len <= 1e-12:
        return True
    return (max_len / min_len) > threshold


def _is_folded_quad(face: bmesh.types.BMFace) -> bool:
    """Return True if a quad has a corner angle >= 175 deg or flipped corner cross vs normal."""
    verts = face.verts
    if len(verts) != 4:
        return False
    normal = face.normal
    has_normal = (
        _is_finite_xyz(normal.x, normal.y, normal.z) and normal.length > 1e-12
    )
    coords = [v.co for v in verts]
    for co in coords:
        if not _is_finite_xyz(co.x, co.y, co.z):
            return True

    for i in range(4):
        prev_co = coords[(i - 1) % 4]
        curr_co = coords[i]
        next_co = coords[(i + 1) % 4]
        e_in = prev_co - curr_co
        e_out = next_co - curr_co
        len_in = e_in.length
        len_out = e_out.length
        if not (math.isfinite(len_in) and math.isfinite(len_out)) or len_in <= 1e-12 or len_out <= 1e-12:
            return True
        angle = e_in.angle(e_out, _FOLDED_CORNER_ANGLE_RAD)
        if not math.isfinite(angle) or angle >= _FOLDED_CORNER_ANGLE_RAD:
            return True
        if has_normal:
            corner_cross = e_out.cross(e_in)
            if not _is_finite_xyz(corner_cross.x, corner_cross.y, corner_cross.z):
                return True
            if corner_cross.dot(normal) <= 0.0:
                return True
    return False


def compute_output_face_cap(input_tris: int, target_faces: int) -> int:
    """Compute a safe maximum allowed output face count to catch non-manifold blowups.

    Guards against solver explosions such as a 3-tri T-junction exploding into
    8,835 quads while leaving realistic headroom for patch-heavy hard-surface outputs.
    """
    safe_input = max(0, int(input_tris))
    if target_faces <= 0:
        return max(200, safe_input * 4)
    safe_target = max(1, int(target_faces))
    return min(
        max(safe_target * 3, max(200, safe_input * 4)),
        max(safe_target * 4, 250_000),
    )


def measure_bmesh_topology(
    bm: bmesh.types.BMesh,
    *,
    ref_bm: bmesh.types.BMesh | None = None,
    max_error_pct: float | None = None,
    target_faces: int | None = None,
    face_cap: int | None = None,
) -> TopologyMetrics:
    """Measure objective topology quality metrics directly on ``bm``."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    all_finite = _bmesh_all_verts_finite(bm)
    if all_finite and bm.faces:
        bm.normal_update()

    face_count = len(bm.faces)
    quad_count = 0
    tri_count = 0
    ngon_count = 0
    sliver_count = 0
    folded_quad_count = 0

    for face in bm.faces:
        n_verts = len(face.verts)
        if n_verts == 4:
            quad_count += 1
            if _is_folded_quad(face):
                folded_quad_count += 1
        elif n_verts == 3:
            tri_count += 1
        elif n_verts > 4:
            ngon_count += 1
        if _is_sliver_face(face):
            sliver_count += 1

    quad_ratio = (quad_count / face_count) if face_count > 0 else 0.0
    sliver_ratio = (sliver_count / face_count) if face_count > 0 else 0.0

    interior_vert_count = 0
    val4_count = 0
    pole_3 = 0
    pole_5 = 0
    pole_6p = 0

    for vert in bm.verts:
        if not vert.link_faces or vert.is_boundary:
            continue
        if any(len(edge.link_faces) != 2 for edge in vert.link_edges):
            continue
        if all_finite and _is_sharp_corner_vert(vert):
            continue
        interior_vert_count += 1
        degree = len(vert.link_edges)
        if degree == 4:
            val4_count += 1
        elif degree == 3:
            pole_3 += 1
        elif degree == 5:
            pole_5 += 1
        elif degree >= 6:
            pole_6p += 1

    val4_ratio: float | None = (
        (val4_count / interior_vert_count) if interior_vert_count > 0 else None
    )
    pole_6p_ratio = pole_6p / max(1, interior_vert_count)

    boundary_edges = sum(1 for edge in bm.edges if len(edge.link_faces) == 1)
    non_manifold_edges = count_non_manifold_edges(bm)

    if max_error_pct is not None:
        resolved_error_pct = float(max_error_pct)
    elif ref_bm is not None:
        if all_finite and _bmesh_all_verts_finite(ref_bm):
            dev = compute_deviation_metrics(ref_bm, bm)
            resolved_error_pct = (
                dev.max_error_pct if math.isfinite(dev.max_error_pct) else math.inf
            )
        else:
            resolved_error_pct = math.inf
    else:
        resolved_error_pct = 0.0 if all_finite else math.inf

    if face_cap is not None:
        output_face_cap_ok = face_count <= max(0, int(face_cap))
    elif target_faces is not None:
        input_tris = count_bmesh_tris(ref_bm) if ref_bm is not None else 0
        resolved_cap = compute_output_face_cap(input_tris, target_faces)
        output_face_cap_ok = face_count <= resolved_cap
    else:
        output_face_cap_ok = True

    return TopologyMetrics(
        face_count=face_count,
        quad_count=quad_count,
        tri_count=tri_count,
        ngon_count=ngon_count,
        quad_ratio=quad_ratio,
        interior_vert_count=interior_vert_count,
        val4_ratio=val4_ratio,
        pole_3=pole_3,
        pole_5=pole_5,
        pole_6p=pole_6p,
        pole_6p_ratio=pole_6p_ratio,
        sliver_ratio=sliver_ratio,
        folded_quad_count=folded_quad_count,
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        max_error_pct=resolved_error_pct,
        output_face_cap_ok=output_face_cap_ok,
    )


def measure_mesh_topology(
    mesh: bpy.types.Mesh,
    *,
    ref_mesh: bpy.types.Mesh | None = None,
    max_error_pct: float | None = None,
    target_faces: int | None = None,
    face_cap: int | None = None,
) -> TopologyMetrics:
    """Measure objective topology quality metrics on a Blender ``Mesh`` datablock."""
    bm = bmesh.new()
    ref_bm: bmesh.types.BMesh | None = None
    try:
        bm.from_mesh(mesh)
        if ref_mesh is not None:
            ref_bm = bmesh.new()
            ref_bm.from_mesh(ref_mesh)
        return measure_bmesh_topology(
            bm,
            ref_bm=ref_bm,
            max_error_pct=max_error_pct,
            target_faces=target_faces,
            face_cap=face_cap,
        )
    finally:
        bm.free()
        if ref_bm is not None:
            ref_bm.free()


def evaluate_topology_gate(
    metrics: TopologyMetrics,
    *,
    min_quad_ratio: float = 0.85,
    min_val4_ratio: float | None = 0.80,
    max_pole_6p_ratio: float = 0.05,
    max_sliver_ratio: float = 0.10,
    max_error_pct: float = 2.5,
    bnd_before: int = 0,
    allow_capped_boundary: bool = False,
) -> tuple[bool, list[str]]:
    """Evaluate ``metrics`` against topology acceptance thresholds.

    Skips the ``val4_ratio`` check when ``metrics.val4_ratio is None`` (e.g., 6-quad
    cubes, thin strips, or tiny bolts with zero interior flow vertices).
    """
    reasons: list[str] = []

    if not metrics.output_face_cap_ok:
        reasons.append(
            f"Output face count ({metrics.face_count}) exceeded safety face cap."
        )
    if metrics.face_count == 0:
        reasons.append("Output mesh has zero faces.")
    if metrics.quad_ratio < min_quad_ratio:
        reasons.append(
            f"Quad ratio {metrics.quad_ratio:.1%} is below minimum {min_quad_ratio:.1%}."
        )
    if (
        min_val4_ratio is not None
        and metrics.val4_ratio is not None
        and metrics.val4_ratio < min_val4_ratio
    ):
        reasons.append(
            f"Valence-4 ratio {metrics.val4_ratio:.1%} is below minimum {min_val4_ratio:.1%}."
        )
    if metrics.pole_6p_ratio > max_pole_6p_ratio:
        reasons.append(
            f"6+-pole ratio {metrics.pole_6p_ratio:.1%} exceeds maximum {max_pole_6p_ratio:.1%}."
        )
    if metrics.sliver_ratio > max_sliver_ratio:
        reasons.append(
            f"Sliver ratio {metrics.sliver_ratio:.1%} exceeds maximum {max_sliver_ratio:.1%}."
        )
    if not math.isfinite(metrics.max_error_pct) or metrics.max_error_pct > max_error_pct:
        reasons.append(
            f"Max surface error {metrics.max_error_pct:.2f}% exceeds maximum {max_error_pct:.2f}%."
        )
    if bnd_before > 0 and metrics.boundary_edges == 0 and not allow_capped_boundary:
        reasons.append(
            f"Open boundary ({bnd_before} edges) was capped shut in output mesh."
        )

    return (len(reasons) == 0, reasons)

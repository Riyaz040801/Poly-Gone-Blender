"""Viewport overlay data builder and background-safe SpaceView3D draw manager."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from ..core._mesh_utils import recentered_bmesh
from ..pipeline.runner import _get_owned_backup

DEFAULT_MAX_OVERLAY_TRIS = 250_000
_CAPPED_BVH_TRIS = 64_000
_CAPPED_LINE_FEATURES = 100_000
_COPLANAR_ANGLE_RAD = math.radians(2.0)
_HEATMAP_ALPHA = 0.55
_CREASE_COLOR = (0.15, 0.78, 1.0, 0.90)
_DEFECT_COLOR = (1.0, 0.15, 0.15, 0.95)
_POLE_COLOR = (1.0, 0.65, 0.0, 0.95)


@dataclass(frozen=True, slots=True)
class OverlayDisplayData:
    """Cached world-space geometry buffers for Poly Gone viewport overlays."""

    object_name: str
    crease_lines: tuple[tuple[float, float, float], ...]
    non_manifold_lines: tuple[tuple[float, float, float], ...]
    high_pole_points: tuple[tuple[float, float, float], ...]
    heatmap_tris: tuple[tuple[float, float, float], ...]
    heatmap_colors: tuple[tuple[float, float, float, float], ...]
    has_backup_ref: bool
    max_drift_pct: float


def _vec_tuple(co: Vector) -> tuple[float, float, float]:
    return (float(co.x), float(co.y), float(co.z))


def _safe_heatmap_max_pct(heatmap_max_pct: float) -> float:
    try:
        val = float(heatmap_max_pct)
    except (TypeError, ValueError):
        return 2.0
    if not math.isfinite(val) or val <= 0.0:
        return 2.0
    return max(val, 1e-6)


def _drift_to_rgba(
    drift_pct: float,
    heatmap_max_pct: float,
) -> tuple[float, float, float, float]:
    """Map surface drift percentage in ``[0, heatmap_max_pct]`` to green -> yellow -> red."""
    safe_max = _safe_heatmap_max_pct(heatmap_max_pct)
    if not math.isfinite(drift_pct):
        drift_pct = 0.0
    t = max(0.0, min(1.0, drift_pct / safe_max))
    if t <= 0.5:
        u = t * 2.0
        return (u, 1.0, 0.0, _HEATMAP_ALPHA)
    u = (t - 0.5) * 2.0
    return (1.0, 1.0 - u, 0.0, _HEATMAP_ALPHA)


def _tag_view3d_redraw(context: bpy.types.Context | None = None) -> None:
    """Request a redraw on all 3D Viewport regions when running with a GUI."""
    if bpy.app.background:
        return
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None and context is not None:
        wm = getattr(context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _extract_mesh_tris_numpy(mesh: bpy.types.Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(verts_float32, tris_int32)`` from a Blender Mesh via foreach_get."""
    n_verts = len(mesh.vertices)
    if n_verts == 0 or len(mesh.polygons) == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    mesh.calc_loop_triangles()
    n_tris = len(mesh.loop_triangles)
    if n_tris == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

    verts = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts)
    tris = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return verts.reshape(-1, 3), tris.reshape(-1, 3)


def _unpack_ref_proxy(
    ref_proxy: Any,
    backup_obj: bpy.types.Object | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Resolve ``ref_proxy`` (tuple/Mesh/Object) or ``backup_obj`` to ``(verts, tris)``."""
    if ref_proxy is not None:
        if isinstance(ref_proxy, tuple) and len(ref_proxy) == 2:
            pts, tris = ref_proxy
            return np.asarray(pts, dtype=np.float64), np.asarray(tris, dtype=np.int32)
        if isinstance(ref_proxy, bpy.types.Object) and ref_proxy.type == "MESH" and ref_proxy.data is not None:
            return _extract_mesh_tris_numpy(ref_proxy.data)
        if isinstance(ref_proxy, bpy.types.Mesh):
            return _extract_mesh_tris_numpy(ref_proxy)

    if backup_obj is not None and backup_obj.type == "MESH" and backup_obj.data is not None:
        return _extract_mesh_tris_numpy(backup_obj.data)
    return None


def _build_ref_bvh_and_diag(
    backup_obj: bpy.types.Object | None,
    shift: Vector,
    scale: float,
    max_overlay_tris: int = DEFAULT_MAX_OVERLAY_TRIS,
    ref_proxy: Any = None,
) -> tuple[BVHTree | None, float]:
    """Build a capped BVHTree and bounding-box diagonal without loading huge reference BMeshes."""
    if max_overlay_tris <= 0:
        return None, 0.0

    unpacked = _unpack_ref_proxy(ref_proxy, backup_obj)
    if unpacked is None:
        return None, 0.0

    verts, tris = unpacked
    n_verts = len(verts)
    n_tris = len(tris)
    if n_verts == 0 or n_tris == 0:
        return None, 0.0

    if n_tris > max_overlay_tris:
        cap = min(int(max_overlay_tris), _CAPPED_BVH_TRIS)
        idx = np.linspace(0, n_tris - 1, cap, dtype=np.int64)
        tris = tris[idx]

    # Drop triangles referencing invalid or non-finite vertices before BVHTree creation.
    valid_idx = (tris >= 0).all(axis=1) & (tris < n_verts).all(axis=1)
    if not valid_idx.all():
        tris = tris[valid_idx]
    if len(tris) == 0:
        return None, 0.0

    finite_verts = np.isfinite(verts).all(axis=1)
    if not finite_verts.all():
        tris = tris[finite_verts[tris].all(axis=1)]
    if len(tris) == 0:
        return None, 0.0

    if len(tris) != n_tris or not finite_verts.all():
        used = np.zeros(n_verts, dtype=bool)
        used[tris.ravel()] = True
        remap = np.empty(n_verts, dtype=np.int32)
        remap[used] = np.arange(int(used.sum()), dtype=np.int32)
        verts = verts[used]
        tris = remap[tris]

    pts_arr = verts.astype(np.float64, copy=False)
    if shift.length > 0.0 or scale != 1.0:
        shift_np = np.array((float(shift.x), float(shift.y), float(shift.z)), dtype=np.float64)
        pts_arr = (pts_arr - shift_np) * float(scale)

    min_co = pts_arr.min(axis=0)
    max_co = pts_arr.max(axis=0)
    diag = max(float(np.linalg.norm(max_co - min_co)), 1e-12)
    bvh_eps = max(1e-9, diag * 1e-6)
    ref_bvh = BVHTree.FromPolygons(
        pts_arr.tolist(),
        tris.tolist(),
        all_triangles=True,
        epsilon=bvh_eps,
    )
    return ref_bvh, diag


def _sample_ref_points(
    backup_obj: bpy.types.Object | None,
    shift: Vector,
    scale: float,
    ref_proxy: Any = None,
    max_samples: int = 20_000,
) -> list[list[float]]:
    """Return reference vertices and triangle centres in the recentered space."""
    unpacked = _unpack_ref_proxy(ref_proxy, backup_obj)
    if unpacked is None or len(unpacked[0]) == 0 or len(unpacked[1]) == 0:
        return []
    verts, tris = unpacked
    verts = verts.astype(np.float64, copy=False)
    half = max(1, max_samples // 2)
    tris = tris[:: max(1, len(tris) // half)]
    tris = tris[((tris >= 0) & (tris < len(verts))).all(axis=1)]
    # Only vertices used by faces: loose points have no surface to lose.
    points = np.concatenate((verts[np.unique(unpacked[1])[:: max(1, len(verts) // half)]], verts[tris].mean(axis=1)))
    points = points[np.isfinite(points).all(axis=1)]
    return ((points - np.array(shift[:], dtype=np.float64)) * float(scale)).tolist()


def _cap_and_world_lines(
    verts: np.ndarray,
    edge_pairs: np.ndarray,
    mat3: np.ndarray,
    loc: np.ndarray,
    max_lines: int,
) -> tuple[tuple[float, float, float], ...]:
    if len(edge_pairs) == 0 or max_lines <= 0:
        return ()
    if len(edge_pairs) > max_lines:
        idx = np.linspace(0, len(edge_pairs) - 1, max_lines, dtype=np.int64)
        edge_pairs = edge_pairs[idx]
    flat_pts = verts[edge_pairs.reshape(-1)].astype(np.float64, copy=False)
    world_pts = (flat_pts @ mat3.T) + loc
    return tuple((float(p[0]), float(p[1]), float(p[2])) for p in world_pts)


def _build_capped_numpy_overlay_data(
    obj: bpy.types.Object,
    mesh: bpy.types.Mesh,
    world_mat: Any,
    crease_angle_rad: float,
    has_backup_ref: bool,
    max_overlay_tris: int,
) -> OverlayDisplayData:
    """Fast BMesh-free capped overlay extraction for oversized target meshes (>250K tris)."""
    n_verts = len(mesh.vertices)
    n_edges = len(mesh.edges)
    if n_verts == 0 or n_edges == 0 or max_overlay_tris <= 0:
        return OverlayDisplayData(
            object_name=obj.name,
            crease_lines=(),
            non_manifold_lines=(),
            high_pole_points=(),
            heatmap_tris=(),
            heatmap_colors=(),
            has_backup_ref=has_backup_ref,
            max_drift_pct=0.0,
        )

    verts = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3)
    finite_verts = np.isfinite(verts).all(axis=1)

    edge_verts = np.empty(n_edges * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edge_verts)
    edge_verts = edge_verts.reshape(-1, 2)
    valid_edges = finite_verts[edge_verts].all(axis=1)

    n_loops = len(mesh.loops)
    n_polys = len(mesh.polygons)
    if n_loops > 0:
        loop_edges = np.empty(n_loops, dtype=np.int32)
        mesh.loops.foreach_get("edge_index", loop_edges)
        edge_link_counts = np.bincount(loop_edges, minlength=n_edges)
    else:
        loop_edges = np.empty(0, dtype=np.int32)
        edge_link_counts = np.zeros(n_edges, dtype=np.int32)

    non_manifold_mask = valid_edges & ((edge_link_counts == 0) | (edge_link_counts > 2))

    seams = np.empty(n_edges, dtype=bool)
    mesh.edges.foreach_get("use_seam", seams)

    sharp_attr = mesh.attributes.get("sharp_edge")
    if (
        sharp_attr is not None
        and sharp_attr.domain == "EDGE"
        and sharp_attr.data_type == "BOOLEAN"
        and len(sharp_attr.data) == n_edges
    ):
        sharp_flags = np.empty(n_edges, dtype=bool)
        sharp_attr.data.foreach_get("value", sharp_flags)
    else:
        sharp_flags = np.zeros(n_edges, dtype=bool)

    crease_mask = valid_edges & (edge_link_counts == 1) & seams
    if n_polys > 0 and n_loops > 0:
        two_edge_indices = np.flatnonzero(valid_edges & (edge_link_counts == 2))
        if len(two_edge_indices) > 0:
            edge_cap = min(int(max_overlay_tris), _CAPPED_LINE_FEATURES * 2)
            if len(two_edge_indices) > edge_cap:
                idx = np.linspace(0, len(two_edge_indices) - 1, edge_cap, dtype=np.int64)
                two_edge_indices = two_edge_indices[idx]

            check_mask = np.zeros(n_edges, dtype=bool)
            check_mask[two_edge_indices] = True
            two_loop_mask = check_mask[loop_edges]
            if np.any(two_loop_mask):
                loop_totals = np.empty(n_polys, dtype=np.int32)
                mesh.polygons.foreach_get("loop_total", loop_totals)
                poly_normals = np.empty(n_polys * 3, dtype=np.float32)
                mesh.polygons.foreach_get("normal", poly_normals)
                poly_normals = poly_normals.reshape(-1, 3)

                loop_poly = np.repeat(np.arange(n_polys, dtype=np.int32), loop_totals)
                le2 = loop_edges[two_loop_mask]
                lp2 = loop_poly[two_loop_mask]
                order = np.argsort(le2)
                le2_s = le2[order]
                lp2_s = lp2[order]
                edges_2 = le2_s[0::2]
                p0 = lp2_s[0::2]
                p1 = lp2_s[1::2]
                n0 = poly_normals[p0]
                n1 = poly_normals[p1]
                dots = np.clip(np.einsum("ij,ij->i", n0, n1), -1.0, 1.0)
                valid_norm = ((n0 * n0).sum(axis=1) > 0.0) & ((n1 * n1).sum(axis=1) > 0.0)
                cos_crease = math.cos(crease_angle_rad)
                cos_coplanar = math.cos(_COPLANAR_ANGLE_RAD)
                is_crease_2 = (
                    (valid_norm & (dots <= cos_crease))
                    | seams[edges_2]
                    | (sharp_flags[edges_2] & valid_norm & (dots < cos_coplanar))
                )
                crease_mask[edges_2[is_crease_2]] = True

    vert_valence = np.bincount(edge_verts.ravel(), minlength=n_verts)
    boundary_verts = np.zeros(n_verts, dtype=bool)
    bnd_edges = edge_verts[edge_link_counts == 1]
    if len(bnd_edges) > 0:
        boundary_verts[bnd_edges.ravel()] = True
    pole_indices = np.flatnonzero(finite_verts & (vert_valence >= 6) & (~boundary_verts))

    feature_cap = min(int(max_overlay_tris), _CAPPED_LINE_FEATURES)
    mat3 = np.array(world_mat.to_3x3(), dtype=np.float64)
    loc = np.array(world_mat.translation[:], dtype=np.float64)

    crease_lines = _cap_and_world_lines(
        verts,
        edge_verts[crease_mask],
        mat3,
        loc,
        feature_cap,
    )
    non_manifold_lines = _cap_and_world_lines(
        verts,
        edge_verts[non_manifold_mask],
        mat3,
        loc,
        feature_cap,
    )
    if len(pole_indices) > feature_cap:
        idx = np.linspace(0, len(pole_indices) - 1, feature_cap, dtype=np.int64)
        pole_indices = pole_indices[idx]
    if len(pole_indices) > 0:
        pole_world = (verts[pole_indices].astype(np.float64, copy=False) @ mat3.T) + loc
        high_pole_points = tuple((float(p[0]), float(p[1]), float(p[2])) for p in pole_world)
    else:
        high_pole_points = ()

    return OverlayDisplayData(
        object_name=obj.name,
        crease_lines=crease_lines,
        non_manifold_lines=non_manifold_lines,
        high_pole_points=high_pole_points,
        heatmap_tris=(),
        heatmap_colors=(),
        has_backup_ref=has_backup_ref,
        max_drift_pct=0.0,
    )


def build_overlay_data(
    obj: bpy.types.Object,
    crease_angle_rad: float = math.radians(35.0),
    heatmap_max_pct: float = 2.0,
    max_overlay_tris: int = DEFAULT_MAX_OVERLAY_TRIS,
    ref_proxy: Any = None,
) -> OverlayDisplayData:
    """Extract world-space creases, defects, high poles, and backup drift heatmap for ``obj``."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {getattr(obj, 'type', None)!r}")

    if obj.mode == "EDIT":
        obj.update_from_editmode()

    world_mat = obj.matrix_world.copy()
    backup_obj = _get_owned_backup(obj)
    has_backup_ref = (
        ref_proxy is not None
        or (
            backup_obj is not None
            and backup_obj.type == "MESH"
            and backup_obj.data is not None
        )
    )

    mesh = obj.data
    safe_cap = int(max_overlay_tris)
    if safe_cap <= 0 or len(mesh.polygons) > safe_cap:
        return _build_capped_numpy_overlay_data(
            obj,
            mesh,
            world_mat,
            crease_angle_rad=crease_angle_rad,
            has_backup_ref=has_backup_ref,
            max_overlay_tris=safe_cap,
        )
    if len(mesh.polygons) > 0:
        mesh.calc_loop_triangles()
        if len(mesh.loop_triangles) > safe_cap:
            return _build_capped_numpy_overlay_data(
                obj,
                mesh,
                world_mat,
                crease_angle_rad=crease_angle_rad,
                has_backup_ref=has_backup_ref,
                max_overlay_tris=safe_cap,
            )

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bad_verts = [
            v
            for v in bm.verts
            if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z))
        ]
        if bad_verts:
            bmesh.ops.delete(bm, geom=bad_verts, context="VERTS")

        crease_lines: list[tuple[float, float, float]] = []
        non_manifold_lines: list[tuple[float, float, float]] = []
        high_pole_points: list[tuple[float, float, float]] = []
        heatmap_tris: list[tuple[float, float, float]] = []
        heatmap_colors: list[tuple[float, float, float, float]] = []
        max_drift_pct = 0.0

        with recentered_bmesh(bm) as (shift, scale):
            inv_scale = (1.0 / scale) if scale != 0.0 else 1.0

            def _to_world(recentered_co: Vector) -> tuple[float, float, float]:
                local_co = (recentered_co * inv_scale) + shift
                return _vec_tuple(world_mat @ local_co)

            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.verts.index_update()
            bm.normal_update()

            for edge in bm.edges:
                linked = edge.link_faces
                n_linked = len(linked)
                if n_linked == 0 or n_linked > 2 or (n_linked == 2 and not edge.is_contiguous):
                    non_manifold_lines.append(_to_world(edge.verts[0].co))
                    non_manifold_lines.append(_to_world(edge.verts[1].co))
                elif n_linked == 1:
                    if edge.seam:
                        crease_lines.append(_to_world(edge.verts[0].co))
                        crease_lines.append(_to_world(edge.verts[1].co))
                else:
                    n0 = linked[0].normal
                    n1 = linked[1].normal
                    angle = n0.angle(n1, 0.0) if (n0.length > 0.0 and n1.length > 0.0) else 0.0
                    if (
                        angle >= crease_angle_rad
                        or edge.seam
                        or (not edge.smooth and angle > _COPLANAR_ANGLE_RAD)
                    ):
                        crease_lines.append(_to_world(edge.verts[0].co))
                        crease_lines.append(_to_world(edge.verts[1].co))

            for vert in bm.verts:
                if (
                    len(vert.link_edges) >= 6
                    and len(vert.link_faces) > 0
                    and not vert.is_boundary
                ):
                    high_pole_points.append(_to_world(vert.co))

            if has_backup_ref and bm.faces and bm.verts:
                ref_bvh, diag = _build_ref_bvh_and_diag(
                    backup_obj,
                    shift=shift,
                    scale=scale,
                    max_overlay_tris=safe_cap,
                    ref_proxy=ref_proxy,
                )
                if ref_bvh is not None and diag > 0.0:
                    safe_max_pct = _safe_heatmap_max_pct(heatmap_max_pct)
                    vert_drift = [0.0] * len(bm.verts)

                    def _raise_drift(verts: Any, dist: float | None) -> None:
                        if dist is None or not math.isfinite(dist):
                            return
                        drift_pct = (dist / diag) * 100.0
                        for v in verts:
                            vert_drift[v.index] = max(vert_drift[v.index], drift_pct)

                    for vert in bm.verts:
                        _raise_drift((vert,), ref_bvh.find_nearest(vert.co)[3])
                    for face in bm.faces:
                        if len(face.verts) <= 4:
                            _raise_drift(face.verts, ref_bvh.find_nearest(face.calc_center_median())[3])
                    # Look back from the original too, so lost holes and corners show up.
                    out_bvh = BVHTree.FromBMesh(bm, epsilon=max(1e-9, diag * 1e-6))
                    for point in _sample_ref_points(backup_obj, shift, scale, ref_proxy):
                        _, _, face_idx, dist = out_bvh.find_nearest(point)
                        if face_idx is not None:
                            _raise_drift(bm.faces[face_idx].verts, dist)

                    max_drift_pct = max(vert_drift, default=0.0)
                    vert_colors = {
                        i: _drift_to_rgba(drift, safe_max_pct) for i, drift in enumerate(vert_drift)
                    }

                    non_tris = [f for f in bm.faces if len(f.verts) > 3]
                    if non_tris:
                        bmesh.ops.triangulate(bm, faces=non_tris)
                        bm.normal_update()

                    offset_dist = diag * 5e-4
                    default_rgba = _drift_to_rgba(0.0, safe_max_pct)
                    for face in bm.faces:
                        if len(face.verts) != 3:
                            continue
                        normal = face.normal
                        offset = (
                            normal * offset_dist
                            if normal.length > 1e-8
                            else Vector((0.0, 0.0, 0.0))
                        )
                        for vert in face.verts:
                            heatmap_tris.append(_to_world(vert.co + offset))
                            heatmap_colors.append(vert_colors.get(vert.index, default_rgba))

        return OverlayDisplayData(
            object_name=obj.name,
            crease_lines=tuple(crease_lines),
            non_manifold_lines=tuple(non_manifold_lines),
            high_pole_points=tuple(high_pole_points),
            heatmap_tris=tuple(heatmap_tris),
            heatmap_colors=tuple(heatmap_colors),
            has_backup_ref=has_backup_ref,
            max_drift_pct=max_drift_pct,
        )
    finally:
        bm.free()


class OverlayManager:
    """Singleton manager for Poly Gone viewport diagnostic overlays and heatmaps."""

    _enabled: bool = False
    _draw_handler: Any = None
    _cached_data: OverlayDisplayData | None = None
    _crease_angle_rad: float = math.radians(35.0)
    _heatmap_max_pct: float = 2.0
    _show_creases: bool = True
    _show_defects: bool = True
    _show_heatmap: bool = True
    _uniform_shader: Any = None
    _smooth_shader: Any = None
    _batch_data_id: int | None = None
    _batches: dict[str, Any] = {}

    @classmethod
    def _invalidate_batches(cls) -> None:
        cls._batch_data_id = None
        cls._batches = {}

    @classmethod
    def _ensure_draw_handler(cls) -> None:
        if bpy.app.background or cls._draw_handler is not None:
            return
        cls._draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            cls._draw_callback,
            (),
            "WINDOW",
            "POST_VIEW",
        )

    @classmethod
    def _ensure_batches(cls, data: OverlayDisplayData, batch_for_shader: Any) -> dict[str, Any]:
        data_id = id(data)
        if cls._batch_data_id == data_id:
            return cls._batches

        batches: dict[str, Any] = {}
        if data.heatmap_tris and data.heatmap_colors:
            batches["heatmap"] = batch_for_shader(
                cls._smooth_shader,
                "TRIS",
                {"pos": data.heatmap_tris, "color": data.heatmap_colors},
            )
        if data.crease_lines:
            batches["creases"] = batch_for_shader(
                cls._uniform_shader,
                "LINES",
                {"pos": data.crease_lines},
            )
        if data.non_manifold_lines:
            batches["defects"] = batch_for_shader(
                cls._uniform_shader,
                "LINES",
                {"pos": data.non_manifold_lines},
            )
        if data.high_pole_points:
            batches["poles"] = batch_for_shader(
                cls._uniform_shader,
                "POINTS",
                {"pos": data.high_pole_points},
            )
        cls._batches = batches
        cls._batch_data_id = data_id
        return batches

    @classmethod
    def _draw_callback(cls) -> None:
        if not cls._enabled or bpy.app.background:
            return
        data = cls._cached_data
        if data is None:
            return

        target_obj = bpy.data.objects.get(data.object_name)
        if target_obj is None:
            cls._cached_data = None
            cls._invalidate_batches()
            return
        try:
            if target_obj.hide_get():
                return
        except Exception:
            pass

        import gpu
        from gpu_extras.batch import batch_for_shader

        if cls._uniform_shader is None:
            cls._uniform_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        if cls._smooth_shader is None:
            cls._smooth_shader = gpu.shader.from_builtin("SMOOTH_COLOR")

        batches = cls._ensure_batches(data, batch_for_shader)
        if not batches:
            return

        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("LESS_EQUAL")
        try:
            heatmap_batch = batches.get("heatmap")
            if cls._show_heatmap and heatmap_batch is not None:
                gpu.state.depth_mask_set(False)
                cls._smooth_shader.bind()
                heatmap_batch.draw(cls._smooth_shader)
                gpu.state.depth_mask_set(True)

            creases_batch = batches.get("creases")
            if cls._show_creases and creases_batch is not None:
                gpu.state.line_width_set(2.0)
                cls._uniform_shader.bind()
                cls._uniform_shader.uniform_float("color", _CREASE_COLOR)
                creases_batch.draw(cls._uniform_shader)

            defects_batch = batches.get("defects")
            if cls._show_defects and defects_batch is not None:
                gpu.state.line_width_set(3.0)
                cls._uniform_shader.bind()
                cls._uniform_shader.uniform_float("color", _DEFECT_COLOR)
                defects_batch.draw(cls._uniform_shader)

            poles_batch = batches.get("poles")
            if cls._show_defects and poles_batch is not None:
                gpu.state.point_size_set(6.0)
                cls._uniform_shader.bind()
                cls._uniform_shader.uniform_float("color", _POLE_COLOR)
                poles_batch.draw(cls._uniform_shader)
        finally:
            gpu.state.line_width_set(1.0)
            gpu.state.point_size_set(1.0)
            gpu.state.depth_mask_set(True)
            gpu.state.depth_test_set("NONE")
            gpu.state.blend_set("NONE")

    @classmethod
    def enable(
        cls,
        context: bpy.types.Context | None,
        obj: bpy.types.Object | None,
        crease_angle_rad: float = math.radians(35.0),
        heatmap_max_pct: float = 2.0,
        show_creases: bool = True,
        show_defects: bool = True,
        show_heatmap: bool = True,
        max_overlay_tris: int = DEFAULT_MAX_OVERLAY_TRIS,
        ref_proxy: Any = None,
    ) -> OverlayDisplayData | None:
        """Enable the viewport overlay for ``obj`` and cache its display buffers."""
        cls._crease_angle_rad = float(crease_angle_rad)
        cls._heatmap_max_pct = float(heatmap_max_pct)
        cls._show_creases = bool(show_creases)
        cls._show_defects = bool(show_defects)
        cls._show_heatmap = bool(show_heatmap)
        cls._enabled = True

        target = obj
        if target is None and context is not None:
            target = getattr(context, "active_object", None)

        cls._invalidate_batches()
        if target is not None and target.type == "MESH" and target.data is not None:
            cls._cached_data = build_overlay_data(
                target,
                crease_angle_rad=cls._crease_angle_rad,
                heatmap_max_pct=cls._heatmap_max_pct,
                max_overlay_tris=max_overlay_tris,
                ref_proxy=ref_proxy,
            )
        else:
            cls._cached_data = None

        cls._ensure_draw_handler()
        _tag_view3d_redraw(context)
        return cls._cached_data

    @classmethod
    def refresh(
        cls,
        context: bpy.types.Context | None = None,
        obj: bpy.types.Object | None = None,
        crease_angle_rad: float | None = None,
        heatmap_max_pct: float | None = None,
        show_creases: bool | None = None,
        show_defects: bool | None = None,
        show_heatmap: bool | None = None,
        max_overlay_tris: int = DEFAULT_MAX_OVERLAY_TRIS,
        ref_proxy: Any = None,
    ) -> OverlayDisplayData | None:
        """Rebuild cached overlay geometry for ``obj`` (or active/cached object)."""
        if crease_angle_rad is not None:
            cls._crease_angle_rad = float(crease_angle_rad)
        if heatmap_max_pct is not None:
            cls._heatmap_max_pct = float(heatmap_max_pct)
        if show_creases is not None:
            cls._show_creases = bool(show_creases)
        if show_defects is not None:
            cls._show_defects = bool(show_defects)
        if show_heatmap is not None:
            cls._show_heatmap = bool(show_heatmap)

        target = obj
        if target is None and context is not None:
            target = getattr(context, "active_object", None)
        if target is None and cls._cached_data is not None:
            target = bpy.data.objects.get(cls._cached_data.object_name)

        cls._invalidate_batches()
        if target is not None and target.type == "MESH" and target.data is not None:
            cls._cached_data = build_overlay_data(
                target,
                crease_angle_rad=cls._crease_angle_rad,
                heatmap_max_pct=cls._heatmap_max_pct,
                max_overlay_tris=max_overlay_tris,
                ref_proxy=ref_proxy,
            )
        else:
            cls._cached_data = None

        if cls._enabled:
            cls._ensure_draw_handler()
        _tag_view3d_redraw(context)
        return cls._cached_data

    @classmethod
    def disable(cls) -> None:
        """Disable the viewport overlay, remove any draw handler, and clear cached data."""
        if cls._draw_handler is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(cls._draw_handler, "WINDOW")
            except Exception:
                pass
            cls._draw_handler = None
        cls._enabled = False
        cls._cached_data = None
        cls._invalidate_batches()
        cls._uniform_shader = None
        cls._smooth_shader = None
        _tag_view3d_redraw()

    @classmethod
    def is_enabled(cls) -> bool:
        """Return whether the Poly Gone viewport overlay is currently enabled."""
        return cls._enabled

    @classmethod
    def get_cached_data(cls) -> OverlayDisplayData | None:
        """Return the currently cached ``OverlayDisplayData``, or None."""
        return cls._cached_data

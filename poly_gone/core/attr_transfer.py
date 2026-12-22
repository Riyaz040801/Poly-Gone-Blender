"""Corner-domain UV, material, and smooth-shading attribute transfer for Poly Gone."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


MAX_BLENDER_UV_LAYERS = 8
_FINITE_COORD_LIMIT = 1e30


@dataclass(slots=True)
class SourceAttributeData:
    """Flattened loop-triangle geometry and attribute snapshot of a source ``Mesh``."""

    positions: np.ndarray
    tri_indices: np.ndarray
    tri_poly_idx: np.ndarray
    tri_loop_indices: np.ndarray
    poly_material_idx: np.ndarray
    poly_smooth: np.ndarray
    uv_layers: dict[str, np.ndarray] = field(default_factory=dict)
    material_slots: list[Any] = field(default_factory=list)
    active_uv_name: str = ""


def _is_finite_xyz(x: float, y: float, z: float) -> bool:
    """Return True when coordinates are finite and below Blender's FLT_MAX clamp."""
    return (
        math.isfinite(x)
        and math.isfinite(y)
        and math.isfinite(z)
        and abs(x) < _FINITE_COORD_LIMIT
        and abs(y) < _FINITE_COORD_LIMIT
        and abs(z) < _FINITE_COORD_LIMIT
    )


def _as_typed_array(
    value: Any,
    dtype: Any,
    *,
    cols: int | None = None,
) -> np.ndarray | None:
    """Convert numpy arrays, raw ``bytes``/buffers, or sequences to ``dtype``."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(value, dtype=dtype)
    else:
        arr = np.asarray(value, dtype=dtype)
    if arr.size == 0:
        return arr.reshape((0, cols)) if cols is not None else arr.reshape((0,))
    if cols is not None:
        if arr.ndim == 2 and arr.shape[1] == cols:
            return arr
        if arr.size % cols != 0:
            return None
        return arr.reshape((-1, cols))
    return arr.reshape((-1,))


def _as_weight_array(value: Any, expected_corners: int) -> np.ndarray | None:
    """Convert ``corner_weights`` (numpy array or raw f32/f64 bytes) to ``(C, 3)`` float32."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        n_bytes = len(value)
        if expected_corners > 0 and n_bytes == expected_corners * 3 * 8:
            arr = np.frombuffer(value, dtype=np.float64)
        else:
            arr = np.frombuffer(value, dtype=np.float32)
        if arr.size % 3 != 0:
            return None
        return arr.reshape((-1, 3)).astype(np.float32, copy=False)
    arr = np.asarray(value, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape((0, 3))
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr
    if arr.size % 3 != 0:
        return None
    return arr.reshape((-1, 3))


def _as_index_array(value: Any) -> np.ndarray | None:
    """Convert triangle index arrays or raw bytes to ``int64`` preserving ``-1`` sentinels."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        # uint32 0xFFFFFFFF becomes -1 when viewed as int32.
        raw = np.frombuffer(value, dtype=np.int32)
        return raw.astype(np.int64, copy=False)
    arr = np.asarray(value)
    if arr.size == 0:
        return np.empty((0,), dtype=np.int64)
    arr = arr.reshape((-1,))
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        out = arr.astype(np.int64, copy=True)
        out[arr == np.iinfo(arr.dtype).max] = -1
        return out
    return arr.astype(np.int64, copy=False)


def _select_uv_layers(
    uv_layers: dict[str, np.ndarray],
    active_uv_name: str,
) -> tuple[list[tuple[str, np.ndarray]], list[str]]:
    """Cap UV layers to Blender's 8-layer limit, keeping the active layer when present."""
    warnings: list[str] = []
    items = list(uv_layers.items())
    if len(items) <= MAX_BLENDER_UV_LAYERS:
        return (items, warnings)

    kept: list[tuple[str, np.ndarray]] = []
    if active_uv_name and active_uv_name in uv_layers:
        kept.append((active_uv_name, uv_layers[active_uv_name]))
    for name, data in items:
        if len(kept) >= MAX_BLENDER_UV_LAYERS:
            break
        if name == active_uv_name:
            continue
        kept.append((name, data))
    warnings.append(
        f"Source mesh has {len(items)} UV layers; capped transfer to "
        f"{MAX_BLENDER_UV_LAYERS} (Blender limit)."
    )
    return (kept, warnings)


def _ensure_material_slots(
    dst_mesh: bpy.types.Mesh,
    material_slots: list[Any],
) -> None:
    """Populate ``dst_mesh.materials`` from ``material_slots`` when empty."""
    if not material_slots or len(dst_mesh.materials) > 0:
        return
    for mat in material_slots:
        dst_mesh.materials.append(mat)


def _clamp_barycentric(u: float, v: float, w: float) -> tuple[float, float, float]:
    """Clamp barycentric weights to ``[0, 1]`` and normalize to sum to 1."""
    if not (math.isfinite(u) and math.isfinite(v) and math.isfinite(w)):
        return (1.0, 0.0, 0.0)
    cu = max(0.0, u)
    cv = max(0.0, v)
    cw = max(0.0, w)
    total = cu + cv + cw
    if total <= 1e-12:
        return (1.0, 0.0, 0.0)
    inv = 1.0 / total
    return (cu * inv, cv * inv, cw * inv)


def _point_barycentric(
    p: Vector,
    a: Vector,
    b: Vector,
    c: Vector,
) -> tuple[float, float, float]:
    """Compute clamped barycentric coordinates ``(u, v, w)`` of ``p`` on triangle ``(a, b, c)``."""
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    denom = d00 * d11 - d01 * d01
    if not math.isfinite(denom) or abs(denom) <= 1e-24:
        return (1.0, 0.0, 0.0)
    inv = 1.0 / denom
    v = (d11 * d20 - d01 * d21) * inv
    w = (d00 * d21 - d01 * d20) * inv
    u = 1.0 - v - w
    return _clamp_barycentric(u, v, w)


def extract_mesh_transfer_source(mesh: bpy.types.Mesh) -> SourceAttributeData:
    """Snapshot triangulated geometry, materials, smooth flags, and loop UVs from ``mesh``."""
    vert_count = len(mesh.vertices)
    poly_count = len(mesh.polygons)
    loop_count = len(mesh.loops)

    if vert_count > 0:
        positions = np.empty(vert_count * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", positions)
        positions = positions.reshape((vert_count, 3))
    else:
        positions = np.empty((0, 3), dtype=np.float32)

    if poly_count > 0:
        poly_material_idx = np.empty(poly_count, dtype=np.int32)
        mesh.polygons.foreach_get("material_index", poly_material_idx)
        poly_smooth = np.empty(poly_count, dtype=bool)
        mesh.polygons.foreach_get("use_smooth", poly_smooth)
        mesh.calc_loop_triangles()
        tri_count = len(mesh.loop_triangles)
    else:
        poly_material_idx = np.empty((0,), dtype=np.int32)
        poly_smooth = np.empty((0,), dtype=bool)
        tri_count = 0

    if tri_count > 0:
        tri_indices = np.empty(tri_count * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri_indices)
        tri_indices = tri_indices.reshape((tri_count, 3))

        tri_poly_idx = np.empty(tri_count, dtype=np.int32)
        mesh.loop_triangles.foreach_get("polygon_index", tri_poly_idx)

        tri_loop_indices = np.empty(tri_count * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", tri_loop_indices)
        tri_loop_indices = tri_loop_indices.reshape((tri_count, 3))
    else:
        tri_indices = np.empty((0, 3), dtype=np.int32)
        tri_poly_idx = np.empty((0,), dtype=np.int32)
        tri_loop_indices = np.empty((0, 3), dtype=np.int32)

    uv_layers: dict[str, np.ndarray] = {}
    for uv_layer in mesh.uv_layers:
        if loop_count > 0:
            uv_buf = np.empty(loop_count * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", uv_buf)
            uv_layers[uv_layer.name] = uv_buf.reshape((loop_count, 2))
        else:
            uv_layers[uv_layer.name] = np.empty((0, 2), dtype=np.float32)

    active_uv = mesh.uv_layers.active
    active_uv_name = active_uv.name if active_uv is not None else (
        next(iter(uv_layers), "")
    )
    material_slots = list(mesh.materials)

    return SourceAttributeData(
        positions=positions,
        tri_indices=tri_indices,
        tri_poly_idx=tri_poly_idx,
        tri_loop_indices=tri_loop_indices,
        poly_material_idx=poly_material_idx,
        poly_smooth=poly_smooth,
        uv_layers=uv_layers,
        material_slots=material_slots,
        active_uv_name=active_uv_name,
    )


def apply_quadloom_transfer_map_to_mesh(
    src: SourceAttributeData,
    dst_mesh: bpy.types.Mesh,
    transfer_map: dict[str, Any],
) -> list[str]:
    """Apply a ``quadloom_native.transfer_map`` dict onto ``dst_mesh``.

    Accepts numpy arrays or raw ``bytes`` buffers for ``corner_triangles``,
    ``corner_weights``, and ``face_triangles``. Preserves material slots,
    per-face smooth flags, and corner-domain UV layers up to Blender's 8-UV cap.
    """
    warnings: list[str] = []
    num_src_tris = int(src.tri_indices.shape[0])
    num_src_polys = int(src.poly_material_idx.shape[0])
    num_dst_polys = len(dst_mesh.polygons)
    num_dst_loops = len(dst_mesh.loops)

    if num_src_tris == 0 or num_dst_polys == 0:
        return warnings

    _ensure_material_slots(dst_mesh, src.material_slots)
    dst_slot_count = len(dst_mesh.materials)

    # 1. Face-domain material_index + use_smooth via face_triangles.
    face_tris = _as_index_array(transfer_map.get("face_triangles"))
    if face_tris is not None:
        if face_tris.shape[0] != num_dst_polys:
            warnings.append(
                f"face_triangles length ({face_tris.shape[0]}) does not match "
                f"destination polygon count ({num_dst_polys})."
            )
        count = min(face_tris.shape[0], num_dst_polys)
        dst_mat = np.zeros(num_dst_polys, dtype=np.int32)
        dst_smooth = np.zeros(num_dst_polys, dtype=bool)
        if dst_slot_count > 0:
            dst_mesh.polygons.foreach_get("material_index", dst_mat)
        dst_mesh.polygons.foreach_get("use_smooth", dst_smooth)

        ft = face_tris[:count]
        valid = (ft >= 0) & (ft < num_src_tris)
        if np.any(valid):
            src_poly = src.tri_poly_idx[ft[valid]]
            poly_ok = (src_poly >= 0) & (src_poly < num_src_polys)
            valid_indices = np.flatnonzero(valid)[poly_ok]
            mapped_polys = src_poly[poly_ok]
            if mapped_polys.size > 0:
                mats = src.poly_material_idx[mapped_polys]
                if dst_slot_count > 0:
                    mats = np.clip(mats, 0, dst_slot_count - 1)
                else:
                    mats = np.zeros_like(mats)
                dst_mat[valid_indices] = mats
                dst_smooth[valid_indices] = src.poly_smooth[mapped_polys]

        dst_mesh.polygons.foreach_set("material_index", dst_mat)
        dst_mesh.polygons.foreach_set("use_smooth", dst_smooth)
    else:
        warnings.append("transfer_map missing 'face_triangles'; skipped face attributes.")

    # 2. Corner-domain UV layers via corner_triangles + corner_weights.
    if src.uv_layers and num_dst_loops > 0:
        corner_tris = _as_index_array(transfer_map.get("corner_triangles"))
        corner_weights = _as_weight_array(
            transfer_map.get("corner_weights"),
            num_dst_loops,
        )
        if corner_tris is None or corner_weights is None:
            warnings.append(
                "transfer_map missing or malformed corner_triangles/corner_weights; skipped UVs."
            )
        else:
            if corner_tris.shape[0] != num_dst_loops:
                warnings.append(
                    f"corner_triangles length ({corner_tris.shape[0]}) does not match "
                    f"destination loop count ({num_dst_loops})."
                )
            if corner_weights.shape[0] != num_dst_loops:
                warnings.append(
                    f"corner_weights length ({corner_weights.shape[0]}) does not match "
                    f"destination loop count ({num_dst_loops})."
                )

            count = min(corner_tris.shape[0], corner_weights.shape[0], num_dst_loops)
            ct = corner_tris[:count]
            cw = corner_weights[:count]

            valid = (ct >= 0) & (ct < num_src_tris)
            valid_dst_idx = np.flatnonzero(valid)
            mapped_tris = ct[valid_dst_idx]
            weights = cw[valid_dst_idx].astype(np.float32, copy=True)

            # Sanitize non-finite or unnormalized barycentric weights.
            bad_w = ~np.all(np.isfinite(weights), axis=1)
            if np.any(bad_w):
                weights[bad_w] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            w_sum = np.sum(weights, axis=1, keepdims=True)
            zero_sum = (np.abs(w_sum[:, 0]) <= 1e-12)
            if np.any(zero_sum):
                weights[zero_sum] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                w_sum[zero_sum] = 1.0
            weights /= w_sum

            src_tri_loops = (
                src.tri_loop_indices[mapped_tris]
                if mapped_tris.size > 0
                else np.empty((0, 3), dtype=np.int32)
            )

            selected_uvs, cap_warnings = _select_uv_layers(src.uv_layers, src.active_uv_name)
            warnings.extend(cap_warnings)

            for layer_name, raw_src_uv in selected_uvs:
                src_uv = _as_typed_array(raw_src_uv, np.float32, cols=2)
                if src_uv is None or src_uv.shape[0] == 0:
                    warnings.append(f"UV layer {layer_name!r} is empty or malformed; skipped.")
                    continue

                uv_layer = dst_mesh.uv_layers.get(layer_name)
                if uv_layer is None:
                    if len(dst_mesh.uv_layers) >= MAX_BLENDER_UV_LAYERS:
                        warnings.append(
                            f"Reached Blender's {MAX_BLENDER_UV_LAYERS}-UV-layer cap; "
                            f"skipped {layer_name!r}."
                        )
                        break
                    uv_layer = dst_mesh.uv_layers.new(name=layer_name, do_init=False)
                if uv_layer is None:
                    warnings.append(f"Failed to create UV layer {layer_name!r}; skipped.")
                    continue

                uv_out = np.zeros((num_dst_loops, 2), dtype=np.float32)
                if mapped_tris.size > 0:
                    n_src_loops = src_uv.shape[0]
                    loops_ok = np.all(
                        (src_tri_loops >= 0) & (src_tri_loops < n_src_loops),
                        axis=1,
                    )
                    if np.any(loops_ok):
                        ok_dst = valid_dst_idx[loops_ok]
                        ok_loops = src_tri_loops[loops_ok]
                        ok_w = weights[loops_ok]
                        uv_out[ok_dst] = (
                            ok_w[:, 0:1] * src_uv[ok_loops[:, 0]]
                            + ok_w[:, 1:2] * src_uv[ok_loops[:, 1]]
                            + ok_w[:, 2:3] * src_uv[ok_loops[:, 2]]
                        )

                uv_layer.data.foreach_set("uv", uv_out.ravel())

            if src.active_uv_name and src.active_uv_name in dst_mesh.uv_layers:
                dst_mesh.uv_layers.active = dst_mesh.uv_layers[src.active_uv_name]

    dst_mesh.update()
    return warnings


def _build_bvh_from_source(
    src: SourceAttributeData,
    max_src_tris: int,
) -> tuple[BVHTree | None, np.ndarray, list[str]]:
    """Build a ``BVHTree`` over ``src`` loop triangles, subsampling if over ``max_src_tris``."""
    warnings: list[str] = []
    num_tris = int(src.tri_indices.shape[0])
    num_verts = int(src.positions.shape[0])
    if num_tris == 0 or num_verts == 0:
        return (None, np.empty((0,), dtype=np.int32), warnings)

    if max_src_tris > 0 and num_tris > max_src_tris:
        step = int(math.ceil(num_tris / max_src_tris))
        tri_map = np.arange(0, num_tris, step, dtype=np.int32)
        warnings.append(
            f"Source mesh has {num_tris:,} triangles (> {max_src_tris:,}); "
            f"using stride-{step} BVH proxy ({tri_map.size:,} triangles)."
        )
    else:
        tri_map = np.arange(num_tris, dtype=np.int32)

    selected_tris = src.tri_indices[tri_map]
    pos = src.positions
    finite_mask = (
        np.all(np.isfinite(pos), axis=1)
        & np.all(np.abs(pos) < _FINITE_COORD_LIMIT, axis=1)
    )
    if not np.all(finite_mask):
        warnings.append("Filtered non-finite source vertices before BVH construction.")
        safe_pos = np.where(finite_mask[:, None], pos, 0.0)
        tri_ok = np.all(finite_mask[selected_tris], axis=1)
        tri_map = tri_map[tri_ok]
        selected_tris = selected_tris[tri_ok]
        if tri_map.size == 0:
            return (None, np.empty((0,), dtype=np.int32), warnings)
    else:
        safe_pos = pos

    min_co = safe_pos.min(axis=0)
    max_co = safe_pos.max(axis=0)
    diag = float(np.linalg.norm(max_co - min_co))
    bvh_eps = max(1e-9, diag * 1e-6) if math.isfinite(diag) else 1e-6

    verts_list = safe_pos.tolist()
    tris_list = selected_tris.tolist()
    bvh = BVHTree.FromPolygons(verts_list, tris_list, all_triangles=True, epsilon=bvh_eps)
    return (bvh, tri_map, warnings)


def transfer_attributes_bvh(
    src_mesh: bpy.types.Mesh,
    dst_mesh: bpy.types.Mesh,
    *,
    max_src_tris: int = 250_000,
) -> list[str]:
    """Transfer materials, smooth flags, and corner UVs via barycentric BVH projection.

    Uses inward-biased per-corner queries with material/island matching so UV seams
    and material borders stay intact without shrinking islands.
    """
    warnings: list[str] = []
    if len(src_mesh.polygons) == 0 or len(dst_mesh.polygons) == 0:
        return warnings

    src = extract_mesh_transfer_source(src_mesh)
    if src.tri_indices.shape[0] == 0 or src.positions.shape[0] == 0:
        return warnings

    bvh: BVHTree | None = None
    try:
        bvh, tri_map, bvh_warnings = _build_bvh_from_source(src, max_src_tris=max_src_tris)
        warnings.extend(bvh_warnings)
        if bvh is None:
            return warnings

        _ensure_material_slots(dst_mesh, src.material_slots)
        dst_slot_count = len(dst_mesh.materials)
        num_dst_polys = len(dst_mesh.polygons)
        num_dst_loops = len(dst_mesh.loops)

        src_pos_vecs = [
            Vector((float(row[0]), float(row[1]), float(row[2])))
            for row in src.positions
        ]

        # 1. Face-domain material_index + use_smooth via polygon center projection.
        dst_mat = np.zeros(num_dst_polys, dtype=np.int32)
        dst_smooth = np.zeros(num_dst_polys, dtype=bool)
        dst_face_src_tri = np.full(num_dst_polys, -1, dtype=np.int32)

        for p_idx, poly in enumerate(dst_mesh.polygons):
            center = poly.center
            if not _is_finite_xyz(center.x, center.y, center.z):
                continue
            _, _, hit_idx, _ = bvh.find_nearest(center)
            if hit_idx is None or not (0 <= hit_idx < tri_map.size):
                continue
            src_tri_idx = int(tri_map[hit_idx])
            dst_face_src_tri[p_idx] = src_tri_idx
            src_poly_idx = int(src.tri_poly_idx[src_tri_idx])
            if 0 <= src_poly_idx < src.poly_material_idx.shape[0]:
                mat_i = int(src.poly_material_idx[src_poly_idx])
                if dst_slot_count > 0:
                    mat_i = max(0, min(dst_slot_count - 1, mat_i))
                else:
                    mat_i = 0
                dst_mat[p_idx] = mat_i
                dst_smooth[p_idx] = bool(src.poly_smooth[src_poly_idx])

        dst_mesh.polygons.foreach_set("material_index", dst_mat)
        dst_mesh.polygons.foreach_set("use_smooth", dst_smooth)

        # 2. Corner-domain UV transfer with seam/material-aware barycentric lookup.
        if src.uv_layers and num_dst_loops > 0:
            selected_uvs, cap_warnings = _select_uv_layers(
                src.uv_layers,
                src.active_uv_name,
            )
            warnings.extend(cap_warnings)

            corner_src_tri = np.full(num_dst_loops, -1, dtype=np.int32)
            corner_bary = np.zeros((num_dst_loops, 3), dtype=np.float32)
            corner_bary[:, 0] = 1.0

            dst_verts = dst_mesh.vertices
            dst_loops = dst_mesh.loops
            src_tri_indices = src.tri_indices
            src_tri_poly_idx = src.tri_poly_idx
            src_poly_mat = src.poly_material_idx

            for p_idx, poly in enumerate(dst_mesh.polygons):
                center = poly.center
                if not _is_finite_xyz(center.x, center.y, center.z):
                    continue
                target_mat = int(dst_mat[p_idx])
                fallback_tri = int(dst_face_src_tri[p_idx])

                for l_idx in poly.loop_indices:
                    v_co = dst_verts[dst_loops[l_idx].vertex_index].co
                    if not _is_finite_xyz(v_co.x, v_co.y, v_co.z):
                        continue

                    # Bias query slightly inward from the seam/material edge so closest-triangle
                    # lookup lands on the polygon's own UV island, then evaluate barycentrics at
                    # the exact corner coordinate v_co to avoid shrinking UV islands.
                    query_pt = v_co.lerp(center, 0.02)
                    _, _, hit_idx, _ = bvh.find_nearest(query_pt)
                    chosen_tri = (
                        int(tri_map[hit_idx])
                        if hit_idx is not None and 0 <= hit_idx < tri_map.size
                        else fallback_tri
                    )

                    if chosen_tri >= 0:
                        chosen_poly = int(src_tri_poly_idx[chosen_tri])
                        chosen_mat = (
                            int(src_poly_mat[chosen_poly])
                            if 0 <= chosen_poly < src_poly_mat.shape[0]
                            else -1
                        )
                        if chosen_mat != target_mat:
                            deeper_pt = v_co.lerp(center, 0.25)
                            _, _, deep_hit, _ = bvh.find_nearest(deeper_pt)
                            if deep_hit is not None and 0 <= deep_hit < tri_map.size:
                                deep_tri = int(tri_map[deep_hit])
                                deep_poly = int(src_tri_poly_idx[deep_tri])
                                deep_mat = (
                                    int(src_poly_mat[deep_poly])
                                    if 0 <= deep_poly < src_poly_mat.shape[0]
                                    else -1
                                )
                                if deep_mat == target_mat:
                                    chosen_tri = deep_tri
                                elif fallback_tri >= 0:
                                    chosen_tri = fallback_tri
                            elif fallback_tri >= 0:
                                chosen_tri = fallback_tri

                    if chosen_tri < 0:
                        continue

                    vi0, vi1, vi2 = (
                        int(src_tri_indices[chosen_tri, 0]),
                        int(src_tri_indices[chosen_tri, 1]),
                        int(src_tri_indices[chosen_tri, 2]),
                    )
                    u, v, w = _point_barycentric(
                        v_co,
                        src_pos_vecs[vi0],
                        src_pos_vecs[vi1],
                        src_pos_vecs[vi2],
                    )
                    corner_src_tri[l_idx] = chosen_tri
                    corner_bary[l_idx, 0] = u
                    corner_bary[l_idx, 1] = v
                    corner_bary[l_idx, 2] = w

            valid_mask = corner_src_tri >= 0
            valid_dst_idx = np.flatnonzero(valid_mask)
            mapped_tris = corner_src_tri[valid_dst_idx]
            weights = corner_bary[valid_dst_idx]
            src_tri_loops = (
                src.tri_loop_indices[mapped_tris]
                if mapped_tris.size > 0
                else np.empty((0, 3), dtype=np.int32)
            )

            for layer_name, src_uv in selected_uvs:
                uv_layer = dst_mesh.uv_layers.get(layer_name)
                if uv_layer is None:
                    if len(dst_mesh.uv_layers) >= MAX_BLENDER_UV_LAYERS:
                        warnings.append(
                            f"Reached Blender's {MAX_BLENDER_UV_LAYERS}-UV-layer cap; "
                            f"skipped {layer_name!r}."
                        )
                        break
                    uv_layer = dst_mesh.uv_layers.new(name=layer_name, do_init=False)
                if uv_layer is None:
                    warnings.append(f"Failed to create UV layer {layer_name!r}; skipped.")
                    continue

                uv_out = np.zeros((num_dst_loops, 2), dtype=np.float32)
                if mapped_tris.size > 0 and src_uv.shape[0] > 0:
                    n_src_loops = src_uv.shape[0]
                    loops_ok = np.all(
                        (src_tri_loops >= 0) & (src_tri_loops < n_src_loops),
                        axis=1,
                    )
                    if np.any(loops_ok):
                        ok_dst = valid_dst_idx[loops_ok]
                        ok_loops = src_tri_loops[loops_ok]
                        ok_w = weights[loops_ok]
                        uv_out[ok_dst] = (
                            ok_w[:, 0:1] * src_uv[ok_loops[:, 0]]
                            + ok_w[:, 1:2] * src_uv[ok_loops[:, 1]]
                            + ok_w[:, 2:3] * src_uv[ok_loops[:, 2]]
                        )

                uv_layer.data.foreach_set("uv", uv_out.ravel())

            if src.active_uv_name and src.active_uv_name in dst_mesh.uv_layers:
                dst_mesh.uv_layers.active = dst_mesh.uv_layers[src.active_uv_name]

        dst_mesh.update()
        return warnings
    finally:
        if bvh is not None:
            del bvh


def transfer_attributes_bvh_from_bmesh(
    src_bm: bmesh.types.BMesh,
    dst_bm: bmesh.types.BMesh,
    *,
    max_src_tris: int = 250_000,
) -> list[str]:
    """Convenience wrapper transferring attributes between two ``BMesh`` instances."""
    tmp_src = bpy.data.meshes.new("_polygone_attr_src_tmp")
    tmp_dst = bpy.data.meshes.new("_polygone_attr_dst_tmp")
    try:
        src_bm.to_mesh(tmp_src)
        dst_bm.to_mesh(tmp_dst)
        # A BMesh has no material slots, and indices without a slot are clamped to 0.
        slot_count = 1 + max((f.material_index for f in src_bm.faces), default=0)
        for tmp in (tmp_src, tmp_dst):
            for _ in range(slot_count):
                tmp.materials.append(None)
        tmp_src.update()
        tmp_dst.update()
        warnings = transfer_attributes_bvh(
            tmp_src,
            tmp_dst,
            max_src_tris=max_src_tris,
        )
        dst_bm.clear()
        dst_bm.from_mesh(tmp_dst)
        return warnings
    finally:
        bpy.data.meshes.remove(tmp_src, do_unlink=True)
        bpy.data.meshes.remove(tmp_dst, do_unlink=True)

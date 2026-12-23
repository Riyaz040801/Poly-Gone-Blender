"""Mesh separation, surface-zone routing, sub-collection layout, and part merging."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
from typing import Any, Iterable, TypeVar

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree
import numpy as np

from ._mesh_utils import ensure_single_user_mesh, temporary_object_mode
from .carry_over import is_rigged, plan_carry_over, write_mesh_with_carry_over
from .classify import ClassifyConfig

_T = TypeVar("_T")

SPLIT_PARTS_SUFFIX = "_PolyGone_Parts"
SPLIT_SOURCE_PROP_KEY = "poly_gone_split_source"
SPLIT_GROUP_PROP_KEY = "poly_gone_split_group"
SPLIT_COLLECTION_PROP_KEY = "poly_gone_split_collection"
SPLIT_SOURCE_COLLECTIONS_KEY = "poly_gone_split_source_collections"
ENGINE_OVERRIDE_PROP_KEY = "poly_gone_engine_override"
OPEN_CUT_PROP_KEY = "poly_gone_has_open_cut"
OFF_ORIGIN_PROP_KEY = "poly_gone_off_origin_part"

_VALID_SEPARATION_MODES = frozenset(
    {"AUTO", "BY_LOOSE_PARTS", "BY_SURFACE_ZONE", "BY_MATERIAL", "SPATIAL_CHUNKS"}
)
_VALID_SURFACE_TYPES = frozenset({"AUTO_DETECT", "HARD_SURFACE", "ORGANIC"})
_LARGE_PART_TRIS = 100_000
_MEDIUM_PART_TRIS = 10_000


@dataclass(frozen=True, slots=True)
class SeparateConfig:
    """Configuration for separating a mesh object into organized sub-collection parts."""

    separation_mode: str = "AUTO"
    separation_surface_type: str = "AUTO_DETECT"
    apply_modifiers: bool = True
    normalize_scale: bool = True
    keep_backup: bool = True
    unlink_source: bool = True
    group_small_parts_threshold_tris: int = 1000
    min_small_parts_to_group: int = 8
    small_parts_batch_target_tris: int = 25_000
    max_chunk_tris: int = 250_000
    crease_angle_rad: float = ClassifyConfig().crease_angle_rad
    coplanar_angle_rad: float = ClassifyConfig().coplanar_angle_rad
    hard_surface_crease_ratio: float = ClassifyConfig().hard_surface_crease_ratio
    hard_surface_coplanar_ratio: float = ClassifyConfig().hard_surface_coplanar_ratio
    min_zone_faces: int = 16
    replace_existing_parts: bool = True


@dataclass(frozen=True, slots=True)
class SeparateReport:
    """Summary of separated parts, created sub-collections, and backup metadata."""

    source_object_name: str
    backup_object_name: str
    root_collection_name: str
    sub_collections: list[str] = field(default_factory=list)
    created_objects: list[str] = field(default_factory=list)
    initial_tris: int = 0
    total_part_tris: int = 0
    mode_used: str = "AUTO"
    surface_type_used: str = "AUTO_DETECT"
    hard_surface_parts: int = 0
    organic_parts: int = 0
    spatial_chunks_created: int = 0
    small_part_batches: int = 0
    skipped_spatial_for_organic: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class MergeConfig:
    """Configuration for recombining separated/optimized parts back into one mesh."""

    target_name: str = ""
    delete_source_parts: bool = False
    hide_source_parts: bool = True
    apply_transforms: bool = True
    preserve_sharp_seams: bool = True
    link_to_scene: bool = True


@dataclass(frozen=True, slots=True)
class MergeReport:
    """Summary of a merged mesh object created from separated parts."""

    merged_object_name: str
    source_part_count: int
    total_tris: int
    total_faces: int
    material_count: int
    uv_layer_names: list[str] = field(default_factory=list)
    skipped_objects: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _MeshArrays:
    """Flat NumPy representation of a Mesh for zero-scipy separation and extraction."""

    v_co: np.ndarray
    p_start: np.ndarray
    p_total: np.ndarray
    p_mat: np.ndarray
    p_smooth: np.ndarray
    l_vert: np.ndarray
    e_verts: np.ndarray
    e_sharp: np.ndarray
    e_seam: np.ndarray
    tris: np.ndarray
    tri_poly_idx: np.ndarray
    p_normals: np.ndarray
    p_areas: np.ndarray
    p_centroids: np.ndarray
    p_tris: np.ndarray
    uv_layers: list[tuple[str, bool, bool, np.ndarray]]
    materials: list[bpy.types.Material | None]
    e_keys_sorted: np.ndarray
    e_key_order: np.ndarray
    v_stride: int


@dataclass(slots=True)
class _PartSpec:
    """Internal specification for one output mesh part before Blender object creation."""

    poly_indices: np.ndarray
    engine_override: str
    is_spatial_chunk: bool = False
    has_open_cut: bool = False
    is_small_batch: bool = False


def find_triangle_islands_numpy(
    tris: np.ndarray,
    num_verts: int,
) -> tuple[np.ndarray, int]:
    """Find connected triangle components via pure-NumPy Union-Find (zero scipy dependency).

    Two triangles belong to the same island when they share at least one vertex index.
    Returns ``(tri_labels, num_islands)`` with compact 0-based ``int32`` labels.
    """
    tris_arr = np.asarray(tris, dtype=np.int32)
    if tris_arr.ndim != 2 or tris_arr.shape[0] == 0:
        return (np.empty(0, dtype=np.int32), 0)
    if tris_arr.shape[1] < 3:
        raise ValueError(f"Expected (T, 3) triangle array, got shape {tris_arr.shape}")

    max_vert = int(tris_arr.max())
    n_verts = max(int(num_verts), max_vert + 1)
    if n_verts <= 0:
        return (np.empty(0, dtype=np.int32), 0)

    parent = np.arange(n_verts, dtype=np.int32)
    u = np.concatenate((tris_arr[:, 0], tris_arr[:, 0]))
    v = np.concatenate((tris_arr[:, 1], tris_arr[:, 2]))
    non_self = u != v
    u = u[non_self]
    v = v[non_self]

    if u.size > 0:
        while True:
            pu = parent[u]
            pv = parent[v]
            diff = pu != pv
            if not np.any(diff):
                # Ensure parent array is completely flattened before finalizing.
                nxt = parent[parent]
                if np.array_equal(nxt, parent):
                    break
                parent = nxt
                continue

            pu_d = pu[diff]
            pv_d = pv[diff]
            hi = np.maximum(pu_d, pv_d)
            lo = np.minimum(pu_d, pv_d)
            np.minimum.at(parent, hi, lo)

            # Pointer-jump twice per round for O(log V) convergence.
            parent = parent[parent]
            parent = parent[parent]

        while True:
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt

    tri_roots = parent[tris_arr[:, 0]]
    _, tri_labels = np.unique(tri_roots, return_inverse=True)
    tri_labels = tri_labels.astype(np.int32, copy=False)
    num_islands = int(tri_labels.max()) + 1 if tri_labels.size > 0 else 0
    return (tri_labels, num_islands)


def _edge_keys(v0: np.ndarray, v1: np.ndarray, stride: int) -> np.ndarray:
    """Encode undirected vertex pairs ``(v0, v1)`` into sortable int64 keys."""
    a = np.minimum(v0, v1).astype(np.int64, copy=False)
    b = np.maximum(v0, v1).astype(np.int64, copy=False)
    return a * stride + b


def _read_mesh_arrays(
    mesh: bpy.types.Mesh,
    scale_vec: tuple[float, float, float] = (1.0, 1.0, 1.0),
    flip_winding: bool = False,
) -> Callable[[], _MeshArrays]:
    """Read mesh geometry, normals, materials, UVs, and edge flags into NumPy arrays.

    Returns a function that computes the derived values. It does not touch Blender data, so it
    may run on another thread.
    """
    mesh.calc_loop_triangles()
    n_v = len(mesh.vertices)
    n_p = len(mesh.polygons)
    n_l = len(mesh.loops)
    n_e = len(mesh.edges)
    n_t = len(mesh.loop_triangles)

    v_co = np.empty(n_v * 3, dtype=np.float32)
    if n_v > 0:
        mesh.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape((-1, 3))
    sx, sy, sz = scale_vec
    if sx != 1.0 or sy != 1.0 or sz != 1.0:
        v_co = v_co * np.array([sx, sy, sz], dtype=np.float32)

    p_start = np.empty(n_p, dtype=np.int32)
    p_total = np.empty(n_p, dtype=np.int32)
    p_mat = np.empty(n_p, dtype=np.int32)
    p_smooth = np.empty(n_p, dtype=bool)
    if n_p > 0:
        mesh.polygons.foreach_get("loop_start", p_start)
        mesh.polygons.foreach_get("loop_total", p_total)
        mesh.polygons.foreach_get("material_index", p_mat)
        mesh.polygons.foreach_get("use_smooth", p_smooth)

    l_vert = np.empty(n_l, dtype=np.int32)
    if n_l > 0:
        mesh.loops.foreach_get("vertex_index", l_vert)

    e_verts = np.empty(n_e * 2, dtype=np.int32)
    e_sharp = np.empty(n_e, dtype=bool)
    e_seam = np.empty(n_e, dtype=bool)
    if n_e > 0:
        mesh.edges.foreach_get("vertices", e_verts)
        mesh.edges.foreach_get("use_edge_sharp", e_sharp)
        mesh.edges.foreach_get("use_seam", e_seam)
    e_verts = e_verts.reshape((-1, 2))

    tris = np.empty(n_t * 3, dtype=np.int32)
    tri_poly_idx = np.empty(n_t, dtype=np.int32)
    if n_t > 0:
        mesh.loop_triangles.foreach_get("vertices", tris)
        mesh.loop_triangles.foreach_get("polygon_index", tri_poly_idx)
    tris = tris.reshape((-1, 3))

    if flip_winding and n_p > 0:
        # Reverse each polygon's loop order in-place (for negative determinant scales).
        rev_loop_idx = (
            np.repeat(2 * p_start + p_total - 1, p_total) - np.arange(n_l, dtype=np.int32)
        )
        l_vert = l_vert[rev_loop_idx]
        if n_t > 0:
            tris = tris[:, ::-1].copy()
    else:
        rev_loop_idx = None

    uv_layers: list[tuple[str, bool, bool, np.ndarray]] = []
    for uv_layer in mesh.uv_layers:
        uv_arr = np.empty(n_l * 2, dtype=np.float32)
        if n_l > 0:
            uv_layer.data.foreach_get("uv", uv_arr)
        uv_arr = uv_arr.reshape((-1, 2))
        if rev_loop_idx is not None and n_l > 0:
            uv_arr = uv_arr[rev_loop_idx]
        uv_layers.append((uv_layer.name, bool(uv_layer.active), bool(uv_layer.active_render), uv_arr))

    materials = list(mesh.materials)

    def finish() -> _MeshArrays:
        # Compute scaled polygon normals, areas, and centroids directly in NumPy.
        p_cross = np.zeros((n_p, 3), dtype=np.float64)
        if n_t > 0 and n_p > 0:
            v0 = v_co[tris[:, 0]].astype(np.float64, copy=False)
            v1 = v_co[tris[:, 1]].astype(np.float64, copy=False)
            v2 = v_co[tris[:, 2]].astype(np.float64, copy=False)
            cross = np.cross(v1 - v0, v2 - v0)
            np.add.at(p_cross, tri_poly_idx, cross)

        p_norm_len = np.linalg.norm(p_cross, axis=1)
        p_areas = 0.5 * p_norm_len
        p_normals = p_cross / np.maximum(p_norm_len[:, None], 1e-30)

        p_centroids = np.zeros((n_p, 3), dtype=np.float32)
        if n_l > 0 and n_p > 0:
            loop_polys = np.repeat(np.arange(n_p, dtype=np.int32), p_total)
            np.add.at(p_centroids, loop_polys, v_co[l_vert])
            p_centroids /= np.maximum(p_total[:, None].astype(np.float32), 1.0)

        p_tris = np.maximum(1, p_total - 2).astype(np.int32)

        v_stride = max(1, n_v + 1)
        if n_e > 0:
            raw_keys = _edge_keys(e_verts[:, 0], e_verts[:, 1], v_stride)
            e_key_order = np.argsort(raw_keys)
            e_keys_sorted = raw_keys[e_key_order]
        else:
            e_key_order = np.empty(0, dtype=np.int32)
            e_keys_sorted = np.empty(0, dtype=np.int64)

        return _MeshArrays(
            v_co=v_co,
            p_start=p_start,
            p_total=p_total,
            p_mat=p_mat,
            p_smooth=p_smooth,
            l_vert=l_vert,
            e_verts=e_verts,
            e_sharp=e_sharp,
            e_seam=e_seam,
            tris=tris,
            tri_poly_idx=tri_poly_idx,
            p_normals=p_normals,
            p_areas=p_areas,
            p_centroids=p_centroids,
            p_tris=p_tris,
            uv_layers=uv_layers,
            materials=materials,
            e_keys_sorted=e_keys_sorted,
            e_key_order=e_key_order,
            v_stride=v_stride,
        )

    return finish


def _compute_interior_edge_data(
    arrays: _MeshArrays,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(poly_a, poly_b, dihedral_angles, is_marked_sharp)`` for manifold interior edges."""
    n_l = arrays.l_vert.shape[0]
    n_p = arrays.p_total.shape[0]
    if n_l == 0 or n_p == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        return (empty_i, empty_i, empty_f, empty_b)

    he_v0 = arrays.l_vert
    next_idx = np.arange(n_l, dtype=np.int32) + 1
    next_idx[arrays.p_start + arrays.p_total - 1] = arrays.p_start
    he_v1 = arrays.l_vert[next_idx]
    he_poly = np.repeat(np.arange(n_p, dtype=np.int32), arrays.p_total)

    # Track directed orientation so flipped-winding non-manifold edges are excluded.
    dir_forward = he_v0 < he_v1
    keys = _edge_keys(he_v0, he_v1, arrays.v_stride)
    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    s_poly = he_poly[order]
    s_dir = dir_forward[order]

    # Identify runs of length == 2 with opposite half-edge directions.
    diff_prev = np.empty(s_keys.shape[0], dtype=bool)
    diff_prev[0] = True
    diff_prev[1:] = s_keys[1:] != s_keys[:-1]
    run_starts = np.flatnonzero(diff_prev)
    run_ends = np.empty_like(run_starts)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = s_keys.shape[0]
    run_counts = run_ends - run_starts

    two_mask = run_counts == 2
    idx0 = run_starts[two_mask]
    idx1 = idx0 + 1
    contiguous = s_dir[idx0] != s_dir[idx1]
    idx0 = idx0[contiguous]
    idx1 = idx1[contiguous]

    if idx0.size == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        return (empty_i, empty_i, empty_f, empty_b)

    poly_a = s_poly[idx0]
    poly_b = s_poly[idx1]
    edge_keys = s_keys[idx0]

    dots = np.sum(arrays.p_normals[poly_a] * arrays.p_normals[poly_b], axis=1)
    angles = np.arccos(np.clip(dots, -1.0, 1.0))

    marked_sharp = np.zeros(poly_a.shape[0], dtype=bool)
    if arrays.e_keys_sorted.size > 0:
        pos = np.searchsorted(arrays.e_keys_sorted, edge_keys)
        pos_c = np.minimum(pos, arrays.e_keys_sorted.size - 1)
        valid = arrays.e_keys_sorted[pos_c] == edge_keys
        src_e = arrays.e_key_order[pos_c]
        marked_sharp = np.where(valid, arrays.e_sharp[src_e], False)

    return (poly_a, poly_b, angles, marked_sharp)


def _classify_poly_subset(
    poly_indices: np.ndarray,
    arrays: _MeshArrays,
    edge_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cfg: SeparateConfig,
) -> str:
    """Classify a polygon group as ``HARD_SURFACE`` or ``ORGANIC`` using area-weighted heuristics."""
    if poly_indices.size == 0:
        return "HARD_SURFACE"

    poly_a, poly_b, angles, marked_sharp = edge_data
    if poly_a.size == 0:
        return "HARD_SURFACE"

    n_p = arrays.p_total.shape[0]
    in_subset = np.zeros(n_p, dtype=bool)
    in_subset[poly_indices] = True
    internal_mask = in_subset[poly_a] & in_subset[poly_b]
    if not np.any(internal_mask):
        return "HARD_SURFACE"

    pa = poly_a[internal_mask]
    pb = poly_b[internal_mask]
    ang = angles[internal_mask]
    sharp_flag = marked_sharp[internal_mask]

    is_sharp = (ang >= cfg.crease_angle_rad) | (sharp_flag & (ang > cfg.coplanar_angle_rad))
    is_coplanar = (~is_sharp) & (ang <= cfg.coplanar_angle_rad)

    weights = np.maximum(1e-18, 0.5 * (arrays.p_areas[pa] + arrays.p_areas[pb]))
    total_w = float(weights.sum())
    sharp_ratio_w = float(weights[is_sharp].sum()) / total_w
    coplanar_ratio_w = float(weights[is_coplanar].sum()) / total_w

    n_int = int(ang.size)
    sharp_ratio_u = float(np.count_nonzero(is_sharp)) / n_int
    coplanar_ratio_u = float(np.count_nonzero(is_coplanar)) / n_int

    if (
        sharp_ratio_w >= cfg.hard_surface_crease_ratio
        or coplanar_ratio_w >= cfg.hard_surface_coplanar_ratio
        or sharp_ratio_u >= cfg.hard_surface_crease_ratio
        or coplanar_ratio_u >= cfg.hard_surface_coplanar_ratio
    ):
        return "HARD_SURFACE"
    return "ORGANIC"


def _split_mixed_island_by_zones(
    island_polys: np.ndarray,
    arrays: _MeshArrays,
    edge_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cfg: SeparateConfig,
) -> list[tuple[str, np.ndarray, bool]]:
    """Split a connected island into ``HARD_SURFACE`` vs ``ORGANIC`` regions along major creases.

    Returns a list of ``(zone, poly_indices, is_zone_cut)``. If all regions share the same
    zone, the island is kept intact with ``is_zone_cut=False``.
    """
    poly_a, poly_b, angles, marked_sharp = edge_data
    n_p = arrays.p_total.shape[0]
    in_island = np.zeros(n_p, dtype=bool)
    in_island[island_polys] = True
    internal_mask = in_island[poly_a] & in_island[poly_b]

    if not np.any(internal_mask):
        return [("HARD_SURFACE", island_polys, False)]

    pa = poly_a[internal_mask]
    pb = poly_b[internal_mask]
    ang = angles[internal_mask]
    sharp_flag = marked_sharp[internal_mask]
    is_crease = (ang >= cfg.crease_angle_rad) | (sharp_flag & (ang > cfg.coplanar_angle_rad))

    # Build local adjacency over island polygons.
    local_idx_map = {int(p): i for i, p in enumerate(island_polys)}
    m = len(island_polys)
    smooth_adj: list[list[int]] = [[] for _ in range(m)]
    crease_edges_local: list[tuple[int, int]] = []

    for a_val, b_val, crease in zip(pa.tolist(), pb.tolist(), is_crease.tolist()):
        la = local_idx_map[a_val]
        lb = local_idx_map[b_val]
        if crease:
            crease_edges_local.append((la, lb))
        else:
            smooth_adj[la].append(lb)
            smooth_adj[lb].append(la)

    # 1. Grow smooth/planar regions bounded by crease chains.
    region_of = [-1] * m
    regions: list[list[int]] = []
    for start in range(m):
        if region_of[start] != -1:
            continue
        rid = len(regions)
        comp: list[int] = []
        q = deque([start])
        region_of[start] = rid
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in smooth_adj[cur]:
                if region_of[nb] == -1:
                    region_of[nb] = rid
                    q.append(nb)
        regions.append(comp)

    if len(regions) <= 1:
        zone = _classify_poly_subset(island_polys, arrays, edge_data, cfg)
        return [(zone, island_polys, False)]

    # 2. Precompute per-region interior stats & cross-region adjacency ONCE (O(E + P)) for O(R log R) merges.
    n_edges = int(pa.size)
    ang_full = ang
    sharp_flag_full = sharp_flag
    is_sharp_all = (ang_full >= cfg.crease_angle_rad) | (sharp_flag_full & (ang_full > cfg.coplanar_angle_rad))
    is_cop_all = (~is_sharp_all) & (ang_full <= cfg.coplanar_angle_rad)
    w_all = np.maximum(1e-18, 0.5 * (arrays.p_areas[pa] + arrays.p_areas[pb]))

    # Stats accumulator per region: [n_int, n_sharp, n_cop, w_tot, w_sharp, w_cop]
    reg_stats: dict[int, list[float]] = {rid: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for rid in range(len(regions))}
    reg_adj: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    # Cross-boundary edge stats stored between sorted pairs (min_r, max_r): [n, ns, nc, wt, ws, wc]
    cross_stats: dict[tuple[int, int], list[float]] = {}

    for la, lb, sh, cp, w in zip(
        (local_idx_map[p] for p in pa.tolist()),
        (local_idx_map[p] for p in pb.tolist()),
        is_sharp_all.tolist(),
        is_cop_all.tolist(),
        w_all.tolist(),
    ):
        ra = region_of[la]
        rb = region_of[lb]
        if ra == rb:
            st = reg_stats[ra]
            st[0] += 1.0
            if sh:
                st[1] += 1.0
                st[4] += w
            elif cp:
                st[2] += 1.0
                st[5] += w
            st[3] += w
        else:
            reg_adj[ra][rb] += 1
            reg_adj[rb][ra] += 1
            pk = (ra, rb) if ra < rb else (rb, ra)
            cs = cross_stats.get(pk)
            if cs is None:
                cs = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                cross_stats[pk] = cs
            cs[0] += 1.0
            if sh:
                cs[1] += 1.0
                cs[4] += w
            elif cp:
                cs[2] += 1.0
                cs[5] += w
            cs[3] += w

    def _zone_from_stats(st: list[float]) -> str:
        if st[0] <= 0.0 or st[3] <= 0.0:
            return "HARD_SURFACE"
        sw = st[4] / st[3]
        cw = st[5] / st[3]
        su = st[1] / st[0]
        cu = st[2] / st[0]
        if (
            sw >= cfg.hard_surface_crease_ratio
            or cw >= cfg.hard_surface_coplanar_ratio
            or su >= cfg.hard_surface_crease_ratio
            or cu >= cfg.hard_surface_coplanar_ratio
        ):
            return "HARD_SURFACE"
        return "ORGANIC"

    region_zones: dict[int, str] = {}
    region_polys: dict[int, list[int]] = {}
    for rid, local_list in enumerate(regions):
        region_polys[rid] = list(local_list)
        region_zones[rid] = _zone_from_stats(reg_stats[rid])

    # Single-pass size-ordered union merge over precomputed adjacency (avoids O(R * (E + P)) rebuilds).
    min_faces = max(1, cfg.min_zone_faces)
    uf_parent: dict[int, int] = {rid: rid for rid in region_polys}

    def _uf_find(r: int) -> int:
        while uf_parent[r] != r:
            uf_parent[r] = uf_parent[uf_parent[r]]
            r = uf_parent[r]
        return r

    candidate_rids = sorted(
        (rid for rid, plist in region_polys.items() if len(plist) < min_faces),
        key=lambda r: len(region_polys[r]),
    )
    for orig_rid in candidate_rids:
        rid = _uf_find(orig_rid)
        if rid not in region_polys or len(region_polys[rid]) >= min_faces:
            continue
        neighbors = reg_adj.get(rid)
        if not neighbors:
            continue
        rid_zone = region_zones[rid]
        target_rid = max(
            neighbors.keys(),
            key=lambda nb: (region_zones[nb] == rid_zone, neighbors[nb], len(region_polys[nb])),
        )
        target_rid = _uf_find(target_rid)
        if target_rid == rid:
            continue

        # Accumulate internal + newly internalized boundary stats into target_rid.
        st_t = reg_stats[target_rid]
        st_r = reg_stats[rid]
        for i in range(6):
            st_t[i] += st_r[i]
        pk = (rid, target_rid) if rid < target_rid else (target_rid, rid)
        cs = cross_stats.pop(pk, None)
        if cs is not None:
            for i in range(6):
                st_t[i] += cs[i]

        region_polys[target_rid].extend(region_polys[rid])
        del region_polys[rid]
        del region_zones[rid]
        uf_parent[rid] = target_rid
        region_zones[target_rid] = _zone_from_stats(st_t)

        # Transfer adjacency & cross stats from rid -> target_rid incrementally.
        r_neighbors = reg_adj.pop(rid, {})
        reg_adj[target_rid].pop(rid, None)
        for nb, cnt in r_neighbors.items():
            if nb == target_rid or nb not in region_polys:
                continue
            reg_adj[nb].pop(rid, None)
            reg_adj[target_rid][nb] += cnt
            reg_adj[nb][target_rid] += cnt
            old_pk = (rid, nb) if rid < nb else (nb, rid)
            old_cs = cross_stats.pop(old_pk, None)
            if old_cs is not None:
                new_pk = (target_rid, nb) if target_rid < nb else (nb, target_rid)
                cur_cs = cross_stats.get(new_pk)
                if cur_cs is None:
                    cross_stats[new_pk] = old_cs
                else:
                    for i in range(6):
                        cur_cs[i] += old_cs[i]

    # Sync region_of for step 3 BFS over remaining regions.
    if len(region_polys) < len(regions):
        for r_root, plist in region_polys.items():
            for lp in plist:
                region_of[lp] = r_root

    # 3. Merge adjacent regions that share the exact same zone so cubes stay 1 object.
    all_zones = set(region_zones.values())
    if len(all_zones) <= 1:
        sole_zone = next(iter(all_zones)) if all_zones else "HARD_SURFACE"
        return [(sole_zone, island_polys, False)]

    visited_r: set[int] = set()
    final_parts: list[tuple[str, np.ndarray, bool]] = []
    for start_r in sorted(region_polys.keys()):
        if start_r in visited_r:
            continue
        zone = region_zones[start_r]
        grouped_local: list[int] = []
        q = deque([start_r])
        visited_r.add(start_r)
        while q:
            cur_r = q.popleft()
            grouped_local.extend(region_polys[cur_r])
            for nb_r in reg_adj.get(cur_r, ()):
                if nb_r not in visited_r and region_zones.get(nb_r) == zone:
                    visited_r.add(nb_r)
                    q.append(nb_r)
        poly_arr = island_polys[np.array(sorted(grouped_local), dtype=np.int32)]
        final_parts.append((zone, poly_arr, True))

    return final_parts


def _bisect_polys_spatial(
    poly_indices: np.ndarray,
    arrays: _MeshArrays,
    max_chunk_tris: int,
) -> list[np.ndarray]:
    """Recursively bisect ``poly_indices`` along longest bbox axis until <= ``max_chunk_tris``."""
    limit = max(1, int(max_chunk_tris))
    chunks: list[np.ndarray] = []
    stack: list[np.ndarray] = [poly_indices]

    while stack:
        cur = stack.pop()
        total_tris = int(arrays.p_tris[cur].sum())
        if total_tris <= limit or cur.size <= 1:
            chunks.append(cur)
            continue

        centroids = arrays.p_centroids[cur]
        spans = centroids.max(axis=0) - centroids.min(axis=0)
        axis = int(np.argmax(spans))

        if float(spans[axis]) <= 1e-12:
            mid = cur.size // 2
            left = cur[:mid]
            right = cur[mid:]
        else:
            order = np.argsort(centroids[:, axis], kind="mergesort")
            ordered = cur[order]
            cum_tris = np.cumsum(arrays.p_tris[ordered], dtype=np.int64)
            split_idx = int(np.searchsorted(cum_tris, total_tris // 2, side="right"))
            split_idx = max(1, min(ordered.size - 1, split_idx))
            left = ordered[:split_idx]
            right = ordered[split_idx:]

        stack.append(right)
        stack.append(left)

    return chunks


def _extract_submesh_from_arrays(
    name: str,
    poly_indices: np.ndarray,
    arrays: _MeshArrays,
) -> bpy.types.Mesh:
    """Create a new ``bpy.types.Mesh`` for ``poly_indices``, preserving materials, UVs, and edge flags."""
    keep_p = np.asarray(poly_indices, dtype=np.int32)
    dst_mesh = bpy.data.meshes.new(name)
    if keep_p.size == 0:
        return dst_mesh

    sub_totals = arrays.p_total[keep_p]
    sub_starts_src = arrays.p_start[keep_p]
    sub_starts_dst = np.concatenate(([0], np.cumsum(sub_totals[:-1]))).astype(np.int32)
    total_loops = int(sub_totals.sum())

    offsets = np.repeat(sub_starts_src - sub_starts_dst, sub_totals)
    sub_loop_idx = np.arange(total_loops, dtype=np.int32) + offsets
    sub_l_vert = arrays.l_vert[sub_loop_idx]

    uniq_v, remapped_l_vert = np.unique(sub_l_vert, return_inverse=True)

    dst_mesh.vertices.add(int(uniq_v.size))
    dst_mesh.vertices.foreach_set("co", arrays.v_co[uniq_v].ravel())

    dst_mesh.loops.add(total_loops)
    dst_mesh.loops.foreach_set("vertex_index", remapped_l_vert.astype(np.int32, copy=False))

    dst_mesh.polygons.add(int(keep_p.size))
    dst_mesh.polygons.foreach_set("loop_start", sub_starts_dst)
    dst_mesh.polygons.foreach_set("loop_total", sub_totals.astype(np.int32, copy=False))
    dst_mesh.polygons.foreach_set("use_smooth", arrays.p_smooth[keep_p])

    # Compact material slots to only those referenced by this part.
    raw_mats = arrays.p_mat[keep_p]
    if arrays.materials:
        n_src_mats = len(arrays.materials)
        clamped_mats = np.clip(raw_mats, 0, n_src_mats - 1)
        used_slots = np.unique(clamped_mats)
        remap = np.zeros(n_src_mats, dtype=np.int32)
        for new_idx, old_idx in enumerate(used_slots.tolist()):
            dst_mesh.materials.append(arrays.materials[old_idx])
            remap[old_idx] = new_idx
        dst_mesh.polygons.foreach_set("material_index", remap[clamped_mats])

    dst_mesh.update(calc_edges=True)

    # Copy all UV layers.
    for uv_name, is_active, is_active_render, uv_arr in arrays.uv_layers:
        dst_uv = dst_mesh.uv_layers.new(name=uv_name)
        dst_uv.active = is_active
        dst_uv.active_render = is_active_render
        if total_loops > 0:
            dst_uv.data.foreach_set("uv", uv_arr[sub_loop_idx].ravel())

    # Copy sharp & seam flags on matched edges.
    sub_e_n = len(dst_mesh.edges)
    if sub_e_n > 0 and arrays.e_keys_sorted.size > 0:
        sub_ev = np.empty(sub_e_n * 2, dtype=np.int32)
        dst_mesh.edges.foreach_get("vertices", sub_ev)
        sub_ev = sub_ev.reshape((-1, 2))
        orig_ev = uniq_v[sub_ev]
        q_keys = _edge_keys(orig_ev[:, 0], orig_ev[:, 1], arrays.v_stride)
        pos = np.searchsorted(arrays.e_keys_sorted, q_keys)
        pos_c = np.minimum(pos, arrays.e_keys_sorted.size - 1)
        valid = arrays.e_keys_sorted[pos_c] == q_keys
        src_e = arrays.e_key_order[pos_c]
        dst_mesh.edges.foreach_set("use_edge_sharp", np.where(valid, arrays.e_sharp[src_e], False))
        dst_mesh.edges.foreach_set("use_seam", np.where(valid, arrays.e_seam[src_e], False))

    dst_mesh.update()
    return dst_mesh


def _is_part_off_origin(mesh: bpy.types.Mesh) -> bool:
    """Return True when local-space mesh bounds center is significantly away from (0, 0, 0)."""
    n_v = len(mesh.vertices)
    if n_v == 0:
        return False
    co = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape((-1, 3))
    min_co = co.min(axis=0)
    max_co = co.max(axis=0)
    center = 0.5 * (min_co + max_co)
    diag = float(np.linalg.norm(max_co - min_co))
    center_dist = float(np.linalg.norm(center))
    return center_dist > max(1e-4, 0.05 * diag)


def _cleanup_existing_parts_collection(
    col_name: str,
    source_name: str,
    explicit_col_name: str = "",
) -> None:
    """Remove any stale ``<Name>_PolyGone_Parts`` collections (including 63-char truncated names)."""
    candidate_cols: list[bpy.types.Collection] = []
    seen_col_names: set[str] = set()
    for name_hint in (explicit_col_name, col_name):
        if name_hint:
            col = bpy.data.collections.get(name_hint)
            if col is not None and col.name not in seen_col_names:
                seen_col_names.add(col.name)
                candidate_cols.append(col)
    for col in list(bpy.data.collections):
        if col.get(SPLIT_SOURCE_PROP_KEY) == source_name and col.name not in seen_col_names:
            seen_col_names.add(col.name)
            candidate_cols.append(col)

    for old_col in candidate_cols:
        owned_objs = [
            o for o in list(old_col.all_objects) if o.get(SPLIT_SOURCE_PROP_KEY) == source_name
        ]
        child_cols = _collect_descendant_collections(old_col)

        for parent_col in list(bpy.data.collections):
            if old_col.name in parent_col.children:
                parent_col.children.unlink(old_col)
        for scene in bpy.data.scenes:
            if old_col.name in scene.collection.children:
                scene.collection.children.unlink(old_col)

        for obj in owned_objs:
            mesh_data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh_data is not None and mesh_data.users == 0:
                bpy.data.meshes.remove(mesh_data)

        for sub in reversed(child_cols):
            if len(sub.objects) == 0 and len(sub.children) == 0:
                bpy.data.collections.remove(sub)
        if len(old_col.objects) == 0 and len(old_col.children) == 0:
            bpy.data.collections.remove(old_col)


def _collect_descendant_collections(root: bpy.types.Collection) -> list[bpy.types.Collection]:
    """Return descendant collections of ``root`` in breadth-first order."""
    out: list[bpy.types.Collection] = []
    q = deque(list(root.children))
    seen: set[str] = set()
    while q:
        col = q.popleft()
        if col.name in seen:
            continue
        seen.add(col.name)
        out.append(col)
        for child in col.children:
            q.append(child)
    return out


def _get_or_create_subcollection(
    parent: bpy.types.Collection,
    name: str,
) -> bpy.types.Collection:
    """Create (or reuse if empty/unparented) a child collection under ``parent``."""
    existing = bpy.data.collections.get(name)
    if existing is not None:
        if existing.name not in parent.children:
            parent.children.link(existing)
        return existing
    col = bpy.data.collections.new(name)
    parent.children.link(col)
    return col


def _group_small_specs(
    small_specs: list[tuple[str, np.ndarray, bool]],
    arrays: _MeshArrays,
    cfg: SeparateConfig,
) -> tuple[list[_PartSpec], int]:
    """Optionally batch numerous tiny loose islands into grouped small-part objects."""
    if not small_specs:
        return ([], 0)

    if (
        cfg.group_small_parts_threshold_tris <= 0
        or len(small_specs) < max(2, cfg.min_small_parts_to_group)
    ):
        return (
            [
                _PartSpec(poly_indices=polys, engine_override=zone, has_open_cut=is_cut)
                for zone, polys, is_cut in small_specs
            ],
            0,
        )

    # Group by (engine_override, has_open_cut) so Hard-Surface and Organic batches stay distinct.
    by_key: dict[tuple[str, bool], list[np.ndarray]] = defaultdict(list)
    for zone, polys, is_cut in small_specs:
        by_key[(zone, is_cut)].append(polys)

    batched_specs: list[_PartSpec] = []
    batch_count = 0
    max_batch_tris = max(1, cfg.small_parts_batch_target_tris)

    for (zone, is_cut), poly_groups in by_key.items():
        if len(poly_groups) < max(2, cfg.min_small_parts_to_group):
            for polys in poly_groups:
                batched_specs.append(
                    _PartSpec(poly_indices=polys, engine_override=zone, has_open_cut=is_cut)
                )
            continue

        cur_polys: list[np.ndarray] = []
        cur_tris = 0
        for polys in poly_groups:
            p_tris = int(arrays.p_tris[polys].sum())
            if cur_polys and cur_tris + p_tris > max_batch_tris:
                batched_specs.append(
                    _PartSpec(
                        poly_indices=np.concatenate(cur_polys),
                        engine_override=zone,
                        has_open_cut=is_cut,
                        is_small_batch=True,
                    )
                )
                batch_count += 1
                cur_polys = []
                cur_tris = 0
            cur_polys.append(polys)
            cur_tris += p_tris

        if cur_polys:
            batched_specs.append(
                _PartSpec(
                    poly_indices=np.concatenate(cur_polys),
                    engine_override=zone,
                    has_open_cut=is_cut,
                    is_small_batch=len(cur_polys) > 1,
                )
            )
            if len(cur_polys) > 1:
                batch_count += 1

    return (batched_specs, batch_count)


def separate_mesh_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    config: SeparateConfig | None = None,
) -> SeparateReport:
    """Separate ``obj`` into organized sub-collections under ``<ObjName>_PolyGone_Parts``."""
    steps = iter_separate_mesh_object(context, obj, config)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def _off_thread(fn: Callable[..., _T], *args: Any) -> Generator[None, None, _T]:
    """Run ``fn`` on another thread, yielding while it works. ``fn`` must not use Blender data."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, *args)
        while True:
            try:
                return future.result(timeout=0.01)
            except FutureTimeoutError:
                yield


@contextmanager
def _rest_shape(obj: bpy.types.Object) -> Iterator[bool]:
    """Show ``obj`` unposed and without shape keys, and yield whether bones move it.

    Joining the parts gives the rig back, so a pose left in the parts would be applied twice.
    """
    rigs = [mod.object for mod in obj.modifiers if mod.type == "ARMATURE" and mod.object is not None]
    if obj.parent is not None and obj.parent.type == "ARMATURE" and is_rigged(obj):
        rigs.append(obj.parent)
    armatures = list({rig.data.name_full: rig.data for rig in rigs}.values())
    poses = [data.pose_position for data in armatures]
    only_key, key_index = obj.show_only_shape_key, obj.active_shape_key_index
    try:
        for data in armatures:
            data.pose_position = "REST"
        if obj.data.shape_keys is not None:
            obj.show_only_shape_key = True
            obj.active_shape_key_index = 0
        yield bool(rigs)
    finally:
        for data, pose in zip(armatures, poses):
            data.pose_position = pose
        if obj.data.shape_keys is not None:
            obj.show_only_shape_key = only_key
            obj.active_shape_key_index = key_index


def iter_separate_mesh_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    config: SeparateConfig | None = None,
) -> Generator[None, None, SeparateReport]:
    """Do the work of ``separate_mesh_object`` in short steps, so a window can keep drawing.

    Nothing in the scene changes until the last step, so closing the generator before that leaves
    everything as it was.
    """
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        raise TypeError(f"Expected MESH object, got {getattr(obj, 'type', None)!r}")

    cfg = config or SeparateConfig()
    mode = cfg.separation_mode.upper()
    if mode not in _VALID_SEPARATION_MODES:
        raise ValueError(
            f"Unsupported separation_mode {cfg.separation_mode!r}; expected one of {sorted(_VALID_SEPARATION_MODES)}"
        )
    surf_type = cfg.separation_surface_type.upper()
    if surf_type not in _VALID_SURFACE_TYPES:
        raise ValueError(
            f"Unsupported separation_surface_type {cfg.separation_surface_type!r}; "
            f"expected one of {sorted(_VALID_SURFACE_TYPES)}"
        )

    from ..pipeline.runner import BACKUP_PROP_KEY, backup_original_object

    source_name = obj.name
    root_col_name = f"{source_name}{SPLIT_PARTS_SUFFIX}"
    warnings: list[str] = []

    if obj.mode == "EDIT":
        obj.update_from_editmode()

    with temporary_object_mode(obj):
        ensure_single_user_mesh(obj)

        # Evaluate modifiers on a temporary mesh copy BEFORE mutating backups.
        if cfg.apply_modifiers and len(obj.modifiers) > 0:
            with _rest_shape(obj) as has_bones:
                depsgraph = context.evaluated_depsgraph_get()
                depsgraph.update()
                work_mesh = bpy.data.meshes.new_from_object(
                    obj.evaluated_get(depsgraph),
                    preserve_all_data_layers=True,
                    depsgraph=depsgraph,
                )
            if has_bones:
                warnings.append("The parts are in the rest pose. Join Parts Again brings the bones back.")
        else:
            work_mesh = obj.data.copy()

        try:
            world_loc, world_rot, world_scale = obj.matrix_world.decompose()
            if cfg.normalize_scale:
                scale_vec = (float(world_scale.x), float(world_scale.y), float(world_scale.z))
                scale_det = scale_vec[0] * scale_vec[1] * scale_vec[2]
                flip_winding = scale_det < 0.0
                part_matrix = Matrix.Translation(world_loc) @ world_rot.to_matrix().to_4x4()
            else:
                scale_vec = (1.0, 1.0, 1.0)
                flip_winding = False
                part_matrix = obj.matrix_world.copy()

            finish_arrays = _read_mesh_arrays(work_mesh, scale_vec=scale_vec, flip_winding=flip_winding)
        finally:
            bpy.data.meshes.remove(work_mesh)

        yield
        arrays = yield from _off_thread(finish_arrays)
        n_p = int(arrays.p_total.shape[0])
        initial_tris = int(arrays.p_tris.sum()) if n_p > 0 else 0
        if n_p == 0 or arrays.tris.shape[0] == 0:
            warnings.append("Source mesh has no faces to separate.")
            return SeparateReport(
                source_object_name=source_name,
                backup_object_name="",
                root_collection_name="",
                initial_tris=0,
                mode_used=mode,
                surface_type_used=surf_type,
                warnings=warnings,
            )

        # Build connected polygon islands via pure-NumPy Union-Find (skip degenerate 0-tri polys).
        tri_labels, num_islands = yield from _off_thread(
            find_triangle_islands_numpy, arrays.tris, arrays.v_co.shape[0]
        )
        poly_island = np.full(n_p, -1, dtype=np.int32)
        poly_island[arrays.tri_poly_idx] = tri_labels

        island_groups: list[np.ndarray] = []
        for isl_id in range(num_islands):
            isl_polys = np.flatnonzero(poly_island == isl_id).astype(np.int32, copy=False)
            if isl_polys.size > 0:
                island_groups.append(isl_polys)

        edge_data = yield from _off_thread(_compute_interior_edge_data, arrays)

        def _resolve_zone(poly_idx: np.ndarray) -> str:
            if surf_type in ("HARD_SURFACE", "ORGANIC"):
                return surf_type
            return _classify_poly_subset(poly_idx, arrays, edge_data, cfg)

        specs: list[_PartSpec] = []
        small_batch_count = 0
        skipped_spatial_for_organic = False

        if mode == "BY_MATERIAL":
            unique_mats = np.unique(arrays.p_mat)
            for mat_idx in unique_mats.tolist():
                mat_polys = np.flatnonzero(arrays.p_mat == mat_idx).astype(np.int32, copy=False)
                if mat_polys.size > 0:
                    specs.append(
                        _PartSpec(poly_indices=mat_polys, engine_override=_resolve_zone(mat_polys))
                    )

        elif mode == "SPATIAL_CHUNKS":
            if surf_type == "ORGANIC":
                warnings.append(
                    "SPATIAL_CHUNKS creates open cut boundaries that disable QuadriFlow and "
                    "occlusion culling on organic chunks."
                )
            all_polys = np.arange(n_p, dtype=np.int32)
            chunks = _bisect_polys_spatial(all_polys, arrays, cfg.max_chunk_tris)
            is_split = len(chunks) > 1
            for ch in chunks:
                specs.append(
                    _PartSpec(
                        poly_indices=ch,
                        engine_override=_resolve_zone(ch),
                        is_spatial_chunk=is_split,
                        has_open_cut=is_split,
                    )
                )

        else:
            # AUTO, BY_LOOSE_PARTS, BY_SURFACE_ZONE
            raw_parts: list[tuple[str, np.ndarray, bool]] = []
            for isl_polys in island_groups:
                if (
                    surf_type == "AUTO_DETECT"
                    and mode in ("AUTO", "BY_SURFACE_ZONE")
                ):
                    zones = yield from _off_thread(_split_mixed_island_by_zones, isl_polys, arrays, edge_data, cfg)
                    raw_parts.extend(zones)
                else:
                    raw_parts.append((_resolve_zone(isl_polys), isl_polys, False))

            # Separate tiny loose fasteners (< threshold) from regular parts for optional batching.
            small_threshold = max(0, cfg.group_small_parts_threshold_tris)
            small_candidates: list[tuple[str, np.ndarray, bool]] = []
            regular_candidates: list[tuple[str, np.ndarray, bool]] = []
            for zone, polys, is_cut in raw_parts:
                p_tris = int(arrays.p_tris[polys].sum())
                if (
                    small_threshold > 0
                    and not is_cut
                    and p_tris < small_threshold
                    and p_tris <= cfg.max_chunk_tris
                ):
                    small_candidates.append((zone, polys, is_cut))
                else:
                    regular_candidates.append((zone, polys, is_cut))

            small_specs, small_batch_count = _group_small_specs(small_candidates, arrays, cfg)
            specs.extend(small_specs)

            for zone, polys, is_cut in regular_candidates:
                p_tris = int(arrays.p_tris[polys].sum())
                if mode == "AUTO" and p_tris > cfg.max_chunk_tris:
                    if zone == "HARD_SURFACE":
                        chunks = _bisect_polys_spatial(polys, arrays, cfg.max_chunk_tris)
                        is_split = len(chunks) > 1
                        for ch in chunks:
                            specs.append(
                                _PartSpec(
                                    poly_indices=ch,
                                    engine_override="HARD_SURFACE",
                                    is_spatial_chunk=is_split,
                                    has_open_cut=is_split or is_cut,
                                )
                            )
                        continue
                    else:
                        skipped_spatial_for_organic = True
                        warnings.append(
                            f"Kept monolithic ORGANIC part ({p_tris:,} tris) intact without "
                            "SPATIAL_CHUNKS so QuadriFlow remains valid."
                        )
                specs.append(
                    _PartSpec(
                        poly_indices=polys,
                        engine_override=zone,
                        is_spatial_chunk=False,
                        has_open_cut=is_cut,
                    )
                )

        # Build every part first. The scene changes only after this, in one go.
        part_meshes: list[bpy.types.Mesh] = []
        try:
            for sp in specs:
                part_meshes.append(_extract_submesh_from_arrays("_PolyGone_Part", sp.poly_indices, arrays))
                yield
        except BaseException:
            for mesh in part_meshes:
                bpy.data.meshes.remove(mesh)
            raise

        backup_name = ""
        if cfg.keep_backup:
            existing_backup_name = obj.get(BACKUP_PROP_KEY)
            existing_backup = (
                bpy.data.objects.get(existing_backup_name) if existing_backup_name else None
            )
            if (
                existing_backup is not None
                and existing_backup.get("poly_gone_source_name") == source_name
            ):
                backup_name = str(existing_backup.name)
            else:
                backup_obj = backup_original_object(context, obj)
                backup_name = backup_obj.name

        # Remove stale prior <ObjName>_PolyGone_Parts (including 63-byte truncated names).
        if cfg.replace_existing_parts:
            _cleanup_existing_parts_collection(
                root_col_name,
                source_name,
                explicit_col_name=str(obj.get(SPLIT_COLLECTION_PROP_KEY) or ""),
            )

        orig_col_names = [
            col.name
            for col in list(obj.users_collection)
            if col.name != "_PolyGone_Backups"
        ]
        root_col = bpy.data.collections.get(root_col_name)
        if root_col is None:
            root_col = bpy.data.collections.new(root_col_name)
        if root_col.name not in context.scene.collection.children:
            context.scene.collection.children.link(root_col)
        root_col[SPLIT_SOURCE_PROP_KEY] = source_name
        root_col[SPLIT_SOURCE_COLLECTIONS_KEY] = json.dumps(orig_col_names)

        # Determine whether mixed Hard-Surface & Organic sub-collections are needed.
        has_hs = any(sp.engine_override == "HARD_SURFACE" for sp in specs)
        has_org = any(sp.engine_override == "ORGANIC" for sp in specs)
        use_mixed_subcols = (
            has_hs
            and has_org
            and (surf_type == "AUTO_DETECT" or mode == "BY_SURFACE_ZONE")
        )

        created_objects: list[str] = []
        created_subcols: dict[str, bpy.types.Collection] = {}
        hs_count = 0
        org_count = 0
        spatial_count = 0
        total_part_tris = 0

        for idx, sp in enumerate(specs, start=1):
            part_tris = int(arrays.p_tris[sp.poly_indices].sum())
            total_part_tris += part_tris

            if sp.is_spatial_chunk:
                sub_name = f"{source_name}_Spatial_Chunks"
                part_suffix = f"Chunk_{idx:03d}"
                spatial_count += 1
            elif use_mixed_subcols:
                if sp.engine_override == "HARD_SURFACE":
                    sub_name = f"{source_name}_HardSurface_Parts"
                else:
                    sub_name = f"{source_name}_Organic_Parts"
                part_suffix = f"Part_{idx:03d}"
            elif part_tris >= _LARGE_PART_TRIS:
                sub_name = f"{source_name}_Large_Parts"
                part_suffix = f"Part_{idx:03d}"
            elif part_tris >= _MEDIUM_PART_TRIS:
                sub_name = f"{source_name}_Medium_Parts"
                part_suffix = f"Part_{idx:03d}"
            else:
                sub_name = f"{source_name}_Small_Parts"
                part_suffix = f"SmallBatch_{idx:03d}" if sp.is_small_batch else f"Part_{idx:03d}"

            if sp.engine_override == "HARD_SURFACE":
                hs_count += 1
            else:
                org_count += 1

            sub_col = created_subcols.get(sub_name)
            if sub_col is None:
                sub_col = _get_or_create_subcollection(root_col, sub_name)
                created_subcols[sub_name] = sub_col

            part_name = f"{source_name}_{part_suffix}"
            part_mesh = part_meshes[idx - 1]
            part_mesh.name = f"{part_name}_Mesh"
            part_obj = bpy.data.objects.new(part_name, part_mesh)
            part_obj.matrix_world = part_matrix

            part_obj[SPLIT_SOURCE_PROP_KEY] = source_name
            part_obj[SPLIT_GROUP_PROP_KEY] = source_name
            part_obj[ENGINE_OVERRIDE_PROP_KEY] = sp.engine_override
            if sp.has_open_cut:
                part_obj[OPEN_CUT_PROP_KEY] = True
            if sp.is_spatial_chunk or _is_part_off_origin(part_mesh):
                part_obj[OFF_ORIGIN_PROP_KEY] = True

            sub_col.objects.link(part_obj)
            created_objects.append(part_obj.name)

        # Unlink & hide original source object so it never z-fights with separated parts.
        obj[SPLIT_COLLECTION_PROP_KEY] = root_col.name
        if cfg.unlink_source:
            for col in list(obj.users_collection):
                if col.name != "_PolyGone_Backups":
                    col.objects.unlink(obj)
            obj.hide_viewport = True
            obj.hide_render = True
            obj.use_fake_user = True
        else:
            obj.hide_viewport = True
            obj.hide_render = True

        return SeparateReport(
            source_object_name=source_name,
            backup_object_name=backup_name,
            root_collection_name=root_col.name,
            sub_collections=list(created_subcols.keys()),
            created_objects=created_objects,
            initial_tris=initial_tris,
            total_part_tris=total_part_tris,
            mode_used=mode,
            surface_type_used=surf_type,
            hard_surface_parts=hs_count,
            organic_parts=org_count,
            spatial_chunks_created=spatial_count,
            small_part_batches=small_batch_count,
            skipped_spatial_for_organic=skipped_spatial_for_organic,
            warnings=warnings,
        )


def _find_split_source(parts: list[bpy.types.Object]) -> bpy.types.Object | None:
    """Return the hidden original when all ``parts`` were split from it."""
    names = {part.get(SPLIT_SOURCE_PROP_KEY) for part in parts}
    name = names.pop() if len(names) == 1 else None
    source = bpy.data.objects.get(name) if isinstance(name, str) else None
    if source is None or source.type != "MESH" or source in parts or not len(source.data.polygons):
        return None
    return source


def _weld_cut_borders(bm: bmesh.types.BMesh, source_mesh: bpy.types.Mesh) -> None:
    """Join the parts again where they were cut, but not where the original was already open."""
    border = [v for v in bm.verts if v.is_boundary]
    if not border:
        return
    corners = np.array([v.co[:] for v in border])
    reach = max(float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0))) * 1e-6, 1e-7)
    tree = KDTree(len(source_mesh.vertices))
    for vert in source_mesh.vertices:
        tree.insert(vert.co, vert.index)
    tree.balance()
    cut = [v for v in border if len(tree.find_range(v.co, reach)) < 2]
    bmesh.ops.remove_doubles(bm, verts=cut, dist=reach)


def _rebuild_from_source(
    merged: bpy.types.Object,
    source: bpy.types.Object,
    warnings: list[str],
) -> bpy.types.Object:
    """Return a copy of ``source`` that holds the joined faces, with its rig and other data."""
    to_source = source.matrix_world.inverted_safe() @ merged.matrix_world
    mesh = merged.data
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(to_source)
        if to_source.determinant() < 0.0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        _weld_cut_borders(bm, source.data)
        plan = plan_carry_over(source, bm, 2.5)
        if plan is not None:
            warnings.extend(plan.warnings)
            warnings.extend(f"{reason}. Check the joined model." for reason in plan.reasons)

        result = source.copy()
        result.data = source.data.copy()
        for key in [key for key in result.keys() if key.startswith("poly_gone_")]:
            del result[key]
        for mod in [mod for mod in result.modifiers if mod.type != "ARMATURE"]:
            result.modifiers.remove(mod)  # The parts already include what these did.
        result.data.materials.clear()
        for material in mesh.materials:
            result.data.materials.append(material)
        for slot in result.material_slots:
            slot.link = "DATA"
        write_mesh_with_carry_over(result, bm, plan)

        opened = sum(e.is_boundary for e in bm.edges)
    finally:
        bm.free()
    result.hide_viewport = result.hide_render = False
    result.use_fake_user = False
    name, data_name = merged.name, mesh.name
    bpy.data.objects.remove(merged)
    bpy.data.meshes.remove(mesh)
    result.name, result.data.name = name, data_name

    source_edges = np.empty(len(source.data.loops), dtype=np.int32)
    source.data.loops.foreach_get("edge_index", source_edges)
    was_open = int(np.count_nonzero(np.bincount(source_edges) == 1))
    if was_open == 0 and opened > 0:
        warnings.append(
            f"Small gaps are left where the parts meet ({opened:,} open edges). "
            "For a closed model, optimize it whole instead of in parts."
        )
    return result


def _resolve_merge_inputs(
    collection_or_objects: bpy.types.Collection | Iterable[bpy.types.Object],
) -> tuple[list[bpy.types.Object], list[str], str]:
    """Collect valid mesh part objects and skipped names from a collection or iterable."""
    inferred_base = ""
    if isinstance(collection_or_objects, bpy.types.Collection):
        candidates = list(collection_or_objects.all_objects)
        src_prop = collection_or_objects.get(SPLIT_SOURCE_PROP_KEY)
        if isinstance(src_prop, str) and src_prop:
            inferred_base = src_prop
        elif collection_or_objects.name.endswith(SPLIT_PARTS_SUFFIX):
            inferred_base = collection_or_objects.name[: -len(SPLIT_PARTS_SUFFIX)]
        else:
            inferred_base = collection_or_objects.name
    else:
        candidates = list(collection_or_objects)

    valid: list[bpy.types.Object] = []
    skipped: list[str] = []
    seen: set[int] = set()
    for obj in candidates:
        if obj is None:
            continue
        ident = obj.as_pointer() if hasattr(obj, "as_pointer") else id(obj)
        if ident in seen:
            continue
        seen.add(ident)

        name = getattr(obj, "name", "<unknown>")
        if getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
            skipped.append(name)
            continue
        if name.endswith("_PG_Backup") or obj.get("poly_gone_source_name") is not None:
            skipped.append(name)
            continue
        if any(getattr(c, "name", "") == "_PolyGone_Backups" for c in getattr(obj, "users_collection", ())):
            skipped.append(name)
            continue
        if len(obj.data.polygons) == 0:
            skipped.append(name)
            continue
        valid.append(obj)

    if not inferred_base and valid:
        src_prop = valid[0].get(SPLIT_SOURCE_PROP_KEY)
        inferred_base = str(src_prop) if src_prop else valid[0].name

    return (valid, skipped, inferred_base)


def merge_separated_parts(
    context: bpy.types.Context,
    collection_or_objects: bpy.types.Collection | Iterable[bpy.types.Object],
    target_name: str = "",
    config: MergeConfig | None = None,
) -> MergeReport:
    """Recombine separated/optimized mesh parts into a single clean mesh object.

    Preserves per-object transforms, unified material slots, UV layers, smooth shading,
    and edge sharp/seam flags without blind destructive vertex welding across thin walls.
    """
    cfg = config or MergeConfig(target_name=target_name)
    resolved_target = (target_name or cfg.target_name).strip()

    parts, skipped, inferred_base = _resolve_merge_inputs(collection_or_objects)
    if not parts:
        return MergeReport(
            merged_object_name="",
            source_part_count=0,
            total_tris=0,
            total_faces=0,
            material_count=0,
            skipped_objects=skipped,
            warnings=["No valid mesh objects found to merge."],
        )

    if not resolved_target:
        resolved_target = f"{inferred_base}_Merged" if inferred_base else "PolyGone_Merged"

    # Use a shared transform when all parts share identical matrix_world; else bake into world space.
    first_mat = parts[0].matrix_world.copy()
    same_xform = all(
        all(
            abs(p.matrix_world[r][c] - first_mat[r][c]) <= 1e-5
            for r in range(4)
            for c in range(4)
        )
        for p in parts[1:]
    )
    target_matrix = first_mat if (cfg.apply_transforms and same_xform) else Matrix.Identity(4)
    target_inv = target_matrix.inverted_safe()
    warnings: list[str] = []

    # Build unified material table and UV layer name order across all parts.
    merged_materials: list[bpy.types.Material | None] = []
    mat_ptr_to_idx: dict[int, int] = {}
    uv_names: list[str] = []
    uv_name_set: set[str] = set()

    for part in parts:
        mesh = part.data
        for mat in mesh.materials:
            if mat is None:
                continue
            ptr = mat.as_pointer() if hasattr(mat, "as_pointer") else id(mat)
            if ptr not in mat_ptr_to_idx:
                mat_ptr_to_idx[ptr] = len(merged_materials)
                merged_materials.append(mat)
        for uv_layer in mesh.uv_layers:
            if uv_layer.name not in uv_name_set:
                uv_name_set.add(uv_layer.name)
                uv_names.append(uv_layer.name)

    v_chunks: list[np.ndarray] = []
    l_vert_chunks: list[np.ndarray] = []
    p_start_chunks: list[np.ndarray] = []
    p_total_chunks: list[np.ndarray] = []
    p_mat_chunks: list[np.ndarray] = []
    p_smooth_chunks: list[np.ndarray] = []
    uv_chunks: dict[str, list[np.ndarray]] = {name: [] for name in uv_names}
    edge_pairs_chunks: list[np.ndarray] = []
    edge_sharp_chunks: list[np.ndarray] = []
    edge_seam_chunks: list[np.ndarray] = []

    v_offset = 0
    l_offset = 0
    total_tris = 0

    for part in parts:
        with temporary_object_mode(part):
            mesh = part.data
            n_v = len(mesh.vertices)
            n_p = len(mesh.polygons)
            n_l = len(mesh.loops)
            n_e = len(mesh.edges)
            if n_v == 0 or n_p == 0 or n_l == 0:
                continue

            co = np.empty(n_v * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
            co = co.reshape((-1, 3))

            if cfg.apply_transforms:
                rel_mat = target_inv @ part.matrix_world
                rot3 = np.array(rel_mat.to_3x3(), dtype=np.float64)
                trans = np.array(rel_mat.translation, dtype=np.float64)
                co = (co.astype(np.float64) @ rot3.T + trans).astype(np.float32)
                flip_winding = rel_mat.determinant() < 0.0
            else:
                flip_winding = False

            p_start = np.empty(n_p, dtype=np.int32)
            p_total = np.empty(n_p, dtype=np.int32)
            p_mat = np.empty(n_p, dtype=np.int32)
            p_smooth = np.empty(n_p, dtype=bool)
            mesh.polygons.foreach_get("loop_start", p_start)
            mesh.polygons.foreach_get("loop_total", p_total)
            mesh.polygons.foreach_get("material_index", p_mat)
            mesh.polygons.foreach_get("use_smooth", p_smooth)

            l_vert = np.empty(n_l, dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", l_vert)

            if flip_winding:
                rev_idx = (
                    np.repeat(2 * p_start + p_total - 1, p_total) - np.arange(n_l, dtype=np.int32)
                )
                l_vert = l_vert[rev_idx]
            else:
                rev_idx = None

            # Remap material indices into unified merged_materials table.
            if len(mesh.materials) > 0:
                local_to_global = np.zeros(len(mesh.materials), dtype=np.int32)
                for local_i, mat in enumerate(mesh.materials):
                    if mat is not None:
                        ptr = mat.as_pointer() if hasattr(mat, "as_pointer") else id(mat)
                        local_to_global[local_i] = mat_ptr_to_idx.get(ptr, 0)
                clamped = np.clip(p_mat, 0, len(mesh.materials) - 1)
                p_mat = local_to_global[clamped]
            else:
                p_mat = np.zeros(n_p, dtype=np.int32)

            v_chunks.append(co)
            l_vert_chunks.append(l_vert + v_offset)
            p_start_chunks.append(p_start + l_offset)
            p_total_chunks.append(p_total)
            p_mat_chunks.append(p_mat)
            p_smooth_chunks.append(p_smooth)

            for uv_name in uv_names:
                uv_layer = mesh.uv_layers.get(uv_name)
                if uv_layer is not None:
                    uv_arr = np.empty(n_l * 2, dtype=np.float32)
                    uv_layer.data.foreach_get("uv", uv_arr)
                    uv_arr = uv_arr.reshape((-1, 2))
                    if rev_idx is not None:
                        uv_arr = uv_arr[rev_idx]
                else:
                    uv_arr = np.zeros((n_l, 2), dtype=np.float32)
                uv_chunks[uv_name].append(uv_arr)

            if cfg.preserve_sharp_seams and n_e > 0:
                ev = np.empty(n_e * 2, dtype=np.int32)
                es = np.empty(n_e, dtype=bool)
                em = np.empty(n_e, dtype=bool)
                mesh.edges.foreach_get("vertices", ev)
                mesh.edges.foreach_get("use_edge_sharp", es)
                mesh.edges.foreach_get("use_seam", em)
                flagged = es | em
                if np.any(flagged):
                    ev = ev.reshape((-1, 2))[flagged] + v_offset
                    edge_pairs_chunks.append(ev)
                    edge_sharp_chunks.append(es[flagged])
                    edge_seam_chunks.append(em[flagged])

            total_tris += int(np.maximum(1, p_total - 2).sum())
            v_offset += n_v
            l_offset += n_l

    merged_mesh = bpy.data.meshes.new(f"{resolved_target}_Mesh")
    all_v = np.concatenate(v_chunks, axis=0)
    all_l_vert = np.concatenate(l_vert_chunks, axis=0)
    all_p_start = np.concatenate(p_start_chunks, axis=0)
    all_p_total = np.concatenate(p_total_chunks, axis=0)
    all_p_mat = np.concatenate(p_mat_chunks, axis=0)
    all_p_smooth = np.concatenate(p_smooth_chunks, axis=0)

    merged_mesh.vertices.add(int(all_v.shape[0]))
    merged_mesh.vertices.foreach_set("co", all_v.ravel())

    merged_mesh.loops.add(int(all_l_vert.shape[0]))
    merged_mesh.loops.foreach_set("vertex_index", all_l_vert.astype(np.int32, copy=False))

    merged_mesh.polygons.add(int(all_p_total.shape[0]))
    merged_mesh.polygons.foreach_set("loop_start", all_p_start.astype(np.int32, copy=False))
    merged_mesh.polygons.foreach_set("loop_total", all_p_total.astype(np.int32, copy=False))
    merged_mesh.polygons.foreach_set("use_smooth", all_p_smooth)

    for mat in merged_materials:
        merged_mesh.materials.append(mat)
    if merged_materials:
        merged_mesh.polygons.foreach_set("material_index", all_p_mat.astype(np.int32, copy=False))

    merged_mesh.update(calc_edges=True)

    merged_uv_names: list[str] = []
    for uv_name in uv_names:
        dst_uv = merged_mesh.uv_layers.new(name=uv_name)
        if dst_uv is None:
            warnings.append(
                f"Reached Blender's 8-UV-layer cap while merging; skipped extra UV layer '{uv_name}'."
            )
            continue
        all_uv = np.concatenate(uv_chunks[uv_name], axis=0)
        dst_uv.data.foreach_set("uv", all_uv.ravel())
        merged_uv_names.append(uv_name)

    if cfg.preserve_sharp_seams and edge_pairs_chunks and len(merged_mesh.edges) > 0:
        total_v = int(all_v.shape[0])
        stride = max(1, total_v + 1)
        src_ev = np.concatenate(edge_pairs_chunks, axis=0)
        src_es = np.concatenate(edge_sharp_chunks, axis=0)
        src_em = np.concatenate(edge_seam_chunks, axis=0)
        src_keys = _edge_keys(src_ev[:, 0], src_ev[:, 1], stride)
        src_order = np.argsort(src_keys)
        s_keys = src_keys[src_order]

        m_e_n = len(merged_mesh.edges)
        m_ev = np.empty(m_e_n * 2, dtype=np.int32)
        merged_mesh.edges.foreach_get("vertices", m_ev)
        m_ev = m_ev.reshape((-1, 2))
        q_keys = _edge_keys(m_ev[:, 0], m_ev[:, 1], stride)
        pos = np.searchsorted(s_keys, q_keys)
        pos_c = np.minimum(pos, s_keys.size - 1)
        valid = s_keys[pos_c] == q_keys
        src_idx = src_order[pos_c]

        merged_mesh.edges.foreach_set("use_edge_sharp", np.where(valid, src_es[src_idx], False))
        merged_mesh.edges.foreach_set("use_seam", np.where(valid, src_em[src_idx], False))

    merged_mesh.update()

    merged_obj = bpy.data.objects.new(resolved_target, merged_mesh)
    merged_obj.matrix_world = target_matrix
    source = _find_split_source(parts)
    if source is not None and abs(source.matrix_world.determinant()) > 1e-12:
        merged_obj = _rebuild_from_source(merged_obj, source, warnings)
    elif source is None and any(part.get(SPLIT_SOURCE_PROP_KEY) for part in parts):
        warnings.append("The original model is gone, so bones, shape keys, and vertex groups were not restored.")
    if inferred_base:
        merged_obj["poly_gone_merged_from"] = inferred_base

    if cfg.link_to_scene:
        context.scene.collection.objects.link(merged_obj)
        view_layer = getattr(context, "view_layer", None)
        if view_layer is not None:
            view_layer.objects.active = merged_obj

    if cfg.delete_source_parts:
        for part in parts:
            pdata = part.data
            bpy.data.objects.remove(part, do_unlink=True)
            if pdata is not None and pdata.users == 0:
                bpy.data.meshes.remove(pdata)
        if isinstance(collection_or_objects, bpy.types.Collection):
            _cleanup_empty_collection_tree(collection_or_objects)
    elif cfg.hide_source_parts:
        for part in parts:
            part.hide_viewport = True
            part.hide_render = True

    return MergeReport(
        merged_object_name=merged_obj.name,
        source_part_count=len(parts),
        total_tris=total_tris,
        total_faces=int(all_p_total.shape[0]),
        material_count=len(merged_materials),
        uv_layer_names=merged_uv_names,
        skipped_objects=skipped,
        warnings=warnings,
    )


def _cleanup_empty_collection_tree(root: bpy.types.Collection) -> None:
    """Remove empty descendant collections and ``root`` if completely empty."""
    for sub in reversed(_collect_descendant_collections(root)):
        if len(sub.objects) == 0 and len(sub.children) == 0:
            bpy.data.collections.remove(sub)
    if len(root.objects) == 0 and len(root.children) == 0:
        for scene in bpy.data.scenes:
            if root.name in scene.collection.children:
                scene.collection.children.unlink(root)
        for parent_col in list(bpy.data.collections):
            if root.name in parent_col.children:
                parent_col.children.unlink(root)
        bpy.data.collections.remove(root)

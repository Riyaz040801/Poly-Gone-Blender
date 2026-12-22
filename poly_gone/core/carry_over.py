"""Carry bone weights, shape keys, colours, and seams from the original mesh to its replacement.

Solvers build new vertices, so this data is sampled from the original surface once, just before
the new mesh is written. ``plan_carry_over`` reads everything and measures the outcome without
touching the object; ``write_mesh_with_carry_over`` then replaces the mesh.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from ._mesh_utils import ensure_single_user_mesh, temporary_object_mode

# Average change in bone influence, over the original points, above which a rig would pose differently.
MAX_WEIGHT_CHANGE_PCT = 10.0
_MIN_WEIGHT = 1e-4
_CHECK_SAMPLES = 4000
_SEAM_KEPT_RATIO = 0.7
_UV_BREAK = 0.02


@dataclass(slots=True)
class _Surface:
    """Triangles that can be sampled at the closest point facing the same way."""

    points: np.ndarray
    tris: np.ndarray
    normals: np.ndarray
    bvh: BVHTree
    size: float

    @classmethod
    def build(cls, points: np.ndarray, tris: np.ndarray) -> _Surface:
        a, b, c = (points[tris[:, i]] for i in range(3))
        normals = np.cross(b - a, c - a)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        size = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        bvh = BVHTree.FromPolygons(points.tolist(), tris.tolist(), all_triangles=True)
        return cls(points, tris, normals, bvh, size)

    def locate(
        self,
        points: Any,
        normals: Any,
        exact: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return triangle index, barycentric weights, and distance for each query point.

        A closed mouth or a thin wall has two surfaces in the same place, so a hit that faces
        away is replaced by the closest nearby one that faces the same way. ``points`` may be
        nudged off the ``exact`` positions to choose the right surface where two of them meet.
        """
        n = len(points)
        tri_idx = np.zeros(n, dtype=np.int64)
        hits = np.zeros((n, 3), dtype=np.float64)
        dists = np.full(n, np.inf)
        reach = self.size * 0.01
        for i, (co, normal) in enumerate(zip(points, normals)):
            loc, _, idx, dist = self.bvh.find_nearest(co)
            if idx is None:
                continue
            if np.dot(self.normals[idx], normal) < 0.0:
                best = None
                for near in self.bvh.find_nearest_range(co, max(reach, dist * 2.0)):
                    if (best is None or near[3] < best[3]) and np.dot(self.normals[near[2]], normal) > 0.25:
                        best = near
                if best is not None:
                    loc, _, idx, dist = best
            tri_idx[i], hits[i], dists[i] = idx, loc, dist

        if exact is not None:
            hits = np.asarray(exact, dtype=np.float64)
        a, b, c = (self.points[self.tris[tri_idx, k]] for k in range(3))
        v0, v1, v2 = b - a, c - a, hits - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        denom = d00 * d11 - d01 * d01
        flat = np.abs(denom) < 1e-30
        denom[flat] = 1.0
        v = np.where(flat, 0.0, (d11 * d20 - d01 * d21) / denom)
        w = np.where(flat, 0.0, (d00 * d21 - d01 * d20) / denom)
        # Outside its triangle a nudged point is clamped to the nearest edge below.
        bary = np.clip(np.stack((1.0 - v - w, v, w), axis=1), 0.0, 1.0)
        return tri_idx, bary / bary.sum(axis=1, keepdims=True), dists


@dataclass(slots=True)
class CarryOverPlan:
    """Values ready to write onto the new mesh, plus how well they match the original."""

    weights: list[dict[int, float]] | None = None
    key_offsets: list[np.ndarray] = field(default_factory=list)
    colors: list[tuple[str, str, str, np.ndarray]] = field(default_factory=list)
    active_color: str = ""
    render_color: str = ""
    seam_edges: list[int] | None = None
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _read(collection: Any, prop: str, count: int, width: int, dtype: Any = np.float32) -> np.ndarray:
    out = np.empty(count * width, dtype=dtype)
    collection.foreach_get(prop, out)
    return out.reshape(-1, width) if width > 1 else out


def is_rigged(obj: bpy.types.Object) -> bool:
    """Return True when bones move ``obj``, so its vertex groups are bone weights."""
    if any(mod.type == "ARMATURE" for mod in obj.modifiers):
        return True
    return obj.parent is not None and obj.parent.type == "ARMATURE" and obj.parent_type == "ARMATURE"


def _mix(values: np.ndarray, corners: np.ndarray, bary: np.ndarray) -> np.ndarray:
    return (values[corners] * bary[:, :, None]).sum(axis=1)


def _mix_weights(
    source: list[dict[int, float]],
    corners: np.ndarray,
    bary: np.ndarray,
    max_groups: int,
) -> list[dict[int, float]]:
    """Blend sparse weights, keeping no more groups per vertex than the original used."""
    out: list[dict[int, float]] = []
    for verts, shares in zip(corners.tolist(), bary.tolist()):
        mixed: dict[int, float] = {}
        for vert, share in zip(verts, shares):
            if share > 0.0:
                for group, weight in source[vert].items():
                    mixed[group] = mixed.get(group, 0.0) + weight * share
        if len(mixed) > max_groups:
            total = sum(mixed.values())
            mixed = dict(sorted(mixed.items(), key=lambda kv: -kv[1])[:max_groups])
            scale = total / max(sum(mixed.values()), 1e-12)
            mixed = {group: min(1.0, weight * scale) for group, weight in mixed.items()}
        out.append({group: weight for group, weight in mixed.items() if weight >= _MIN_WEIGHT})
    return out


def _face_charts(mesh: bpy.types.Mesh, seams: np.ndarray) -> np.ndarray:
    """Label polygons that can be reached from each other without crossing a seam."""
    n_loops, n_polys = len(mesh.loops), len(mesh.polygons)
    loop_edge = _read(mesh.loops, "edge_index", n_loops, 1, np.int32)
    loop_poly = np.repeat(np.arange(n_polys), _read(mesh.polygons, "loop_total", n_polys, 1, np.int32))
    keep = ~seams[loop_edge]
    order = np.argsort(loop_edge[keep], kind="stable")
    edges, polys = loop_edge[keep][order], loop_poly[keep][order]
    same = edges[1:] == edges[:-1]

    parent = list(range(n_polys))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(polys[:-1][same].tolist(), polys[1:][same].tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    return np.array([find(i) for i in range(n_polys)])


def _plan_seams(
    mesh: bpy.types.Mesh,
    bm: bmesh.types.BMesh,
    surface: _Surface,
    tri_poly: np.ndarray,
    plan: CarryOverPlan,
) -> None:
    """Mark new edges as seams wherever the original seams separated the surface."""
    n_edges = len(mesh.edges)
    seams = _read(mesh.edges, "use_seam", n_edges, 1, bool)
    if not seams.any():
        return
    ends = surface.points[_read(mesh.edges, "vertices", n_edges, 2, np.int32)[seams]]
    old_length = float(np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).sum())
    if sum(e.calc_length() for e in bm.edges if e.seam) >= old_length * _SEAM_KEPT_RATIO:
        return  # This solver kept them already.

    charts = _face_charts(mesh, seams)
    tri_idx, _, _ = surface.locate([f.calc_center_median() for f in bm.faces], [f.normal for f in bm.faces])
    new_chart = charts[tri_poly[tri_idx]].tolist()

    middles = ends.mean(axis=1)
    tree = KDTree(len(middles))
    for i, co in enumerate(middles.tolist()):
        tree.insert(co, i)
    tree.balance()
    half_step = float(np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).max()) * 0.5
    uv_layer = bm.loops.layers.uv.active

    def uv_breaks(edge: bmesh.types.BMEdge) -> bool:
        a, b = edge.link_loops
        pairs = ((a, b.link_loop_next), (a.link_loop_next, b)) if a.vert != b.vert else ((a, b), (a.link_loop_next, b.link_loop_next))
        return any((p[uv_layer].uv - q[uv_layer].uv).length > _UV_BREAK for p, q in pairs)

    found: list[int] = []
    new_length = 0.0
    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        a, b = edge.link_faces
        is_seam = new_chart[a.index] != new_chart[b.index]
        if not is_seam and uv_layer is not None and uv_breaks(edge):
            # A seam that does not close a loop leaves one chart, but the UVs still split there.
            middle = (edge.verts[0].co + edge.verts[1].co) * 0.5
            is_seam = tree.find(middle)[2] <= edge.calc_length() + half_step
        if is_seam:
            found.append(edge.index)
            new_length += edge.calc_length()
    plan.seam_edges = found
    if new_length < old_length * 0.5:
        plan.warnings.append("Some UV seams were lost. Check them before unwrapping again.")


def _check_against_original(
    obj: bpy.types.Object,
    bm: bmesh.types.BMesh,
    new_points: np.ndarray,
    surface: _Surface,
    source_weights: list[dict[int, float]] | None,
    source_offsets: list[np.ndarray],
    normals: np.ndarray,
    max_error_pct: float,
    plan: CarryOverPlan,
) -> None:
    """Look back from the original points and compare what the new mesh now holds there."""
    new_tris = np.array([[loop.vert.index for loop in tri] for tri in bm.calc_loop_triangles()], dtype=np.int64)
    new_surface = _Surface.build(new_points, new_tris)
    used = np.unique(surface.tris)
    step = max(1, len(used) // _CHECK_SAMPLES)
    picked = used[::step]
    tri_idx, bary, dists = new_surface.locate(surface.points[picked].tolist(), normals[picked])
    # Hidden or loose parts removed on purpose have no counterpart to compare with.
    near = dists <= surface.size * max_error_pct / 100.0
    picked, corners, bary = picked[near], new_tris[tri_idx[near]], bary[near]
    if len(picked) == 0:
        return

    if source_weights is not None and plan.weights is not None:
        now = _mix_weights(plan.weights, corners, bary, max_groups=1 << 30)
        change = 0.0
        for vert, new in zip(picked.tolist(), now):
            old = source_weights[vert]
            change += max((abs(old.get(g, 0.0) - new.get(g, 0.0)) for g in old.keys() | new.keys()), default=0.0)
        change_pct = 100.0 * change / len(picked)
        if change_pct > MAX_WEIGHT_CHANGE_PCT:
            if is_rigged(obj):
                plan.reasons.append(f"Bone weights would change {change_pct:.0f}% (max {MAX_WEIGHT_CHANGE_PCT:g}%)")
            else:
                plan.warnings.append(f"Vertex groups changed by {change_pct:.0f}% on average. Check them.")

        before = {g for w in source_weights for g, v in w.items() if v > 0.01}
        after = {g for w in plan.weights for g, v in w.items() if v > 0.01}
        names = [obj.vertex_groups[g].name for g in sorted(before - after) if g < len(obj.vertex_groups)]
        if names:
            plan.warnings.append(f"These vertex groups are now empty: {', '.join(names[:5])}")

    worst = 0.0
    for old, new in zip(source_offsets, plan.key_offsets):
        gap = np.linalg.norm(_mix(new, corners, bary) - old[picked], axis=1) / surface.size * 100.0
        if gap.max() <= max_error_pct:
            continue
        # Sliding along the surface is harmless, so measure the posed shapes before refusing.
        posed = _Surface.build(new_points + new, new_tris)
        for co in (surface.points[picked] + old[picked])[gap > max_error_pct].tolist():
            worst = max(worst, posed.bvh.find_nearest(co)[3] / surface.size * 100.0)
    if worst > max_error_pct:
        plan.reasons.append(f"Shape keys would change {worst:.1f}% (max {max_error_pct:g}%)")


def has_carry_over_data(obj: bpy.types.Object) -> bool:
    """Return True when ``obj`` holds data that new vertices would not have."""
    mesh = obj.data
    return bool(
        len(obj.vertex_groups)
        or mesh.shape_keys is not None
        or len(mesh.color_attributes)
        or _read(mesh.edges, "use_seam", len(mesh.edges), 1, bool).any()
    )


def plan_carry_over(
    obj: bpy.types.Object,
    bm: bmesh.types.BMesh,
    max_error_pct: float,
) -> CarryOverPlan | None:
    """Sample the original mesh of ``obj`` for every vertex of ``bm``; change nothing yet."""
    mesh = obj.data
    if not bm.faces or not len(mesh.polygons) or not has_carry_over_data(obj):
        return None

    plan = CarryOverPlan()
    n_verts = len(mesh.vertices)
    mesh.calc_loop_triangles()
    n_tris = len(mesh.loop_triangles)
    tris = _read(mesh.loop_triangles, "vertices", n_tris, 3, np.int32)
    tri_loops = _read(mesh.loop_triangles, "loops", n_tris, 3, np.int32)
    tri_poly = _read(mesh.loop_triangles, "polygon_index", n_tris, 1, np.int32)
    points = _read(mesh.vertices, "co", n_verts, 3).astype(np.float64)
    finite = np.isfinite(points).all(axis=1)
    points[~finite] = points[finite][0] if finite.any() else 0.0
    usable = finite[tris].all(axis=1)
    if not usable.any():
        return None
    tris, tri_loops, tri_poly = tris[usable], tri_loops[usable], tri_poly[usable]
    surface = _Surface.build(points, tris)

    bm.normal_update()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    new_points = np.array([v.co[:] for v in bm.verts], dtype=np.float64)

    keys = mesh.shape_keys.key_blocks if mesh.shape_keys is not None else ()
    colors = list(mesh.color_attributes)
    needs_points = bool(len(obj.vertex_groups) or len(keys) or any(c.domain == "POINT" for c in colors))
    corners = bary = None
    if needs_points:
        nudged = []
        for vert in bm.verts:
            faces = vert.link_faces
            if faces:
                inward = sum((f.calc_center_median() for f in faces), Vector()) / len(faces)
                nudged.append(vert.co.lerp(inward, 0.02))
            else:
                nudged.append(vert.co)
        tri_idx, bary, _ = surface.locate(nudged, [v.normal for v in bm.verts], new_points)
        corners = tris[tri_idx]

    source_weights: list[dict[int, float]] | None = None
    if len(obj.vertex_groups):
        source_weights = [{g.group: g.weight for g in v.groups} for v in mesh.vertices]
        max_groups = max((len(w) for w in source_weights), default=0)
        plan.weights = _mix_weights(source_weights, corners, bary, max(1, max_groups))

    source_offsets: list[np.ndarray] = []
    if len(keys):
        basis = _read(keys[0].data, "co", n_verts, 3).astype(np.float64)
        for key in keys:
            offset = _read(key.data, "co", n_verts, 3).astype(np.float64) - basis
            source_offsets.append(offset)
            plan.key_offsets.append(_mix(offset, corners, bary))

    if source_weights is not None or source_offsets:
        normals = _read(mesh.vertices, "normal", n_verts, 3)
        _check_against_original(
            obj, bm, new_points, surface, source_weights, source_offsets, normals, max_error_pct, plan
        )

    corner_map = None
    for attr in colors:
        values = _read(attr.data, "color", len(attr.data), 4)
        if attr.domain == "POINT":
            mixed = _mix(values, corners, bary)
        elif attr.domain == "CORNER":
            if corner_map is None:
                near_corner, facing, corner_at = [], [], []
                for face in bm.faces:
                    center = face.calc_center_median()
                    for loop in face.loops:
                        near_corner.append(loop.vert.co.lerp(center, 0.02))
                        facing.append(face.normal)
                        corner_at.append(loop.vert.co[:])
                idx, corner_bary, _ = surface.locate(near_corner, facing, np.array(corner_at))
                corner_map = (tri_loops[idx], corner_bary)
            mixed = _mix(values, *corner_map)
        else:
            continue
        plan.colors.append((attr.name, attr.data_type, attr.domain, mixed.astype(np.float32)))
    if colors:
        plan.active_color = mesh.attributes.active_color_name or ""
        plan.render_color = mesh.attributes.default_color_name or ""

    _plan_seams(mesh, bm, surface, tri_poly, plan)
    return plan


def write_mesh_with_carry_over(
    obj: bpy.types.Object,
    bm: bmesh.types.BMesh,
    plan: CarryOverPlan | None,
) -> None:
    """Replace the mesh of ``obj`` with ``bm`` and fill in the values from ``plan``.

    The mesh datablock itself stays, so shape key names, sliders, and drivers are untouched.
    """
    with temporary_object_mode(obj):
        ensure_single_user_mesh(obj)
        mesh = obj.data
        if plan is not None:
            if plan.weights is not None:
                layer = bm.verts.layers.deform.verify()
                for vert, weights in zip(bm.verts, plan.weights):
                    slot = vert[layer]
                    slot.clear()
                    for group, weight in weights.items():
                        slot[group] = weight
            if plan.seam_edges is not None:
                marked = set(plan.seam_edges)
                for i, edge in enumerate(bm.edges):
                    edge.seam = i in marked
            if plan.key_offsets:
                # Leftover layers from a solver would overwrite the values set below.
                while len(bm.verts.layers.shape):
                    bm.verts.layers.shape.remove(bm.verts.layers.shape[0])

        bm.to_mesh(mesh)
        if plan is not None:
            if plan.key_offsets:
                base = _read(mesh.vertices, "co", len(mesh.vertices), 3)
                for key, offset in zip(mesh.shape_keys.key_blocks, plan.key_offsets):
                    key.data.foreach_set("co", (base + offset).astype(np.float32).ravel())
            for name, data_type, domain, values in plan.colors:
                attr = mesh.color_attributes.get(name)
                if attr is not None and (attr.data_type != data_type or attr.domain != domain):
                    mesh.color_attributes.remove(attr)
                    attr = None
                if attr is None:
                    attr = mesh.color_attributes.new(name=name, type=data_type, domain=domain)
                attr.data.foreach_set("color", values.ravel())
            if plan.active_color:
                mesh.attributes.active_color_name = plan.active_color
            if plan.render_color:
                mesh.attributes.default_color_name = plan.render_color
        mesh.update()


def replace_mesh_data(obj: bpy.types.Object, new_mesh: bpy.types.Mesh) -> None:
    """Copy a finished mesh, with everything it carries, into the mesh of ``obj``.

    Keeps the datablock of ``obj``, so its materials, shape key sliders, and drivers stay.
    """
    with temporary_object_mode(obj):
        ensure_single_user_mesh(obj)
        mesh = obj.data
        bm = bmesh.new()
        try:
            bm.from_mesh(new_mesh)
            while len(bm.verts.layers.shape):
                bm.verts.layers.shape.remove(bm.verts.layers.shape[0])
            bm.to_mesh(mesh)
        finally:
            bm.free()
        if mesh.shape_keys is not None and new_mesh.shape_keys is not None:
            for key, source in zip(mesh.shape_keys.key_blocks, new_mesh.shape_keys.key_blocks):
                key.data.foreach_set("co", _read(source.data, "co", len(source.data), 3).ravel())
        if len(new_mesh.color_attributes):
            mesh.attributes.active_color_name = new_mesh.attributes.active_color_name
            mesh.attributes.default_color_name = new_mesh.attributes.default_color_name
        mesh.update()


__all__ = [
    "CarryOverPlan",
    "MAX_WEIGHT_CHANGE_PCT",
    "has_carry_over_data",
    "is_rigged",
    "plan_carry_over",
    "replace_mesh_data",
    "write_mesh_with_carry_over",
]

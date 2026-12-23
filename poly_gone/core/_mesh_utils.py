"""Shared BMesh geometry helpers for Poly Gone core modules."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import math
from typing import Callable, Iterator, TypeVar

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


T = TypeVar("T")


def _build_fibonacci_sphere_dirs(n: int = 64) -> tuple[Vector, ...]:
    """Generate ``n`` near-uniform unit directions on the unit sphere."""
    dirs: list[Vector] = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (2.0 * (i + 0.5) / n)
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * i
        dirs.append(Vector((math.cos(theta) * r, math.sin(theta) * r, y)).normalized())
    return tuple(dirs)


# 64 uniform spherical directions + 6 cardinal axes for reliable concave visibility probing.
SAMPLE_DIRS: tuple[Vector, ...] = (
    Vector((1.0, 0.0, 0.0)),
    Vector((-1.0, 0.0, 0.0)),
    Vector((0.0, 1.0, 0.0)),
    Vector((0.0, -1.0, 0.0)),
    Vector((0.0, 0.0, 1.0)),
    Vector((0.0, 0.0, -1.0)),
) + _build_fibonacci_sphere_dirs(64)


def bmesh_bbox_bounds(bm: bmesh.types.BMesh) -> tuple[Vector, Vector, float]:
    """Return ``(min_co, max_co, diagonal_length)`` for ``bm``."""
    if not bm.verts:
        zero = Vector((0.0, 0.0, 0.0))
        return (zero, zero, 0.0)
    coords = [v.co for v in bm.verts]
    min_co = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    max_co = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    return (min_co, max_co, (max_co - min_co).length)


def bmesh_bbox_diag(bm: bmesh.types.BMesh) -> float:
    """Return the Euclidean bounding-box diagonal length of ``bm``."""
    return bmesh_bbox_bounds(bm)[2]


@contextmanager
def recentered_bmesh(bm: bmesh.types.BMesh) -> Iterator[tuple[Vector, float]]:
    """Temporarily shift/scale ``bm`` into a unit box at the origin to prevent float32 loss."""
    min_co, max_co, diag = bmesh_bbox_bounds(bm)
    if not bm.verts or not math.isfinite(diag) or diag <= 1e-24:
        yield (Vector((0.0, 0.0, 0.0)), 1.0)
        return

    raw_center = (min_co + max_co) * 0.5
    needs_shift = math.isfinite(raw_center.length) and raw_center.length > max(10.0, diag * 10.0)
    needs_scale = diag < 1e-4 or diag > 1e4

    if not needs_shift and not needs_scale:
        yield (Vector((0.0, 0.0, 0.0)), 1.0)
        return

    shift = raw_center if needs_shift else Vector((0.0, 0.0, 0.0))
    scale = (1.0 / diag) if needs_scale else 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        needs_scale = False
        scale = 1.0

    for v in bm.verts:
        if needs_shift:
            v.co -= shift
        if needs_scale:
            v.co *= scale
    bm.normal_update()
    try:
        yield (shift, scale)
    finally:
        inv_scale = (1.0 / scale) if needs_scale else 1.0
        for v in bm.verts:
            if needs_scale:
                v.co *= inv_scale
            if needs_shift:
                v.co += shift
        bm.normal_update()


def face_area_epsilon(diag: float) -> float:
    """Return a scale-relative minimum non-degenerate face area threshold."""
    return max(1e-28, (diag * diag) * 1e-12)


def weld_distance_epsilon(diag: float) -> float:
    """Return a scale-relative vertex welding tolerance."""
    return max(1e-15, diag * 1e-5)


def collect_face_islands(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMFace]]:
    """Group ``bm.faces`` into connected components over shared edges."""
    if not bm.faces:
        return []
    for i, face in enumerate(bm.faces):
        face.index = i
    visited: set[int] = set()
    islands: list[list[bmesh.types.BMFace]] = []
    for start in bm.faces:
        if start.index in visited:
            continue
        comp: list[bmesh.types.BMFace] = []
        queue = deque([start])
        visited.add(start.index)
        while queue:
            face = queue.popleft()
            comp.append(face)
            for edge in face.edges:
                for linked in edge.link_faces:
                    if linked.index not in visited:
                        visited.add(linked.index)
                        queue.append(linked)
        islands.append(comp)
    return islands


def count_non_manifold_edges(bm: bmesh.types.BMesh) -> int:
    """Count wire edges, >2-face fin edges, and non-contiguous (flipped-winding) 2-face edges."""
    return sum(
        1
        for e in bm.edges
        if len(e.link_faces) == 0
        or len(e.link_faces) > 2
        or (len(e.link_faces) == 2 and not e.is_contiguous)
    )


def count_bmesh_tris(bm: bmesh.types.BMesh) -> int:
    """Return total triangulated triangle count for ``bm``."""
    return sum(max(1, len(f.verts) - 2) for f in bm.faces)


def transfer_material_indices(src_bm: bmesh.types.BMesh, dst_bm: bmesh.types.BMesh) -> None:
    """Copy nearest-face ``material_index`` from ``src_bm`` to ``dst_bm`` when multi-material."""
    if not src_bm.faces or not dst_bm.faces:
        return
    if not any(f.material_index != 0 for f in src_bm.faces):
        return
    src_bm.verts.ensure_lookup_table()
    src_bm.faces.ensure_lookup_table()
    diag = bmesh_bbox_diag(src_bm)
    bvh = BVHTree.FromBMesh(src_bm, epsilon=max(1e-9, diag * 1e-6))
    for face in dst_bm.faces:
        _, _, hit_idx, _ = bvh.find_nearest(face.calc_center_median())
        if hit_idx is not None and 0 <= hit_idx < len(src_bm.faces):
            face.material_index = src_bm.faces[hit_idx].material_index


def compute_face_visibility(
    bm: bmesh.types.BMesh,
    diag: float,
    max_sampled_faces: int | None = None,
    min_hemisphere_dot: float = 0.02,
) -> tuple[list[bool], int, int]:
    """Raycast outward hemisphere probes via BVHTree to identify externally visible faces.

    Returns ``(face_visible_flags, sampled_count, occluded_count)``.
    """
    face_count = len(bm.faces)
    if face_count == 0 or diag <= 1e-12:
        return ([True] * face_count, 0, 0)

    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    for i, face in enumerate(bm.faces):
        face.index = i

    bvh = BVHTree.FromBMesh(bm, epsilon=max(1e-9, diag * 1e-6))
    area_eps = face_area_epsilon(diag)
    ray_offset = diag * 1e-4
    max_dist = diag * 2.5

    step = 1 if max_sampled_faces is None else max(1, face_count // max_sampled_faces)
    face_visible = [False] * face_count
    sampled = 0
    occluded = 0

    for idx in range(0, face_count, step):
        face = bm.faces[idx]
        normal = face.normal
        if face.calc_area() <= area_eps or normal.length <= 1e-8:
            continue
        sampled += 1
        center = face.calc_center_median()
        probe_dirs = (normal,) + tuple(
            d for d in SAMPLE_DIRS if d.dot(normal) > min_hemisphere_dot
        )
        visible = False
        for direction in probe_dirs:
            origin = center + normal * ray_offset
            hit_loc, _, hit_idx, _ = bvh.ray_cast(origin, direction, max_dist)
            if hit_loc is None or hit_idx == face.index:
                visible = True
                break
        face_visible[idx] = visible
        if not visible:
            occluded += 1

    return (face_visible, sampled, occluded)


@contextmanager
def temporary_object_mode(obj: bpy.types.Object) -> Iterator[None]:
    """Ensure ``obj`` is in OBJECT mode during mutation, restoring EDIT mode if needed."""
    was_edit = obj.mode == "EDIT"
    if was_edit:
        if bpy.context.view_layer.objects.active != obj:
            bpy.context.view_layer.objects.active = obj
        if not bpy.ops.object.mode_set.poll():
            raise RuntimeError(f"Cannot exit EDIT mode on {obj.name!r} in current context")
        bpy.ops.object.mode_set(mode="OBJECT")
    try:
        yield
    finally:
        if was_edit and bpy.ops.object.mode_set.poll():
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode="EDIT")


def ensure_single_user_mesh(obj: bpy.types.Object) -> bool:
    """Make ``obj.data`` single-user before mutation so linked sibling objects aren't altered."""
    if obj.type != "MESH" or obj.data is None:
        return False
    if obj.data.users > 1:
        obj.data = obj.data.copy()
        return True
    return False


def apply_bmesh_to_object(
    obj: bpy.types.Object,
    fn: Callable[[bmesh.types.BMesh], T],
) -> T:
    """Run ``fn(bm)`` on ``obj.data`` safely (handling EDIT mode and shared meshes)."""
    if obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {obj.type!r}")
    with temporary_object_mode(obj):
        ensure_single_user_mesh(obj)
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            with recentered_bmesh(bm):
                result = fn(bm)
            bm.to_mesh(obj.data)
            obj.data.update()
            return result
        finally:
            bm.free()


_MIN_FLAT_REGION_RATIO = 0.01


def island_flat_area_ratio(
    island_faces: list[bmesh.types.BMFace],
    angle_tol_rad: float = math.radians(2.0),
) -> float:
    """Return the share of the island's area that lies on real flat surfaces.

    Faces are grown into regions that stay within ``angle_tol_rad`` of the region's first face.
    A region counts as flat when it covers a visible share of the island, so many small faces
    around holes and bevels cannot outvote a few large flat sides.
    """
    total = sum(f.calc_area() for f in island_faces)
    if len(island_faces) <= 1 or total <= 0.0:
        return 1.0
    waiting = set(island_faces)
    flat = 0.0
    for seed in sorted(island_faces, key=lambda f: f.calc_area(), reverse=True):
        if seed not in waiting:
            continue
        waiting.discard(seed)
        normal = seed.normal
        area = 0.0
        stack = [seed]
        while stack:
            face = stack.pop()
            area += face.calc_area()
            for edge in face.edges:
                for other in edge.link_faces:
                    if other in waiting and other.normal.angle(normal, math.pi) <= angle_tol_rad:
                        waiting.discard(other)
                        stack.append(other)
        if area >= total * _MIN_FLAT_REGION_RATIO:
            flat += area
    return flat / total

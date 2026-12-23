"""Shared acceptance check that every solver result must pass before it replaces a mesh."""

from __future__ import annotations

import math
from dataclasses import dataclass

import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ._mesh_utils import (
    bmesh_bbox_diag,
    collect_face_islands,
    count_bmesh_tris,
    count_non_manifold_edges,
)
from .budget import DeviationMetrics, compute_deviation_metrics

DEFAULT_MAX_ERROR_PCT = 2.5

# Parts and openings smaller than these shares of the model size are treated as debris.
_MIN_PART_SIZE_RATIO = 0.01
_MIN_OPENING_SIZE_RATIO = 0.025
# A part counts as lost when some of its surface is further from the result than this share of its own size.
_LOST_PART_GAP_RATIO = 0.25
_MAX_SAMPLES_PER_PART = 64
# Remeshers leave the odd folded quad in tight corners; more than this share is visible damage.
_MAX_FOLDED_RATIO = 0.005
# Thin walls: how many places to measure, and how much of the original thickness must remain.
_MAX_WALL_SAMPLES = 2000
_MIN_WALL_SAMPLES = 8
_MIN_WALL_KEPT_RATIO = 0.4
_MAX_BROKEN_WALL_RATIO = 0.08
# Thin places may move by this share of their own thickness, but always by this share of the part.
_MAX_THIN_MOVE_RATIO = 0.08
_MIN_THIN_MOVE_RATIO = 0.0035
_MAX_BENT_RATIO = 0.02
_MAX_BENT_PART_RATIO = 0.04
# Flat sides cover at least this share of a part. Surfaces may tilt by these angles, except for
# small shares of their area near edges.
_MIN_FLAT_SIDE_RATIO = 0.004
_FLAT_SIDE_COS = math.cos(math.radians(1.5))
_GENTLE_COS = math.cos(math.radians(30.0))
_RAGGED_COS = math.cos(math.radians(15.0))
_LUMPY_COS = math.cos(math.radians(30.0))
_MAX_RAGGED_RATIO = 0.015
_MAX_LUMPY_RATIO = 0.1
_MAX_ROUGHNESS_PARTS = 200
# Thin arms and round legs lose volume long before their surface moves far.
_MAX_VOLUME_CHANGE = 0.025
_MAX_TURNED_RATIO = 0.5
_MAX_WRONG_MATERIAL_RATIO = 0.04
_MAX_SURFACE_SAMPLES = 3000


@dataclass(frozen=True, slots=True)
class ResultVerdict:
    """Outcome of ``evaluate_result``; ``reasons`` are short, user-facing sentences."""

    ok: bool
    reasons: tuple[str, ...]
    deviation: DeviationMetrics


def _size_of(points: list[Vector]) -> float:
    if not points:
        return 0.0
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    return math.dist(lo, hi)


def _count_openings(bm: bmesh.types.BMesh, min_size: float) -> int:
    """Count connected boundary loops at least ``min_size`` across."""
    neighbours: dict[bmesh.types.BMVert, list[bmesh.types.BMVert]] = {}
    for edge in bm.edges:
        if len(edge.link_faces) == 1:
            a, b = edge.verts
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)

    seen: set[bmesh.types.BMVert] = set()
    count = 0
    for start in neighbours:
        if start in seen:
            continue
        seen.add(start)
        stack = [start]
        loop: list[Vector] = []
        while stack:
            vert = stack.pop()
            loop.append(vert.co)
            for other in neighbours[vert]:
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        if _size_of(loop) >= min_size:
            count += 1
    return count


def _count_lost_parts(
    ref_bm: bmesh.types.BMesh,
    out_bm: bmesh.types.BMesh,
    diag: float,
) -> int:
    """Count separate reference parts whose surface is no longer covered by the result."""
    islands = collect_face_islands(ref_bm)
    if len(islands) < 2:
        return 0  # The overall shape error already covers a single part.

    out_bvh = BVHTree.FromBMesh(out_bm, epsilon=max(1e-9, diag * 1e-6))
    lost = 0
    for island in islands:
        points = [v.co for v in {v for face in island for v in face.verts}]
        size = _size_of(points)
        if size < diag * _MIN_PART_SIZE_RATIO:
            continue
        max_gap = size * _LOST_PART_GAP_RATIO
        step = max(1, len(points) // _MAX_SAMPLES_PER_PART)
        for co in points[::step]:
            dist = out_bvh.find_nearest(co)[3]
            if dist is None or dist > max_gap:
                lost += 1
                break
    return lost


def _breaks_thin_walls(ref_bm: bmesh.types.BMesh, out_bm: bmesh.types.BMesh, max_wall: float) -> bool:
    """Return True when walls thinner than ``max_wall`` collapse, turn inside out, or open up.

    The overall shape error cannot see this, because both sides of such a wall are closer
    together than the error it allows.
    """
    ref_bm.faces.ensure_lookup_table()
    ref_bm.faces.index_update()
    part_of = {f.index: i for i, island in enumerate(collect_face_islands(ref_bm)) for f in island}
    ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=0.0)
    out_bvh = BVHTree.FromBMesh(out_bm, epsilon=0.0)
    nudge = max_wall * 1e-4
    faces = ref_bm.faces[:]
    thin = broken = 0
    for face in faces[:: max(1, len(faces) // _MAX_WALL_SAMPLES)]:
        normal, start = face.normal, face.calc_center_median()
        if normal.length_squared < 0.5:
            continue
        _, back, back_idx, wall = ref_bvh.ray_cast(start - normal * nudge, -normal, max_wall)
        if back is None or back.dot(normal) > -0.7 or wall < max_wall * 0.1:
            continue
        if part_of.get(back_idx) != part_of.get(face.index):
            continue  # Two parts that touch, not a wall.
        # Look through the result from just outside: in through one side, out through the other.
        origin = start + normal * max_wall * 0.5
        if ref_bvh.ray_cast(origin, -normal, max_wall)[2] != face.index:
            continue  # Something else is in front, so this view says nothing about the wall.
        thin += 1
        entry, front, _, _ = out_bvh.ray_cast(origin, -normal, max_wall * 2.0)
        if entry is None or front.dot(normal) <= 0.0:
            broken += 1
            continue
        _, back, _, new_wall = out_bvh.ray_cast(entry - normal * nudge, -normal, max_wall * 2.0)
        if back is None or back.dot(normal) >= 0.0 or new_wall < wall * _MIN_WALL_KEPT_RATIO:
            broken += 1
    return thin >= _MIN_WALL_SAMPLES and broken > thin * _MAX_BROKEN_WALL_RATIO


def _bends_thin_parts(ref_bm: bmesh.types.BMesh, out_bm: bmesh.types.BMesh, max_move: float) -> bool:
    """Return True when legs, plates, rings, or letters move too far for how thin they are.

    ``max_move`` is the distance allowed anywhere. It suits the whole model, but a chair leg
    may be hardly thicker than that.
    """
    ref_bm.faces.ensure_lookup_table()
    ref_bm.faces.index_update()
    faces = ref_bm.faces[:]
    part_of: dict[int, int] = {}
    floors: list[float] = []
    for part, island in enumerate(collect_face_islands(ref_bm)):
        part_of.update(dict.fromkeys((face.index for face in island), part))
        floors.append(_size_of([v.co for v in {v for face in island for v in face.verts}]) * _MIN_THIN_MOVE_RATIO)
    ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=0.0)
    out_bvh = BVHTree.FromBMesh(out_bm, epsilon=0.0)
    reach = max_move / _MAX_THIN_MOVE_RATIO
    allowed: dict[int, float] = {}

    def allowed_at(index: int) -> float:
        if index not in allowed:
            face = faces[index]
            start = face.calc_center_median() if len(face.verts) <= 4 else face.verts[0].co
            hit = ref_bvh.ray_cast(start - face.normal * reach * 1e-4, -face.normal, reach)
            thickness = reach if hit[0] is None or hit[1].dot(face.normal) > -0.5 else hit[3]
            allowed[index] = min(max_move, max(floors[part_of[index]], thickness * _MAX_THIN_MOVE_RATIO))
        return allowed[index]

    checked = [0] * len(floors)
    bent = [0] * len(floors)

    def check(index: int, dist: float | None) -> None:
        if allowed_at(index) < max_move:
            checked[part_of[index]] += 1
            bent[part_of[index]] += dist is None or dist > allowed_at(index)

    for face in faces[:: max(1, len(faces) // _MAX_SURFACE_SAMPLES)]:
        check(face.index, out_bvh.find_nearest(face.verts[0].co)[3])
    verts = out_bm.verts[:]
    for vert in verts[:: max(1, len(verts) // _MAX_SURFACE_SAMPLES)]:
        index, dist = ref_bvh.find_nearest(vert.co)[2:]
        if index is not None:
            check(index, dist)
    if sum(checked) >= _MIN_WALL_SAMPLES and sum(bent) > sum(checked) * _MAX_BENT_RATIO:
        return True
    return any(n >= _MIN_WALL_SAMPLES and b > n * _MAX_BENT_PART_RATIO for n, b in zip(checked, bent))


def _grow_flat_side(
    face: bmesh.types.BMFace, min_area: float
) -> tuple[bool, set[bmesh.types.BMFace], list[bmesh.types.BMFace]]:
    """Return whether the flat side around ``face`` reaches ``min_area``, its faces, and the faces
    that join it at a gentle angle."""
    area = 0.0
    seen = {face}
    stack = [face]
    gentle: list[bmesh.types.BMFace] = []
    while stack and area < min_area:
        current = stack.pop()
        area += current.calc_area()
        for edge in current.edges:
            for other in edge.link_faces:
                if other in seen:
                    continue
                dot = other.normal.dot(face.normal)
                if dot > _FLAT_SIDE_COS:
                    seen.add(other)
                    stack.append(other)
                elif dot > _GENTLE_COS:
                    gentle.append(other)
    return (area >= min_area, seen, gentle)


def _is_on_flat_side(face: bmesh.types.BMFace, min_area: float, known: dict[bmesh.types.BMFace, bool]) -> bool:
    """Return True when ``face`` belongs to a flat side, and not to one strip of a round surface."""
    if face not in known:
        is_large, side, gentle = _grow_flat_side(face, min_area)
        is_flat = is_large and not any(_grow_flat_side(other, min_area)[0] for other in gentle[:8])
        known.update(dict.fromkeys(side, is_flat))
    return known[face]


def _is_on_smooth_surface(face: bmesh.types.BMFace) -> bool:
    return all(
        other.normal.dot(face.normal) > _GENTLE_COS for edge in face.edges for other in edge.link_faces
    )


def _best_match(bvh: BVHTree, face: bmesh.types.BMFace, reach: float) -> float:
    """Return how well the surface at ``face`` still faces the same way: 1 is equal, -1 opposite.

    Where two parts touch, the closest surface may belong to the other part, so every surface
    within ``reach`` of the closest one counts.
    """
    center = face.calc_center_median()
    _, normal, _, dist = bvh.find_nearest(center)
    if normal is None:
        return -1.0
    tilt = normal.dot(face.normal)
    if tilt < _RAGGED_COS:
        near = bvh.find_nearest_range(center, dist + reach)
        tilt = max((hit[1].dot(face.normal) for hit in near), default=tilt)
    return tilt


def _find_rough_surface(ref_bm: bmesh.types.BMesh, out_bm: bmesh.types.BMesh, min_size: float) -> str:
    """Return why the surface of any part comes out ragged or lumpy, or an empty string."""
    out_bvh = BVHTree.FromBMesh(out_bm, epsilon=0.0)
    islands = [
        island
        for island in collect_face_islands(ref_bm)
        if _size_of([v.co for f in island for v in f.verts]) >= min_size
    ]
    islands.sort(key=len, reverse=True)
    islands = islands[:_MAX_ROUGHNESS_PARTS]
    known: dict[bmesh.types.BMFace, bool] = {}
    reach = min_size * 1e-3
    for island in islands:
        total = sum(f.calc_area() for f in island)
        samples = max(_MAX_SAMPLES_PER_PART * 2, 2 * _MAX_SURFACE_SAMPLES // len(islands))
        flat = ragged = smooth = lumpy = 0.0
        for face in island[:: max(1, len(island) // samples)]:
            if len(face.verts) > 4:
                continue
            tilt = _best_match(out_bvh, face, reach)
            area = face.calc_area()
            if _is_on_flat_side(face, total * _MIN_FLAT_SIDE_RATIO, known):
                flat += area
                ragged += area if tilt < _RAGGED_COS else 0.0
            elif _is_on_smooth_surface(face):
                smooth += area
                lumpy += area if tilt < _LUMPY_COS else 0.0
        if flat > 0.0 and ragged > flat * _MAX_RAGGED_RATIO:
            return "It would make flat sides ragged"
        if smooth > 0.0 and lumpy > smooth * _MAX_LUMPY_RATIO:
            return "It would make smooth surfaces lumpy"
    return ""


def _compare_surfaces(ref_bm: bmesh.types.BMesh, out_bm: bmesh.types.BMesh) -> tuple[float, float]:
    """Return the shares of the new surface that face the wrong way and have the wrong material."""
    ref_bm.faces.ensure_lookup_table()
    ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=0.0)
    faces = [f for f in out_bm.faces if len(f.verts) <= 4]
    total = turned = wrong = 0.0
    for face in faces[:: max(1, len(faces) // _MAX_SURFACE_SAMPLES)]:
        _, normal, index, _ = ref_bvh.find_nearest(face.calc_center_median())
        if index is None:
            continue
        area = face.calc_area()
        total += area
        turned += area if face.normal.dot(normal) < 0.0 else 0.0
        wrong += area if ref_bm.faces[index].material_index != face.material_index else 0.0
    return (turned / total, wrong / total) if total > 0.0 else (0.0, 0.0)


def match_face_sides(ref_bm: bmesh.types.BMesh, out_bm: bmesh.types.BMesh) -> None:
    """Turn parts around that a solver returned inside out."""
    ref_bvh: BVHTree | None = None
    turned: list[bmesh.types.BMFace] = []
    for island in collect_face_islands(out_bm):
        is_closed = not any(edge.is_boundary for face in island for edge in face.edges)
        if is_closed and sum(f.calc_center_median().dot(f.normal) * f.calc_area() for f in island) >= 0.0:
            continue
        if ref_bvh is None:
            ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=0.0)
        agree = 0.0
        for face in island[:: max(1, len(island) // _MAX_SAMPLES_PER_PART)]:
            normal = ref_bvh.find_nearest(face.calc_center_median())[1]
            if normal is not None:
                agree += normal.dot(face.normal) * face.calc_area()
        if agree < 0.0:
            turned.extend(island)
    if turned:
        bmesh.ops.reverse_faces(out_bm, faces=turned)
        out_bm.normal_update()


def _count_parts(bm: bmesh.types.BMesh, min_size: float) -> int:
    islands = collect_face_islands(bm)
    if len(islands) < 2:
        return len(islands)
    return sum(_size_of([v.co for f in island for v in f.verts]) >= min_size for island in islands)


def _is_folded_over(face: bmesh.types.BMFace) -> bool:
    """Return True when a quad's two triangles face opposite ways whichever diagonal splits it.

    Stricter than the ``folded_quad_count`` metric, which also flags harmless concave or
    straight-cornered quads on flat surfaces.
    """
    a, b, c, d = (v.co for v in face.verts)
    split_ac = (b - a).cross(c - a).dot((c - a).cross(d - a))
    split_bd = (c - b).cross(d - b).dot((d - b).cross(a - b))
    return split_ac < 0.0 and split_bd < 0.0


def _count_folded_quads(bm: bmesh.types.BMesh) -> int:
    return sum(1 for f in bm.faces if len(f.verts) == 4 and _is_folded_over(f))


def evaluate_result(
    ref_bm: bmesh.types.BMesh,
    out_bm: bmesh.types.BMesh,
    max_error_pct: float = DEFAULT_MAX_ERROR_PCT,
    target_tris: int = 0,
    check_finish: bool = True,
) -> ResultVerdict:
    """Compare a solver result with the mesh it was made from.

    Checks the shape, also of thin places, extra triangles, new broken edges, folded quads, lost,
    joined, or broken parts, openings, the side faces point to, and materials. A result may have
    more triangles than ``ref_bm`` only up to ``target_tris``. Turn ``check_finish`` off when the
    user asked for an exact number of faces, so a coarse result is what they want.
    """
    zero = DeviationMetrics(0.0, 0.0, 0.0)
    if not out_bm.faces:
        return ResultVerdict(False, ("Nothing would be left",), zero)
    if not all(math.isfinite(c) for v in out_bm.verts for c in v.co):
        return ResultVerdict(False, ("The result was broken",), zero)
    if not ref_bm.faces:
        return ResultVerdict(True, (), zero)

    reasons: list[str] = []
    limit = float(max_error_pct)
    diag = bmesh_bbox_diag(ref_bm)
    deviation = compute_deviation_metrics(ref_bm, out_bm)
    if not deviation.max_error_pct <= limit:  # also catches NaN
        reasons.append(f"Shape would change {deviation.max_error_pct:.1f}% (max {limit:g}%)")

    ref_tris, out_tris = count_bmesh_tris(ref_bm), count_bmesh_tris(out_bm)
    if out_tris > max(ref_tris, target_tris):
        reasons.append(f"It would add triangles ({ref_tris:,} to {out_tris:,})")

    new_broken = count_non_manifold_edges(out_bm) - count_non_manifold_edges(ref_bm)
    if new_broken > 0:
        reasons.append(f"It would add {new_broken} broken edges")

    folded = _count_folded_quads(out_bm)
    if folded > _count_folded_quads(ref_bm) and folded > len(out_bm.faces) * _MAX_FOLDED_RATIO:
        reasons.append(f"It would fold {folded} faces over")

    if diag > 1e-12:
        lost = _count_lost_parts(ref_bm, out_bm, diag)
        if lost:
            reasons.append(f"It would lose {lost} separate part{'s' if lost > 1 else ''}")
        min_part = diag * _MIN_PART_SIZE_RATIO
        parts, new_parts = _count_parts(ref_bm, min_part), _count_parts(out_bm, min_part)
        if new_parts > parts:
            reasons.append("It would break into pieces")
        elif new_parts < parts and not lost:
            reasons.append("It would join separate parts together")
        closed_model = not any(e.is_boundary for e in ref_bm.edges)
        if closed_model and not any(e.is_boundary for e in out_bm.edges):
            was_outward = ref_bm.calc_volume(signed=True) > 0.0
            if was_outward and out_bm.calc_volume(signed=True) < 0.0:
                reasons.append("It would turn the surface inside out")
            old_volume, new_volume = ref_bm.calc_volume(), out_bm.calc_volume()
            if check_finish and abs(new_volume - old_volume) > old_volume * _MAX_VOLUME_CHANGE:
                reasons.append(f"Its volume would change {100.0 * abs(new_volume / old_volume - 1.0):.0f}%")
        if check_finish and deviation.max_error_pct <= limit and _bends_thin_parts(ref_bm, out_bm, diag * limit / 100.0):
            reasons.append("It would bend thin parts")
        elif check_finish and not reasons:
            rough = _find_rough_surface(ref_bm, out_bm, min_part)
            if rough:
                reasons.append(rough)
        turned, wrong_material = _compare_surfaces(ref_bm, out_bm)
        if not closed_model and turned > _MAX_TURNED_RATIO:
            reasons.append("It would turn the surface inside out")
        if wrong_material > _MAX_WRONG_MATERIAL_RATIO:
            reasons.append("It would mix up the materials")
        if _breaks_thin_walls(ref_bm, out_bm, diag * limit / 100.0):
            reasons.append("It would break thin walls")
        min_opening = diag * _MIN_OPENING_SIZE_RATIO
        closed = _count_openings(ref_bm, min_opening) - _count_openings(out_bm, min_opening)
        if closed > 0:
            reasons.append(f"It would close {closed} opening{'s' if closed > 1 else ''}")
        elif closed_model and any(e.is_boundary for e in out_bm.edges):
            reasons.append("It would open gaps in a closed model")

    return ResultVerdict(not reasons, tuple(reasons), deviation)


__all__ = ["DEFAULT_MAX_ERROR_PCT", "ResultVerdict", "evaluate_result", "match_face_sides"]

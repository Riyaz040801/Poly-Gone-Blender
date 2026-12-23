"""Make a four-sided mesh lighter by removing whole edge loops, the way an artist would.

A strip of quads that runs through the mesh side by side is a chord. Closing every quad of one
chord removes one edge loop and leaves all other faces four-sided, so the flow around arms, rings,
holes, and bevels stays as it was. The cheapest chords go first: loops on flat or gently curved
surfaces disappear, while corners, creases, borders, and seams stay in place.

The idea follows "Quadrilateral Mesh Simplification" (Daniels et al., 2008).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh
import numpy as np

from ._mesh_utils import collect_face_islands, island_flat_area_ratio

_CREASE_COS = math.cos(math.radians(30.0))
_CORNER_COS = math.cos(math.radians(35.0))
# How strongly long faces are avoided. Machine parts like long strips, rounded shapes even faces.
_EVEN_ROUND = 0.12
_EVEN_HARD = 1e-6
# Loops that change nothing are removed from machine parts even below the target.
_FREE_COST = 2e-5
_MAX_PASSES = 400
_SHARP_ANGLE = math.radians(35.0)
_BEVEL_ANGLE = math.radians(12.0)
_MIN_CORNER = math.radians(35.0)
# A triangulated grid has at most eight edges at a corner; more means the tip of a fan.
_MAX_GRID_EDGES = 8


@dataclass(slots=True)
class _Mesh:
    """Triangles and quads as rows of four corners (-1 fills triangles), plus larger faces."""

    co: np.ndarray
    quads: np.ndarray
    source: np.ndarray
    ngons: list[list[int]]
    ngon_source: list[int]

    def tri_count(self) -> int:
        return int(np.where(self.quads[:, 3] < 0, 1, 2).sum()) + sum(len(n) - 2 for n in self.ngons)


def _components(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Label the connected groups of ``count`` nodes joined by the pairs ``a``-``b``."""
    label = np.arange(count)
    while True:
        low = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, label[a], low)
        np.minimum.at(new, label[b], low)
        while True:
            jumped = new[new]
            if np.array_equal(jumped, new):
                break
            new = jumped
        if np.array_equal(new, label):
            return label
        label = new


def _corner_edges(mesh: _Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Return every directed face edge ``(from, to)`` and the face it belongs to."""
    q = mesh.quads
    is_tri = q[:, 3] < 0
    following = np.stack((q[:, 1], q[:, 2], np.where(is_tri, q[:, 0], q[:, 3]), np.where(is_tri, -1, q[:, 0])), axis=1)
    pairs = np.stack((q, following), axis=2).reshape(-1, 2)
    faces = np.repeat(np.arange(len(q)), 4)
    keep = pairs[:, 0] >= 0
    pairs, faces = pairs[keep], faces[keep]
    if mesh.ngons:
        extra = np.array([(a, b) for n in mesh.ngons for a, b in zip(n, n[1:] + n[:1])])
        owner = np.repeat(np.arange(len(mesh.ngons)) + len(q), [len(n) for n in mesh.ngons])
        pairs, faces = np.concatenate((pairs, extra)), np.concatenate((faces, owner))
    return pairs, faces


def _keys(pairs: np.ndarray, count: int) -> np.ndarray:
    return pairs.min(axis=1).astype(np.int64) * count + pairs.max(axis=1)


def _normals(co: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit normals and areas of triangles and quads."""
    a, b, c = co[quads[:, 0]], co[quads[:, 1]], co[quads[:, 2]]
    d = np.where(quads[:, 3:4] < 0, a, co[quads[:, 3]])
    cross = np.cross(c - a, d - b)
    cross[quads[:, 3] < 0] = np.cross(b - a, c - a)[quads[:, 3] < 0]
    length = np.linalg.norm(cross, axis=1)
    return cross / np.maximum(length, 1e-30)[:, None], length * 0.5


def _add_planes(quadrics: np.ndarray, verts: np.ndarray, normal: np.ndarray, point: np.ndarray, weight: np.ndarray) -> None:
    plane = np.concatenate((normal, -(normal * point).sum(axis=1, keepdims=True)), axis=1)
    np.add.at(quadrics, verts, plane[:, :, None] * plane[:, None, :] * weight[:, None, None])


def _distance(quadrics: np.ndarray, weights: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return the typical distance of ``points`` to the planes summed in ``quadrics``."""
    p = np.concatenate((points, np.ones((len(points), 1))), axis=1)
    value = np.einsum("ni,nij,nj->n", p, quadrics, p)
    return np.sqrt(np.maximum(value, 0.0) / np.maximum(weights, 1e-30))


class _Reducer:
    """Holds the shrinking mesh and what must be kept of the original."""

    def __init__(self, bm: bmesh.types.BMesh) -> None:
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        bm.normal_update()
        count = len(bm.verts)
        quads, source, ngons, ngon_source = [], [], [], []
        for face in bm.faces:
            corners = [v.index for v in face.verts]
            if len(corners) <= 4:
                quads.append(corners + [-1] * (4 - len(corners)))
                source.append(face.index)
            else:
                ngons.append(corners)
                ngon_source.append(face.index)
        self.mesh = _Mesh(
            np.array([v.co[:] for v in bm.verts], dtype=np.float64).reshape(-1, 3),
            np.array(quads, dtype=np.int64).reshape(-1, 4),
            np.array(source, dtype=np.int64),
            ngons,
            ngon_source,
        )
        self.moved_to = np.arange(count)
        self.blocked: set[tuple[int, int]] = set()

        islands = collect_face_islands(bm)
        self.size = np.ones(count)
        self.even = np.full(count, _EVEN_ROUND)
        for island in islands:
            verts = np.array(sorted({v.index for f in island for v in f.verts}))
            points = self.mesh.co[verts]
            size = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
            creased = sum(
                e.calc_length()
                for e in {e for f in island for e in f.edges}
                if len(e.link_faces) == 2 and e.link_faces[0].normal.dot(e.link_faces[1].normal) < _CREASE_COS
            )
            self.size[verts] = max(size, 1e-12)
            if creased > size or island_flat_area_ratio(island) > 0.6:
                self.even[verts] = _EVEN_HARD

        # Lines that must stay: borders, creases, seams, and where materials meet.
        self.feature: set[tuple[int, int]] = set()
        lines: list[list[int]] = [[] for _ in range(count)]
        edge_verts, edge_normals = [], []
        for edge in bm.edges:
            faces = edge.link_faces
            if len(faces) == 2 and edge.smooth and not edge.seam:
                a, b = faces
                # Folds in rounded shapes may move; corners of machine parts may not.
                is_fold = a.normal.dot(b.normal) < _CREASE_COS
                is_hard = self.even[edge.verts[0].index] == _EVEN_HARD
                if a.material_index == b.material_index and not (is_fold and is_hard):
                    continue
            if not faces:
                continue
            i, j = edge.verts[0].index, edge.verts[1].index
            self.feature.add((min(i, j), max(i, j)))
            lines[i].append(j)
            lines[j].append(i)
            along = edge.verts[1].co - edge.verts[0].co
            for face in faces:
                side = along.cross(face.normal)
                if side.length > 1e-20:
                    edge_verts.append((i, j))
                    edge_normals.append((*side.normalized(), along.length_squared))
        self.kind = np.zeros(count, dtype=np.int8)  # 0 free, 1 on a line, 2 corner
        co = self.mesh.co
        for i, ends in enumerate(lines):
            if not ends:
                continue
            self.kind[i] = 2
            if len(ends) == 2:
                u, v = co[i] - co[ends[0]], co[ends[1]] - co[i]
                if np.dot(u, v) > _CORNER_COS * np.linalg.norm(u) * np.linalg.norm(v):
                    self.kind[i] = 1

        # Summed planes around each vertex measure how far a removal would move the surface.
        self.quadrics = np.zeros((count, 4, 4))
        self.weights = np.zeros(count)
        if len(self.mesh.quads):
            normal, area = _normals(co, self.mesh.quads)
            for k in range(4):
                on = self.mesh.quads[:, k] >= 0
                verts = self.mesh.quads[on, k]
                _add_planes(self.quadrics, verts, normal[on], co[self.mesh.quads[on, 0]], area[on])
                np.add.at(self.weights, verts, area[on])
        if edge_verts:
            ends = np.array(edge_verts)
            sides = np.array(edge_normals)
            for k in range(2):
                _add_planes(self.quadrics, ends[:, k], sides[:, :3], co[ends[:, 0]], sides[:, 3])
                np.add.at(self.weights, ends[:, k], sides[:, 3])

    def _find_chords(self) -> tuple[np.ndarray, ...]:
        """Return for every rung its side vertices ``a`` and ``b``, its chord, and all edges."""
        mesh = self.mesh
        count = len(mesh.co)
        pairs, _faces = _corner_edges(mesh)
        keys = np.unique(_keys(pairs, count))
        low, high = keys // count, keys % count
        q = mesh.quads[mesh.quads[:, 3] >= 0]

        def node(corner_from: np.ndarray, corner_to: np.ndarray) -> np.ndarray:
            """Number the ``corner_from`` end of an edge."""
            edge = np.searchsorted(keys, _keys(np.stack((corner_from, corner_to), axis=1), count))
            return edge * 2 + (corner_from > corner_to)

        links_a, links_b = [], []
        for k in range(2):
            v0, v1, v2, v3 = (q[:, (k + i) % 4] for i in range(4))
            links_a += [node(v0, v1), node(v1, v0)]
            links_b += [node(v3, v2), node(v2, v3)]
        side = _components(len(keys) * 2, np.concatenate(links_a), np.concatenate(links_b))
        first, second = side[0::2], side[1::2]
        chord = np.minimum(first, second)
        flip = first > second
        a, b = np.where(flip, high, low), np.where(flip, low, high)
        in_quad = np.zeros(len(keys), dtype=bool)
        in_quad[np.concatenate(links_a) // 2] = True
        in_quad[np.concatenate(links_b) // 2] = True
        usable = in_quad & (first != second)
        return a[usable], b[usable], chord[usable], low, high

    def _rate(self, a: np.ndarray, b: np.ndarray, chord: np.ndarray, low: np.ndarray, high: np.ndarray):
        """Return the usable chords, cheapest first, and which end of every rung goes away."""
        co = self.mesh.co
        rung_keys = _keys(np.stack((a, b), axis=1), len(co))
        on_line = np.isin(rung_keys, [i * len(co) + j for i, j in self.feature])
        can_a = (self.kind[a] == 0) | ((self.kind[a] == 1) & on_line)
        can_b = (self.kind[b] == 0) | ((self.kind[b] == 1) & on_line)
        cost_a = np.where(can_a, _distance(self.quadrics[a], self.weights[a], co[b]), np.inf)
        cost_b = np.where(can_b, _distance(self.quadrics[b], self.weights[b], co[a]), np.inf)

        ids, rung_chord = np.unique(chord, return_inverse=True)
        n = len(ids)
        worst_a, worst_b = np.zeros(n), np.zeros(n)
        np.maximum.at(worst_a, rung_chord, cost_a)
        np.maximum.at(worst_b, rung_chord, cost_b)
        # Remove one side as a whole, so loops stay loops. Mix ends only where lines force it.
        whole = np.isfinite(np.minimum(worst_a, worst_b))[rung_chord]
        drop_a = np.where(whole, (worst_a <= worst_b)[rung_chord], cost_a <= cost_b)
        geo = np.where(drop_a, cost_a, cost_b)
        shape = np.zeros(n)
        np.maximum.at(shape, rung_chord, geo)

        size = self.size[a]
        length = ((co[a] - co[b]) ** 2).sum(axis=1)
        rungs = np.bincount(rung_chord, minlength=n)
        even = np.bincount(rung_chord, weights=self.even[a] * length / size, minlength=n) / rungs
        chord_size = np.bincount(rung_chord, weights=size, minlength=n) / rungs

        # Joining two poles would leave a corner with too few or far too many edges.
        valence = np.bincount(low, minlength=len(co)) + np.bincount(high, minlength=len(co))
        joined = valence[a] + valence[b] - 4
        inner = (self.kind[a] == 0) & (self.kind[b] == 0)
        bad = inner & ((joined < 3) | (joined > 6))
        stretched = np.bincount(rung_chord, weights=inner & (joined > 4), minlength=n) / rungs
        bad |= np.isin(rung_keys, [i * len(co) + j for i, j in self.blocked if i < j])

        # A vertex met twice means the strip touches itself.
        order = np.lexsort((np.concatenate((a, b)), np.concatenate((rung_chord, rung_chord))))
        verts, owner = np.concatenate((a, b))[order], np.concatenate((rung_chord, rung_chord))[order]
        twice = (verts[1:] == verts[:-1]) & (owner[1:] == owner[:-1])
        self.crosses = np.zeros(n, dtype=bool)
        self.crosses[owner[1:][twice]] = True
        closed = np.zeros(n, dtype=bool)
        closed[rung_chord[bad]] = True

        relative = shape / chord_size
        cost = (relative + even / chord_size) * (1.0 + stretched)
        cost[closed] = np.inf
        return rung_chord, drop_a, cost, relative, self.even[a[np.unique(rung_chord, return_index=True)[1]]] == _EVEN_HARD

    def _merge_crossings(self, a: np.ndarray, b: np.ndarray, target: np.ndarray) -> None:
        """Close strips that cross themselves: each group of joined rungs becomes one vertex."""
        verts, index = np.unique(np.concatenate((a, b)), return_inverse=True)
        group = _components(len(verts), index[: len(a)], index[len(a) :])
        for root in np.unique(group):
            members = verts[group == root]
            top = self.kind[members].max()
            fixed = members[self.kind[members] == top]
            if len(members) > 6 or (top == 2 and len(fixed) > 1):
                continue
            middle = self.mesh.co[members].mean(axis=0)
            keep = fixed[np.argmin(((self.mesh.co[fixed] - middle) ** 2).sum(axis=1))]
            target[members] = keep

    def _apply(self, target: np.ndarray) -> tuple[_Mesh, np.ndarray]:
        """Return the mesh after moving vertices onto ``target``, and the faces that were kept."""
        q = np.where(self.mesh.quads < 0, -1, target[self.mesh.quads])
        rows, kept = [], []
        same_next = np.stack([(q[:, k] == q[:, (k + 1) % 4]) for k in range(4)], axis=1)
        full = ~same_next.any(axis=1) & (q[:, 3] >= 0)
        rows.append(q[full])
        kept.append(np.flatnonzero(full))
        tri = (q[:, 3] < 0) & (q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]) & (q[:, 2] != q[:, 0])
        rows.append(q[tri])
        kept.append(np.flatnonzero(tri))
        single = (q[:, 3] >= 0) & (same_next.sum(axis=1) == 1)
        if single.any():
            index = np.flatnonzero(single)
            at = same_next[index].argmax(axis=1)
            part = np.stack([q[index, (at + 1 + i) % 4] for i in range(3)] + [np.full(len(index), -1)], axis=1)
            rows.append(part)
            kept.append(index)
        ngons, ngon_source = [], []
        for corners, source in zip(self.mesh.ngons, self.mesh.ngon_source):
            new = [int(target[i]) for i in corners]
            new = [v for i, v in enumerate(new) if v != new[i - 1]]
            if len(new) >= 3:
                ngons.append(new)
                ngon_source.append(source)
        keep = np.concatenate(kept)
        return _Mesh(self.mesh.co, np.concatenate(rows), self.mesh.source[keep], ngons, ngon_source), keep

    def _find_damage(self, new: _Mesh, kept: np.ndarray, target: np.ndarray) -> set[int]:
        """Return the original vertices of faces that would fold, double, or share an edge wrongly."""
        old_normal, _ = _normals(self.mesh.co, self.mesh.quads[kept])
        normal, area = _normals(new.co, new.quads)
        q = new.quads
        is_quad = q[:, 3] >= 0
        first, _ = _normals(new.co, np.stack((q[:, 0], q[:, 1], q[:, 2], np.full(len(q), -1)), axis=1))
        second, _ = _normals(new.co, np.stack((q[:, 0], q[:, 2], np.where(is_quad, q[:, 3], q[:, 1]), np.full(len(q), -1)), axis=1))
        turned = np.zeros(len(self.mesh.co), dtype=bool)
        moved = (target != np.arange(len(target)))
        near = moved.copy()
        near[target[moved]] = True
        touched = near[np.where(self.mesh.quads[kept] < 0, self.mesh.quads[kept][:, :1], self.mesh.quads[kept])].any(axis=1)
        bad = touched & ((normal * old_normal).sum(axis=1) < 0.6)
        bad |= touched & is_quad & ((first * second).sum(axis=1) < 0.3)
        bad |= touched & (area <= 1e-14 * self.size[q[:, 0]] ** 2)

        rows = np.sort(q, axis=1)
        _, inverse, counts = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
        bad |= counts[inverse.reshape(-1)] > 1
        pairs, owner = _corner_edges(new)
        _, inverse, counts = np.unique(_keys(pairs, len(new.co)), return_inverse=True, return_counts=True)
        crowded = owner[(counts[inverse.reshape(-1)] > 2)]
        bad[crowded[crowded < len(q)]] = True
        crowded_ngons = {int(i) - len(q) for i in crowded if i >= len(q)}
        old_ngons = dict(zip(self.mesh.ngon_source, self.mesh.ngons))
        for i, (corners, source) in enumerate(zip(new.ngons, new.ngon_source)):
            old = old_ngons[source]
            if len(corners) == len(old) and not near[old].any():
                continue
            if i in crowded_ngons or len(set(corners)) < len(corners) or self._is_turned(old, corners):
                turned[[c for c in old if near[c]]] = True
        bad &= touched
        corners = self.mesh.quads[kept][bad]
        turned[corners[corners >= 0]] = True
        return set(np.flatnonzero(turned).tolist())

    def _is_turned(self, old: list[int], new: list[int]) -> bool:
        """Return True if a large face would tilt or fold over."""
        sides = []
        for corners in (old, new):
            points = self.mesh.co[corners]
            points = points - points[0]
            sides.append(np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0))
        a, b = sides
        return float(a @ b) < 0.95 * float(np.linalg.norm(a) * np.linalg.norm(b))

    def run(self, target_tris: int, max_cost: float, max_hard_cost: float) -> None:
        """Remove loops until ``target_tris`` is reached or the next one would harm the shape."""
        for _ in range(_MAX_PASSES):
            tris = self.mesh.tri_count()
            a, b, chord, low, high = self._find_chords()
            if not len(a):
                return
            rung_chord, drop_a, cost, relative, is_hard = self._rate(a, b, chord, low, high)
            free = is_hard & (relative < _FREE_COST) & np.isfinite(cost)
            allowed = relative <= np.where(is_hard, max_hard_cost, max_cost)
            wanted = np.isfinite(cost) & allowed if tris > target_tris else free
            if not wanted.any():
                return
            step = 1.25 if tris < target_tris * 4 else 2.0  # Larger steps while far away.
            limit = cost[wanted].min() * step + 1e-9
            order = np.argsort(np.where(wanted, cost, np.inf), kind="stable")
            by_chord = np.argsort(rung_chord, kind="stable")
            starts = np.searchsorted(rung_chord[by_chord], np.arange(len(cost) + 1))
            used = np.zeros(len(self.mesh.co), dtype=bool)
            picked: list[np.ndarray] = []
            left = tris - target_tris
            for c in order:
                if not wanted[c] or cost[c] > limit or (left <= 0 and not free[c]):
                    break
                rungs = by_chord[starts[c] : starts[c + 1]]
                if used[a[rungs]].any() or used[b[rungs]].any():
                    continue
                used[a[rungs]] = used[b[rungs]] = True
                picked.append(rungs)
                left -= 2 * len(rungs)

            done = False
            for _try in range(8):
                if not picked:
                    break
                rungs = np.concatenate(picked)
                target = np.arange(len(self.mesh.co))
                plain = ~self.crosses[rung_chord[rungs]]
                simple = rungs[plain]
                target[np.where(drop_a[simple], a[simple], b[simple])] = np.where(drop_a[simple], b[simple], a[simple])
                if not plain.all():
                    self._merge_crossings(a[rungs[~plain]], b[rungs[~plain]], target)
                gone = np.flatnonzero(target != np.arange(len(target)))
                stay = target[gone]
                new, kept = self._apply(target)
                hurt = self._find_damage(new, kept, target)
                if not hurt:
                    self._commit(new, gone, stay, target)
                    done = True
                    break
                fine = []
                for rungs in picked:
                    if hurt.isdisjoint(a[rungs].tolist()) and hurt.isdisjoint(b[rungs].tolist()):
                        fine.append(rungs)
                    else:
                        for i, j in zip(a[rungs].tolist(), b[rungs].tolist()):
                            if i in hurt or j in hurt:
                                self.blocked.add((i, j))
                                self.blocked.add((j, i))
                if len(fine) == len(picked):
                    return
                picked = fine
            if not done and not self.blocked:
                return

    def _commit(self, new: _Mesh, gone: np.ndarray, stay: np.ndarray, target: np.ndarray) -> None:
        self.mesh = new
        np.add.at(self.quadrics, stay, self.quadrics[gone])
        np.add.at(self.weights, stay, self.weights[gone])
        self.moved_to = target[self.moved_to]
        lost = set(gone.tolist())
        for i, j in [pair for pair in self.feature if pair[0] in lost or pair[1] in lost]:
            self.feature.discard((i, j))
            i, j = int(target[i]), int(target[j])
            if i != j:
                self.feature.add((min(i, j), max(i, j)))


def reduce_loops(
    bm: bmesh.types.BMesh, target_tris: int, max_cost: float = 0.012, max_hard_cost: float = 0.012
) -> bool:
    """Remove edge loops from ``bm`` until about ``target_tris`` are left; return True if any went.

    ``max_cost`` limits how far one removal may move the surface, as a share of the part's size;
    ``max_hard_cost`` is the same limit for machine parts.
    Materials, sharp edges, and seams stay. UVs keep the values of the corners that remain.
    """
    if not bm.faces:
        return False
    reducer = _Reducer(bm)
    if not (reducer.mesh.quads[:, 3] >= 0).any():
        return False
    before = len(bm.faces)
    reducer.run(int(target_tris), max_cost, max_hard_cost)
    mesh = reducer.mesh
    if len(mesh.quads) + len(mesh.ngons) >= before:
        return False

    marks: dict[tuple[int, int], tuple[bool, bool]] = {}
    for edge in bm.edges:
        if edge.seam or not edge.smooth:
            i, j = (int(reducer.moved_to[v.index]) for v in edge.verts)
            if i != j:
                key = (min(i, j), max(i, j))
                seam, sharp = marks.get(key, (False, False))
                marks[key] = (seam or edge.seam, sharp or not edge.smooth)

    _rebuild_faces(bm, reducer)
    hard_verts = {v for v in bm.verts if reducer.even[v.index] == _EVEN_HARD}
    for edge in bm.edges:
        seam, sharp = marks.get(tuple(sorted(v.index for v in edge.verts)), (False, False))
        edge.seam, edge.smooth = seam, not sharp
        # A bevel left with one or two steps would shade the flat sides next to it.
        if hard_verts and edge.is_manifold and hard_verts.issuperset(edge.verts):
            angle = edge.calc_face_angle(0.0)
            small, large = sorted(f.calc_area() for f in edge.link_faces)
            if angle > _SHARP_ANGLE or (angle > _BEVEL_ANGLE and large > small * 4.0):
                edge.smooth = False
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    return True


def _rebuild_faces(bm: bmesh.types.BMesh, reducer: _Reducer) -> None:
    """Replace the faces of ``bm``. Vertices that stay keep their bones, shapes, and colors."""
    mesh = reducer.mesh
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    old_faces = bm.faces[:]
    layers = list(bm.loops.layers.uv)
    corner_uv = _collect_corner_uvs(bm, reducer.moved_to) if layers else {}
    kept = set()
    rows = [[c for c in row if c >= 0] for row in mesh.quads.tolist()] + mesh.ngons
    for corners, source in zip(rows, mesh.source.tolist() + mesh.ngon_source):
        old = old_faces[source]
        if [v.index for v in old.verts] == corners:
            kept.add(old)
            continue
        verts = [bm.verts[c] for c in corners]
        same = bm.faces.get(verts)
        if same is not None:
            kept.add(same)
            continue
        old_loops = {int(reducer.moved_to[loop.vert.index]): loop for loop in old.loops}
        face = bm.faces.new(verts, old)
        for loop, corner in zip(face.loops, corners):
            if corner in old_loops:
                loop.copy_from(old_loops[corner])
        for number, layer in enumerate(layers):
            _write_uvs(face, corners, source, layer, number, corner_uv)
    bmesh.ops.delete(bm, geom=[f for f in old_faces if f not in kept], context="FACES")
    bm.normal_update()


def _collect_corner_uvs(bm: bmesh.types.BMesh, moved_to: np.ndarray) -> dict:
    """Return the UVs of every kept vertex by UV island, so moved corners find the right value."""
    layers = list(bm.loops.layers.uv)
    chart_of: dict[int, int] = {}
    for start in bm.faces:
        if start.index in chart_of:
            continue
        chart_of[start.index] = start.index
        stack = [start]
        while stack:
            for edge in stack.pop().edges:
                if edge.seam or len(edge.link_loops) != 2:
                    continue
                one, two = edge.link_loops
                if one.vert == two.vert:
                    continue
                if any(
                    (one[u].uv - two.link_loop_next[u].uv).length > 1e-5
                    or (one.link_loop_next[u].uv - two[u].uv).length > 1e-5
                    for u in layers
                ):
                    continue
                for face in edge.link_faces:
                    if face.index not in chart_of:
                        chart_of[face.index] = start.index
                        stack.append(face)
    values: dict = {"chart": chart_of}
    for face in bm.faces:
        for loop in face.loops:
            values.setdefault((chart_of[face.index], loop.vert.index), tuple(loop[u].uv.copy() for u in layers))
            values[(face.index, "f", int(moved_to[loop.vert.index]))] = tuple(loop[u].uv.copy() for u in layers)
    return values


def _write_uvs(face, corners: list[int], source: int, layer, number: int, values: dict) -> None:
    chart = values["chart"][source]
    for loop, corner in zip(face.loops, corners):
        found = values.get((chart, corner)) or values.get((source, "f", corner))
        if found is not None:
            loop[layer].uv = found[number]


def merge_flat_sides(bm: bmesh.types.BMesh) -> None:
    """Turn every flat side into one face, and pair the triangles that remain on curved strips."""
    delimit = {"SHARP", "SEAM", "MATERIAL"}
    if bm.loops.layers.uv:
        delimit.add("UV")
    bmesh.ops.dissolve_limit(
        bm,
        angle_limit=math.radians(1.0),
        use_dissolve_boundaries=False,
        verts=bm.verts[:],
        edges=bm.edges[:],
        delimit=delimit,
    )
    recover_quads(bm)
    bent = [f for f in bm.faces if len(f.verts) == 4 and not all(loop.is_convex for loop in f.loops)]
    bmesh.ops.triangulate(bm, faces=bent)
    bm.normal_update()


def rate_faces(bm: bmesh.types.BMesh) -> float:
    """Return the share of faces an artist would keep: well shaped quads and large flat faces."""
    good = 0
    for face in bm.faces:
        if len(face.verts) == 4:
            angles = [loop.calc_angle() for loop in face.loops]
            good += min(angles) > _MIN_CORNER and max(angles) < math.pi - _MIN_CORNER
        elif len(face.verts) > 4:
            good += 1
    return good / max(1, len(bm.faces))


def _is_pole(vert: bmesh.types.BMVert) -> bool:
    """Return True for a fan of triangles that a ring of quads closes off."""
    for face in vert.link_faces:
        if len(face.verts) != 3:
            return False
        rim = next(e for e in face.edges if vert not in e.verts)
        if any(len(f.verts) == 3 for f in rim.link_faces if f is not face):
            return False
    return True


def recover_quads(bm: bmesh.types.BMesh, max_angle: float = math.radians(40.0)) -> float:
    """Join triangles back into the grid they were cut from; return the share of four-sided faces."""
    tris = [f for f in bm.faces if len(f.verts) == 3]
    tips = {v for f in tris for v in f.verts if len(v.link_edges) > _MAX_GRID_EDGES}
    tips = {v for v in tips if _is_pole(v)}
    if tips:  # Leave the closed fans at the ends of balls and cylinders alone.
        tris = [f for f in tris if tips.isdisjoint(f.verts)]
    if tris:
        bmesh.ops.join_triangles(
            bm,
            faces=tris,
            cmp_seam=True,
            cmp_sharp=True,
            cmp_materials=True,
            angle_face_threshold=max_angle,
            angle_shape_threshold=math.pi,
            topology_influence=1.0,
        )
        bm.normal_update()
    return sum(len(f.verts) == 4 for f in bm.faces) / max(1, len(bm.faces))


__all__ = ["merge_flat_sides", "rate_faces", "recover_quads", "reduce_loops"]

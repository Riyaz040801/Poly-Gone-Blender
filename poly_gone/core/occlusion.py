"""Multi-view BVHTree visibility raycasting to cull hidden interior geometry."""

from __future__ import annotations

from dataclasses import dataclass

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ._mesh_utils import (
    SAMPLE_DIRS,
    apply_bmesh_to_object,
    bmesh_bbox_diag,
    collect_face_islands,
    compute_face_visibility,
    face_area_epsilon,
    recentered_bmesh,
)


_MAX_OCCLUSION_FACES = 250_000


@dataclass(frozen=True, slots=True)
class OcclusionConfig:
    """Settings controlling internal occlusion culling."""

    cull_hidden_islands: bool = True
    cull_interior_faces: bool = False
    island_visible_threshold: float = 0.005
    min_hemisphere_dot: float = 0.02
    protect_closed_shells: bool = True
    max_sampled_faces: int = 256
    skip_if_open_cut: bool = False


@dataclass(frozen=True, slots=True)
class OcclusionReport:
    """Summary of occluded faces/islands removed."""

    initial_faces: int
    culled_faces: int
    culled_islands: int
    remaining_faces: int


def _island_bbox(comp: list[bmesh.types.BMFace]) -> tuple[Vector, Vector]:
    """Compute local min/max coordinates for a face island."""
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for face in comp:
        for vert in face.verts:
            co = vert.co
            xs.append(co.x)
            ys.append(co.y)
            zs.append(co.z)
    if not xs:
        zero = Vector((0.0, 0.0, 0.0))
        return (zero, zero)
    return (Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs))))


def _bbox_contains(
    outer_min: Vector,
    outer_max: Vector,
    inner_min: Vector,
    inner_max: Vector,
    eps: float,
) -> bool:
    """Return True when ``inner`` bbox lies within ``outer`` bbox (with tolerance ``eps``)."""
    return (
        inner_min.x >= outer_min.x - eps
        and inner_min.y >= outer_min.y - eps
        and inner_min.z >= outer_min.z - eps
        and inner_max.x <= outer_max.x + eps
        and inner_max.y <= outer_max.y + eps
        and inner_max.z <= outer_max.z + eps
    )


def _is_face_visible_bvh(
    bvh: BVHTree,
    face: bmesh.types.BMFace,
    ray_offset: float,
    max_dist: float,
    min_hemisphere_dot: float,
) -> bool:
    """Probe outward hemisphere rays from ``face`` against ``bvh``."""
    normal = face.normal
    center = face.calc_center_median()
    origin = center + normal * ray_offset
    probe_dirs = (normal,) + tuple(d for d in SAMPLE_DIRS if d.dot(normal) > min_hemisphere_dot)
    for direction in probe_dirs:
        hit_loc, _, hit_idx, _ = bvh.ray_cast(origin, direction, max_dist)
        if hit_loc is None or hit_idx == face.index:
            return True
    return False


def cull_occluded_bmesh(
    bm: bmesh.types.BMesh,
    config: OcclusionConfig | None = None,
) -> OcclusionReport:
    """Remove completely hidden interior shells and optional interior faces from ``bm``."""
    cfg = config or OcclusionConfig()
    initial_faces = len(bm.faces)
    if cfg.skip_if_open_cut or initial_faces < 4 or initial_faces > _MAX_OCCLUSION_FACES:
        return OcclusionReport(initial_faces, 0, 0, initial_faces)

    if not cfg.cull_hidden_islands and not cfg.cull_interior_faces:
        return OcclusionReport(initial_faces, 0, 0, initial_faces)

    with recentered_bmesh(bm):
        diag = bmesh_bbox_diag(bm)
        if diag <= 1e-12:
            return OcclusionReport(initial_faces, 0, 0, initial_faces)

        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()

        islands = collect_face_islands(bm)
        if not islands:
            return OcclusionReport(initial_faces, 0, 0, initial_faces)

        # Compute per-island bounding boxes and find islands enclosed inside a larger/other island.
        bboxes = [_island_bbox(comp) for comp in islands]
        box_diags = [(bmax - bmin).length for bmin, bmax in bboxes]
        containment_eps = diag * 1e-4

        candidate_island_indices: list[int] = []
        if cfg.cull_hidden_islands and len(islands) > 1:
            for i in range(len(islands)):
                imin, imax = bboxes[i]
                for j in range(len(islands)):
                    if i == j:
                        continue
                    # Do not let a strictly smaller island enclose a larger one; break ties by index.
                    if box_diags[j] + containment_eps < box_diags[i]:
                        continue
                    if abs(box_diags[j] - box_diags[i]) <= containment_eps and j > i:
                        continue
                    jmin, jmax = bboxes[j]
                    if _bbox_contains(jmin, jmax, imin, imax, containment_eps):
                        candidate_island_indices.append(i)
                        break

        if not candidate_island_indices and not cfg.cull_interior_faces:
            return OcclusionReport(initial_faces, 0, 0, initial_faces)

        to_delete_indices: set[int] = set()
        culled_islands = 0

        if candidate_island_indices:
            bvh_eps = max(1e-9, diag * 1e-6)
            area_eps = face_area_epsilon(diag)
            ray_offset = diag * 1e-4
            max_dist = diag * 2.5
            max_island_samples = max(1, int(cfg.max_sampled_faces))

            bvh: BVHTree | None = BVHTree.FromBMesh(bm, epsilon=bvh_eps)
            try:
                for isl_idx in candidate_island_indices:
                    comp = islands[isl_idx]
                    step = max(1, len(comp) // max_island_samples)
                    sampled = 0
                    visible_count = 0
                    for face in comp[::step]:
                        if face.calc_area() <= area_eps or face.normal.length <= 1e-8:
                            continue
                        sampled += 1
                        if _is_face_visible_bvh(
                            bvh,
                            face,
                            ray_offset=ray_offset,
                            max_dist=max_dist,
                            min_hemisphere_dot=cfg.min_hemisphere_dot,
                        ):
                            visible_count += 1
                    if sampled > 0 and (visible_count / sampled) <= cfg.island_visible_threshold:
                        # Never delete every island in the mesh.
                        if culled_islands + 1 < len(islands):
                            culled_islands += 1
                            to_delete_indices.update(f.index for f in comp)
            finally:
                if bvh is not None:
                    del bvh

        if cfg.cull_interior_faces:
            face_limit = cfg.max_sampled_faces if initial_faces > 50_000 else None
            face_visible, _, _ = compute_face_visibility(
                bm,
                diag=diag,
                max_sampled_faces=face_limit,
                min_hemisphere_dot=cfg.min_hemisphere_dot,
            )
            if sum(1 for v in face_visible if v) > 0:
                for face in bm.faces:
                    idx = face.index
                    if idx in to_delete_indices or face_visible[idx]:
                        continue
                    # Never puncture a closed manifold shell by creating new boundary edges.
                    if cfg.protect_closed_shells and any(len(e.link_faces) == 2 for e in face.edges):
                        continue
                    neighbors_hidden = True
                    for edge in face.edges:
                        for linked in edge.link_faces:
                            if linked.index != idx and face_visible[linked.index]:
                                neighbors_hidden = False
                                break
                        if not neighbors_hidden:
                            break
                    if neighbors_hidden:
                        to_delete_indices.add(idx)

        if to_delete_indices and len(to_delete_indices) < len(bm.faces):
            faces_to_remove = [bm.faces[idx] for idx in to_delete_indices]
            bmesh.ops.delete(bm, geom=faces_to_remove, context="FACES")
            wire_edges = [e for e in bm.edges if len(e.link_faces) == 0]
            if wire_edges:
                bmesh.ops.delete(bm, geom=wire_edges, context="EDGES")
            stray_verts = [v for v in bm.verts if len(v.link_edges) == 0]
            if stray_verts:
                bmesh.ops.delete(bm, geom=stray_verts, context="VERTS")

    remaining = len(bm.faces)
    return OcclusionReport(
        initial_faces=initial_faces,
        culled_faces=initial_faces - remaining,
        culled_islands=culled_islands,
        remaining_faces=remaining,
    )


def cull_occluded_object(
    obj: bpy.types.Object,
    config: OcclusionConfig | None = None,
) -> OcclusionReport:
    """Cull hidden interior geometry on a Blender MESH object in place."""
    return apply_bmesh_to_object(obj, lambda bm: cull_occluded_bmesh(bm, config=config))

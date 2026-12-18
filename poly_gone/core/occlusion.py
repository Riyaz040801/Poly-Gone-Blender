"""Multi-view BVHTree visibility raycasting to cull hidden interior geometry."""

from __future__ import annotations

from dataclasses import dataclass

import bmesh
import bpy

from ._mesh_utils import (
    apply_bmesh_to_object,
    bmesh_bbox_diag,
    collect_face_islands,
    compute_face_visibility,
    recentered_bmesh,
)


@dataclass(frozen=True, slots=True)
class OcclusionConfig:
    """Settings controlling internal occlusion culling."""

    cull_hidden_islands: bool = True
    cull_interior_faces: bool = True
    island_visible_threshold: float = 0.02
    min_hemisphere_dot: float = 0.02


@dataclass(frozen=True, slots=True)
class OcclusionReport:
    """Summary of occluded faces/islands removed."""

    initial_faces: int
    culled_faces: int
    culled_islands: int
    remaining_faces: int


def cull_occluded_bmesh(
    bm: bmesh.types.BMesh,
    config: OcclusionConfig | None = None,
) -> OcclusionReport:
    """Remove completely hidden interior shells and occluded interior faces from ``bm``."""
    cfg = config or OcclusionConfig()
    initial_faces = len(bm.faces)
    if initial_faces < 4:
        return OcclusionReport(initial_faces, 0, 0, initial_faces)

    with recentered_bmesh(bm):
        diag = bmesh_bbox_diag(bm)
        if diag <= 1e-12:
            return OcclusionReport(initial_faces, 0, 0, initial_faces)

        face_visible, _, _ = compute_face_visibility(
            bm,
            diag=diag,
            max_sampled_faces=None,
            min_hemisphere_dot=cfg.min_hemisphere_dot,
        )

        total_visible = sum(1 for v in face_visible if v)
        if total_visible == 0:
            return OcclusionReport(initial_faces, 0, 0, initial_faces)

        to_delete_indices: set[int] = set()
        culled_islands = 0

        islands = [[f.index for f in comp] for comp in collect_face_islands(bm)]

        if cfg.cull_hidden_islands:
            for comp in islands:
                vis_count = sum(1 for idx in comp if face_visible[idx])
                if (vis_count / len(comp)) <= cfg.island_visible_threshold:
                    culled_islands += 1
                    to_delete_indices.update(comp)

        if cfg.cull_interior_faces:
            # Neighborhood guard: only cull an occluded face if all edge-adjacent neighbors are also occluded.
            for face in bm.faces:
                idx = face.index
                if idx in to_delete_indices or face_visible[idx]:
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

        if to_delete_indices:
            faces_to_remove = [bm.faces[idx] for idx in to_delete_indices]
            bmesh.ops.delete(bm, geom=faces_to_remove, context="FACES")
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

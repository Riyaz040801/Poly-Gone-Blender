"""Geometry classification into hard-surface and organic zones/islands."""

from __future__ import annotations

from dataclasses import dataclass
import math

import bmesh

from ._mesh_utils import collect_face_islands, recentered_bmesh


@dataclass(frozen=True, slots=True)
class ClassifyConfig:
    """Thresholds controlling hard-surface vs organic zone classification."""

    crease_angle_rad: float = math.radians(35.0)
    coplanar_angle_rad: float = math.radians(2.0)
    hard_surface_crease_ratio: float = 0.08
    hard_surface_coplanar_ratio: float = 0.35


@dataclass(frozen=True, slots=True)
class MeshZoneClassification:
    """Per-face and per-island hard-surface/organic classification summary."""

    face_zones: dict[int, str]
    island_zones: list[str]
    hard_surface_faces: int
    organic_faces: int
    hard_surface_ratio: float
    recommended_mode: str


def _edge_dihedral_angle(edge: bmesh.types.BMEdge) -> float:
    n0 = edge.link_faces[0].normal
    n1 = edge.link_faces[1].normal
    if n0.length <= 1e-12 or n1.length <= 1e-12:
        return 0.0
    return n0.angle(n1, 0.0)


def classify_bmesh(
    bm: bmesh.types.BMesh,
    config: ClassifyConfig | None = None,
) -> MeshZoneClassification:
    """Classify each connected island and face into ``HARD_SURFACE`` vs ``ORGANIC``."""
    cfg = config or ClassifyConfig()
    if not bm.faces:
        return MeshZoneClassification(
            face_zones={},
            island_zones=[],
            hard_surface_faces=0,
            organic_faces=0,
            hard_surface_ratio=0.0,
            recommended_mode="HYBRID_AUTO",
        )

    with recentered_bmesh(bm):
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()

        for i, face in enumerate(bm.faces):
            face.index = i
        for i, edge in enumerate(bm.edges):
            edge.index = i

        sharp_edge_ids: set[int] = set()
        coplanar_edge_ids: set[int] = set()
        interior_edge_ids: set[int] = set()
        face_areas = [max(0.0, face.calc_area()) for face in bm.faces]
        edge_area_weights: dict[int, float] = {}

        for edge in bm.edges:
            if len(edge.link_faces) != 2 or not edge.is_contiguous:
                continue
            eid = edge.index
            interior_edge_ids.add(eid)
            edge_area_weights[eid] = (
                face_areas[edge.link_faces[0].index] + face_areas[edge.link_faces[1].index]
            )
            angle = _edge_dihedral_angle(edge)
            if angle >= cfg.crease_angle_rad or (not edge.smooth and angle > cfg.coplanar_angle_rad):
                sharp_edge_ids.add(eid)
            elif angle <= cfg.coplanar_angle_rad:
                coplanar_edge_ids.add(eid)

        islands = collect_face_islands(bm)
        island_zones: list[str] = []
        face_zones: dict[int, str] = {}
        hard_surface_faces = 0
        organic_faces = 0
        hard_surface_area = 0.0
        organic_area = 0.0

        for island_faces in islands:
            island_edge_ids: set[int] = set()
            for face in island_faces:
                for edge in face.edges:
                    island_edge_ids.add(edge.index)

            island_interior = [eid for eid in island_edge_ids if eid in interior_edge_ids]
            n_interior = len(island_interior)
            if n_interior == 0:
                island_zone = "HARD_SURFACE"
            else:
                total_w = sum(edge_area_weights.get(eid, 0.0) for eid in island_interior)
                if total_w > 0.0:
                    sharp_w = sum(
                        edge_area_weights.get(eid, 0.0)
                        for eid in island_interior
                        if eid in sharp_edge_ids
                    )
                    coplanar_w = sum(
                        edge_area_weights.get(eid, 0.0)
                        for eid in island_interior
                        if eid in coplanar_edge_ids
                    )
                    crease_ratio = sharp_w / total_w
                    coplanar_ratio = coplanar_w / total_w
                else:
                    n_sharp = sum(1 for eid in island_interior if eid in sharp_edge_ids)
                    n_coplanar = sum(1 for eid in island_interior if eid in coplanar_edge_ids)
                    crease_ratio = n_sharp / n_interior
                    coplanar_ratio = n_coplanar / n_interior

                if (
                    crease_ratio >= cfg.hard_surface_crease_ratio
                    or coplanar_ratio >= cfg.hard_surface_coplanar_ratio
                ):
                    island_zone = "HARD_SURFACE"
                else:
                    island_zone = "ORGANIC"

            island_zones.append(island_zone)

            for face in island_faces:
                f_interior = 0
                f_sharp = 0
                f_coplanar_w = 0.0
                f_interior_w = 0.0
                f_coplanar_count = 0
                for edge in face.edges:
                    eid = edge.index
                    if eid in interior_edge_ids:
                        f_interior += 1
                        ew = edge_area_weights.get(eid, 0.0)
                        f_interior_w += ew
                        if eid in sharp_edge_ids:
                            f_sharp += 1
                        elif eid in coplanar_edge_ids:
                            f_coplanar_count += 1
                            f_coplanar_w += ew

                if f_interior == 0:
                    face_zone = "HARD_SURFACE"
                else:
                    f_cop_ratio = (
                        (f_coplanar_w / f_interior_w)
                        if f_interior_w > 0.0
                        else (f_coplanar_count / f_interior)
                    )
                    if f_sharp > 0 or f_cop_ratio >= cfg.hard_surface_coplanar_ratio:
                        face_zone = "HARD_SURFACE"
                    else:
                        face_zone = "ORGANIC"

                f_area = face_areas[face.index]
                face_zones[face.index] = face_zone
                if face_zone == "HARD_SURFACE":
                    hard_surface_faces += 1
                    hard_surface_area += f_area
                else:
                    organic_faces += 1
                    organic_area += f_area

        total_faces = hard_surface_faces + organic_faces
        total_area = hard_surface_area + organic_area
        if total_area > 0.0:
            hard_surface_ratio = hard_surface_area / total_area
        else:
            hard_surface_ratio = (hard_surface_faces / total_faces) if total_faces > 0 else 0.0

        all_hs_islands = bool(island_zones) and all(z == "HARD_SURFACE" for z in island_zones)
        all_org_islands = bool(island_zones) and all(z == "ORGANIC" for z in island_zones)

        if all_hs_islands and hard_surface_ratio >= 0.50:
            recommended_mode = "HARD_SURFACE"
        elif all_org_islands and hard_surface_ratio <= 0.15:
            recommended_mode = "ORGANIC"
        else:
            recommended_mode = "HYBRID_AUTO"

        return MeshZoneClassification(
            face_zones=face_zones,
            island_zones=island_zones,
            hard_surface_faces=hard_surface_faces,
            organic_faces=organic_faces,
            hard_surface_ratio=hard_surface_ratio,
            recommended_mode=recommended_mode,
        )

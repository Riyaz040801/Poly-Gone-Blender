"""Viewport overlay data builder and background-safe SpaceView3D draw manager."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core._mesh_utils import bmesh_bbox_diag, recentered_bmesh
from ..pipeline.runner import _get_owned_backup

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


def build_overlay_data(
    obj: bpy.types.Object,
    crease_angle_rad: float = math.radians(35.0),
    heatmap_max_pct: float = 2.0,
) -> OverlayDisplayData:
    """Extract world-space creases, defects, high poles, and backup drift heatmap for ``obj``."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        raise TypeError(f"Expected MESH object, got {getattr(obj, 'type', None)!r}")

    if obj.mode == "EDIT":
        obj.update_from_editmode()

    world_mat = obj.matrix_world.copy()
    backup_obj = _get_owned_backup(obj)
    has_backup_ref = (
        backup_obj is not None
        and backup_obj.type == "MESH"
        and backup_obj.data is not None
    )

    bm = bmesh.new()
    ref_bm: bmesh.types.BMesh | None = None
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

            if has_backup_ref and backup_obj is not None and bm.faces and bm.verts:
                ref_bm = bmesh.new()
                ref_bm.from_mesh(backup_obj.data)
                bad_ref = [
                    rv
                    for rv in ref_bm.verts
                    if not (math.isfinite(rv.co.x) and math.isfinite(rv.co.y) and math.isfinite(rv.co.z))
                ]
                if bad_ref:
                    bmesh.ops.delete(ref_bm, geom=bad_ref, context="VERTS")
                if ref_bm.faces and ref_bm.verts:
                    if shift.length > 0.0 or scale != 1.0:
                        for rv in ref_bm.verts:
                            rv.co = (rv.co - shift) * scale
                    ref_bm.verts.ensure_lookup_table()
                    ref_bm.faces.ensure_lookup_table()
                    ref_bm.normal_update()

                    diag = max(bmesh_bbox_diag(ref_bm), 1e-12)
                    bvh_eps = max(1e-9, diag * 1e-6)
                    ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=bvh_eps)

                    safe_max_pct = _safe_heatmap_max_pct(heatmap_max_pct)
                    vert_colors: dict[int, tuple[float, float, float, float]] = {}
                    for vert in bm.verts:
                        _, _, _, dist = ref_bvh.find_nearest(vert.co)
                        drift_pct = (
                            (dist / diag) * 100.0
                            if (dist is not None and math.isfinite(dist))
                            else 0.0
                        )
                        if drift_pct > max_drift_pct:
                            max_drift_pct = drift_pct
                        vert_colors[vert.index] = _drift_to_rgba(drift_pct, safe_max_pct)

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
        if ref_bm is not None:
            ref_bm.free()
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

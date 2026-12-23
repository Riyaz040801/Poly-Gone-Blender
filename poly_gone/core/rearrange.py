"""One-click Rearrange Topo engine with safe surface projection and open-cut protection."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import inspect
import math
from typing import Any, Callable

import bmesh
import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

from ._mesh_utils import (
    bmesh_bbox_diag,
    ensure_single_user_mesh,
    face_area_epsilon,
    recentered_bmesh,
    temporary_object_mode,
)
from .attr_transfer import transfer_attributes_bvh
from .carry_over import has_carry_over_data, plan_carry_over, write_mesh_with_carry_over
from .remesh_organic import (
    _compute_safe_max_dist,
    _mark_sharp_creases,
    _project_verts_to_bvh,
    safe_project_bmesh_to_ref,
)
from .result_gate import evaluate_result
from .topology_metrics import (
    TopologyMetrics,
    _bmesh_all_verts_finite,
    compute_output_face_cap,
    evaluate_topology_gate,
    measure_bmesh_topology,
    measure_mesh_topology,
)


OPEN_CUT_PROP_KEY = "poly_gone_has_open_cut"
VALID_REARRANGE_MODES: tuple[str, ...] = (
    "CLEAN_QUADS",
    "REBUILD_FLAT",
    "SMOOTH_REFLOW",
)
_MISSING_BACKUP_WARNING = (
    "No backup found; detail cannot be recovered beyond current mesh."
)
_MAX_POLE_RELAX_PASSES = 2
_POLE_RELAX_FACTOR = 0.35
_SMOOTH_REFLOW_ITERATIONS = 3
_SMOOTH_REFLOW_FACTOR = 0.4


_MAX_QUADLOOM_INPUT_TRIS = 120_000
_MAX_GROWTH = 2.0  # "About the same number of faces" allows no more than this.


@dataclass(frozen=True, slots=True)
class RearrangeConfig:
    """Configuration for ``rearrange_mesh_object``."""

    mode: str = "CLEAN_QUADS"
    target_faces: int = 0
    crease_angle_rad: float = math.radians(35.0)
    planar_angle_rad: float = math.radians(1.0)
    project_to_backup: bool = True
    allow_open_cut_voxel: bool = False
    max_dist_ratio: float = 0.08
    min_normal_dot: float = 0.25
    max_deviation_pct: float = 2.5
    use_quadloom: bool = True
    timeout_sec: float = 90.0
    quadwild_executable: str = ""


@dataclass(frozen=True, slots=True)
class RearrangeReport:
    """Summary metrics and diagnostics from a ``rearrange_mesh_object`` run."""

    object_name: str
    mode_used: str
    backend_used: str
    before_metrics: TopologyMetrics
    after_metrics: TopologyMetrics
    used_backup_ref: bool
    projected_verts: int
    warnings: tuple[str, ...]
    uv_warnings: tuple[str, ...]
    success: bool


def _emit_progress(
    progress_cb: Callable[[float, str], None] | None,
    fraction: float,
    stage: str,
) -> None:
    """Safely invoke ``progress_cb(fraction, stage)`` if provided."""
    if progress_cb is None:
        return
    progress_cb(max(0.0, min(1.0, float(fraction))), stage)


def _get_obj_prop(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read a Blender ID-property from ``obj``."""
    get_fn = getattr(obj, "get", None)
    if callable(get_fn):
        try:
            return get_fn(key, default)
        except TypeError:
            try:
                val = get_fn(key)
                return default if val is None else val
            except Exception:
                return default
    return default


def _get_owned_backup_safe(obj: bpy.types.Object) -> bpy.types.Object | None:
    """Lazy-lookup owned backup via ``pipeline.runner._get_owned_backup``."""
    try:
        from ..pipeline.runner import _get_owned_backup
    except ImportError:
        return None
    return _get_owned_backup(obj)


def _load_quadloom_backend() -> tuple[Any, Any, Any] | None:
    """Lazy-import optional QuadLoom backend without importing ``quadloom_native``."""
    try:
        from ..pipeline.feature_quad_backend import (
            QuadLoomConfig,
            is_quadloom_available,
            run_quadloom_on_mesh,
        )
    except ImportError:
        return None
    return (QuadLoomConfig, is_quadloom_available, run_quadloom_on_mesh)


def _count_mesh_tris(mesh: bpy.types.Mesh) -> int:
    """Count triangulated triangle count on ``mesh`` without constructing a BMesh."""
    n_p = len(mesh.polygons)
    if n_p == 0:
        return 0
    totals = np.empty(n_p, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    return int(np.maximum(1, totals - 2).sum())


def _resolve_target_quads(cur_mesh: bpy.types.Mesh, target_faces: int) -> int:
    """Resolve target quad count; ``0`` preserves current triangulated density."""
    if target_faces > 0:
        return max(4, int(target_faces))
    cur_tris = _count_mesh_tris(cur_mesh)
    return max(4, int(round(cur_tris / 2.0)))


def _make_temp_object(
    context: bpy.types.Context,
    name: str,
    mesh: bpy.types.Mesh,
) -> bpy.types.Object:
    """Create and link a temporary mesh object in ``context.scene.collection``."""
    tmp_obj = bpy.data.objects.new(name, mesh)
    context.scene.collection.objects.link(tmp_obj)
    return tmp_obj


def _remove_temp_object(tmp_obj: bpy.types.Object | None, *, remove_mesh: bool = False) -> None:
    """Unlink and delete a temporary object (and optionally its mesh if orphaned)."""
    if tmp_obj is None:
        return
    mesh_data = tmp_obj.data if remove_mesh else None
    try:
        bpy.data.objects.remove(tmp_obj, do_unlink=True)
    except ReferenceError:
        pass
    if mesh_data is not None:
        _remove_temp_mesh(mesh_data)


def _remove_temp_mesh(mesh: bpy.types.Mesh | None) -> None:
    """Delete a temporary ``Mesh`` datablock if it still exists and has zero users."""
    if mesh is None:
        return
    try:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh, do_unlink=True)
    except ReferenceError:
        pass


def _build_override_ctx(tmp_obj: bpy.types.Object) -> dict[str, Any]:
    """Build a ``bpy.context.temp_override`` dict targeting ``tmp_obj``."""
    return {
        "object": tmp_obj,
        "active_object": tmp_obj,
        "selected_objects": [tmp_obj],
        "selected_editable_objects": [tmp_obj],
    }


def _build_quadloom_config(cfg_cls: Any, target_quads: int, cfg: RearrangeConfig) -> Any:
    """Construct ``QuadLoomConfig`` using only fields supported by its definition."""
    candidates: dict[str, Any] = {
        "target_quads": int(target_quads),
        "crease_angle_deg": float(math.degrees(cfg.crease_angle_rad)),
        "crease_angle_rad": float(cfg.crease_angle_rad),
        "detect_sharp": True,
        "use_seams": True,
        "timeout_sec": float(cfg.timeout_sec),
        "transfer_attributes": True,
    }
    supported: set[str] | None = None
    if is_dataclass(cfg_cls):
        supported = {f.name for f in fields(cfg_cls)}
    else:
        try:
            sig = inspect.signature(cfg_cls)
            if not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                supported = set(sig.parameters.keys())
        except (TypeError, ValueError):
            supported = None

    if supported is not None:
        kwargs = {k: v for k, v in candidates.items() if k in supported}
    else:
        kwargs = {
            "target_quads": int(target_quads),
            "crease_angle_rad": float(cfg.crease_angle_rad),
            "timeout_sec": float(cfg.timeout_sec),
        }
    return cfg_cls(**kwargs)


def _prepare_bmesh_for_quadriflow(
    src_mesh: bpy.types.Mesh,
    *,
    preserve_sharp: bool,
    crease_angle_rad: float,
) -> tuple[bmesh.types.BMesh, float]:
    """Load ``src_mesh`` into a cleaned, triangulated, oriented BMesh."""
    bm = bmesh.new()
    bm.from_mesh(src_mesh)
    diag = bmesh_bbox_diag(bm)
    if bm.faces:
        area_eps = face_area_epsilon(max(diag, 1e-12))
        degen = [f for f in bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
        if degen:
            bmesh.ops.delete(bm, geom=degen, context="FACES")
    loose = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    if preserve_sharp and bm.edges:
        _mark_sharp_creases(bm, crease_angle_rad)
    if bm.faces:
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.normal_update()
    return bm, diag


def _bmesh_bounds_within_pad(
    in_bm: bmesh.types.BMesh,
    out_bm: bmesh.types.BMesh,
    diag: float,
) -> bool:
    """Reject non-finite or wildly exploded solver outputs."""
    if not in_bm.verts or not out_bm.verts:
        return False
    if not _bmesh_all_verts_finite(out_bm):
        return False
    in_co = [v.co for v in in_bm.verts]
    out_co = [v.co for v in out_bm.verts]
    pad = max(1e-6, diag * 0.75)
    for axis in range(3):
        in_min = min(c[axis] for c in in_co)
        in_max = max(c[axis] for c in in_co)
        out_min = min(c[axis] for c in out_co)
        out_max = max(c[axis] for c in out_co)
        if out_min < in_min - pad or out_max > in_max + pad:
            return False
    return True


def _run_quadriflow_op(
    context: bpy.types.Context,
    tmp_obj: bpy.types.Object,
    *,
    target_faces: int,
    preserve_sharp: bool,
    preserve_boundary: bool,
    smooth_normals: bool,
    seed: int = 0,
) -> tuple[bool, str]:
    """Run ``bpy.ops.object.quadriflow_remesh`` on ``tmp_obj`` via ``temp_override``."""
    op_props = bpy.ops.object.quadriflow_remesh.get_rna_type().properties
    kwargs: dict[str, Any] = {
        "mode": "FACES",
        "target_faces": max(4, int(target_faces)),
        "use_preserve_sharp": bool(preserve_sharp),
        "use_preserve_boundary": bool(preserve_boundary),
        "seed": int(seed),
    }
    if "smooth_normals" in op_props:
        kwargs["smooth_normals"] = bool(smooth_normals)
    try:
        with context.temp_override(**_build_override_ctx(tmp_obj)):
            if not bpy.ops.object.quadriflow_remesh.poll():
                return (False, "quadriflow_remesh poll() returned False")
            result = bpy.ops.object.quadriflow_remesh(**kwargs)
    except Exception as exc:
        return (False, f"QuadriFlow error: {exc}")

    if result != {"FINISHED"} or len(tmp_obj.data.polygons) == 0:
        return (
            False,
            f"QuadriFlow returned {result} with {len(tmp_obj.data.polygons)} faces",
        )
    return (True, "")


def _relax_isolated_high_valence_poles(
    bm: bmesh.types.BMesh,
    ref_bm: bmesh.types.BMesh,
    *,
    preserve_sharp: bool,
    max_dist_ratio: float,
    min_normal_dot: float,
) -> int:
    """Safely relax isolated interior ``deg >= 6`` poles and re-project with guards."""
    if not bm.verts or not bm.faces or not ref_bm.faces:
        return 0

    high_poles = [
        v
        for v in bm.verts
        if v.is_valid
        and not v.is_boundary
        and len(v.link_edges) >= 6
        and not (
            preserve_sharp
            and any((not e.smooth or e.seam) for e in v.link_edges)
        )
        and all(len(e.link_faces) == 2 for e in v.link_edges)
    ]
    if not high_poles:
        return 0

    for _ in range(_MAX_POLE_RELAX_PASSES):
        bmesh.ops.smooth_vert(
            bm,
            verts=high_poles,
            factor=_POLE_RELAX_FACTOR,
            use_axis_x=True,
            use_axis_y=True,
            use_axis_z=True,
        )

    bm.normal_update()
    ref_bm.normal_update()
    diag = bmesh_bbox_diag(ref_bm)
    if diag <= 1e-12:
        return 0

    max_dist = _compute_safe_max_dist(bm, diag, max_dist_ratio=max_dist_ratio)
    ref_bvh: BVHTree | None = None
    try:
        ref_bvh = BVHTree.FromBMesh(ref_bm, epsilon=max(1e-9, diag * 1e-6))
        snapped = _project_verts_to_bvh(
            ref_bvh,
            high_poles,
            (),
            0.0,
            max_dist=max_dist,
            min_normal_dot=min_normal_dot,
        )
        if snapped > 0:
            bm.normal_update()
        return snapped
    finally:
        if ref_bvh is not None:
            del ref_bvh


def _project_relax_and_transfer(
    cand_bm: bmesh.types.BMesh,
    ref_mesh: bpy.types.Mesh,
    cand_mesh: bpy.types.Mesh,
    *,
    cfg: RearrangeConfig,
    do_project: bool,
    relax_poles: bool,
    preserve_sharp: bool,
) -> tuple[int, list[str]]:
    """Project ``cand_bm`` onto ``ref_mesh``, relax poles safely, and transfer attributes."""
    projected = 0
    ref_bm = bmesh.new()
    try:
        ref_bm.from_mesh(ref_mesh)
        if ref_bm.faces:
            ref_bm.normal_update()
        if cand_bm.faces:
            bmesh.ops.recalc_face_normals(cand_bm, faces=cand_bm.faces[:])
            cand_bm.normal_update()

        if do_project and ref_bm.faces and cand_bm.verts:
            projected = safe_project_bmesh_to_ref(
                cand_bm,
                ref_bm,
                max_dist_ratio=cfg.max_dist_ratio,
                min_normal_dot=cfg.min_normal_dot,
                per_island=True,
            )

        if relax_poles and cand_bm.faces and ref_bm.faces:
            _relax_isolated_high_valence_poles(
                cand_bm,
                ref_bm,
                preserve_sharp=preserve_sharp,
                max_dist_ratio=cfg.max_dist_ratio,
                min_normal_dot=cfg.min_normal_dot,
            )

        cand_bm.to_mesh(cand_mesh)
        cand_mesh.update()
    finally:
        ref_bm.free()

    uv_warnings = transfer_attributes_bvh(ref_mesh, cand_mesh)
    return projected, uv_warnings


def _lighter_copy(context: bpy.types.Context, mesh: bpy.types.Mesh, max_tris: int) -> bpy.types.Mesh:
    """Return a copy of ``mesh`` with at most about ``max_tris`` triangles and the same shape."""
    tmp_obj = _make_temp_object(context, "_PolyGone_Rearrange_Light_Tmp", mesh.copy())
    base = tmp_obj.data
    try:
        mod = tmp_obj.modifiers.new(name="PG_Lighter", type="DECIMATE")
        mod.ratio = max_tris * 0.99 / max(1, _count_mesh_tris(base))
        mod.delimit = {"SHARP", "SEAM", "MATERIAL"}
        depsgraph = context.evaluated_depsgraph_get()
        depsgraph.update()
        return bpy.data.meshes.new_from_object(
            tmp_obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph
        )
    finally:
        _remove_temp_object(tmp_obj, remove_mesh=False)
        _remove_temp_mesh(base)


def _try_quadloom_candidate(
    src_mesh: bpy.types.Mesh,
    ref_mesh: bpy.types.Mesh,
    *,
    target_quads: int,
    input_tris: int,
    bnd_before: int,
    cfg: RearrangeConfig,
) -> tuple[bpy.types.Mesh | None, TopologyMetrics | None, list[str], list[str]]:
    """Try optional QuadLoom backend via lazy import and validate with topology gate."""
    backend = _load_quadloom_backend()
    if backend is None:
        return (None, None, [], [])

    cfg_cls, is_available_fn, run_fn = backend
    try:
        if not bool(is_available_fn()):
            return (None, None, [], [])
    except Exception as exc:
        return (None, None, [f"QuadLoom availability check failed: {exc}"], [])

    cand_mesh = src_mesh.copy()
    cand_mesh.name = "_PolyGone_Rearrange_QuadLoom"
    warnings: list[str] = []
    uv_warnings: list[str] = []
    keep_cand = False
    try:
        ql_cfg = _build_quadloom_config(cfg_cls, target_quads=target_quads, cfg=cfg)
        result = run_fn(src_mesh, cand_mesh, ql_cfg)

        ql_res_obj: Any = None
        if isinstance(result, bool):
            ql_ok = result
        elif hasattr(result, "success"):
            ql_ok = bool(result.success)
            ql_res_obj = result
        elif isinstance(result, tuple) and len(result) == 3:
            ql_ok = bool(result[0])
            ql_res_obj = result[1]
            if isinstance(result[2], (list, tuple)):
                warnings.extend(str(w) for w in result[2])
        elif isinstance(result, tuple) and len(result) >= 1:
            ql_ok = bool(result[0])
        else:
            ql_ok = len(cand_mesh.polygons) > 0

        if ql_res_obj is not None:
            res_warnings = getattr(ql_res_obj, "warnings", ())
            if isinstance(res_warnings, (list, tuple)):
                for w in res_warnings:
                    ws = str(w)
                    if ws not in warnings:
                        warnings.append(ws)
            res_uv_warnings = getattr(ql_res_obj, "uv_warnings", ())
            if isinstance(res_uv_warnings, (list, tuple)):
                uv_warnings.extend(str(w) for w in res_uv_warnings)

        if not ql_ok or len(cand_mesh.polygons) == 0:
            reason = (
                getattr(ql_res_obj, "error", "")
                or getattr(ql_res_obj, "fallback_reason", "")
                or ""
            )
            warnings.append(
                f"QuadLoom did not produce a valid mesh ({reason or 'empty/failed'}); falling back."
            )
            return (None, None, warnings, uv_warnings)

        needs_uv_transfer = bool(ref_mesh.uv_layers) and not bool(cand_mesh.uv_layers)
        needs_mat_transfer = bool(ref_mesh.materials) and not bool(cand_mesh.materials)
        if needs_uv_transfer or needs_mat_transfer:
            uv_warnings.extend(transfer_attributes_bvh(ref_mesh, cand_mesh))

        face_cap = compute_output_face_cap(input_tris, target_quads)
        metrics = measure_mesh_topology(
            cand_mesh,
            ref_mesh=ref_mesh,
            face_cap=face_cap,
        )
        gate_ok, gate_reasons = evaluate_topology_gate(
            metrics,
            min_quad_ratio=0.85,
            min_val4_ratio=0.75,
            max_pole_6p_ratio=0.05,
            max_sliver_ratio=0.10,
            max_error_pct=cfg.max_deviation_pct,
            bnd_before=bnd_before,
            allow_capped_boundary=False,
        )
        if not gate_ok:
            warnings.append(
                "QuadLoom output rejected by topology gate ("
                + "; ".join(gate_reasons)
                + "); falling back to QuadriFlow."
            )
            return (None, None, warnings, uv_warnings)

        keep_cand = True
        return (cand_mesh, metrics, warnings, uv_warnings)
    except Exception as exc:
        warnings.append(f"QuadLoom failed ({type(exc).__name__}: {exc}); falling back to QuadriFlow.")
        return (None, None, warnings, uv_warnings)
    finally:
        if not keep_cand:
            _remove_temp_mesh(cand_mesh)


def _try_quadwild_candidate(
    src_mesh: bpy.types.Mesh,
    ref_mesh: bpy.types.Mesh,
    *,
    input_tris: int,
    target_quads: int,
    bnd_before: int,
    cfg: RearrangeConfig,
    do_project: bool,
) -> tuple[bpy.types.Mesh | None, TopologyMetrics | None, int, list[str], list[str]]:
    """Try optional user-supplied external QuadWild CLI executable."""
    exe_raw = cfg.quadwild_executable.strip()
    if not exe_raw:
        return (None, None, 0, [], [])

    try:
        from ..pipeline.solver_backends import _try_quadwild_backend
    except ImportError:
        return (None, None, 0, [], [])

    in_bm: bmesh.types.BMesh | None = None
    work_bm: bmesh.types.BMesh | None = None
    cand_mesh = bpy.data.meshes.new("_PolyGone_Rearrange_QuadWild")
    warnings: list[str] = []
    uv_warnings: list[str] = []
    keep_cand = False
    try:
        work_bm, diag = _prepare_bmesh_for_quadriflow(
            src_mesh,
            preserve_sharp=True,
            crease_angle_rad=cfg.crease_angle_rad,
        )
        in_bm = work_bm.copy()
        with recentered_bmesh(work_bm):
            ok_qw, qw_reason = _try_quadwild_backend(work_bm, exe_raw)
        if not ok_qw or not work_bm.faces:
            warnings.append(f"QuadWild unavailable/failed ({qw_reason}); falling back to QuadriFlow.")
            return (None, None, 0, warnings, uv_warnings)

        projected, uv_warnings = _project_relax_and_transfer(
            work_bm,
            ref_mesh,
            cand_mesh,
            cfg=cfg,
            do_project=do_project,
            relax_poles=True,
            preserve_sharp=True,
        )
        if not _bmesh_bounds_within_pad(in_bm, work_bm, max(diag, 1e-12)):
            warnings.append("QuadWild output contains non-finite or exploded vertices; falling back.")
            return (None, None, 0, warnings, uv_warnings)

        face_cap = compute_output_face_cap(input_tris, target_quads)
        metrics = measure_mesh_topology(cand_mesh, ref_mesh=ref_mesh, face_cap=face_cap)
        if bnd_before > 0 and metrics.boundary_edges == 0:
            warnings.append(
                f"QuadWild capped open boundary ({bnd_before} edges); falling back to QuadriFlow."
            )
            return (None, None, 0, warnings, uv_warnings)
        if not metrics.output_face_cap_ok or metrics.face_count == 0:
            warnings.append("QuadWild output exceeded safety face cap; falling back to QuadriFlow.")
            return (None, None, 0, warnings, uv_warnings)
        if not math.isfinite(metrics.max_error_pct) or metrics.max_error_pct > cfg.max_deviation_pct:
            warnings.append(
                f"QuadWild deviation {metrics.max_error_pct:.2f}% exceeds {cfg.max_deviation_pct:.2f}%; falling back."
            )
            return (None, None, 0, warnings, uv_warnings)

        keep_cand = True
        return (cand_mesh, metrics, projected, warnings, uv_warnings)
    finally:
        if in_bm is not None:
            in_bm.free()
        if work_bm is not None:
            work_bm.free()
        if not keep_cand:
            _remove_temp_mesh(cand_mesh)


def _run_quadriflow_clean_quads(
    context: bpy.types.Context,
    src_mesh: bpy.types.Mesh,
    ref_mesh: bpy.types.Mesh,
    *,
    target_quads: int,
    input_tris: int,
    bnd_before: int,
    cfg: RearrangeConfig,
    do_project: bool,
) -> tuple[bpy.types.Mesh | None, TopologyMetrics | None, int, list[str], list[str]]:
    """Run QuadriFlow(preserve_sharp=True, preserve_boundary=True) + safe projection."""
    warnings: list[str] = []
    uv_warnings: list[str] = []
    in_bm: bmesh.types.BMesh | None = None
    work_bm: bmesh.types.BMesh | None = None
    cand_bm: bmesh.types.BMesh | None = None
    tmp_mesh = bpy.data.meshes.new("_PolyGone_Rearrange_QF_Tmp")
    cand_mesh = bpy.data.meshes.new("_PolyGone_Rearrange_QF_Cand")
    tmp_obj: bpy.types.Object | None = None
    keep_cand = False
    try:
        work_bm, diag = _prepare_bmesh_for_quadriflow(
            src_mesh,
            preserve_sharp=True,
            crease_angle_rad=cfg.crease_angle_rad,
        )
        if not work_bm.faces:
            warnings.append("Mesh has no non-degenerate faces for QuadriFlow.")
            return (None, None, 0, warnings, uv_warnings)

        in_bm = work_bm.copy()
        with recentered_bmesh(work_bm):
            work_bm.to_mesh(tmp_mesh)
            tmp_mesh.update()
            tmp_obj = _make_temp_object(context, "_PolyGone_Rearrange_QF_Tmp", tmp_mesh)
            ok, reason = _run_quadriflow_op(
                context,
                tmp_obj,
                target_faces=target_quads,
                preserve_sharp=True,
                preserve_boundary=True,
                smooth_normals=False,
                seed=0,
            )
            if not ok:
                warnings.append(reason)
                return (None, None, 0, warnings, uv_warnings)
            work_bm.clear()
            work_bm.from_mesh(tmp_obj.data)

        cand_bm = work_bm
        if not _bmesh_bounds_within_pad(in_bm, cand_bm, max(diag, 1e-12)):
            warnings.append("QuadriFlow output exploded outside input bounding box; keeping original.")
            return (None, None, 0, warnings, uv_warnings)

        bnd_after_qf = sum(1 for e in cand_bm.edges if len(e.link_faces) == 1)
        if bnd_before > 0 and bnd_after_qf == 0:
            warnings.append(
                f"QuadriFlow capped open boundary ({bnd_before} edges); keeping original mesh."
            )
            return (None, None, 0, warnings, uv_warnings)

        projected, uv_warnings = _project_relax_and_transfer(
            cand_bm,
            ref_mesh,
            cand_mesh,
            cfg=cfg,
            do_project=do_project,
            relax_poles=True,
            preserve_sharp=True,
        )

        face_cap = compute_output_face_cap(input_tris, target_quads)
        metrics = measure_mesh_topology(
            cand_mesh,
            ref_mesh=ref_mesh,
            face_cap=face_cap,
        )
        if metrics.face_count == 0:
            warnings.append("QuadriFlow produced an empty mesh; keeping original.")
            return (None, None, 0, warnings, uv_warnings)
        if bnd_before > 0 and metrics.boundary_edges == 0:
            warnings.append(
                f"Open boundary ({bnd_before} edges) was capped shut; keeping original mesh."
            )
            return (None, None, 0, warnings, uv_warnings)
        if not metrics.output_face_cap_ok:
            warnings.append(
                f"QuadriFlow output ({metrics.face_count} faces) exceeded safety cap ({face_cap}); keeping original."
            )
            return (None, None, 0, warnings, uv_warnings)
        if not math.isfinite(metrics.max_error_pct):
            warnings.append("QuadriFlow produced non-finite deviation; keeping original.")
            return (None, None, 0, warnings, uv_warnings)
        if metrics.max_error_pct > cfg.max_deviation_pct:
            warnings.append(
                f"QuadriFlow max deviation {metrics.max_error_pct:.2f}% exceeds limit "
                f"{cfg.max_deviation_pct:.2f}%; keeping original mesh."
            )
            return (None, None, 0, warnings, uv_warnings)

        keep_cand = True
        return (cand_mesh, metrics, projected, warnings, uv_warnings)
    finally:
        _remove_temp_object(tmp_obj, remove_mesh=False)
        _remove_temp_mesh(tmp_mesh)
        if not keep_cand:
            _remove_temp_mesh(cand_mesh)
        if in_bm is not None:
            in_bm.free()
        if work_bm is not None:
            work_bm.free()


def _run_rebuild_flat(
    context: bpy.types.Context,
    src_mesh: bpy.types.Mesh,
    ref_mesh: bpy.types.Mesh,
    *,
    bnd_before: int,
    cfg: RearrangeConfig,
) -> tuple[bpy.types.Mesh | None, TopologyMetrics | None, list[str]]:
    """Run C++ ``DECIMATE(DISSOLVE)`` preserving sharp edges, seams, materials, and flat drift."""
    warnings: list[str] = []
    tmp_mesh = src_mesh.copy()
    tmp_mesh.name = "_PolyGone_Rearrange_Flat_Tmp"
    tmp_obj: bpy.types.Object | None = None
    cand_mesh: bpy.types.Mesh | None = None
    keep_cand = False
    try:
        tmp_obj = _make_temp_object(context, "_PolyGone_Rearrange_Flat_Tmp", tmp_mesh)
        mod = tmp_obj.modifiers.new(name="PG_Rearrange_Dissolve", type="DECIMATE")
        mod.decimate_type = "DISSOLVE"
        mod.angle_limit = max(0.0, float(cfg.planar_angle_rad))
        mod.delimit = {"SHARP", "SEAM", "MATERIAL"}
        if hasattr(mod, "use_dissolve_boundaries"):
            mod.use_dissolve_boundaries = False

        depsgraph = context.evaluated_depsgraph_get()
        depsgraph.update()
        eval_obj = tmp_obj.evaluated_get(depsgraph)
        cand_mesh = bpy.data.meshes.new_from_object(
            eval_obj,
            preserve_all_data_layers=True,
            depsgraph=depsgraph,
        )
        cand_mesh.name = "_PolyGone_Rearrange_Flat_Cand"
        if mod.name in tmp_obj.modifiers:
            tmp_obj.modifiers.remove(mod)

        if len(cand_mesh.polygons) == 0:
            warnings.append("Planar dissolve produced zero faces; keeping original mesh.")
            return (None, None, warnings)

        metrics = measure_mesh_topology(cand_mesh, ref_mesh=ref_mesh)
        if bnd_before > 0 and metrics.boundary_edges == 0:
            warnings.append(
                f"Planar dissolve capped open boundary ({bnd_before} edges); keeping original mesh."
            )
            return (None, None, warnings)
        if not math.isfinite(metrics.max_error_pct) or metrics.max_error_pct > cfg.max_deviation_pct:
            warnings.append(
                f"Planar dissolve deviation {metrics.max_error_pct:.2f}% exceeds limit "
                f"{cfg.max_deviation_pct:.2f}%; keeping original mesh."
            )
            return (None, None, warnings)

        keep_cand = True
        return (cand_mesh, metrics, warnings)
    except Exception as exc:
        warnings.append(f"Planar dissolve failed ({type(exc).__name__}: {exc}).")
        return (None, None, warnings)
    finally:
        _remove_temp_object(tmp_obj, remove_mesh=False)
        _remove_temp_mesh(tmp_mesh)
        if not keep_cand:
            _remove_temp_mesh(cand_mesh)


def _run_smooth_reflow(
    context: bpy.types.Context,
    src_mesh: bpy.types.Mesh,
    ref_mesh: bpy.types.Mesh,
    *,
    target_quads: int,
    input_tris: int,
    bnd_before: int,
    cfg: RearrangeConfig,
    do_project: bool,
) -> tuple[bpy.types.Mesh | None, TopologyMetrics | None, int, list[str], list[str]]:
    """Run Voxel Remesh -> gentle Smooth -> QuadriFlow(smooth_normals=True) -> safe project."""
    warnings: list[str] = []
    uv_warnings: list[str] = []
    work_bm: bmesh.types.BMesh | None = None
    in_bm: bmesh.types.BMesh | None = None
    tmp_mesh = bpy.data.meshes.new("_PolyGone_Rearrange_Vox_Tmp")
    cand_mesh = bpy.data.meshes.new("_PolyGone_Rearrange_Vox_Cand")
    tmp_obj: bpy.types.Object | None = None
    keep_cand = False
    try:
        work_bm = bmesh.new()
        work_bm.from_mesh(src_mesh)
        if not work_bm.faces:
            warnings.append("Mesh has no faces for SMOOTH_REFLOW.")
            return (None, None, 0, warnings, uv_warnings)
        diag = bmesh_bbox_diag(work_bm)
        if diag <= 1e-12:
            warnings.append("Mesh bounding box is degenerate; cannot voxelize.")
            return (None, None, 0, warnings, uv_warnings)

        in_bm = work_bm.copy()
        with recentered_bmesh(work_bm):
            local_diag = bmesh_bbox_diag(work_bm)
            voxel_size = max(
                local_diag / 128.0,
                local_diag / max(24.0, math.sqrt(max(16, target_quads)) * 3.5),
            )
            work_bm.to_mesh(tmp_mesh)
            tmp_mesh.remesh_voxel_size = float(max(1e-6, voxel_size))
            tmp_mesh.update()
            tmp_obj = _make_temp_object(context, "_PolyGone_Rearrange_Vox_Tmp", tmp_mesh)

            with context.temp_override(**_build_override_ctx(tmp_obj)):
                vox_res = bpy.ops.object.voxel_remesh()
            if vox_res != {"FINISHED"} or len(tmp_obj.data.polygons) == 0:
                warnings.append(f"Voxel remesh returned {vox_res} with empty output.")
                return (None, None, 0, warnings, uv_warnings)

            vox_bm = bmesh.new()
            try:
                vox_bm.from_mesh(tmp_obj.data)
                if vox_bm.verts:
                    for _ in range(_SMOOTH_REFLOW_ITERATIONS):
                        bmesh.ops.smooth_vert(
                            vox_bm,
                            verts=vox_bm.verts[:],
                            factor=_SMOOTH_REFLOW_FACTOR,
                            use_axis_x=True,
                            use_axis_y=True,
                            use_axis_z=True,
                        )
                    if vox_bm.faces:
                        bmesh.ops.recalc_face_normals(vox_bm, faces=vox_bm.faces[:])
                        vox_bm.normal_update()
                vox_bm.to_mesh(tmp_obj.data)
                tmp_obj.data.update()
            finally:
                vox_bm.free()

            ok_qf, qf_reason = _run_quadriflow_op(
                context,
                tmp_obj,
                target_faces=target_quads,
                preserve_sharp=False,
                preserve_boundary=False,
                smooth_normals=True,
                seed=0,
            )
            if not ok_qf:
                warnings.append(f"SMOOTH_REFLOW QuadriFlow failed: {qf_reason}")
                return (None, None, 0, warnings, uv_warnings)

            work_bm.clear()
            work_bm.from_mesh(tmp_obj.data)

        if not _bmesh_bounds_within_pad(in_bm, work_bm, max(diag, 1e-12)):
            warnings.append("SMOOTH_REFLOW output exploded outside input bounding box.")
            return (None, None, 0, warnings, uv_warnings)

        projected, uv_warnings = _project_relax_and_transfer(
            work_bm,
            ref_mesh,
            cand_mesh,
            cfg=cfg,
            do_project=do_project,
            relax_poles=True,
            preserve_sharp=False,
        )

        face_cap = compute_output_face_cap(input_tris, target_quads)
        metrics = measure_mesh_topology(
            cand_mesh,
            ref_mesh=ref_mesh,
            face_cap=face_cap,
        )
        if metrics.face_count == 0 or not metrics.output_face_cap_ok:
            warnings.append(
                f"SMOOTH_REFLOW output invalid (faces={metrics.face_count}, cap={face_cap})."
            )
            return (None, None, 0, warnings, uv_warnings)
        if bnd_before > 0 and metrics.boundary_edges == 0 and not cfg.allow_open_cut_voxel:
            warnings.append(
                f"SMOOTH_REFLOW capped open boundary ({bnd_before} edges); keeping original mesh."
            )
            return (None, None, 0, warnings, uv_warnings)
        if not math.isfinite(metrics.max_error_pct) or metrics.max_error_pct > cfg.max_deviation_pct:
            warnings.append(
                f"SMOOTH_REFLOW max deviation {metrics.max_error_pct:.2f}% exceeds limit "
                f"{cfg.max_deviation_pct:.2f}%; keeping original mesh."
            )
            return (None, None, 0, warnings, uv_warnings)

        keep_cand = True
        return (cand_mesh, metrics, projected, warnings, uv_warnings)
    except Exception as exc:
        warnings.append(f"SMOOTH_REFLOW failed ({type(exc).__name__}: {exc}).")
        return (None, None, 0, warnings, uv_warnings)
    finally:
        _remove_temp_object(tmp_obj, remove_mesh=False)
        _remove_temp_mesh(tmp_mesh)
        if not keep_cand:
            _remove_temp_mesh(cand_mesh)
        if in_bm is not None:
            in_bm.free()
        if work_bm is not None:
            work_bm.free()


def _find_damage(
    cand_mesh: bpy.types.Mesh,
    originals: list[bpy.types.Mesh],
    max_error_pct: float,
    max_tris: int,
) -> str:
    """Return why ``cand_mesh`` must not be used, or an empty string if it matches an original.

    New faces may follow either the current model or the more detailed backup it was made from.
    """
    reason = ""
    ref_bm, cand_bm = bmesh.new(), bmesh.new()
    try:
        cand_bm.from_mesh(cand_mesh)
        for original in originals:
            ref_bm.clear()
            ref_bm.from_mesh(original)
            verdict = evaluate_result(ref_bm, cand_bm, max_error_pct, max_tris)
            if verdict.ok:
                return ""
            reason = reason or verdict.reasons[0]
    finally:
        ref_bm.free()
        cand_bm.free()
    return reason


def _commit_candidate_mesh(
    obj: bpy.types.Object,
    cand_mesh: bpy.types.Mesh,
    max_error_pct: float,
) -> tuple[list[str], list[str]]:
    """Replace the mesh of ``obj`` with ``cand_mesh``; return ``(refusal reasons, warnings)``."""
    if has_carry_over_data(obj):
        bm = bmesh.new()
        try:
            bm.from_mesh(cand_mesh)
            plan = plan_carry_over(obj, bm, max_error_pct)
            if plan is not None and plan.reasons:
                return (plan.reasons, plan.warnings)
            write_mesh_with_carry_over(obj, bm, plan)
        finally:
            bm.free()
        _remove_temp_mesh(cand_mesh)
        return ([], plan.warnings if plan is not None else [])

    with temporary_object_mode(obj):
        ensure_single_user_mesh(obj)
        old_mesh = obj.data
        target_name = old_mesh.name if old_mesh is not None else f"{obj.name}_Mesh"
        obj.data = cand_mesh
        if old_mesh is not None and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh, do_unlink=True)
        cand_mesh.name = target_name
    return ([], [])


def rearrange_mesh_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    config: RearrangeConfig | None = None,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
) -> RearrangeReport:
    """Rearrange topology on ``obj`` atomically with backup projection and open-cut guards."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        obj_type = getattr(obj, "type", type(obj).__name__)
        raise TypeError(f"Expected MESH object, got {obj_type!r}")

    cfg = config or RearrangeConfig()
    mode_req = (cfg.mode or "CLEAN_QUADS").upper().strip()
    if mode_req not in VALID_REARRANGE_MODES:
        raise ValueError(
            f"Unsupported rearrange mode {cfg.mode!r}; expected one of {VALID_REARRANGE_MODES}."
        )

    warnings: list[str] = []
    uv_warnings: list[str] = []
    cur_ref_mesh: bpy.types.Mesh | None = None
    backup_ref_mesh: bpy.types.Mesh | None = None
    light_mesh: bpy.types.Mesh | None = None
    cand_mesh: bpy.types.Mesh | None = None
    committed = False

    try:
        _emit_progress(progress_cb, 0.05, "Analyzing topology")
        if obj.mode == "EDIT":
            obj.update_from_editmode()

        cur_ref_mesh = obj.data.copy()
        cur_ref_mesh.name = "_PolyGone_Rearrange_CurRef"

        owned_backup = _get_owned_backup_safe(obj)
        use_backup_ref = bool(cfg.project_to_backup and owned_backup is not None)
        if cfg.project_to_backup and owned_backup is None:
            warnings.append(_MISSING_BACKUP_WARNING)

        if use_backup_ref and owned_backup is not None and owned_backup.data is not None:
            backup_ref_mesh = owned_backup.data.copy()
            backup_ref_mesh.name = "_PolyGone_Rearrange_BackupRef"
            ref_mesh = backup_ref_mesh
        else:
            ref_mesh = cur_ref_mesh

        before_metrics = measure_mesh_topology(cur_ref_mesh, ref_mesh=ref_mesh)
        if len(cur_ref_mesh.polygons) == 0:
            warnings.append("Mesh has zero polygons; nothing to rearrange.")
            _emit_progress(progress_cb, 1.0, "Done")
            return RearrangeReport(
                object_name=obj.name,
                mode_used=mode_req,
                backend_used="NONE",
                before_metrics=before_metrics,
                after_metrics=before_metrics,
                used_backup_ref=use_backup_ref,
                projected_verts=0,
                warnings=tuple(warnings),
                uv_warnings=(),
                success=False,
            )

        has_open_cut = bool(_get_obj_prop(obj, OPEN_CUT_PROP_KEY, False))
        bnd_before = before_metrics.boundary_edges
        input_tris = _count_mesh_tris(cur_ref_mesh)
        target_quads = _resolve_target_quads(cur_ref_mesh, cfg.target_faces)

        mode_used = mode_req
        if mode_used == "SMOOTH_REFLOW" and not cfg.allow_open_cut_voxel:
            if has_open_cut:
                warnings.append(
                    "Blocked voxelization in SMOOTH_REFLOW on open-cut chunk "
                    f"({OPEN_CUT_PROP_KEY}=True); falling back to CLEAN_QUADS to preserve open borders."
                )
                mode_used = "CLEAN_QUADS"
            elif bnd_before > 0:
                warnings.append(
                    f"Open boundary detected ({bnd_before} edges); blocking voxelization "
                    "in SMOOTH_REFLOW and falling back to boundary-preserving CLEAN_QUADS."
                )
                mode_used = "CLEAN_QUADS"

        backend_used = "NONE"
        projected_verts = 0
        after_metrics: TopologyMetrics | None = None

        if mode_used == "REBUILD_FLAT":
            _emit_progress(progress_cb, 0.35, "Dissolving flat panels")
            cand_mesh, after_metrics, mode_warnings = _run_rebuild_flat(
                context,
                cur_ref_mesh,
                ref_mesh,
                bnd_before=bnd_before,
                cfg=cfg,
            )
            warnings.extend(mode_warnings)
            if cand_mesh is not None:
                backend_used = "DECIMATE_DISSOLVE"

        elif mode_used == "SMOOTH_REFLOW":
            _emit_progress(progress_cb, 0.25, "Voxelizing and reflowing quads")
            cand_mesh, after_metrics, projected_verts, mode_warnings, mode_uv_w = (
                _run_smooth_reflow(
                    context,
                    cur_ref_mesh,
                    ref_mesh,
                    target_quads=target_quads,
                    input_tris=input_tris,
                    bnd_before=bnd_before,
                    cfg=cfg,
                    do_project=use_backup_ref,
                )
            )
            warnings.extend(mode_warnings)
            uv_warnings.extend(mode_uv_w)
            if cand_mesh is not None:
                backend_used = "VOXEL_SMOOTH_QUADRIFLOW"
            else:
                warnings.append("SMOOTH_REFLOW failed; falling back to CLEAN_QUADS.")
                mode_used = "CLEAN_QUADS"

        is_dense = input_tris > _MAX_QUADLOOM_INPUT_TRIS
        if mode_used == "CLEAN_QUADS" and cand_mesh is None:
            if cfg.use_quadloom:
                _emit_progress(progress_cb, 0.30, "Trying QuadLoom solver")
                if is_dense:
                    light_mesh = _lighter_copy(context, cur_ref_mesh, _MAX_QUADLOOM_INPUT_TRIS)
                ql_mesh, ql_metrics, ql_w, ql_uv_w = _try_quadloom_candidate(
                    light_mesh or cur_ref_mesh,
                    ref_mesh,
                    target_quads=target_quads,
                    input_tris=input_tris,
                    bnd_before=bnd_before,
                    cfg=cfg,
                )
                warnings.extend(ql_w)
                uv_warnings.extend(ql_uv_w)
                if ql_mesh is not None and ql_metrics is not None:
                    cand_mesh = ql_mesh
                    after_metrics = ql_metrics
                    backend_used = "QUADLOOM"

            if cand_mesh is None and cfg.quadwild_executable.strip():
                _emit_progress(progress_cb, 0.45, "Trying QuadWild CLI solver")
                qw_mesh, qw_metrics, qw_proj, qw_w, qw_uv_w = _try_quadwild_candidate(
                    cur_ref_mesh,
                    ref_mesh,
                    input_tris=input_tris,
                    target_quads=target_quads,
                    bnd_before=bnd_before,
                    cfg=cfg,
                    do_project=use_backup_ref,
                )
                warnings.extend(qw_w)
                uv_warnings.extend(qw_uv_w)
                if qw_mesh is not None and qw_metrics is not None:
                    cand_mesh = qw_mesh
                    after_metrics = qw_metrics
                    projected_verts = qw_proj
                    backend_used = "QUADWILD"

            if cand_mesh is None or (
                backend_used == "QUADLOOM"
                and not is_dense  # Comparing would take minutes.
                and after_metrics is not None
                and after_metrics.val4_ratio is not None
                and (after_metrics.val4_ratio < 0.90 or after_metrics.pole_6p > 0)
            ):
                _emit_progress(progress_cb, 0.55, "Running QuadriFlow + safe projection")
                qf_mesh, qf_metrics, qf_proj, qf_w, qf_uv_w = _run_quadriflow_clean_quads(
                    context,
                    cur_ref_mesh,
                    ref_mesh,
                    target_quads=target_quads,
                    input_tris=input_tris,
                    bnd_before=bnd_before,
                    cfg=cfg,
                    do_project=use_backup_ref,
                )
                if qf_mesh is not None and qf_metrics is not None:
                    if cand_mesh is None or after_metrics is None:
                        warnings.extend(qf_w)
                        uv_warnings.extend(qf_uv_w)
                        cand_mesh = qf_mesh
                        after_metrics = qf_metrics
                        projected_verts = qf_proj
                        backend_used = "QUADRIFLOW"
                    else:
                        ql_score = (
                            after_metrics.quad_ratio >= 0.90,
                            1.0 if after_metrics.val4_ratio is None else float(after_metrics.val4_ratio),
                            -int(after_metrics.pole_6p),
                            -float(after_metrics.max_error_pct),
                        )
                        qf_score = (
                            qf_metrics.quad_ratio >= 0.90,
                            1.0 if qf_metrics.val4_ratio is None else float(qf_metrics.val4_ratio),
                            -int(qf_metrics.pole_6p),
                            -float(qf_metrics.max_error_pct),
                        )
                        if qf_score > ql_score:
                            _remove_temp_mesh(cand_mesh)
                            uv_warnings = list(qf_uv_w)
                            warnings.append(
                                "QuadriFlow produced higher topology regularity than QuadLoom "
                                f"(val4 {100.0 * (qf_metrics.val4_ratio or 0.0):.1f}% vs "
                                f"{100.0 * (after_metrics.val4_ratio or 0.0):.1f}%, "
                                f"pole6+ {qf_metrics.pole_6p} vs {after_metrics.pole_6p}); "
                                "using QuadriFlow."
                            )
                            cand_mesh = qf_mesh
                            after_metrics = qf_metrics
                            projected_verts = qf_proj
                            backend_used = "QUADRIFLOW"
                        else:
                            _remove_temp_mesh(qf_mesh)
                elif cand_mesh is None:
                    warnings.extend(qf_w)
                    uv_warnings.extend(qf_uv_w)

        if cand_mesh is None or after_metrics is None:
            _emit_progress(progress_cb, 1.0, "Kept original mesh")
            return RearrangeReport(
                object_name=obj.name,
                mode_used=mode_used,
                backend_used="NONE",
                before_metrics=before_metrics,
                after_metrics=before_metrics,
                used_backup_ref=use_backup_ref,
                projected_verts=0,
                warnings=tuple(warnings),
                uv_warnings=tuple(uv_warnings),
                success=False,
            )

        _emit_progress(progress_cb, 0.90, "Committing rearranged mesh")
        reasons: list[str] = []
        max_tris = max(int(input_tris * _MAX_GROWTH), cfg.target_faces * 4)
        if _count_mesh_tris(cand_mesh) > max_tris:
            reasons = ["It is too simple to rebuild without adding many faces"]
        elif mode_used == "CLEAN_QUADS":
            originals = [cur_ref_mesh] if backup_ref_mesh is None else [cur_ref_mesh, backup_ref_mesh]
            damage = _find_damage(cand_mesh, originals, cfg.max_deviation_pct, max_tris)
            reasons = [damage] if damage else []
        if not reasons:
            reasons, carry_warnings = _commit_candidate_mesh(obj, cand_mesh, cfg.max_deviation_pct)
            warnings.extend(carry_warnings)
        if reasons:
            warnings.append(f"{obj.name} was not changed. {reasons[0]}")
            return RearrangeReport(
                object_name=obj.name,
                mode_used=mode_used,
                backend_used="NONE",
                before_metrics=before_metrics,
                after_metrics=before_metrics,
                used_backup_ref=use_backup_ref,
                projected_verts=0,
                warnings=tuple(warnings),
                uv_warnings=tuple(uv_warnings),
                success=False,
            )
        committed = True

        _emit_progress(progress_cb, 1.0, "Done")
        return RearrangeReport(
            object_name=obj.name,
            mode_used=mode_used,
            backend_used=backend_used,
            before_metrics=before_metrics,
            after_metrics=after_metrics,
            used_backup_ref=use_backup_ref,
            projected_verts=projected_verts,
            warnings=tuple(warnings),
            uv_warnings=tuple(uv_warnings),
            success=True,
        )
    finally:
        if not committed:
            _remove_temp_mesh(cand_mesh)
        _remove_temp_mesh(cur_ref_mesh)
        _remove_temp_mesh(light_mesh)
        _remove_temp_mesh(backup_ref_mesh)


__all__ = [
    "OPEN_CUT_PROP_KEY",
    "RearrangeConfig",
    "RearrangeReport",
    "VALID_REARRANGE_MODES",
    "rearrange_mesh_object",
]

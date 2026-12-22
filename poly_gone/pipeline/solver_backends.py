"""Organic quad-remesh solver backends: optional QuadWild CLI, QuadriFlow, and fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import tempfile

import bmesh
import bpy

from ..core._mesh_utils import (
    bmesh_bbox_diag,
    face_area_epsilon,
    recentered_bmesh,
    transfer_material_indices,
)
from ..core.simplify import SimplifyConfig, simplify_bmesh


@dataclass(frozen=True, slots=True)
class OrganicSolverConfig:
    """Configuration for organic field-aligned quad remeshing backends."""

    target_faces: int = 5000
    preserve_sharp: bool = True
    preserve_boundary: bool = True
    seed: int = 0
    quadwild_executable: str = ""


@dataclass(frozen=True, slots=True)
class OrganicSolverResult:
    """Outcome summary from an organic quad remeshing backend pass."""

    backend_used: str
    success: bool
    final_faces: int
    fallback_reason: str


def _write_bmesh_obj(bm: bmesh.types.BMesh, path: Path) -> None:
    """Export ``bm`` vertices and faces to a Wavefront OBJ file."""
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    lines: list[str] = ["# Poly Gone temporary mesh\n"]
    for v in bm.verts:
        lines.append(f"v {v.co.x:.9g} {v.co.y:.9g} {v.co.z:.9g}\n")
    for f in bm.faces:
        if len(f.verts) >= 3:
            indices = " ".join(str(v.index + 1) for v in f.verts)
            lines.append(f"f {indices}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _load_obj_into_bmesh(path: Path, dst_bm: bmesh.types.BMesh) -> bool:
    """Parse vertices and faces from ``path`` into a temporary BMesh and copy on success."""
    tmp = bmesh.new()
    try:
        verts: list[bmesh.types.BMVert] = []
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("v "):
                    parts = line.split()
                    if len(parts) >= 4:
                        verts.append(
                            tmp.verts.new((float(parts[1]), float(parts[2]), float(parts[3])))
                        )
                elif line.startswith("f "):
                    parts = line.split()[1:]
                    if len(parts) < 3:
                        continue
                    face_verts: list[bmesh.types.BMVert] = []
                    n_verts = len(verts)
                    valid = True
                    for token in parts:
                        v_tok = token.split("/")[0]
                        if not v_tok:
                            valid = False
                            break
                        idx = int(v_tok)
                        resolved = (idx - 1) if idx > 0 else (n_verts + idx)
                        if not (0 <= resolved < n_verts):
                            valid = False
                            break
                        face_verts.append(verts[resolved])
                    if valid and len(face_verts) >= 3:
                        try:
                            tmp.faces.new(face_verts)
                        except ValueError:
                            pass
        if not tmp.faces:
            return False

        dst_bm.clear()
        vert_map: dict[int, bmesh.types.BMVert] = {}
        tmp.verts.ensure_lookup_table()
        tmp.verts.index_update()
        for v in tmp.verts:
            vert_map[v.index] = dst_bm.verts.new(v.co)
        for f in tmp.faces:
            try:
                dst_bm.faces.new([vert_map[v.index] for v in f.verts])
            except ValueError:
                pass
        return len(dst_bm.faces) > 0
    except (OSError, ValueError):
        return False
    finally:
        tmp.free()


def _try_quadwild_backend(
    bm: bmesh.types.BMesh,
    exe_raw: str,
) -> tuple[bool, str]:
    """Attempt external QuadWild CLI remeshing in a temp directory.

    Returns ``(succeeded, error_reason)``.
    """
    resolved = Path(bpy.path.abspath(exe_raw)) if exe_raw.startswith("//") else Path(exe_raw)
    if not resolved.is_file():
        return (False, f"QuadWild executable not found: {exe_raw}")

    work_bm = bm.copy()
    try:
        if work_bm.faces:
            bmesh.ops.triangulate(work_bm, faces=work_bm.faces[:])
        with tempfile.TemporaryDirectory(prefix="poly_gone_quadwild_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            in_obj = tmp_path / "input.obj"
            _write_bmesh_obj(work_bm, in_obj)

            try:
                proc = subprocess.run(
                    [str(resolved), str(in_obj)],
                    cwd=str(tmp_path),
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return (False, f"QuadWild invocation failed: {exc}")

            if proc.returncode != 0:
                return (False, f"QuadWild exited with status {proc.returncode}")

            candidates = [
                p
                for p in tmp_path.glob("*.obj")
                if p.resolve() != in_obj.resolve() and p.is_file()
            ]
            if not candidates:
                return (False, "QuadWild produced no output OBJ file")

            candidates.sort(
                key=lambda p: (
                    0 if ("rem" in p.stem.lower() or "quad" in p.stem.lower()) else 1,
                    -p.stat().st_mtime,
                )
            )
            for out_obj in candidates:
                if _load_obj_into_bmesh(out_obj, bm):
                    return (True, "")

            return (False, "QuadWild output OBJ contained zero valid faces")
    finally:
        work_bm.free()


def _prepare_quadriflow_input(bm: bmesh.types.BMesh, diag: float) -> bmesh.types.BMesh:
    """Create a triangulated, consistently oriented copy of ``bm`` for QuadriFlow."""
    work_bm = bm.copy()
    area_eps = face_area_epsilon(diag)
    degen = [f for f in work_bm.faces if len(f.verts) < 3 or f.calc_area() <= area_eps]
    if degen:
        bmesh.ops.delete(work_bm, geom=degen, context="FACES")
    loose = [v for v in work_bm.verts if len(v.link_edges) == 0]
    if loose:
        bmesh.ops.delete(work_bm, geom=loose, context="VERTS")
    if work_bm.faces:
        bmesh.ops.triangulate(work_bm, faces=work_bm.faces[:])
        bmesh.ops.recalc_face_normals(work_bm, faces=work_bm.faces[:])
    return work_bm


def _run_quadriflow_on_object(
    tmp_obj: bpy.types.Object,
    target_faces: int,
    preserve_sharp: bool,
    preserve_boundary: bool,
    seed: int,
) -> tuple[bool, str]:
    """Run ``bpy.ops.object.quadriflow_remesh`` via temp_override in OBJECT mode."""
    override_ctx = {
        "object": tmp_obj,
        "active_object": tmp_obj,
        "selected_objects": [tmp_obj],
        "selected_editable_objects": [tmp_obj],
    }
    try:
        with bpy.context.temp_override(**override_ctx):
            if not bpy.ops.object.quadriflow_remesh.poll():
                return (False, "quadriflow_remesh poll() returned False")
            res = bpy.ops.object.quadriflow_remesh(
                mode="FACES",
                target_faces=max(4, int(target_faces)),
                use_preserve_sharp=bool(preserve_sharp),
                use_preserve_boundary=bool(preserve_boundary),
                seed=int(seed),
            )
    except Exception as exc:
        return (False, f"QuadriFlow error: {exc}")

    if res != {"FINISHED"} or len(tmp_obj.data.polygons) == 0:
        return (False, f"QuadriFlow returned {res} with {len(tmp_obj.data.polygons)} faces")
    return (True, "")


def _quadriflow_bounds_valid(in_bm: bmesh.types.BMesh, out_mesh: bpy.types.Mesh, diag: float) -> bool:
    """Reject exploded QuadriFlow outputs (e.g. open flat planes shooting far out of bounds)."""
    if not in_bm.verts or not out_mesh.vertices:
        return False
    in_coords = [v.co for v in in_bm.verts]
    in_min = (min(c.x for c in in_coords), min(c.y for c in in_coords), min(c.z for c in in_coords))
    in_max = (max(c.x for c in in_coords), max(c.y for c in in_coords), max(c.z for c in in_coords))
    pad = max(1e-6, diag * 0.75)

    out_coords = [v.co for v in out_mesh.vertices]
    out_min = (min(c.x for c in out_coords), min(c.y for c in out_coords), min(c.z for c in out_coords))
    out_max = (max(c.x for c in out_coords), max(c.y for c in out_coords), max(c.z for c in out_coords))

    for axis in range(3):
        if out_min[axis] < in_min[axis] - pad or out_max[axis] > in_max[axis] + pad:
            return False
    return True


def _try_quadriflow_backend(
    bm: bmesh.types.BMesh,
    config: OrganicSolverConfig,
    diag: float,
    allow_voxel_fallback: bool = True,
) -> tuple[str, str]:
    """Run Blender's QuadriFlow (and optional Voxel+QuadriFlow on closed solids).

    Returns ``(backend_name_or_empty, failure_reason)``.
    """
    work_bm = _prepare_quadriflow_input(bm, diag=diag)
    if not work_bm.faces:
        work_bm.free()
        return ("", "Empty mesh after pre-triangulation")

    tmp_mesh = bpy.data.meshes.new("_PolyGone_QuadriFlow_Tmp")
    tmp_obj = bpy.data.objects.new("_PolyGone_QuadriFlow_Tmp", tmp_mesh)
    try:
        work_bm.to_mesh(tmp_mesh)
        bpy.context.scene.collection.objects.link(tmp_obj)

        ok, reason = _run_quadriflow_on_object(
            tmp_obj,
            target_faces=config.target_faces,
            preserve_sharp=config.preserve_sharp,
            preserve_boundary=config.preserve_boundary,
            seed=config.seed,
        )
        if ok and _quadriflow_bounds_valid(work_bm, tmp_obj.data, diag=diag):
            bm.clear()
            bm.from_mesh(tmp_obj.data)
            return ("QUADRIFLOW", "")
        if ok:
            reason = "QuadriFlow output exploded outside input bounding box"

        # On closed non-manifold solids, voxel remesh + QuadriFlow can recover a clean quad cage.
        has_boundary = any(e.is_boundary for e in work_bm.edges)
        if allow_voxel_fallback and not has_boundary and diag > 1e-12:
            work_bm.to_mesh(tmp_mesh)
            voxel_size = max(
                diag / 64.0,
                diag / max(16.0, math.sqrt(max(4, config.target_faces)) * 3.0),
            )
            tmp_mesh.remesh_voxel_size = float(voxel_size)
            override_ctx = {
                "object": tmp_obj,
                "active_object": tmp_obj,
                "selected_objects": [tmp_obj],
                "selected_editable_objects": [tmp_obj],
            }
            try:
                with bpy.context.temp_override(**override_ctx):
                    vox_res = bpy.ops.object.voxel_remesh()
                if vox_res == {"FINISHED"} and len(tmp_obj.data.polygons) > 0:
                    ok_vox, reason_vox = _run_quadriflow_on_object(
                        tmp_obj,
                        target_faces=config.target_faces,
                        preserve_sharp=False,
                        preserve_boundary=False,
                        seed=config.seed,
                    )
                    if ok_vox:
                        bm.clear()
                        bm.from_mesh(tmp_obj.data)
                        return ("VOXEL_QUADRIFLOW", reason)
                    reason = f"{reason}; Voxel+QuadriFlow failed: {reason_vox}"
            except Exception as exc:
                reason = f"{reason}; Voxel+QuadriFlow error: {exc}"

        return ("", reason)
    finally:
        work_bm.free()
        bpy.data.objects.remove(tmp_obj, do_unlink=True)
        bpy.data.meshes.remove(tmp_mesh)


def _run_join_triangles_fallback(bm: bmesh.types.BMesh, config: OrganicSolverConfig) -> None:
    """Feature-safe quad-join fallback when QuadriFlow cannot remesh open/degenerate input."""
    target_tris = max(4, int(config.target_faces) * 2)
    if len(bm.faces) > target_tris:
        simplify_bmesh(
            bm,
            SimplifyConfig(
                target_tris=target_tris,
                dissolve_coplanar=False,
                lock_features=config.preserve_sharp,
                mark_sharp_by_angle=False,
            ),
        )
    if bm.faces:
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bmesh.ops.join_triangles(
            bm,
            faces=bm.faces[:],
            cmp_seam=True,
            cmp_sharp=bool(config.preserve_sharp),
            cmp_materials=True,
            angle_face_threshold=math.radians(40.0),
            angle_shape_threshold=math.radians(40.0),
        )
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.normal_update()


def solve_organic_quads(
    bm: bmesh.types.BMesh,
    config: OrganicSolverConfig | None = None,
) -> OrganicSolverResult:
    """Remesh ``bm`` into clean quads using QuadWild (if configured), QuadriFlow, or fallback."""
    cfg = config or OrganicSolverConfig()
    if not bm.faces or not bm.verts:
        return OrganicSolverResult(
            backend_used="NONE",
            success=False,
            final_faces=0,
            fallback_reason="Empty mesh",
        )

    fallback_reasons: list[str] = []
    with recentered_bmesh(bm):
        ref_bm = bm.copy()
        try:
            diag = bmesh_bbox_diag(ref_bm)
            exe_raw = cfg.quadwild_executable.strip()
            if exe_raw:
                ok_qw, qw_reason = _try_quadwild_backend(bm, exe_raw)
                if ok_qw:
                    transfer_material_indices(ref_bm, bm)
                    if bm.faces:
                        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                        bm.normal_update()
                    return OrganicSolverResult(
                        backend_used="QUADWILD",
                        success=True,
                        final_faces=len(bm.faces),
                        fallback_reason="",
                    )
                fallback_reasons.append(qw_reason)

            backend_name, qf_reason = _try_quadriflow_backend(bm, cfg, diag=diag)
            if qf_reason:
                fallback_reasons.append(qf_reason)
            if backend_name:
                transfer_material_indices(ref_bm, bm)
                if bm.faces:
                    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                    bm.normal_update()
                return OrganicSolverResult(
                    backend_used=backend_name,
                    success=True,
                    final_faces=len(bm.faces),
                    fallback_reason="; ".join(fallback_reasons),
                )

            _run_join_triangles_fallback(bm, cfg)
            transfer_material_indices(ref_bm, bm)
            return OrganicSolverResult(
                backend_used="JOIN_TRIANGLES",
                success=len(bm.faces) > 0,
                final_faces=len(bm.faces),
                fallback_reason="; ".join(fallback_reasons),
            )
        finally:
            ref_bm.free()


def run_planar_dissolve_bmesh(
    bm: bmesh.types.BMesh,
    angle_limit_rad: float = math.radians(1.0),
    delimit_sharp: bool = True,
    delimit_seam: bool = True,
    delimit_materials: bool = True,
) -> bool:
    """Dissolve coplanar faces in ``bm`` using Blender's C++ ``DECIMATE(DISSOLVE)`` modifier.

    Skips curved smooth regions safely via ``angle_limit`` and ``delimit`` flags while
    preserving UV seams, sharp creases, materials, and open borders.
    """
    if not bm.faces or not bm.verts:
        return False

    tmp_mesh = bpy.data.meshes.new("_PolyGone_PlanarDissolve_Tmp")
    tmp_obj = bpy.data.objects.new("_PolyGone_PlanarDissolve_Tmp", tmp_mesh)
    new_mesh: bpy.types.Mesh | None = None
    try:
        bm.to_mesh(tmp_mesh)
        tmp_mesh.update()
        bpy.context.scene.collection.objects.link(tmp_obj)

        mod = tmp_obj.modifiers.new(name="PG_PlanarDissolve", type="DECIMATE")
        mod.decimate_type = "DISSOLVE"
        mod.angle_limit = max(0.0, min(math.pi, float(angle_limit_rad)))
        if hasattr(mod, "use_dissolve_boundaries"):
            mod.use_dissolve_boundaries = False

        delimit: set[str] = set()
        if delimit_sharp:
            delimit.add("SHARP")
        if delimit_seam:
            delimit.add("SEAM")
            delimit.add("UV")
        if delimit_materials:
            delimit.add("MATERIAL")
        mod.delimit = delimit

        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        eval_obj = tmp_obj.evaluated_get(depsgraph)
        new_mesh = bpy.data.meshes.new_from_object(
            eval_obj,
            preserve_all_data_layers=True,
            depsgraph=depsgraph,
        )
        if mod.name in tmp_obj.modifiers:
            tmp_obj.modifiers.remove(mod)

        if len(new_mesh.polygons) == 0:
            return False

        bm.clear()
        bm.from_mesh(new_mesh)
        bm.normal_update()
        return len(bm.faces) > 0
    except Exception:
        return False
    finally:
        if new_mesh is not None and new_mesh.name in bpy.data.meshes:
            if new_mesh.users == 0:
                bpy.data.meshes.remove(new_mesh)
        if tmp_obj.name in bpy.data.objects:
            bpy.data.objects.remove(tmp_obj, do_unlink=True)
        if tmp_mesh.name in bpy.data.meshes and tmp_mesh.users == 0:
            bpy.data.meshes.remove(tmp_mesh)


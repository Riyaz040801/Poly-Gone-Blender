"""Procedural dirty-mesh benchmark corpus and sanity verification for Poly Gone."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

import bmesh
import bpy
from mathutils import Matrix, Vector


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True, slots=True)
class BenchmarkCaseResult:
    """Measured optimization metrics for a single benchmark mesh case."""

    name: str
    initial_tris: int
    final_tris: int
    reduction_pct: float
    runtime_sec: float
    budget_met: bool
    final_non_manifold_edges: int
    quad_ratio: float
    max_error_pct: float
    engine_used: str
    backend_used: str
    culled_faces: int


def _create_mesh_object(name: str, builder) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        builder(bm)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


def _cleanup_object(obj: bpy.types.Object | None) -> None:
    if obj is None:
        return
    mesh = obj.data if obj.type == "MESH" else None
    mats = list(mesh.materials) if mesh is not None else []
    try:
        bpy.data.objects.remove(obj, do_unlink=True)
    except Exception:
        pass
    if mesh is not None and mesh.users == 0:
        try:
            bpy.data.meshes.remove(mesh)
        except Exception:
            pass
    for mat in mats:
        if mat is not None and mat.users == 0:
            try:
                bpy.data.materials.remove(mat)
            except Exception:
                pass


def _build_ai_fused_soup(bm: bmesh.types.BMesh) -> None:
    """Overlapping dense blobs + isolated small debris + non-manifold fin triangle."""
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.2)
    bmesh.ops.create_icosphere(
        bm,
        subdivisions=3,
        radius=1.0,
        matrix=Matrix.Translation((0.9, 0.35, 0.2)),
    )
    bmesh.ops.create_icosphere(
        bm,
        subdivisions=2,
        radius=0.75,
        matrix=Matrix.Translation((-0.7, -0.4, 0.5)),
    )

    # Non-manifold 3rd face fin attached to an existing edge on the first blob.
    bm.edges.ensure_lookup_table()
    shared_edge = next(e for e in bm.edges if len(e.link_faces) == 2)
    mid = (shared_edge.verts[0].co + shared_edge.verts[1].co) * 0.5
    out_dir = mid.normalized() if mid.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    fin_tip = bm.verts.new(mid + out_dir * 0.35)
    bm.faces.new((shared_edge.verts[0], shared_edge.verts[1], fin_tip))

    # Tiny isolated debris tetrahedra to be purged by repair.
    for offset in (Vector((3.5, 0.0, 0.0)), Vector((-3.5, 1.0, 0.0))):
        t0 = bm.verts.new(offset + Vector((0.0, 0.0, 0.0)))
        t1 = bm.verts.new(offset + Vector((0.02, 0.0, 0.0)))
        t2 = bm.verts.new(offset + Vector((0.01, 0.02, 0.0)))
        t3 = bm.verts.new(offset + Vector((0.01, 0.01, 0.02)))
        bm.faces.new((t0, t2, t1))
        bm.faces.new((t0, t1, t3))
        bm.faces.new((t1, t2, t3))
        bm.faces.new((t2, t0, t3))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


def _build_plate_ring_with_hole(
    bm: bmesh.types.BMesh,
    z_height: float,
    hole_radius: float = 0.55,
) -> tuple[list[bmesh.types.BMVert], list[bmesh.types.BMVert]]:
    """Build one triangulated dense flat grid face-sheet with a circular cutout at ``z_height``."""
    ret = bmesh.ops.create_grid(
        bm,
        x_segments=8,
        y_segments=8,
        size=2.0,
        matrix=Matrix.Translation((0.0, 0.0, z_height)),
    )
    grid_verts = set(ret["verts"])
    inner_faces = [
        f
        for f in bm.faces
        if all(v in grid_verts for v in f.verts)
        and abs(f.calc_center_median().x) < 0.99
        and abs(f.calc_center_median().y) < 0.99
    ]
    bmesh.ops.delete(bm, geom=inner_faces, context="FACES")

    sq_verts = [
        v
        for v in grid_verts
        if v.is_valid
        and v.is_boundary
        and abs(v.co.x) < 1.05
        and abs(v.co.y) < 1.05
    ]
    sq_verts.sort(key=lambda v: math.atan2(v.co.y, v.co.x))

    hole_verts = [
        bm.verts.new(
            (
                hole_radius * math.cos(math.atan2(v.co.y, v.co.x)),
                hole_radius * math.sin(math.atan2(v.co.y, v.co.x)),
                z_height,
            )
        )
        for v in sq_verts
    ]
    n = len(sq_verts)
    for i in range(n):
        ni = (i + 1) % n
        bm.faces.new((sq_verts[i], sq_verts[ni], hole_verts[ni], hole_verts[i]))

    outer_verts = [
        v
        for v in grid_verts
        if v.is_valid and (abs(abs(v.co.x) - 2.0) < 1e-4 or abs(abs(v.co.y) - 2.0) < 1e-4)
    ]
    outer_verts.sort(key=lambda v: math.atan2(v.co.y, v.co.x))
    return outer_verts, hole_verts


def _build_cad_boolean_plate(bm: bmesh.types.BMesh) -> None:
    """Dense flat thick CAD plate with a circular through-hole + completely occluded interior cube."""
    top_outer, top_hole = _build_plate_ring_with_hole(bm, z_height=0.35, hole_radius=0.55)
    bot_outer, bot_hole = _build_plate_ring_with_hole(bm, z_height=-0.35, hole_radius=0.55)

    n_outer = len(top_outer)
    for i in range(n_outer):
        ni = (i + 1) % n_outer
        bm.faces.new((top_outer[i], top_outer[ni], bot_outer[ni], bot_outer[i]))

    n_hole = len(top_hole)
    for i in range(n_hole):
        ni = (i + 1) % n_hole
        bm.faces.new((top_hole[i], bot_hole[i], bot_hole[ni], top_hole[ni]))

    # Hidden interior shell inside the solid plate wall (outside the circular hole, inside outer box).
    bmesh.ops.create_cube(
        bm,
        size=0.25,
        matrix=Matrix.Translation((1.4, 1.4, 0.0)),
    )

    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


def _build_organic_scan(bm: bmesh.types.BMesh) -> None:
    """Dense displaced noisy sphere simulating a raw 3D scan."""
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.5)
    for v in bm.verts:
        p = v.co
        noise = (
            0.07 * math.sin(4.3 * p.x) * math.cos(3.7 * p.y)
            + 0.04 * math.sin(7.1 * p.z + 1.2 * p.x)
            + 0.025 * math.cos(11.0 * p.y - 5.0 * p.z)
        )
        v.co = p * (1.0 + noise)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


def _build_kitbash_solids(bm: bmesh.types.BMesh) -> None:
    """Multi-shell intersecting dense cubes with sharp 90-deg creases and 3 material slots."""
    configs = (
        (Matrix.Translation((0.0, 0.0, 0.0)), 0),
        (Matrix.Translation((0.9, 0.45, 0.35)), 1),
        (Matrix.Translation((-0.75, 0.55, -0.30)), 2),
    )
    for mat_idx, (xf, slot) in enumerate(configs):
        ret = bmesh.ops.create_cube(bm, size=1.8, matrix=xf)
        cube_verts = set(ret["verts"])
        cube_edges = [
            e for e in bm.edges if e.verts[0] in cube_verts and e.verts[1] in cube_verts
        ]
        bmesh.ops.subdivide_edges(bm, edges=cube_edges, cuts=3, use_grid_fill=True)
        for face in bm.faces:
            if all(v in cube_verts for v in face.verts):
                face.material_index = slot
        _ = mat_idx

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


def run_benchmark_suite(verbose: bool = True) -> list[BenchmarkCaseResult]:
    """Run all 4 procedural dirty-mesh benchmarks and assert output sanity bounds."""
    from poly_gone.core._mesh_utils import count_non_manifold_edges
    from poly_gone.core.audit import audit_mesh
    from poly_gone.pipeline.runner import OptimizePipelineConfig, run_optimize_pipeline

    cases = (
        (
            "AI_FUSED_SOUP",
            _build_ai_fused_soup,
            OptimizePipelineConfig(
                target_tris=300,
                strict_budget=True,
                heal_non_manifold=True,
                cull_internals=True,
                engine_mode="HYBRID_AUTO",
                keep_backup=False,
            ),
            {"min_initial_tris": 600, "min_reduction_pct": 40.0, "min_quad_ratio": 0.0, "max_err": 15.0},
        ),
        (
            "CAD_BOOLEAN_PLATE",
            _build_cad_boolean_plate,
            OptimizePipelineConfig(
                target_tris=180,
                strict_budget=True,
                heal_non_manifold=True,
                cull_internals=True,
                engine_mode="HARD_SURFACE",
                lock_circular_holes=True,
                join_quads=True,
                keep_backup=False,
            ),
            {"min_initial_tris": 250, "min_reduction_pct": 25.0, "min_quad_ratio": 0.30, "max_err": 10.0},
        ),
        (
            "ORGANIC_SCAN",
            _build_organic_scan,
            OptimizePipelineConfig(
                target_tris=400,
                strict_budget=True,
                heal_non_manifold=True,
                cull_internals=True,
                engine_mode="ORGANIC",
                keep_backup=False,
                max_deviation_pct=5.0,
            ),
            {"min_initial_tris": 5000, "min_reduction_pct": 85.0, "min_quad_ratio": 0.75, "max_err": 10.0},
        ),
        (
            "KITBASH_SOLIDS",
            _build_kitbash_solids,
            OptimizePipelineConfig(
                target_tris=140,
                strict_budget=True,
                heal_non_manifold=True,
                cull_internals=True,
                engine_mode="HYBRID_AUTO",
                keep_backup=False,
            ),
            {"min_initial_tris": 500, "min_reduction_pct": 65.0, "min_quad_ratio": 0.30, "max_err": 10.0},
        ),
    )

    results: list[BenchmarkCaseResult] = []
    for name, builder, cfg, bounds in cases:
        obj: bpy.types.Object | None = None
        try:
            obj = _create_mesh_object(f"Bench_{name}", builder)
            if name == "KITBASH_SOLIDS":
                for slot_idx in range(3):
                    mat = bpy.data.materials.new(f"BenchMat_{slot_idx}")
                    obj.data.materials.append(mat)

            t0 = time.perf_counter()
            report = run_optimize_pipeline(bpy.context, obj, cfg)
            runtime_sec = time.perf_counter() - t0

            bm_check = bmesh.new()
            try:
                bm_check.from_mesh(obj.data)
                final_nm = count_non_manifold_edges(bm_check)
            finally:
                bm_check.free()

            reduction_pct = (
                ((report.initial_tris - report.final_tris) / report.initial_tris) * 100.0
                if report.initial_tris > 0
                else 0.0
            )
            culled_faces = report.occlusion.culled_faces if report.occlusion is not None else 0

            case_res = BenchmarkCaseResult(
                name=name,
                initial_tris=report.initial_tris,
                final_tris=report.final_tris,
                reduction_pct=reduction_pct,
                runtime_sec=runtime_sec,
                budget_met=report.budget.budget_met,
                final_non_manifold_edges=final_nm,
                quad_ratio=report.quad_ratio,
                max_error_pct=report.budget.deviation.max_error_pct,
                engine_used=report.engine_used,
                backend_used=report.backend_used,
                culled_faces=culled_faces,
            )
            results.append(case_res)

            if verbose:
                print(
                    f"[Benchmark] {case_res.name:18s} | "
                    f"{case_res.initial_tris:4d} -> {case_res.final_tris:4d} tris "
                    f"(-{case_res.reduction_pct:5.1f}%) | "
                    f"time={case_res.runtime_sec:5.3f}s | "
                    f"budget_met={case_res.budget_met} | "
                    f"nm_edges={case_res.final_non_manifold_edges} | "
                    f"quad_ratio={case_res.quad_ratio:.2f} | "
                    f"max_error_pct={case_res.max_error_pct:.2f}%"
                )

            assert case_res.initial_tris >= bounds["min_initial_tris"], (
                f"{name}: initial_tris {case_res.initial_tris} < {bounds['min_initial_tris']}"
            )
            assert case_res.final_tris > 0, f"{name}: collapsed to 0 tris"
            assert case_res.budget_met, (
                f"{name}: budget not met ({case_res.final_tris} > {cfg.target_tris})"
            )
            assert case_res.reduction_pct >= bounds["min_reduction_pct"], (
                f"{name}: reduction {case_res.reduction_pct:.1f}% < {bounds['min_reduction_pct']}%"
            )
            assert case_res.final_non_manifold_edges == 0, (
                f"{name}: {case_res.final_non_manifold_edges} non-manifold edges remain"
            )
            assert case_res.quad_ratio >= bounds["min_quad_ratio"], (
                f"{name}: quad_ratio {case_res.quad_ratio:.2f} < {bounds['min_quad_ratio']}"
            )
            assert case_res.max_error_pct <= bounds["max_err"], (
                f"{name}: max_error_pct {case_res.max_error_pct:.2f}% > {bounds['max_err']}%"
            )
            if name == "CAD_BOOLEAN_PLATE":
                post_audit = audit_mesh(obj)
                assert post_audit.estimated_occluded_ratio == 0.0, (
                    f"{name}: occluded faces remained ({post_audit.estimated_occluded_ratio:.3f})"
                )
        finally:
            _cleanup_object(obj)

    return results


if __name__ == "__main__":
    import poly_gone

    poly_gone.register()
    try:
        run_benchmark_suite(verbose=True)
    finally:
        poly_gone.unregister()

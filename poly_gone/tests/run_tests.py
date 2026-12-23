"""Headless Blender regression & smoke tests for Poly Gone."""

from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
import time
import unittest
from unittest import mock

import bmesh
import bpy
from mathutils import Matrix, Vector


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _clear_scene() -> None:
    from poly_gone.ui.overlay import OverlayManager

    OverlayManager.disable()
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        if bpy.ops.object.mode_set.poll():
            bpy.ops.object.mode_set(mode="OBJECT")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    bpy.context.scene.poly_gone.show_overlay = False
    bpy.context.scene.poly_gone_audit.has_result = False
    bpy.context.scene.poly_gone_opt.has_result = False
    bpy.context.scene.poly_gone_batch.has_result = False


def _create_bmesh_object(name: str, builder) -> bpy.types.Object:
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


class TestPolyGonePhase1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg = importlib.import_module("poly_gone")
        cls.pkg.register()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pkg.unregister()

    def setUp(self) -> None:
        _clear_scene()

    def test_clean_cube_audit(self) -> None:
        from poly_gone.core.audit import audit_mesh

        obj = _create_bmesh_object("CleanCube", lambda bm: bmesh.ops.create_cube(bm, size=2.0))
        report = audit_mesh(obj)
        self.assertEqual(report.face_count, 6)
        self.assertEqual(report.tri_count, 12)
        self.assertEqual(report.quad_faces, 6)
        self.assertEqual(report.non_manifold_edges, 0)
        self.assertEqual(report.island_count, 1)
        self.assertAlmostEqual(report.estimated_occluded_ratio, 0.0, places=3)
        self.assertGreaterEqual(report.health_score, 85)

    def test_nested_shell_detects_occluded_geometry(self) -> None:
        from poly_gone.core.audit import audit_mesh

        def build_nested(bm: bmesh.types.BMesh) -> None:
            bmesh.ops.create_cube(bm, size=4.0)
            bmesh.ops.create_cube(bm, size=1.0)

        obj = _create_bmesh_object("NestedCubes", build_nested)
        report = audit_mesh(obj)
        self.assertEqual(report.island_count, 2)
        self.assertGreaterEqual(report.estimated_occluded_ratio, 0.4)

    def test_non_manifold_edge_detection(self) -> None:
        from poly_gone.core.audit import audit_mesh

        def build_non_manifold(bm: bmesh.types.BMesh) -> None:
            v0 = bm.verts.new((0.0, 0.0, 0.0))
            v1 = bm.verts.new((1.0, 0.0, 0.0))
            v2 = bm.verts.new((0.0, 1.0, 0.0))
            v3 = bm.verts.new((0.0, -1.0, 0.0))
            v4 = bm.verts.new((0.0, 0.0, 1.0))
            bm.faces.new((v0, v1, v2))
            bm.faces.new((v0, v3, v1))
            bm.faces.new((v0, v1, v4))

        obj = _create_bmesh_object("NonManifoldTri", build_non_manifold)
        report = audit_mesh(obj)
        self.assertEqual(report.non_manifold_edges, 1)
        self.assertEqual(report.boundary_edges, 6)
        self.assertEqual(report.recommended_mode, "HYBRID_AUTO")

    def test_coplanar_grid_recommends_hardsurface(self) -> None:
        from poly_gone.core.audit import audit_mesh

        obj = _create_bmesh_object(
            "FlatGrid",
            lambda bm: bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=2.0),
        )
        report = audit_mesh(obj)
        self.assertGreater(report.coplanar_redundant_edges, 40)
        self.assertEqual(report.recommended_mode, "HARD_SURFACE")

    def test_audit_operator_and_backup_restore(self) -> None:
        obj = _create_bmesh_object("BackupTarget", lambda bm: bmesh.ops.create_cube(bm, size=2.0))
        res = bpy.ops.poly_gone.audit_mesh()
        self.assertEqual(res, {"FINISHED"})
        self.assertTrue(bpy.context.scene.poly_gone_audit.has_result)
        self.assertEqual(bpy.context.scene.poly_gone_audit.tri_count, 12)

        self.assertEqual(bpy.ops.poly_gone.backup_snapshot(), {"FINISHED"})

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
        bm.to_mesh(obj.data)
        bm.free()
        self.assertGreater(len(obj.data.polygons), 6)

        self.assertEqual(bpy.ops.poly_gone.restore_backup(), {"FINISHED"})
        self.assertEqual(len(obj.data.polygons), 6)


class TestPolyGonePhase2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg = importlib.import_module("poly_gone")
        cls.pkg.register()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pkg.unregister()

    def setUp(self) -> None:
        _clear_scene()

    def test_repair_cleanup_debris_and_fin_split(self) -> None:
        from poly_gone.core._mesh_utils import collect_face_islands
        from poly_gone.core.repair import RepairConfig, repair_bmesh

        bm = bmesh.new()
        try:
            # Main shell (open 5-sided box so manifold union is skipped and fin split is directly verified).
            bmesh.ops.create_cube(bm, size=10.0)
            bm.faces.ensure_lookup_table()
            top_face = max(bm.faces, key=lambda f: f.calc_center_median().z)
            bmesh.ops.delete(bm, geom=[top_face], context="FACES")

            # Attach a 3rd face onto one edge to create a >2-face fin edge.
            bm.edges.ensure_lookup_table()
            shared_edge = next(e for e in bm.edges if len(e.link_faces) == 2)
            edge_dir = shared_edge.verts[0].co - shared_edge.verts[1].co
            perp = edge_dir.cross(Vector((0.0, 0.0, 1.0)))
            if perp.length <= 1e-4:
                perp = edge_dir.cross(Vector((1.0, 0.0, 0.0)))
            fin_tip = bm.verts.new(
                (shared_edge.verts[0].co + shared_edge.verts[1].co) * 0.5 + perp.normalized() * 2.0
            )
            bm.faces.new((shared_edge.verts[0], shared_edge.verts[1], fin_tip))

            # Loose vertex.
            bm.verts.new((30.0, 30.0, 30.0))

            # Collinear zero-area degenerate triangle.
            d0 = bm.verts.new((20.0, 0.0, 0.0))
            d1 = bm.verts.new((21.0, 0.0, 0.0))
            d2 = bm.verts.new((20.5, 0.0, 0.0))
            bm.faces.new((d0, d1, d2))

            # Small isolated debris island (4-tri tetrahedron, <= min_island_tris and tiny area ratio).
            t0 = bm.verts.new((-20.0, 0.0, 0.0))
            t1 = bm.verts.new((-19.98, 0.0, 0.0))
            t2 = bm.verts.new((-19.99, 0.02, 0.0))
            t3 = bm.verts.new((-19.99, 0.01, 0.02))
            bm.faces.new((t0, t2, t1))
            bm.faces.new((t0, t1, t3))
            bm.faces.new((t1, t2, t3))
            bm.faces.new((t2, t0, t3))

            report = repair_bmesh(
                bm,
                RepairConfig(fill_small_holes=False, use_manifold_boolean_union=False),
            )
            self.assertGreaterEqual(report.removed_loose_verts, 1)
            self.assertGreaterEqual(report.removed_degenerate_faces, 1)
            self.assertGreaterEqual(report.purged_debris_faces, 4)
            self.assertEqual(report.final_non_manifold_edges, 0)
            self.assertFalse(any(len(e.link_faces) > 2 for e in bm.edges))
            self.assertEqual(len(collect_face_islands(bm)), 2)  # Main shell + split fin face
        finally:
            bm.free()

    def test_repair_manifold_boolean_union_overlapping_cubes(self) -> None:
        from poly_gone.core._mesh_utils import collect_face_islands
        from poly_gone.core.repair import RepairConfig, repair_bmesh

        bm = bmesh.new()
        try:
            bmesh.ops.create_cube(bm, size=2.0)
            bmesh.ops.create_cube(
                bm,
                size=2.0,
                matrix=Matrix.Translation((1.0, 0.5, 0.0)),
            )
            report = repair_bmesh(bm, RepairConfig(use_manifold_boolean_union=True))
            self.assertTrue(report.manifold_repaired)
            self.assertEqual(report.final_non_manifold_edges, 0)
            self.assertEqual(len(collect_face_islands(bm)), 1)
        finally:
            bm.free()

    def test_cull_occluded_nested_vs_open_concave(self) -> None:
        from poly_gone.core.occlusion import cull_occluded_bmesh

        # 1. Completely hidden inner cube inside outer cube -> inner cube culled.
        nested_bm = bmesh.new()
        try:
            bmesh.ops.create_cube(nested_bm, size=4.0)
            bmesh.ops.create_cube(nested_bm, size=1.0)
            report = cull_occluded_bmesh(nested_bm)
            self.assertEqual(report.initial_faces, 12)
            self.assertGreaterEqual(report.culled_islands, 1)
            self.assertEqual(report.culled_faces, 6)
            self.assertEqual(report.remaining_faces, 6)
        finally:
            nested_bm.free()

        # 2. Open concave box (cube with an inset concave pocket) -> visible faces preserved.
        concave_bm = bmesh.new()
        try:
            bmesh.ops.create_cube(concave_bm, size=4.0)
            concave_bm.faces.ensure_lookup_table()
            top_face = max(concave_bm.faces, key=lambda f: f.calc_center_median().z)
            bmesh.ops.inset_individual(concave_bm, faces=[top_face], thickness=0.6, depth=-1.5)
            concave_bm.normal_update()

            initial_faces = len(concave_bm.faces)
            report = cull_occluded_bmesh(concave_bm)
            self.assertEqual(report.culled_islands, 0)
            self.assertEqual(report.culled_faces, 0)
            self.assertEqual(report.remaining_faces, initial_faces)
        finally:
            concave_bm.free()

    def test_simplify_and_enforce_triangle_budget(self) -> None:
        from poly_gone.core.budget import BudgetConfig, enforce_triangle_budget
        from poly_gone.core.simplify import SimplifyConfig, simplify_bmesh

        # Dense icosphere (>1000 tris) simplified via fast_simplification and budget enforcement.
        bm_simp = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm_simp, subdivisions=4, radius=1.0)
            simp_report = simplify_bmesh(
                bm_simp,
                SimplifyConfig(target_tris=200, dissolve_coplanar=False),
            )
            self.assertGreater(simp_report.initial_tris, 1000)
            self.assertLessEqual(simp_report.final_tris, 200)
            # Epic 5 promotes C++ DECIMATE(COLLAPSE) as primary; verify fast_simplification fallback still works directly too.
            from poly_gone.core.simplify import _run_fast_simplification
            bm_fast = bmesh.new()
            try:
                bmesh.ops.create_icosphere(bm_fast, subdivisions=4, radius=1.0)
                self.assertTrue(_run_fast_simplification(bm_fast, 200, True, math.radians(35.0), math.radians(1.5), 3.0))
                self.assertLessEqual(sum(max(1, len(f.verts) - 2) for f in bm_fast.faces), 200)
            finally:
                bm_fast.free()
        finally:
            bm_simp.free()

        bm_budget = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm_budget, subdivisions=4, radius=1.0)
            budget_res = enforce_triangle_budget(
                bm_budget,
                BudgetConfig(target_tris=200, strict_budget=True, dissolve_coplanar=False),
            )
            self.assertGreater(budget_res.initial_tris, 1000)
            self.assertTrue(budget_res.budget_met)
            self.assertLessEqual(budget_res.final_tris, 200)
            self.assertGreaterEqual(budget_res.deviation.mean_error_pct, 0.0)
            self.assertLess(budget_res.deviation.max_error_pct, 10.0)
        finally:
            bm_budget.free()

        # Coplanar grid dissolution reduces redundant flat interior edges.
        bm_grid = bmesh.new()
        try:
            bmesh.ops.create_grid(bm_grid, x_segments=8, y_segments=8, size=2.0)
            grid_report = simplify_bmesh(
                bm_grid,
                SimplifyConfig(target_tris=10000, dissolve_coplanar=True),
            )
            self.assertGreater(grid_report.coplanar_dissolved_edges, 40)
            self.assertLess(grid_report.final_tris, grid_report.initial_tris)
        finally:
            bm_grid.free()

    def test_run_optimize_pipeline_end_to_end(self) -> None:
        from poly_gone.pipeline.runner import (
            BACKUP_PROP_KEY,
            OptimizePipelineConfig,
            restore_original_object,
            run_optimize_pipeline,
        )

        def build_dense_with_hidden(bm: bmesh.types.BMesh) -> None:
            bmesh.ops.create_icosphere(bm, subdivisions=4, radius=2.0)
            bmesh.ops.create_cube(bm, size=0.5)

        obj = _create_bmesh_object("OptPipelineTarget", build_dense_with_hidden)
        cfg = OptimizePipelineConfig(
            target_tris=200,
            strict_budget=True,
            cull_internals=True,
            heal_non_manifold=True,
            keep_backup=True,
        )
        report = run_optimize_pipeline(bpy.context, obj, cfg)
        self.assertGreater(report.initial_tris, 1000)
        self.assertLessEqual(report.final_tris, 200)
        self.assertTrue(report.budget.budget_met)
        self.assertIsNotNone(report.repair)
        # Epic 5 keeps force_watertight=False non-destructive (no auto-boolean fusing separate islands).
        self.assertFalse(report.repair.manifold_repaired)
        self.assertIsNotNone(report.occlusion)
        self.assertTrue(bool(obj.get(BACKUP_PROP_KEY)))

        self.assertTrue(restore_original_object(bpy.context, obj))
        self.assertGreater(len(obj.data.polygons), 1000)

    def test_optimize_budget_operator_and_helpers(self) -> None:
        def build_dense_with_hidden(bm: bmesh.types.BMesh) -> None:
            bmesh.ops.create_icosphere(bm, subdivisions=4, radius=2.0)
            bmesh.ops.create_cube(bm, size=0.4)

        obj = _create_bmesh_object("OptOpTarget", build_dense_with_hidden)
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "ADVANCED"
        settings.target_tris = 180
        settings.strict_budget = True
        settings.cull_internals = True
        settings.heal_non_manifold = False
        settings.keep_backup = True
        settings.crease_angle = math.radians(35.0)

        res = bpy.ops.poly_gone.optimize_budget()
        self.assertEqual(res, {"FINISHED"})

        opt = bpy.context.scene.poly_gone_opt
        self.assertTrue(opt.has_result)
        self.assertEqual(opt.object_name, obj.name)
        self.assertGreater(opt.initial_tris, 1000)
        self.assertLessEqual(opt.final_tris, 180)
        self.assertTrue(opt.budget_met)
        self.assertEqual(opt.culled_faces, 6)
        self.assertGreaterEqual(opt.culled_islands, 1)
        self.assertGreaterEqual(opt.max_error_pct, 0.0)

        # Verify standalone heal & cull operators also run cleanly after restoring backup.
        self.assertEqual(bpy.ops.poly_gone.restore_backup(), {"FINISHED"})
        self.assertEqual(bpy.ops.poly_gone.cull_occluded(), {"FINISHED"})
        self.assertEqual(bpy.ops.poly_gone.repair_mesh(), {"FINISHED"})

    def test_empty_mesh_safe_handling(self) -> None:
        from poly_gone.core.budget import BudgetConfig, enforce_triangle_budget
        from poly_gone.core.occlusion import cull_occluded_bmesh
        from poly_gone.core.repair import repair_bmesh

        bm = bmesh.new()
        try:
            rep = repair_bmesh(bm)
            self.assertEqual(rep.removed_loose_verts, 0)
            self.assertEqual(rep.removed_degenerate_faces, 0)
            self.assertFalse(rep.manifold_repaired)
            self.assertEqual(rep.final_non_manifold_edges, 0)

            occ = cull_occluded_bmesh(bm)
            self.assertEqual(occ.initial_faces, 0)
            self.assertEqual(occ.culled_faces, 0)
            self.assertEqual(occ.remaining_faces, 0)

            bud = enforce_triangle_budget(bm, BudgetConfig(target_tris=100, strict_budget=True))
            self.assertEqual(bud.initial_tris, 0)
            self.assertEqual(bud.final_tris, 0)
            self.assertTrue(bud.budget_met)
        finally:
            bm.free()

    def test_small_scale_mesh_preserved(self) -> None:
        from poly_gone.core.budget import BudgetConfig, enforce_triangle_budget
        from poly_gone.core.occlusion import cull_occluded_bmesh
        from poly_gone.core.repair import repair_bmesh

        # Small cube (size=0.005): valid faces and vertices must not be wiped as degenerate/welded.
        bm_cube = bmesh.new()
        try:
            bmesh.ops.create_cube(bm_cube, size=0.005)
            rep = repair_bmesh(bm_cube)
            self.assertEqual(rep.removed_degenerate_faces, 0)
            self.assertEqual(rep.welded_verts, 0)
            self.assertEqual(rep.final_non_manifold_edges, 0)
            self.assertEqual(len(bm_cube.faces), 6)

            occ = cull_occluded_bmesh(bm_cube)
            self.assertEqual(occ.culled_faces, 0)
            self.assertEqual(occ.remaining_faces, 6)
        finally:
            bm_cube.free()

        # Small-scale icosphere (~0.005 diameter) simplifies cleanly without collapsing to zero.
        bm_ico = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm_ico, subdivisions=2, radius=0.0025)
            bud = enforce_triangle_budget(
                bm_ico,
                BudgetConfig(target_tris=40, strict_budget=True, dissolve_coplanar=False),
            )
            self.assertEqual(bud.initial_tris, 80)
            self.assertTrue(bud.budget_met)
            self.assertGreater(bud.final_tris, 0)
            self.assertLessEqual(bud.final_tris, 40)
        finally:
            bm_ico.free()

    def test_extreme_small_budget_target_2(self) -> None:
        from poly_gone.core.budget import BudgetConfig, enforce_triangle_budget

        bm = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
            res = enforce_triangle_budget(
                bm,
                BudgetConfig(target_tris=2, strict_budget=True, dissolve_coplanar=False),
            )
            self.assertEqual(res.initial_tris, 320)
            self.assertTrue(res.budget_met)
            self.assertLessEqual(res.final_tris, 2)
        finally:
            bm.free()

    def test_flipped_winding_and_wire_mesh_audit(self) -> None:
        from poly_gone.core.audit import audit_mesh

        # Flipped winding across a shared 2-face edge must be flagged non-manifold.
        def build_flipped_plane(bm: bmesh.types.BMesh) -> None:
            v0 = bm.verts.new((0.0, 0.0, 0.0))
            v1 = bm.verts.new((1.0, 0.0, 0.0))
            v2 = bm.verts.new((0.0, 1.0, 0.0))
            v3 = bm.verts.new((1.0, 1.0, 0.0))
            bm.faces.new((v0, v1, v2))
            bm.faces.new((v1, v2, v3))  # Same edge direction v1->v2 => inverted winding

        obj = _create_bmesh_object("FlippedWinding", build_flipped_plane)
        rep = audit_mesh(obj)
        self.assertEqual(rep.non_manifold_edges, 1)

        # Wire-only mesh must not get health_score=100 or bogus high_poles.
        def build_wire_star(bm: bmesh.types.BMesh) -> None:
            center = bm.verts.new((0.0, 0.0, 0.0))
            for i in range(6):
                ang = (2.0 * math.pi * i) / 6.0
                tip = bm.verts.new((math.cos(ang), math.sin(ang), 0.0))
                bm.edges.new((center, tip))

        wire_obj = _create_bmesh_object("WireStar", build_wire_star)
        wire_rep = audit_mesh(wire_obj)
        self.assertEqual(wire_rep.non_manifold_edges, 6)
        self.assertEqual(wire_rep.high_poles, 0)
        self.assertLess(wire_rep.health_score, 100)

    def test_deep_concave_cup_preserved_and_open_grid_not_capped(self) -> None:
        from poly_gone.core.occlusion import cull_occluded_bmesh
        from poly_gone.core.repair import RepairConfig, repair_bmesh

        # Open 3x3 grid stays open under default repair (force_watertight=False).
        bm_grid = bmesh.new()
        try:
            bmesh.ops.create_grid(bm_grid, x_segments=3, y_segments=3, size=2.0)
            rep = repair_bmesh(bm_grid, RepairConfig(force_watertight=False))
            self.assertEqual(rep.filled_holes, 0)
            self.assertEqual(len(bm_grid.faces), 9)
        finally:
            bm_grid.free()

        # Deep narrow thick-walled cup keeps its interior cavity faces under occlusion culling.
        bm_cup = bmesh.new()
        try:
            segs = 24
            r_in, r_out, height, floor_h = 0.25, 0.6, 3.0, 0.3
            rings = []
            for r, z in (
                (r_out, 0.0),
                (r_out, height),
                (r_in, height),
                (r_in, floor_h),
            ):
                ring = [
                    bm_cup.verts.new(
                        (r * math.cos(2 * math.pi * i / segs), r * math.sin(2 * math.pi * i / segs), z)
                    )
                    for i in range(segs)
                ]
                rings.append(ring)
            for a, b in zip(rings, rings[1:]):
                for i in range(segs):
                    ni = (i + 1) % segs
                    bm_cup.faces.new((a[i], a[ni], b[ni], b[i]))
            bm_cup.faces.new(list(reversed(rings[0])))
            bm_cup.faces.new(rings[-1])
            bmesh.ops.recalc_face_normals(bm_cup, faces=bm_cup.faces[:])

            initial_faces = len(bm_cup.faces)
            occ = cull_occluded_bmesh(bm_cup)
            self.assertEqual(occ.culled_faces, 0)
            self.assertEqual(occ.remaining_faces, initial_faces)
        finally:
            bm_cup.free()

    def test_far_from_origin_precision_and_zero_degenerate_output(self) -> None:
        from poly_gone.core.budget import BudgetConfig, enforce_triangle_budget
        from poly_gone.core.occlusion import cull_occluded_bmesh
        from poly_gone.core.repair import repair_bmesh

        bm = bmesh.new()
        try:
            offset = Matrix.Translation((100000.0, -50000.0, 25000.0))
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.5, matrix=offset)
            rep = repair_bmesh(bm)
            self.assertEqual(rep.removed_degenerate_faces, 0)
            occ = cull_occluded_bmesh(bm)
            self.assertEqual(occ.culled_faces, 0)
            bud = enforce_triangle_budget(
                bm,
                BudgetConfig(target_tris=80, strict_budget=True, dissolve_coplanar=False),
            )
            self.assertTrue(bud.budget_met)
            self.assertLessEqual(bud.final_tris, 80)
            self.assertEqual(sum(1 for f in bm.faces if f.calc_area() <= 1e-12), 0)
        finally:
            bm.free()

    def test_edit_mode_safety_linked_duplicates_and_restore_name(self) -> None:
        from poly_gone.core.audit import audit_mesh
        from poly_gone.pipeline.runner import restore_original_object

        self.addCleanup(bpy.context.scene.poly_gone.property_unset, "max_deviation_pct")
        obj_a = _create_bmesh_object("LinkedA", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0))
        obj_b = bpy.data.objects.new("LinkedB", obj_a.data)
        bpy.context.scene.collection.objects.link(obj_b)
        self.assertEqual(obj_a.data.users, 2)
        orig_mesh_name = obj_a.data.name

        # Object-mode optimize on LinkedA must split user and leave LinkedB untouched at 320.
        bpy.context.view_layer.objects.active = obj_a
        bpy.context.scene.poly_gone.ui_mode = "ADVANCED"
        bpy.context.scene.poly_gone.target_tris = 80
        bpy.context.scene.poly_gone.max_deviation_pct = 10.0  # 80 tris cannot follow a sphere closely.
        bpy.context.scene.poly_gone.keep_backup = True
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        self.assertEqual(len(obj_b.data.polygons), 320)
        self.assertEqual(bpy.ops.poly_gone.restore_backup(), {"FINISHED"})
        self.assertEqual(len(obj_a.data.polygons), 320)

        # Enter EDIT mode, subdivide without leaving EDIT mode, and verify audit/optimize/restore.
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.subdivide(number_cuts=1)

        rep = audit_mesh(obj_a)
        self.assertGreater(rep.face_count, 320)

        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        self.assertEqual(obj_a.mode, "EDIT")
        self.assertLessEqual(len(obj_a.data.polygons), 80)

        self.assertEqual(bpy.ops.poly_gone.restore_backup(), {"FINISHED"})
        bpy.ops.object.mode_set(mode="OBJECT")
        self.assertGreater(len(obj_a.data.polygons), 320)
        # Verify restore_original_object preserved exact mesh name (no .001 suffix).
        self.assertTrue(restore_original_object(bpy.context, obj_a) is False)  # Already removed backup above
        obj_single = _create_bmesh_object("SingleName", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0))
        orig_single_name = obj_single.data.name
        bpy.context.view_layer.objects.active = obj_single
        bpy.context.scene.poly_gone.target_tris = 60
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        self.assertEqual(bpy.ops.poly_gone.restore_backup(), {"FINISHED"})
        self.assertEqual(obj_single.data.name, orig_single_name)
        self.assertEqual(orig_mesh_name, "LinkedA_Mesh")

    def test_multi_material_preserved_through_simplify(self) -> None:
        from poly_gone.core.budget import BudgetConfig, enforce_triangle_budget

        bm = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
            for f in bm.faces:
                f.material_index = 1 if f.calc_center_median().z >= 0.0 else 0
            res = enforce_triangle_budget(
                bm,
                BudgetConfig(target_tris=120, strict_budget=True, dissolve_coplanar=False),
            )
            self.assertTrue(res.budget_met)
            mats = {f.material_index for f in bm.faces}
            self.assertEqual(mats, {0, 1})
        finally:
            bm.free()


class TestPolyGonePhase3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg = importlib.import_module("poly_gone")
        cls.pkg.register()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pkg.unregister()

    def setUp(self) -> None:
        _clear_scene()

    @staticmethod
    def _build_plate_with_circular_hole(
        bm: bmesh.types.BMesh,
        hole_segs: int = 16,
        hole_radius: float = 0.5,
    ) -> list[Vector]:
        """Create a triangulated flat 8x8 plate with a 16-vert circular cutout hole."""
        bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=2.0)
        bm.faces.ensure_lookup_table()
        inner_faces = [
            f
            for f in bm.faces
            if abs(f.calc_center_median().x) < 0.99 and abs(f.calc_center_median().y) < 0.99
        ]
        bmesh.ops.delete(bm, geom=inner_faces, context="FACES")

        bm.verts.ensure_lookup_table()
        sq_verts = [
            v
            for v in bm.verts
            if v.is_boundary and abs(v.co.x) < 1.05 and abs(v.co.y) < 1.05
        ]
        sq_verts.sort(key=lambda v: math.atan2(v.co.y, v.co.x))

        circle_verts = [
            bm.verts.new(
                (
                    hole_radius * math.cos(math.atan2(v.co.y, v.co.x)),
                    hole_radius * math.sin(math.atan2(v.co.y, v.co.x)),
                    0.0,
                )
            )
            for v in sq_verts
        ]
        n = len(sq_verts)
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((sq_verts[i], sq_verts[ni], circle_verts[ni], circle_verts[i]))
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        return [v.co.copy() for v in circle_verts]

    def test_classify_bmesh_zones_and_mixed_islands(self) -> None:
        from poly_gone.core.classify import classify_bmesh

        # Empty mesh
        bm_empty = bmesh.new()
        try:
            empty_cls = classify_bmesh(bm_empty)
            self.assertEqual(empty_cls.hard_surface_faces, 0)
            self.assertEqual(empty_cls.organic_faces, 0)
            self.assertEqual(empty_cls.recommended_mode, "HYBRID_AUTO")
        finally:
            bm_empty.free()

        # Box / planar grid -> HARD_SURFACE
        bm_box = bmesh.new()
        try:
            bmesh.ops.create_cube(bm_box, size=2.0)
            box_cls = classify_bmesh(bm_box)
            self.assertEqual(box_cls.recommended_mode, "HARD_SURFACE")
            self.assertEqual(box_cls.hard_surface_faces, 6)
            self.assertEqual(box_cls.organic_faces, 0)
            self.assertEqual(box_cls.island_zones, ["HARD_SURFACE"])
        finally:
            bm_box.free()

        bm_grid = bmesh.new()
        try:
            bmesh.ops.create_grid(bm_grid, x_segments=6, y_segments=6, size=2.0)
            grid_cls = classify_bmesh(bm_grid)
            self.assertEqual(grid_cls.recommended_mode, "HARD_SURFACE")
            self.assertEqual(grid_cls.island_zones, ["HARD_SURFACE"])
        finally:
            bm_grid.free()

        # Smooth icosphere -> ORGANIC
        bm_org = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm_org, subdivisions=3, radius=1.0)
            org_cls = classify_bmesh(bm_org)
            self.assertEqual(org_cls.recommended_mode, "ORGANIC")
            self.assertEqual(org_cls.organic_faces, 320)
            self.assertEqual(org_cls.hard_surface_faces, 0)
            self.assertEqual(org_cls.island_zones, ["ORGANIC"])
        finally:
            bm_org.free()

        # Mixed multi-island (cube + smooth icosphere) -> mixed classification
        bm_mixed = bmesh.new()
        try:
            bmesh.ops.create_cube(
                bm_mixed,
                size=2.0,
                matrix=Matrix.Translation((-4.0, 0.0, 0.0)),
            )
            bmesh.ops.create_icosphere(
                bm_mixed,
                subdivisions=3,
                radius=1.0,
                matrix=Matrix.Translation((4.0, 0.0, 0.0)),
            )
            mixed_cls = classify_bmesh(bm_mixed)
            self.assertEqual(len(mixed_cls.island_zones), 2)
            self.assertEqual(set(mixed_cls.island_zones), {"HARD_SURFACE", "ORGANIC"})
            self.assertEqual(mixed_cls.hard_surface_faces, 6)
            self.assertEqual(mixed_cls.organic_faces, 320)
            self.assertEqual(mixed_cls.recommended_mode, "HYBRID_AUTO")
        finally:
            bm_mixed.free()

    def test_remesh_hardsurface_preserves_circular_hole_and_joins_quads(self) -> None:
        from poly_gone.core.remesh_hardsurface import HardSurfaceConfig, remesh_hardsurface_bmesh

        bm = bmesh.new()
        try:
            hole_coords = self._build_plate_with_circular_hole(bm, hole_segs=16, hole_radius=0.5)
            initial_tris = len(bm.faces)
            self.assertGreater(initial_tris, 100)

            report = remesh_hardsurface_bmesh(
                bm,
                HardSurfaceConfig(
                    target_tris=80,
                    strict_budget=True,
                    lock_circular_holes=True,
                    join_quads=True,
                ),
            )
            self.assertGreaterEqual(report.circular_hole_loops_locked, 1)
            self.assertGreater(report.coplanar_dissolved_edges, 20)
            self.assertTrue(report.budget_met)
            self.assertLessEqual(report.final_tris, 80)
            self.assertGreater(report.quad_faces, 0)
            self.assertGreaterEqual(report.quad_ratio, 0.5)
            self.assertEqual(sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary), 0)

            boundary_coords = [v.co for v in bm.verts if v.is_boundary]
            for expected in hole_coords:
                self.assertTrue(
                    any((co - expected).length <= 1e-4 for co in boundary_coords),
                    f"Circular hole vertex {expected} was not preserved",
                )
        finally:
            bm.free()

    def test_symmetry_bisect_mirror_and_weld(self) -> None:
        from poly_gone.core.symmetry import SymmetryConfig, bisect_for_symmetry, mirror_and_weld_symmetry

        # Single-axis X symmetry on closed icosphere
        bm_x = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm_x, subdivisions=3, radius=1.5)
            axes = bisect_for_symmetry(bm_x, SymmetryConfig(axis_x=True))
            self.assertEqual(axes, ("X",))
            self.assertTrue(all(v.co.x >= -1e-5 for v in bm_x.verts))

            rep = mirror_and_weld_symmetry(bm_x, axes)
            self.assertEqual(rep.axes_applied, ("X",))
            self.assertEqual(sum(1 for e in bm_x.edges if not e.is_manifold), 0)
            self.assertEqual(sum(1 for e in bm_x.edges if e.is_boundary), 0)

            verts_coords = [v.co for v in bm_x.verts]
            for co in verts_coords:
                if abs(co.x) > 1e-3:
                    mirrored = Vector((-co.x, co.y, co.z))
                    self.assertTrue(
                        any((other - mirrored).length <= 1e-3 for other in verts_coords),
                        f"Missing X-mirror partner for {co}",
                    )
        finally:
            bm_x.free()

        # Dual-axis X+Y symmetry on open curved grid (verifies welded center seam edges)
        bm_xy = bmesh.new()
        try:
            bmesh.ops.create_grid(bm_xy, x_segments=8, y_segments=8, size=2.0)
            for v in bm_xy.verts:
                v.co.z = 0.25 * (v.co.x * v.co.x + v.co.y * v.co.y)

            axes_xy = bisect_for_symmetry(bm_xy, SymmetryConfig(axis_x=True, axis_y=True))
            self.assertEqual(axes_xy, ("X", "Y"))
            self.assertTrue(all(v.co.x >= -1e-5 and v.co.y >= -1e-5 for v in bm_xy.verts))

            rep_xy = mirror_and_weld_symmetry(bm_xy, axes_xy)
            self.assertEqual(rep_xy.axes_applied, ("X", "Y"))
            self.assertEqual(
                sum(
                    1
                    for e in bm_xy.edges
                    if len(e.link_faces) > 2 or (len(e.link_faces) == 2 and not e.is_contiguous)
                ),
                0,
            )

            # Centerline edges along X=0 and Y=0 must be manifold (2 linked faces), not split seams.
            seam_edges_x = [
                e
                for e in bm_xy.edges
                if abs(e.verts[0].co.x) <= 1e-4 and abs(e.verts[1].co.x) <= 1e-4
            ]
            seam_edges_y = [
                e
                for e in bm_xy.edges
                if abs(e.verts[0].co.y) <= 1e-4 and abs(e.verts[1].co.y) <= 1e-4
            ]
            self.assertGreater(len(seam_edges_x), 0)
            self.assertGreater(len(seam_edges_y), 0)
            self.assertTrue(all(len(e.link_faces) == 2 for e in seam_edges_x + seam_edges_y))
        finally:
            bm_xy.free()

    def test_solve_organic_quads_and_remesh_organic_with_quadwild_fallback(self) -> None:
        from poly_gone.core.remesh_organic import OrganicRemeshConfig, remesh_organic_bmesh
        from poly_gone.core.symmetry import SymmetryConfig
        from poly_gone.pipeline.solver_backends import OrganicSolverConfig, solve_organic_quads

        invalid_qw = "C:/nonexistent_poly_gone_dir/quadwild_missing.exe"

        # 1. solve_organic_quads on dense sphere with invalid QuadWild path -> falls back to QUADRIFLOW
        bm_sphere = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm_sphere, subdivisions=4, radius=1.5)
            solver_res = solve_organic_quads(
                bm_sphere,
                OrganicSolverConfig(
                    target_faces=240,
                    preserve_sharp=True,
                    preserve_boundary=True,
                    quadwild_executable=invalid_qw,
                ),
            )
            self.assertTrue(solver_res.success)
            self.assertEqual(solver_res.backend_used, "QUADRIFLOW")
            self.assertIn("not found", solver_res.fallback_reason.lower())
            self.assertGreater(solver_res.final_faces, 0)
            quad_ratio = sum(1 for f in bm_sphere.faces if len(f.verts) == 4) / len(bm_sphere.faces)
            self.assertGreaterEqual(quad_ratio, 0.85)
        finally:
            bm_sphere.free()

        # 2. remesh_organic_bmesh on dense torus with X symmetry + invalid QuadWild path
        bpy.ops.mesh.primitive_torus_add(
            major_radius=1.5,
            minor_radius=0.5,
            major_segments=48,
            minor_segments=24,
        )
        torus_obj = bpy.context.active_object
        bm_torus = bmesh.new()
        try:
            bm_torus.from_mesh(torus_obj.data)
            report = remesh_organic_bmesh(
                bm_torus,
                OrganicRemeshConfig(
                    target_tris=600,
                    symmetry=SymmetryConfig(axis_x=True),
                    quadwild_executable=invalid_qw,
                ),
            )
            self.assertEqual(report.backend_used, "QUADRIFLOW")
            self.assertEqual(report.symmetry_axes, ("X",))
            self.assertGreaterEqual(report.quad_ratio, 0.85)
            self.assertLess(report.deviation.max_error_pct, 10.0)
            self.assertEqual(sum(1 for e in bm_torus.edges if not e.is_manifold), 0)
        finally:
            bm_torus.free()

    def test_pipeline_and_operator_all_modes_and_symmetry(self) -> None:
        from poly_gone.pipeline.runner import OptimizePipelineConfig, run_optimize_pipeline

        # 1. HARD_SURFACE pipeline with X symmetry
        def build_subdiv_box(bm: bmesh.types.BMesh) -> None:
            bmesh.ops.create_cube(bm, size=2.0)
            bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=4, use_grid_fill=True)

        hs_obj = _create_bmesh_object("Phase3HS", build_subdiv_box)
        hs_rep = run_optimize_pipeline(
            bpy.context,
            hs_obj,
            OptimizePipelineConfig(
                target_tris=120,
                strict_budget=True,
                engine_mode="HARD_SURFACE",
                symmetry_x=True,
                keep_backup=True,
            ),
        )
        self.assertEqual(hs_rep.engine_used, "HARD_SURFACE")
        self.assertEqual(hs_rep.backend_used, "HARD_SURFACE")
        self.assertEqual(hs_rep.symmetry_axes, ("X",))
        self.assertTrue(hs_rep.budget.budget_met)
        self.assertLessEqual(hs_rep.final_tris, 120)
        self.assertGreaterEqual(hs_rep.quad_ratio, 0.5)

        # 2. ORGANIC pipeline with X+Y symmetry + invalid QuadWild fallback
        org_obj = _create_bmesh_object(
            "Phase3Org",
            lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.5),
        )
        org_rep = run_optimize_pipeline(
            bpy.context,
            org_obj,
            OptimizePipelineConfig(
                target_tris=600,
                strict_budget=True,
                engine_mode="ORGANIC",
                symmetry_x=True,
                symmetry_y=True,
                quadwild_executable="C:/nonexistent/quadwild.exe",
                keep_backup=True,
            ),
        )
        self.assertEqual(org_rep.engine_used, "ORGANIC")
        self.assertEqual(org_rep.backend_used, "QUADRIFLOW")
        self.assertEqual(org_rep.symmetry_axes, ("X", "Y"))
        self.assertTrue(org_rep.budget.budget_met)
        self.assertLessEqual(org_rep.final_tris, 600)
        self.assertGreaterEqual(org_rep.quad_ratio, 0.85)

        # 3. HYBRID_AUTO pipeline on mixed multi-island mesh (subdivided cube + icosphere)
        def build_mixed_islands(bm: bmesh.types.BMesh) -> None:
            ret = bmesh.ops.create_cube(bm, size=2.0, matrix=Matrix.Translation((-4.0, 0.0, 0.0)))
            cube_verts = set(ret["verts"])
            cube_edges = [e for e in bm.edges if e.verts[0] in cube_verts and e.verts[1] in cube_verts]
            bmesh.ops.subdivide_edges(bm, edges=cube_edges, cuts=2, use_grid_fill=True)
            bmesh.ops.create_icosphere(
                bm,
                subdivisions=3,
                radius=1.2,
                matrix=Matrix.Translation((4.0, 0.0, 0.0)),
            )

        hyb_obj = _create_bmesh_object("Phase3Hybrid", build_mixed_islands)
        hyb_rep = run_optimize_pipeline(
            bpy.context,
            hyb_obj,
            OptimizePipelineConfig(
                target_tris=320,
                strict_budget=True,
                engine_mode="HYBRID_AUTO",
                keep_backup=True,
            ),
        )
        self.assertEqual(hyb_rep.engine_used, "HYBRID_AUTO")
        self.assertIsNotNone(hyb_rep.classification)
        self.assertIn("HARD_SURFACE", hyb_rep.backend_used)
        self.assertIn("QUADRIFLOW", hyb_rep.backend_used)
        self.assertTrue(hyb_rep.budget.budget_met)
        self.assertLessEqual(hyb_rep.final_tris, 320)

        # 4. bpy.ops.poly_gone.optimize_budget() across all 3 engine_mode settings + symmetry flags
        op_obj = _create_bmesh_object(
            "Phase3OpTarget",
            lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.5),
        )
        bpy.context.view_layer.objects.active = op_obj
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "ADVANCED"
        settings.target_tris = 240
        settings.strict_budget = True
        settings.cull_internals = True
        settings.heal_non_manifold = True
        settings.keep_backup = True

        for mode, sym_x, sym_y in (
            ("HARD_SURFACE", True, False),
            ("ORGANIC", True, True),
            ("HYBRID_AUTO", False, False),
        ):
            settings.engine_mode = mode
            settings.symmetry_x = sym_x
            settings.symmetry_y = sym_y
            settings.symmetry_z = False

            self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
            opt = bpy.context.scene.poly_gone_opt
            self.assertTrue(opt.has_result)
            self.assertTrue(bool(opt.engine_used))
            self.assertTrue(opt.budget_met)
            self.assertLessEqual(opt.final_tris, 240)
            self.assertEqual(bpy.ops.poly_gone.restore_backup(), {"FINISHED"})

    def test_organic_flat_open_planes_and_ultra_tiny_hardsurface(self) -> None:
        from poly_gone.core.remesh_hardsurface import HardSurfaceConfig, remesh_hardsurface_bmesh
        from poly_gone.core.remesh_organic import OrganicRemeshConfig, remesh_organic_bmesh

        # Flat open grids at low target_tris must never be wiped to 0 faces by QuadriFlow bounds explosion.
        for segs in (1, 4):
            bm_plane = bmesh.new()
            try:
                bmesh.ops.create_grid(bm_plane, x_segments=segs, y_segments=segs, size=2.0)
                rep = remesh_organic_bmesh(bm_plane, OrganicRemeshConfig(target_tris=20))
                self.assertGreater(rep.final_tris, 0)
                self.assertGreater(len(bm_plane.faces), 0)
            finally:
                bm_plane.free()

        # Ultra-tiny hard-surface cube (size=1e-10) must not vanish under epsilon floors.
        bm_tiny = bmesh.new()
        try:
            bmesh.ops.create_cube(bm_tiny, size=1e-10)
            bmesh.ops.subdivide_edges(bm_tiny, edges=bm_tiny.edges[:], cuts=1, use_grid_fill=True)
            hs_rep = remesh_hardsurface_bmesh(bm_tiny, HardSurfaceConfig(target_tris=24))
            self.assertGreater(hs_rep.final_tris, 0)
            self.assertGreater(len(bm_tiny.faces), 0)
        finally:
            bm_tiny.free()


class TestPolyGonePhase4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg = importlib.import_module("poly_gone")
        cls.pkg.register()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pkg.unregister()

    def setUp(self) -> None:
        _clear_scene()

    def tearDown(self) -> None:
        from poly_gone.ui.overlay import OverlayManager

        OverlayManager.disable()

    def test_overlay_data_creases_defects_poles_heatmap_and_manager(self) -> None:
        from poly_gone.pipeline.runner import backup_original_object
        from poly_gone.ui.overlay import OverlayManager, build_overlay_data

        # 1. Build mesh containing:
        # - interior 6-valence pole (6-spoke fan surrounded by outer ring)
        # - sharp >=35-deg creases (vertical fin / corner faces)
        # - non-manifold >2-face fin edge
        def build_overlay_features(bm: bmesh.types.BMesh) -> None:
            center = bm.verts.new((0.0, 0.0, 0.0))
            inner_ring = []
            outer_ring = []
            for i in range(6):
                ang = (2.0 * math.pi * i) / 6.0
                inner_ring.append(bm.verts.new((math.cos(ang), math.sin(ang), 0.0)))
                outer_ring.append(bm.verts.new((2.0 * math.cos(ang), 2.0 * math.sin(ang), 0.0)))
            for i in range(6):
                ni = (i + 1) % 6
                bm.faces.new((center, inner_ring[i], inner_ring[ni]))
                bm.faces.new((inner_ring[i], outer_ring[i], outer_ring[ni], inner_ring[ni]))

            # Sharp 90-deg crease flap off an outer boundary edge (opposite edge direction for manifold winding)
            v_top0 = bm.verts.new((outer_ring[0].co.x, outer_ring[0].co.y, 1.0))
            v_top1 = bm.verts.new((outer_ring[1].co.x, outer_ring[1].co.y, 1.0))
            bm.faces.new((outer_ring[1], outer_ring[0], v_top0, v_top1))

            # Non-manifold 3rd face attached to an interior ring edge (keeps center non-boundary)
            fin_tip = bm.verts.new((1.0, 0.5, 1.0))
            bm.faces.new((inner_ring[0], inner_ring[1], fin_tip))

        feat_obj = _create_bmesh_object("OverlayFeatureMesh", build_overlay_features)
        feat_obj.location = Vector((3.0, -2.0, 1.0))
        bpy.context.view_layer.update()

        data = build_overlay_data(feat_obj, crease_angle_rad=math.radians(35.0), heatmap_max_pct=2.0)
        self.assertEqual(data.object_name, feat_obj.name)
        self.assertFalse(data.has_backup_ref)
        self.assertGreater(len(data.crease_lines), 0)
        self.assertEqual(len(data.crease_lines) % 2, 0)
        self.assertGreater(len(data.non_manifold_lines), 0)
        self.assertEqual(len(data.non_manifold_lines) % 2, 0)
        self.assertGreaterEqual(len(data.high_pole_points), 1)
        # World-space transform applied to the 6-valence center vertex at local (0, 0, 0)
        self.assertTrue(
            any((Vector(pt) - feat_obj.location).length <= 1e-4 for pt in data.high_pole_points)
        )

        # 2. Backup deviation heatmap RGBA gradient (green -> yellow -> red, alpha=0.55)
        heat_obj = _create_bmesh_object(
            "OverlayHeatmapMesh",
            lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0),
        )
        backup_original_object(bpy.context, heat_obj)

        bm = bmesh.new()
        try:
            bm.from_mesh(heat_obj.data)
            bm.verts.ensure_lookup_table()
            # Displace top vertex far enough (> 2% of diag=2.0 => >0.04) to hit red,
            # while remaining vertices stay at 0% drift (green).
            top_vert = max(bm.verts, key=lambda v: v.co.z)
            top_vert.co.z += 0.20
            bm.to_mesh(heat_obj.data)
            heat_obj.data.update()
        finally:
            bm.free()

        heat_data = build_overlay_data(heat_obj, crease_angle_rad=math.radians(35.0), heatmap_max_pct=2.0)
        self.assertTrue(heat_data.has_backup_ref)
        self.assertGreater(heat_data.max_drift_pct, 2.0)
        self.assertGreater(len(heat_data.heatmap_tris), 0)
        self.assertEqual(len(heat_data.heatmap_tris) % 3, 0)
        self.assertEqual(len(heat_data.heatmap_colors), len(heat_data.heatmap_tris))
        self.assertTrue(all(abs(c[3] - 0.55) <= 1e-5 for c in heat_data.heatmap_colors))
        # Verify both low-drift green (0, 1, 0) and high-drift red (1, 0, 0) appear in heatmap colors
        self.assertTrue(any(c[0] < 0.1 and c[1] > 0.9 for c in heat_data.heatmap_colors))
        self.assertTrue(any(c[0] > 0.9 and c[1] < 0.1 for c in heat_data.heatmap_colors))

        # 3. Background-safe OverlayManager enable / refresh / disable & toggle_overlay operator
        bpy.context.view_layer.objects.active = heat_obj
        enabled_data = OverlayManager.enable(bpy.context, heat_obj, heatmap_max_pct=2.0)
        self.assertTrue(OverlayManager.is_enabled())
        self.assertIsNotNone(enabled_data)
        refreshed = OverlayManager.refresh(bpy.context, feat_obj, heatmap_max_pct=4.0)
        self.assertIsNotNone(refreshed)
        self.assertEqual(OverlayManager.get_cached_data().object_name, feat_obj.name)
        OverlayManager.disable()
        self.assertFalse(OverlayManager.is_enabled())
        self.assertIsNone(OverlayManager.get_cached_data())

        self.assertEqual(bpy.ops.poly_gone.toggle_overlay(), {"FINISHED"})
        self.assertTrue(OverlayManager.is_enabled())
        self.assertTrue(bpy.context.scene.poly_gone.show_overlay)
        self.assertEqual(bpy.ops.poly_gone.toggle_overlay(), {"FINISHED"})
        self.assertFalse(OverlayManager.is_enabled())
        self.assertFalse(bpy.context.scene.poly_gone.show_overlay)

    def test_presets_switching_and_json_roundtrip(self) -> None:
        import tempfile

        from poly_gone.pipeline.presets import (
            PRESETS,
            build_pipeline_config_from_settings,
            export_settings_json,
            import_settings_json,
        )

        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "ADVANCED"
        for preset_id, profile in PRESETS.items():
            settings.preset = preset_id
            self.assertEqual(settings.engine_mode, profile.engine_mode)
            self.assertEqual(settings.strict_budget, profile.strict_budget)
            self.assertEqual(settings.cull_internals, profile.cull_internals)
            self.assertEqual(settings.heal_non_manifold, profile.heal_non_manifold)
            self.assertEqual(settings.force_watertight, profile.force_watertight)
            self.assertEqual(settings.dissolve_coplanar, profile.dissolve_coplanar)
            self.assertEqual(settings.lock_features, profile.lock_features)
            self.assertAlmostEqual(settings.aggressiveness, profile.aggressiveness, places=4)

            cfg = build_pipeline_config_from_settings(settings)
            self.assertEqual(cfg.engine_mode, profile.engine_mode)
            self.assertEqual(cfg.force_watertight, profile.force_watertight)

        # Configure custom values, export JSON, mutate settings, and verify round-trip import
        settings.preset = "GAME_ASSET"
        settings.engine_mode = "HARD_SURFACE"
        settings.target_tris = 1450
        settings.strict_budget = False
        settings.crease_angle = math.radians(47.5)
        settings.aggressiveness = 8.25
        settings.symmetry_x = True
        settings.symmetry_y = False
        settings.symmetry_z = True
        settings.keep_backup = False

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "custom_preset.json"
            export_settings_json(settings, json_path)
            self.assertTrue(json_path.is_file())

            settings.preset = "SUBD_READY"
            settings.target_tris = 500
            settings.strict_budget = True
            settings.symmetry_x = False
            settings.symmetry_z = False
            settings.keep_backup = True

            import_settings_json(settings, json_path)
            self.assertEqual(settings.preset, "GAME_ASSET")
            self.assertEqual(settings.engine_mode, "HARD_SURFACE")
            self.assertEqual(settings.target_tris, 1450)
            self.assertFalse(settings.strict_budget)
            self.assertAlmostEqual(settings.crease_angle, math.radians(47.5), places=4)
            self.assertAlmostEqual(settings.aggressiveness, 8.25, places=4)
            self.assertTrue(settings.symmetry_x)
            self.assertFalse(settings.symmetry_y)
            self.assertTrue(settings.symmetry_z)
            self.assertFalse(settings.keep_backup)

            # Verify operators export_preset / import_preset and invalid JSON guard
            op_path = Path(tmpdir) / "op_preset.json"
            self.assertEqual(
                bpy.ops.poly_gone.export_preset(filepath=str(op_path)),
                {"FINISHED"},
            )
            settings.target_tris = 200
            self.assertEqual(
                bpy.ops.poly_gone.import_preset(filepath=str(op_path)),
                {"FINISHED"},
            )
            self.assertEqual(settings.target_tris, 1450)

            bad_path = Path(tmpdir) / "bad.json"
            bad_path.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                import_settings_json(settings, bad_path)

    def test_batch_optimize_skips_backups_and_restores(self) -> None:
        from poly_gone.pipeline.batch import (
            collect_target_mesh_objects,
            restore_batch_backups,
            run_batch_optimize,
        )
        from poly_gone.pipeline.runner import OptimizePipelineConfig, backup_original_object

        batch_col = bpy.data.collections.new("BatchTargets")
        bpy.context.scene.collection.children.link(batch_col)

        obj_a = _create_bmesh_object(
            "BatchMeshA",
            lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.2),
        )
        obj_b = _create_bmesh_object(
            "BatchMeshB",
            lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.9),
        )
        stray_backup = _create_bmesh_object(
            "Stray_PG_Backup",
            lambda bm: bmesh.ops.create_cube(bm, size=1.0),
        )
        empty_obj = bpy.data.objects.new("BatchEmpty", None)
        bpy.context.scene.collection.objects.link(empty_obj)

        for obj in (obj_a, obj_b, stray_backup, empty_obj):
            batch_col.objects.link(obj)
            obj.select_set(True)

        # Create real backup in _PolyGone_Backups and ensure backup object is selected too
        real_backup = backup_original_object(bpy.context, obj_a)
        real_backup.select_set(True)

        selected_targets = collect_target_mesh_objects(bpy.context, scope="SELECTED")
        self.assertEqual({o.name for o in selected_targets}, {"BatchMeshA", "BatchMeshB"})

        col_targets = collect_target_mesh_objects(
            bpy.context,
            scope="COLLECTION",
            collection=batch_col,
        )
        self.assertEqual({o.name for o in col_targets}, {"BatchMeshA", "BatchMeshB"})

        # Direct batch optimize + restore (passing real_backup & stray_backup explicitly too -> skipped)
        report = run_batch_optimize(
            bpy.context,
            [obj_a, obj_b, real_backup, stray_backup],
            OptimizePipelineConfig(target_tris=90, strict_budget=True, keep_backup=True, max_deviation_pct=10.0),
        )
        self.assertEqual(report.total_objects, 4)
        self.assertEqual(report.succeeded, 2)
        self.assertEqual(report.skipped, 2)
        self.assertEqual(report.failed, 0)
        self.assertLessEqual(len(obj_a.data.polygons), 90)
        self.assertLessEqual(len(obj_b.data.polygons), 90)

        restored_count = restore_batch_backups(bpy.context, [obj_a, obj_b, stray_backup])
        self.assertEqual(restored_count, 2)
        self.assertEqual(len(obj_a.data.polygons), 320)
        self.assertEqual(len(obj_b.data.polygons), 320)

        # Operator round-trip via COLLECTION scope
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "ADVANCED"
        settings.batch_scope = "COLLECTION"
        settings.batch_collection = batch_col
        settings.target_tris = 80
        self.addCleanup(settings.property_unset, "max_deviation_pct")
        settings.max_deviation_pct = 10.0  # 80 tris cannot follow a sphere closely.
        settings.strict_budget = True
        settings.keep_backup = True

        self.assertEqual(bpy.ops.poly_gone.batch_optimize(), {"FINISHED"})
        batch_state = bpy.context.scene.poly_gone_batch
        self.assertTrue(batch_state.has_result)
        self.assertEqual(batch_state.succeeded, 2)
        self.assertEqual(batch_state.failed, 0)
        self.assertLessEqual(batch_state.total_final_tris, 160)

        self.assertEqual(bpy.ops.poly_gone.batch_restore(), {"FINISHED"})
        self.assertEqual(len(obj_a.data.polygons), 320)
        self.assertEqual(len(obj_b.data.polygons), 320)

    def test_guide_crease_operators_in_edit_mode(self) -> None:
        from poly_gone.ui.overlay import OverlayManager, build_overlay_data

        obj = _create_bmesh_object(
            "GuideCreaseGrid",
            lambda bm: bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=2.0),
        )
        bpy.context.view_layer.objects.active = obj

        # Initially coplanar interior edges have no sharp/seam creases.
        initial_ov = build_overlay_data(obj, crease_angle_rad=math.radians(35.0))
        self.assertEqual(len(initial_ov.crease_lines), 0)

        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bpy.ops.mesh.select_all(action="DESELECT")
            bm_edit = bmesh.from_edit_mesh(obj.data)
            bm_edit.edges.ensure_lookup_table()
            interior_edges = [e for e in bm_edit.edges if len(e.link_faces) == 2]
            self.assertGreater(len(interior_edges), 0)
            for edge in interior_edges:
                edge.select_set(True)
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

            OverlayManager.enable(bpy.context, obj)
            self.assertEqual(bpy.ops.poly_gone.mark_guide_crease(), {"FINISHED"})

            bm_edit = bmesh.from_edit_mesh(obj.data)
            for edge in bm_edit.edges:
                if edge.select:
                    self.assertTrue(edge.seam)
                    self.assertFalse(edge.smooth)

            cached = OverlayManager.get_cached_data()
            self.assertIsNotNone(cached)
            self.assertEqual(len(cached.crease_lines), len(interior_edges) * 2)

            self.assertEqual(bpy.ops.poly_gone.clear_guide_crease(), {"FINISHED"})
            bm_edit = bmesh.from_edit_mesh(obj.data)
            for edge in bm_edit.edges:
                if edge.select:
                    self.assertFalse(edge.seam)
                    self.assertTrue(edge.smooth)

            cached_after = OverlayManager.get_cached_data()
            self.assertIsNotNone(cached_after)
            self.assertEqual(len(cached_after.crease_lines), 0)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

    def test_benchmark_suite_passes(self) -> None:
        from poly_gone.tests.benchmark import run_benchmark_suite

        results = run_benchmark_suite(verbose=True)
        self.assertEqual(len(results), 4)
        self.assertEqual(
            {r.name for r in results},
            {"AI_FUSED_SOUP", "CAD_BOOLEAN_PLATE", "ORGANIC_SCAN", "KITBASH_SOLIDS"},
        )
        for res in results:
            self.assertTrue(res.budget_met, f"{res.name} failed strict budget")
            self.assertEqual(res.final_non_manifold_edges, 0, f"{res.name} left non-manifold edges")

    def test_epic4_cold_audit_regressions(self) -> None:
        import json
        import tempfile
        from types import SimpleNamespace

        from poly_gone.core.repair import repair_bmesh
        from poly_gone.pipeline.batch import restore_batch_backups
        from poly_gone.pipeline.presets import import_settings_json
        from poly_gone.pipeline.runner import backup_original_object
        from poly_gone.ui import _on_load_pre
        from poly_gone.ui.overlay import OverlayManager, build_overlay_data

        # 1. Sparse JSON import resets modified fields even when settings.preset already matches.
        settings = bpy.context.scene.poly_gone
        settings.preset = "GAME_ASSET"
        settings.strict_budget = True
        with tempfile.TemporaryDirectory() as tmpdir:
            sparse_path = Path(tmpdir) / "sparse.json"
            sparse_path.write_text(
                json.dumps({"schema_version": 1, "preset": "GAME_ASSET", "target_tris": 777}),
                encoding="utf-8",
            )
            import_settings_json(settings, sparse_path)
            self.assertFalse(settings.strict_budget)
            self.assertEqual(settings.target_tris, 777)

        # 2. '//' relative path on unsaved blend cancels cleanly without WinError/PermissionError.
        self.assertEqual(bpy.ops.poly_gone.export_preset(filepath="//unsaved_preset.json"), {"CANCELLED"})
        self.assertEqual(bpy.ops.poly_gone.import_preset(filepath="//unsaved_preset.json"), {"CANCELLED"})

        # 3. restore_batch_backups isolates broken objects and still restores valid ones.
        obj_valid = _create_bmesh_object("BatchRestoreValid", lambda bm: bmesh.ops.create_cube(bm, size=2.0))
        backup_original_object(bpy.context, obj_valid)
        broken_obj = SimpleNamespace(type="MESH", data=True, name="BrokenMock", users_collection=())
        restored_count = restore_batch_backups(bpy.context, [broken_obj, obj_valid])
        self.assertEqual(restored_count, 1)

        # 4. load_pre + repair_mesh re-enables OverlayManager when settings.show_overlay is True.
        bpy.context.view_layer.objects.active = obj_valid
        settings.show_overlay = True
        OverlayManager.enable(bpy.context, obj_valid)
        _on_load_pre("")
        self.assertFalse(OverlayManager.is_enabled())
        self.assertEqual(bpy.ops.poly_gone.repair_mesh(), {"FINISHED"})
        self.assertTrue(OverlayManager.is_enabled())
        OverlayManager.disable()

        # 5. NaN vertex and NaN heatmap_max_pct never poison overlay or repair_bmesh.
        nan_obj = _create_bmesh_object("NaNSafeObj", lambda bm: bmesh.ops.create_cube(bm, size=2.0))
        backup_original_object(bpy.context, nan_obj)
        bm_nan = bmesh.new()
        bm_nan.from_mesh(nan_obj.data)
        bm_nan.verts.ensure_lookup_table()
        bm_nan.verts[0].co.x = float("nan")
        bm_nan.to_mesh(nan_obj.data)
        ov_data = build_overlay_data(nan_obj, heatmap_max_pct=float("nan"))
        self.assertTrue(all(math.isfinite(c) for pt in ov_data.heatmap_tris for c in pt))
        self.assertTrue(all(math.isfinite(ch) for col in ov_data.heatmap_colors for ch in col))
        repair_bmesh(bm_nan)
        self.assertTrue(all(math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z) for v in bm_nan.verts))
        bm_nan.free()


class TestPolyGonePhase5(unittest.TestCase):
    """Phase 5 structure preservation, 1.5M+ coarse funnel, separator, HUD & UI tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg = importlib.import_module("poly_gone")
        cls.pkg.register()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pkg.unregister()

    def setUp(self) -> None:
        _clear_scene()

    def tearDown(self) -> None:
        from poly_gone.ui.overlay import OverlayManager
        from poly_gone.ui.progress import cancel_active_progress

        cancel_active_progress(bpy.context)
        OverlayManager.disable()

    def test_structure_preservation_beveled_cad_and_open_shells(self) -> None:
        from poly_gone.core.remesh_organic import OrganicRemeshConfig, remesh_organic_bmesh
        from poly_gone.pipeline.runner import OptimizePipelineConfig, run_optimize_pipeline

        # 1. Multi-part beveled CAD assembly (housing + 4 fasteners, 2 materials) -> 50% budget
        def build_cad_assembly(bm: bmesh.types.BMesh) -> None:
            ret = bmesh.ops.create_cube(bm, size=2.0)
            verts = ret["verts"]
            edges = list({e for v in verts for e in v.link_edges})
            bmesh.ops.bevel(bm, geom=edges, offset=0.15, segments=3, affect="EDGES")
            for f in bm.faces:
                f.material_index = 0
                f.smooth = True
            for i, (px, py) in enumerate(((-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6))):
                ret_b = bmesh.ops.create_cone(
                    bm,
                    cap_ends=True,
                    cap_tris=False,
                    segments=12,
                    radius1=0.08,
                    radius2=0.08,
                    depth=0.2,
                    matrix=Matrix.Translation((px, py, 1.05)),
                )
                for v in ret_b["verts"]:
                    for f in v.link_faces:
                        f.material_index = 1

        cad_obj = _create_bmesh_object("Epic5CADAssembly", build_cad_assembly)
        cad_obj.data.materials.append(bpy.data.materials.new("BodyMat"))
        cad_obj.data.materials.append(bpy.data.materials.new("BoltMat"))
        init_tris = sum(max(1, len(p.vertices) - 2) for p in cad_obj.data.polygons)

        rep = run_optimize_pipeline(
            bpy.context,
            cad_obj,
            OptimizePipelineConfig(
                target_tris=max(200, init_tris // 2),
                engine_mode="HYBRID_AUTO",
                keep_backup=False,
            ),
        )
        self.assertEqual(rep.engine_used, "HARD_SURFACE")
        self.assertLessEqual(rep.budget.deviation.max_error_pct, 0.5)
        bm_chk = bmesh.new()
        try:
            bm_chk.from_mesh(cad_obj.data)
            self.assertEqual(sum(1 for e in bm_chk.edges if e.is_boundary), 0)
            mats_present = {f.material_index for f in bm_chk.faces}
            self.assertEqual(mats_present, {0, 1})
            from poly_gone.core._mesh_utils import collect_face_islands
            self.assertEqual(len(collect_face_islands(bm_chk)), 5)
        finally:
            bm_chk.free()

        # 2. Open-ended tube CAD shell -> never capped shut even under ORGANIC mode
        bm_tube = bmesh.new()
        try:
            bmesh.ops.create_cone(bm_tube, cap_ends=False, segments=24, radius1=1.0, radius2=1.0, depth=2.0)
            bm_tube.normal_update()
            org_rep = remesh_organic_bmesh(
                bm_tube,
                OrganicRemeshConfig(target_tris=400, force_watertight=False),
            )
            self.assertGreater(sum(1 for e in bm_tube.edges if e.is_boundary), 0)
            self.assertGreater(org_rep.final_tris, 0)
        finally:
            bm_tube.free()

    def _report_time(self, what: str, seconds: float) -> None:
        """Print a timing. Test machines vary a lot, so only a runaway fails."""
        print(f"TIME {what}: {seconds:.2f} s")
        self.assertLess(seconds, 60.0, f"{what} ran away")

    def test_large_mesh_audit_benchmark_and_coarse_funnel(self) -> None:
        import time
        from poly_gone.core.audit import audit_mesh
        from poly_gone.pipeline.runner import OptimizePipelineConfig, run_optimize_pipeline
        from poly_gone.ui.overlay import OverlayManager

        # 1. >1.5M triangle synthetic hard-surface mesh (3 subdivided cubes: 210^2 * 6 * 2 * 3 = 1,587,600 tris)
        bm_big = bmesh.new()
        try:
            for ox in (-3.5, 0.0, 3.5):
                ret = bmesh.ops.create_cube(bm_big, size=2.0, matrix=Matrix.Translation((ox, 0.0, 0.0)))
                c_verts = set(ret["verts"])
                c_edges = [e for e in bm_big.edges if e.verts[0] in c_verts and e.verts[1] in c_verts]
                bmesh.ops.subdivide_edges(bm_big, edges=c_edges, cuts=209, use_grid_fill=True)
            big_mesh = bpy.data.meshes.new("Epic5BigMesh")
            bm_big.to_mesh(big_mesh)
        finally:
            bm_big.free()

        big_obj = bpy.data.objects.new("Epic5BigObj", big_mesh)
        bpy.context.scene.collection.objects.link(big_obj)
        bpy.context.view_layer.objects.active = big_obj
        big_obj.select_set(True)

        t0 = time.perf_counter()
        audit_rep = audit_mesh(big_obj)
        audit_elapsed = time.perf_counter() - t0
        self.assertGreater(audit_rep.tri_count, 1_500_000)
        self.assertEqual(audit_rep.island_count, 3)
        self._report_time("Check Model on 1.5M triangles", audit_elapsed)

        opt_rep = run_optimize_pipeline(
            bpy.context,
            big_obj,
            OptimizePipelineConfig(
                target_tris=40_000,
                strict_budget=True,
                engine_mode="HARD_SURFACE",
                keep_backup=True,
            ),
        )
        self.assertTrue(opt_rep.coarse_funnel_used)
        self.assertGreater(opt_rep.proxy_ref_tris, 0)
        self.assertLessEqual(opt_rep.proxy_ref_tris, 250_000)
        self.assertLessEqual(opt_rep.final_tris, 40_000)
        self.assertTrue(opt_rep.budget.budget_met)

        # Capped overlay rebuild against >1.5M backup completes quickly without crashing.
        t_ov = time.perf_counter()
        ov = OverlayManager.enable(bpy.context, big_obj)
        self.assertIsNotNone(ov)
        self._report_time("Check View on 1.5M triangles", time.perf_counter() - t_ov)
        OverlayManager.disable()

        # 2. ORGANIC > 200K unconditionally triggers coarse pre-pass even when target_tris=100K (subdivisions=8 => 327,680 tris).
        org_big = _create_bmesh_object(
            "Epic5Org327K",
            lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=8, radius=2.0),
        )
        org_rep = run_optimize_pipeline(
            bpy.context,
            org_big,
            OptimizePipelineConfig(
                target_tris=100_000,
                engine_mode="ORGANIC",
                keep_backup=False,
            ),
        )
        self.assertGreater(org_rep.initial_tris, 200_000)
        self.assertTrue(org_rep.coarse_funnel_used)
        self.assertLessEqual(org_rep.final_tris, 100_000)

    def test_mesh_separator_surface_profiles_open_cuts_and_proportional_batch(self) -> None:
        from poly_gone.core.separate import (
            SeparateConfig,
            merge_separated_parts,
            separate_mesh_object,
        )
        from poly_gone.pipeline.batch import run_batch_optimize
        from poly_gone.pipeline.runner import OptimizePipelineConfig, restore_original_object, run_optimize_pipeline

        # 1. Mixed assembly -> BY_SURFACE_ZONE + HardSurface_Parts / Organic_Parts sub-collections
        def build_mixed(bm: bmesh.types.BMesh) -> None:
            ret = bmesh.ops.create_cube(bm, size=2.0, matrix=Matrix.Translation((-3.0, 0.0, 0.0)))
            cv = set(ret["verts"])
            ce = [e for e in bm.edges if e.verts[0] in cv and e.verts[1] in cv]
            bmesh.ops.subdivide_edges(bm, edges=ce, cuts=2, use_grid_fill=True)
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.1, matrix=Matrix.Translation((3.0, 0.0, 0.0)))

        mixed_obj = _create_bmesh_object("Epic5MixedSep", build_mixed)
        sep_rep = separate_mesh_object(
            bpy.context,
            mixed_obj,
            SeparateConfig(separation_mode="BY_SURFACE_ZONE", separation_surface_type="AUTO_DETECT"),
        )
        self.assertEqual(sep_rep.hard_surface_parts, 1)
        self.assertEqual(sep_rep.organic_parts, 1)
        self.assertIn("Epic5MixedSep_HardSurface_Parts", sep_rep.sub_collections)
        self.assertIn("Epic5MixedSep_Organic_Parts", sep_rep.sub_collections)

        parts = [bpy.data.objects[n] for n in sep_rep.created_objects]
        batch_rep = run_batch_optimize(
            bpy.context,
            parts,
            OptimizePipelineConfig(target_tris=400, strict_budget=True, engine_mode="HYBRID_AUTO"),
            budget_allocation_mode="TOTAL_BUDGET",
            honor_engine_override=True,
        )
        self.assertEqual(batch_rep.succeeded, 2)
        self.assertEqual(batch_rep.budget_allocation_mode, "TOTAL_BUDGET")
        self.assertLessEqual(batch_rep.total_final_tris, 450)

        merge_rep = merge_separated_parts(bpy.context, parts, target_name="Epic5Merged")
        self.assertGreater(merge_rep.total_tris, 0)
        self.assertTrue(restore_original_object(bpy.context, mixed_obj))
        self.assertIn(mixed_obj.name, bpy.context.scene.collection.objects)

        # 2. Monolithic ORGANIC AUTO stays un-chunked; HARD_SURFACE SPATIAL_CHUNKS stamps open-cut & off-origin flags.
        org_mono = _create_bmesh_object("Epic5OrgMono", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.5))
        org_sep = separate_mesh_object(
            bpy.context,
            org_mono,
            SeparateConfig(separation_mode="AUTO", separation_surface_type="ORGANIC", max_chunk_tris=500),
        )
        self.assertTrue(org_sep.skipped_spatial_for_organic)
        self.assertEqual(org_sep.spatial_chunks_created, 0)

        hs_mono = _create_bmesh_object("Epic5HSMono", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.5))
        hs_sep = separate_mesh_object(
            bpy.context,
            hs_mono,
            SeparateConfig(separation_mode="SPATIAL_CHUNKS", separation_surface_type="HARD_SURFACE", max_chunk_tris=600),
        )
        self.assertGreater(hs_sep.spatial_chunks_created, 1)
        chunk_obj = bpy.data.objects[hs_sep.created_objects[0]]
        self.assertTrue(bool(chunk_obj.get("poly_gone_has_open_cut")))
        self.assertTrue(bool(chunk_obj.get("poly_gone_off_origin_part")))
        chunk_rep = run_optimize_pipeline(
            bpy.context,
            chunk_obj,
            OptimizePipelineConfig(target_tris=200, symmetry_x=True, engine_mode="HARD_SURFACE", keep_backup=False),
        )
        self.assertEqual(chunk_rep.symmetry_axes, ())

    def test_modal_session_subprocess_qem_prompt_and_panel_registration(self) -> None:
        from poly_gone.pipeline.presets import export_settings_json, import_settings_json
        from poly_gone.pipeline.runner import OptimizePipelineConfig, create_optimize_session
        from poly_gone.ui.panels import (
            POLYGONE_PT_advanced,
            POLYGONE_PT_batch,
            POLYGONE_PT_diagnostics,
            POLYGONE_PT_main,
            POLYGONE_PT_overlay,
            POLYGONE_PT_separator,
        )
        from poly_gone.ui.progress import SubprocessQEMJob, get_progress_state

        # 1. OptimizePipelineSession abort leaves mesh unmutated and cleans fresh backup.
        obj = _create_bmesh_object("Epic5AbortObj", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0))
        init_poly_count = len(obj.data.polygons)
        sess = create_optimize_session(
            bpy.context,
            obj,
            OptimizePipelineConfig(target_tris=120, keep_backup=True),
        )
        self.assertEqual(sess.step(), "running")
        sess.abort()
        self.assertEqual(len(obj.data.polygons), init_poly_count)
        self.assertIsNone(obj.get("poly_gone_backup_name"))

        # 2. SubprocessQEMJob isolated run works cleanly
        import numpy as np
        import tempfile

        sub_obj = _create_bmesh_object("Epic5SubQEMObj", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0))
        pts = np.array([[v.co.x, v.co.y, v.co.z] for v in sub_obj.data.vertices], dtype=np.float64)
        sub_obj.data.calc_loop_triangles()
        tris = np.array([lt.vertices[:] for lt in sub_obj.data.loop_triangles], dtype=np.int32)
        job = SubprocessQEMJob(pts, tris, target_tris=400, agg=5.0, preserve_border=True)
        status = job.wait(timeout=15.0)
        self.assertEqual(status, "done")
        out_pts, out_tris = job.read_result()
        self.assertGreater(len(out_pts), 0)
        self.assertLessEqual(len(out_tris), 500)
        job.cleanup()

        # 3. Parent-first panel registration, DEFAULT_CLOSED child panels, and new preset JSON keys
        for panel_cls in (
            POLYGONE_PT_main,
            POLYGONE_PT_diagnostics,
            POLYGONE_PT_separator,
            POLYGONE_PT_advanced,
            POLYGONE_PT_overlay,
            POLYGONE_PT_batch,
        ):
            self.assertTrue(hasattr(bpy.types, panel_cls.__name__))
            if panel_cls is not POLYGONE_PT_main:
                self.assertEqual(panel_cls.bl_parent_id, "POLYGONE_PT_main")
                self.assertIn("DEFAULT_CLOSED", panel_cls.bl_options)

        settings = bpy.context.scene.poly_gone
        settings.separation_surface_type = "HARD_SURFACE"
        settings.max_deviation_pct = 2.25
        with tempfile.TemporaryDirectory() as tmpdir:
            p_path = Path(tmpdir) / "epic5_preset.json"
            export_settings_json(settings, p_path)
            settings.separation_surface_type = "ORGANIC"
            settings.max_deviation_pct = 5.0
            import_settings_json(settings, p_path)
            self.assertEqual(settings.separation_surface_type, "HARD_SURFACE")
            self.assertAlmostEqual(settings.max_deviation_pct, 2.25, places=3)

        self.assertFalse(get_progress_state().active)

    def test_epic5_cold_audit_regressions(self) -> None:
        from poly_gone.core.separate import (
            SeparateConfig,
            merge_separated_parts,
            separate_mesh_object,
        )
        from poly_gone.pipeline.runner import OptimizePipelineConfig, run_optimize_pipeline

        # 1. NaN and Inf (FLT_MAX-clamped) vertices on >200K ORGANIC funnel never crash or wipe mesh to 0 faces
        nan_org = _create_bmesh_object(
            "Epic5NaNOrg",
            lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=8, radius=2.0),
        )
        nan_org.data.vertices[0].co.x = float("nan")
        nan_org.data.vertices[1].co.x = float("inf")
        nan_org.data.update()
        nan_rep = run_optimize_pipeline(
            bpy.context,
            nan_org,
            OptimizePipelineConfig(target_tris=4000, engine_mode="ORGANIC", keep_backup=False),
        )
        self.assertGreater(nan_rep.final_tris, 0)
        self.assertGreater(len(nan_org.data.polygons), 0)

        # 2. merge_separated_parts handles singular zero-scale transforms & >8 UV layers safely
        uv_parts = []
        for idx in range(5):
            part = _create_bmesh_object(f"Epic5UVPart_{idx}", lambda bm: bmesh.ops.create_cube(bm, size=1.0))
            part.data.uv_layers.new(name=f"UV_{idx}_A")
            part.data.uv_layers.new(name=f"UV_{idx}_B")
            if idx == 0:
                part.scale = (0.0, 0.0, 0.0)
            uv_parts.append(part)
        bpy.context.view_layer.update()
        merge_rep = merge_separated_parts(bpy.context, uv_parts, target_name="Epic5MergedUV8")
        self.assertGreater(merge_rep.total_tris, 0)
        self.assertEqual(len(merge_rep.uv_layer_names), 8)
        self.assertTrue(any("8-UV-layer cap" in w for w in merge_rep.warnings))

        # 3. Duplicated object creates its own owned backup & >49-char long names clean up prior split collections
        long_name = "X" * 54
        obj_a = _create_bmesh_object(long_name, lambda bm: bmesh.ops.create_cube(bm, size=1.0))
        rep_a1 = separate_mesh_object(bpy.context, obj_a, SeparateConfig(separation_mode="AUTO"))
        rep_a2 = separate_mesh_object(bpy.context, obj_a, SeparateConfig(separation_mode="AUTO"))
        self.assertEqual(len(rep_a1.created_objects), 1)
        self.assertEqual(len(rep_a2.created_objects), 1)
        owned_cols = [c for c in bpy.data.collections if c.get("poly_gone_split_source") == obj_a.name]
        self.assertEqual(len(owned_cols), 1)

        obj_dup = obj_a.copy()
        obj_dup.data = obj_a.data.copy()
        bpy.context.scene.collection.objects.link(obj_dup)
        rep_dup = separate_mesh_object(bpy.context, obj_dup, SeparateConfig(separation_mode="AUTO"))
        self.assertNotEqual(rep_dup.backup_object_name, rep_a2.backup_object_name)


class TestPolyGonePhase6(unittest.TestCase):
    """Phase 6 clean quad topology, QuadLoom subprocess isolation, Rearrange Topo & Easy-Mode UI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg = importlib.import_module("poly_gone")
        cls.pkg.register()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pkg.unregister()

    def setUp(self) -> None:
        _clear_scene()

    def tearDown(self) -> None:
        from poly_gone.ui.overlay import OverlayManager
        from poly_gone.ui.progress import cancel_active_progress

        cancel_active_progress(bpy.context)
        OverlayManager.disable()

    def _build_beveled_holed_plate(self, name: str = "Epic6Plate") -> bpy.types.Object:
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        plate = bpy.context.active_object
        plate.name = name
        plate.scale = (1.5, 1.0, 0.35)
        bpy.ops.object.transform_apply(scale=True)
        bev = plate.modifiers.new("Bev", "BEVEL")
        bev.width = 0.06
        bev.segments = 2
        bpy.ops.object.modifier_apply(modifier=bev.name)

        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.4, depth=2.0)
        cyl = bpy.context.active_object
        bpy.ops.object.select_all(action="DESELECT")
        plate.select_set(True)
        bpy.context.view_layer.objects.active = plate
        bmod = plate.modifiers.new("Bool", "BOOLEAN")
        bmod.operation = "DIFFERENCE"
        bmod.object = cyl
        bpy.ops.object.modifier_apply(modifier=bmod.name)
        bpy.data.objects.remove(cyl, do_unlink=True)

        # Add 2 materials + UV map so attribute transfer is tested end-to-end.
        # Blender 5.3 BOOLEAN may leave a leading empty (None) material slot on the mesh.
        plate.data.materials.clear()
        plate.data.materials.append(bpy.data.materials.new("PlateBody"))
        plate.data.materials.append(bpy.data.materials.new("HoleRim"))
        uv = plate.data.uv_layers.new(name="UVMap")
        for poly in plate.data.polygons:
            poly.material_index = 1 if abs(poly.center.z) < 0.30 and poly.center.length < 0.8 else 0
            for li in poly.loop_indices:
                v = plate.data.vertices[plate.data.loops[li].vertex_index].co
                uv.data[li].uv = (v.x * 0.25 + 0.5, v.y * 0.25 + 0.5)

        tmod = plate.modifiers.new("Tri", "TRIANGULATE")
        bpy.ops.object.modifier_apply(modifier=tmod.name)
        return plate

    def test_quadloom_clean_quads_uvs_materials_and_dll_isolation(self) -> None:
        from poly_gone.core.topology_metrics import measure_mesh_topology
        from poly_gone.pipeline.feature_quad_backend import (
            QuadLoomConfig,
            is_quadloom_available,
            run_quadloom_on_mesh,
        )
        from poly_gone.pipeline.runner import OptimizePipelineConfig, run_optimize_pipeline

        self.assertTrue(is_quadloom_available())
        self.assertNotIn("quadloom_native", sys.modules)

        plate = self._build_beveled_holed_plate("Epic6QLPlate")
        dense = plate.modifiers.new("Dense", "SUBSURF")  # The target must be below the original.
        dense.subdivision_type, dense.levels = "SIMPLE", 2
        bpy.ops.object.modifier_apply(modifier=dense.name)
        ref_mesh = plate.data.copy()
        try:
            with mock.patch("poly_gone.pipeline.runner._solve_with_loops", return_value=False):
                rep = run_optimize_pipeline(
                    bpy.context,
                    plate,
                    OptimizePipelineConfig(
                        target_tris=1400,
                        engine_mode="HARD_SURFACE",
                        topology_goal="CLEAN_QUADS",
                        keep_backup=True,
                    ),
                )
            self.assertEqual(rep.topology_goal, "CLEAN_QUADS")
            self.assertEqual(rep.backend_used, "QUADLOOM")
            self.assertGreaterEqual(rep.quad_ratio, 0.90)
            self.assertIsNotNone(rep.val4_ratio)
            self.assertGreaterEqual(rep.val4_ratio, 0.85)
            self.assertLessEqual(rep.pole_6p_ratio, 0.05)
            self.assertLessEqual(rep.budget.deviation.max_error_pct, 1.5)
            self.assertGreaterEqual(len(plate.data.uv_layers), 1)
            self.assertEqual(len(plate.data.materials), 2)
            self.assertEqual({p.material_index for p in plate.data.polygons}, {0, 1})
            self.assertNotIn("quadloom_native", sys.modules)
        finally:
            bpy.data.meshes.remove(ref_mesh)

        # Direct target_quads=0 rejection & non-manifold 3-tri T-junction face-cap guard
        bm_tj = bmesh.new()
        try:
            v0 = bm_tj.verts.new((0.0, 0.0, 0.0))
            v1 = bm_tj.verts.new((1.0, 0.0, 0.0))
            v2 = bm_tj.verts.new((0.0, 1.0, 0.0))
            v3 = bm_tj.verts.new((0.0, 0.0, 1.0))
            v4 = bm_tj.verts.new((0.0, -1.0, 0.0))
            bm_tj.faces.new((v0, v1, v2))
            bm_tj.faces.new((v0, v1, v3))
            bm_tj.faces.new((v0, v1, v4))
            tj_src = bpy.data.meshes.new("TJ_Src")
            tj_dst = bpy.data.meshes.new("TJ_Dst")
            bm_tj.to_mesh(tj_src)
        finally:
            bm_tj.free()

        try:
            ok0, _, _ = run_quadloom_on_mesh(tj_src, tj_dst, QuadLoomConfig(target_quads=0))
            self.assertFalse(ok0)
            ok_tj, res_tj, _ = run_quadloom_on_mesh(tj_src, tj_dst, QuadLoomConfig(target_quads=40))
            if res_tj is not None:
                self.assertLessEqual(res_tj.face_count, 500)
            self.assertNotIn("quadloom_native", sys.modules)
        finally:
            bpy.data.meshes.remove(tj_src)
            bpy.data.meshes.remove(tj_dst)

        # 6-quad cube reports val4_ratio is None (never 0.0)
        cube_obj = _create_bmesh_object("Epic6Cube", lambda bm: bmesh.ops.create_cube(bm, size=2.0))
        cube_metrics = measure_mesh_topology(cube_obj.data)
        self.assertIsNone(cube_metrics.val4_ratio)
        self.assertAlmostEqual(cube_metrics.quad_ratio, 1.0)

    def test_keep_flat_zero_drift_and_rearrange_topo(self) -> None:
        from poly_gone.core.rearrange import RearrangeConfig, rearrange_mesh_object
        from poly_gone.core.remesh_organic import safe_project_bmesh_to_ref
        from poly_gone.pipeline.runner import OptimizePipelineConfig, run_optimize_pipeline

        # 1. KEEP_FLAT on holed beveled plate preserves exact geometry (0.00% drift, no fake hole-center error!)
        plate = self._build_beveled_holed_plate("Epic6KeepFlat")
        kf_rep = run_optimize_pipeline(
            bpy.context,
            plate,
            OptimizePipelineConfig(
                engine_mode="HARD_SURFACE",
                topology_goal="KEEP_FLAT",
                keep_backup=False,
            ),
        )
        self.assertEqual(kf_rep.backend_used, "PLANAR_DISSOLVE")
        self.assertLess(kf_rep.budget.deviation.max_error_pct, 0.05)

        # 2. Rearrange Topo upgrades messy decimated organic sculpt -> Q>=90%, val4>=90%
        org_obj = _create_bmesh_object(
            "Epic6OrgRearrange",
            lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.5),
        )
        dmod = org_obj.modifiers.new("D", "DECIMATE")
        dmod.ratio = 0.16
        bpy.ops.object.modifier_apply(modifier=dmod.name)
        r_rep = rearrange_mesh_object(
            bpy.context,
            org_obj,
            RearrangeConfig(mode="CLEAN_QUADS", target_faces=400, project_to_backup=True),
        )
        self.assertTrue(r_rep.success)
        self.assertGreaterEqual(r_rep.after_metrics.quad_ratio, 0.90)
        self.assertIsNotNone(r_rep.after_metrics.val4_ratio)
        self.assertGreaterEqual(r_rep.after_metrics.val4_ratio, 0.90)
        self.assertTrue(any("No backup found" in w for w in r_rep.warnings))

        # 3. Open-cut chunk + SMOOTH_REFLOW blocks voxelization and keeps open border
        open_obj = _create_bmesh_object(
            "Epic6OpenCut",
            lambda bm: bmesh.ops.create_cone(bm, cap_ends=False, segments=24, radius1=1.0, radius2=1.0, depth=2.0),
        )
        open_obj["poly_gone_has_open_cut"] = True
        oc_rep = rearrange_mesh_object(
            bpy.context,
            open_obj,
            RearrangeConfig(mode="SMOOTH_REFLOW", target_faces=240),
        )
        self.assertTrue(oc_rep.success)
        self.assertGreater(oc_rep.after_metrics.boundary_edges, 0)
        self.assertNotEqual(oc_rep.backend_used, "VOXEL_SMOOTH_QUADRIFLOW")

        # 4. Thin double-walled parallel slab never cross-snaps opposite normals
        bm_ref = bmesh.new()
        bm_tgt = bmesh.new()
        try:
            bmesh.ops.create_grid(bm_ref, x_segments=1, y_segments=1, size=1.0, matrix=Matrix.Translation((0, 0, 0.0)))
            ret_b = bmesh.ops.create_grid(bm_ref, x_segments=1, y_segments=1, size=1.0, matrix=Matrix.Translation((0, 0, 0.02)))
            bmesh.ops.reverse_faces(bm_ref, faces=list({f for v in ret_b["verts"] for f in v.link_faces}))
            bmesh.ops.create_grid(bm_tgt, x_segments=1, y_segments=1, size=1.0, matrix=Matrix.Translation((0, 0, 0.015)))
            snapped = safe_project_bmesh_to_ref(bm_tgt, bm_ref, per_island=False, min_normal_dot=0.25)
            # Only +Z wall allowed — never snaps to closer -Z wall at z=0.02!
            for v in bm_tgt.verts:
                self.assertNotAlmostEqual(v.co.z, 0.02, places=4)
            self.assertGreaterEqual(snapped, 0)
        finally:
            bm_ref.free()
            bm_tgt.free()

    def test_easy_mode_ui_precedence_and_license_files(self) -> None:
        from poly_gone.pipeline.presets import apply_preset_to_settings, build_pipeline_config_from_settings
        from poly_gone.ui.panels import (
            POLYGONE_PT_advanced,
            POLYGONE_PT_batch,
            POLYGONE_PT_diagnostics,
            POLYGONE_PT_main,
            POLYGONE_PT_overlay,
            POLYGONE_PT_separator,
        )

        # Easy Mode ignores hidden AI_CLEANUP / target_tris / strict_budget overrides
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        settings.engine_mode = "HARD_SURFACE"
        settings.topology_goal = "CLEAN_QUADS"
        settings.quality_level = "MEDIUM"
        settings.target_tris = 12
        settings.strict_budget = True
        cfg = build_pipeline_config_from_settings(settings, source_tris=4000)
        self.assertEqual(cfg.topology_goal, "CLEAN_QUADS")
        self.assertEqual(cfg.target_tris, 1000)
        self.assertFalse(cfg.strict_budget)

        # apply_preset_to_settings never raises TypeError on LEGACY topology_goal
        settings.ui_mode = "ADVANCED"
        apply_preset_to_settings(settings, "GAME_ASSET")
        cfg_adv = build_pipeline_config_from_settings(settings, source_tris=4000)
        self.assertEqual(cfg_adv.topology_goal, "LEGACY")

        # Panel bl_order & parent-first hierarchy check
        expected_orders = [
            (POLYGONE_PT_main, 0),
            (POLYGONE_PT_diagnostics, 10),
            (POLYGONE_PT_separator, 20),
            (POLYGONE_PT_advanced, 30),
            (POLYGONE_PT_overlay, 40),
            (POLYGONE_PT_batch, 50),
        ]
        for cls, order in expected_orders:
            self.assertEqual(cls.bl_order, order)

        # GPL-3.0 LICENSE & THIRD_PARTY_NOTICES.md present inside poly_gone/
        pkg_dir = REPO_ROOT / "poly_gone"
        self.assertTrue((pkg_dir / "LICENSE").is_file())
        self.assertTrue((pkg_dir / "THIRD_PARTY_NOTICES.md").is_file())
        self.assertNotIn("quadloom_native", sys.modules)


class TestPolyGonePhase7(unittest.TestCase):
    """Phase 7 simple UI: hidden expert sections, honest result text, plain-English hover texts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg = importlib.import_module("poly_gone")
        cls.pkg.register()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.pkg.unregister()

    def setUp(self) -> None:
        _clear_scene()
        # Start from default settings, whatever earlier phases left behind.
        settings = bpy.context.scene.poly_gone
        for prop in settings.bl_rna.properties:
            if prop.identifier != "rna_type" and not prop.is_readonly:
                settings.property_unset(prop.identifier)

    def test_expert_sections_hidden_in_easy_mode(self) -> None:
        from poly_gone.ui import panels

        sections = [c for c in panels._CLASSES if c is not panels.POLYGONE_PT_main]
        self.assertEqual(len(sections), 6)
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        self.assertFalse(any(c.poll(bpy.context) for c in sections))
        settings.ui_mode = "ADVANCED"
        self.assertTrue(all(c.poll(bpy.context) for c in sections))

    def test_damaged_shape_is_never_reported_as_good(self) -> None:
        from poly_gone.ui.panels import _describe_shape_change

        self.assertTrue(_describe_shape_change(0.5)[0])
        self.assertTrue(_describe_shape_change(2.5)[0])
        for bad in (2.6, 15.67, 40.0, math.inf, math.nan):
            ok, text = _describe_shape_change(bad)
            self.assertFalse(ok)
            self.assertIn("too much", text)

    def test_hover_texts_exist_and_avoid_jargon(self) -> None:
        jargon = (
            "hausdorff", "manifold", "valence", "topolog", "occlu", "dihedral", "coplanar", "quadriflow",
            "voxel", "decimat", "bisect", "drift", "non-destructive", "pipeline", "lod", "backend",
        )
        texts: dict[str, str] = {}
        for prop in bpy.context.scene.poly_gone.bl_rna.properties:
            if prop.identifier in {"rna_type", "name"}:
                continue
            texts[prop.identifier] = prop.description
            for item in getattr(prop, "enum_items", ()):
                texts[f"{prop.identifier}.{item.identifier}"] = item.description
        for op_name in dir(bpy.ops.poly_gone):
            texts[op_name] = getattr(bpy.ops.poly_gone, op_name).get_rna_type().description
        self.assertGreater(len(texts), 80)
        for key, text in texts.items():
            self.assertTrue(text.strip(), f"{key} has no hover text")
            for word in jargon:
                self.assertNotIn(word, text.lower(), key)

    def _make_bracket(self) -> bpy.types.Object:
        """Bevelled plate with three round holes and two materials: too small to remesh at 25%."""
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.object
        obj.name = "Bracket"
        obj.scale = (3.0, 2.0, 0.4)
        bpy.ops.object.transform_apply(location=True, scale=True)

        def apply_modifier(kind: str, **options: object) -> None:
            bpy.context.view_layer.objects.active = obj
            mod = obj.modifiers.new("m", kind)
            for key, value in options.items():
                setattr(mod, key, value)
            bpy.ops.object.modifier_apply(modifier="m")

        apply_modifier("BEVEL", width=0.04, segments=3)
        for x in (-1.0, 0.0, 1.0):
            bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.25, depth=2.0, location=(x, 0.0, 0.0))
            cutter = bpy.context.object
            apply_modifier("BOOLEAN", object=cutter, operation="DIFFERENCE")
            bpy.data.objects.remove(cutter)
        apply_modifier("TRIANGULATE")
        for name in ("BracketA", "BracketB"):
            obj.data.materials.append(bpy.data.materials.new(name))
        for poly in obj.data.polygons:
            poly.material_index = int(poly.center.x > 0.0)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        return obj

    def test_damaged_result_leaves_model_untouched(self) -> None:
        obj = self._make_bracket()
        before = [tuple(v.co) for v in obj.data.vertices]
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        settings.engine_mode = "HYBRID_AUTO"
        settings.quality_level = "MEDIUM"
        settings.topology_goal = "CLEAN_QUADS"
        # Every solver damages this part. Without the last resort there is no good result left.
        runner = "poly_gone.pipeline.runner."
        with (
            mock.patch(runner + "_solve_with_loops", return_value=False),
            mock.patch(runner + "_simplify_into_quads", return_value=False),
        ):
            self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        opt = bpy.context.scene.poly_gone_opt
        self.assertLessEqual(opt.max_error_pct, 2.5)
        self.assertTrue(opt.kept_original)
        self.assertTrue(opt.keep_reason)
        self.assertEqual([tuple(v.co) for v in obj.data.vertices], before)
        # Nothing changed, so there must be nothing to restore.
        self.assertFalse(bpy.ops.poly_gone.restore_backup.poll())
        # A goal this model can reach still works and clears the message.
        settings.topology_goal = "ULTRA_LOW"
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        self.assertFalse(opt.kept_original)
        self.assertLess(opt.final_tris, opt.initial_tris)
        self.assertEqual({p.material_index for p in obj.data.polygons}, {0, 1})

    def test_optimize_never_adds_triangles(self) -> None:
        obj = _create_bmesh_object(
            "SmallSphere", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        )
        bpy.context.view_layer.objects.active = obj
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        settings.engine_mode = "HYBRID_AUTO"
        settings.topology_goal = "CLEAN_QUADS"
        settings.quality_level = "MEDIUM"
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        self.assertLessEqual(sum(len(p.vertices) - 2 for p in obj.data.polygons), 320)

    def test_result_gate_refuses_each_kind_of_damage(self) -> None:
        from poly_gone.core.result_gate import evaluate_result

        def two_parts(bm: bmesh.types.BMesh) -> None:
            bmesh.ops.create_grid(bm, x_segments=20, y_segments=20, size=2.0)
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.05, matrix=Matrix.Translation((0.0, 0.0, 0.08)))

        ref = bmesh.new()
        two_parts(ref)

        def check(edit: object) -> str:
            out = ref.copy()
            edit(out)
            verdict = evaluate_result(ref, out)
            out.free()
            self.assertEqual(verdict.ok, not verdict.reasons)
            return "; ".join(verdict.reasons)

        def delete(bm: bmesh.types.BMesh, test: object) -> None:
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if test(f.calc_center_median())], context="FACES")

        def cap(bm: bmesh.types.BMesh) -> None:
            bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)

        def fin(bm: bmesh.types.BMesh) -> None:
            edge = next(e for e in bm.edges if len(e.link_faces) == 2)
            bm.faces.new((*edge.verts, bm.verts.new((0.0, 0.0, 0.05))))

        def twist(bm: bmesh.types.BMesh) -> None:
            for face in [f for f in bm.faces if len(f.verts) == 4][::47]:
                a, b = face.verts[0], face.verts[1]
                a.co, b.co = b.co.copy(), a.co.copy()

        def straight_corner(bm: bmesh.types.BMesh) -> None:
            for vert in [v for v in bm.verts if len(v.link_faces) == 4 and v.co.z == 0.0][::5]:
                vert.co = (vert.link_edges[0].other_vert(vert).co + vert.co) * 0.5

        try:
            self.assertEqual(check(lambda bm: None), "")
            self.assertEqual(check(straight_corner), "")
            self.assertIn("lose 1 separate part", check(lambda bm: delete(bm, lambda c: c.z > 0.01)))
            self.assertIn("close 1 opening", check(cap))
            self.assertIn("broken edges", check(fin))
            self.assertIn("fold", check(twist))
            self.assertIn("Shape would change", check(lambda bm: delete(bm, lambda c: c.x > 1.0 and c.z < 0.01)))
            self.assertIn("Nothing would be left", check(lambda bm: bm.clear()))
        finally:
            ref.free()

    def test_materials_survive_attribute_transfer(self) -> None:
        from poly_gone.core.attr_transfer import transfer_attributes_bvh_from_bmesh

        src, dst = bmesh.new(), bmesh.new()
        try:
            bmesh.ops.create_grid(src, x_segments=12, y_segments=12, size=1.0)
            bmesh.ops.create_grid(dst, x_segments=6, y_segments=6, size=1.0)
            for face in src.faces:
                face.material_index = 2 if face.calc_center_median().x > 0.0 else 0
            transfer_attributes_bvh_from_bmesh(src, dst)
            for face in dst.faces:
                self.assertEqual(face.material_index, 2 if face.calc_center_median().x > 0.0 else 0)
        finally:
            src.free()
            dst.free()

    def test_check_view_shows_missing_surface(self) -> None:
        from poly_gone.pipeline.runner import backup_original_object
        from poly_gone.ui.overlay import build_overlay_data

        obj = _create_bmesh_object(
            "HalfLost", lambda bm: bmesh.ops.create_grid(bm, x_segments=20, y_segments=20, size=1.0)
        )
        backup_original_object(bpy.context, obj)
        self.assertLess(build_overlay_data(obj).max_drift_pct, 0.01)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().x > 0.0], context="FACES")
        bm.to_mesh(obj.data)
        bm.free()
        # Everything left sits exactly on the original; only looking back reveals the lost half.
        self.assertGreater(build_overlay_data(obj).max_drift_pct, 30.0)

    def _make_rigged_ball(self) -> bpy.types.Object:
        """Ball bent by two bones, with a driven shape key, two colour layers, and a seam ring."""
        obj = _create_bmesh_object(
            "Rigged", lambda bm: bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=48, radius=1.0)
        )
        mesh = obj.data
        rig_data = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", rig_data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        for name, x in (("L", -0.5), ("R", 0.5)):
            bone = rig_data.edit_bones.new(name)
            bone.head, bone.tail = (x, 0.0, 0.0), (x, 0.0, 1.0)
        bpy.ops.object.mode_set(mode="OBJECT")
        left, right = obj.vertex_groups.new(name="L"), obj.vertex_groups.new(name="R")
        for vert in mesh.vertices:
            share = min(1.0, max(0.0, vert.co.x + 0.5))
            left.add([vert.index], 1.0 - share, "REPLACE")
            right.add([vert.index], share, "REPLACE")
        obj.modifiers.new("Rig", "ARMATURE").object = rig
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Puff")
        for vert, point in zip(mesh.vertices, key.data):
            point.co.z = vert.co.z + 0.3 * max(0.0, vert.co.z) ** 2
        key.driver_add("value").driver.expression = "0.5"
        for name, kind, domain in (("Tint", "FLOAT_COLOR", "POINT"), ("Paint", "BYTE_COLOR", "CORNER")):
            layer = mesh.color_attributes.new(name=name, type=kind, domain=domain)
            for i, item in enumerate(layer.data):
                vert = i if domain == "POINT" else mesh.loops[i].vertex_index
                item.color = (mesh.vertices[vert].co.x * 0.5 + 0.5, 0.2, 0.2, 1.0)
        for edge in mesh.edges:
            edge.use_seam = all(abs(mesh.vertices[v].co.z) < 1e-4 for v in edge.vertices)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        settings.engine_mode = "ORGANIC"
        settings.quality_level = "MEDIUM"
        return obj

    def test_rig_data_survives_every_goal_and_rebuild(self) -> None:
        for goal in ("CLEAN_QUADS", "KEEP_FLAT", "ULTRA_LOW", "REBUILD"):
            with self.subTest(goal=goal):
                _clear_scene()
                obj = self._make_rigged_ball()
                before = len(obj.data.vertices)
                if goal == "REBUILD":
                    self.assertEqual(bpy.ops.poly_gone.rearrange_topo(), {"FINISHED"})
                else:
                    bpy.context.scene.poly_gone.topology_goal = goal
                    self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
                    self.assertFalse(bpy.context.scene.poly_gone_opt.kept_original)
                mesh = obj.data
                self.assertNotEqual(len(mesh.vertices), before)

                self.assertEqual([g.name for g in obj.vertex_groups], ["L", "R"])
                for vert in mesh.vertices:
                    weights = {g.group: g.weight for g in vert.groups}
                    self.assertAlmostEqual(sum(weights.values()), 1.0, delta=0.01)
                    self.assertAlmostEqual(weights.get(1, 0.0), min(1.0, max(0.0, vert.co.x + 0.5)), delta=0.05)

                keys = mesh.shape_keys
                self.assertEqual([k.name for k in keys.key_blocks], ["Basis", "Puff"])
                self.assertEqual(len(keys.animation_data.drivers), 1)
                for vert, point in zip(mesh.vertices, keys.key_blocks["Puff"].data):
                    self.assertAlmostEqual(point.co.z - vert.co.z, 0.3 * max(0.0, vert.co.z) ** 2, delta=0.02)

                for name, kind, domain in (("Tint", "FLOAT_COLOR", "POINT"), ("Paint", "BYTE_COLOR", "CORNER")):
                    layer = mesh.color_attributes[name]
                    self.assertEqual((layer.data_type, layer.domain), (kind, domain))
                    for i, item in enumerate(layer.data):
                        vert = i if domain == "POINT" else mesh.loops[i].vertex_index
                        self.assertAlmostEqual(item.color[0], mesh.vertices[vert].co.x * 0.5 + 0.5, delta=0.05)
                seam = [e for e in mesh.edges if e.use_seam]
                self.assertGreater(len(seam), 8)
                self.assertTrue(all(abs(mesh.vertices[v].co.z) < 0.25 for e in seam for v in e.vertices))

    def test_rig_that_cannot_be_kept_is_refused(self) -> None:
        obj = self._make_rigged_ball()
        # Neighbouring points follow different bones, so fewer points cannot pose the same way.
        for vert in obj.data.vertices:
            for group in obj.vertex_groups:
                group.add([vert.index], float(vert.index % 2 == group.index), "REPLACE")
        before = [tuple(v.co) for v in obj.data.vertices]
        bpy.context.scene.poly_gone.topology_goal = "ULTRA_LOW"
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        opt = bpy.context.scene.poly_gone_opt
        self.assertTrue(opt.kept_original)
        self.assertIn("Bone weights would change", opt.keep_reason)
        self.assertEqual([tuple(v.co) for v in obj.data.vertices], before)

        # The same groups without bones are only a selection, so they warn instead of blocking.
        obj.modifiers.clear()
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        self.assertFalse(opt.kept_original)
        self.assertIn("Vertex groups changed", opt.warnings_text)

    def test_small_mechanical_part_works_at_every_detail_level(self) -> None:
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        for goal, level, max_error in (
            ("CLEAN_QUADS", "LOW", 2.5),
            ("CLEAN_QUADS", "MEDIUM", 2.5),
            ("CLEAN_QUADS", "HIGH", 2.5),
            ("KEEP_FLAT", "MEDIUM", 0.05),
        ):
            with self.subTest(goal=goal, level=level):
                _clear_scene()
                obj = self._make_bracket()
                before = sum(len(p.vertices) - 2 for p in obj.data.polygons)
                settings.topology_goal = goal
                settings.quality_level = level
                self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
                opt = bpy.context.scene.poly_gone_opt
                self.assertFalse(opt.kept_original, opt.keep_reason)
                self.assertLessEqual(opt.max_error_pct, max_error)
                self.assertLess(sum(len(p.vertices) - 2 for p in obj.data.polygons), before)
                self.assertEqual(opt.folded_quad_count, 0)
                self.assertGreater(opt.quad_ratio, 20.0)

    def test_flatness_is_judged_by_area(self) -> None:
        from poly_gone.core._mesh_utils import island_flat_area_ratio

        shapes = {"bracket": self._make_bracket()}
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=48)
        shapes["ball"] = bpy.context.object
        ratios = {}
        for name, obj in shapes.items():
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            ratios[name] = island_flat_area_ratio(list(bm.faces))
            bm.free()
        self.assertGreater(ratios["bracket"], 0.75)
        self.assertLess(ratios["ball"], 0.1)

    def test_target_is_raised_when_the_shape_needs_it(self) -> None:
        runner = importlib.import_module("poly_gone.pipeline.runner")
        cfg = runner.OptimizePipelineConfig(max_deviation_pct=2.5)
        self.assertGreater(runner._denser_quad_target(100, 7.8, 0.0, 10_000, cfg), 125)
        self.assertEqual(runner._denser_quad_target(100, 7.5, 7.8, 10_000, cfg), 0)  # no progress
        self.assertEqual(runner._denser_quad_target(100, 7.8, 0.0, 220, cfg), 0)  # no room left
        self.assertEqual(runner._denser_quad_target(100, 0.0, 0.0, 10_000, cfg), 0)  # not measured

        bpy.ops.mesh.primitive_torus_add(major_segments=48, minor_segments=12, minor_radius=0.2)
        obj = bpy.context.object
        report = runner.run_optimize_pipeline(
            bpy.context,
            obj,
            runner.OptimizePipelineConfig(target_tris=24, topology_goal="ULTRA_LOW", max_deviation_pct=2.5),
        )
        self.assertFalse(report.kept_original, report.keep_reason)
        self.assertEqual(report.raised_from_tris, 24)
        self.assertGreater(report.final_tris, 24)
        self.assertLess(report.final_tris, report.initial_tris)
        self.assertLessEqual(report.budget.deviation.max_error_pct, 2.5)

    def test_gate_refuses_broken_thin_walls(self) -> None:
        gate = importlib.import_module("poly_gone.core.result_gate")
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=24)
        obj = bpy.context.object
        good = bmesh.new()
        good.from_mesh(obj.data)
        bmesh.ops.delete(good, geom=[v for v in good.verts if v.co.z > 0.6], context="VERTS")
        outer = list(good.verts)
        inner = bmesh.ops.solidify(good, geom=good.faces[:], thickness=0.03)["geom"]
        inner_verts = [g for g in inner if isinstance(g, bmesh.types.BMVert)]
        self.assertTrue(outer and inner_verts)
        good.normal_update()
        self.assertTrue(gate.evaluate_result(good, good).ok)

        crossed = good.copy()
        crossed.verts.ensure_lookup_table()
        for vert in inner_verts:  # Push the inner side out through the outer side.
            twin = crossed.verts[vert.index]
            twin.co += twin.co.normalized() * (0.05 if twin.co.length < 0.99 else -0.05)
        crossed.normal_update()
        verdict = gate.evaluate_result(good, crossed)
        self.assertIn("It would break thin walls", verdict.reasons)
        good.free()
        crossed.free()

    def _run_background(self, session: object, timeout: float = 120.0) -> str:
        deadline = time.monotonic() + timeout
        last = 0.0
        while True:
            status = session.step()
            self.assertGreaterEqual(session.fraction, last)
            last = session.fraction
            if status != "running":
                return status
            if time.monotonic() > deadline:
                session.abort()
                self.fail("Background job did not finish in time")
            time.sleep(0.02)

    def _dense_ball(self, tris: int = 180_000) -> bpy.types.Object:
        rings = int((tris / 4) ** 0.5)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=2 * rings, ring_count=rings)
        return bpy.context.object

    def test_quadloom_never_gets_more_than_it_accepts(self) -> None:
        runner = importlib.import_module("poly_gone.pipeline.runner")
        obj = self._dense_ball()
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        self.assertGreater(sum(len(f.verts) - 2 for f in bm.faces), 120_000)
        job, _src, input_tris, _bnd, warnings = runner._start_quadloom_job_for_bmesh(
            bm, [], runner.OptimizePipelineConfig(), 1000
        )
        bm.free()
        self.assertIsNotNone(job, warnings)
        job.cancel()
        job.cleanup()
        self.assertLessEqual(input_tris, 120_000)
        self.assertGreater(input_tris, 100_000)

    def test_repair_and_cull_work_in_the_background(self) -> None:
        background = importlib.import_module("poly_gone.pipeline.background")
        repair = importlib.import_module("poly_gone.core.repair")
        occlusion = importlib.import_module("poly_gone.core.occlusion")
        runner = importlib.import_module("poly_gone.pipeline.runner")
        for cfg in (repair.RepairConfig(), occlusion.OcclusionConfig()):
            with self.subTest(type(cfg).__name__):
                _clear_scene()
                bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2)
                inner = bpy.context.object
                obj = self._make_rigged_ball()
                bpy.data.objects.remove(inner, do_unlink=True)
                obj.data.vertices.add(3)  # Loose points for Repair to remove.
                before = len(obj.data.vertices)
                session = background.BackgroundSession(bpy.context, obj, cfg, keep_backup=True)
                self.assertEqual(self._run_background(session), "finished", session.error)
                self.assertFalse(session.uses_fallback)
                if isinstance(cfg, repair.RepairConfig):
                    self.assertEqual(len(obj.data.vertices), before - 3)
                    self.assertIsNotNone(runner._get_owned_backup(obj))
                self.assertTrue(all(v.groups for v in obj.data.vertices[: before - 3]))
                self.assertIn("Puff", obj.data.shape_keys.key_blocks)

    def test_background_job_has_a_time_limit(self) -> None:
        background = importlib.import_module("poly_gone.pipeline.background")
        repair = importlib.import_module("poly_gone.core.repair")
        bpy.ops.mesh.primitive_uv_sphere_add()
        obj = bpy.context.object
        before = len(obj.data.vertices)
        session = background.BackgroundSession(bpy.context, obj, repair.RepairConfig())
        self.assertEqual(session.step(), "running")
        proc = session._proc
        session._time_limit = -1.0
        self.assertEqual(session.step(), "error")
        self.assertIn("too long", session.error)
        self.assertIsNotNone(proc.poll())
        self.assertEqual(len(obj.data.vertices), before)

    def test_split_in_steps_changes_nothing_until_done(self) -> None:
        background = importlib.import_module("poly_gone.pipeline.background")
        separate = importlib.import_module("poly_gone.core.separate")
        obj = self._make_bracket()
        bpy.ops.mesh.primitive_uv_sphere_add(location=(5.0, 0.0, 0.0))
        with bpy.context.temp_override(selected_editable_objects=[obj, bpy.context.object], active_object=obj):
            bpy.ops.object.join()
        cfg = separate.SeparateConfig(separation_mode="BY_LOOSE_PARTS", group_small_parts_threshold_tris=0)

        def scene_state() -> tuple[int, int, int, bool]:
            data = bpy.data
            return (len(data.objects), len(data.meshes), len(data.collections), obj.hide_viewport)

        before = scene_state()
        steps = separate.iter_separate_mesh_object(bpy.context, obj, cfg)
        while not [m for m in bpy.data.meshes if m.name.startswith("_PolyGone_Part")]:
            next(steps)  # Stop once the first part has been built.
        steps.close()
        self.assertEqual(scene_state(), before)

        session = background.StepwiseSession(separate.iter_separate_mesh_object(bpy.context, obj, cfg), 1000)
        self.assertEqual(self._run_background(session), "finished", session.error)
        self.assertEqual(len(session.report.created_objects), 2)
        self.assertEqual(session.report.total_part_tris, session.report.initial_tris)
        self.assertTrue(obj.hide_viewport)

    def test_background_job_keeps_rig_materials_and_backup(self) -> None:
        background = importlib.import_module("poly_gone.pipeline.background")
        presets = importlib.import_module("poly_gone.pipeline.presets")
        obj = self._make_rigged_ball()
        for name in ("Red", "Blue"):
            obj.data.materials.append(bpy.data.materials.new(name))
        for poly in obj.data.polygons:
            poly.material_index = int(poly.center.x > 0.0)
        before = len(obj.data.polygons)
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        settings.topology_goal = "CLEAN_QUADS"
        cfg = presets.build_pipeline_config_from_settings(settings, source_tris=before * 2)
        session = background.BackgroundSession(bpy.context, obj, cfg)
        self.assertEqual(self._run_background(session), "finished", session.error)
        self.assertFalse(session.uses_fallback)
        self.assertFalse(session.report.kept_original)
        self.assertLess(len(obj.data.polygons), before)
        self.assertEqual([m.name for m in obj.data.materials], ["Red", "Blue"])
        self.assertEqual({p.material_index for p in obj.data.polygons}, {0, 1})
        self.assertTrue(all(v.groups for v in obj.data.vertices))
        puff = obj.data.shape_keys.key_blocks["Puff"]
        self.assertGreater(max((k.co - v.co).length for k, v in zip(puff.data, obj.data.vertices)), 0.1)
        self.assertEqual(len(obj.data.shape_keys.animation_data.drivers), 1)
        runner = importlib.import_module("poly_gone.pipeline.runner")
        self.assertEqual(len(runner._get_owned_backup(obj).data.polygons), before)
        self.assertFalse([o for o in bpy.data.objects if o.name.startswith("_PolyGone")])

    def test_background_job_stops_or_yields_to_user_edits(self) -> None:
        background = importlib.import_module("poly_gone.pipeline.background")
        presets = importlib.import_module("poly_gone.pipeline.presets")
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        settings.topology_goal = "ULTRA_LOW"
        for edit in (False, True):
            with self.subTest(edit=edit):
                _clear_scene()
                bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=48)
                obj = bpy.context.object
                before = len(obj.data.polygons)
                cfg = presets.build_pipeline_config_from_settings(settings, source_tris=before * 2)
                session = background.BackgroundSession(bpy.context, obj, cfg)
                self.assertEqual(session.step(), "running")
                folder, proc = session._folder, session._proc
                if edit:
                    obj.data.vertices[0].co.z += 0.25
                    self.assertEqual(self._run_background(session), "error")
                    self.assertIn("edited", session.error)
                else:
                    session.abort()
                self.assertIsNotNone(proc.poll())
                self.assertFalse(folder.exists())
                self.assertEqual(len(obj.data.polygons), before)
                self.assertEqual(len(bpy.data.objects), 1)

    def test_background_job_falls_back_when_no_helper_can_start(self) -> None:
        background = importlib.import_module("poly_gone.pipeline.background")
        presets = importlib.import_module("poly_gone.pipeline.presets")
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "SIMPLE"
        settings.topology_goal = "ULTRA_LOW"
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=24)
        obj = bpy.context.object
        cfg = presets.build_pipeline_config_from_settings(settings, source_tris=1472)
        session = background.BackgroundSession(bpy.context, obj, cfg)
        with mock.patch.object(background.subprocess, "Popen", side_effect=OSError("blocked")):
            self.assertEqual(session.step(), "running")
        self.assertTrue(session.uses_fallback)
        self.assertEqual(self._run_background(session), "finished", session.error)
        self.assertIsNotNone(session.report)

    def test_weights_do_not_jump_between_closed_lips(self) -> None:
        from poly_gone.core.carry_over import plan_carry_over

        def lips(bm: bmesh.types.BMesh) -> None:
            for z in (0.5, -0.5):
                bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, z)))

        obj = _create_bmesh_object("Lips", lips)
        upper = obj.vertex_groups.new(name="Upper")
        upper.add(range(8), 1.0, "REPLACE")
        bm = bmesh.new()
        try:
            lips(bm)
            bm.verts.ensure_lookup_table()
            bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)
            plan = plan_carry_over(obj, bm, 2.5)
            for vert, weights in zip(bm.verts, plan.weights):
                inside = vert.normal.z  # On the touching faces the normal tells the lips apart.
                if abs(vert.co.z) < 1e-6:
                    self.assertAlmostEqual(weights.get(0, 0.0), 1.0 if inside < 0.0 else 0.0, delta=0.01)
        finally:
            bm.free()

    def test_repair_joins_open_edges_but_not_touching_parts(self) -> None:
        from poly_gone.core._mesh_utils import collect_face_islands
        from poly_gone.core.repair import repair_bmesh

        bm = bmesh.new()
        try:
            for x in (-0.5, 0.5):
                bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, 0.0, 0.0)))
            repair_bmesh(bm)
            self.assertEqual((len(bm.verts), len(collect_face_islands(bm))), (16, 2))

            bm.clear()
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
            whole = len(bm.verts)
            bmesh.ops.split_edges(bm, edges=bm.edges[:])  # Loose triangles, as STL files store them.
            repair_bmesh(bm)
            self.assertEqual((len(bm.verts), len(collect_face_islands(bm))), (whole, 1))
        finally:
            bm.free()

    def _make_chair(self) -> bpy.types.Object:
        """Seat, back, and four legs with small bevels and far more faces than they need."""
        boxes = [((0.0, 0.0, 0.5), (0.5, 0.5, 0.05)), ((0.0, 0.23, 0.85), (0.5, 0.04, 0.65))]
        boxes += [((x, y, 0.24), (0.05, 0.05, 0.48)) for x in (-0.22, 0.22) for y in (-0.22, 0.22)]

        def build(bm: bmesh.types.BMesh) -> None:
            for center, size in boxes:
                box = bmesh.new()
                bmesh.ops.create_cube(box, size=1.0, matrix=Matrix.Translation(center) @ Matrix.Diagonal((*size, 1.0)))
                bmesh.ops.bevel(box, geom=box.edges[:], offset=0.008, segments=3, affect="EDGES", profile=0.5)
                bmesh.ops.subdivide_edges(box, edges=box.edges[:], cuts=2, use_grid_fill=True)
                mesh = bpy.data.meshes.new("Box")
                box.to_mesh(mesh)
                box.free()
                bm.from_mesh(mesh)
                bpy.data.meshes.remove(mesh)

        return _create_bmesh_object("Chair", build)

    def test_furniture_keeps_straight_legs(self) -> None:
        for level in ("LOW", "HIGH"):
            with self.subTest(level=level):
                _clear_scene()
                obj = self._make_chair()
                before = bmesh.new()
                after = bmesh.new()
                try:
                    before.from_mesh(obj.data)
                    settings = bpy.context.scene.poly_gone
                    settings.topology_goal, settings.quality_level = "CLEAN_QUADS", level
                    self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
                    self.assertFalse(bpy.context.scene.poly_gone_opt.kept_original)
                    after.from_mesh(obj.data)
                    self.assertLess(len(after.faces), len(before.faces) / 4)
                    self.assertAlmostEqual(after.calc_volume(), before.calc_volume(), delta=before.calc_volume() * 0.005)
                finally:
                    before.free()
                    after.free()

    def test_gate_judges_each_part_by_its_own_size(self) -> None:
        from poly_gone.core import result_gate

        good, bad = bmesh.new(), bmesh.new()
        try:
            good.from_mesh(self._make_chair().data)
            for move, reason in (
                (lambda co: Vector((0.03 * (0.48 - co.z), 0.0, 0.0)) if co.z < 0.45 else Vector(), "bend thin"),
                (lambda co: Vector(), ""),
            ):
                bad.clear()
                bad.from_mesh(bpy.data.objects["Chair"].data)
                for vert in bad.verts:
                    vert.co += move(vert.co)
                verdict = result_gate.evaluate_result(good, bad)
                self.assertEqual(verdict.ok, not reason, verdict)
                self.assertIn(reason, str(verdict))
        finally:
            good.free()
            bad.free()

    def test_touching_parts_are_not_mistaken_for_ragged_ones(self) -> None:
        from poly_gone.core import result_gate

        bm = bmesh.new()
        try:
            for z in (0.0, 1.0):  # The top of one block lies on the bottom of the other.
                bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 0.0, z)))
            bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=5, use_grid_fill=True)
            self.assertTrue(result_gate.evaluate_result(bm, bm).ok)
        finally:
            bm.free()

    def test_gate_refuses_turned_split_joined_and_recolored_results(self) -> None:
        from poly_gone.core import result_gate

        def cubes(bm: bmesh.types.BMesh, gap: float) -> None:
            for x in (0.0, 1.0 + gap):
                bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, 0.0, 0.0)))
            bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=4, use_grid_fill=True)

        ref, out = bmesh.new(), bmesh.new()
        try:
            cubes(ref, 0.01)
            cubes(out, 0.01)
            self.assertTrue(result_gate.evaluate_result(ref, out).ok)

            bmesh.ops.reverse_faces(out, faces=out.faces[:])
            self.assertIn("inside out", str(result_gate.evaluate_result(ref, out)))
            bmesh.ops.reverse_faces(out, faces=out.faces[:])

            for face in out.faces:
                face.material_index = int(face.calc_center_median().y > 0.0)
            self.assertIn("mix up the materials", str(result_gate.evaluate_result(ref, out)))

            out.clear()
            bmesh.ops.create_cube(out, size=1.0, matrix=Matrix.Translation((0.505, 0.0, 0.0)) @ Matrix.Diagonal((2.01, 1.0, 1.0, 1.0)))
            self.assertIn("join separate parts", str(result_gate.evaluate_result(ref, out)))
        finally:
            ref.free()
            out.free()

    def test_mirror_closes_corners_a_solver_rounded_off(self) -> None:
        from poly_gone.core.symmetry import SymmetryConfig, bisect_for_symmetry, mirror_and_weld_symmetry

        for push in ((0.05, 0.05), (0.06, 0.0)):
            bm = bmesh.new()
            try:
                bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
                axes = bisect_for_symmetry(bm, SymmetryConfig(axis_x=True, axis_y=True))
                corners = [v for v in bm.verts if abs(v.co.x) < 1e-5 and abs(v.co.y) < 1e-5]
                self.assertEqual(len(corners), 2)
                for vert in corners:
                    vert.co.x, vert.co.y = push
                mirror_and_weld_symmetry(bm, axes)
                self.assertFalse(any(edge.is_boundary for edge in bm.edges))
            finally:
                bm.free()

    def test_parts_returned_inside_out_are_turned_back(self) -> None:
        from poly_gone.core import result_gate

        ref, out = bmesh.new(), bmesh.new()
        try:
            for bm in (ref, out):
                bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
                bmesh.ops.create_grid(bm, x_segments=5, y_segments=5, size=1.0, matrix=Matrix.Translation((4.0, 0.0, 0.0)))
            bmesh.ops.reverse_faces(out, faces=out.faces[:])
            result_gate.match_face_sides(ref, out)
            self.assertAlmostEqual(out.calc_volume(signed=True), ref.calc_volume(signed=True), delta=1e-4)
            self.assertTrue(result_gate.evaluate_result(ref, out).ok)
        finally:
            ref.free()
            out.free()

    def test_open_sheets_keep_the_side_they_face(self) -> None:
        from poly_gone.core.repair import repair_bmesh

        for up in (True, False):
            bm = bmesh.new()
            try:
                bmesh.ops.create_grid(bm, x_segments=40, y_segments=40, size=2.0)
                for vert in bm.verts:
                    vert.co.z = 0.4 * math.sin(vert.co.x * 3.0) * math.cos(vert.co.y * 2.0)
                if not up:
                    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
                bm.faces.ensure_lookup_table()
                bmesh.ops.reverse_faces(bm, faces=bm.faces[100:110])  # A few wrong ones to repair.
                repair_bmesh(bm)
                self.assertTrue(all((face.normal.z > 0.0) == up for face in bm.faces))
            finally:
                bm.free()

    def test_doubled_faces_do_not_shatter_the_model(self) -> None:
        from poly_gone.core._mesh_utils import collect_face_islands
        from poly_gone.core.repair import repair_bmesh

        for count in (10, 320):
            bm = bmesh.new()
            try:
                bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
                bm.faces.ensure_lookup_table()
                for face in bm.faces[:count]:
                    face.copy(verts=False, edges=False)
                repair_bmesh(bm)
                self.assertEqual(len(collect_face_islands(bm)), 1)
                self.assertFalse(any(edge.is_boundary for edge in bm.edges))
            finally:
                bm.free()

    def test_split_and_join_keep_the_rig(self) -> None:
        from poly_gone.core import separate

        obj = self._make_rigged_ball()
        rig = obj.modifiers[0].object
        rig.pose.bones["R"].location.y = 0.8  # A pose must not end up inside the mesh.
        bpy.context.view_layer.objects.active = obj
        before = len(obj.data.vertices)
        config = separate.SeparateConfig(separation_mode="SPATIAL_CHUNKS", max_chunk_tris=1000)
        report = separate.separate_mesh_object(bpy.context, obj, config)
        self.assertEqual(rig.data.pose_position, "POSE")
        self.assertGreater(len(report.created_objects), 2)
        separate.merge_separated_parts(bpy.context, bpy.data.collections[report.root_collection_name])

        joined = bpy.context.view_layer.objects.active
        self.assertNotEqual(joined, obj)
        self.assertEqual(len(joined.data.vertices), before)  # The cuts are closed again.
        self.assertEqual([m.object for m in joined.modifiers if m.type == "ARMATURE"], [rig])
        self.assertEqual([g.name for g in joined.vertex_groups], ["L", "R"])
        self.assertEqual([k.name for k in joined.data.shape_keys.key_blocks], ["Basis", "Puff"])
        self.assertEqual(sorted(c.name for c in joined.data.color_attributes), ["Paint", "Tint"])
        for vert in joined.data.vertices:
            self.assertAlmostEqual(vert.co.length, 1.0, delta=0.001)
            weights = {g.group: g.weight for g in vert.groups}
            self.assertAlmostEqual(weights.get(1, 0.0), min(1.0, max(0.0, vert.co.x + 0.5)), delta=0.05)

    def test_rebuild_makes_a_backup(self) -> None:
        for wanted in (True, False):
            _clear_scene()
            bpy.ops.mesh.primitive_uv_sphere_add()
            bpy.context.scene.poly_gone.keep_backup = wanted
            bpy.ops.poly_gone.rearrange_topo()
            made = any(o.name.endswith("_PG_Backup") for o in bpy.data.objects)
            self.assertEqual(made, wanted)

    def test_expert_target_above_the_original_adds_nothing(self) -> None:
        settings = bpy.context.scene.poly_gone
        settings.ui_mode = "ADVANCED"
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5)
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        state = bpy.context.scene.poly_gone_opt
        self.assertLessEqual(state.final_tris, state.initial_tris)

    def test_models_without_faces_are_left_alone(self) -> None:
        def wire(bm: bmesh.types.BMesh) -> None:
            bmesh.ops.create_circle(bm, segments=16, radius=1.0)

        for goal in ("CLEAN_QUADS", "KEEP_FLAT", "ULTRA_LOW"):
            _clear_scene()
            obj = _create_bmesh_object("Wire", wire)
            bpy.context.scene.poly_gone.topology_goal = goal
            bpy.ops.poly_gone.optimize_budget()
            self.assertEqual((len(obj.data.vertices), len(obj.data.edges)), (16, 16))
            self.assertTrue(bpy.context.scene.poly_gone_opt.kept_original)

    def test_fewest_faces_keeps_color_borders(self) -> None:
        def bands(bm: bmesh.types.BMesh) -> None:
            bmesh.ops.create_uvsphere(bm, u_segments=96, v_segments=64, radius=1.0)
            for face in bm.faces:
                face.material_index = int(face.calc_center_median().z > 0.0)

        obj = _create_bmesh_object("Bands", bands)
        for name in ("Low", "High"):
            obj.data.materials.append(bpy.data.materials.new(name))
        settings = bpy.context.scene.poly_gone
        settings.topology_goal, settings.quality_level = "ULTRA_LOW", "LOW"
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        self.assertFalse(bpy.context.scene.poly_gone_opt.kept_original)
        self.assertEqual(len(obj.vertex_groups), 0)
        for poly in obj.data.polygons:
            for index in poly.vertices:
                z = obj.data.vertices[index].co.z
                self.assertGreater(z if poly.material_index else -z, -0.02)

    def test_loops_of_the_model_are_kept(self) -> None:
        """Rings stay rings: only quads, four edges at every point, points on the old surface."""
        for goal in ("CLEAN_QUADS", "KEEP_FLAT"):
            with self.subTest(goal=goal):
                bpy.ops.mesh.primitive_torus_add(major_segments=96, minor_segments=48)
                obj = bpy.context.object
                settings = bpy.context.scene.poly_gone
                settings.topology_goal, settings.quality_level = goal, "LOW"
                self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
                opt = bpy.context.scene.poly_gone_opt
                self.assertFalse(opt.kept_original, opt.keep_reason)
                self.assertEqual(opt.backend_used, "LOOPS")
                self.assertLess(len(obj.data.polygons), 96 * 48 * 0.25)
                self.assertTrue(all(len(p.vertices) == 4 for p in obj.data.polygons))
                self.assertEqual(len(obj.data.edges), len(obj.data.vertices) * 2)
                for vert in obj.data.vertices:
                    ring = math.hypot(vert.co.x, vert.co.y) - 1.0
                    self.assertAlmostEqual(math.hypot(ring, vert.co.z), 0.25, places=4)

    def test_triangulated_grid_gets_its_quads_back(self) -> None:
        from poly_gone.core.loop_reduce import recover_quads

        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) == 4])
        recover_quads(bm)
        self.assertGreater(sum(len(f.verts) == 4 for f in bm.faces), 32 * 14 * 0.9)
        bm.free()

    def test_loop_removal_keeps_uvs_colors_and_materials(self) -> None:
        from poly_gone.core.loop_reduce import reduce_loops

        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=40, y_segments=40, size=1.0)
        uv, weight = bm.loops.layers.uv.new("UVMap"), bm.verts.layers.float.new("Weight")
        for vert in bm.verts:
            vert.co.z = 0.2 * math.sin(vert.co.x * 3.0)
            vert[weight] = vert.co.x
        for face in bm.faces:
            face.material_index = int(face.calc_center_median().y > 0.0)
            for loop in face.loops:
                loop[uv].uv = loop.vert.co.xy
        self.assertTrue(reduce_loops(bm, 400))
        self.assertLessEqual(sum(len(f.verts) - 2 for f in bm.faces), 400)
        self.assertEqual({f.material_index for f in bm.faces}, {0, 1})
        for face in bm.faces:
            side = 1.0 if face.material_index else -1.0
            for loop in face.loops:
                self.assertLess((loop[uv].uv - loop.vert.co.xy).length, 1e-5)
                self.assertAlmostEqual(loop.vert[weight], loop.vert.co.x, places=5)
                self.assertGreater(loop.vert.co.y * side, -1e-4)
        bm.free()

    def test_flat_side_with_holes_has_no_fans(self) -> None:
        obj = self._make_bracket()
        mod = obj.modifiers.new("Tri", "TRIANGULATE")
        bpy.ops.object.modifier_apply(modifier=mod.name)
        settings = bpy.context.scene.poly_gone
        settings.topology_goal, settings.quality_level = "CLEAN_QUADS", "MEDIUM"
        self.assertEqual(bpy.ops.poly_gone.optimize_budget(), {"FINISHED"})
        opt = bpy.context.scene.poly_gone_opt
        self.assertFalse(opt.kept_original, opt.keep_reason)
        edges_at = [0] * len(obj.data.vertices)
        for edge in obj.data.edges:
            for index in edge.vertices:
                edges_at[index] += 1
        self.assertLessEqual(max(edges_at), 7)

    def test_refused_loops_do_not_repeat_forever(self) -> None:
        runner = importlib.import_module("poly_gone.pipeline.runner")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=20, use_grid_fill=True)
        ref_bm, tries, check = bm.copy(), [], runner._check_candidate
        runner._check_candidate = lambda *args: bool(tries.append(1)) or len(tries) > 50
        try:
            cfg = runner.OptimizePipelineConfig(topology_goal="CLEAN_QUADS", target_tris=2000)
            self.assertFalse(runner._solve_with_loops(bm, ref_bm, cfg, 2000, []))
        finally:
            runner._check_candidate = check
            bm.free()
            ref_bm.free()
        self.assertLess(len(tries), 5)


def main() -> None:
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        [
            loader.loadTestsFromTestCase(TestPolyGonePhase1),
            loader.loadTestsFromTestCase(TestPolyGonePhase2),
            loader.loadTestsFromTestCase(TestPolyGonePhase3),
            loader.loadTestsFromTestCase(TestPolyGonePhase4),
            loader.loadTestsFromTestCase(TestPolyGonePhase5),
            loader.loadTestsFromTestCase(TestPolyGonePhase6),
            loader.loadTestsFromTestCase(TestPolyGonePhase7),
        ]
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()

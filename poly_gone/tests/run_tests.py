"""Headless Blender regression & smoke tests for Poly Gone."""

from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
import unittest

import bmesh
import bpy
from mathutils import Matrix, Vector


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _clear_scene() -> None:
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
    bpy.context.scene.poly_gone_audit.has_result = False
    bpy.context.scene.poly_gone_opt.has_result = False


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
            self.assertTrue(simp_report.used_fast_simplification)
            self.assertLessEqual(simp_report.final_tris, 200)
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
        self.assertTrue(report.repair.manifold_repaired)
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

        obj_a = _create_bmesh_object("LinkedA", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0))
        obj_b = bpy.data.objects.new("LinkedB", obj_a.data)
        bpy.context.scene.collection.objects.link(obj_b)
        self.assertEqual(obj_a.data.users, 2)
        orig_mesh_name = obj_a.data.name

        # Object-mode optimize on LinkedA must split user and leave LinkedB untouched at 320.
        bpy.context.view_layer.objects.active = obj_a
        bpy.context.scene.poly_gone.target_tris = 80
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


def main() -> None:
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        [
            loader.loadTestsFromTestCase(TestPolyGonePhase1),
            loader.loadTestsFromTestCase(TestPolyGonePhase2),
        ]
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Headless Blender regression & smoke tests for Poly Gone."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import unittest

import bmesh
import bpy


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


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


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPolyGonePhase1)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()

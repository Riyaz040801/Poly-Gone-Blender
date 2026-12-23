"""Run Easy Mode on realistic models and check that none is ever damaged.

Usage (inside Blender):
    blender -b --factory-startup --python-exit-code 1 --python model_matrix.py -- [options]

    --quick          only the Medium detail level, plus every level for the small bracket
    --models a,b     only these built-in models
    --folder PATH    test your own .obj, .stl, .ply, .fbx, .glb, or .gltf files instead
    --jobs N         how many hidden Blenders to use at once (default: 3)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GOALS = ("CLEAN_QUADS", "KEEP_FLAT", "ULTRA_LOW")
LEVELS = ("LOW", "MEDIUM", "HIGH")
MAX_ERROR_PCT = 2.5
MAX_FLAT_ERROR_PCT = 0.05
# Bent legs and thinned arms change the volume long before they reach the shape limit.
MAX_VOLUME_PCT = 3.0


# -- models -----------------------------------------------------------------------------------


def _apply(obj: bpy.types.Object, kind: str, **options: object) -> None:
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("Step", kind)
    for name, value in options.items():
        setattr(mod, name, value)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def _box(size: tuple[float, float, float], z: float = 0.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, z))
    obj = bpy.context.object
    obj.scale = size
    bpy.ops.object.transform_apply(location=True, scale=True)
    _apply(obj, "BEVEL", width=0.04, segments=3)
    return obj


def _cylinder(radius: float, depth: float, location: tuple[float, float, float], **options: object) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=location, **options)
    return bpy.context.object


def make_head() -> bpy.types.Object:
    """Smooth organic head with separate eyes and open edges."""
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.object
    _apply(obj, "SUBSURF", levels=3)
    return obj


def make_ai_scan() -> bpy.types.Object:
    """The head again, with the surface noise of a scan or an AI-made model."""
    obj = make_head()
    rng = random.Random(1)
    for vert in obj.data.vertices:
        vert.co += Vector([rng.uniform(-0.004, 0.004) for _ in range(3)])
    _apply(obj, "TRIANGULATE")
    return obj


def make_bracket() -> bpy.types.Object:
    """Small bevelled plate with three round holes: few triangles, all of them needed."""
    obj = _box((3.0, 2.0, 0.4))
    for x in (-1.0, 0.0, 1.0):
        cutter = _cylinder(0.25, 2.0, (x, 0.0, 0.0), vertices=48)
        _apply(obj, "BOOLEAN", object=cutter, operation="DIFFERENCE")
        bpy.data.objects.remove(cutter)
    _apply(obj, "TRIANGULATE")
    return obj


def make_assembly() -> bpy.types.Object:
    """Machine base made of seven separate parts that touch."""
    parts = [_box((4.0, 2.0, 0.3)), _box((1.0, 1.0, 1.5), z=0.9)]
    parts += [_cylinder(0.12, 0.3, (x, y, 0.25), vertices=24) for x in (-1.7, 1.7) for y in (-0.8, 0.8)]
    parts.append(_cylinder(0.3, 3.0, (0.0, 0.0, 2.0), vertices=48, rotation=(0.0, math.pi / 2.0, 0.0)))
    bpy.ops.object.select_all(action="DESELECT")
    for part in parts:
        part.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    _apply(obj, "SUBSURF", levels=2, subdivision_type="SIMPLE")
    _apply(obj, "TRIANGULATE")
    return obj


def make_bowl() -> bpy.types.Object:
    """Open bowl with a wall thinner than the shape error the add-on allows."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=48)
    obj = bpy.context.object
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > 0.6], context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    _apply(obj, "SOLIDIFY", thickness=0.03)
    _apply(obj, "TRIANGULATE")
    return obj


def make_chair() -> bpy.types.Object:
    """Furniture: thin straight legs that are easy to bend."""
    boxes = [((0.0, 0.0, 0.5), (0.5, 0.5, 0.05)), ((0.0, 0.23, 0.85), (0.5, 0.04, 0.65))]
    boxes += [((x, y, 0.24), (0.05, 0.05, 0.48)) for x in (-0.22, 0.22) for y in (-0.22, 0.22)]
    parts = []
    for location, size in boxes:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
        part = bpy.context.object
        part.scale = size
        bpy.ops.object.transform_apply(location=True, scale=True)
        _apply(part, "BEVEL", width=0.012, segments=5)
        parts.append(part)
    for part in parts:
        part.select_set(True)
    bpy.ops.object.join()
    obj = bpy.context.object
    _apply(obj, "SUBSURF", levels=1, subdivision_type="SIMPLE")
    return obj


def make_gear() -> bpy.types.Object:
    """Wheel with 24 teeth and a round hole: many small flat sides that can turn ragged."""
    bm = bmesh.new()
    rim = []
    for tooth in range(24):
        for part, radius in ((0.0, 0.8), (0.25, 0.8), (0.35, 1.0), (0.65, 1.0), (0.75, 0.8)):
            angle = 2.0 * math.pi * (tooth + part) / 24
            rim.append(bm.verts.new((radius * math.cos(angle), radius * math.sin(angle), 0.0)))
    top = bmesh.ops.extrude_face_region(bm, geom=[bm.faces.new(rim)])["geom"]
    bmesh.ops.translate(bm, verts=[v for v in top if isinstance(v, bmesh.types.BMVert)], vec=(0.0, 0.0, 0.3))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Gear")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Gear", mesh)
    bpy.context.collection.objects.link(obj)
    cutter = _cylinder(0.25, 2.0, (0.0, 0.0, 0.0), vertices=64)
    _apply(obj, "BOOLEAN", object=cutter, operation="DIFFERENCE")
    bpy.data.objects.remove(cutter)
    _apply(obj, "BEVEL", width=0.012, segments=3, limit_method="ANGLE")
    _apply(obj, "TRIANGULATE")
    _apply(obj, "SUBSURF", levels=1, subdivision_type="SIMPLE")
    return obj


def make_text() -> bpy.types.Object:
    """Raised letters: separate thin parts that sit close together."""
    bpy.ops.object.text_add()
    text = bpy.context.object
    text.data.body = "Poly & 8g"
    text.data.extrude, text.data.bevel_depth, text.data.bevel_resolution = 0.12, 0.015, 2
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.object
    _apply(obj, "WELD", merge_threshold=1e-5)
    _apply(obj, "TRIANGULATE")
    return obj


MODELS = {
    "ai_scan": make_ai_scan,
    "bowl": make_bowl,
    "head": make_head,
    "assembly": make_assembly,
    "bracket": make_bracket,
    "chair": make_chair,
    "gear": make_gear,
    "text": make_text,
}


def _import_file(path: Path) -> list[bpy.types.Object]:
    importers = {
        ".obj": bpy.ops.wm.obj_import,
        ".stl": bpy.ops.wm.stl_import,
        ".ply": bpy.ops.wm.ply_import,
        ".fbx": bpy.ops.import_scene.fbx,
        ".glb": bpy.ops.import_scene.gltf,
        ".gltf": bpy.ops.import_scene.gltf,
    }
    importers[path.suffix.lower()](filepath=str(path))
    return [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons)]


# -- checks -----------------------------------------------------------------------------------


def _measure(mesh: bpy.types.Mesh) -> dict[str, float]:
    from poly_gone.core._mesh_utils import collect_face_islands, count_bmesh_tris, count_non_manifold_edges

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        return {
            "tris": count_bmesh_tris(bm),
            "parts": len(collect_face_islands(bm)),
            "broken": count_non_manifold_edges(bm),
            "materials": len({f.material_index for f in bm.faces}),
            "open": sum(e.is_boundary for e in bm.edges),
            "volume": bm.calc_volume(signed=True),
        }
    finally:
        bm.free()


def _run_case(name: str, obj: bpy.types.Object, goal: str, level: str, may_keep: bool) -> list[str]:
    """Optimize ``obj`` once and return what went wrong, measured apart from the add-on's report."""
    from poly_gone.core.topology_metrics import measure_mesh_topology

    settings = bpy.context.scene.poly_gone
    settings.ui_mode = "SIMPLE"
    settings.engine_mode = "HYBRID_AUTO"
    settings.topology_goal = goal
    settings.quality_level = level
    original = obj.data.copy()
    before = _measure(original)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    started = time.monotonic()
    result = bpy.ops.poly_gone.optimize_budget()
    seconds = time.monotonic() - started

    opt = bpy.context.scene.poly_gone_opt
    after = _measure(obj.data)
    error = measure_mesh_topology(obj.data, ref_mesh=original).max_error_pct
    problems = []
    if result != {"FINISHED"}:
        problems.append(f"operator returned {result}")
    if opt.kept_original and not may_keep:
        problems.append(f"model was not changed ({opt.keep_reason})")
    limit = MAX_FLAT_ERROR_PCT if (name, goal) == ("bracket", "KEEP_FLAT") else MAX_ERROR_PCT
    if not error <= limit:
        problems.append(f"shape changed {error:.2f}% (limit {limit}%)")
    if after["tris"] > before["tris"]:
        problems.append("triangles were added")
    if after["broken"] > before["broken"]:
        problems.append("broken edges were added")
    if before["open"] == 0 and after["open"]:
        problems.append(f"{after['open']} open edges in a closed model")
    if before["open"] == 0 and abs(after["volume"] - before["volume"]) > abs(before["volume"]) * MAX_VOLUME_PCT / 100.0:
        problems.append(f"volume went from {before['volume']:.4g} to {after['volume']:.4g}")
    if after["materials"] != before["materials"]:
        problems.append(f"materials went from {before['materials']} to {after['materials']}")
    if not may_keep and after["parts"] != before["parts"]:
        problems.append(f"parts went from {before['parts']} to {after['parts']}")

    outcome = "; ".join(problems) if problems else ("kept as it was" if opt.kept_original else "ok")
    print(
        f"CASE {'FAIL' if problems else 'PASS'} | {name} | {goal} | {level} | "
        f"{before['tris']:,} -> {after['tris']:,} | {error:.2f}% | {opt.quad_ratio:.0f}% quads | "
        f"{seconds:.0f} s | {outcome}",
        flush=True,
    )
    return problems


def _clear() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)


def _run_one(source: str, goals: list[str], levels: list[str]) -> int:
    """Child process: run every requested case for one model or file."""
    import poly_gone

    poly_gone.register()
    failed = 0
    for goal in goals:
        for level in levels:
            _clear()
            if source in MODELS:
                obj = MODELS[source]()
                for material in ("A", "B"):
                    obj.data.materials.append(bpy.data.materials.new(material))
                middle = sum(v.co.x for v in obj.data.vertices) / len(obj.data.vertices)
                for poly in obj.data.polygons:
                    poly.material_index = int(poly.center.x > middle)
                failed += bool(_run_case(source, obj, goal, level, may_keep=False))
            else:
                for obj in _import_file(Path(source)):
                    failed += bool(_run_case(obj.name, obj, goal, level, may_keep=True))
    print(f"MODEL DONE {source}", flush=True)
    return failed


def main() -> int:
    """Start one hidden Blender per model and goal, and report every case."""
    parser = argparse.ArgumentParser(prog="model_matrix.py")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--folder", default="")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--child", default="", help=argparse.SUPPRESS)
    parser.add_argument("--goals", default=",".join(GOALS))
    parser.add_argument("--levels", default=",".join(LEVELS))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if args.child:
        return _run_one(args.child, args.goals.split(","), args.levels.split(","))

    if args.folder:
        kinds = {".obj", ".stl", ".ply", ".fbx", ".glb", ".gltf"}
        sources = [str(p) for p in sorted(Path(args.folder).iterdir()) if p.suffix.lower() in kinds]
    else:
        sources = args.models.split(",")
        unknown = [s for s in sources if s not in MODELS]
        if unknown:
            parser.error(f"unknown models: {', '.join(unknown)}")
    if not sources:
        parser.error("no models found")

    def run_child(source: str, goal: str) -> tuple[int, str]:
        levels = "MEDIUM" if args.quick and source != "bracket" else args.levels
        done = subprocess.run(
            [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1", "--python", __file__]
            + ["--", "--child", source, "--goals", goal, "--levels", levels],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        lines = [line for line in done.stdout.splitlines() if line.startswith("CASE ")]
        print("\n".join(lines), flush=True)
        failed = sum(line.startswith("CASE FAIL") for line in lines)
        if f"MODEL DONE {source}" not in done.stdout:
            print(f"CASE FAIL | {source} | {goal} | stopped early\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}", flush=True)
            failed += 1
        return (failed, source)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda job: run_child(*job), [(s, g) for s in sources for g in args.goals.split(",")]))
    failed = sum(count for count, _source in results)
    print(f"MATRIX {'FAILED: ' + str(failed) + ' case(s)' if failed else 'PASSED'}", flush=True)
    return failed


if __name__ == "__main__":
    if main():
        raise SystemExit(1)

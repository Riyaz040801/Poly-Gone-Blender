# Poly Gone — Epic 2 Report (`#8`: Healing, Occlusion Culling & Exact Poly Budget)

**Status:** Complete & Verified on Blender 4.5.6 LTS (`cp311`) and Blender 5.3.1 (`cp313`)  
**Epic:** `#8` — Tasks `#4`, `#5`, `#6`, `#7`

---

## 1. Delivered Features

### Task `#4` — Windows Native Wheels & Extension Packaging (`cp311` + `cp313`)
* [`scripts/fetch_wheels.ps1`](../scripts/fetch_wheels.ps1): Downloads `manifold3d==4.0.0` and `fast-simplification==0.2.0` (`cp311-win_amd64` + `cp313-win_amd64`) into `poly_gone/wheels/` and extracts `*.data/platlib` DLLs into `.dev_site_py311` / `.dev_site_py313` when `-ExtractDev` is passed.
* [`poly_gone/blender_manifest.toml`](../poly_gone/blender_manifest.toml) & [`.gitignore`](../.gitignore): Declares all 4 `.whl` archives under `wheels = [...]` for `windows-x64` while keeping downloaded wheels, `.dev_site_py*/`, and `dist/` untracked.
* [`poly_gone/core/_deps.py`](../poly_gone/core/_deps.py): Loads native wheels from Blender's extension site-packages or local dev caches with graceful `ImportError` / `OSError` fallback.
* [`scripts/run_tests.ps1`](../scripts/run_tests.ps1): Stages `poly_gone/` in a temporary directory excluding `tests/` and `__pycache__/` before running `blender --command extension build`.

### Task `#5` — Pre-Pass Mesh Healing (`core/repair.py`)
* [`poly_gone/core/repair.py`](../poly_gone/core/repair.py): Implements `RepairConfig`, `RepairReport`, `repair_bmesh()`, and `repair_mesh_object()`:
  * Removes zero-area/degenerate faces and loose vertices/wire edges.
  * Welds close vertices using scale-relative `weld_distance_epsilon(diag)`.
  * Purges tiny floating debris islands (`min_island_tris=16`, `min_island_area_ratio=0.002`, sparing the largest island).
  * Splits `>2`-face non-manifold fin edges and recalculates outward normals per component.
  * Patches small pinholes (`max_hole_sides=4`) by default, or fills up to `4096`-edge openings when `force_watertight=True`.
  * Runs per-island `manifold3d.Mesh64` (`np.float64`) boolean union across multiple closed solids while preserving open shells and multi-material `material_index` assignments.

### Task `#6` — Internal Occlusion Culling (`core/occlusion.py` & `core/_mesh_utils.py`)
* [`poly_gone/core/_mesh_utils.py`](../poly_gone/core/_mesh_utils.py): Shared `BMesh` utilities including `SAMPLE_DIRS` (6 cardinal + 64 Fibonacci sphere directions), `recentered_bmesh()`, `compute_face_visibility()`, `collect_face_islands()`, `count_non_manifold_edges()`, `transfer_material_indices()`, `temporary_object_mode()`, `ensure_single_user_mesh()`, and `apply_bmesh_to_object()`.
* [`poly_gone/core/occlusion.py`](../poly_gone/core/occlusion.py): Implements `OcclusionConfig`, `OcclusionReport`, `cull_occluded_bmesh()`, and `cull_occluded_object()` using `BVHTree` hemisphere raycasting with an edge-neighbor visibility guard.

### Task `#7` — Feature-Locked QEM & Exact Poly Budget (`core/simplify.py` & `core/budget.py`)
* [`poly_gone/core/simplify.py`](../poly_gone/core/simplify.py): Implements `SimplifyConfig`, `SimplifyReport`, and `simplify_bmesh()`:
  * Dissolves redundant coplanar interior edges while protecting boundaries, seams, and sharp creases.
  * Splits sharp feature edges into borders so `fast_simplification.simplify(..., preserve_border=True)` locks creases, then welds borders, cleans degenerate slivers, preserves explicit sharp markings, and transfers `material_index`.
  * Falls back cleanly to Blender's `DECIMATE` modifier (`COLLAPSE`, `delimit={'SHARP', 'SEAM'}`) and shortest-edge collapse when needed.
* [`poly_gone/core/budget.py`](../poly_gone/core/budget.py): Implements `BudgetConfig`, `DeviationMetrics`, `BudgetResult`, `compute_deviation_metrics()`, `enforce_triangle_budget()`, and `optimize_mesh_budget_object()` with strict triangle budget convergence and bidirectional `BVHTree` surface drift metrics.

### Pipeline, UI & Test Integration
* [`poly_gone/core/__init__.py`](../poly_gone/core/__init__.py) & [`poly_gone/pipeline/__init__.py`](../poly_gone/pipeline/__init__.py): Exported Phase 1 & Phase 2 APIs.
* [`poly_gone/pipeline/runner.py`](../poly_gone/pipeline/runner.py): Added `OptimizePipelineConfig`, `OptimizePipelineReport`, and `run_optimize_pipeline()` (`backup -> repair -> occlusion cull -> exact budget`).
* [`poly_gone/ui/properties.py`](../poly_gone/ui/properties.py), [`poly_gone/ui/operators.py`](../poly_gone/ui/operators.py), [`poly_gone/ui/panels.py`](../poly_gone/ui/panels.py): Added `PolyGoneOptimizeResult` (`Scene.poly_gone_opt`), Phase 2 `PolyGoneSettings` + `_on_preset_update`, `POLYGONE_OT_repair_mesh`, `POLYGONE_OT_cull_occluded`, `POLYGONE_OT_optimize_budget`, and N-Panel UI integration.
* [`poly_gone/tests/run_tests.py`](../poly_gone/tests/run_tests.py): Expanded to 19 headless tests covering Phase 1, Phase 2, and all cold-audit regressions.

---

## 2. Bugs & Hazards Caught and Fixed

| Area | Issue Discovered | Fix Applied | Location |
| :--- | :--- | :--- | :--- |
| **Wheel Extraction** | `manifold3d 4.0.0` placed DLLs under `*.data/platlib`, causing `ImportError: DLL load failed` in dev runs. | Copy `*.data/platlib/*` to dev site root in `-ExtractDev` with `try/finally` cleanup. | [`scripts/fetch_wheels.ps1`](../scripts/fetch_wheels.ps1) |
| **Occlusion Header** | `cull_occluded_bmesh` signature/setup lines were dropped during an earlier refactor. | Restored signature and setup cleanly. | [`poly_gone/core/occlusion.py`](../poly_gone/core/occlusion.py) |
| **BMesh Lookup Tables** | `compute_deviation_metrics` indexed `out_verts[idx]` without `ensure_lookup_table()`, raising `IndexError`. | Added `ensure_lookup_table()` on `ref_bm` and `out_bm` verts/faces. | [`poly_gone/core/budget.py`](../poly_gone/core/budget.py) |
| **Edit Mode Safety** | `restore_backup` in Edit Mode lost restored geometry on Edit exit; `audit`/`backup` read stale data; direct API calls failed with `ValueError: Mesh is in editmode`. | Added `temporary_object_mode()` for mutations/restore and `obj.update_from_editmode()` for `audit` and `backup`. | [`poly_gone/core/_mesh_utils.py`](../poly_gone/core/_mesh_utils.py), [`poly_gone/pipeline/runner.py`](../poly_gone/pipeline/runner.py) |
| **Linked Meshes & Naming** | Optimizing mutated sibling `obj.data` (`users > 1`); `restore_original_object` appended `.001`; repeated snapshots leaked `_PG_Backup.001`. | Added `ensure_single_user_mesh()`, ownership-checked `_get_owned_backup()`, and removed `old_mesh` before renaming `restored_mesh`. | [`poly_gone/pipeline/runner.py`](../poly_gone/pipeline/runner.py) |
| **Flipped-Winding Detection** | `edge.is_manifold` returned `True` on inverted-winding 2-face edges; wire meshes scored `100/100` health and counted wire verts as `high_poles`. | Switched 2-face winding check to `not edge.is_contiguous`, penalized wire meshes, and restricted pole checks to `len(link_faces) > 0`. | [`poly_gone/core/audit.py`](../poly_gone/core/audit.py), [`poly_gone/core/_mesh_utils.py`](../poly_gone/core/_mesh_utils.py) |
| **Concave Occlusion** | 26 coarse probe vectors (`dot > 0.15`) falsely culled 48–120 valid inner cavity faces on deep narrow cups. | Expanded `SAMPLE_DIRS` to 6 cardinal + 64 Fibonacci vectors (`min_hemisphere_dot=0.02`). | [`poly_gone/core/_mesh_utils.py`](../poly_gone/core/_mesh_utils.py), [`poly_gone/core/occlusion.py`](../poly_gone/core/occlusion.py) |
| **Repair Over-Capping & Union** | Open `3x3` grids / `12`-seg cups were capped shut; a single open fin aborted `manifold3d` union; `12`-tri debris was skipped; `v.index == -1` broke `vert_map`. | Checked open boundaries per island, set default pinhole `max_hole_sides=4` (`4096` for `force_watertight=True`), bumped `min_island_tris=16`, added `index_update()`, and used `Mesh64`. | [`poly_gone/core/repair.py`](../poly_gone/core/repair.py) |
| **Far-Origin Precision & Slivers** | Meshes at `(100000, -50000, 25000)` lost float32 ray offsets; `simplify` left zero-area slivers, wiped `material_index`, errored on `DECIMATE < 4` faces, and missed `v.index` update / `or` guard. | Added `recentered_bmesh()`, `_cleanup_degenerate_faces()`, `transfer_material_indices()`, `>4`-face `DECIMATE` guard + edge-collapse fallback, and fixed `protected_verts`. | [`poly_gone/core/simplify.py`](../poly_gone/core/simplify.py), [`poly_gone/core/budget.py`](../poly_gone/core/budget.py) |
| **Packaging & UI Hygiene** | Release zip bundled `tests/`; `read_factory_settings` broke extension DLL cleanup; Phase 3 UI props looked active. | Excluded `tests/` during staged build, replaced `read_factory_settings` with `bpy.data` cleanup, and disabled Phase 3 controls in the panel. | [`scripts/run_tests.ps1`](../scripts/run_tests.ps1), [`poly_gone/tests/run_tests.py`](../poly_gone/tests/run_tests.py), [`poly_gone/ui/panels.py`](../poly_gone/ui/panels.py) |

---

## 3. Verification Results

* **Headless Test Suite (`.\scripts\run_tests.ps1 -BuildExtension`):**
  * **Blender 4.5.6 LTS:** `19/19` passed (`0.715s`)
  * **Blender 5.3.1:** `19/19` passed (`0.581s`)
  * **Extension Build:** `dist/poly_gone-0.1.0.zip` (`3,053,419` bytes, `tests/` excluded)
* **Isolated `.zip` Extension Install (`BLENDER_USER_RESOURCES` temp profile):**
  * **Blender 4.5.6 LTS (`cp311`):** Installed, enabled `bl_ext.user_default.poly_gone`, loaded packaged `manifold3d` & `fast_simplification`, and ran `poly_gone.optimize_budget()` (`1,280 -> 120` tris, `1.32%` max drift).
  * **Blender 5.3.1 (`cp313`):** Installed, enabled, loaded `cp313` wheels, and ran `poly_gone.optimize_budget()` (`1,280 -> 120` tris, `1.32%` max drift).

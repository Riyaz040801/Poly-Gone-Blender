# Poly Gone — Epic 4 Report (`#17`: Viewport Overlay, Presets, Batch & v0.1.0 Release)

**Status:** Complete & Verified on Blender 4.5.6 LTS (`cp311`) and Blender 5.3.1 (`cp313`)  
**Epic:** `#17` — Tasks `#14`, `#15`, `#16`  
**Branch:** `feat/epic-4-overlay-presets-release`

---

## 1. Delivered Features

### Task `#14` — Viewport Diagnostic Overlay & Surface Drift Heatmap (`ui/overlay.py`)
* [`poly_gone/ui/overlay.py`](../poly_gone/ui/overlay.py): Implements `OverlayDisplayData`, `build_overlay_data()`, and `OverlayManager`:
  * Extracts world-space sharp/seam crease edges, non-manifold defect edges (wire, `>2`-face fin, non-contiguous winding), and `>=6`-valence interior poles (`len(link_faces) > 0` and not boundary), syncing Edit Mode changes cleanly via `obj.update_from_editmode()`.
  * Computes a per-vertex `BVHTree` drift heatmap against `_get_owned_backup(obj)` normalized by bounding-box diagonal (`green -> yellow -> red`, offset along face normals by `diag * 5e-4`).
  * Uses lazy GPU shader initialization (`UNIFORM_COLOR`, `SMOOTH_COLOR`) inside `SpaceView3D` `POST_VIEW` callbacks only when `not bpy.app.background`, with cached `GPUBatch` buffers (`_ensure_batches`) and clean teardown on `unregister()` and `.blend` file loads (`load_pre` / `load_post` in [`poly_gone/ui/__init__.py`](../poly_gone/ui/__init__.py)).

### Task `#15` — Presets, JSON IO, Guide Creases & Collection Batch Runner
* [`poly_gone/pipeline/presets.py`](../poly_gone/pipeline/presets.py):
  * Defines immutable `PresetProfile` definitions and unified `PRESETS` (`GAME_ASSET`, `SUBD_READY`, `PRINT_WATERTIGHT`, `AI_CLEANUP`), `PRESET_ENUM_ITEMS`, `apply_preset_to_settings()`, and `build_pipeline_config_from_settings()`.
  * Implements schema-validated JSON preset export/import (`export_settings_json()` / `import_settings_json()`) with finite numeric checks, boolean/enum validation, and value clamping.
* [`poly_gone/pipeline/batch.py`](../poly_gone/pipeline/batch.py):
  * Implements `BatchOptimizeReport`, `collect_target_mesh_objects()`, `run_batch_optimize()`, and `restore_batch_backups()`.
  * Safely skips non-mesh objects, `_PolyGone_Backups`, `*_PG_Backup`, and `SOURCE_PROP_KEY`-tagged backup objects while isolating per-object failures so valid assets continue processing.
* [`poly_gone/pipeline/__init__.py`](../poly_gone/pipeline/__init__.py), [`poly_gone/ui/properties.py`](../poly_gone/ui/properties.py), [`poly_gone/ui/operators.py`](../poly_gone/ui/operators.py), [`poly_gone/ui/panels.py`](../poly_gone/ui/panels.py):
  * Exposed `POLYGONE_OT_toggle_overlay`, `POLYGONE_OT_refresh_overlay`, `POLYGONE_OT_mark_guide_crease`, `POLYGONE_OT_clear_guide_crease`, `POLYGONE_OT_batch_optimize`, `POLYGONE_OT_batch_restore`, `POLYGONE_OT_export_preset`, and `POLYGONE_OT_import_preset` in the `Poly Gone` 3D Viewport N-Panel.

### Task `#16` — Dirty-Mesh Benchmark Corpus, Phase 4 Tests & Docs
* [`poly_gone/tests/benchmark.py`](../poly_gone/tests/benchmark.py): Implements `BenchmarkCaseResult` and `run_benchmark_suite()` across 4 dirty procedural assets (`AI_FUSED_SOUP`, `CAD_BOOLEAN_PLATE`, `ORGANIC_SCAN`, `KITBASH_SOLIDS`).
* [`poly_gone/tests/run_tests.py`](../poly_gone/tests/run_tests.py): Added `TestPolyGonePhase4` (`6` new tests covering overlay/heatmap, presets/JSON round-trip, batch optimize/restore, Edit Mode guide creases, dirty benchmarks, and cold-audit regressions; `31` total tests).
* [`README.md`](../README.md): Updated with v0.1.0 features, preset table, overlay/batch docs, and local/CI commands.

---

## 2. Cold-Agent Audit Findings & Fixes

| Area | Hazard / Bug Found | Fix Applied | Location |
| :--- | :--- | :--- | :--- |
| **Blender `//` Preset Paths** | `export_preset` / `import_preset` failed on `//...` paths (`[WinError 161]` / `[Errno 13]`) and logged a `RuntimeWarning`. | Added `options={"PATH_SUPPORTS_BLEND_RELATIVE"}` and `_resolve_preset_filepath()` (`bpy.path.abspath` + unsaved `.blend` warning). | [`poly_gone/ui/operators.py`](../poly_gone/ui/operators.py) |
| **Sparse JSON Preset Import** | Importing JSON with `preset` matching current `settings.preset` skipped applying preset defaults to modified fields. | Always run `apply_preset_to_settings()` before applying explicit JSON overrides. | [`poly_gone/pipeline/presets.py`](../poly_gone/pipeline/presets.py) |
| **Batch Restore Isolation** | `restore_batch_backups` lacked `try/except` around `restore_original_object`, and backup detection missed renamed `*_PG_Backup.001` copies if unlinked. | Added per-object `try/except` isolation and `SOURCE_PROP_KEY` backup ownership check. | [`poly_gone/pipeline/batch.py`](../poly_gone/pipeline/batch.py) |
| **Overlay Lifecycle & Perf** | `load_pre` disabled `OverlayManager` while `show_overlay` stayed `True`; deleted objects left ghost overlays; `_draw_callback` rebuilt VBOs every frame. | Added `@persistent` `_on_load_post`, auto-re-enable in `_refresh_overlay_if_enabled()`, target existence/visibility check, and cached `GPUBatch` buffers (`_ensure_batches`). | [`poly_gone/ui/__init__.py`](../poly_gone/ui/__init__.py), [`poly_gone/ui/operators.py`](../poly_gone/ui/operators.py), [`poly_gone/ui/overlay.py`](../poly_gone/ui/overlay.py) |
| **`NaN` Poisoning Guards** | `NaN` vertex coords or `heatmap_max_pct=nan` produced `NaN` heatmap buffers, solid-red heatmaps, or `NaN` `DeviationMetrics`. | Added `_safe_heatmap_max_pct()`, non-finite vertex/distance filters in `build_overlay_data`, `repair_bmesh`, and `compute_deviation_metrics`. | [`poly_gone/ui/overlay.py`](../poly_gone/ui/overlay.py), [`poly_gone/core/repair.py`](../poly_gone/core/repair.py), [`poly_gone/core/budget.py`](../poly_gone/core/budget.py) |

---

## 3. Verification Results

* **Lint & Manifest:** `compileall` + `tomllib` manifest validation passed (`LINT_AND_MANIFEST_OK`).
* **Full Test Suite (`.\scripts\run_tests.ps1 -BuildExtension -VerifyInstall`):**
  * **Blender 4.5.6 LTS (`cp311`):** `31/31` tests passed (`OK` in `2.045s`), isolated `.zip` install + `optimize_budget()` verified.
  * **Blender 5.3.1 (`cp313`):** `31/31` tests passed (`OK`), isolated `.zip` install + `optimize_budget()` verified.
  * **Extension Build:** `dist/poly_gone-0.1.0.zip` (`3,085,931` bytes, `tests/` excluded).
* **Dirty-Mesh Benchmark Results (Blender 5.3.1):**

| Benchmark Case | Poly Reduction | Runtime | Budget Met | Non-Manifold Edges | Quad Ratio | Max Drift |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `AI_FUSED_SOUP` | `729 -> 262` (`-64.1%`) | `0.095s` | `True` | `0` | `1.00` | `7.35%` |
| `CAD_BOOLEAN_PLATE` | `364 -> 84` (`-76.9%`) | `0.006s` | `True` | `0` | `0.56` | `0.00%` |
| `ORGANIC_SCAN` | `5,120 -> 312` (`-93.9%`) | `0.140s` | `True` | `0` | `1.00` | `2.98%` |
| `KITBASH_SOLIDS` | `576 -> 66` (`-88.5%`) | `0.009s` | `True` | `0` | `0.89` | `0.00%` |

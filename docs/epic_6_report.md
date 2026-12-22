# Poly Gone — Epic 6 Report (`#30`: Clean Quad Topology, Bundled QuadLoom, Rearrange Topo & Easy-Mode UI)

**Status:** Complete & Verified on Blender `4.5.6 LTS` (`cp311`) and Blender `5.3.1` (`cp313`)  
**Epic:** `#30` — Tasks `#31`, `#32`, `#33`, `#34`, `#35`, `#36`  
**Branch:** `feat/epic-6-task-6.1-quadloom-packaging`  
**Plan Document:** [`docs/epic_6_clean_topology_easy_ux_plan.md`](./epic_6_clean_topology_easy_ux_plan.md)

---

## 1. Delivered Features

### Task `#31` — Bundled `quadloom_native` `0.5.0`, GPL-3.0 Notices & Subprocess Verification
* [`poly_gone/blender_manifest.toml`](../poly_gone/blender_manifest.toml): Added `wheels/quadloom_native-0.5.0-cp311-abi3-win_amd64.whl` and shortened `[permissions] files` to `"Worker temp IPC, presets, and optional QuadWild CLI"` (51 chars, within Blender's 64-char limit).
* [`poly_gone/LICENSE`](../poly_gone/LICENSE) & [`poly_gone/THIRD_PARTY_NOTICES.md`](../poly_gone/THIRD_PARTY_NOTICES.md): Bundled full GPL-3.0 license (`35,149` B) and third-party attributions (`CloudyTabzy/QuadLoom` `v0.5.0`, SHA-256, CycloneDX SBOM `sboms/quadloom-py.cyclonedx.json`, `manifold3d`, `fast-simplification`, and Windows DLL-isolation note).
* [`scripts/fetch_wheels.ps1`](../scripts/fetch_wheels.ps1): Added SHA-256 verification (`2378BF3B3557C286158C743BBB999C1A72BB4609AF474A0FEE55AC94AEB7F442`), delete-on-mismatch enforcement, and `PyTags = @("311", "313")` extraction for `.dev_site_py311` / `.dev_site_py313`.
* [`scripts/run_tests.ps1`](../scripts/run_tests.ps1): Switched isolated install verification to a temp `.py` script asserting `quadloom_native` `version == '0.5.0'` and `api == 13` strictly inside `python.exe -I` while asserting `"quadloom_native" not in sys.modules` in the parent Blender process.

### Task `#32` — Topology Metrics Gate & Barycentric Attribute Transfer
* [`poly_gone/core/topology_metrics.py`](../poly_gone/core/topology_metrics.py): Implemented `TopologyMetrics`, `compute_output_face_cap`, `measure_bmesh_topology`, `measure_mesh_topology`, and `evaluate_topology_gate`. Reports `val4_ratio = None` when `interior_vert_count == 0` (e.g., 6-quad cube), excludes pure sharp val-3 CAD corners, and guards against slivers, folded quads, and non-finite coordinates.
* [`poly_gone/core/attr_transfer.py`](../poly_gone/core/attr_transfer.py): Implemented `MAX_BLENDER_UV_LAYERS = 8`, `SourceAttributeData`, `extract_mesh_transfer_source`, `apply_quadloom_transfer_map_to_mesh` (mapping `uint32` sentinel `0xFFFFFFFF` to `-1`), `transfer_attributes_bvh`, and `transfer_attributes_bvh_from_bmesh`.

### Task `#33` — Subprocess `QuadLoom` Worker, Timeout Watchdog & Goal-Driven Cascade
* [`poly_gone/ui/progress.py`](../poly_gone/ui/progress.py): Added `find_package_root_no_import`, `SubprocessWorkerProtocol`, lock-protected `_ACTIVE_JOBS` registry (`register_active_job` / `unregister_active_job`), and a `120.0s` timeout watchdog on `SubprocessQEMJob`.
* [`poly_gone/core/remesh_organic.py`](../poly_gone/core/remesh_organic.py): Added `safe_project_bmesh_to_ref` (`max_dist = min(0.08 * diag, 2.0 * avg_edge_len)`, `min_normal_dot = 0.25`, per-island BVH up to `64` islands) and `_align_solver_islands_to_ref` to re-orient globally inverted `QuadriFlow` islands before safe projection.
* [`poly_gone/pipeline/feature_quad_backend.py`](../poly_gone/pipeline/feature_quad_backend.py): Implemented `QuadLoomConfig`, `QuadLoomResult`, `is_quadloom_available`, `SubprocessQuadLoomJob` (`python.exe -I` + `find_package_root_no_import` + atomic `.tmp` / `os.replace` IPC + cancel/timeout cleanup), `apply_quadloom_result_to_mesh`, and `run_quadloom_on_mesh`. Matches live `quadloom_native` `0.5.0` API (`api == 13`): `params["quad"]`, `int32` material array, raw `bytes -> np.frombuffer`, `transfer_map`, and formatted warning strings.
* [`poly_gone/pipeline/solver_backends.py`](../poly_gone/pipeline/solver_backends.py): Added `run_planar_dissolve_bmesh` for exact zero-drift coplanar dissolve (`KEEP_FLAT`).
* [`poly_gone/pipeline/runner.py`](../poly_gone/pipeline/runner.py): Added `resolve_quality_target_tris`, goal-driven routing (`LEGACY`, `CLEAN_QUADS`, `KEEP_FLAT`, `ULTRA_LOW`), `quality_level` (`LOW`, `MEDIUM`, `HIGH`), async `active_quadloom_job` modal integration, coarse-to-fine funnels for `CLEAN_QUADS` (`HARD_SURFACE`, `ORGANIC`, and `HYBRID_AUTO` >`120k`) and `ULTRA_LOW`, and UV preservation/8-layer guard in `_append_bmesh`.
* [`poly_gone/pipeline/presets.py`](../poly_gone/pipeline/presets.py): Added `topology_goal`, `quality_level`, `build_simple_pipeline_config`, and `"LEGACY"` enum-assignment guards across `apply_preset_to_settings`, `build_pipeline_config_from_settings`, and `import_settings_json`.
* [`poly_gone/core/budget.py`](../poly_gone/core/budget.py): Added concave n-gon guard (`if len(face.verts) > 4: continue`) in `compute_deviation_metrics` to eliminate false centroid drift on concave `>4`-gons produced by `KEEP_FLAT`.

### Task `#34` — One-Click `Rearrange Topo` Core & Safe Projection
* [`poly_gone/core/rearrange.py`](../poly_gone/core/rearrange.py): Implemented `OPEN_CUT_PROP_KEY`, `VALID_REARRANGE_MODES` (`CLEAN_QUADS`, `REBUILD_FLAT`, `SMOOTH_REFLOW`), `RearrangeConfig`, `RearrangeReport`, and `rearrange_mesh_object`. Includes open-cut voxelization blocking, missing-backup warning, `QuadLoom` vs `QuadriFlow` quality ranking on smooth organic meshes, `QuadWild` bounds check against pre-solve input, safe pole relaxation, BVH UV/material transfer, and atomic datablock commit.

### Task `#35` — 4-Control Easy-Mode UI & Operators
* [`poly_gone/ui/properties.py`](../poly_gone/ui/properties.py): Defaulted `ui_mode` to `"SIMPLE"` (`Easy Mode`); added `topology_goal`, `quality_level`, `rearrange_mode`, `project_to_backup`, extended `PolyGoneOptimizeResult`, and guarded `_on_preset_update` for `"LEGACY"`.
* [`poly_gone/ui/operators.py`](../poly_gone/ui/operators.py): Added `POLYGONE_OT_rearrange_topo`, goal-aware `_format_goal_summary` / `_populate_rearrange_state`, and `SIMPLE` ratio handling in `batch_optimize`.
* [`poly_gone/ui/panels.py`](../poly_gone/ui/panels.py): Set explicit `bl_order` (`0, 10, 20, 30, 40, 50`) with all 5 `DEFAULT_CLOSED` sub-panels under `POLYGONE_PT_main`, 4-control Easy Mode default, `Audit Mesh` in `Diagnostics`, and `ui_mode` toggle + `Rearrange Topo` in `Advanced`.

### Task `#36` — Phase 6 Tests, Dual-Blender Verification & Cold Audit
* [`poly_gone/tests/run_tests.py`](../poly_gone/tests/run_tests.py): Set `settings.ui_mode = "ADVANCED"` in 4 legacy tests and added `TestPolyGonePhase6` (3 tests: `test_quadloom_clean_quads_uvs_materials_and_dll_isolation`, `test_keep_flat_zero_drift_and_rearrange_topo`, `test_easy_mode_ui_precedence_and_license_files`), bringing the suite to `39` tests.

---

## 2. Verification & Metrics

### Full Test Suite & Extension Build (`scripts/run_tests.ps1 -BuildExtension -VerifyInstall`)
| Target | Test Result | Duration | Isolated Subprocess `quadloom_native` Check | Parent DLL Import |
| :--- | :--- | :--- | :--- | :--- |
| **Blender `4.5.6 LTS` (`cp311`)** | `39/39` OK | `146.744s` | `{'version': '0.5.0', 'api': 13, 'fault_injection': False, 'profile': 'release'}` | `False` (clean) |
| **Blender `5.3.1` (`cp313`)** | `39/39` OK | `141.126s` | `{'version': '0.5.0', 'api': 13, 'fault_injection': False, 'profile': 'release'}` | `False` (clean) |

* **Built Extension:** `dist/poly_gone-0.1.0.zip` (`5,014,757` bytes, gitignored; `37` entries; byte-identical to working tree).
* **Bundled Wheel SHA-256:** `2378BF3B3557C286158C743BBB999C1A72BB4609AF474A0FEE55AC94AEB7F442` (exact match, gitignored per `.gitignore`).

### Live Topology Metrics (Observed in Diagnostics)
| Case | Backend | Quads | `val4` | `pole_6+` | Sliver | Max Drift |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Decimated icosphere (`subdiv=5`, `ratio=0.16`, `target=400`) | `QUADLOOM` | `100.0%` | `84.7%` | `1` | `0.27%` | `0.93%` |
| Decimated icosphere (`subdiv=5`, `ratio=0.16`, `target=400`) | `QUADRIFLOW` | `100.0%` | `98.1%` | `0` | `0.00%` | `0.46%` |

### Legacy Benchmark Corpus (`TestPolyGonePhase4.test_benchmark_suite_passes`)
| Asset | Tris (Before -> After) | 4.5.6 LTS | 5.3.1 | `quad_ratio` | `max_error_pct` | `nm_edges` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `AI_FUSED_SOUP` | `729 -> 269` (`-63.1%`) | `0.235s` | `0.175s` | `0.04` | `1.40%` | `0` |
| `CAD_BOOLEAN_PLATE` | `364 -> 180` (`-50.5%`) | `0.022s` | `0.011s` | `0.59` | `0.00%` | `0` |
| `ORGANIC_SCAN` | `5120 -> 312` (`-93.9%`) | `0.353s` | `0.154s` | `1.00` | `3.03%` | `0` |
| `KITBASH_SOLIDS` | `576 -> 140` (`-75.7%`) | `0.024s` | `0.015s` | `0.94` | `0.00%` | `0` |

---

## 3. Issues Found & Fixed (Testing + Cold Audit)

Cold read-only audit reported **0 `CRITICAL`**, **2 `HIGH`**, **5 `MEDIUM`**, and **7 `LOW`** findings. Key fixes applied:

| Severity | Issue | Fix Applied | File |
| :--- | :--- | :--- | :--- |
| **Test / Core** | `QuadriFlow` returned inverted normals on the bisected quarter-sphere (`median dot = -0.989`), blocking 51/56 verts from projecting; cap-cut seam verts also had tilted normals. | Added `_align_solver_islands_to_ref()` before projection; kept `min_normal_dot=0.25` for body verts and relaxed dot only for `v.is_boundary` or verts strictly on the symmetry plane (`<= seam_plane_tol`). | [`poly_gone/core/remesh_organic.py`](../poly_gone/core/remesh_organic.py) |
| **Quality** | On smooth crease-less organic spheres, `QuadLoom` yielded `val4=84.7%, pole_6p=1` while `QuadriFlow` yielded `val4=98.1%, pole_6p=0, err=0.46%`. | When `QuadLoom` returns `val4_ratio < 0.90` or `pole_6p > 0` in `CLEAN_QUADS`, compare `QuadriFlow` and keep the higher-scoring mesh. | [`poly_gone/core/rearrange.py`](../poly_gone/core/rearrange.py) |
| **Test** | `reverse_faces` received duplicate `BMFace` entries in thin-wall fixture; Blender `5.3.1` `BOOLEAN` left a leading `None` material slot on `_build_beveled_holed_plate`. | Deduplicated faces with `list({...})` and called `plate.data.materials.clear()` before appending test materials. | [`poly_gone/tests/run_tests.py`](../poly_gone/tests/run_tests.py) |
| **`HIGH`** | Stale/uninitialized `f.index` passed to `_extract_face_subset_bmesh` could drop or misroute faces after repair/cull. | Added `self._bm.faces.index_update()` before building island face-index sets in `KEEP_FLAT` and `CLEAN_QUADS`/`HYBRID_AUTO`. | [`poly_gone/pipeline/runner.py`](../poly_gone/pipeline/runner.py) |
| **`HIGH`** | Default Easy Mode (`HYBRID_AUTO` + `CLEAN_QUADS`) and `ULTRA_LOW` bypassed coarse-to-fine funnels on 1M+ meshes. | Enabled `HS_DECIMATE` / `ORGANIC` funnels for `CLEAN_QUADS` + `HYBRID_AUTO` (`>120k`) and `ULTRA_LOW`. | [`poly_gone/pipeline/runner.py`](../poly_gone/pipeline/runner.py) |
| **`MEDIUM`** | `_try_quadwild_candidate` compared `_bmesh_bounds_within_pad(work_bm, work_bm, ...)` against itself. | Saved `in_bm = work_bm.copy()` before solving and compared `(in_bm, work_bm)` (freed in `finally`). | [`poly_gone/core/rearrange.py`](../poly_gone/core/rearrange.py) |
| **`MEDIUM`** | Candidate score coerced `val4_ratio=None` to `0.0`. | Treated `None` neutrally as `1.0` during `QuadLoom` vs `QuadriFlow` comparison. | [`poly_gone/core/rearrange.py`](../poly_gone/core/rearrange.py) |
| **`LOW`** | `_append_bmesh` did not guard Blender's 8-UV layer cap when appending disjoint UV layer names. | Added `if len(dst_bm.loops.layers.uv) >= 8: continue` guard. | [`poly_gone/pipeline/runner.py`](../poly_gone/pipeline/runner.py) |

### Deferred Non-Blocking Notes
* [`poly_gone/core/attr_transfer.py`](../poly_gone/core/attr_transfer.py): BVH transfer striding (`max_src_tris=250_000`) and full Python `Vector` list allocation / `float32` non-recentered queries on 1M+ meshes.
* [`poly_gone/pipeline/feature_quad_backend.py`](../poly_gone/pipeline/feature_quad_backend.py): Guard against `from_pydata` silently dropping duplicate faces before index-based UV/material assignment.
* Minor LOW notes: `_step_organic_funnel` ignores boolean return from `_run_fine_remesh_and_deviation` (sync today), redundant `ensure_single_user_mesh` before full datablock swap in `_commit_candidate_mesh`, redundant `_push_undo_safe` in `POLYGONE_OT_rearrange_topo`, and `RearrangeReport.warnings` vs `uv_warnings` routing for QuadLoom UV-cap warnings.
* Note: The cold audit was not re-run after applying the fixes listed above; verification was performed via the full `39/39` dual-Blender test suite, build, and isolated install checks.

---

## 4. Diff Summary
`13` modified tracked files (`+2,677 / -197` lines) plus `6` new addon files (`poly_gone/LICENSE`, `poly_gone/THIRD_PARTY_NOTICES.md`, `poly_gone/core/attr_transfer.py`, `poly_gone/core/rearrange.py`, `poly_gone/core/topology_metrics.py`, `poly_gone/pipeline/feature_quad_backend.py`) and this report (`docs/epic_6_report.md`).

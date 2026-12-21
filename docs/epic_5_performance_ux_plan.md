# Epic 5: Large-Mesh Performance, Structure Preservation, Progress HUD, Mesh Separation & UI Redesign

**Status:** Proposed Implementation Plan (Derived from real-world GUI testing on a 1.7M-poly mesh + Cold Structure Preservation Audit in Blender `4.5.6 LTS` & `5.3.1` on `main` @ `5581091`)  
**Target Branch / Scope:** Blender 4.2 LTS+ through 5.3+ (`windows-x64`, `fast-simplification==0.2.0`, `manifold3d==4.0.0`, `QuadriFlow`)

---

## 1. Root-Cause Diagnosis (1.7M Freeze, Crashes & Why Mesh Structure Was Damaged)

Inspection of `main` plus headless Blender `4.5.6 LTS` & `5.3.1` probes explain both the UI freeze/OOM issues and why optimization currently destroys mesh geometry structure:

| Symptom | Root Cause in Current Codebase | File / Symbol Reference |
| :--- | :--- | :--- |
| **Blender shows "Not Responding" / freezes during Audit & Optimize** | Operators run synchronously inside `execute(self, context)` on Blender's main UI thread without a `modal()` timer or `wm.progress_update()`, preventing Windows from pumping OS/window messages. | [`operators.py`](../poly_gone/ui/operators.py#L81-L130) (`POLYGONE_OT_audit_mesh`), [`operators.py`](../poly_gone/ui/operators.py#L248-L306) (`POLYGONE_OT_optimize_budget`) |
| **Multi-part assemblies welded, bolts deleted, materials wiped** | `repair_bmesh()` runs `Manifold.batch_boolean(OpType.Add)` whenever `len(islands_now) > 1` (even when `force_watertight=False`), fusing parts, raising max error to `9.87%`, and deleting `<=16`-tri bolts/pins via `purge_debris_islands`. | [`repair.py`](../poly_gone/core/repair.py#L31-L36), [`repair.py`](../poly_gone/core/repair.py#L213-L268) |
| **Holes ripped into overlapping shells & boolean seams** | `cull_occluded_bmesh()` (`cull_interior_faces=True`) deletes individual occluded faces, ripping `29.4%` (`243` open holes) in touching parts or `21` open holes (`15.54%` max error) at boolean seams. | [`occlusion.py`](../poly_gone/core/occlusion.py#L54-L93), [`_mesh_utils.py`](../poly_gone/core/_mesh_utils.py#L163-L214) |
| **Corners, holes & silhouettes crushed (`agg=10.0`)** | `budget.py` (`strict_budget=True` + default `target_tris=10000`) flips `lock_features=False`, cranks `aggressiveness=10.0`, strips creases, runs global `remove_doubles`, and calls un-delimited fallback collapse. | [`budget.py`](../poly_gone/core/budget.py#L145-L169), [`simplify.py`](../poly_gone/core/simplify.py#L156-L210) |
| **Beveled hard-surface meshes melted by `QuadriFlow` & wide quad-join** | `runner.py` routes `HYBRID_AUTO` with `hard_surface_ratio < 0.5` to `ORGANIC` even when 100% of islands are `HARD_SURFACE`; `remesh_hardsurface` dissolves coplanar edges before simplify (`5x` worse error) and joins bevels up to `20°`/`40°`. | [`classify.py`](../poly_gone/core/classify.py#L147-L153), [`runner.py`](../poly_gone/pipeline/runner.py#L490-L514), [`remesh_hardsurface.py`](../poly_gone/core/remesh_hardsurface.py#L259-L299) |
| **Open CAD shells capped shut & slender tips shrunk** | `QuadriFlow` caps open tube ends (`bnd=96 -> 0`), `remesh_organic` thin walls/silent `VOXEL` warp corners, and `target_tris=10000` upsamples smaller organic meshes while shrinking slender tips (`6.3%` max error). | [`remesh_organic.py`](../poly_gone/core/remesh_organic.py#L253-L281), [`solver_backends.py`](../poly_gone/pipeline/solver_backends.py#L193-L318) |
| **Slow Audit (>10s) & severe Occlusion hang on 1.7M tris** | `audit_mesh()` uses `BMesh` + Python loops; `cull_occluded_bmesh()` calls `compute_face_visibility(..., max_sampled_faces=None)` firing up to 70 rays per face in Python. | [`audit.py`](../poly_gone/core/audit.py#L120-L167), [`occlusion.py`](../poly_gone/core/occlusion.py#L54-L59) |
| **High RAM spikes & crashes in Simplify / Pipeline / Overlay** | Multiple full-res copies pile up (`obj.data`, `_PolyGone_Backups`, `bm`, `pre_remesh_bm`, `ref_bm`, `work_bm`), plus `OverlayManager.build_overlay_data()` reloading 1.7M `backup_obj.data` after completion. | [`runner.py`](../poly_gone/pipeline/runner.py#L430-L477), [`overlay.py`](../poly_gone/ui/overlay.py#L168-L221) |
| **Cluttered UI / no >500K safeguard** | `POLYGONE_PT_main.draw()` stacks 6 flat boxes with clipped `a \| b \| c` text and optimizes >500K–1.7M+ objects with `target_tris=10000` with no warning or separation workflow. | [`panels.py`](../poly_gone/ui/panels.py#L11-L212), [`properties.py`](../poly_gone/ui/properties.py#L134-L198) |

---

## 2. Architecture Overview (5 Workstreams)

```
User clicks Audit / Optimize
        │
        ▼
[Check Mesh Tri Count > 500K?] ──(Yes on Optimize)──► [POLYGONE_OT_large_mesh_prompt Dialog]
        │                                                  ├─ Auto-Separate into Sub-Collections (+ surface profile + warning)
       (No / Proceed Single Mesh)                          ├─ Cancel to Separate Manually
        │                                                  └─ Invoke POLYGONE_OT_optimize_budget (Single Coarse-to-Fine)
        ▼
[Workstream A: Non-Freezing Modal Stage Runner + Viewport HUD]
        │
        ├─ Fast Path: Vectorized calc_loop_triangles + foreach_get Audit (NumPy)
        └─ Optimization Path (Workstreams C & E: Coarse-to-Fine + Structure Preservation):
             Stage 1: Pre-Reduction (Time-Sliced DECIMATE(SHARP|SEAM|MAT) for Hard-Surface;
                      Subprocess QEM for >200K smooth Organic)
             Stage 2: Non-Destructive Repair (no auto-boolean) + Island-Only Occlusion Cull
             Stage 3: Area-Weighted Classify Fix + Protected Hard-Surface DECIMATE / Guarded QuadriFlow
             Stage 4: Error-Bounded Budget (max Hausdorff guard, never unlock borders) + Cap Overlay (250K)
             Stage 5: Atomic Commit to obj.data + Clean HUD + Workstream D Compact Metrics UI
```

---

## 3. Detailed Implementation Plan

### Workstream A — Non-Freezing Modal Progress & Viewport HUD

**Goal:** Eliminate OS "Not Responding" hangs during `Audit`, `Optimize`, and `Batch Optimize`, while giving the user clear stage progress, percentage completion, ETA/elapsed time, and `ESC` cancellation.

#### Critical Thread-Safety & GIL Constraints in Blender
1. **`bpy` / `BMesh` Main-Thread Rule:** `bpy.data`, `bpy.types.Mesh`, `BMesh`, and `BVHTree` are **not thread-safe** and must only be accessed on Blender's main thread.
2. **`fast_simplification` GIL & Global State Hazard (Verified):** Inspection of `.dev_site_py311/fast_simplification/_simplify.cpp` & `Simplify.h` shows `fast_simplification.simplify()` does **not** release the Python GIL (`~1.38s` on 1.7M tris stalls Python threads) and uses global C++ vectors (`Simplify::vertices`, `Simplify::triangles`). Therefore, **never run `fast_simplification` inside a Python `threading.Thread`**.
3. **Safe Non-Freezing Architecture (Hybrid Subprocess + Time-Sliced Modal Stages):**
   - **For `> 200K` Coarse QEM Funnel Stages:** Offload `(points, tris)` `.npz` buffers to an isolated worker **subprocess** (using Blender's bundled Python `Path(sys.prefix) / "bin" / "python.exe"` on Windows, with clean automatic fallback to time-sliced main-thread passes if unavailable). A subprocess releases Blender's main loop 100%, lets `modal()` pump Windows events & HUD frames smoothly at 20 FPS, avoids global C++ races, and allows instant `proc.terminate()` on `ESC`.
   - **For Main-Thread `bpy`/`BMesh` Stages:** Execute discrete queued steps (Audit `foreach_get`, Repair, Occlusion Cull, Fine Remesh, Atomic Commit) one step per `modal()` `TIMER` tick (`0.05s`) so the HUD redraws and `ESC` is checked cleanly between every stage.

#### Proposed Components (`poly_gone/ui/progress.py` + updates to `operators.py` & `overlay.py`)
1. **Shared Progress State (`ProgressState` dataclass):**
   - Fields: `active: bool`, `title: str`, `stage_label: str`, `stage_index: int`, `stage_total: int`, `fraction: float` (`0.0..1.0`), `detail: str`, `elapsed_sec: float`, `cancel_requested: bool`, `worker_proc: subprocess.Popen | None`, `target_obj_name: str`.
2. **Dual Progress Presentation:**
   - **Blender Status Bar Progress:** `context.window_manager.progress_begin(0, 100)` / `progress_update(int(fraction * 100))` / `progress_end()`.
   - **3D Viewport Loading HUD (`POST_PIXEL` draw handler, decoupled from `OverlayManager`):**
     - Registered independently from `OverlayManager` (`poly_gone/ui/overlay.py`'s `POST_VIEW` handler tied to `show_overlay`) using `SpaceView3D.draw_handler_add(..., "WINDOW", "POST_PIXEL")`.
     - Uses Blender 4.2+–5.3 compatible `gpu.shader.from_builtin("UNIFORM_COLOR")` (not removed `"2D_UNIFORM_COLOR"`) and 2-argument `blf.size(fontid, int(px * context.preferences.system.ui_scale))`.
     - Renders a compact dark semi-transparent card in the bottom-center of the 3D Viewport showing:
       - Operation title (e.g., `Poly Gone — Optimizing Hero_Mech (1.72M tris)`)
       - Current stage (`Stage 2/5: Coarse QEM Reduction (1.72M -> 150K)...`)
       - Smooth progress bar (`64%`) + elapsed time (`4.2s`)
       - Hint: `Press ESC to cancel safely`
   - **N-Panel Inline Banner:** While `ProgressState.active` is True, `POLYGONE_PT_main.draw()` shows a compact live progress box and disables conflicting action buttons (`row.enabled = False`).
3. **Modal Lifecycle, `UNDO` Safety & Teardown Guards (`POLYGONE_OT_audit_mesh`, `POLYGONE_OT_optimize_budget`, `POLYGONE_OT_batch_optimize`):**
   - **Interactive `invoke()` vs Synchronous `execute()`:**
     - `invoke()` handles interactive UI (`RUNNING_MODAL` + `TIMER` + HUD), whereas `execute()` stays **100% synchronous** returning `{"FINISHED"}` so `scripts/run_tests.ps1`, CI, scripting calls, and `F9` Redo Last / `Shift+R` Repeat Last (`EXEC_DEFAULT`) continue working cleanly.
     - Do **not** launch `RUNNING_MODAL` directly out of `wm.invoke_props_dialog()` — split the `>500K` prompt into `POLYGONE_OT_large_mesh_prompt` (Workstream B), whose `execute()` dispatches the target operator via `"INVOKE_DEFAULT"`.
   - **Deferred Mutation & `UNDO` Integrity:** Defer mutating `obj.data` (or creating backups if none existed before start) until final commit, or track newly created backups/temp objects in the job context so `ESC` (`CANCELLED`) terminates any subprocess, removes partial artifacts cleanly, and records a single clean Undo push (`bpy.ops.ed.undo_push`) only upon final commit.
   - **Lifecycle Teardown Guard:** Register a `bpy.app.handlers.load_pre` hook and `unregister()` cleanup that cancels active modal jobs, terminates any running worker subprocess, and removes the `POST_PIXEL` handler so loading a `.blend` or deleting the active object mid-run never causes `EXCEPTION_ACCESS_VIOLATION`.

---

### Workstream B — `>500K` Threshold Prompt & Mesh Separator with Sub-Collections

**Goal:** Prevent users from unknowingly feeding massive monolithic/multi-part CAD or sculpt assemblies (>500,000 triangles) into single-pass remeshing, and provide a first-class **Mesh Separator** organized into collections/sub-collections so parts can be processed individually or via `Batch Optimize`.

#### 1. Pre-Flight Prompt (`>500K` Threshold)
- Configurable threshold property on `PolyGoneSettings`: `large_mesh_threshold_tris` (default `500_000`, adjustable in settings/setup).
- When the user clicks **Optimize** on an active object whose evaluated/base triangle count exceeds `500_000`:
  - `POLYGONE_OT_optimize_budget.invoke()` immediately delegates to a dedicated dialog operator `POLYGONE_OT_large_mesh_prompt("INVOKE_DEFAULT")` (so `POLYGONE_OT_large_mesh_prompt.execute()` cleanly invokes the chosen follow-up operator via `"INVOKE_DEFAULT"`, avoiding the Blender trap of starting `RUNNING_MODAL` directly inside a dialog's `execute()`).
  - Dialog displays:
    - Object name & exact triangle count (e.g., `1,724,800 tris — exceeds 500,000 recommended single-mesh limit`).
    - Explicit **Accuracy Warning** (highlighted alert box):
      > *Warning: Auto Mesh Separation splits the object into independent parts or spatial chunks before optimization. Silhouette seams, inter-part occlusion culling, and shared borders between separated parts will not cross-communicate, so final fit/continuity may be slightly less accurate than manual part separation.*
    - Radio `EnumProperty` `large_mesh_action`:
      1. `AUTO_SEPARATE` — **Auto-Separate into Sub-Collections (Recommended for speed)**: Runs `POLYGONE_OT_separate_mesh`, keeps the original safe in `_PolyGone_Backups`, places parts into `<Name>_PolyGone_Parts` sub-collections, and hides the original in `_PolyGone_Backups` (leaving parts ready for single or proportional-budget Batch Optimize).
      2. `MANUAL_SEPARATE` — **Stop so I can separate manually**: Cancels cleanly with guidance to separate logical components (`Edit Mode -> P -> By Loose Parts / Selection`) before optimizing.
      3. `PROCEED_SINGLE` — **Optimize as single mesh (Coarse-to-Fine mode)**: Dispatches `POLYGONE_OT_optimize_budget("INVOKE_DEFAULT", skip_large_prompt=True)` to run progressive coarse-to-fine optimization (Workstream C) with HUD progress.
    - **Object Surface Type Selector (`separation_surface_type`: `AUTO_DETECT` / `HARD_SURFACE` / `ORGANIC`):**
      - Lets the user explicitly tell the separator whether the mesh is **Hard-Surface**, **Organic**, or **Auto-Detect (Mixed)** before separating, controlling how splits are made, which sub-collections are created, and which remeshing engine each part uses downstream.

#### 2. Mesh Separator Engine (`poly_gone/core/separate.py` & `POLYGONE_OT_separate_mesh`)
Handles **multi-island CAD/kitbash assemblies**, **mixed Hard-Surface + Organic characters/props**, and **single-island monolithic dense meshes**:

- **Step 0 — Pre-Separation Modifiers, Transforms & Original State:**
  - Explicitly handle `obj.modifiers` (default option to evaluate/apply constructive modifiers before separating, or warn & copy cleanly without re-running `Mirror`/`Subsurf`/`Boolean` on every child chunk).
  - Bake/normalize non-uniform `obj.scale` into vertex coordinates (via `recentered_bmesh` / scaled coordinates) before angle classification or axis bisection so skewed scales don't corrupt dihedral angles or bounding-box splits.
  - Ensure single-user data (`mesh.users > 1`), then save an immutable backup snapshot using `backup_original_object()` in `_PolyGone_Backups` and **unlink/hide the active pre-split mesh from scene view** while retaining a link/metadata pointer (`poly_gone_split_source`) so it doesn't visually z-fight with `<Name>_PolyGone_Parts` and 1-click `Restore Backup` can delete `_PolyGone_Parts` and restore the original seamlessly.
- **Step 1 — Separation Strategy (`separation_mode` + `separation_surface_type`):**
  - Supports explicit separation modes: `AUTO`, `BY_LOOSE_PARTS`, `BY_SURFACE_ZONE` (*Hard-Surface vs Organic*), `BY_MATERIAL`, and `SPATIAL_CHUNKS`.
  - **Connected-Component & Zone Detection (Zero `scipy` Dependency):**
    - Note: Blender's bundled Python ships NumPy without `scipy`. Implement island component discovery via flat `np.int32` edge/vertex arrays + fast C-speed/NumPy iterative pointer-jumping or typed array Disjoint-Set over vertex/triangle indices, and compute dihedral angles from `mesh.edges` + `mesh.polygons` normals reusing [`ClassifyConfig`](../poly_gone/core/classify.py#L14-L20) thresholds.
  - **Surface-Type Aware Behavior (`HARD_SURFACE` vs `ORGANIC` vs `AUTO_DETECT`):**
    - **`HARD_SURFACE` Option:**
      - Prioritizes splitting by loose CAD components and optionally along sharp crease boundaries (`>= crease_angle_rad`) when breaking up oversized shells.
      - Monolithic fallback uses planar **Spatial Chunking** along bounding-box axes (`SPATIAL_CHUNKS`) and stamps each part with `poly_gone_engine_override = "HARD_SURFACE"` so [`run_batch_optimize`](../poly_gone/pipeline/batch.py#L100-L143) runs [`remesh_hardsurface_bmesh`](../poly_gone/core/remesh_hardsurface.py#L254-L279) with circular hole & crease preservation.
    - **`ORGANIC` Option:**
      - Separates loose sculpt sub-parts (e.g., hair, limbs, clothing, accessories) first without slicing across smooth curved surfaces.
      - **Important (`QuadriFlow` Compatibility):** Monolithic single-island organic sculpts must **not** be auto-sliced via `SPATIAL_CHUNKS` in `AUTO` mode, because open spatial cut boundaries make `QuadriFlow` fail (`Warning: QuadriFlow: The mesh needs to be manifold...`) and disable `Voxel+QuadriFlow` in [`solver_backends.py#L282`](../poly_gone/pipeline/solver_backends.py#L282). Instead, monolithic `ORGANIC` meshes route straight to **Single-Mesh Coarse-to-Fine `QuadriFlow`** (Workstream C), reserving `SPATIAL_CHUNKS` strictly for explicit user override with an explicit warning that `QuadriFlow`/occlusion culling will be disabled on open cut seams.
      - Stamps each separated organic sub-part with `poly_gone_engine_override = "ORGANIC"`.
    - **`AUTO_DETECT` / `BY_SURFACE_ZONE` Option:**
      - Runs island-level hard-surface vs organic classification first using [`ClassifyConfig`](../poly_gone/core/classify.py#L14-L20) / `classify_bmesh()` (avoiding face-level Swiss-cheese fragmentation of smooth bevels). Only splits connected mixed shells along major crease loops (`sharp_ratio` region growing with minimum island face threshold), stamping each resulting part with `poly_gone_engine_override = "HARD_SURFACE" | "ORGANIC"`.
  - **Open-Cut Chunk Protection (`poly_gone_has_open_cut = True`):**
    - Any chunk produced by `SPATIAL_CHUNKS` (or open boundary cut) is stamped with `poly_gone_has_open_cut = True` and `poly_gone_off_origin_part = True`:
      - [`repair_bmesh`](../poly_gone/core/repair.py#L252-L268) skips `holes_fill()`, `purge_debris_islands()`, and multi-island `Manifold.batch_boolean` on tagged cut chunks so spatial cut planes are never capped with internal walls.
      - `cull_occluded_bmesh()` skips open-cut chunks (since outward rays leak out of open cut borders; occlusion culling runs prior to splitting or only on closed parts).
      - Local-origin `symmetry_x/y/z` in [`symmetry.py`](../poly_gone/core/symmetry.py) is skipped on off-origin separated parts (`poly_gone_off_origin_part = True`) so `bisect_for_symmetry` around `(0,0,0)` never destroys offset components.
  - **Size & Chunk Guardrails:**
    - If a multi-island mesh has hundreds of tiny fasteners (`<1K tris`), optionally groups tiny parts into batched sub-parts so the Outliner stays clean instead of spawning 2,000 tiny objects.
    - If any resulting hard-surface part remains `> max_chunk_tris` (default `250K–400K`) in `AUTO` / `SPATIAL_CHUNKS` mode, recursively bisects along the longest axis at median face centroid with `poly_gone_split_group` metadata.
- **Step 2 — Hierarchical Collection & Sub-Collection Layout:**
  - Create root collection: `<ObjectName>_PolyGone_Parts` linked to the active scene.
  - Organize parts into clear sub-collections matching the chosen surface/separation mode:
    - When `separation_surface_type == "AUTO_DETECT"` or `BY_SURFACE_ZONE` separates mixed zones:
      - `<ObjectName>_HardSurface_Parts` (contains hard-surface parts -> auto-routed to Hard-Surface engine)
      - `<ObjectName>_Organic_Parts` (contains organic parts -> auto-routed to Organic/QuadriFlow engine)
    - Within single-type (`HARD_SURFACE` or `ORGANIC`) or size-sorted separation:
      - `<ObjectName>_Large_Parts` (`>= 100K tris`)
      - `<ObjectName>_Medium_Parts` (`10K – 100K tris`)
      - `<ObjectName>_Small_Parts` (`< 10K tris`) *(plus `<ObjectName>_Spatial_Chunks` when spatial splitting was used)*
- **Step 3 — Proportional Batch Budget Allocator & Re-Merge (`batch.py` + `POLYGONE_OT_merge_parts`):**
  - **Critical Fix — Proportional Budget Allocation:** Update [`run_batch_optimize`](../poly_gone/pipeline/batch.py#L100-L143) with a `budget_allocation_mode` (`PER_OBJECT` vs `TOTAL_BUDGET` — defaulting to `TOTAL_BUDGET` when batching `<Name>_PolyGone_Parts`). In `TOTAL_BUDGET` mode, `cfg.target_tris` is distributed proportionally across parts (weighted by initial tri count / surface area, with a safe floor e.g. `max(12, ...)`), preventing a `50K` global budget across 40 separated parts from exploding to `500K+` tris.
  - Honor per-object `poly_gone_engine_override` (`HARD_SURFACE` / `ORGANIC`) automatically during batch runs, and store the collection pointer cleanly via `PointerProperty(type=bpy.types.Collection)` + `PolyGoneBatchResult` aggregated metrics.
  - **Merge Parts (`POLYGONE_OT_merge_parts`):** Recombines optimized parts using `bpy.data` / `BMesh` attribute & material-slot remapping. Note explicitly that independently remeshed `SPATIAL_CHUNKS` preserve boundary border geometry cleanly only when cut-seam border vertices are locked or joined as aligned seams without destructive welding across narrow bevels.
  - **Restore Original Pre-Split (`POLYGONE_OT_restore_backup`):** Cleanly restores the original mesh and offers deleting the generated `<Name>_PolyGone_Parts` collection tree.

---

### Workstream C — Coarse-to-Fine Speedup & Crash Prevention (`1.7M+` Tris)

**Goal:** Reduce `Audit` on 1.7M tris from blocking seconds to `<1s`, prevent occlusion culling hangs, keep peak RAM bounded, and use a **coarse-to-fine multi-stage funnel** ("large mesh -> smaller -> final topology") so Blender stays fast and crash-free.

#### 1. Vectorized NumPy Mesh Audit (`poly_gone/core/audit.py`)
Replace `bmesh.new()` + Python loops in `audit_mesh()` with Blender's C-speed `foreach_get()` + NumPy for read-only diagnostics (falling back cleanly to existing `BMesh` only when non-standard/unit-test mock inputs require it):
- **Mandatory Triangle Cache Refresh:** Always call `mesh.calc_loop_triangles()` before `mesh.loop_triangles.foreach_get("vertices", ...)` (without this, `loop_triangles` returns 0 entries on freshly modified/unrendered meshes; verified ~`0.53s` combined on 1.73M tris).
- **Separate Triangle Stats vs Polygon/Edge Topology Stats (Preserving Health/Mode Accuracy):**
  - Triangle count, bbox/diagonal, and degenerate tris: from `mesh.vertices` (`float32`/`float64`) + `loop_triangles`.
  - Polygon/N-gon/Quad stats (`quad_faces`, `ngon_faces`): from `mesh.polygons.foreach_get("loop_total", ...)` so quad meshes aren't misreported as pure tris.
  - **Edge, Pole & Dihedral Stats (`mesh.edges` + `mesh.polygons` normals — NOT `loop_triangles` diagonals):**
    - Extract edge endpoints (`mesh.edges.foreach_get("vertices", ...)`) and polygon edge/face adjacency (`mesh.polygons.foreach_get("normal", ...)`, corner loops) so `sharp_edges`, `coplanar_redundant_edges`, `boundary_edges`, `non_manifold_edges`, `e_poles`, `high_poles`, and `loose_verts` match existing `_classify_recommended_mode()` and `_compute_health_score()` semantics without counting internal quad diagonals as coplanar bloat.
- **Zero-`scipy` Connected Islands:** Compute `island_count` using pure-NumPy / typed array Union-Find (iterative parent flattening, zero `scipy` import since Blender bundles NumPy without `scipy`).
- **Expected impact:** `<1.5s` total on 1.7M tris with minimal temporary Python allocations.

#### 2. Budgeted Island-Aware Occlusion Culling (`poly_gone/core/occlusion.py`)
Fix the `max_sampled_faces=None` bottleneck (`occlusion.py:54-59`) and redundant raycasting:
- **Fast Pre-Filter (BBox Containment):** First compute per-island world/local bounding boxes. Any small island whose bounding box does not strictly fall inside a larger island's bounding box cannot be fully enclosed; only test candidate interior islands + face subsets.
- **Adaptive Ray Budget by Mesh Size:**
  - `<= 50K` tris: current full/high-precision sampling.
  - `50K – 250K` tris: cap `max_sampled_faces` per island (e.g., `<= 256` evenly spaced representative faces per island + fast `14–26` directional rays first, escalating to `70` only on borderline faces).
  - `> 250K` tris: **skip per-face BVH culling prior to coarse decimation** OR run coarse-mesh occlusion culling *after* the first coarse QEM reduction stage (where 1.7M tris has already become ~250K tris -> 7x fewer BVH triangles and far fewer candidate faces!).
- Always destroy `BVHTree` immediately after culling so its memory is freed before remeshing.

#### 3. Progressive Coarse-to-Fine Funnel ("Large -> Smaller -> Final")
Instead of copying 1.7M tris into multiple `BMesh` instances and running hard-surface edge/hole analysis at 1.7M density:

1. **Direct NumPy Extraction + Crease Split & Material Indexing (`> 200K` tris):**
   - Call `mesh.calc_loop_triangles()`, then read vertex coords, triangulated indices, and `material_index` per polygon/loop-tri directly via `foreach_get` (skipping full `BMesh` construction at 1.7M scale).
   - **Critical Fix — Preserve Sharp Creases & Materials Before Coarse QEM:**
     - `fast_simplification.simplify(..., preserve_border=True)` only locks border edges (unlike [`simplify.py#L156-L160`](../poly_gone/core/simplify.py#L156-L160), which calls `bmesh.ops.split_edges` on creases first) and drops `material_index`/UVs.
     - In Stage 1 (NumPy), detect sharp dihedral edges (`>= crease_angle_rad`), seam edges, and material boundaries (`mesh.edges` + `mesh.polygons`), duplicate vertices cleanly across those crease chains in NumPy so `preserve_border=True` protects primary 90° bevels/creases during coarse QEM, and store a compact coarse proxy (`<= 250K` tris) with original `material_index` for fast `mathutils.kdtree.KDTree` material re-projection instead of building a 1.7M `BVHTree.FromBMesh` inside [`transfer_material_indices`](../poly_gone/core/_mesh_utils.py#L147-L160).
2. **Coarse-to-Fine Multi-Pass Funnel (Engine-Specific, Structure-Safe):**
   - Triggered automatically when `initial_tris > max(200_000, target_tris * 4)` — **and always when `initial_tris > 200_000` in `ORGANIC` mode** so high `target_tris` never feeds 390K+ tris into `QuadriFlow`:
   - **Hard-Surface Funnel (Time-Sliced C++ `DECIMATE`):** Empirical Blender `5.3.1` tests on a `1,228,800`-tri beveled mesh showed `fast_simplification(agg=2.0..5.0)` took `12.3s–14.5s` and stalled at `575K–581K` tris, whereas **Blender's C++ `DECIMATE(COLLAPSE, delimit={'SHARP','SEAM','MATERIAL'})`** ran in **`4.38s`** to exact `50,000` tris with `0` degen faces while preserving UVs/materials/holes/bevels natively. Run coarse passes across discrete `TIMER` ticks (`1.7M -> ~500K -> ~180K`, ~1.5s/tick with HUD updates & `ESC` abort checks).
   - **Organic Smooth Funnel (Subprocess QEM):** For `ORGANIC` meshes `> 200K`, run Pass 1 (`-> ~500K`, `agg=2.0`) and Pass 2 (`-> ~180K`, `agg=4.0`) inside the isolated worker subprocess (`fast_simplification`), re-projecting materials/UVs via `KDTree`.
   - **Pass 3 (Feature-Aware Fine Stage inside `BMesh`):** Only once density is `<= ~180K` (or `<= target_tris * 3`), run non-destructive repair, island-only occlusion cull (skipped if `poly_gone_has_open_cut=True`), fixed `classify_bmesh()`, and structure-preserving fine remeshing (Workstream E).
3. **Deviation Measurement, Overlay Cap & Peak RAM Guardrails:**
   - Look closely at [`runner.py#L477`](../poly_gone/pipeline/runner.py#L477) (`pre_remesh_bm = bm.copy()`), [`budget.py`](../poly_gone/core/budget.py), `remesh_organic.py`, and [`simplify.py#L153`](../poly_gone/core/simplify.py#L153) (`work_bm = bm.copy()`):
     - Free `pre_remesh_bm`, `ref_bm`, and `work_bm` deterministically in `try ... finally` blocks immediately after each pass.
     - For `> 500K` meshes, compute Hausdorff deviation (`compute_deviation_metrics`) against the coarse Stage 1 proxy (~250K–500K) rather than `pre_remesh_bm` at post-Stage-2 `150K` (which would under-report drift) and without ever holding two 1.7M BMeshes in RAM.
     - **Cap `OverlayManager.build_overlay_data()` ([`overlay.py#L168-L221`](../poly_gone/ui/overlay.py#L168-L221)):** If `backup_obj.data` exceeds `250K` tris, compute overlay heatmap distances against the Stage 1 proxy or a capped spatial subsample rather than loading the full 1.7M `backup_obj.data` into `BMesh` + `BVHTree` + Python vertex loops right after optimization finishes!
   - **Safe `QuadriFlow` Guard:** Enforce the coarse QEM pre-pass (`<= 180K` tris) unconditionally whenever `initial_tris > 200_000` in `ORGANIC` / mixed-organic routing, preventing native C++ OOM crashes inside `QuadriFlow`.

---

### Workstream D — UI & Information Architecture Redesign (`poly_gone/ui/panels.py`)

**Goal:** Replace the dense stacked 6-box monolithic `POLYGONE_PT_main` panel with a clean, scannable, Blender-native parent + collapsible sub-panel hierarchy with proper alignment and actionable feedback.

#### 1. Panel Hierarchy (`bl_category = "Poly Gone"`)
Split the single `POLYGONE_PT_main` (`panels.py:11-212`) into clean parent + collapsible sub-panels (`bl_parent_id = "POLYGONE_PT_main"`):

1. **`POLYGONE_PT_main` (Always visible — Overview & Primary Actions):**
   - **Active Mesh Status Card:**
     - Clean header with object name + engine/mode badge (`Hard-Surface` / `Organic` / `Hybrid Auto`).
     - **2-Column Aligned Key/Value Readout** (`split(factor=0.45)` or `grid_flow`):
       - `Triangles:` `1,724,800` (right-aligned) + status icon (`ERROR` / `INFO` if `> 500K`)
       - `Topology:` `N-Gons: X | Non-Manifold: Y`
       - `Last Result:` `1.72M -> 18.4K (-98.9%) | Dev: 0.12%`
     - **Contextual `>500K` Warning Banner** (`box.alert = True`, auto-shown when active mesh `> large_mesh_threshold_tris`):
       - *"Heavy mesh (1.72M tris). Separating into sub-collections or using Coarse-to-Fine is recommended."*
       - Quick inline button: `[Separate Mesh into Parts]` right inside the banner.
     - **Live Progress Card** (shown only while modal job is running): stage text, `%`, and `[Cancel (ESC)]` hint.
   - **Target & Preset Strip:** Preset selector + compact `Target Tris` / `Mode` (`Budget` vs `Ratio %` slider) + `Engine` (`Auto`, `Hard-Surface`, `Organic`).
   - **Primary CTA Row (1.4x tall):**
     - `[Audit Mesh]` (secondary) + `[Optimize Mesh]` (`depress`/primary accent `scale_y = 1.4`).
2. **`POLYGONE_PT_diagnostics` (`DEFAULT_CLOSED` until audited):**
   - Clean 2-column grid for Island count, Hard/Organic ratio bar, Non-Manifold edges, Open boundaries, Degenerate faces, Hausdorff Max & Mean %, Quad ratio %, and Backend used.
3. **`POLYGONE_PT_separator` (Dedicated Large-Mesh Separation Tools, static `DEFAULT_CLOSED`):**
   - Note: Blender evaluates `bl_options = {"DEFAULT_CLOSED"}` statically at registration time (cannot vary per active mesh); rely on `POLYGONE_PT_main`'s inline `>500K` alert banner button `[Separate Mesh into Parts]` for immediate discoverability.
   - **Surface Profile Toggle:** `Auto-Detect` | `Hard-Surface` | `Organic` (controls split strategy, `HardSurface_Parts` / `Organic_Parts` sub-collection routing, and per-part engine override).
   - Threshold setting (`500,000` tris), Separation Mode (`Auto`, `Loose Parts`, `Hard-Surface vs Organic Zone`, `By Material`, `Spatial Chunks`), Max Chunk Tris (`250,000`), and Accuracy Disclaimer note.
   - `[Separate into Sub-Collections]` + `[Merge Optimized Parts]`.
4. **`POLYGONE_PT_advanced` (`DEFAULT_CLOSED`):**
   - Clean grouped checkboxes (`Pipeline`: Repair, Cull Internals, Coarse-to-Fine, Lock Features, Symmetry X/Y/Z, Keep Backup) + Crease Angle & Aggressiveness sliders + Guide Crease marking + Presets Import/Export.
5. **`POLYGONE_PT_overlay` (`DEFAULT_CLOSED`):**
   - Toggle Viewport Heatmap (`Shaded` / `Overlay`), Refresh Heatmap, and visual Color Legend explaining Green (`Low Error / Sharp`), Yellow (`Moderate Deviation`), Red (`High Deviation / Non-Manifold`).
6. **`POLYGONE_PT_batch` (`DEFAULT_CLOSED`):**
   - Target Scope (`Selected` / `Collection` — `PointerProperty(type=bpy.types.Collection)` pre-linked to `<Obj>_PolyGone_Parts`), Budget Mode (`Total Proportional` vs `Per-Object`), `[Batch Optimize]` + `[Batch Restore]`, plus `PolyGoneBatchResult` summary (processed count, total before -> after tris, failures).

#### 2. Layout Best Practices & Schema Updates
- Replace packed 3-metric pipe rows (`panels.py:66-70`) with clean 2-column `row.split(factor=0.55)` key/value alignment. Keep `use_property_split = False` on boolean checkbox groups so labels never truncate at standard ~300px N-Panel width (use `use_property_split = True` selectively on compact numeric sliders only).
- Add all new properties explicitly to `poly_gone/ui/properties.py` (`PolyGoneSettings` & `PolyGoneBatchResult`) and `poly_gone/pipeline/presets.py`: `large_mesh_threshold_tris`, `coarse_to_fine_enabled`, `budget_input_mode` (`TRIS` / `RATIO`), `target_ratio`, `separation_surface_type`, `separation_mode`, `max_chunk_tris`, `batch_budget_mode`, plus `batch_collection` pointer.
- Group destructive/rollback actions (`Restore Original`) distinctly from forward actions (`Create Snapshot`), and only show rollback when a `_PolyGone_Backups` entry actually exists for the active object.

---

### Workstream E — Mesh Structure Preservation & Error-Bounded Optimization

**Goal:** Guarantee that optimizing Hard-Surface, Organic, or Mixed assemblies preserves silhouettes, sharp bevels, holes, thin walls, material boundaries, and sub-parts instead of fusing/ripping/melting them.

#### Empirical Benchmarks Behind These Changes (Blender `4.5.6 LTS` & `5.3.1`)
- **Multi-Part Beveled CAD (`19,628` tris, `7` islands, `mats={0,1}` -> `10K`):**
  - *Current Default Pipeline:* `4,710` tris, `bnd=394` holes, `isl=1`, `mats={0}`, **`max_err=8.737%`**.
  - *Candidate Safe Pipeline (`no auto-boolean`, `island-only cull`, `DECIMATE delimit={'SHARP','SEAM','MATERIAL'}`):* `0.98s`, exact `10,000` tris, **`bnd=0`**, **`isl=7`**, **`mats={0,1}`**, `0` degen/flipped, **`max_err=0.0162%` (`540x` cleaner)**.
- **Curved + Creased Shell (`260,096` tris -> `10K`):**
  - `fast_simplification(agg=7.0)` raw: `max_err=0.3692%`, `11` degen.
  - Blender `DECIMATE(SHARP|SEAM)`: `1.08s`, exact `10,000` tris, `0` degen/flipped, **`max_err=0.0001%`**.

#### 5 Mandatory Structure-Preserving Fixes
1. **Non-Destructive Default Repair (`poly_gone/core/repair.py`):**
   - Run `_try_manifold_union_or_clean()` (`Manifold.batch_boolean`) **only** when `force_watertight=True` (never automatically on multi-island CAD/assembly meshes when `force_watertight=False`).
   - Tighten `purge_debris_islands()` to microscopic unlinked shards only (`tri_est <= 4` AND `area_ratio <= 1e-4`), or disable by default so bolts, pins, rivets, and fasteners (`>= 12` tris) are preserved.
2. **Boundary-Safe Occlusion Culling (`poly_gone/core/occlusion.py`):**
   - Default `cull_interior_faces=False` so touching overlaps or narrow CAD seams are never punctured with open holes.
   - Rely on BBox-filtered `cull_hidden_islands=True` (`island_visible_threshold <= 0.005`), and forbid deleting any individual face that would introduce a new open boundary edge on a previously closed manifold region.
3. **Primary `DECIMATE(COLLAPSE, delimit={'SHARP','SEAM','MATERIAL'})` + Clean Post-Dissolve (`simplify.py`, `remesh_hardsurface.py`):**
   - Promote Blender's C++ `DECIMATE(COLLAPSE, delimit={'SHARP','SEAM','MATERIAL'})` to **primary simplifier** for Hard-Surface meshes (`0` degenerate faces, full UV/material/crease/hole retention, exact budget convergence without edge splitting or global `remove_doubles`).
   - Restrict global `remove_doubles` strictly to explicit split-crease vertex pairs when `fast_simplification` is used on smooth/organic pre-passes (`never` across thin close walls).
   - **Under-Budget Short-Circuit:** Skip decimation/remeshing when `initial_tris <= target_tris` (unless repair/QuadriFlow is explicitly requested).
   - Move optional `_dissolve_coplanar_interior_edges()` (`<= 1.5°` strictly) *after* simplification (never before QEM on non-planar/holed meshes), and tighten `join_triangles` `angle_face_threshold` from `20°`/`40°` to `<= 5°` so curved bevels are never warped into non-planar quads.
4. **Tiered Feature Lock & Error-Bounded Budget (`budget.py`, `properties.py`):**
   - Update defaults in `PolyGoneSettings`: `aggressiveness = 3.0` (down from `7.0`), `strict_budget = False`, `max_deviation_pct = 1.5%` structural guardrail, and a **Ratio % / Auto-Scaled Target** option (avoiding crushing a 1.7M mesh down to `target_tris=10,000` by default).
   - In `enforce_triangle_budget()`, **never disable boundary, circular-hole, or `MATERIAL`/`SEAM` locks** (`features_relaxed` may only relax *minor interior creases `< 35°`* first, and aborts/rolls back to best error-bounded pass if Hausdorff max error exceeds `max_deviation_pct` instead of destroying the silhouette).
   - Upgrade `compute_deviation_metrics()` to sample **face centers + vertices** (`10K+` samples / Stage 1 proxy on huge meshes) so collapsed vent bridges are detected.
5. **Classifier Routing & `QuadriFlow` Structure Guards (`classify.py`, `runner.py`, `remesh_organic.py`):**
   - Fix [`runner.py#L503-L513`](../poly_gone/pipeline/runner.py#L503-L513): when all islands classify as `HARD_SURFACE` (`not has_org_islands`), route to `HARD_SURFACE` unconditionally rather than falling into `else: ORGANIC` when `hard_surface_ratio < 0.5`.
   - Weight `classify_bmesh()` ratios by **face area** (so tiny smooth bevel strips don't override large planar CAD panels as `ORGANIC`).
   - In `remesh_organic.py`: forbid silent `VOXEL` remesh when `force_watertight=False`, abort `QuadriFlow` if open boundaries get capped (`bnd_after < bnd_before * 0.8`) or `max_error_pct` exceeds tolerance (e.g., `2.5%` on slender tips/horns), falling back safely to delimited `DECIMATE` + `join_triangles(angle<=5°)`.

---

## 4. Phased Implementation Plan (Proposed Epic 5 Breakdown)

| Task | Scope | Key Files | Dependencies |
| :--- | :--- | :--- | :--- |
| **5.1: Fast Vectorized Audit & Coarse-to-Fine Core** | `calc_loop_triangles()` + NumPy audit (zero `scipy`, polygon/edge pole/dihedral parity); time-sliced `DECIMATE` / subprocess `fast_simplification` coarse funnel (`>200K` for `ORGANIC`); budgeted bbox occlusion; `OverlayManager` 250K cap + RAM cleanup. | `core/audit.py`, `core/occlusion.py`, `core/simplify.py`, `pipeline/runner.py`, `ui/overlay.py` | None (foundational) |
| **5.2: Mesh Separator, Surface-Type Profiles & Sub-Collections** | `core/separate.py` (`AUTO`, `BY_LOOSE_PARTS`, `BY_SURFACE_ZONE` Hard-Surface vs Organic, `BY_MATERIAL`, `SPATIAL_CHUNKS`); modifier/non-uniform-scale normalization; `poly_gone_has_open_cut` & `poly_gone_off_origin_part` symmetry/repair/cull guards; `<Name>_PolyGone_Parts` sub-collections; proportional batch budget + `poly_gone_engine_override` in `batch.py`; `POLYGONE_OT_separate_mesh`, `POLYGONE_OT_merge_parts`. | `core/separate.py` *(new)*, `core/classify.py`, `core/repair.py`, `pipeline/batch.py`, `ui/operators.py`, `ui/properties.py` | Independent / integrates with `classify.py`, `repair.py` & `batch.py` |
| **5.3: Modal Progress Engine, Cancel & Viewport HUD** | Subprocess worker (`Path(sys.prefix)/"bin"/"python.exe"`) + time-sliced `TIMER` fallback (avoiding `fast_simplification` GIL/global state hazards); `POST_PIXEL` HUD (`"UNIFORM_COLOR"` + 2-arg `blf.size` scaled by `ui_scale`); `ESC` cleanup + `load_pre`/`unregister` teardown; `POLYGONE_OT_large_mesh_prompt` decoupled from synchronous `execute()`. | `ui/progress.py` *(new)*, `ui/overlay.py`, `ui/operators.py` | 5.1 & 5.2 |
| **5.4: N-Panel UI Redesign & Diagnostics Clarity** | Refactor `POLYGONE_PT_main` into compact overview + collapsible `bl_parent_id` sub-panels (static `DEFAULT_CLOSED`), `>500K` alert banner, 2-col `split` metric alignment, heatmap legend, new settings/preset fields (`max_deviation_pct`, ratio budget, safe defaults). | `ui/panels.py`, `ui/properties.py`, `ui/__init__.py`, `pipeline/presets.py` | 5.2, 5.3 & 5.6 |
| **5.5: 1.7M-Poly Stress Benchmark & Regression Suite** | Headless Blender benchmark + tests covering 1.7M synthetic hard-surface mesh (time, peak memory, no crash, budget met), structural error assertions (`<=0.5%` beveled CAD, `0` wiped materials/holes), organic `>200K` pre-pass, >500K prompt & separation sub-collections, proportional batch budget, `SPATIAL_CHUNKS` open-cut guards, `ESC` cancel/cleanup, and UI panel registration order. | `poly_gone/tests/` *(new unit + stress tests)* | 5.1–5.4 & 5.6 |
| **5.6: Structure Preservation Fixes (Safe Repair/Cull, Primary DECIMATE, Tiered Budget & Classifier)** | Disable auto-boolean unless `force_watertight=True` & tighten `purge_debris_islands`; default `cull_interior_faces=False` (island-only cull + no closed-shell hole rips); primary `DECIMATE(SHARP\|SEAM\|MATERIAL)` + post-dissolve + `join_triangles<=5°`; tiered `budget.py` never unlocking borders/holes + `max_deviation_pct` guardrail + face-center sampling; area-weighted `classify.py` + `QuadriFlow` open-shell/tip-shrink guards. | `core/repair.py`, `core/occlusion.py`, `core/simplify.py`, `core/remesh_hardsurface.py`, `core/budget.py`, `core/classify.py`, `core/remesh_organic.py`, `pipeline/runner.py`, `ui/properties.py` | None (parallel with 5.1) |

---

## 5. Verification & Acceptance Criteria

Before building the next release `.zip`, all items below must pass in both headless tests (`scripts/run_tests.ps1`) and interactive Blender GUI testing (Blender 4.5.6 LTS & 5.3.1):

1. **Structure Preservation (Non-Negotiable Quality Gate):**
   - Multi-part beveled CAD assemblies (`>= 2` islands, multiple materials, bolts/pins): `0` stripped materials, `0` unintended boolean merges, `0` ripped open boundary holes, `<= 0.5%` max Hausdorff error (`target ~50%` or budget permitting).
   - Beveled Sub-D hard-surface shells (`hard_surface_ratio < 0.5`, 100% hard-surface islands): never misrouted to `QuadriFlow` / `VOXEL`.
   - Open-ended CAD shells & slender organic sculpt tips: `QuadriFlow` rejects/falls back cleanly instead of capping open ends or exceeding `max_deviation_pct`.
2. **Responsiveness:** Running `Audit` or `Optimize` on a **1.7M-triangle** hard-surface mesh never triggers Windows "Not Responding"; subprocess worker / time-sliced stages keep Viewport HUD & status bar smooth, `ESC` restores clean state without orphan meshes/collections, and `F9`/CLI synchronous `execute()` stays intact.
3. **Speed Targets (Reference Benchmark on 1.7M-tri mesh):**
   - `Audit`: `<= 1.5s` (`calc_loop_triangles()` + NumPy `foreach_get` parity with BMesh metrics).
   - `Optimize` (Single Mesh Coarse-to-Fine mode to 50K tris): completes cleanly with zero crash, preserves primary sharp creases, holes & materials, caps post-optimize `OverlayManager` memory, and frees all intermediate `BMesh` buffers.
4. **>500K Prompt, Separator & Batch Budget:**
   - Triggering Optimize on any mesh `> 500,000` tris pops `POLYGONE_OT_large_mesh_prompt` clearly stating the auto-separation accuracy caveat and offering **Hard-Surface / Organic / Auto-Detect** surface selection.
   - Auto-Separate produces `<Object>_PolyGone_Parts` with `HardSurface_Parts` / `Organic_Parts` (when mixed/zone-split) and `Large_Parts` / `Medium_Parts` / `Small_Parts` (or `Spatial_Chunks` for hard-surface monoliths only), avoids splitting monolithic organic sculpts into broken `QuadriFlow` chunks, honors `poly_gone_has_open_cut` & `poly_gone_engine_override`, enforces **Proportional Total Budget** across batch parts, and preserves `_PolyGone_Backups` for 1-click rollback.
5. **UI Registration & Regression Suite:**
   - All existing Epic 1–4 tests (`31/31`) continue passing alongside new Epic 5 tests in CI (`.github/workflows/ci.yml`, `poly_gone/blender_manifest.toml` intact).
   - N-Panel renders cleanly at default width (`~300px`) with zero clipped labels or registration errors.

# Epic 6 (Option B): Clean Quad Topology, Bundled `QuadLoom` Solver, `Rearrange Topo` & Easy-Mode UI

**Status:** Cold-Audited Architecture & Implementation Plan *(v2 — verified against Blender `4.5.6 LTS`, Blender `5.3.1`, `quadloom_native-0.5.0-cp311-abi3-win_amd64.whl`, and `QRemeshify-1.1.0-windows.zip` in `%TEMP%`; zero repo code or wheels modified yet)*  
**Baseline:** Branch `feat/epic-5-structure-speed-ux` (`36/36` passing on Blender `4.5.6 LTS` & `5.3.1`, `dist/poly_gone-0.1.0.zip`)  
**Target Platform:** Blender `4.2 LTS+` through `5.3+` (`windows-x64`, `SPDX:GPL-3.0-or-later`)

---

## 1. Problem Statement & Empirical Baseline (Live Blender `5.3.1` Proof)

Epic 5 solved UI freezing (`modal` HUD + worker subprocess), `>500K` mesh separation, and destructive `repair`/`occlusion` bugs. However, **user testing proved triangle collapse (`DECIMATE(COLLAPSE)` / QEM) still produces poor topology for asset rework**:

| Test Mesh & Method | Time | Faces | Quads (`Q%`) | Edge Flow (`val4%`) | Poles (`3 / 5 / 6+`) | Slivers (`>4:1`) | Max Err % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Beveled Holed Plate — Input** | — | 5,760 | `0.0%` | `2.5%` | `0 / 384 / 2424` | 2,612 | `0.00%` |
| **Beveled Holed Plate — Current `DECIMATE Collapse`** | `0.01s` | 576 | **`0.0%`** | **`25.7%`** | `17 / 53 / 144` | **170** | `0.00%` |
| Beveled Holed Plate — Planar Dissolve `1°` | `0.03s` | 112 | `53.6%` | `23.3%` | `60 / 20 / 12` | 62 | `0.00%` |
| Beveled Holed Plate — `QuadriFlow(preserve_sharp=True, 1200)` | `0.59s` | 1,134 | **`100.0%`** | **`98.2%`** | `10 / 10 / 0` | **0** | `1.29%` |
| **Beveled Holed Plate (`1,744` tris) — `quadloom_native 0.5.0` (`target=600`)** | — | 606 | **`100.0%`** | **`93.4%`** | `6+`: `8` | `11` | — |
| **Beveled Holed Plate (`1,744` tris) — `quadloom_native 0.5.0` (`target=1,200`)** | — | 1,185 | **`100.0%`** | **`96.6%`** | `6+`: `8` | **0** | — |
| **Organic Sculpt — Current `DECIMATE Collapse`** | `0.01s` | 818 | **`0.0%`** | **`2.2%`** | `0 / 103 / 299` | 20 | `0.16%` |
| Organic Sculpt — `QuadriFlow direct (400)` | `0.08s` | 386 | **`100.0%`** | **`97.9%`** | `8 / 0 / 0` | **0** | `0.80%` |
| **Post-Optimize `Rearrange Topo` (Organic `QF + Shrinkwrap`)** | `0.09s` | 401 | **`100.0%`** | **`98.0%`** | `6+`: **0** | **0** | **`0.54%`** |
| **Post-Optimize `Rearrange Topo` (HS Plate `QF Sharp + Shrinkwrap`)** | `0.20s` | 585 | **`100.0%`** | **`96.9%`** | `6+`: **0** | **0** | **`1.38%`** |

### Core Goals of Epic 6 (Option B)
1. **True reworkable quad edge flow** (high `Q%`, high `val4%` on interior vertices, low slivers, crisp creases & open borders) instead of `DECIMATE` triangle soup when using **`Clean Quads`**.
2. **Bundled zero-setup feature-aligned hard-surface solver (`quadloom_native==0.5.0`)**, already verified importing, building, and installing cleanly in **both Blender `4.5.6 LTS` (`cp311`) and `5.3.1` (`cp313`)**.
3. **One-click `Rearrange Topo` rescue pass** with normal-aware, distance-limited surface projection and honest open-cut/backup safety.
4. **Real UV & material transfer** using barycentric corner mapping (`quadloom_native.transfer_map` + BVH barycentric fallback for `QuadriFlow`).
5. **Easy-Mode Default UI** (4 plain-English controls visible) with technical controls tucked cleanly inside **`Advanced / Expert Settings`**.

---

## 2. Verified Solver Selection, API Contract & Licensing

All facts below were verified by live inspection in `%TEMP%\audit_ep6` against **Blender `4.5.6 LTS`** (`cp311`) and **Blender `5.3.1`** (`cp313`):

| Candidate | Verified Artifact & Size | License | Verified Status |
| :--- | :--- | :--- | :--- |
| **`CloudyTabzy/QuadLoom` `v0.5.0`** (`2026-11-29`) | `quadloom_native-0.5.0-cp311-abi3-win_amd64.whl` (`1,812,463` B) | **GPL-3.0-or-later** | **VERIFIED GO.** Single `cp311-abi3` wheel imports, runs, passes `blender --command extension build`, and installs cleanly on **both `4.5.6 LTS` (`cp311`) and `5.3.1` (`cp313`)**. Pure safe Rust (`#![forbid(unsafe_code)]`). Simple 32-seg open tube (`target=200`) returned `208` quads, `bnd=52`, `nm=0` (no capping). |
| **`ksami/QRemeshify` `1.1.0`** (`2024-10-08`) | `QRemeshify-1.1.0-windows.zip` (`1,706,416` B) | GitHub API: `GPL-3.0`; manifest: `SPDX:GPL-3.0-or-later` | **DLL/FFI only — NO `.exe` CLI.** Ships `QRemeshify/lib/lib_quadwild.dll` (`1.88 MB`) + `lib_quadpatches.dll` (`2.00 MB`) + `lib/config/*` called via `ctypes.cdll.LoadLibrary` (`remeshAndField2`, `trace2`, `quadPatches`). **Cannot** be called by `_try_quadwild_backend()`. Only keep as a future optional `ctypes` worker if ever needed. |
| **`cgg-bern/quadwild-bimdf`** | `404` on `/releases/latest` | GPL-3.0 | Source-only (no prebuilt Windows release). Existing external `quadwild_executable` CLI hook in [`solver_backends.py`](../poly_gone/pipeline/solver_backends.py#L118-L174) remains strictly for user-supplied standalone CLIs. |
| **`QuadriFlow`** (native Blender) | Built-in (`0` B) | MIT/BSD (in Blender) | Zero-download fallback (`97–98% val4` on smooth organic & moderate-density closed meshes; guarded against open-shell capping & blowups). |
| **`Instant Meshes` / `pymeshlab` / `pyquadriflow`** | CLI / C++ | BSD / GPL / MIT | Inferior CAD crease patches (`Instant Meshes`), no guaranteed `cp313` win_amd64 wheel (`pymeshlab`), or requires MSVC build (`pyquadriflow`). **Rejected.** |

*(Benchmark citation accuracy note: QuadLoom's published 70-mesh report compares **`QuadLoom 0.5.0`** against **`QRemeshify 1.5.0`** — not `ksami/QRemeshify 1.1.0` — at QuadLoom's default Density where QuadLoom uses ~`1.3x` QRemeshify's quad count with Auto-Detect symmetry ON: `70/70` vs `60/70` completed, median Jacobian `0.961` vs `0.922`, `2.9s` vs `13.0s`, with `1/70` >`1%` Hausdorff. At coarse `target_quads=1,000`, QuadLoom reports `42/70` within `max(4 quads, 5%)` and median mean scaled Jacobian `0.747`.)*

### 2.1 Verified `quadloom_native` `0.5.0` API Contract & Gotchas
- **Pinned API Version:** `QUADLOOM_API_VERSION = 13` (`build_info()` returns `{'version': '0.5.0', 'api': 13, 'fault_injection': False, 'profile': 'release'}`). Validate inside worker so stale loaded `.pyd` versions fail cleanly with a Blender restart message.
- **Exports:** `Cache`, `CancelledError`, `Control`, `InternalError`, `InvalidInputError`, `QuadLoomError`, `advise`, `build_info`, `run`, `transfer_map`, `version`.
- **`params` section name:** Key is **`"quad"`**, NOT `"quads"` (valid sections: `repair`, `features`, `remesh`, `field`, `frame`, `trace`, `quad`, `symmetry`).
- **Raw `bytes` Output Buffers (Critical!):** `result["quads"]["positions" | "face_offsets" | "face_indices" | "patch_of_face" | "feature_edges"]` are **raw `bytes`**, NOT `array.array` or `np.ndarray`. Passing raw `bytes` directly to `transfer_map()` throws `InvalidInputError: BufferError` — always wrap via `np.frombuffer(..., dtype=np.float32/np.uint32)` or `array('f')`/`array('I')`.
- **Non-Manifold `target_quads=0` Explosion (Critical!):** Passing a 3-tri T-junction with default `target_quads=0` exploded to **`8,835` quads** (`bnd=608`). Always enforce explicit `target_quads > 0`, pre-filter degenerate/isolated shards, and enforce a **maximum output face cap** (e.g., `<= max(target_quads * 3, 50_000)` on small inputs) in the quality gate!
- **No Built-In UV/Material Return:** `quadloom_native.run(...)` does **not** return UVs or material indices. Corner-domain UV maps & materials **must** be copied using `quadloom_native.transfer_map(source_positions, source_indices, positions, face_offsets, face_indices, control, *, corner_keys=None, face_keys=None)` -> `vertex_triangles`, `vertex_weights`, `corner_triangles`, `corner_weights`, `face_triangles`.
- **Published Limits:** Target count is approximate on patch-heavy meshes (e.g. 2-material beveled box asked `200` returned `310` quads with `29/104` `fan_patches`); `38/70` benchmark models may contain a straight (`180°`) or slightly folded corner quad; shape keys and crease/bevel weights are not transferred; custom normals are recomputed.

### 2.2 Mandatory GPL-3.0-or-Later & Packaging Fixes (`poly_gone/`)
- **`scripts/run_tests.ps1:43` copies ONLY `poly_gone\*` into the `.zip` staging dir.** Therefore:
  - Place full GPL-3.0 **`poly_gone/LICENSE`** (exact text) and **`poly_gone/THIRD_PARTY_NOTICES.md`** (citing `CloudyTabzy/QuadLoom` `v0.5.0` release URL, `GPL-3.0-or-later`, exact wheel SHA-256, and bundled `sboms/quadloom-py.cyclonedx.json` inside `.whl` since `.whl` `dist-info/` ships no `LICENSE`!) **inside `poly_gone/`**.
  - Update [`poly_gone/blender_manifest.toml`](../poly_gone/blender_manifest.toml#L25-L33):
    - Add `./wheels/quadloom_native-0.5.0-cp311-abi3-win_amd64.whl` to `wheels`.
    - Update `[permissions] files` to cover bundled worker IPC, optional external QuadWild CLI, and preset import/export.
  - Update `scripts/fetch_wheels.ps1` to download `quadloom_native-0.5.0-cp311-abi3-win_amd64.whl` from GitHub Releases with **SHA-256 verification**.
  - Update `scripts/run_tests.ps1:67` (`$VerifyExpr`) to verify `quadloom_native` import & `api == 13` **in a subprocess** (never inside the parent Blender process).

---

## 3. Architecture: Isolation, Attribute Transfer, Quality Gate & `Rearrange Topo`

### 3.1 Windows DLL-Lock-Free Subprocess Worker (`ui/progress.py` + `pipeline/feature_quad_backend.py`)
- **Critical Fix — NEVER Import `quadloom_native` in Parent Blender Process:**
  - Unlike [`ui/progress.py`](../poly_gone/ui/progress.py#L272-L284)'s `_build_worker_env()` calling `import_optional("fast_simplification")` (which loads the `.pyd` into Blender's main process and locks it on Windows until restart!), locate `quadloom_native` **strictly without importing it** via `importlib.util.find_spec("quadloom_native")` or scanning `sys.path` for `quadloom_native/__init__.py`.
  - Launch the worker via `find_bundled_python()` ([`ui/progress.py`](../poly_gone/ui/progress.py#L240)) with **`-I` (isolated mode)** + `CREATE_NO_WINDOW` on Windows, passing temp `.npz` buffers & `PYTHONPATH` entry for the wheel dir.
- **Generalized Worker Registry & Timeout Watchdog (`ui/progress.py`):**
  - Generalize `_ACTIVE_JOBS` (`ui/progress.py:192`) from `SubprocessQEMJob`-only to a lightweight worker protocol (`poll() -> "running" | "done" | "error"`, `cancel()`, `cleanup()`, `deadline: float`).
  - Enforce wall-clock timeout termination inside `poll()` and `modal()` so a stalled solver is killed cleanly and falls back instead of hanging indefinitely.
- **Pre-Reduction Guard:**
  - If `initial_tris > 120_000`, note that raw `DECIMATE(COLLAPSE)` introduces sliver/non-manifold triangles that degrade `QuadLoom`'s feature tracing (`fan_patches`). Therefore run a **conservative stepped `DECIMATE(delimit={'SHARP','SEAM','MATERIAL'})` funnel** only above `120K` (preferring the `>500K` Mesh Separator first so individual parts enter `QuadLoom` cleanly without destructive pre-decimation!).
  - Filter `NaN` and Blender `FLT_MAX`-clamped `Inf` (`abs(pts) >= 1e30`) before launching the worker.

### 3.2 Real Corner-Domain UV & Material Transfer (`poly_gone/core/attr_transfer.py`)
Replaces hand-waved KDTree-only copying (which destroys UV seams!):
- **When using `QuadLoom`:** Invoke `quadloom_native.transfer_map(...)` inside the worker (wrapping `bytes` -> `np.frombuffer`!), returning `corner_triangles`/`corner_weights` + `face_triangles`, and interpolate every source UV layer (`loop`-domain, preserving seam splits cleanly — up to Blender's 8-UV cap) + `material_index` + smooth shading onto the remeshed `BMesh`/`Mesh`.
- **When using `QuadriFlow` / fallback backends:** Perform **barycentric closest-triangle projection** (`BVHTree.find_nearest` -> triangle barycentric `(u, v, w)` -> interpolate loop UVs within matching material/island, capped via `<= 250K` proxy on large meshes) + `transfer_material_indices()`.

### 3.3 Objective Topology Metrics & Quality Gate (`poly_gone/core/topology_metrics.py`)
```text
TopologyMetrics:
  face_count: int
  quad_count / tri_count / ngon_count: int
  quad_ratio: float             # quads / total faces
  interior_vert_count: int
  val4_ratio: float | None      # None (N/A) when interior_vert_count == 0 (e.g., 6-quad cubes/bolts!)
  pole_3 / pole_5 / pole_6p: int
  pole_6p_ratio: float          # pole_6p / max(1, interior_vert_count)
  sliver_ratio: float           # faces with max_edge / min_edge > 4.0
  folded_quad_count: int        # quads with corner angle >= 175° or flipped corner cross
  boundary_edges: int
  non_manifold_edges: int
  max_error_pct: float
  output_face_cap_ok: bool      # guards against non-manifold blowups (e.g., 3 tris -> 8,835 quads!)
```

- **Important:** When `interior_vert_count == 0` (tiny bolts, thin strips, 6-quad cubes), `val4_ratio` is `None` (`N/A`), **never** `0.0%`, so clean low-poly quad parts are never falsely rejected.

### 3.4 Goal-Driven Cascade & Single Source of Truth (`topology_goal` + `quality_level`)

To eliminate conflicting state between existing `preset` (`AI_CLEANUP`), `budget_input_mode`, `target_tris`, `target_ratio`, `strict_budget`, `engine_mode`, and unused `ui_mode` (`properties.py:135-142`):

- **Explicit Precedence Rule:**
  - When `ui_mode == "SIMPLE"` (**Easy Mode — new default**), `topology_goal` + `quality_level` + `engine_mode` (`HARD_SURFACE` | `ORGANIC` | `AUTO`) **directly compute** the effective `OptimizePipelineConfig` (no hidden `preset="AI_CLEANUP"` booleans silently overriding Easy Mode!).
  - When `ui_mode == "ADVANCED"`, existing `preset`, `target_tris`/`target_ratio`, `strict_budget`, and fine sliders take full control unchanged (100% backward-compatible with Epic 1–5 tests & JSON presets!).
- **Realistic `quality_level` Ratios (matching Easy-Mode mockup `48K -> 4.1K`):**
  - `LOW` = `10%` of input tris (capped safe min/max; fast rework / background)
  - `MEDIUM` = `25%` of input tris *(default — balanced reworkable clean quads)*
  - `HIGH` = `50%` of input tris *(high detail)*
  - *(Note: for `QuadLoom` `CLEAN_QUADS`, `target_quads = max(12, round(effective_target_tris / 2))`.)*

| `topology_goal` | `HARD_SURFACE` | `ORGANIC` | `AUTO` |
| :--- | :--- | :--- | :--- |
| **`CLEAN_QUADS`** *(Default)* | `QuadLoom` worker (`api==13`, explicit `target_quads > 0`, `transfer_map` UVs/mats) -> *(fallback: external `QuadWild` CLI if configured -> `QuadriFlow(preserve_sharp=True) + Safe Project`)* | `Coarse Funnel (>200K)` -> `QuadriFlow(smooth_normals=True)` -> *(dirty/non-manifold closed: `Voxel+Smooth+QF`)* -> **`Safe Project`** + pole relax + barycentric UVs | Per-island area-weighted `classify_bmesh()` routing |
| **`KEEP_FLAT`** *(CAD / Flat Panels)* | `DECIMATE(DISSOLVE, 1°, delimit=SHARP\|SEAM\|MAT)` — skips smooth curved bevels (`<1°` smooth normals guard) and **reports `Flat Panels / N-gons`** (not misleading `Quad %`!) | Planar dissolve only on flat islands (`coplanar_ratio > 0.6`); else gentle `DECIMATE` | Flat islands -> `DISSOLVE`; curved islands -> `CLEAN_QUADS` |
| **`ULTRA_LOW`** *(Game / LOD)* | `DECIMATE(COLLAPSE, delimit=SHARP\|SEAM\|MAT)` (exact tri target, UVs/mats kept) | `DECIMATE(COLLAPSE)` + optional `TrisToQuads` | Proportional `DECIMATE(COLLAPSE)` |

### 3.5 `Rearrange Topo` (`core/rearrange.py` & `POLYGONE_OT_rearrange_topo`)
Fixes topology on any messy mesh (decimated soup, CAD/AI import, or prior optimize):
- **Safe Surface Projection (Fixing Thin Double-Walled Shell Snapping!):**
  - Replace uncapped `ref_bvh.find_nearest(v.co)` (`remesh_organic.py:140-159`) with **distance-limited (`max_dist = min(0.08 * diag, 2.0 * avg_edge_len)`), normal-aligned (`hit_normal.dot(v.normal) > 0.25`), per-island BVH projection** — preventing thin casings/ducts/cloth from snapping onto opposite walls!
- **Explicit Backup Policy:**
  - Checkbox `project_to_backup` (default `True` only when an owned `_PolyGone_Backups` entry exists; UI warns clearly if no backup exists — *"No backup found; detail cannot be recovered beyond current mesh"* — or if user may overwrite post-optimize edits).
- **`poly_gone_has_open_cut` Protection:**
  - On spatially chunked objects (`poly_gone_has_open_cut=True`), lock open cut border vertices in `CLEAN_QUADS` and **block `SMOOTH_REFLOW` voxelization** unless the user explicitly overrides with a confirmation warning.
- **3 Plain-English Modes (`rearrange_mode`):**
  1. **`CLEAN_QUADS`:** `QuadLoom` worker -> `QuadriFlow(preserve_sharp=True) + Safe Project` + pole relax.
  2. **`REBUILD_FLAT`:** `DECIMATE(DISSOLVE, 1°, delimit=SHARP|SEAM|MAT)` (exact `0.00%` drift on flat CAD).
  3. **`SMOOTH_REFLOW`:** `Voxel + Smooth + QuadriFlow + Safe Project` (blocked/warned on open-cut chunks or open shells).
- **Honest Non-Goal:** Automated solvers cannot author hand-placed **facial/joint animation loops** or guarantee zero poles on genus-N intersecting boolean assemblies; the goal is clean crease/hole-aligned quads so manual polish takes minutes.

---

## 4. Easy-Mode Default UI & Test-Safe Panel Hierarchy

```text
┌──────────────────────────────────────────────┐
│ Poly Gone                     [Mesh: 48.2K]  │
│ (Auto alert banner ONLY if >500K tris)       │
├──────────────────────────────────────────────┤
│ 1. Shape Type                                │
│    [ Hard-Surface ]  [ Organic ]  [ Auto ]   │
│                                              │
│ 2. Goal                                      │
│    [ Clean Quads ] [ Keep Flat ] [ Ultra Low]│
│    Detail:  [ Low ]  [ Medium ]  [ High ]    │
│                                              │
│ 3. [        Optimize & Clean Topo         ]  │
│    (Live progress bar shown here while busy) │
│                                              │
│ 4. [ Rearrange Topo ]   [ Restore Original ] │
│    CLEAN_QUADS: 48.2K → 4.1K | 98% Quads     │
│    (KEEP_FLAT shows Flat Panels / N-gons)    │
└──────────────────────────────────────────────┘
  ▸ Diagnostics (Audit + Topo Metrics)  [CLOSED]
  ▸ Mesh Separator (>500K)              [CLOSED]
  ▸ Advanced & Presets                  [CLOSED]
  ▸ Overlay & Heatmap                   [CLOSED]
  ▸ Batch Optimize                      [CLOSED]
```

- **Why keep all 5 sub-panels directly under `POLYGONE_PT_main` (`bl_parent_id = "POLYGONE_PT_main"`, `DEFAULT_CLOSED`)?**
  - **Preserves Epic 5 regression test [`run_tests.py:1729-1740`](../poly_gone/tests/run_tests.py#L1729-L1740) unchanged** (which asserts all 5 sub-panels have `bl_parent_id == "POLYGONE_PT_main"` and `"DEFAULT_CLOSED"`), keeps **`Audit`** 1 click away inside `Diagnostics` (`bl_order = 10`), and keeps `POLYGONE_PT_main` super clean with only the **4 Easy-Mode controls**!
  - Explicit `bl_order` across panels: `main (0)` -> `diagnostics (10)` -> `separator (20)` -> `advanced (30)` -> `overlay (40)` -> `batch (50)`.
  - Inside `Advanced & Presets`: toggle **`Show Expert Controls` (`ui_mode: SIMPLE | ADVANCED`)** to reveal raw `target_tris`/`target_ratio`, `aggressiveness`, `max_deviation_pct`, `strict_budget`, `coplanar/crease`, `Symmetry`, `Guide Crease`, `QuadWild CLI`, and JSON presets.
  - Removed unexplained `(1.5x)` text from the button label and matched `48.2K -> 4.1K` to realistic `LOW=10%` / `MEDIUM=25%` / `HIGH=50%` ratios.

---

## 5. Phased Implementation Plan (Epic 6 Tasks `6.1`–`6.6`)

| Task | Scope | Key Files | Dependencies |
| :--- | :--- | :--- | :--- |
| **6.1: Bundle `quadloom_native==0.5.0`, GPL Notices & Packaging** | Add SHA-256-verified fetch in `scripts/fetch_wheels.ps1`; place full GPL-3.0 `poly_gone/LICENSE` + `poly_gone/THIRD_PARTY_NOTICES.md` inside `poly_gone/`; update `blender_manifest.toml` (`wheels` + `permissions.files`); update `scripts/run_tests.ps1:67` to verify `quadloom_native` (`api==13`) **in a subprocess**. | `poly_gone/wheels/`, `poly_gone/LICENSE` *(new)*, `poly_gone/THIRD_PARTY_NOTICES.md` *(new)*, `poly_gone/blender_manifest.toml`, `scripts/fetch_wheels.ps1`, `scripts/run_tests.ps1` | None |
| **6.2: `topology_metrics.py` & `attr_transfer.py`** | Objective metrics (`Q%`, nullable `val4%`, `pole_6p_ratio`, slivers, folded quads, open-cut/nm, `output_face_cap_ok`); real barycentric corner-UV + material transfer via `quadloom_native.transfer_map` & BVH fallback. | `poly_gone/core/topology_metrics.py` *(new)*, `poly_gone/core/attr_transfer.py` *(new)* | None |
| **6.3: Subprocess `QuadLoom` Worker, Timeout Watchdog & Cascade** | Generalize `ui/progress.py._ACTIVE_JOBS` + wall-clock timeout; locate `quadloom_native` via `find_spec` (NO parent import!), launch `python.exe -I`; wrap `run()` (`params["quad"]`, `bytes` -> `np.frombuffer`, explicit `target_quads > 0`, `api==13`, `NaN`/`FLT_MAX` filter, output face cap); wire `CLEAN_QUADS` / `KEEP_FLAT` / `ULTRA_LOW` cascade into `runner.py` (with `QuadriFlow + Safe Project` fallback). | `poly_gone/ui/progress.py`, `poly_gone/pipeline/feature_quad_backend.py` *(new)*, `poly_gone/pipeline/solver_backends.py`, `poly_gone/pipeline/runner.py` | 6.1 & 6.2 |
| **6.4: `Rearrange Topo` + Safe Normal/Distance-Limited Projection** | Implement `core/rearrange.py` (`CLEAN_QUADS`, `REBUILD_FLAT`, `SMOOTH_REFLOW`) with distance-limited (`<=0.08*diag`), normal-aligned (`dot>0.25`), per-island BVH projection, explicit `project_to_backup` toggle, and `open_cut` guards; add `POLYGONE_OT_rearrange_topo`. | `poly_gone/core/rearrange.py` *(new)*, `poly_gone/core/remesh_organic.py`, `poly_gone/ui/operators.py` | 6.2 & 6.3 |
| **6.5: Easy-Mode Default UI & Precedence Rules** | Wire `ui_mode` (`SIMPLE` default / `ADVANCED`), `topology_goal`, `quality_level` (`10%/25%/50%`), `rearrange_mode`, `project_to_backup`; keep 5 `DEFAULT_CLOSED` sub-panels directly under `POLYGONE_PT_main` with explicit `bl_order` (`run_tests.py:1739` stays green!); goal-aware readout (`Quad %` vs `Flat Panels / N-gons` vs `Game Tris`). | `poly_gone/ui/properties.py`, `poly_gone/ui/panels.py`, `poly_gone/ui/operators.py`, `poly_gone/pipeline/presets.py` | 6.3 & 6.4 |
| **6.6: Topology Benchmarks, Packaging Check & Cold Audit** | Add `TestPolyGonePhase6` (`Q%`, `val4%`, `pole_6p_ratio`, slivers, UVs/materials preserved, thin double-wall projection safety, `target_quads>0` non-manifold cap, `Rearrange Topo` upgrade, `KEEP_FLAT` readout, `find_spec` no-parent-DLL-lock check, isolated extension install on `4.5.6 LTS` & `5.3.1`). | `poly_gone/tests/run_tests.py`, `poly_gone/tests/benchmark.py` | 6.1–6.5 |

---

## 6. Realistic, Density-Tied Acceptance Criteria

1. **Hard-Surface `CLEAN_QUADS` (`QuadLoom` at `>= 3x` patch-layout floor, e.g., beveled holed plate `target >= 600`):**
   - `Q% >= 90%`, `val4% >= 85%` on interior verts (excluding boundary-only / cube islands where `interior_vert_count == 0` -> `N/A`), `pole_6p_ratio <= 2.5%` (acknowledging boolean bevel corners inherently keep e.g. `p6=8`), slivers `<= 5%`, open holes preserved, **UV corners & materials intact**, max Hausdorff `<= 1.5%`.
2. **Hard-Surface `KEEP_FLAT` (*Rebuild Flat*):**
   - `0.00%` drift on flat panels, removes redundant diagonal triangulation, preserves UV seams/materials, and reports `Flat Panels / N-gons` (not misleading `Quad %`).
3. **Organic `CLEAN_QUADS` & `Rearrange Topo`:**
   - `Q% >= 90%`, `val4% >= 90%`, `0` slivers on smooth sculpts, open shells never capped shut, thin double-walled shells never snap across opposite walls under safe projection.
   - Running `Rearrange Topo` on a decimated messy mesh (`Q=0%, val4<10%`) upgrades it to **`Q >= 90%, val4 >= 90%`**.
4. **DLL Isolation, Non-Manifold Safety & GPL Compliance:**
   - `quadloom_native` is **never** imported in Blender's parent process (verified via `"quadloom_native" not in sys.modules` after run!).
   - Non-manifold 3-tri T-junction never blows up output past face cap; worker kill/timeout never crashes Blender.
   - `dist/poly_gone-*.zip` contains `LICENSE` (full GPL-3.0) + `THIRD_PARTY_NOTICES.md` + `quadloom_native-0.5.0-cp311-abi3-win_amd64.whl`, installs cleanly into isolated `BLENDER_USER_RESOURCES` on **both Blender `4.5.6 LTS` & `5.3.1`**.
5. **UI & Regression Suite:**
   - **All 36 existing Epic 1–5 tests pass unchanged** alongside `TestPolyGonePhase6` on both Blender `4.5.6 LTS` & `5.3.1`.
   - Regular users see only **4 plain-English controls** in `POLYGONE_PT_main` with zero technical jargon.

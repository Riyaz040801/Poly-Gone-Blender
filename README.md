# Poly Gone (v0.1.0)

Feature-aware 3D mesh optimizer, topology healer, and edge-flow remesher for **Blender 4.2 LTS+ and 5.x (Windows x64)**.

## Features

- **Mesh Diagnostic Audit**: Evaluates triangle/quad/n-gon counts, non-manifold edges, 6+ valence poles, coplanar bloat edges, estimated occluded-interior ratio, a `0–100` health score, and recommends `HYBRID_AUTO`, `HARD_SURFACE`, or `ORGANIC`.
- **Pre-Pass Healing & Occlusion Culling**: Scale-aware vertex welding, loose/degenerate cleanup, fin splitting, `manifold3d` boolean union (with optional `Force Watertight`), and BVH visibility culling of completely occluded interior shells.
- **Dual & Hybrid Remeshing Engines**:
  - **Hard-Surface**: Coplanar dissolution, sharp crease & circular-hole boundary locking, and triangle-to-quad joining.
  - **Organic Quad**: QuadriFlow field-aligned quad remeshing (or optional external QuadWild binary configured in Add-on Preferences) with pole cleanup and shrinkwrap projection.
  - **Hybrid Auto**: Classifies islands into hard-surface vs. organic zones, routes each to its specialized solver, enforces X/Y/Z symmetry, and meets strict triangle budgets via `fast_simplification` with bidirectional BVH drift metrics.
- **Non-Destructive Backup Stack**: Snapshots original meshes into the hidden `_PolyGone_Backups` collection for one-click single-object or batch restoration.
- **Presets & JSON Import/Export**:
  - Built-in profiles: **Game Asset** (`GAME_ASSET`), **Sub-D Ready** (`SUBD_READY`), **3D Print Watertight** (`PRINT_WATERTIGHT`), and **AI Mesh Cleanup** (`AI_CLEANUP`).
  - **Export Preset JSON** / **Import Preset JSON** in Advanced mode with schema validation and numeric clamping.
- **Viewport Diagnostic Overlay & Guide Creases**:
  - Toggleable `SpaceView3D` overlay (`Show Overlay` / `Refresh`) displaying sharp/guide creases, non-manifold defect edges, 6+ valence poles, and a surface drift heatmap (`green → yellow → red`) against the backup snapshot.
  - Edit Mode **Guide Creases** (`Mark` / `Clear`) to lock or clear seam+sharp guide edges before remeshing.
- **Batch Optimize / Restore**: Processes `Selected` objects or a target `Collection` in one pass with per-object error isolation, automatically skipping `_PolyGone_Backups` and `*_PG_Backup` objects.

## Architecture

- `poly_gone/` — Blender Extension (`blender_manifest.toml`, bundled `manifold3d` 4.0.0 & `fast_simplification` 0.2.0 wheels for Python 3.11 / 3.13)
  - `core/` — Geometry diagnostics (`audit.py`), healing (`repair.py`), occlusion culling (`occlusion.py`), classification (`classify.py`), hard-surface/organic remeshers, symmetry, and budget enforcement (`budget.py`)
  - `pipeline/` — Presets & JSON I/O (`presets.py`), batch runner (`batch.py`), backup/rollback pipeline (`runner.py`), and solver backends (`solver_backends.py`)
  - `ui/` — `Poly Gone` 3D Viewport N-Panel (`Simple` / `Advanced`), Scene properties, operators, and `OverlayManager` (`overlay.py`)
  - `tests/` — Headless Blender regression suite (`run_tests.py`) and dirty-mesh benchmark corpus (`benchmark.py`)
- `scripts/` — Wheel fetcher (`fetch_wheels.ps1`) and test/build/install runner (`run_tests.ps1`)

## Local & CI Verification

1. **Fetch & extract bundled wheels for local Blender testing** (one-time or after clean checkout):
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\scripts\fetch_wheels.ps1" -ExtractDev
   ```
2. **Run full test suite, build extension `.zip`, and verify clean install across Blender 4.5 & 5.3**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\scripts\run_tests.ps1" -BuildExtension -VerifyInstall
   ```
3. **Run the dirty-mesh benchmark corpus standalone**:
   ```powershell
   & "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --factory-startup -b --python-exit-code 1 --python ".\poly_gone\tests\benchmark.py"
   ```
4. **Lint Python syntax & `blender_manifest.toml`** (mirrors `.github/workflows/ci.yml`):
   ```powershell
   python -m compileall -q poly_gone
   ```
   ```python
   import tomllib; from pathlib import Path; tomllib.load(Path("poly_gone/blender_manifest.toml").open("rb"))
   ```

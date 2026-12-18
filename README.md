# Poly Gone

Feature-aware 3D mesh optimizer, topology healer, and edge-flow remesher for **Blender 4.2 LTS+ and 5.x (Windows x64)**.

## Architecture

- `poly_gone/` — Blender Extension (`blender_manifest.toml`)
  - `core/` — Geometry diagnostics (`audit.py`), healing, occlusion culling, simplification, and dual/hybrid remeshers
  - `pipeline/` — Presets, non-destructive backup/rollback stack (`runner.py`), and pluggable solver backends
  - `ui/` — `Poly Gone` 3D Viewport N-Panel (`Simple` / `Advanced`), operators, and GPU overlay
  - `tests/` — Headless Blender (`--factory-startup -b`) test suite
- `scripts/` — Local test runner and extension packager

## Running Tests & Building Locally

```powershell
powershell -ExecutionPolicy Bypass -File ".\scripts\run_tests.ps1" -BuildExtension
```

# Third-Party Notices

Poly Gone (`SPDX:GPL-3.0-or-later`) bundles the following precompiled Windows Python wheels inside `wheels/` (copied into the extension archive). See `LICENSE` in this directory for the full GNU General Public License v3.0 text.

## 1. `quadloom_native` `0.5.0`
- **Upstream Project:** [CloudyTabzy/QuadLoom](https://github.com/CloudyTabzy/QuadLoom)
- **Release Tag / Source:** https://github.com/CloudyTabzy/QuadLoom/releases/tag/v0.5.0
- **Wheel Artifact:** `quadloom_native-0.5.0-cp311-abi3-win_amd64.whl` (`1,812,463` bytes)
- **SHA-256:** `2378BF3B3557C286158C743BBB999C1A72BB4609AF474A0FEE55AC94AEB7F442`
- **License:** `GPL-3.0-or-later` (full license text included in `LICENSE`)
- **SBOM:** Included inside the wheel at `quadloom_native-0.5.0.dist-info/sboms/quadloom-py.cyclonedx.json` (131,826 bytes). Note: the wheel's `dist-info/` directory does not ship its own `LICENSE` file.
- **Corresponding Source:** Available at the upstream release URL above (`v0.5.0`).
- **Windows Update Note:** Poly Gone runs `quadloom_native` in an isolated worker subprocess (`python.exe -I`) so it is not loaded into Blender's parent process. If any tool loads the `.pyd` directly inside Blender on Windows, restart Blender before updating the extension.

## 2. `manifold3d` `4.0.0`
- **Upstream Project:** [elalish/manifold](https://github.com/elalish/manifold)
- **Wheels:** `manifold3d-4.0.0-cp311-cp311-win_amd64.whl`, `manifold3d-4.0.0-cp313-cp313-win_amd64.whl`
- **License:** `Apache-2.0`

## 3. `fast-simplification` `0.2.0`
- **Upstream Project:** [pyvista/fast-simplification](https://github.com/pyvista/fast-simplification)
- **Wheels:** `fast_simplification-0.2.0-cp311-cp311-win_amd64.whl`, `fast_simplification-0.2.0-cp313-cp313-win_amd64.whl`
- **License:** `MIT`

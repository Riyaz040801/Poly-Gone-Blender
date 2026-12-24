<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="Poly Gone" width="420">
  </picture>
</p>

# Poly Gone (v0.2.1)

Makes heavy 3D models lighter in Blender without breaking them. For **Blender 4.5 LTS and 5.x (Windows x64)**.

## Quick start

1. In Blender, open **Edit > Preferences > Get Extensions**, choose **Install from Disk** in the menu, and pick the `poly_gone-*.zip` file.
2. Select a model and open the **Poly Gone** tab in the 3D view sidebar (press `N`).
3. Pick a goal and a detail level, then press **Optimize Model**.

| Goal | What you get |
| :-- | :-- |
| **Easy to Edit** | Clean four-sided faces that follow the shape |
| **Clean Flat Faces** | Flat areas stay flat with few faces. Best for machines and buildings |
| **Fewest Faces** | The lowest face count. Best for games and distant objects |

While it works, a box and the cursor show the progress. Press **Esc** to stop.

## What it protects

- **Shape:** every result is compared with your original. If it is damaged, your model is left as it was and you are told why.
- **Small and thin parts:** legs, letters and gear teeth are judged by their own size, so they stay straight.
- **Rigs:** vertex groups, shape keys, materials and UVs are carried over, also after **Join Parts Again**.
- **Triangle count:** a result never has more triangles than your original.
- **Thin walls, holes and rims:** when a target is too low to keep the shape, more triangles are used and the panel says so.
- **Your original:** a copy is kept in a hidden collection. **Restore Original** brings it back.

## How the faces are laid out

| Model | Layout |
| :-- | :-- |
| **Characters, bottles, rings, balls** | Whole edge loops are removed, so the rings around arms, legs and necks stay |
| **Machines, furniture, STL files** | Every flat side becomes one face. Holes and bevels stay clean strips |
| **Scans and sculpts** | They have no loops to follow, so a new grid of four-sided faces is drawn |

This is for **Easy to Edit** and **Clean Flat Faces**. **Fewest Faces** uses triangles and ignores the layout.

## Other tools

- **Check Model** and **Check View** find problems and mark them on the model.
- **Repair Mesh** and **Remove Hidden Parts** clean a model up without optimizing it.
- **Rebuild Faces** replaces a messy layout and keeps roughly the same face count.
- **Split Model into Parts** and **Join Parts Again** help with very large models.
- **Optimize All** handles several models, or a whole collection.
- **Expert** mode shows every setting, ready-made profiles, and saving or loading settings as a file.

## Known limits

- Flat sides with holes become one face with many corners, also with **Easy to Edit**. That is fine for hard objects, but add your own cuts before you bend or subdivide them.
- When the loops of a model cannot be followed without changing its shape, the layout is less regular.
- Vertex group weights can shift after a large reduction. The panel tells you when to check them.
- If you optimize the parts of a split model, small gaps can be left where they meet. The panel tells you.
- Windows only for now, because the bundled solvers are built for Windows.

## For developers

- `poly_gone/core/` - geometry work: checks, repair, splitting, solvers, rig carry-over, and the result gate
- `poly_gone/pipeline/` - the optimize pipeline, hidden-Blender jobs, profiles, and batch runs
- `poly_gone/ui/` - panel, operators, progress box, and Check View
- `poly_gone/tests/` - test suite, benchmark, and model matrix

Get the bundled wheels once. Each download is checked against a pinned hash:

```powershell
powershell -ExecutionPolicy Bypass -File ".\scripts\fetch_wheels.ps1" -ExtractDev
```

Run the tests and the model matrix, build the extension, and check that it installs. CI runs the same script on Blender 4.5, 5.1 and 5.3:

```powershell
powershell -ExecutionPolicy Bypass -File ".\scripts\run_tests.ps1" -ModelMatrix -BuildExtension -VerifyInstall
```

Test your own models. Every model in the folder is tried with every goal and level, and the files are never changed:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --factory-startup -b --python-exit-code 1 --python ".\poly_gone\tests\model_matrix.py" -- --folder "C:\path\to\models"
```

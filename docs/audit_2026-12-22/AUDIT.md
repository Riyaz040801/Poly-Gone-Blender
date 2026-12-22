# Poly Gone: project audit and enhancement pipeline

Audited 22 December 2026 on `main` at `7a1bf50` (Epic 6 merged). No add-on code was changed.

## 1. Verdict

The add-on installs, runs and passes its own tests, but its default mode is not safe to rely on for real assets.

- It works well on smooth closed models and on simple parts with enough triangles.
- It can badly deform low-poly mechanical parts and thin walls, and still report "100% Quads".
- It discards rig, shape-key and often material data without a warning.
- On dense meshes it freezes Blender for long periods.

The tests stay green because they mostly use spheres, cubes and one plate at a comfortable triangle count, and do not assert the failures below.

## 2. What was run

| Check | Result |
| :-- | :-- |
| Test suite, Blender 4.5.6 / 5.1.1 / 5.3.1 | 39/39 passed on each |
| Benchmark script, same three versions | Passed; 4 assets of 364 to 5,120 triangles |
| Build, clean-profile install and optimize, same three versions | Passed |
| CI on `main` | Passed |
| CI on PR 38 | **Failed on Blender 5.3.1, and the PR was merged anyway** (audit took 5.83 s, limit 4.0 s) |
| New probes of the Easy Mode operator and its pipeline (5.3.1) | Failures listed in section 4 |

Not checked: the live user interface by hand, Blender 4.2 (the declared minimum, not installed here), external QuadWild, and your own production models. Please supply two or three models that disappointed you; they should become permanent test cases.

## 3. Measured results on realistic models

Easy Mode, Goal "Clean Quads", Shape "Auto", Detail "Medium" unless stated. Error is the largest surface deviation as a percentage of model size; the project's own limit is 2.5%.

| Model | Triangles | Quads | Error | Outcome |
| :-- | :-- | --: | --: | :-- |
| Machine assembly, 7 parts | 13,056 to 3,376 | 100% | 1.18% | Good |
| Organic head | 62,976 to 16,326 | 100% | 0.53% | Good shape, materials and rig data lost |
| Noisy "AI scan" head | 62,976 to 18,272 | 100% | 0.81% | Acceptable, but took 84 s |
| Thin-walled bowl | 8,448 to 2,100 | 100% | **7.04%** | Rim broken |
| Bracket with 3 holes, High | 784 to 354 | 100% | **6.67%** | Deformed |
| Bracket with 3 holes, Medium | 784 to 226 | 100% | **15.67%** | Destroyed |
| Bracket with 3 holes, Low | 784 to 50 | 100% | **40.04%** | Destroyed, shown with a green checkmark |

Bracket, original left and default result right:

![Bracket](bracket_before_after.png)

Thin-walled bowl, original left and default result right:

![Thin shell](thin_shell_before_after.png)

## 4. Findings

### Critical

**C1. The fallback solver has no quality gate.** QuadLoom's bracket result was rejected at 7.85% error, then the QuadriFlow fallback was accepted at 15.67%. `_run_hs_clean_quads_fallback` and `_run_organic_clean_quads_sync` (`pipeline/runner.py:1391`, `:1455`) check only whether an open border was closed. *Confirmed: adding the gate to the hard-surface fallback in a scratch copy made it refuse the bad bracket.*

**C2. Success is reported without the error.** The Easy Mode result line shows triangle counts and quad percentage only, and its checkmark depends only on `budget_met` (`ui/panels.py:99`, `:272`). Quad percentage says nothing about shape.

**C3. Rigged and animated meshes lose data silently.** On the head, weighted vertices went from 15,829 to 0, and a shape key with 0.664 units of movement was flattened to 0. Colour attributes and UV seam marks were also removed. No warning is given. The Epic 6 plan lists shape keys as a known limit; the interface does not. Restore Original did bring everything back.

### High

**H1. Materials collapse to one.** Every QuadriFlow result tested moved all faces to material slot 0. `transfer_attributes_bvh_from_bmesh` (`core/attr_transfer.py:664`) builds temporary meshes with no material slots, so each index is clamped to 0. *Confirmed: adding slots in a scratch copy kept both materials on the head and the bowl.*

**H2. Auto mode never uses QuadLoom on dense meshes.** The funnel reduces to 160,000 triangles (`pipeline/presets.py:373`), but QuadLoom refuses more than 120,000. The code comment says it receives at most 120,000. Lowering that setting alone does not fix it: `max(safe_target * 2, ...)` (`pipeline/runner.py:2424`) still produced 125,952.

**H3. Blender still freezes on dense meshes.** In Auto and Organic the solver runs inside one step on the interface thread. A 251,904-triangle head blocked for 47.6 s in one step, during which ESC and the progress bar cannot respond. A 1,007,616-triangle head blocked for 239 s in one step (266 s in total), because the funnel handed the solver 503,808 triangles.

**H4. "Keep Flat" is not flat in Auto.** The bracket went through the organic remesher and came out with 9.18% error. With Shape set to Hard-Surface it had 0.00%. The rule counts coplanar *edges*, so round holes and bevels outvote large flat faces (`pipeline/runner.py:1108`). It should weigh *area*.

**H5. Detail percentages ignore what the shape needs.** 25% of a 784-triangle bracket is 196 triangles, too few for three round holes. The same part in Hard-Surface mode:

| Target triangles | Solver used | Error |
| --: | :-- | --: |
| 400 | QuadriFlow | 5.40% |
| 800 | QuadLoom | 2.16% |
| 1,600 | QuadLoom | 0.94% |
| 3,200 | QuadLoom | 0.70% |

### Medium

- **M1. The gate is too loose.** In the optimize path the 4-way-vertex check is off, and sliver and pole limits are set to 100%. Folded quads and non-manifold edges are never tested. Accepted results contained up to 16 folded quads.
- **M2. Red CI can be merged.** Branch protection is unavailable on this private repository's current plan, and PR 38 had no review. The failing test is a wall-clock limit, which also varies by machine.
- **M3. The benchmark avoids the default mode.** It has no real models and does not cover Easy Mode goals.
- **M4. Healing can weld separate touching parts.** One vertex was merged between parts of the assembly.
- **M5. Detail is ignored by Keep Flat in Hard-Surface mode.** The bracket went from 784 to 780 triangles whatever the Detail setting asks for.

### Low

- The README does not mention QuadLoom, Easy Mode or Rearrange Topo.
- Only the QuadLoom wheel has a pinned SHA-256; the other four downloads do not.
- The version is still 0.1.0 after six epics, with no tags or releases.

## 5. Assumptions that do not hold

| Assumption in the plans or UI | Reality | Replace with |
| :-- | :-- | :-- |
| Any mesh can be cut to 10/25/50% as clean quads | Holes, bevels and corners set a minimum | Estimate a floor and tell the user |
| High quad percentage means good topology | The destroyed bracket scored 100% | Shape error first, then edge flow |
| Clean quads *and* an exact triangle count | Quad solvers only approximate a target; 458 requested gave 2,317 on one part | Exact counts only for Ultra Low |
| A fallback is always better than stopping | It was twice as bad as the rejected result | Keep the best candidate, or change nothing |
| One click suits every asset | Rigged, flat and scanned meshes need different routes | Inspect first, then route |
| Automatic tools can create facial or joint loops | They cannot do this reliably; the Epic 6 plan says so too | State it in the UI; offer guide edges |
| Modal progress means no freezing | It helps only if each step is short | Run solvers in worker processes |
| Passing tests mean it works for artists | Tests cover easy shapes | Real-model test set with limits |

## 6. Enhancement pipeline

Order matters: stop damage first, then improve quality. Each phase should merge only when its exit test passes.

```text
Inspect -> Protect -> Plan target -> Solve candidates -> Transfer data -> Gate -> Commit or keep original -> Honest report
```

**Phase 1: Stop damaging models** (C1, C2, H1, M1)
1. Apply one shared gate to every solver and fallback: error, folded quads, new non-manifold edges, lost parts, closed openings.
2. Score all candidates and keep the best that passes. If none passes, leave the mesh unchanged and say why.
3. Pass material slots through attribute transfer.
4. Show error in the result line; allow the checkmark only when the gate passes.

*Exit test:* no model in section 3 is committed above 2.5% error, and material counts are unchanged.

**Phase 2: Protect user data** (C3, M4)
1. Before starting, detect weights, shape keys, colours, seams and armatures, and ask for confirmation.
2. Transfer weights, colours and seams. Block on shape keys until their transfer is proven.
3. Weld only within a part, not between parts.

*Exit test:* the rigged head keeps its weights and posed deformation within an agreed limit, or the operation is refused with a clear message.

**Phase 3: Choose achievable targets** (H4, H5, M5)
1. Estimate a minimum from holes, creases, bevels and thin walls, and raise the target when needed.
2. Retry QuadLoom at higher density before switching solver.
3. Judge flatness by area, and protect thin walls and rims.
4. Show the planned count before running, for example "Medium needs about 800, not 196".

*Exit test:* the bracket finishes at 2.5% error or less at every Detail level; Keep Flat gives 0.05% or less in Auto; the bowl keeps its rim.

**Phase 4: Speed and responsiveness** (H2, H3)
1. Cap QuadLoom's input at 120,000 at the point of launch, whatever the final target is. Split by part when more detail is needed.
2. Use the existing non-blocking worker in Auto mode too.
3. Move QuadriFlow to a background Blender process, with cancel and timeout.

*Exit test:* no step blocks the interface for more than 0.5 s on 250,000 triangles, and ESC works within 1 s.

**Phase 5: Prove it stays fixed** (M2, M3, Low items)
1. Add the section 3 models and your real assets as Easy Mode tests, across goals and Detail levels.
2. Replace the wall-clock assertion with a tolerant benchmark, and do not merge red CI.
3. Test on Blender 4.2, or raise the declared minimum to 4.5.
4. Update the README, pin all wheel hashes, then tag a release.

*Exit test:* the whole matrix passes in CI on every supported version.

**Later, only after Phase 5:** guide-edge drawing for face and joint loops, normal-map baking from the original, and LOD chains.

## 7. Until this is fixed

- Set Shape Type yourself instead of using Auto.
- For flat mechanical parts use Hard-Surface with Keep Flat, which gave 0.00% error here.
- For game meshes use Ultra Low: 0.03 to 0.21% error here, with triangles rather than quads.
- Do not run it on rigged or shape-keyed meshes.
- Check Max Drift in the status message after each run, and use Restore Original if it exceeds 2.5%.

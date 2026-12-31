# Hair Trigger numerical-stability audit

Read-only audit of `src/sel/hair_trigger_ballistics.sel` and the generated WebGL2 / WGSL / JS / Python artifacts. No existing source, shader, test, or config file was modified.

Every measured claim below cites a source location and a raw command output. Anything not executed is marked **UNVERIFIED**.

Harnesses and one-line commands: `scripts/physics_audit/README.md`. Raw outputs: `scripts/physics_audit/evidence/`.

## Backends executed

| Backend | Executed? | How |
|---|---|---|
| NumPy float64 independent reference | yes | `scripts/physics_audit/check_a.py`, `check_b.py`, `check_m2.py` |
| NumPy float32 arithmetic | yes | `scripts/physics_audit/check_swe_f32_arith.py` |
| Generated JS (`files/avatar/sel_ballistics_webgl.js`) | yes | Node imports of the generated kernels and `browser-arena.mjs` |
| Generated Python (`src/python/textarena/sel_ballistics_compiled.py`) | yes | imported by the Python harnesses |
| WebGL2 in headless Chrome (SwiftShader) | yes | `gpu_swe_diag.html`, `gpu_traj.html` |
| WGSL / WebGPU | **no** | Chrome dump-dom of `wgsl_probe.html` stayed at `running`; `navigator.gpu` / kernel execution **UNVERIFIED** |
| `sel2metal` CPU run of the `.sel` source | **no** | `sel2metal` binary not present on this VM (`check_aim_backends` printed `"sel2metal_present": false`) |
| SEL `aim` L-BFGS in `hair_trigger_ballistics.sel` | **no** | needs `sel2metal`; **UNVERIFIED** |

WGSL source inspection (not execution): `src/web/shaders/sel2metal-ballistics-wgsl.mjs` contains the aim compute graph only. A string search of the extracted WGSL found `swe_` count 0. That is a source observation, not a GPU run.

## Severity-ranked findings

### High

1. **Python daemon aim solver is a different algorithm from the JS / `hair_trigger_aim.sel` solver, and they disagree on a measured shot.**  
   Source: `src/python/textarena/sel_ballistics_compiled.py` lines 8761–8827 versus `src/sel/hair_trigger_aim.sel` lines 1–9 and 51–93, and `src/web/browser-arena.mjs` lines 139–216.  
   Callers: `arena_daemon.py` calls `sel_solve_argmin_aim` (for example lines 3329, 4577, 4864). The browser and localhost Hair Trigger path use `solvePureSelArgminAim` (`browser-arena.mjs` lines 2657, 3437; `src/games/arena-player.ts` lines 194–209). `src/sel/SEL_PORT_PLAN.md` lines 136–138 and `hair_trigger_aim.sel` lines 6–8 say the SEL port mirrors the JS solver, not the Python grid.  
   They are **not** supposed to agree: the Python function is a separate daemon solver / fallback. This is a documented split, not a JS regression.  
   Command: `python3 scripts/physics_audit/check_aim_backends.py`  
   Evidence: `scripts/physics_audit/evidence/check_aim_backends.stdout.json`

```
  "solved": {
      "elDeg": 27.36,
      "azDeg": 0.89,
      "speed": 137.85,
      "missM": 0.21,
...
  "python_solution": {
    "el": 34,
    "az": 2,
    "power": 130,
...
    "miss_horiz_m": 12.400592546899956
  },
...
  "delta_el_deg": 6.640000000000001,
  "delta_az_deg": 1.1099999999999999,
  "delta_speed": -7.849999999999994
```

### Medium

2. **Near-dry cells with leftover momentum produce O(10^3) m/s velocities; float32 GPU then differs from float64 JS by more than 1e-6.**  
   Source: `swe_vel` at `src/sel/hair_trigger_ballistics.sel` line 47 (`q / max(h, swe_dry)` when `h >= 0.001`).  
   Worst GPU row had `hc = 0.00194297`, `qzc = 1.98738`, so `q/h ≈ 1022.85`.  
   This is float32 rounding of the same formula, not an Audusse mismatch: float32 NumPy matched the GPU exactly.  
   1e-6 GPU-vs-float64 is **not** achieved on this 64-row sample.  
   Commands: Chrome `gpu_swe_diag.html`; `python3 scripts/physics_audit/check_swe_f32_arith.py`  
   Evidence: `scripts/physics_audit/evidence/gpu_swe_diag.json`, `check_swe_f32_arith.stdout.json`

```
  "maxAbs": 0.005137027899134949,
...
  "nRows": 64,
  "nRowsAbsGt1e6": 16,
  "nRowsAbsGt1e4": 6,
  "nRowsAbsGt1e3": 3
```

```
  "max_abs_f32_vs_gpu": 0.0,
  "max_abs_f32_vs_js": 0.005137027899134949
```

3. **JS `solvePureSelArgminAim` returns non-finite results for NaN/Inf inputs.**  
   Source: `src/web/browser-arena.mjs` lines 139–216.  
   Game callers build finite coordinates (`hairTriggerAimArgs`, lines 2426–2473). NaN injection is an edge-case measurement, not a reproduced in-game failure.  
   Command: `node scripts/physics_audit/check_c.mjs`  
   Evidence: `scripts/physics_audit/evidence/check_c.stdout.json`

```
      "name": "nan_target",
      "err": null,
      "finite": false,
...
      "name": "nan_wind",
      "err": null,
      "finite": false,
```

### Low

4. **First-order symplectic Euler at `dt = 0.058` is stable, but truncation versus RK4 is several metres over 25.52 s.**  
   Source: recurrence `src/sel/hair_trigger_ballistics.sel` lines 111–116; GLSL `sel_step_state` at `files/avatar/sel_ballistics_webgl.js` lines 18233–18243; JS `integratePureSel3dArc` at `src/web/browser-arena.mjs` lines 39–46.  
   This is the specified first-order scheme, not an instability.  
   Command: `python3 scripts/physics_audit/check_a.py`  
   Evidence: `scripts/physics_audit/evidence/check_a.stdout.json`

5. **WebGL2 float32 free flight differs from JS float64 by 0.069 m after 440 steps.**  
   Source: `sel_step_state`, `files/avatar/sel_ballistics_webgl.js` lines 18233–18243.  
   Command: Chrome `scripts/physics_audit/gpu_traj.html`  
   Evidence: `scripts/physics_audit/evidence/gpu_traj.json`

```
  "posErrM": 0.06909579465009731,
  "glError": 0
```

6. **JS and Python terrain-hit logic differ.**  
   JS stops at `t > 6` and records the post-step `(px, gh, pz)` (`browser-arena.mjs` line 49). Python interpolates the crossing (`sel_ballistics_compiled.py` lines 8728–8736).  
   Same launch `(-580, 40, 0, 34°, 0°, 126)`: JS hit `[546.23, 62.88, -25.41]` from an earlier `integratePureSel3dArc` run; Python hit from `check_a_growth.py`:

```
  "python_terrain_hit": {
    "hit": [
      543.1646069465529,
      60.56567351237815,
      -25.250068926149055
    ],
```

### Info / not bugs

7. **Drag recurrence is linear, nonstiff, and stable at `dt = 0.058`.** Not a bug. See check A.  
8. **First-order Rusanov + Audusse reconstruction matches the independent NumPy implementation and the generated JS/Python kernels within 1e-6 on CPU float64.** Not a bug. See check B.  
9. **`max_grad_*` is not an input of the aim argmin solver.** Unit climb uses it in `files/avatar/index.html` lines 6216–6231. See check C.  
10. **SEL `aim` in `hair_trigger_ballistics.sel` lines 108–118 declares L-BFGS and a free H-step flight with no terrain hit.** Runtime JS does not use that L-BFGS (`owl/components/ballistics-and-world-physics.md` line 18; `hair_trigger_aim.sel` lines 6–8). L-BFGS itself was not executed here (**UNVERIFIED**).

## Check A — 6-state drag recurrence

### Method

The `.sel` state is `(px, py, pz, vx, vy, vz)`. The integrator is symplectic / semi-implicit Euler: position first with the old velocity, then velocity relaxed toward the wind sampled at the old position.

```
src/sel/hair_trigger_ballistics.sel
111|    px[t: 0..H] = px[t-1] + dt * vx[t-1], px[0] = x0
114|    vx[t: 0..H] = vx[t-1] + dt * drag * (wx(px[t-1], py[t-1], pz[t-1], w0, wz0, swirl) - vx[t-1]), vx[0] = u[2] * cos(u[0]) * cos(u[1])
```

The drag is linear: `dv/dt = drag * (W - v)`, with `drag = 0.036` (line 7) and `dt = 0.058` (line 5). There is no `|v|` or `v/|v|` term in this recurrence. `sqrt` / division by speed appear in the shallow-water kernels, not in the ballistic step.

Frozen-wind velocity eigenvalue of explicit Euler: `1 - dt*drag`.  
Finite-difference Jacobian of the 6-state map, every 20 steps.  
References: same scheme at `dt/50`; RK4 of the ODE at `dt/20`; implicit Euler on velocity at `dt/20`.  
Also float32 NumPy, generated JS, generated Python, and WebGL2.

### Evidence

Command: `python3 scripts/physics_audit/check_a.py`

```
    "dt_times_drag": 0.002088,
    "flight_s": 25.52
  },
  "frozen_wind": {
    "lambda_velocity": 0.997912,
    "abs_lambda_velocity": 0.997912,
    "explicit_euler_stable_if_dt_k_lt_2": true,
    "position_eigenvalue": 1.0
  },
```

Flat-shot truncation and float32 drift:

```
      "case": "flat_shot",
      "max_pos_err_vs_small_dt_same_scheme_m": 4.658277004869431,
      "max_pos_err_vs_rk4_m": 4.753462667038765,
      "max_pos_err_vs_implicit_small_dt_m": 4.274010843409124,
      "max_pos_err_f32_vs_f64_m": 0.0019816190869185535,
      "finite": true
```

Strong-wind case, largest RK4 gap in this set:

```
      "case": "strong_wind",
      "max_pos_err_vs_rk4_m": 10.934690772521597,
      "max_pos_err_f32_vs_f64_m": 0.00255283496724338,
      "finite": true
```

Finite-difference Jacobian, strong wind (largest `|λ|` in this set):

```
      "case": "strong_wind",
      "max_abs_eig_J": 1.0029032620913882,
      "max_abs_vel_block_eig": 0.9979120108027928,
      "min_abs_vel_block_eig": 0.9979119965919381,
      "max_dt_drag_wind_jac_norm": 0.001385652851195173,
      "samples_with_abs_eig_gt_1": 22
```

The velocity-block eigenvalues stay at `0.997912`. `|λ| ≈ 1.0029` is on the full 6-state map, which includes the position integrator (eigenvalue 1) plus wind-position coupling. That number alone is not a stability conclusion.

### Perturbation growth (required before interpreting `|λ| ≈ 1.0029`)

Command: `python3 scripts/physics_audit/check_a_growth.py`  
Perturb `vx` by `1e-6` and measure `||Δstate|| / 1e-6` over 440 steps.

```
    "flat_shot": {
      "max_amplification": 16.813356259011403,
      "end_amplification": 16.813356259011403,
      "step_of_max": 439
    },
    "strong_wind": {
      "max_amplification": 15.95259806796354,
      "end_amplification": 15.95259806796354,
      "step_of_max": 439
    },
    "zero_wind": {
      "max_amplification": 16.709023676306934,
      "end_amplification": 16.709023676306934,
      "step_of_max": 439
    }
```

A 1e-6 velocity perturbation grows to about 1.7e-5 over the flight. Combined with finite trajectories in `check_a.py`, this is mild linear growth from the integrating position modes, not a blow-up.

### Cross-backend free flight

Command: `python3 scripts/physics_audit/compare_a_js.py`

```
    "flat_shot": {
    "max_abs_end_state": 6.821210263296962e-13,
    "pos_err": 7.562858801378787e-13,
```

Python compiled integrator versus NumPy, same free flight (`check_a_growth.py`):

```
    "pos_err_m": 7.562858801378787e-13,
```

WebGL2 versus JS float64 (`gpu_traj.json`): `posErrM = 0.06909579465009731`.

### Classification

- Integrator: symplectic Euler.  
- `dt * k = 0.002088 << 1`. Time constant `1/0.036 ≈ 27.78 s`.  
- Drag term: **asymptotically stable, nonstiff**.  
- Not a bug. Recommended fix: none.

Float32 issues requested by the brief: the ballistic shaders do not divide by `|v|` or take `sqrt` of speed. Near-zero launch speed `0.05` stayed finite (`check_a.py`, case `near_zero_speed`). Cancellation in `W - v` was not large enough to break the flight (`f32` drift ≤ 0.0053 m on the sampled cases).

## Check B — Rusanov + Audusse hydrostatic reconstruction

### Method

Independent NumPy implementation of Audusse et al. 2004 reconstruction:

- `h*_L = max(0, h_L + b_L - max(b_L, b_R))`
- `h*_R = max(0, h_R + b_R - max(b_L, b_R))`
- Rusanov flux on the reconstructed states
- cell corrections `g/2 (h^2 - h*^2)`

Compared with generated Python `sel_swe_step_*` and JS `sel_swe_step_*_js`, which are lowered from `src/sel/hair_trigger_ballistics.sel` lines 46–63.

Scenarios: 4000 random faces; 803 kernel rows; lake at rest on seed-12345 bathymetry, 32×32, 200 steps; wet/dry front, 80 steps; 1-D dam break, 200 cells, 8 s.  
M2 MUSCL face flux: 200 rows versus `sel_swe2_face_h_js`.  
WebGL2: 64 kernel rows in Chrome.

### Evidence

Command: `python3 scripts/physics_audit/check_b.py`

```
  "face_flux_numpy_vs_paper": {
    "n_faces": 4000,
    "max_abs": 1.1368683772161603e-13,
    "max_rel": 3.2154792908437665e-15,
    "n_abs_gt_1e-6": 0
  },
  "kernel_rows": {
    "n": 803,
    "numpy_vs_python_max_abs": 0.0,
    "numpy_vs_js_max_abs": 0.0,
    "python_vs_js_max_abs": 0.0,
    "n_numpy_vs_python_abs_gt_1e-6": 0,
    "n_numpy_vs_js_abs_gt_1e-6": 0
  },
```

Lake at rest:

```
    "numpy_max_u": 1.3356457586501689e-14,
    "python_max_u": 1.3356457586501689e-14,
    "max_abs_state_diff_numpy_vs_python": 0.0,
    "numpy_max_abs_eta_drift": 3.552713678800501e-15,
```

JS lake (`js_lake` in the same file): `"maxU": 1.3356457586501689e-14`.

Wet/dry and dam break, NumPy versus generated Python:

```
    "max_abs_state_diff_numpy_vs_python": 0.0,
```

```
    "max_abs_state_diff_numpy_vs_python": 0.0,
    "numpy_rel_L1_vs_ritter": 0.015608497430589143,
```

M2 command: `python3 scripts/physics_audit/check_m2.py`

```
  "n": 200,
  "max_abs_numpy_vs_js": 0.0,
  "n_gt_1e-6": 0
```

### float32 GPU versus float64 NumPy

CPU float64 agreement is within 1e-6 (measured 0).  
GPU float32 versus JS float64 is **not** within 1e-6 on 16 of 64 rows (`nRowsAbsGt1e6: 16`).  
The worst GPU row matched float32 NumPy with `max_abs_f32_vs_gpu: 0.0`.  
Algorithmic mismatch on CPU: none measured.  
The 1e-6 gap is float32 rounding, concentrated on near-dry `q/h`.

Recommended fix: none for the Audusse/Rusanov algebra. A dry-cell velocity policy change would be a model change and was not shown to violate Audusse 2004 on the CPU checks.

WGSL SWE kernels: **not present** in `sel2metal-ballistics-wgsl.mjs` (source search). WGSL execution: **UNVERIFIED**.

## Check C — argmin solver and `max_grad`

### What exists

There is no single argmin implementation.

| Implementation | Location | Algorithm |
|---|---|---|
| JS game solver | `src/web/browser-arena.mjs` 139–216 | start + 5×5×4 grid, then ≤16×6 pattern search; y-weight 0.35 |
| SEL port of that JS solver | `src/sel/hair_trigger_aim.sel` 51–93 | same JS algorithm |
| SEL `aim` L-BFGS | `src/sel/hair_trigger_ballistics.sel` 108–118 | unconstrained L-BFGS, y-weight 1, no terrain hit |
| Python daemon | `sel_ballistics_compiled.py` 8761–8827 | optional `sel2metal` L-BFGS, else 5×5×6 grid + 3×3×3 refine; y-weight 1; ridge penalty 160; integer outputs |
| WebGL2 GPU solver | `SEL_ARGMIN_SOLVER_FRAG`, `files/avatar/sel_ballistics_webgl.js` 18316–18366 | 48×48 elevation/azimuth grid, 20 powers; not executed as a full solve in this audit (**UNVERIFIED** numerically) |

`max_grad_tank/harvester/troop` (`hair_trigger_ballistics.sel` lines 8–10) are climb limits. They are not arguments of `solvePureSelArgminAim`.

### Evidence

Nominal JS solve (`check_c.mjs`):

```
      "name": "nominal_cross_island",
      "finite": true,
        "elDeg": 27.36,
        "azDeg": 0.89,
        "speed": 137.85,
        "missM": 0.21,
```

Coincident / short-range targets hit the elevation and speed clamps (`el` floor 10, speed floor 30 at lines 183 and 189):

```
      "name": "coincident_xy",
        "elDeg": 10,
        "speed": 30,
        "missM": 69.32,
```

`max_grad` neighbourhood sample on the default terrain (`seed=0`): 127 / 92 / 23 grid points within 0.01 of the tank / harvester / troop limits. The aim solver was not invoked with those limits because it does not take them.

Ties: the JS grid keeps the first strict improvement (`if (L < bestLoss)`, line 167). Exact-tie behaviour was not isolated as a failing case in this run (**UNVERIFIED** as a gameplay bug).

Off-by-one: `hair_trigger_aim.sel` line 55 documents candidate 0 as the start and 100 grid candidates. Not re-executed through `sel2metal` here (**UNVERIFIED**).

### Python versus JS (owner observation)

Confirmed by measurement. See finding 1.  
`sel2metal` was absent, so the Python function took the grid fallback (lines 8798–8827), not the L-BFGS branch (lines 8774–8796).  
Localhost Hair Trigger uses the JS rulebook (`arena-player.ts` 194–209; `test/hair-trigger-behavioral.test.ts` 482). The Python daemon path still calls `sel_solve_argmin_aim`.  
Intentional split / legacy daemon solver: do not treat as a JS bug.

Recommended fix: none unless the owner wants the daemon solver replaced by the JS algorithm. That would be a product decision, not a stability repair.

## Cross-backend consistency

| Quantity | `.sel` / NumPy | JS | Python generated | WebGL2 | WGSL |
|---|---|---|---|---|---|
| Free-flight 6-state, 440 steps | reference | max abs end-state 6.8e-13 vs NumPy | pos err 7.6e-13 vs NumPy | 0.069 m vs JS | **UNVERIFIED** (not executed) |
| SWE first-order step, 803 rows | reference | max abs 0 vs NumPy | max abs 0 vs NumPy | max abs 0.00514 vs JS; equals float32 NumPy | no SWE WGSL in repo |
| SWE lake at rest, 200 steps | max \|u\| 1.34e-14 | max \|u\| 1.34e-14 | max \|u\| 1.34e-14 | not run as a full GPU grid | **UNVERIFIED** |
| M2 face flux, 200 rows | vs JS max abs 0 | reference | not separately tabulated | not run | no SWE WGSL |
| Aim solve, one cross-island shot | `hair_trigger_aim.sel` not executed | 27.36°, 0.89°, 137.85, miss 0.21 m | 34°, 2°, 130, miss 12.40 m | GPU solver not executed | aim WGSL not executed |

## Fixes applied

None. No source change met the bar of a measured bug in the specified schemes:

- Drag at `dt = 0.058` is stable.  
- CPU Rusanov/Audusse matches the independent reference within 1e-6.  
- `max_grad` is not part of the aim solver.  
- The Python/JS aim disagreement is a real measured split, and the repo documents the JS solver as the game reference and the SEL port target.

## Recommended fixes (prose only; not applied)

- If daemon shots must match the browser, point `arena_daemon.py` at the JS solver or reimplement that algorithm; do not silently retune the Python grid.  
- If near-dry `q/h` of order 10^3 m/s is unacceptable for the visual ocean, raise or rethink `swe_dry` / momentum retention; that is a model choice, and CPU Audusse checks currently pass.  
- Guard `solvePureSelArgminAim` against non-finite inputs if those inputs can occur; game callers currently pass finite coordinates.  
- Do not change `dt` or the drag integrator for stability: the measurements do not show instability.

## Reproduction

See `scripts/physics_audit/README.md`. Example:

```
python3 scripts/physics_audit/check_a.py
python3 scripts/physics_audit/check_a_growth.py
python3 scripts/physics_audit/check_b.py
node scripts/physics_audit/check_c.mjs
python3 scripts/physics_audit/check_aim_backends.py
```

# Plan: 2D Navier–Stokes (shallow-water) ocean (handoff brief)

Goal: upgrade the opt-in SEL wave-PDE ocean to depth-averaged 2D Navier–Stokes (shallow-water equations) for currents, eddies, tidal flow and foam. Read `AGENTS.md` first.

## Status (2026-12-28)

**Post-M2 look fixes (after #91; the owner reported marbled bands, white sheets and the box outline on merged main).**
Not reproduced on this machine at float32 (four 10-15 min headless runs on two maps, including a desert map); the
mechanisms below were found in the code and fixed, and a half-float emulation of the solver state was measured to blow
up within a minute:
* Foam was `f*a + dt*src` with a 5 s decay and sources up to ~1.6 1/s: equilibrium far above 1, so it could saturate
  into flat white. It now relaxes toward a target capped at 0.55 (a convex update: bounded for any run length), with no
  sources in the sponge/blend band (the box outline).
* The foam/whitecap texture was sampled in a frame rotated by the local flow direction about the world origin (~1 km
  lever arm): marbled contour bands wherever the direction varies. It is now isotropic noise carried by the flow map.
* The ocean colour used the 8-bit bed (1.25 m steps) with a 15 m tint ramp: a stippled ring on shelves. It now uses a
  half-float bed in metres, low-passed for the tint and shore foam.
* Safety: a health check every 10 s (NaN, max speed > 15 m/s, > 2% of wet cells > 3 m/s) re-seeds; three failures in
  10 min turn the solver off (analytic ocean, reason in the HUD). No float32 render targets: solver off.
* Still open: the polygonal coastline at the default 129² terrain mesh (smooth at 385²).

**M2 done (second order, forcing, one continuous ocean with one velocity field, advected foam; opt-in).** Measured
2026-12-28 on one machine (Apple M3 Ultra, Chrome 159 headless, ANGLE Metal). Each page load draws a new random map, so
the GPU numbers below come from one map per run.

* **Scheme (SEL, `hair_trigger_ballistics.sel`, `swe2_*`):** MUSCL reconstruction of h, η = h + b and u = q/h with a
  generalised minmod limiter (θ = `swe_theta` = 1.3), on the same Audusse hydrostatic reconstruction; the face bed is
  η − h; the bed-slope source is g·h·(b_e − b_w) from the same limited slopes; SSP-RK2 (Heun) in time; then implicit
  quadratic bottom drag (`swe_cd` = 0.0025) and a wind stress (`swe2_drag_q`). The generator only gained FN_SPECS
  entries; regenerating left every existing output unchanged apart from the embedded SEL source string and the new
  functions.
  * **Negative result, fixed:** with the reconstruction on everywhere, a thin film beside a dry, steep bed got the full
    bed-slope force and no friction stopped it: 262 m/s in a 7.5 cm film after 500 steps (64², hump run). The
    reconstruction is now off (first order) in a direction unless the cell and both neighbours hold ≥ `swe_wet2` =
    1 cm (`swe_on`). Still, with the inviscid CPU step a 64² hump run leaves 10–31 m/s in isolated pits and thin
    films (53 m cells over 20–40 m bed steps); the page adds drag.
* **CPU checks (`test/swe-m2.test.ts`, driver `swe_checks.mjs` `step2`):**
  * Lake at rest, 3 seeds, 64², 2000 steps: max |u| 9.0e-14 / 1.0e-13 / 2.6e-13 m/s; volume change ≤ 4e-16; min h 0.
  * Mass, closed walls, 4 m hump flooding the coast, 3 seeds, 2000 steps: worst |ΔV|/V 5.5e-15 … 9.0e-15; h ≥ 0.
  * Dam break vs Ritter (h0 10 m, t 20 s). Relative L1 error and the lag of the h > 0.01 m tip behind Ritter's
    h = 0.01 m point:

    | cells | first order | second order |
    |---|---|---|
    | 200 | — | 0.0051, 47 m |
    | 400 | 0.0147, 67 m (27 cells) | 0.0025, 35 m (14 cells) |
    | 800 | — | 0.00125, 21 m |
    | 1600 | 0.0052, 45 m | 0.00062, 12 m |

    The h = 9 / 5 / 1 m levels are −0.41 / +0.25 / +0.57 cells from Ritter at 400 cells (first order: −3.2 / +1.8 /
    +2.7). L1 converges at about first order in dx (the dry front limits it), versus about 0.75 for the first-order
    scheme. The thin tip still lags 14 cells at 400 cells.
  * Generated JS = `sel2metal run` (cpu, float64) on the SEL, bit for bit: every `swe2_*` kernel, 3000 random rows
    each plus every x face of a flooding 64² state for the face kernels (7160 rows). Python = JS on 300 rows each.
* **GPU (`files/avatar/index.html`):** per substep 6 passes: x-face and z-face fluxes ((N+1)×N and N×(N+1) RGBA32F
  targets, 4 cells along each face with mirrored ghosts), then the stage update, twice. Two-ghost closed walls match
  the CPU driver. Checks with `src/scripts/swe-gpu-check.mjs`:
  * GPU vs float64 JS (same generated kernels), closed walls, live state: max |Δh| 1.6e-5 / 4.5e-5 / 5.5e-5 m after
    1 / 10 / 30 steps (256²) and 1.6e-5 / 3.8e-5 / 6.1e-5 m (512²); max |Δq| ≤ 1.6e-3 m²/s; relative mass
    difference ≤ 4e-10.
  * Mass, closed walls, 4 m hump at a coast, 2000 steps: |ΔV|/V ≤ 4.6e-10 up to step 1000 and 3.3e-7 at step 2000
    (256²; not investigated, float32); ≤ 1.5e-8 (512²). min h = 0. M1's first-order step had 2.8e-9 at 256².
  * Lake at rest, 2000 steps: max |u| 1.5e-4 m/s, max |η − η₀| 6.2e-5 m (256²); 1.6e-4 m/s, 3.8e-5 m (512²).
  * Cost: 400 substeps plus a readback took 94–96 ms at 256² and 105–107 ms at 512² (3 timings each), about
    0.25 ms per substep, nearly the same at both sizes, so still mostly per-pass overhead; GPU time is **not**
    isolated. A synchronous compile and first draw of fresh flux + step programs: 42–45 ms (3 probes each size);
    `compileAsync` of all four programs: 495–736 ms. **Not measured on a laptop iGPU or Quest.**
  * dt at 256²: 0.057–0.062 s (CFL 0.2); at 512²: 0.032 s.
* **Forcing that reaches the island (VISUAL FORCING, code constants `HT_OCEAN_*`):** a progressive tidal wave from
  18° (current 0.4 m/s, η 1.14 m over a reference depth of 80 m, period 180 s, wavelength 5.0 km, so about 245° of
  phase across the box), wind drift 3% of the 10 m wind, and a wind stress k|W|W with k = 4e-5 (about 25× realistic).
  The sponge now relaxes both η and q = h·u toward this far field, so water flows through the box.
  * Currents after 186–372 s of simulated time (`--flow`, 256², 7 snapshots, one map; wet cells with h ≥ 0.5 m inside
    1400 m): speed p50 0.19–0.29 m/s, p95 0.92–1.10 m/s, p99 1.7–2.3 m/s, max 5.4–7.8 m/s (in 0.6–5 m deep cells).
    In "straits" (wet cells with land within 6 cells on both sides along x or z; 888–971 cells): p95 1.2–2.3 m/s,
    max 4–6.9 m/s. The maxima are high for a 0.4 m/s tide; they sit in shallow channels and were not checked against
    anything.
  * Vorticity |∂v/∂x − ∂u/∂z|: p95 6.6e-3–8.3e-3 1/s, max 0.11–0.14 1/s; 2.9–4.0% of wet cells above 0.01 1/s; in
    straits p95 1.6e-2–3.0e-2 1/s. The debug view shows mostly paired shear layers along coasts and headlands; closed
    eddies being shed downstream were **not** seen clearly at 256².
* **Ring waves (test impact, isolated as the difference with an identical run without it):** a main-missile-sized
  impact (A = −6 m, R = 60 m; a visual choice) in 20.6 m of water on the outer coast, 256²: |Δη| > 5 cm reached 203 /
  274 / 417 / 699 / 1114 m at 2 / 4 / 8 / 16 / 32 s; peak |Δη| beyond 100 m 0.57–1.69 m; up to 1.3 m in cells
  shallower than 2 m (run-up). 512², 14.4 m deep: 171 / 203 / 279 / 537 / 924 m. (M1, first order: 225 m.) On screen
  the ring reads mostly as foam and a run-up; the height ring itself is faint from a high camera.
* **Real strikes:** impacts now also count when water lies within the impact radius. 5 minutes of self-play at
  256²: 40 rule-resolved impacts seen, 1 accepted (on land, water within 60 m), 0 in water. 3 minutes at 512² (a
  different, wetter map): 11 seen, 6 accepted, 0 in water.
* **Rule-positioned things on water:** none found. The water-pump nodes are placed by the view (`_htResourceNodes`),
  not by the rules (which only count pumps), so no wakes were added.
* **One continuous ocean:** the far-field bed is −64 m (the floor the height texture saturates at near the box edge)
  instead of −34 m, so shore foam and the depth tint appear only at real shores at every sea level (the old bed made
  the whole open sea "shore" on maps with sea level below about −30.6 m: the checkerboard). The solver's η and
  velocity blend into the far field over 1250–1660 m. One velocity field (solver inside, far field outside and in
  the Analytic / Wave PDE modes) drives flow-mapped detail normals, foam streak texture and their drift.
  Whitecaps use the same rule everywhere. Checked by screenshots at the map's sea level and at −40.5 m in all three
  modes (before: main at 3584476; after: this branch).
* **Foam:** a 512² half-float tracer, advected once per frame by the solver's (u, v) (semi-Lagrangian, midpoint
  velocity), decaying with a 5 s e-folding time, with sources from fast current, shear, steep converging fronts,
  swash and impacts (all strengths are visual choices).
* **Wave PDE mode did not compile on main** (`wp.z` on a `vec2` in its step shader, since it was added); fixed.
* **Frame gaps, game self-playing, auto-governor off, 30 s windows:**
  * 256², 5 min: median 16.7 ms every window; 3–9 frames > 100 ms per window; worst 517 ms; no frame > 1 s;
    `stepHairTriggerOceanSwe` never took over 25.6 ms.
  * Analytic, 5 min: median 16.7 ms; 4–7 frames > 100 ms per window; worst 367 ms; no frame > 1 s.
  * 512², 3 min: median 16.7 ms; 4–12 frames > 100 ms per window (the first window, at start-up: 12 over 100 ms,
    9 over 250 ms); worst 967 ms; no frame > 1 s; the call never took over 37.4 ms; 4.2 s of simulated time dropped.
* **Not done / not checked:** eddy viscosity (numerical diffusion only), Coriolis, a nested coastal grid, GPU timer
  queries, laptop iGPU / Quest, positivity over a full simulated day of tides, and the swell of `sel_water` still
  travels in its own fixed directions (only the detail chop follows the flow).

**M1 done (GPU solver in the page drives the sea surface, opt-in).** Settings → 🌊 Ocean (visual only) → "Shallow-water
sim (opt-in)" (or `?swe=1`; `?swe_n=512` for a finer grid, `?swe_debug=1` colours speed and height). One selector
replaces the old Wave PDE checkbox: Analytic (default) / Wave PDE / Shallow-water. Measured 2026-12-28 on one machine
(Apple M3 Ultra, Chrome 159 headless, ANGLE Metal), with `src/scripts/swe-gpu-check.mjs`:

* **What runs:** `files/avatar/index.html` (`ensureHairTriggerOceanSwe`, `stepHairTriggerOceanSwe`). The fragment
  shader calls `sel_swe_step_h/qx/qz` from the generated `SEL_SWE_GLSL`. State (h, qx, qz) is in RGBA32F ping-pong
  targets (half float only if `EXT_color_buffer_float` is missing, not tested), 256² over 3400 m (dx 13.3 m),
  closed walls as in `swe_checks.mjs`. The bed is the mesher's bathymetry (terrain plus the rules' craters), resampled
  to cell centres. A crater keeps the free surface of wet cells (a "rebed" pass); a new map or mean level re-seeds a
  lake at rest. A half-float surface texture (η − η₀, u, v, h) feeds the ocean mesh: the vertex height inside the box
  is the solver's η; the normals are the solver's slope plus 0.22× the analytic slope (sparkle only); and foam is drawn
  where |u| > 0.7 m/s.
* **Time step:** dt = 0.2·dx / (√(g·h_max) + 4 m/s), from the deepest water (≈ 157 m, so dt ≈ 0.061 s), recomputed
  when the bed or level changes. It runs in real time, so at 60 fps about 1 substep every 4 frames, with at most 4 per
  frame. The CFL number measured by readback (max `swe_wave_speed`·dt/dx) was 0.180 at all 5 checkpoints of the
  hump run (bound 0.25).
* **Sources of motion:**
  * A sponge band (1450–1700 m from the centre) relaxes the water toward the analytic surface (`sel_water` swell plus
    the regional sea level plus the visual tide), with the same attenuation the old ocean draws there.
  * Missile impacts the rules resolved (the end of `board.last_arc`, and the `hit` of each salvo warhead that was not
    intercepted) that land in water displace it by a zero-net-volume A(1 − r²/R²)e^{−r²/R²}, with A = −6 m and
    R = 45 m. These are visual choices: the rules' craters are 3–16 m, below one cell.
* **GPU = generated JS (float64), closed walls, from a live state, 256²:** max |Δh| 7.6e-6 / 3.2e-5 / 5.7e-5 m after
  1 / 10 / 50 steps; max |Δq| 1.9e-3 m²/s; relative mass difference ≤ 6.7e-10. At 512² the max |Δh| was ≤ 9.8e-5 m.
* **Mass, closed walls, 4 m hump at a coast, 2000 steps:** |ΔV|/V ≤ 2.8e-9 (256²) and ≤ 1.2e-11 (512²), measured at
  5 checkpoints. min h = 0.
* **Lake at rest on the GPU, 2000 steps:** max |u| 5.7e-5 m/s, max |η − η₀| 2.0e-5 m (256²). For comparison the
  float64 CPU gave ~1e-13 m/s: this is float32 rounding.
* **Cost:**
  * Wall time of 400 substeps plus 2 full readbacks was 15–24 ms at 256² (3 page loads × 3 timings) and 17–19 ms at 512², about 0.04 ms per
    substep. The same at both sizes, so this is per-pass overhead: GPU time per substep was **not** isolated (there
    is no timer query) and is below that.
  * A synchronous compile and first draw of a fresh copy of the step program took 14–16 ms (3 probes); ANGLE/Metal
    may cache. `compileAsync` of both programs resolved 370–500 ms after enabling.
  * **Not measured on a laptop iGPU or Quest.**
* **Frame gaps, game self-playing:**
  * 5 minutes with the solver on: median 16.7 ms; ≤ 6 hitches > 100 ms per 30 s window; one 3.27 s frame in minute 2,
    cause not identified.
  * 5 minutes with it off: no frame over 175 ms.
  * A second 3-minute run with it on, with `stepHairTriggerOceanSwe` timed: the call never took over 15.6 ms; worst
    frame 287 ms; no multi-second frame.
  * 2 × 20 s start-ups each way: worst frame 354–396 ms on vs 389–402 ms off.
* **Negative results:**
  * **First-order smearing is strong.** A strike in 17 m deep water: |Δη| at r > 100 m was 0.28–0.6 m during the first
    16 s (256²) and 0.3–1.1 m (512²); the disturbance (|Δη| > 5 cm) only reached 225 m. On screen it reads as a foam
    patch and a short run-up at the nearby shore for about 5 s, not a crisp ring. MUSCL (M3) is the fix to try.
  * **The swell from the edges barely reaches the island:** after 40 s, η − η₀ inside 1400 m stayed within
    −0.28…+0.09 m and |u| < 0.3 m/s. The simulated sea is calmer than the analytic one.
  * **Real strikes rarely land in water:** in 5 minutes of self-play, 35 rule-resolved impacts, 0 in water. In
    3 minutes, 22, 0 in water. So in normal play the solver mostly shows the boundary swell and tide.
  * No wakes: nothing the rules move travels on water.
* Bugs found and fixed while measuring:
  * The rebed pass left its render target bound, so the main scene drew into the state texture.
  * Re-seeding from a stale `u_waterOffset` reset the sea every ~6.5 s.

**M0 done (SEL kernels + CPU checks, no rendering).**

* SEL, in `hair_trigger_ballistics.sel`: `swe_step_h`, `swe_step_qx`, `swe_step_qz` (one explicit step of a cell from
  its 4 neighbours, 21 scalar arguments, one function per component) and `swe_wave_speed` (for the CFL time step),
  built from the face fluxes `swe_flux_h`, `swe_flux_qn_l/_r`, `swe_flux_qt`. Option A, first order: Rusanov flux on
  the Audusse hydrostatic reconstruction; dry cells (h < `swe_dry` = 1e-3 m) carry no velocity. Closed walls are a
  mirrored neighbour. **Not in M0:** friction, viscosity, wind stress, Coriolis, tide boundary, MUSCL.
* Generated into `files/avatar/sel_ballistics_webgl.js` (JS, plus GLSL in a separate `SEL_SWE_GLSL`, so the
  trajectory/aim GLSL is unchanged) and `sel_ballistics_compiled.py`. The compile script's emitters gained `Abs` and
  `MaxElem`. The GLSL has not yet been compiled by a GPU driver (that is M1).
* Positivity needs CFL ≤ 0.25 for this 2-D unsplit step (each face can drain dt/dx·a·h), not the 1-D 0.45 above.
* Checks (`test/swe-m0.test.ts`, driver `src/training/swe_checks.mjs`):
  * Lake at rest, real terrain, 3 seeds (sea level 2.88, −27.03, −22.39 m), 64² over 3400 m, 10⁴ steps: max |u|
    4.4e-14 / 4.6e-14 / 3.4e-13 m/s (threshold 1e-10), volume change 0, min h 0.
  * Mass, closed walls, a 4 m hump flooding the coast, 3 seeds, 2000 steps: worst |ΔV|/V 5.6e-15 … 9.5e-15
    (threshold 1e-12); h ≥ 0 on every step.
  * Dam break on a dry bed vs Ritter (400 cells, dx 2.5 m, h0 10 m, t 20 s): the h = 9 / 5 / 1 m levels are
    −3.2 / +1.8 / +2.7 cells from Ritter; relative L1 error 0.0147 (0.0052 at 1600 cells). **The thin tip lags:**
    h > 0.01 m reaches 810 m, Ritter has it at 877 m (27 cells, 67 m; 45 m at 1600 cells). That is first-order
    Rusanov smearing a film under 1% of h0, not "within a few cells". A plain 1-D Rusanov written separately gives the
    same front positions; a quick 1-D HLL with dry-front speeds (not in this repo) moved it only to 832 m. A
    2nd-order (MUSCL) step is the likely fix if the visual front looks too slow.
  * The generated JS equals `sel2metal run` (cpu, float64) on the SEL source, bit for bit, on 7096 rows (3000 random
    incl. dry and near-dry cells, plus every cell of a flooding state); the generated Python equals the JS on 500 rows.
  * Rules isolation: `browser-arena.mjs`, `hair_trigger_rules.sel`, `hair_trigger_aim.sel` contain no `swe_`
    reference; the SEL rules diff still passes.
* The WGSL toolchain blocker below is resolved: sel2metal main has `emit --target wgsl`.

## Scope and the rule that bounds it

The ocean simulation is **visual only**. It must never feed the rules: nothing in `src/web/browser-arena.mjs` or
`src/sel/hair_trigger_rules.sel` may read it.

AGENTS.md §2 says the 3D view shows only what the rules resolved. Water motion is scenery, like grass, and must stay
that way. Specifically:

* Currents must not move units or structures.
* Flooding must not change what counts as land.
* Debris must not change hits or damage.

The rules keep using the mean regional sea level (`w.sea_level`, `HT_SEA`). The UI label for the ocean says
"visual only".

## Today (checked 2026-12-28, origin/main)

* `src/sel/hair_trigger_ballistics.sel`:
  * `pde_c2(depth) = g·0.5·(depth + sqrt(depth² + 0.01))`, a smooth positive wave speed², and
  * `pde_wave_step(...)`, a leapfrog step of the linear wave equation ∂ₜₜη = ∇·(c²∇η) − γ∂ₜη + F (5-point stencil,
    face-averaged c²).
* `files/avatar/index.html` (`ensureHairTriggerOceanPde`, around line 5450):
  * Grid: `HT_PDE_N = 256` over `HT_WORLD_SPAN = 3400 m`, so Δx ≈ 13.3 m.
  * Two `HalfFloatType` render targets ping-pong. `u_dtPde = 0.22` (simulation time units per step), `u_damp = 0.0045`
    plus a sponge layer at the edges.
  * Seeded from the analytic `sel_water`, and forced by wind.
  * The step is GLSL generated from the SEL. The surface height is applied through `u_seaLevel` and `u_waterOffset`,
    which since #50 include the regional sea level and the tide.
* This ocean is a single scalar η field. It has no velocity, so there are no currents, eddies or advection.

## Target model: depth-averaged 2D Navier–Stokes (the shallow-water equations, SWE)

The SWE are the incompressible Navier–Stokes equations integrated over depth, under the hydrostatic assumption. The
viscous term ∇·(ν h ∇u) below is the depth-averaged Navier–Stokes viscous stress.

State per cell: water depth h, and the momenta hu and hv. Bed elevation b(x, z) comes from `terrain_seeded`.
Surface η = b + h.

```
∂t h  + ∂x(hu) + ∂z(hv) = 0
∂t hu + ∂x(hu²/h + g h²/2) + ∂z(huv/h) = −g h ∂x b + f·hv − C_f |u| u + ∇·(ν h ∇u) + τ_wind,x
∂t hv + ∂x(huv/h) + ∂z(hv²/h + g h²/2) = −g h ∂z b − f·hu − C_f |u| v + ∇·(ν h ∇v) + τ_wind,z
```

The terms:

* **Coriolis f:** optional. At about 3 km scale it is cosmetic; default 0.
* **Bottom friction:** Manning or quadratic, `C_f = g n² / h^{1/3}`.
* **Eddy viscosity ν:** constant or Smagorinsky.
* **Wind stress:** taken from the SEL wind field (`wx`, `wz`) at about 10 m height.
* **Tide forcing:** the open-boundary surface level is set to `η_bc(t) = sea_level + HT_TIDE_AMPLITUDE·cos(2π(dayPhase − 0.5))`.
  This is the same formula as the view's `htTideOffset`, so tidal currents flow through straits and around
  headlands. Because it only ever comes from the mean `sea_level` plus the visual tide, rule logic is unchanged.

## Numerical scheme

Requirements: stable at the frame's dt, positivity-preserving (h ≥ 0), and able to handle wetting and drying at
the coast.

| option | pros | cons |
|---|---|---|
| **A. Finite volume, HLL/Rusanov flux, hydrostatic reconstruction (Audusse et al.)**, explicit, 2nd-order MUSCL optional | conservative, well-balanced (a lake at rest stays at rest), robust wetting/drying, standard | CFL-limited: Δt ≤ C·Δx / (|u| + √(gh)) |
| B. Semi-Lagrangian advection + implicit or Jacobi pressure (gravity-wave) step | large stable Δt, cheap advection | not conservative (mass drifts); a Jacobi pressure solve is several passes per frame; coastline handling is harder |
| C. Keep the linear wave PDE and add a separate flow field for foam only | smallest change | no real currents or eddies; does not meet the goal |

**Recommendation: A.**

* CFL check: for h_max ≈ 160 m (deepest sea after the coastline plan), √(gh) ≈ 40 m/s. At Δx = 13.3 m and C = 0.45
  that gives Δt ≤ 0.15 s.
* At 60 fps (16.7 ms frames) that is about 1 substep per frame in real time.
* For livelier visuals the simulation can run sped up (e.g. 2-4 substeps per frame), still inside the CFL limit.
* The step is clamped to the CFL Δt computed from a max-reduction every N frames, or conservatively from h_max.
* With dry cells (h < ε = 1e-3 m), velocities are zeroed and fluxes go through the hydrostatic reconstruction.

## Grid and texture layout

* Keep 256² over 3400 m. Try 512² only after profiling.
* State texture: RGBA16F holding (h, hu, hv, foam/debris scalar). Note: half precision gives about 3 significant
  digits.
  * h up to 160 m, so the resolution there is about 0.1 m. That is fine for visuals, but small tidal η changes
    (0.6 m) at depth are close to fp16 resolution.
  * **Prefer RGBA32F** where `EXT_color_buffer_float` is available, and fall back to 16F with a perturbation form:
    store h' = h − h_rest(b, sea_level) in place of h.
* Bed b is static per map: a second texture (R16F/R32F) baked from `terrain_seeded` when the map changes. Craters
  may update it, visually only.
* Ping-pong two state targets. One pass per substep: the flux and update are fused in one fragment shader that reads
  the 4 neighbours (plus 8 for MUSCL).

## SEL formulation and toolchain

* Write the per-cell update as SEL functions in `hair_trigger_ballistics.sel`, the way `pde_wave_step` is written
  today:
  * `swe_flux_x(hL, huL, hvL, hR, huR, hvR, bL, bR) -> (Fh, Fhu, Fhv)` and the z version;
  * `swe_update(...)`;
  * `swe_friction(...)`.

  These are pure pointwise and stencil functions with no recurrences, so they lower the same way.
* **Vector returns:** if SEL or sel2metal can't return a 3-tuple from a function, emit three scalar functions, or
  pack the results (the GLSL emitter already flattens to 3-address SSA).
* **Toolchain blocker (same as the island coastline):** regenerating the GLSL, JS, WGSL and Python outputs needs
  `src/scripts/compile_sel_to_webgl.py` with a sel2metal that supports `emit … --target wgsl`.
  * The local checkout `17c752f` doesn't have it; sel2metal `origin/main` (from `720e619` on) does.
  * The sel2metal agent owns that dependency (see `HAIR_TRIGGER_ISLAND_COASTLINE_PLAN.md`, sel2metal PR #84).
  * Generated `.py` files change only through the compiler (the owner's no-Python-edits rule).
* **Not reusable:** sel2metal's `examples/stokes` and `examples/vortex` are **steady-state argmin solves**, not
  time-steppers. They don't give an explicit, CFL-limited, frame-by-frame integrator. The SWE step is a new
  pointwise or stencil kernel, not an `@[...]` minimisation.
* **Optional SEL check:** a small SEL `run` program steps a 64² dam-break and is compared against the JS/GLSL step
  on the CPU backend (to float64 rounding, as in `sel_rules_diff`), so the generated shader matches the SEL source.

## Wetting/drying and the coastline

* The wet/dry front follows the bed b. Once the island coastline lands (branch `feat/island-coastline`, sel2metal
  PR #84), the deeper falloff gives real beaches and shelves.
* Cells with b > η_bc + 2 m are permanently dry, and are skipped through a static mask texture.
* Tide (±0.6 m) floods and drains the intertidal band visually. The rules don't see this: their margin
  (`HT_PLACE.seaMargin` = 3 m) is larger than the tide amplitude.

## Rendering hooks

* **Surface:** η = b + h drives the ocean mesh. The detail waves from the analytic `sel_water` are kept as high
  frequencies on top. Normals come from central differences of η, plus the analytic wave gradients.
* **Flow-mapped textures:** sample the normal/foam detail textures with two phase-offset flow maps from u = hu/h
  (standard flow mapping), so the surface visibly drifts with the currents.
* **Foam and debris:** an advected scalar in channel A, with sources at breaking (|∇·u| large, or Froude number
  near 1), at the shoreline, and behind headlands. It decays over time.
* **Colour:** shallow/deep colour taken from h, not from the static depth (so tidal flats change colour).

## Performance budget

* AGENTS.md: about 100 ms hitches are fine; multi-second freezes are not. The target is under 1.5 ms of GPU time
  per substep at 256² on a laptop iGPU.
* Keep it opt-in, behind the existing physics toggle; the default stays the analytic `sel_water`.
* No CPU readback in the frame loop. The CFL max-reduction runs on the GPU (mip-chain max), or a conservative
  Δt is used.
* Profile with the existing frame-gap meter (`recordHairTriggerFrameGap`) and a Chrome performance trace before and
  after. Also record substeps per frame and GPU time.

## Verification

1. **Conservation:** total mass Σh·Δx² stays constant to fp tolerance with closed boundaries (no tide, no sponge).
   Measured on GPU readback in a test page, and in the SEL CPU reference run.
2. **Well-balanced:** a lake at rest over the real terrain (u = 0, flat η) stays at rest over 10⁴ steps (max |u| below a
   threshold).
3. **Dam-break:** a 1-D dam break against the Ritter analytic solution, front position within a few cells.
4. **Positivity:** h ≥ 0 everywhere over a full simulated day of tides.
5. **Rules isolation:** a test asserts that `browser-arena.mjs` and `hair_trigger_rules.sel` have no reference to
   the SWE state, and that `sel-rules-diff` is unchanged.
6. **Visual:** check in the browser at the lowest and highest regional sea levels and at high and low tide: eddies
   behind headlands, tidal flow in straits, no checkerboarding, no blow-ups at the coast. Record what was looked at,
   honestly.
7. **Frame timing:** the frame-gap meter shows no new hitches above about 100 ms, measured over 5 minutes.

## Milestones

1. **M0:** the SEL kernels plus the CPU SEL dam-break and lake-at-rest checks (no rendering).
2. **M1:** regenerate the GLSL once WGSL emit is available. Swap the linear PDE pass for the SWE pass behind a flag,
   with h and u visualised in a debug view.
3. **M2:** tide boundary forcing and wind stress; check the tidal currents.
4. **M3:** rendering (normals, flow-mapped detail, foam/debris advection, depth colour).
5. **M4:** wetting/drying polish with the island coastline; performance pass; make the toggle the default only if the
   frame budget holds on the target hardware.

## Risks

* **fp16 precision** at depth: prefer 32F or the perturbation form.
* **CFL at fast-forward speeds:** clamp the substeps.
* **Coastline instabilities:** hydrostatic reconstruction plus a dry threshold.
* **WGSL-emit dependency** blocks the regeneration step.
* **Scope creep into gameplay:** forbidden by AGENTS.md §2; enforced by the isolation test.

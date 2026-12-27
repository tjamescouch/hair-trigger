# Hair Trigger

![Hair Trigger — 2.8km Tropical Archipelago, 26km Dispersive Gravity-Wave Ocean, Ballistic Warhead Arc & Dual 3D Agent Eyes](files/images/01_hair_trigger_island_cities.png)

**Live Browser & Meta Quest WebXR Demo (Static WebGPU):** [**https://tjamescouch.github.io/hair-trigger/**](https://tjamescouch.github.io/hair-trigger/)

**Hair Trigger** is an experimental 3D Selection Calculus (`.sel`) physics, ballistic warfare, resource-harvesting RTS, and Red Hotline diplomacy testbed running in the browser on WebGL2, WebXR, and WebGPU alongside the **BabyTalk / Lily** transformer checkpoints.

> **Transparency Note:** The physics, analytical derivatives, dispersive wave modes, and WebGL2/WebGPU compilation pipeline work end-to-end today; the language model is currently best understood as an **option-scoring & free-form narrator prototype** rather than a self-sufficient end-to-end RL commander. See [**Known Limitations & Fix Roadmap**](#known-limitations--fix-roadmap) below for an explicit list of current shortcomings.

| West Fortress RTS, 7,200 3D Grass Tufts & C&C Harvesters | Red-Rock Badlands, Human Commander Mode & System Settings |
| :---: | :---: |
| ![West Fortress, 7,200 Wind-Swaying 3D Grass Tufts, Refinery, Harvesters & City Spires](files/images/02_hair_trigger_west_fortress_rts.png) | ![Red-Rock Badlands Biome, Human Commander Mode & System Settings](files/images/03_hair_trigger_coop_and_settings.png) |

## What Works Today (Selection Calculus & 3D Engine)

- **Compiled Selection Calculus Physics ([`src/sel/hair_trigger_ballistics.sel`](src/sel/hair_trigger_ballistics.sel)):**
  - Single `.sel` math specification compiled ahead-of-time via [`src/scripts/compile_sel_to_webgl.py`](src/scripts/compile_sel_to_webgl.py) into WebGL2 `#version 300 es` shaders, JavaScript, and Python.
  - **Analytical Terrain Slope Gradients (`'[x]`, `'[z]`):** Symbolic partial derivatives enforce per-unit climb caps so Heavy Battle Tanks (`0.44` max grade) contour around valley passes, Tracked Harvesters (`0.60`) skirt cliffs, and Infantry Troopers (`1.15`) climb steep ridges.
  - **3D Wind-Field Ballistics & `argmin` Firing Solver:** Coupled 3D RK4 projectile integration through altitude-sheared valley crosswinds (`wx, wy, wz`), plus a symbolic `argmin` L-BFGS trajectory solver in the `.sel` / Python engine.
  - **7-Mode Dispersive Gravity-Wave Ocean (`ω = √(gk)`):** 26 km radially graded ocean surface evaluated per pixel from 7 golden-angle Stokes-steepened gravity-wave modes obeying deep-water dispersion `ω(k) = √(g|k|) + k · U_wind` and symbolic surface normal derivatives (`water_grad_x`, `water_grad_z`).
- **Procedural 2.8 km Biomes, Harvestable 3D Timber Forests & Combined-Arms RTS:**
  - **6 Procedural MIT Biomes (`🎲 Biome`):** Emerald Rainforest, Tropical Archipelago, Red-Rock Badlands, Obsidian Caldera, Glacial Fjord, and Martian Canyon — with procedural FBM diffuse/bump textures, volumetric skyboxes, 7,200 wind-swaying GPU-instanced grass tufts, 84 city spires, 8 harvestable 3D forest timber groves (`🪵` Wood -> persistent tree stumps & regrowth), and crystal ore basins (`⛏` Ore).
  - **WebXR & Desktop FPV Quad-Rotor Drone (`🥽 Drone VR` / `🚁 Drone`):** Fly a physical quad-rotor buffered by the live 3D Selection Calculus wind field, rally friendly units with a laser target designator, or fire kinetic micro-strikes.
  - **Fused Single-Submit WebGPU Transformer & 24 MB Sharded Browser Cache:** Runs `85M` to `1.61B` fp16 `.npz` checkpoints client-side in WebGPU (1 `queue.submit` per token across all layers), caching multi-gigabyte checkpoints locally in 24 MB disk shards (`⚙️ Settings -> Model & Checkpoint`).

## Known Limitations & Fix Roadmap

The items below are **not yet where they need to be** and are actively being reworked:

1. **Transformer Command Loop (`src/web/browser-arena.mjs`):**
   - Unmatched text/gibberish no longer falls through to an auto-aimed launch (it is rejected as `invalid_order` with `-10 pts` and zero missiles fired), and valid missile strike orders now invoke the 3D crosswind `solvePureSelArgminAim` optimizer (`test/hair-trigger-behavioral.test.ts`). However, valid tactical commands are still parsed from free-form text via keyword matching with shaped per-turn points rather than an end-to-end discrete policy head trained purely on zero-sum terminal match outcomes.
   - *Planned Fix:* Move to an explicit discrete action head / structured token grammar graded strictly on zero-sum terminal outcomes (HP, city survival, ratified treaties).
2. **Corpus Cleanliness After Removing Hand-Patched Sampler Masks (`src/web/webgpu-bpe-engine.mjs` & `kindera_server.py`):**
   - All hardcoded `-30` (`cry/tears/sob`) and `-22` (step-0 `who/why`) token logit masks have been removed (`test/hair-trigger-behavioral.test.ts`) so sampling and benchmarks reflect raw model probabilities. Until the scrubbed-corpus SFT/GRPO Gen-2 checkpoints replace the legacy weights, raw sampling on Gen-1 checkpoints can still surface pretraining stage-play or OASST2 drift.
   - *Planned Fix:* Complete the scrubbed-corpus SFT + Phase-2 GRPO pass and validate clean raw transcripts.
3. **Near-Zero Visual Projection Weights (`vision0.Wv`):**
   - While Dual-Eye `96 × 96` first-person camera renders feed `vision0.Wv` in Layer 0, the currently published checkpoints leave `vision0.Wv` near its small initialization scale (`~0.09` Frobenius norm on 382M, `~1e-4` RMS) without a verified blank-eye vs. live-eye behavioral difference.
   - *Planned Fix:* Train contrastive live-retina vs. blanked-retina grounding onto the clean checkpoints and publish a `vision live` vs. `vision zeroed` ablation table.
4. **Inherited ~33k-Line Kindera Runtime & String-Match Tests (`src/`, `test/`):**
   - Hair Trigger was extracted from `kindera` and still carries ~33k lines of unrelated runtime modules (Zork Z-machine, 33 other TextArena minigames, TUI, virtual memory), and several tests in `test/hair-trigger.test.ts` check source substrings in `files/avatar/index.html` rather than behavioral physics/policy invariants on the built `files/web/index.html` bundle.
   - *Planned Fix:* Prune `hair-trigger` down to a standalone physics + RTS + WebGPU codebase and replace substring assertions with numerical physics & headless episode tests.
5. **No Published Empirical Transcripts or Calibrated Baseline Table Yet:**
   - The HUD's Elo readout currently tracks shaped single-turn curriculum scores rather than calibrated head-to-head Elo against external baselines.
   - *Planned Fix:* Publish unedited model transcripts alongside multi-episode win/treaty/survival tables against random and heuristic commanders.

## Repository Layout

- [`.github/`](.github/) — CI and GitHub Pages static WebGPU deployment workflows.
- [`src/`](src/) — Pure-SEL terrain/ocean/ballistics equations ([`src/sel/hair_trigger_ballistics.sel`](src/sel/hair_trigger_ballistics.sel)), `.sel -> WebGL2` compiler, WebGPU BPE engine ([`src/web/`](src/web/)), and local Blue-Green hot-reload server ([`src/scripts/blue-green-serve.mjs`](src/scripts/blue-green-serve.mjs)).
- [`files/`](files/) — 3D WebGL2/VRM viewport template (`files/avatar/`), built static WebGPU bundle (`files/web/`), procedural biome assets, and screenshots.
- [`test/`](test/) — Automated test suites (`npm test` inside `src/`).

## Run Locally

```bash
cd src
npm install
npm run build
npm run build:web
npm test

# Launch on http://localhost:5174 with automatic Blue-Green hot-swap:
node scripts/blue-green-serve.mjs 5174
```

## License

MIT.

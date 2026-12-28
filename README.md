# Hair Trigger

![Hair Trigger — 2.8km Caldera Archipelago, Distant Wispy Horizon Mountains, 3D Wind Streamlines, Non-Parabolic Ballistic Arc & Dual Commander Thought/Speech Bubbles](files/images/01_hair_trigger_island_cities.png)

**Live Browser & Meta Quest 360° WebXR Demo (Static WebGPU):** [**https://tjamescouch.github.io/hair-trigger/**](https://tjamescouch.github.io/hair-trigger/)

**Hair Trigger** is an experimental 3D Selection Calculus (`.sel`) physics, wind-sheared ballistic warfare, freshwater/timber/ore RTS, and Red Hotline diplomacy testbed running in the browser on WebGL2, WebXR, and WebGPU alongside the **BabyTalk / Lily** transformer checkpoints.

> **Transparency Note:** The Selection Calculus physics, analytical terrain/wave derivatives, 2D shallow-water wave PDE, ABM shrapnel fallout, and WebGL2/WebGPU compilation pipeline work end-to-end today; every commander `💭 THINKING` and `💬 SAYING` bubble displays **100% raw, unedited neural token output** with zero pre-written fallback templates or hand-patched logit masks. The language model is currently best understood as an **honest raw-weights tactical narrator & command prototype** under active SFT/GRPO alignment rather than a finished RL commander. See [**Known Limitations & Fix Roadmap**](#known-limitations--fix-roadmap) below.

| Emerald Rainforest RTS, 7,200 3D Grass Tufts, C&C Harvesters & Water Pond | Unified `⚙️ System Settings`, Opt-In Ultra Physics & Unobscured Floating `File ▾` |
| :---: | :---: |
| ![Emerald Rainforest Ridge, 5m Commander VRM, 7,200 Wind-Swaying 3D Grass Tufts, Harvesters, Timber Forest & Water Station](files/images/02_hair_trigger_west_fortress_rts.png) | ![Glacial Fjord 385x385 Mesh, System Settings Motif, Opt-In Physics & Floating File Menu](files/images/03_hair_trigger_coop_and_settings.png) |

## What Works Today (Selection Calculus, Opt-In Physics & WebGPU Worker)

- **Compiled Selection Calculus Physics ([`src/sel/hair_trigger_ballistics.sel`](src/sel/hair_trigger_ballistics.sel)):**
  - Single `.sel` math specification compiled through the native **`sel2metal`** C++20 compiler (`sel2metal ir`, `autodiff.cpp`, `emit --target wgsl`, `run`) and **`python -m sel compile`** (`sel.compiler.compile_file`) via [`src/scripts/compile_sel_to_webgl.py`](src/scripts/compile_sel_to_webgl.py) into WebGPU WGSL ([`src/web/shaders/sel2metal-ballistics-wgsl.mjs`](src/web/shaders/sel2metal-ballistics-wgsl.mjs)), WebGL2 `#version 300 es` flat SSA shaders, JavaScript, and Python ([`src/python/textarena/hair_trigger_sel_program.py`](src/python/textarena/hair_trigger_sel_program.py)).
  - **Non-Parabolic 3D Wind-Field Ballistics & `argmin` Firing Solver:** Coupled 3D Euler projectile integration (`dt = 0.058 s`, `H = 440`) through altitude-sheared, swirling valley crosswinds (`wx, wy, wz`) bends ballistic trajectories visibly out of a flat vertical parabola; valid missile orders solve crosswind lead & elevation via `solvePureSelArgminAim` (`1.2 m` miss across `1.16 km` under `W = (3.5, 0, -2.5) m/s, swirl = 2.2`, vs. **`99.1 m` miss** for an identical full-range solver that ignores wind).
  - **ABM Mid-Air Intercepts with Wind-Drifted Shrapnel Fallout:** Intercepting an inbound warhead shatters it aloft into **32 superheated shrapnel fragments** advected through the live 3D `.sel` wind vector field (`simulateAbmInterceptShrapnelFallout`), sparing a direct thermobaric crater while still raining downwind collateral damage onto city blocks, tanks, harvesters, and water pumps underneath.
  - **Analytical Terrain Slope Gradients (`'[x]`, `'[z]`):** Symbolic partial derivatives enforce per-unit climb caps so Heavy Battle Tanks (`0.44` max grade) contour around valley passes, Tracked Harvesters (`0.60`) skirt cliffs, and Infantry Troopers (`1.15`) climb steep ridges.
  - **7-Mode Dispersive Ocean (`ω = √(gk)`) & Opt-In 2D Shallow-Water Wave PDE:** 26 km radially graded ocean obeying deep-water dispersion `ω(k) = √(g|k|) + k · U_wind`, encircled by **360° single-sheet wispy horizon mountain panoramas (`6.4 km` & `11.2 km`) and three wind-drifted atmospheric sea-mist curtains**, plus an opt-in `256 × 256` WebGL2 ping-pong **2D Shallow-Water Wave PDE** (`∂_tt η = ∇·(gh∇η) − γ∂_t η + F`) compiled directly from `.sel`.
- **Lean 60 FPS Laptop Default, Opt-In Ultra Physics & Dynamic `<38 FPS` Auto-Governor:**
  - **Progressive `C¹` Island-Graded Heightmap ([`src/web/progressive-heightmap.mjs`](src/web/progressive-heightmap.mjs)):** Mounts an instant `65 × 65` mesh in `< 3 ms` on frame 0 and refines across animation frames (`65 → 129` Fast Default, `257` Balanced, `385` Ultra `5.4 m` ridge resolution) while preserving impact craters.
  - **Opt-In Heavy Visuals (`⚙️ Settings -> 🔬 Physics, World & View`):** Expensive visual eye-candy (2D Wave PDE FBOs, 7,200 instanced swaying grass tufts, 1,100 3D wind streamlines, 96 bouncing blast boulders, per-pixel ocean derivatives, and Retina `2×` soft shadows) defaults **OFF** for smooth laptop frame rates and can be enabled with one click—backed by an automatic **`< 38 FPS` Frame-Time Governor** that dynamically sheds heavy effects if frame times dip.
  - **🌗 Day/Night Cycle (`⚙️ Settings -> 🔬 Physics, World & View`, on by default):** ~6-minute day (Off/Slow/Normal/Fast) with a moving sun, warm sunrise/sunset, a blue-lit readable night (~40% brightness), stars and glowing city lights—purely visual, it never changes game rules or outcomes.
  - **Off-Thread Web Worker LLM & GPU Frame Pacing ([`src/web/llm-worker.mjs`](src/web/llm-worker.mjs)):** Runs WebGPU `queue.submit()` dispatches, `.npz` unpacking, and CPU-f32 fallback GEMMs inside a dedicated Web Worker with inter-token GPU frame pacing so 3D rendering stays smooth while commanders think and stream tokens live.
- **Freshwater (`💧`), Timber (`🪵`) & Ore (`⛏`) Siege RTS + Full 360° Meta Quest WebXR:**
  - **Three-Resource Combined-Arms Economy:** Tracked harvesters gather crystal ore, fell regrowing 3D timber forests, and haul freshwater from coastal desalination pumping stations; severing or blockading enemy water pumps triggers dehydration attrition across cities and garrisons.
  - **Full 360° Meta Quest / Horizon OS WebXR (`🥽 Enter 360° Quest VR`):** Opaque `28 km` stereo clip range (`depthFar: 28000`), automatic `0 MB` `1.87M` instant-model selection on headset browsers, and a lightweight `72/90 Hz` stereo profile for quad-rotor FPV drone flight.
  - **Unified `⚙️ System Settings`, Custom Hugging Face Repo Modal & 24 MB Sharded Disk Cache:** Stream any `owner/repo`, `owner/repo@branch`, Hugging Face link, or `.npz` URL into WebGPU with persistent 24 MB browser disk-shard caching and an unobscured floating `File ▾` menu.

## Known Limitations & Fix Roadmap

The items below are **documented honestly** and remain under active work:

1. **Symmetric State-Grounded Zero-Sum Loop & Baseline Probe (`src/web/browser-arena.mjs`, `src/web/webgpu-bpe-engine.mjs`):**
   - Both West and East now receive full compact board state (`HP, ammo, ABM, ore, water, pumps, tanks, troops, DEFCON, last enemy move`), West's words drive West's physical actions on seeded terrain, `generateThoughtAndReply` causally conditions Stage-2 speech on Stage-1 thought with zero canned empty-thought fallbacks, command parsing is negation-aware (`[ACTION: ...]` + clause negation), HP floors are removed (`0 HP` = genuine defeat), `cut_water` requires ammo + `<24 m` ballistic hit, and treaties require bilateral reciprocity.
   - **40-Episode Zero-Sum Policy Probe (`runHairTriggerPolicyProbe` vs. State-Aware West, 16 rounds, first mover alternates each episode, direct hits deal 8-22 HP):**
     | East Policy | Win Rate | Loss Rate | Avg HP Diff | Avg Shaped Reward | KO For / Against |
     |---|---:|---:|---:|---:|---:|
     | State-Aware Reference (mirror match) | 50.0% | 50.0% | -1.9 | +155.0 | 20 / 20 |
     | Shuffled-State Ablation | 10.0% | 90.0% | -35.7 | +88.7 | 4 / 28 |
     | Uniform Random | 0.0% | 100.0% | -82.8 | +84.0 | 0 / 40 |
     | Always-Treaty | 0.0% | 100.0% | -100.0 | -51.0 | 0 / 40 |
   - *Caveat:* the per-turn shaped reward is not aligned with winning (Uniform Random earns +84 while losing every match), so RL should use the match outcome / HP difference as its reward, not the per-action points.
   - *Trained checkpoints (free-text orders, 8 matches each, earlier 57-HP damage):* Gen-3 85M produced 0% valid orders (chat-assistant questions) and Gen-1 85M 37.5% (accidental keyword matches); both lost every match. Neither checkpoint has been trained on board-state -> order data yet.
2. **Ongoing Gen-3 Conversational & Tactical Weight Alignment:**
   - All hardcoded `-30` (`cry/tears/sob`) and `-22` (`who/why`) sampler logit masks and live `hair_trigger` online weight mutations have been removed. We also fixed a `141%` stride-vs-block-half downscale indexing bug in the HyperClone Zigzag distillation script; clean Gen-3 Zigzag (`85M → 382M → 1.61B → 382M → 85M`) checkpoints are currently training before updating the Hugging Face repositories.
3. **Near-Zero Visual Projection Weights (`vision0.Wv`):**
   - Dual-Eye `96 × 96` non-blocking WebGL2 PBO first-person renders project into `vision0.Wv`, but published checkpoints still have near-zero `vision0.Wv` norm (`~1e-4` RMS) pending contrastive live-eye vs. blank-eye grounding and an explicit vision ablation table.
4. **Calibrated Baseline Win-Rate & Elo Table Pending:**
   - Over 28,000 lines of legacy Kindera/Zork/TUI runtime code have been pruned and 38 behavioral/physics tests now verify numerical SEL ballistics, Wave PDE dispersion, progressive meshing, water siege, ABM shrapnel wind drift, and raw-token preservation; calibrated multi-episode win-rate tables against heuristic baselines will accompany the Gen-3 checkpoint release.
5. **"Sleep & Learn" Is Opt-In and Unmeasured (browser build only):**
   - *Default:* no in-game weight updates on Hair Trigger turns, in either build. (The old per-turn CPU backward pass on the render thread caused multi-second freezes, and its per-move reward does not track winning.)
   - *Opt-in (Settings → 🧠 Neural Compute → 😴 Sleep & Learn between matches):* during a match nothing touches the weights; each East turn's prompt, order and HP-edge change are recorded. When the match ends, Lily "sleeps": the turn loop pauses with an on-screen indicator while the 3D view keeps rendering, and one bounded update per recorded turn runs **in the LLM Web Worker** that holds the live weights.
   - *Reward:* `10 × match result (+1 win / −1 loss / 0 draw) + 0.2 × HP-edge change on that turn`, never the shaped per-move points.
   - *What is updated:* only `out0.Wo` and the last `ffn.W2`, from the hidden state at the start of the reply (a cheap last-layer REINFORCE approximation, not full backprop), clamped to a Frobenius trust ball of 0.65 around the loaded checkpoint. 🛠 Tools → Rollback restores the checkpoint. Requires a loaded checkpoint (not the bootstrap Mini-Lily). In "Twin Brain (Same Weights)" mode West shares the engine, so both sides change.
   - *Not yet measured:* no before/after win-rate comparison against the fair baselines has been run, so there is no evidence yet that it improves play.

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

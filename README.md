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

## Power Rules (`⚡` Energy, Nuclear Reactors & Wind Turbines)

All numbers live in `HT_POWER` / `HT_DAMAGE` / `HT_MAX_ROUNDS` in [`src/web/browser-arena.mjs`](src/web/browser-arena.mjs), the single rulebook used by the browser game, localhost, the probes and training data.

- **Match length:** `HT_MAX_ROUNDS = 32` rounds (was 16). With no knockout the match ends after round 32 and is scored on HP, cities, tanks and pumps.
- **Energy:** each side starts with **40 ⚡** (cap 300) and gets **+4 ⚡/round** from a small baseline grid.
- **Energy costs:** every missile launch (`fire`, `cut_water`, `strike_reactor`) costs **15 ⚡**; arming the ABM costs **10 ⚡**. Without enough energy the order fails (`fire_no_energy`, `cut_water_no_energy`, `strike_reactor_no_energy`, `abm_no_energy`, −6/−7 pts) and no warhead or interceptor is used. Tanks, troops and everything else need no energy.
- **Nuclear reactor — `[ACTION: build_reactor]`** (aliases `reactor`, `nuclear`, `power_plant`; plain words like "build a nuclear power plant" also work): **120 ore**, max 2 per side. It comes online on the 2nd economy tick after the order, then makes **+20 ⚡/round** as long as it can draw **6 💧/round** of cooling water (taken after pump inflow and city/troop drain). With less than 6 💧 left it **scrams** and makes 0 ⚡ that round. So cutting enemy water also cuts their power.
- **Meltdown:** any warhead that lands within **24 m** of a *running* reactor (a deliberate `[ACTION: strike_reactor]`, or a `fire` / `cut_water` impact that happens to land there) melts it down: owner **−10 HP**, reactor destroyed, and the owner's ore income (per-round income and `harvest`) is **halved for 4 rounds** (irradiated). A hit on a scrammed reactor or a construction site destroys it with no meltdown. An armed ABM intercepts reactor strikes the same way it intercepts pump strikes.
- **Wind turbine — `[ACTION: build_wind]`** (aliases `wind`, `wind_turbine`, `wind_farm`, `turbine`): **60 ore**, max 3 per side, online at once, no water. Each makes `min(9, 2 + 1.2·|w|)` ⚡/round, where `|w|` is the horizontal SEL wind speed (`sel_wx_js`, `sel_wz_js`) at its hub, 30 m above its site. Hub winds range from about 1 to 12 m/s depending on seed and site, so a turbine makes about 3–9 ⚡, less than a reactor.
- **Sites:** reactor and turbine sites are fixed per seed by `computeHairTriggerPowerSites` (reactors on low, dry, flat ground near each side's coastal pump; turbines on the highest nearby ridge point behind each silo) and are stored in the board as `power_sites`.
- **What the model sees:** the board prompt adds one clause per side, e.g. `energy=44(+24/r) reactors=1(+1 building) wind=2` (the `+N/r` forecast assumes the current water level; the enemy clause has no forecast), plus `(N scrammed)` and `irradiated=Nr` when they apply. The three new orders are listed among the choices. The shuffled-state ablation also scrambles energy, reactors, turbines and irradiation.
- **3D view ([`files/avatar/index.html`](files/avatar/index.html)):** draws only what the rules state says. Three-blade turbines appear at their sites when built. Their rotors face into the local SEL wind and spin at a rate set by the same hub wind speed the rules turn into ⚡. Reactors show as a hyperboloid cooling tower with a containment dome. A construction site has a scaffold and a half-height tower. A running reactor gives off wind-drifted steam. A scrammed reactor has no steam and a flashing red lamp. After a meltdown there is a ruin with a 24 m irradiated zone until the irradiation ends. The economy HUD and the status row show `⚡energy(+income)`.
- **Limitations:** wind direction and strength are fixed for a whole match (same as the ballistic wind). Turbines can't be destroyed. Energy doesn't change shot accuracy. The `+N/r` forecast ignores this round's pump inflow and drain. Missile strikes on reactors use the same argmin aim solver as other strikes, so undefended reactors are hit most of the time.

## Silos (multiple launch sites)

Rules live in `src/web/browser-arena.mjs` (`HT_SILO`, `computeHairTriggerSiloSites`, `hairTriggerPickLaunchSilo`); the 3D view only draws that state.

- **Main silo (#1):** each side starts with one silo at its base position. It is always online and cannot be destroyed (a warhead on it hurts HP, as before). It moves with `move_north/south`.
- **`[ACTION: build_silo]`** (aliases `silo`, `missile_silo`, `new_silo`; "build a new missile silo" also parses): **150 ore + 30 ⚡**, online on the 2nd economy tick after the order, max **4 silos per side** including the main one. The order is a single tag: the model cannot choose coordinates. It builds the next free candidate site for its side, in the order **ridge, valley, coast**. The sites are fixed per seed (`computeHairTriggerSiloSites`, stored in the board as `silo_sites`). A destroyed silo keeps its site slot, so it can't be rebuilt there.
- **Which silo fires:** every launching order (`fire`, `cut_water`, `strike_reactor`, `strike_silo`) uses one online silo that hasn't fired this round: the one that fired least recently (round-robin, ties to the lowest number). The aim solver (`solvePureSelArgminAim` via `hairTriggerAimArgs`) starts at that silo's position, so the arc, the dotted aim ray and the 3D missile all start at it. The board records it as `last_silo`. If every online silo has already fired this round the order fails (`*_no_silo`, −5 pts) and spends nothing. Ammo stays one shared magazine, and each launch still costs 15 ⚡.
- **Reveal:** firing from a silo reveals it to the enemy. Unrevealed silos are "unknown".
- **Damage:** a warhead landing within **20 m** of a built silo (from any strike) is one hit. **2 hits** destroy it. `[ACTION: harden_silo]` (**80 ore**) hardens the first built, un-hardened silo to **4 hits**. A destroyed silo can't fire.
- **`[ACTION: strike_silo]`** (alias `bomb_silo`) aims at the enemy's best-known silo: a *revealed*, built silo other than the main one (online first). With none revealed it fails with `strike_silo_no_target`. An armed ABM intercepts it like other strikes.
- **What the model sees:** your clause is `silos=2(+1 building)(1 lost)`. The enemy clause is `silos=?(1 known)`, where known means standing silos that have been seen firing, and the main silo always counts. The three new orders are in the choice list and in `HAIR_TRIGGER_ACTIONS`. The shuffled-state ablation scrambles silo slots too. The reference policy builds a second silo when it has 210+ ore and 45+ ⚡, and strikes a known enemy silo every 4th round.
- **3D view (`files/avatar/index.html`):** each silo is drawn at its rules position: concrete pad, accent ring, launch tube, two hatch plates (open on the silo that fired last). Under construction it shows a scaffold and a short tube. Destroyed shows a ruin and scorch mark. Damage darkens the pad and hardened silos get a thick steel ring. A small ⚑ marks built silos the enemy has seen fire. The HUD status row shows `🚀silos N` (online silos).
- **Limitations:** one order is one missile, so there are **no salvos** (a silo's once-per-round limit only matters if more than one launching order is executed in the same round; the turn loop executes one per side per round). So extra silos currently give redundancy, a different launch point and extra targets, not extra firepower. The silo is picked round-robin, not by predicted miss. The main silo can't be destroyed. Hidden silos are drawn in the 3D spectator view (only the model's prompt hides them). The hit radius is a flat 20 m.

## Known Limitations & Fix Roadmap

The items below are **documented honestly** and remain under active work:

1. **Symmetric State-Grounded Zero-Sum Loop & Baseline Probe (`src/web/browser-arena.mjs`, `src/web/webgpu-bpe-engine.mjs`):**
   - Both West and East now receive full compact board state (`HP, ammo, ABM, ore, water, pumps, tanks, troops, DEFCON, last enemy move`), West's words drive West's physical actions on seeded terrain, `generateThoughtAndReply` causally conditions Stage-2 speech on Stage-1 thought with zero canned empty-thought fallbacks, command parsing is negation-aware (`[ACTION: ...]` + clause negation), HP floors are removed (`0 HP` = genuine defeat), `cut_water` requires ammo + `<24 m` ballistic hit, and treaties require bilateral reciprocity.
   - **40-Episode Zero-Sum Policy Probe (`runHairTriggerPolicyProbe` vs. State-Aware West, 32 rounds, first mover alternates each episode, power and silo rules on, direct hits deal 3-8 HP; reproduce with `node src/scripts/hair-trigger-probe.mjs 40`):**
     | East Policy | Win Rate | Loss Rate | Avg HP Diff | Avg Shaped Reward | KO For / Against | Avg Rounds | Went Full 32 |
     |---|---:|---:|---:|---:|---:|---:|---:|
     | State-Aware Reference (mirror match) | 52.5% | 47.5% | +0.5 | +395.6 | 3 / 7 | 31.5 | 75% |
     | Shuffled-State Ablation | 0.0% | 100.0% | -67.6 | +99.5 | 0 / 17 | 29.4 | 60% |
     | Uniform Random | 0.0% | 100.0% | -77.3 | +199.2 | 0 / 39 | 24.7 | 2.5% |
     | Always-Treaty | 0.0% | 100.0% | -100.0 | -111.0 | 0 / 40 | 17.0 | 0% |
   - *Match length:* the cap went from 16 to 32 rounds and damage was cut (missile 8-22 → 3-8 HP, ground offensive 14 → 6, repulsed assault 10 → 5, dehydration 9 → 4/round, dry-siege pump strike 12 → 5, ABM shrapnel ×0.4). The reactor meltdown stays at −10 HP. Before silos 95% of mirror matches ran the full 32 rounds; with silos (the reference policy now also strikes revealed silos) 75% do and 10 of 40 end in a KO. Policies that ignore the board are still knocked out, at round 17-22 on average.
   - *Reference policy (`selectStateAwareHairTriggerAction`):* restores water when low or when a reactor has scrammed. It builds one reactor as soon as it has 120 ore and adds wind turbines when it lacks the 15 ⚡ needed to launch. It strikes a running enemy reactor every 4th round, arms the ABM only when it has 10 ⚡, and launches only when it has 15 ⚡.
   - *Caveat:* the per-turn shaped reward is not aligned with winning (Uniform Random earns +198 while losing every match), so RL should use the match outcome / HP difference as its reward, not the per-action points.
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

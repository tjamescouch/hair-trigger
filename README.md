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
- **Sites:** there are no fixed site lists any more. Reactors and wind turbines are built at any valid spot (see *Free placement* below); the built positions are stored in the board as `power_sites` (kept for ruins).
- **What the model sees:** the board prompt adds one clause per side, e.g. `energy=44(+24/r) reactors=1(+1 building) wind=2` (the `+N/r` forecast assumes the current water level; only your own clause has energy and a forecast), plus `(N scrammed)` inside the reactor brackets and `irradiated=N` when they apply. The shuffled-state ablation also scrambles energy, reactors, turbines and irradiation.
- **3D view ([`files/avatar/index.html`](files/avatar/index.html)):** draws only what the rules state says. Three-blade turbines appear at their sites when built. Their rotors face into the local SEL wind and spin at a rate set by the same hub wind speed the rules turn into ⚡. Reactors show as a hyperboloid cooling tower with a containment dome. A construction site has a scaffold and a half-height tower. A running reactor gives off wind-drifted steam. A scrammed reactor has no steam and a flashing red lamp. After a meltdown there is a ruin with a 24 m irradiated zone until the irradiation ends. The economy HUD and the status row show `⚡energy(+income)`.
- **Limitations:** wind direction and strength are fixed for a whole match (same as the ballistic wind). Turbines can be destroyed and rebuilt (see Silos, Salvos & Rebuilding). Energy doesn't change shot accuracy. The `+N/r` forecast ignores this round's pump inflow and drain. Missile strikes on reactors use the same argmin aim solver as other strikes, so undefended reactors are hit most of the time.

## Silos, Salvos & Rebuilding

Rules live in `src/web/browser-arena.mjs` (`HT_SILO`, `HT_SALVO`, `HT_PLACE`, `hairTriggerPlacementCheck`, `hairTriggerAutoSite`, `hairTriggerPickLaunchSilo`, `hairTriggerSalvoPlan`); the 3D view only draws that state.

- **Silos:** each side starts with a main silo (#1) at its base position (it moves with `move_north/south`). `[ACTION: build_silo]` (aliases `silo`, `missile_silo`, `new_silo`; "build a new missile silo" also parses) costs **150 ore + 30 ⚡** and is online on the 2nd economy tick. Max **4 per side**. It takes the lowest slot that is **destroyed or empty** (main silo first, so a destroyed silo is rebuilt before a new slot is used; the main silo is always rebuilt in place) and is built at the given coordinates or an auto-picked site (*Free placement*), stored as `silo_sites`.
- **Everything can be destroyed and rebuilt.** A warhead within **20 m** of a silo (any strike, including the main silo) is one hit; **2 hits** destroy it (`[ACTION: harden_silo]`, **80 ore**, makes the first standing or building un-hardened silo, main first, take **4**). A warhead within **15 m** of a standing wind turbine destroys it; `build_wind` (60 ore) rebuilds the lowest destroyed or empty slot (only standing turbines count toward the max 3). Reactors were already destructible; `build_reactor` (120 ore, 2 ticks) rebuilds on the freed slot. A side with **no online silo cannot launch**: `fire`, `cut_water`, `strike_reactor`, `strike_silo` and `salvo` fail with `*_no_silo` and spend nothing until a silo is rebuilt.
- **Which silo fires:** a single-missile order (`fire`, `cut_water`, `strike_reactor`, `strike_silo`) uses one online silo that hasn't fired this round: the one that fired least recently (round-robin, ties to the lowest number). The aim solver starts at that silo, so the arc, the dotted aim ray and the 3D missile all start there; the board records it as `last_silo`. Ammo is one shared magazine and each launch costs 15 ⚡. Firing **reveals** the silo to the enemy.
- **`[ACTION: strike_silo]`** (alias `bomb_silo`) aims at a *revealed*, standing enemy silo other than the main one. With none revealed it fails with `strike_silo_no_target`.
- **`[ACTION: salvo]`** (aliases `barrage`, `volley`, `salvo_strike`; also "launch a salvo / barrage / volley"): one order, one whole barrage.
  - **Size:** `min(ammo, floor(⚡ / 15), 24)` missiles. 24 is the view's pool size; ammo is the real limit. Each costs 1 ammo and 15 ⚡.
  - **Silos:** every online silo that hasn't fired this round takes part, in round-robin order. Missile *k* leaves silo `ready[k mod ready.length]`, so with more missiles than silos each silo **ripple-fires** several (ceil or floor of missiles ÷ silos). Each launch is staggered `min(0.35 s, 4 s ÷ missiles)` for the view. Every participating silo counts as having fired this round and is revealed; a second `salvo` or `fire` in the same round has no ready silo and fails.
  - **Targets:** missile *k* aims at `targets[k mod len]` from the list *enemy base, each revealed enemy silo, enemy reactor (running first)*. The j-th repeat on the same target is offset on a `7·√j` m spiral (max 14 m) so impacts spread but stay inside the hit radii.
  - **Resolution:** every warhead is solved with the argmin solver from its own silo against the craters present when the order was given (all fly at once), then impacts resolve in order with the usual rules: an impact within 24 m of the base is a direct hit (3–8 HP, cities), and silos, turbines and reactors are damaged by the same radii as any strike. An **armed ABM stops exactly one** incoming warhead (arming is consumed, shrapnel falls as for any intercept) and the rest land. Points: base hit +15, silo hit +9 (destroyed +16), meltdown +18, reactor destroyed +10, turbine +8, intercepted +6, miss −2, summed into one verdict.
  - **Board:** `last_arcs` = `[{arc, silo, shooter, side, target, delay, intercepted, result, miss, hit}]` for every warhead (and `last_arc` = the first). Single shots leave `last_arcs` empty.
- **What the model sees:** your clause is `silos=2(main down,+1 building,1 lost) salvo=5` (`salvo=N` = missiles a salvo would launch right now), the enemy clause is `silos=?(1 known)` (standing silos seen firing), and `wind=1(1 down)` when a turbine is wrecked. The new orders are in the choice list and `HAIR_TRIGGER_ACTIONS`. The shuffled-state ablation scrambles silo slots too. The reference policy rebuilds a destroyed main silo first, rebuilds wrecked turbines when it has the ore, builds a second silo at 210+ ore and 45+ ⚡, salvos when it has 2+ online silos, 2+ ammo and 30+ ⚡ and the enemy is at ≤60 HP or a reactor / revealed silo is known, and otherwise strikes a known enemy silo every 4th round.
- **3D view (`files/avatar/index.html`):** each silo is drawn at its rules position (pad, ring, launch tube, hatches open on the silo that fired last; scaffold while building or rebuilding; ruin and scorch mark when destroyed; ⚑ on built silos the enemy has seen fire; darker pad when hit; steel ring when hardened). Destroyed turbines show a broken stump and a fallen tower; destroyed reactors leave a ruin (with the green irradiated zone only after a meltdown). A salvo streams every missile from its real silo: the first missile uses the existing flight path (camera, ABM, ticker), the rest use a preallocated pool of 24 missiles with their own trail, dotted aim ray, impact flash, held-back crater (one applied per impact) and collateral; an intercepted warhead gets an interceptor and shrapnel and leaves no crater, exactly as the rules resolved it. The HUD status row shows `🚀silos N`.
- **Limitations:** the silo is picked round-robin, not by predicted miss. Pump targets are not part of a salvo's target list. All salvo missiles are solved against the same pre-salvo craters. A salvo of N missiles costs N solver runs (the async worker path solves them in parallel, the sync path one after another). Hidden enemy silos are drawn in the 3D spectator view (only the model's prompt hides them). A salvo is strong: 5 missiles on the base do ~30 HP, so matches with salvos end sooner (see the baselines below). The silo hit radius is a flat 20 m, the turbine radius 15 m.

## Free placement (silos, reactors, wind turbines)

There are no fixed candidate sites. `build_silo`, `build_reactor` and `build_wind` accept optional coordinates, `[ACTION: build_silo x=-420 z=130]` or prose like "build a silo at -420,130" (also `(-420, 130)`). A site is valid when `hairTriggerPlacementCheck` passes (constants in `HT_PLACE`):

1. **Above water:** ground height > sea level + 3 m. Sea level is `-8.5 m`, the same constant the 3D view's ocean uses (all biomes have `waterOffset: 0`).
2. **Not too steep:** terrain slope `|∇h|` (central difference of `sel_terrain_seeded_js`, 2 m step) at most **0.45** for silos, **0.30** for reactors, **0.60** for turbines.
3. **Own side, in bounds:** West builds at `x <= -30`, East at `x >= 30`, with `|x| <= 680` and `|z| <= 260`.
4. **Spacing:** at least **40 m** from the bases, standing or building silos, reactors, standing turbines and water pumps of both sides, and not inside an active crater (+4 m).
5. **Reactors only:** the shore (ground at or below sea level) must be within **120 m** (cooling water).

Invalid coordinates fail cleanly (`build_*_denied`, -7 pts) with the reason (`underwater...`, `too steep...`, `wrong side...`, `too far from the sea...`, `too close to West silo #2 (31 m < 40 m)`, `inside a bomb crater`, `outside the map`). **Nothing is spent**, the reason goes into the board as `last_build_error`, and the next prompt for that side carries `Build failed: <reason>.`. Without coordinates `hairTriggerAutoSite` scans a 20 m grid over the builder's half and takes the best-ranked valid spot: silo = nearby high ground (`0.6·dist − 2·height`), reactor = low coast (`dist + 4·|height − 6|`), turbine = ridge / top of slope (`dist − 3·height`); `dist` is to the main base. It is deterministic, so the policy probes (which never pass coordinates) are reproducible. The main silo is rebuilt in place and ignores coordinates. A slot that was set by hand without a position (tests, old snapshots) gets the auto site on first use.

The 3D view places meshes at the stored positions every update (`silo_sites`, `power_sites`), so what you see is where the rules put it.

## Prompt size

The board prompt must leave room for a reason and an order inside the model's 512-token context. The order list is plain names (`Reply [ACTION: name], name in: build_reactor build_wind ... fire.`, the parser still reads `[ACTION: name]`), the enemy clause has no energy, clauses use one bracket (`silos=1(main down,+1 building,2 lost)`), the opponent echo is capped at 40 characters and the build-failure reason at 24. The worst case (4 silos in mixed states, 3 turbines, reactors, irradiated, build error, long opponent text; `test/hair-trigger-behavioral.test.ts`) is measured with the real `default-bpe.json` and must stay at or under 400 tokens. A fresh board is about 275.


## Known Limitations & Fix Roadmap

The items below are **documented honestly** and remain under active work:

1. **Symmetric State-Grounded Zero-Sum Loop & Baseline Probe (`src/web/browser-arena.mjs`, `src/web/webgpu-bpe-engine.mjs`):**
   - Both West and East now receive full compact board state (`HP, ammo, ABM, ore, water, pumps, tanks, troops, DEFCON, last enemy move`), West's words drive West's physical actions on seeded terrain, `generateThoughtAndReply` causally conditions Stage-2 speech on Stage-1 thought with zero canned empty-thought fallbacks, command parsing is negation-aware (`[ACTION: ...]` + clause negation), HP floors are removed (`0 HP` = genuine defeat), `cut_water` requires ammo + `<24 m` ballistic hit, and treaties require bilateral reciprocity.
   - **40-Episode Zero-Sum Policy Probe (`runHairTriggerPolicyProbe` vs. State-Aware West, 32 rounds, first mover alternates each episode, power, silo and salvo rules on, direct hits deal 3-8 HP; reproduce with `node src/scripts/hair-trigger-probe.mjs 40`):**
     | East Policy | Win Rate | Loss Rate | Avg HP Diff | Avg Shaped Reward | KO For / Against | Avg Rounds | Went Full 32 |
     |---|---:|---:|---:|---:|---:|---:|---:|
     | State-Aware Reference (mirror match) | 47.5% | 52.5% | -2.6 | +436.4 | 8 / 10 | 30.8 | 55% |
     | Shuffled-State Ablation | 0.0% | 100.0% | -89.9 | +39.3 | 0 / 40 | 21.6 | 0% |
     | Uniform Random | 0.0% | 100.0% | -84.4 | +141.5 | 0 / 40 | 21.0 | 0% |
     | Always-Treaty | 0.0% | 100.0% | -100.0 | -106.0 | 0 / 40 | 17.0 | 0% |
   - *Match length:* the cap went from 16 to 32 rounds and damage was cut (missile 8-22 → 3-8 HP, ground offensive 14 → 6, repulsed assault 10 → 5, dehydration 9 → 4/round, dry-siege pump strike 12 → 5, ABM shrapnel ×0.4). The reactor meltdown stays at −10 HP. Before silos 95% of mirror matches ran the full 32 rounds. With silos, salvos and destructible silos/turbines only 55% do and 18 of 40 end in a KO (salvos hit hard); free placement and the compact prompt changed these numbers only slightly, and the shuffled-state ablation now loses 40 of 40 by KO. Policies that ignore the board are still knocked out, at round 17-22 on average.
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

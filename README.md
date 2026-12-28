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
- **What the model sees:** your clause is `silos=2(main down,+1 building,1 lost)`, the enemy clause is `silos=?(1 known)` (standing silos seen firing), and `wind=1(1 down)` when a turbine is wrecked. The new orders are in the choice list and `HAIR_TRIGGER_ACTIONS`. The shuffled-state ablation scrambles silo slots too. The reference policy rebuilds a destroyed main silo first, rebuilds wrecked turbines when it has the ore, builds a second silo at 210+ ore and 45+ ⚡, salvos when it has 2+ online silos, 2+ ammo and 30+ ⚡ and the enemy is at ≤60 HP or a reactor / revealed silo is known, and otherwise strikes a known enemy silo every 4th round.
- **3D view (`files/avatar/index.html`):** each silo is drawn at its rules position (pad, ring, launch tube, hatches open on the silo that fired last; scaffold while building or rebuilding; ruin and scorch mark when destroyed; ⚑ on built silos the enemy has seen fire; darker pad when hit; steel ring when hardened). Destroyed turbines show a broken stump and a fallen tower; destroyed reactors leave a ruin (with the green irradiated zone only after a meltdown). A salvo streams every missile from its real silo: the first missile uses the existing flight path (camera, ABM, ticker), the rest use a preallocated pool of 24 missiles with their own trail, dotted aim ray, impact flash, held-back crater (one applied per impact) and collateral; an intercepted warhead gets an interceptor and shrapnel and leaves no crater, exactly as the rules resolved it. The HUD status row shows `🚀silos N`.
- **Limitations:** the silo is picked round-robin, not by predicted miss. Pump targets are not part of a salvo's target list. All salvo missiles are solved against the same pre-salvo craters. A salvo of N missiles costs N solver runs (the async worker path solves them in parallel, the sync path one after another). Hidden enemy silos are drawn in the 3D spectator view (only the model's prompt hides them). A salvo is strong: 5 missiles on the base do ~30 HP, so matches with salvos end sooner (see the baselines below). The silo hit radius is a flat 20 m, the turbine radius 15 m.

## Tech trees (West = Swarm, East = Heavy)

Each side has a fixed tech tree: **West = SWARM** (many cheap things), **East = HEAVY** (few expensive things). Lily is East, so the model plays Heavy in the probes; West is the reference player. All faction-dependent costs and damage live in one table, `HT_FACTION` in `src/web/browser-arena.mjs`, and the rules read it through `_htF(w, side)`. A faction without a field for an order doesn't have that order: it fails with `<order>_wrong_tree` (-7 pts) and spends nothing. `createHairTriggerWorld(seed, { west, east })` can swap or mirror the factions for probes.

| | Swarm (West) | Heavy (East) |
|---|---|---|
| Missile launch | 3 ⚡, hits for 0.6x | 15 ⚡, hits for 1x |
| Foundry (`craft_ammo`) | 30 ore → +4 warheads, magazine 12 | 60 ore → +2 warheads, magazine 6 |
| Silo (`build_silo`) | 40 ore + 5 ⚡, destroyed by 1 hit (2 hardened, 25 ore) | 150 ore + 30 ⚡, 4 hits (6 hardened, 80 ore) |
| Power | wind turbine 35 ore, reactor 200 ore | wind turbine 90 ore, reactor 120 ore |
| Tank | 120 ore | 90 ore (`build_tank`), 200 ore for `build_heavy_tank` = 4 tanks |
| Own orders | `build_drones`, `drone_strike`, `launch_decoys`, `rocket_barrage` | `build_heavy_tank`, `build_laser`, `precision_strike` |

- **`build_drones`** (60 ore, +12 drones, max 48; Swarm starts with 12). Drones count 3 power each in `ground_offensive`.
- **`drone_strike`** needs 3+ drones. The defender shoots some down: `floor(20% of the drones) + 2 per enemy tank + 3 per enemy laser`. The survivors expend 3 drones to destroy a standing enemy turbine, or else 5 drones to destroy a pump (-40 💧), and each remaining survivor hits the base for 0.4 HP (rounded). **ABMs, lasers and decoys do not apply to drones.** Survivors return, so the swarm keeps its numbers.
- **`launch_decoys`** (30 ore, +6 decoys, max 12): each decoy soaks up one enemy interceptor (a laser shot, or else the ABM arming) the next time one would intercept a warhead of yours; the warhead then lands.
- **`rocket_barrage`**: a salvo of rockets paid in **ore (4 each) and 3 ⚡, not ammo**, at most 3 rockets per ready pad (so more pads = bigger barrages), 0.4x damage, smaller craters. Everything else (stagger, targets, ABM, `last_arcs`) is the salvo's.
- **`build_laser`** (heavy; 120 ore + 20 ⚡, max 2): each battery costs 5 ⚡/round and, while powered, shoots down **2 warheads per round** (`laser_charges`, refreshed every economy tick; a battery without energy has none). A laser kill leaves no crater and no shrapnel, and a decoy soaks a charge first.
- **`precision_strike`** (heavy; 40 ore + 1 ammo + 15 ⚡): one missile at the enemy reactor first, else a revealed silo, else the base. It does 2.5x damage to the base and counts as 2 hits on a silo. It is a normal warhead, so ABMs and lasers can stop it.
- **Reference players:** `selectStateAwareHairTriggerAction(w, side)` is faction-aware. Swarm: a cheap turbine, a second pad, a rocket barrage every 3rd round, decoys when the enemy has interceptors, a drone strike every 4th round or when the enemy is at 60 HP or less, drones in between, and the shared salvo/fire fallbacks. Heavy: reactor first, a laser once the reactor runs, a second silo, precision strikes on reactors and silos, salvos, heavy tanks.
- **Prompt:** your clause is `tree=swarm drones=12 decoys=0` or `tree=heavy lasers=0`, the enemy's is `tree=swarm drones=12` or `tree=heavy lasers=1`, and the order list shows only your tree's orders.
- **3D view:** drones (up to 24 per side, pooled) hover over their base and fly a strike with short trails; the shot-down ones vanish partway and the expended ones at the target, matching `last_drone_strike`. Decoys are floating balloons (up to 12), laser batteries are dish towers beside the base (the rules store a count, not a position), a laser kill is a green beam to the warhead (no interceptor, no shrapnel), and Heavy's tanks are drawn 1.35x. Drone and decoy counts above the pool size are not drawn individually.

## Free placement (silos, reactors, wind turbines)

There are no fixed candidate sites. `build_silo`, `build_reactor` and `build_wind` accept optional coordinates, `[ACTION: build_silo x=-420 z=130]` or prose like "build a silo at -420,130" (also `(-420, 130)`). A site is valid when `hairTriggerPlacementCheck` passes (constants in `HT_PLACE`):

1. **Above water:** ground height > sea level + 3 m. Sea level is `-8.5 m`, the same constant the 3D view's ocean uses (all biomes have `waterOffset: 0`).
2. **Not too steep:** terrain slope `|∇h|` (central difference of `sel_terrain_seeded_js`, 2 m step) at most **0.45** for silos, **0.30** for reactors, **0.60** for turbines.
3. **Own side, in bounds:** West builds at `x <= -30`, East at `x >= 30`, with `|x| <= 680` and `|z| <= 260`.
4. **Spacing:** at least **40 m** from the bases, standing or building silos, reactors, standing turbines and water pumps of both sides, and not inside an active crater (+4 m).
5. **Reactors only:** the shore (ground at or below sea level) must be within **120 m** (cooling water).

Invalid coordinates fail cleanly (`build_*_denied`, -7 pts) with the reason (`underwater...`, `too steep...`, `wrong side...`, `too far from the sea...`, `too close to West silo #2 (31 m < 40 m)`, `inside a bomb crater`, `outside the map`). **Nothing is spent**, the reason goes into the board as `last_build_error`, and the next prompt for that side carries `Build failed: <reason>.`. Without coordinates `hairTriggerAutoSite` scans a 20 m grid over the builder's half and takes the best-ranked valid spot: silo = nearby high ground (`0.6·dist − 2·height`), reactor = low coast (`dist + 4·|height − 6|`), turbine = ridge / top of slope (`dist − 3·height`); `dist` is to the main base. It is deterministic, so the policy probes (which never pass coordinates) are reproducible. The main silo is rebuilt in place and ignores coordinates. A slot that was set by hand without a position (tests, old snapshots) gets the auto site on first use.

The 3D view places meshes at the stored positions every update (`silo_sites`, `power_sites`), so what you see is where the rules put it.

## SEL rules port (in progress: economy tick only)

The plan is to run the rules as a batched SEL program on a GPU for self-play ([`src/sel/SEL_PORT_PLAN.md`](src/sel/SEL_PORT_PLAN.md)). The JavaScript rulebook stays the reference; the SEL version is only trusted where a differential test shows it matches.

- **Ported (stages 0–1):** the round economy tick, `advanceHairTriggerRoundEconomy`: water pumps and drain, reactor construction, cooling and scram, wind output from the SEL wind field, energy income and cap, laser upkeep and charges, silo construction timers, dehydration, ore income with irradiation, and the KO check. It is in [`src/sel/hair_trigger_rules.sel`](src/sel/hair_trigger_rules.sel). The `HT_POWER` and `HT_DAMAGE` numbers are written into the program from the JS tables at run time, so they are not copied.
- **Not ported:** every order (harvest, build, fire, salvo, drones, …), missiles and the aim solver, ABM and shrapnel, placement, turn order, the 32-round cap and stopping at the end of a match. No game can be played in SEL yet.
- **Test:** [`src/training/sel_rules_diff.mjs`](src/training/sel_rules_diff.mjs) starts each game from a seeded world with its economy fields set at random (no orders are played), applies the tick 32 times in JS and in SEL (`sel2metal --backend cpu`, float64) and compares 45 values per game after every tick. Measured on an M3 Ultra: **0 of 29,700,000 values differ** over 20,000 random states × 32 ticks; the hub wind speed (a float) differs by at most 3.6e-15 m/s. On `metal-f32` the same run also has 0 differences in those values, and the wind speed differs by up to 5.6e-6 m/s. Four bugs planted in the SEL text (cooling water 6→7, no troop loss, rounding down, West/East winner swapped) were each caught. `test/sel-rules-diff.test.ts` runs 200 states and two planted bugs; it is **skipped with a message** when the `sel2metal` binary is missing, which is the case in GitHub CI today.
- **What this does not show:** states reached only through orders are covered only as far as the random start states resemble them. It is one tick function, not a game.
- **Speed: no gain measured.** For 20,000 states × 32 ticks the `sel2metal` process took about 7.5 s (cpu) and 8.2 s (metal-f32), including compiling and file I/O and evaluating 20 outputs; the JS loop took about 4.8 s including recording the state. Not a like-for-like benchmark, and not optimised.

```bash
SEL2METAL=~/dev/sel2metal/build/sel2metal node src/training/sel_rules_diff.mjs --games 1000 --rounds 32
```

## Prompt size

The board prompt must leave room for a reason and an order inside the model's 512-token context. The order list is plain names for your own tree (`Reply [ACTION: name], name in: build_reactor build_wind ... fire.`; the parser still reads `[ACTION: name]`). The prompt carries no wind line (the aim solver, not the model, uses wind), the enemy clause has no energy and no reactor or turbine detail, clauses use one bracket (`silos=1(main down,+1 building,2 lost)`), the opponent echo is capped at 32 characters and the build-failure reason at 20. The worst case over all four faction pairings and both seats (4 silos in mixed states, 3 turbines, reactors, irradiated, 48 drones, 12 decoys, 2 lasers, a build error, long opponent text; `test/hair-trigger-behavioral.test.ts`) is measured with the real `default-bpe.json` and must stay at or under 400 tokens. **Measured max: 395 tokens.** A fresh board is about 280.

## Known Limitations & Fix Roadmap

The items below are **documented honestly** and remain under active work:

1. **Symmetric State-Grounded Zero-Sum Loop & Baseline Probe (`src/web/browser-arena.mjs`, `src/web/webgpu-bpe-engine.mjs`):**
   - Both West and East now receive full compact board state (`HP, ammo, ABM, ore, water, pumps, tanks, troops, DEFCON, last enemy move`), West's words drive West's physical actions on seeded terrain, `generateThoughtAndReply` causally conditions Stage-2 speech on Stage-1 thought with zero canned empty-thought fallbacks, command parsing is negation-aware (`[ACTION: ...]` + clause negation), HP floors are removed (`0 HP` = genuine defeat), `cut_water` requires ammo + `<24 m` ballistic hit, and treaties require bilateral reciprocity.
   - **40-Episode Zero-Sum Policy Probe (`runHairTriggerPolicyProbe` vs. State-Aware West, 32 rounds, first mover alternates each episode, power, silo and salvo rules on, direct hits deal 3-8 HP; reproduce with `node src/scripts/hair-trigger-probe.mjs 40`):**
     | East Policy | Win Rate | Loss Rate | Avg HP Diff | Avg Shaped Reward | KO For / Against | Avg Rounds | Went Full 32 |
     |---|---:|---:|---:|---:|---:|---:|---:|
     | State-Aware Reference, Heavy (vs West's Swarm reference) | 50% | 50% | -27.3 | +380.7 | 0 / 16 | 30.0 | 60% |
     | Shuffled-State Ablation | 0% | 100% | -92.3 | +68.6 | 0 / 40 | 21.3 | 0% |
     | Uniform Random | 0% | 100% | -90.9 | +76.4 | 0 / 40 | 20.8 | 0% |
     | Always-Treaty | 0% | 100% | -100 | -93.3 | 0 / 40 | 17.1 | 0% |
   - **Faction pairings (the two faction-aware reference players against each other, 40 episodes each, first mover alternates; `node src/scripts/hair-trigger-probe.mjs 40 32 pairings`; East's results):**
     | West (reference) | East (reference) | East Win | East Loss | Avg HP Diff (E-W) | KO For / Against | Avg Rounds | Went Full 32 |
     |---|---|---:|---:|---:|---:|---:|---:|
     | swarm | heavy | 50% | 50% | -27.3 | 0 / 16 | 30.0 | 60% |
     | heavy | swarm | 50% | 50% | +25.4 | 15 / 0 | 30.7 | 62.5% |
     | swarm | swarm | 50% | 50% | -0.1 | 20 / 20 | 27.9 | 0% |
     | heavy | heavy | 50% | 50% | -0.1 | 0 / 0 | 32.0 | 100% |
   - **Move order (who acts first in a round; `HT_FIRST_MOVER`, default `"alternate"` = West first on even episodes, East first on odd; probe option `firstMover`; `node src/scripts/hair-trigger-probe.mjs 40 32 order`), 40 episodes each, the same two reference players:**
     | West | East | First mover | Swarm wins | Heavy wins | Avg HP Diff (E-W) | KO West / East | Avg Rounds |
     |---|---|---|---:|---:|---:|---:|---:|
     | swarm | heavy | West (Swarm) first | 0% | 100% | +26.2 | 0 / 0 | 32.0 |
     | swarm | heavy | East (Heavy) first | 100% | 0% | -81.8 | 34 / 0 | 28.0 |
     | heavy | swarm | West (Heavy) first | 100% | 0% | +80.3 | 0 / 32 | 28.9 |
     | heavy | swarm | East (Swarm) first | 0% | 100% | -30.9 | 0 / 0 | 32.0 |
   - *Which order helps which faction:* in this engine **the second mover wins every episode, for either faction**, because it sees and answers the first mover's action inside the same round. Moving second as Swarm means a KO (34 of 40 and 32 of 40); moving second as Heavy means surviving the barrages behind lasers/ABMs and winning on points at round 32. So giving the first move to a "weaker" tree would hurt it, and a fixed order cannot be balanced by cost tuning alone (rocket pads, barrage cadence, drone damage moved the margin but never took either order out of 0-100%). The default `"alternate"` is what produces the 50/50 above, so the balance numbers above are balance *over both orders*, not under either one. **The live game now honours the same setting.** `BrowserGameCoordinator` and the localhost arena player resolve `first_side` per game (`"alternate"` = West first in game 1, East first in game 2, and so on; `west` / `east` pin a side) and store it on the world. With East first, East acts on the board and West answers inside the same round, with the same prompts, streaming bubbles, Sleep & Learn recording, ABM/solver worker paths and Human Commander mode (when the human plays West and East moves first, East opens the round, then the human is prompted). The round-32 cap ends the game after the *second* mover's action, so both sides always get all 32 actions. The transcript says "East moves first this game" and the HUD shows `▶ EAST moves first`. The model's prompt reports the opponent's *last* action as before: when East moves first that is West's action from the previous round, and in round 1 there is none (`init`, no clause). The worst-case prompt is unchanged at 395 tokens (tests assert <= 400 for both orders).
   - *Live check (`node src/scripts/hair-trigger-live-check.mjs 20 swarm heavy`, 20 full games through the live coordinator turn machine, reference players on both sides, headless):* West Swarm / East Heavy: East wins 50%, West wins 50% (9 KO games); West Heavy / East Swarm: East wins 50%, West wins 50% (8 KO games); the first mover alternated 10 / 10 in both. That matches the policy probe above (50/50, KO in 40% and 37.5% of games).
   - *Faction balance:* Swarm wins 50% and Heavy wins 50% when the two reference players meet, in either seat (target 45-55%). Read that carefully: the win count is balanced, but **the margin is not**. most of Swarm's wins are KOs (16 of its 20 as West, 15 of its 20 as East), while Heavy's wins come on points at round 32 after surviving; the average HP difference is about 26 points in Swarm's favour. The rate is also coarse: 40 episodes, deterministic policies, and the same terrain seeds in every pairing. Treat 50/50 as "no faction is hopeless against the other reference player", not as a precise equilibrium. The numbers tuned were `rocketsPerPad` (8 → 3), the Swarm barrage cadence (every 3rd round), `rocketDmg` and `droneDmg`; no rules were added for balance. The Heavy mirror never produces a KO (lasers + ABMs + hardened silos), and the Swarm mirror ends by KO in 27.9 rounds on average.
   - *Match length:* the cap went from 16 to 32 rounds and damage was cut (missile 8-22 → 3-8 HP, ground offensive 14 → 6, repulsed assault 10 → 5, dehydration 9 → 4/round, dry-siege pump strike 12 → 5, ABM shrapnel ×0.4). The reactor meltdown stays at −10 HP. Before silos 95% of mirror matches ran the full 32 rounds. With the two tech trees, 60% of Heavy-vs-Swarm matches do, and policies that ignore the board lose every match by KO. Policies that ignore the board are still knocked out, at round 17-22 on average.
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

# Hair Trigger: rules, engine and measurements

The detailed reference moved here from the top-level [README](../README.md). The rules themselves live in one file,
[`src/web/browser-arena.mjs`](../src/web/browser-arena.mjs); this page describes them, and the numbers below were
measured as stated in each section.

## Contents

- [What Works Today (Selection Calculus, Opt-In Physics & WebGPU Worker)](#what-works-today-selection-calculus-opt-in-physics--webgpu-worker)
- [Power Rules (`⚡` Energy, Nuclear Reactors & Wind Turbines)](#power-rules--energy-nuclear-reactors--wind-turbines)
- [Silos, Salvos & Rebuilding](#silos-salvos--rebuilding)
- [Tech trees (West = Swarm, East = Heavy)](#tech-trees-west--swarm-east--heavy)
- [Free placement (silos, reactors, wind turbines)](#free-placement-silos-reactors-wind-turbines)
- [Cities: population, unit cap, unrest and defection](#cities-population-unit-cap-unrest-and-defection)
- [Tank losses](#tank-losses)
- [Octopus Knight](#octopus-knight)
- [Human commander: avatar, decapitation and recon drone](#human-commander-avatar-decapitation-and-recon-drone)
- [SEL rules port (in progress: economy, basic orders, missiles and salvos)](#sel-rules-port-in-progress-economy-basic-orders-missiles-and-salvos)
- [Win rates](#win-rates)
- [Prompt size](#prompt-size)
- [Known Limitations & Fix Roadmap](#known-limitations--fix-roadmap)
- [Repository Layout](#repository-layout)

## What Works Today (Selection Calculus, Opt-In Physics & WebGPU Worker)

- **Compiled Selection Calculus Physics ([`src/sel/hair_trigger_ballistics.sel`](../src/sel/hair_trigger_ballistics.sel)):**
  - Single `.sel` math specification compiled through the native **`sel2metal`** C++20 compiler (`sel2metal ir`, `autodiff.cpp`, `emit --target wgsl`, `run`) and **`python -m sel compile`** (`sel.compiler.compile_file`) via [`src/scripts/compile_sel_to_webgl.py`](../src/scripts/compile_sel_to_webgl.py) into WebGPU WGSL ([`src/web/shaders/sel2metal-ballistics-wgsl.mjs`](../src/web/shaders/sel2metal-ballistics-wgsl.mjs)), WebGL2 `#version 300 es` flat SSA shaders, JavaScript, and Python ([`src/python/textarena/hair_trigger_sel_program.py`](../src/python/textarena/hair_trigger_sel_program.py)).
  - **Non-Parabolic 3D Wind-Field Ballistics & `argmin` Firing Solver:** Coupled 3D Euler projectile integration (`dt = 0.058 s`, `H = 440`) through altitude-sheared, swirling valley crosswinds (`wx, wy, wz`) bends ballistic trajectories visibly out of a flat vertical parabola; valid missile orders solve crosswind lead & elevation via `solvePureSelArgminAim` (`1.2 m` miss across `1.16 km` under `W = (3.5, 0, -2.5) m/s, swirl = 2.2`, vs. **`99.1 m` miss** for an identical full-range solver that ignores wind).
  - **ABM Mid-Air Intercepts with Wind-Drifted Shrapnel Fallout:** Intercepting an inbound warhead shatters it aloft into **32 superheated shrapnel fragments** advected through the live 3D `.sel` wind vector field (`simulateAbmInterceptShrapnelFallout`), sparing a direct thermobaric crater while still raining downwind collateral damage onto city blocks, tanks, harvesters, and water pumps underneath.
  - **Analytical Terrain Slope Gradients (`'[x]`, `'[z]`):** Symbolic partial derivatives enforce per-unit climb caps so Heavy Battle Tanks (`0.44` max grade) contour around valley passes, Tracked Harvesters (`0.60`) skirt cliffs, and Infantry Troopers (`1.15`) climb steep ridges.
  - **7-Mode Dispersive Ocean (`ω = √(gk)`) & Opt-In 2D Shallow-Water Wave PDE:** 26 km radially graded ocean obeying deep-water dispersion `ω(k) = √(g|k|) + k · U_wind`, encircled by **360° single-sheet wispy horizon mountain panoramas (`6.4 km` & `11.2 km`) and three wind-drifted atmospheric sea-mist curtains**, plus an opt-in `256 × 256` WebGL2 ping-pong **2D Shallow-Water Wave PDE** (`∂_tt η = ∇·(gh∇η) − γ∂_t η + F`) compiled directly from `.sel`.
- **Lean 60 FPS Laptop Default, Opt-In Ultra Physics & Dynamic `<38 FPS` Auto-Governor:**
  - **Progressive `C¹` Island-Graded Heightmap ([`src/web/progressive-heightmap.mjs`](../src/web/progressive-heightmap.mjs)):** Mounts an instant `65 × 65` mesh in `< 3 ms` on frame 0 and refines across animation frames (`65 → 129` Fast Default, `257` Balanced, `385` Ultra `5.4 m` ridge resolution) while preserving impact craters.
  - **Opt-In Heavy Visuals (`⚙️ Settings -> 🔬 Physics, World & View`):** Expensive visual eye-candy (2D Wave PDE FBOs, 7,200 instanced swaying grass tufts, 1,100 3D wind streamlines, 96 bouncing blast boulders, per-pixel ocean derivatives, and Retina `2×` soft shadows) defaults **OFF** for smooth laptop frame rates and can be enabled with one click—backed by an automatic **`< 38 FPS` Frame-Time Governor** that dynamically sheds heavy effects if frame times dip.
  - **🌗 Day/Night Cycle (`⚙️ Settings -> 🔬 Physics, World & View`, on by default):** ~6-minute day (Off/Slow/Normal/Fast) with a moving sun, warm sunrise/sunset, a blue-lit readable night (~40% brightness), stars and glowing city lights—purely visual, it never changes game rules or outcomes.
  - **Off-Thread Web Worker LLM & GPU Frame Pacing ([`src/web/llm-worker.mjs`](../src/web/llm-worker.mjs)):** Runs WebGPU `queue.submit()` dispatches, `.npz` unpacking, and CPU-f32 fallback GEMMs inside a dedicated Web Worker with inter-token GPU frame pacing so 3D rendering stays smooth while commanders think and stream tokens live.
- **Freshwater (`💧`), Timber (`🪵`) & Ore (`⛏`) Siege RTS + Full 360° Meta Quest WebXR:**
  - **Three-Resource Combined-Arms Economy:** Tracked harvesters gather crystal ore, fell regrowing 3D timber forests, and haul freshwater from coastal desalination pumping stations; severing or blockading enemy water pumps triggers dehydration attrition across cities and garrisons.
  - **Full 360° Meta Quest / Horizon OS WebXR (`🥽 Enter 360° Quest VR`):** Opaque `28 km` stereo clip range (`depthFar: 28000`), automatic `0 MB` `1.87M` instant-model selection on headset browsers, and a lightweight `72/90 Hz` stereo profile for quad-rotor FPV drone flight.
  - **Unified `⚙️ System Settings`, Custom Hugging Face Repo Modal & 24 MB Sharded Disk Cache:** Stream any `owner/repo`, `owner/repo@branch`, Hugging Face link, or `.npz` URL into WebGPU with persistent 24 MB browser disk-shard caching and an unobscured floating `File ▾` menu.

## Power Rules (`⚡` Energy, Nuclear Reactors & Wind Turbines)

All numbers live in `HT_POWER` / `HT_DAMAGE` / `HT_MAX_ROUNDS` in [`src/web/browser-arena.mjs`](../src/web/browser-arena.mjs), the single rulebook used by the browser game, localhost, the probes and training data.

- **Match length:** `HT_MAX_ROUNDS = 32` rounds (was 16). With no knockout the match ends after round 32 and is scored on HP, cities, tanks and pumps.
- **Energy:** each side starts with **40 ⚡** (cap 300) and gets **+4 ⚡/round** from a small baseline grid.
- **Energy costs:** every missile launch (`fire`, `cut_water`, `strike_reactor`) costs **15 ⚡**; arming the ABM costs **10 ⚡**. Without enough energy the order fails (`fire_no_energy`, `cut_water_no_energy`, `strike_reactor_no_energy`, `abm_no_energy`, −6/−7 pts) and no warhead or interceptor is used. Tanks, troops and everything else need no energy.
- **Nuclear reactor — `[ACTION: build_reactor]`** (aliases `reactor`, `nuclear`, `power_plant`; plain words like "build a nuclear power plant" also work): **120 ore**, max 2 per side. It comes online on the 2nd economy tick after the order, then makes **+20 ⚡/round** as long as it can draw **6 💧/round** of cooling water (taken after pump inflow and city/troop drain). With less than 6 💧 left it **scrams** and makes 0 ⚡ that round. So cutting enemy water also cuts their power.
- **Meltdown:** any warhead that lands within **24 m** of a *running* reactor (a deliberate `[ACTION: strike_reactor]`, or a `fire` / `cut_water` impact that happens to land there) melts it down: owner **−10 HP**, reactor destroyed, and the owner's ore income (per-round income and `harvest`) is **halved for 4 rounds** (irradiated). A hit on a scrammed reactor or a construction site destroys it with no meltdown. An armed ABM intercepts reactor strikes the same way it intercepts pump strikes.
- **Wind turbine — `[ACTION: build_wind]`** (aliases `wind`, `wind_turbine`, `wind_farm`, `turbine`): **60 ore**, max 3 per side, online at once, no water. Each makes `min(9, 2 + 1.2·|w|)` ⚡/round, where `|w|` is the horizontal SEL wind speed (`sel_wx_js`, `sel_wz_js`) at its hub, 30 m above its site. Hub winds range from about 1 to 12 m/s depending on seed and site, so a turbine makes about 3–9 ⚡, less than a reactor.
- **Sites:** there are no fixed site lists any more. Reactors and wind turbines are built at any valid spot (see *Free placement* below); the built positions are stored in the board as `power_sites` (kept for ruins).
- **What the model sees:** the board prompt adds one clause per side, e.g. `energy=44(+24/r) reactors=1(+1 building) wind=2` (the `+N/r` forecast assumes the current water level; only your own clause has energy and a forecast), plus `(N scrammed)` inside the reactor brackets and, in your own clause only, `irr=N` when they apply. The shuffled-state ablation also scrambles energy, reactors, turbines and irradiation.
- **3D view ([`files/avatar/index.html`](../files/avatar/index.html)):** draws only what the rules state says. Three-blade turbines appear at their sites when built. Their rotors face into the local SEL wind and spin at a rate set by the same hub wind speed the rules turn into ⚡. Reactors show as a hyperboloid cooling tower with a containment dome. A construction site has a scaffold and a half-height tower. A running reactor gives off wind-drifted steam. A scrammed reactor has no steam and a flashing red lamp. After a meltdown there is a ruin with a 24 m irradiated zone until the irradiation ends. The economy HUD and the status row show `⚡energy(+income)`.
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

> **Terms.** **Simulation agent**: a model running inside the game harness together with what the harness gives it (its board prompt and eye input, its memory/KV context, and the order parser/rules pipeline that turns its text into moves). Lily, the twin and the non-twin partner are simulation agents; "model" means the weights alone (e.g. `hair-trigger-lily-85m`). Hand-written reference players are not simulation agents.

## Tech trees (West = Swarm, East = Heavy)

Each side has a fixed tech tree: **West = SWARM** (many cheap things), **East = HEAVY** (few expensive things). Lily (a simulation agent) is East, so the model plays Heavy in the probes; West is the reference player. All faction-dependent costs and damage live in one table, `HT_FACTION` in `src/web/browser-arena.mjs`, and the rules read it through `_htF(w, side)`. A faction without a field for an order doesn't have that order: it fails with `<order>_wrong_tree` (-7 pts) and spends nothing. `createHairTriggerWorld(seed, { west, east })` can swap or mirror the factions for probes.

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

## Cities: population, unit cap, unrest and defection

The skyscrapers are the civilian resource. All numbers are in `HT_POP` in [`src/web/browser-arena.mjs`](../src/web/browser-arena.mjs)
(`hairTriggerCitiesFromSkyline`, `hairTriggerPopulation`, `_htPopulationBlock`, `_htCityImpact`, `_htUnrestAll`, `_htAdvanceCities`).
These skyline cities are not the older `*_cities` counter (the abstract "districts" of `build_city`, water drain, ore
income and the round-cap score), which is unchanged.

- **Skyline (map generation, `HT_SKYLINE`):** 3-5 seeded clusters of 6-14 tall buildings (footprint 6-18 m, height
  14-90 m) on dry, not too steep ground, at least 90 m from both bases and pumps. Measured on 200 maps: 34.2 buildings and
  3.7 cities per map on average, at most 5. A structure cannot be built inside a footprint.
- **Cities and owners:** every cluster with at least one building is a city in `w.cities` (`{ id, x, z, owner, pop,
  pop0, unrest, n }`; buildings carry their `city` id). The **owner is the side whose base is nearer the city's centre**
  (the mean of its building centres), decided once at map generation. Ownership is per city, not per building, so a
  whole city defects together: on the same 200 maps, 57 of 739 cities had buildings on both sides of the nearer-base
  line, and 12 maps gave one side no city at all.
- **Population:** a building holds `round(w * d * h / 1000)`; a city's `pop0` is the sum and `pop` what is left after
  hits. A side's population = **40** (its HQ town, never hit, never defects) + `pop` of every city it owns.
- **Unit cap:** `cap = min(99, floor(population / 4))`. **Supply** = troops x 1 + tanks x 3 (a heavy tank counts as 4
  tanks, so 12) + `ceil(drones / 4)`. `train_troops` (+3), `build_tank` (+3), `build_heavy_tank` (+12) and
  `build_drones` (+12 drones, so +3) **fail with `<order>_no_population`** (-7 pts, nothing spent, reason in the
  verdict) when supply after the order would exceed the cap. The order's own checks (ore, limits, tech tree) come
  first. Losing population never removes units; it only blocks new ones. Supply can never exceed 83 (23 troops, 16
  tank-equivalents, 48 drones), so the 99 ceiling never binds; it keeps the prompt number at two digits.
- **Hits:** a warhead that **lands** (makes a crater; intercepted ones do not) within (the building's half-diagonal +
  15 m) of a building centre **hits** that building's city: population -10 (not below 0), unrest +30. Otherwise a
  landing within 150 m of a building centre **shakes** the city: unrest +10. Each city counts once per warhead, every
  warhead of a salvo or rocket barrage counts, and it does not matter who owns the city (a strike near your own city
  shakes it too). Buildings are not destroyed (the view keeps drawing them). Reactor meltdowns and ABM shrapnel do not
  touch cities.
- **Enemy units:** units have no map positions in the rules, so "enemy units near the city" is modelled three ways: a
  **won `ground_offensive`** adds +15 unrest to every city of the side it beat; a **drone strike** that destroys
  something or does damage adds +10 to every city of its victim; and each economy tick a side that is **outgunned**
  (the enemy's ground power, tanks x 24 + troops x 6 + drones x 3 as in `ground_offensive`, is greater) gets +3 in each
  of its cities.
- **Calm and defection (economy tick, after dehydration and laser charges):** each city's unrest then falls by
  **calm** = 2 + 4 if its owner has an armed ABM with ammo or laser charges + `min(6, floor(garrison / (6 x cities
  owned)))`, garrison = troops + 3 x tanks. Unrest stays in 0-99. A city still at **80 or more** after that **defects**:
  the other side owns it (with its population) and its unrest resets to 40. All cities tick together. The board
  records `last_defections` and, per order, `last_city_hits`.
- **What the model sees:** your clause ends with `units=U/C unrest=M` (supply used / cap, the highest unrest among
  your cities, 0 with none). The enemy's population is not shown. To pay for it, the prompt also changed: your
  irradiation reads `irr=N` (was `irradiated=N`), the enemy clause no longer shows irradiation, and the opponent echo is
  28 characters (was 32). The shuffled-state ablation scrambles city owners, population and unrest.
- **Reference player** (`selectStateAwareHairTriggerAction`): never orders a unit past the cap, and when one of its
  cities reaches unrest **40** (`HT_POP.protectAt`, a player setting, not a rule) it arms the ABM if it can, else trains
  troops as a garrison.
- **3D view:** the HUD economy pill shows `🏙cities pop P units U/C unrest M` per side, from the rules state. Each city has
  a thin ring in its owner's colour (West red, East cyan; it switches when the city defects, and is drawn thicker on
  the tick it defected) and an inner arc whose length is unrest / 80 (green, amber, red). Skyscraper style follows the
  **owner** (glass for a HEAVY owner, brutalist concrete for SWARM), so a defected city changes look.
- **SEL port:** the population and cap (train_troops, build_tank), city hits from single missiles and salvos, the
  ground-offensive unrest and the city tick are ported (see the SEL section). The cap of `build_heavy_tank` and
  `build_drones` and the drone-strike unrest are JS only, like those orders.
- **Measured** (reference players, 200 games per pairing, seeds 50000 + 37k, first mover alternating by game; before =
  `origin/main` at ef23883 on the same seeds; scratch scripts, not in the repo):

  | Pairing (West / East) | Wins W-E-draw before | after | Avg rounds before / after | Games where the cap blocked a unit the player wanted | Games with a defection (defections, to W / to E) | Protect orders |
  |---|---|---|---|---|---|---|
  | Swarm / Heavy | 174-26-0 | 175-25-0 | 27.3 / 28.0 | 34 (132 orders) | 61 (113: 77 / 36) | 782 |
  | Heavy / Swarm | 100-99-1 | 92-108-0 | 31.0 / 31.1 | 37 (141) | 77 (132: 34 / 98) | 977 |
  | Swarm / Swarm | 156-44-0 | 134-65-1 | 28.7 / 29.1 | 75 (445) | 118 (341: 171 / 170) | 1,095 |
  | Heavy / Heavy | 98-98-4 | 98-98-4 | 32 / 32 | 0 | 0 | 0 |

  * "Cap blocked a unit" = the player would have ordered a unit with an unbounded cap and ordered something else; no
    order failed with `*_no_population` (0 in 800 games), because the player checks the cap first.
  * The winner changed in 173 of 800 games. Win rates per pairing moved by at most 8 games in 200; the Swarm mirror's
    West edge (East takes 1.5x damage) shrank from 156-44 to 134-65.
  * **Heavy mirror: the rules change nothing.** The Heavy player builds no units here (supply stays at 6), and its warheads land on
    targets that are rarely near a city: 13 city hits in 200 games, no city reached the protect level, no defection,
    identical results.
  * **No snowball found:** in the 203 games where a side ended with more cities than it started with, that side won 91.
    Sides that start with no city (92 side-games) won 42 after vs 44 before on the same seeds. In 35 of 800 games one
    side ended with every city (both had at least one at the start). Swarm rocket barrages drive most defections
    (every rocket that lands near a city shakes it).
  * **Tuning:** first run `popPerUnit` 2, `basePop` 30: the cap blocked a unit in only 0-10 of 200 games per pairing
    (caps 50-60 vs 6-17 supply). A sweep of 50 games per pairing at 3 / 4 / 5 gave 0-16 / 0-25 / 0-36 of 50; 4 was
    chosen, and `basePop` raised to 40 so a side without a city can still reach 10 supply (with 30 it could not build
    any unit). The unrest numbers were set once (0-99 scale, to keep the prompt at two digits) and not swept.
  * **Not measured:** any model playing under these rules; whether the reference player's protection rule (ABM at
    unrest 40) is good play; anything beyond these four pairings and 200 games each.
- **Limitations:** units have no positions, so protection is abstract (garrison by count, air defence by an armed
  ABM or laser charges anywhere). Ownership at generation goes by distance to the base, so 6% of maps start one side
  with no city (its cap is then floor(40 / 4) = 10). The shipped model was trained before these rules (see the README).

## Octopus Knight

A sturdy melee bruiser. Numbers live in `HT_OCTOPUS_KNIGHT` in [`src/web/browser-arena.mjs`](../src/web/browser-arena.mjs). Each side starts with **0**. `[ACTION: build_octopus_knight]` (aliases `octopus_knight`, `knight`; spoken "octopus knight") costs **80 ore**, max **4** per side, and uses **4** supply. Ground power is **+36** (tank = 24, trooper = 6). Garrison calm counts **4**. Round-cap score counts **8**.

- **Losses:** a lost `ground_offensive` costs the loser 1 knight; the winner loses 1 knight only if the loser's pre-combat power was at least 96. A close missile base hit (the same 10 m / 0.5x rule that costs a tank) also costs 1 knight.
- **What the model sees:** the trained prompt has no knight field. Each knight is mapped onto **2 tanks** in the existing `tanks=` count (`hairTriggerPromptTankCount`). `build_octopus_knight` is not added to `HAIR_TRIGGER_ACTIONS` or the model's order list, so Lily's input shape stays the same and no retrain is required. The reference player does not order the knight. Humans can, from the sandbox **🐙+Knight** button or by typing the order.
- **3D view:** drawn from the rules count. The unit is a camera-facing billboard of the concept art (`files/avatar/textures/octopus_knight_concept.jpg`, cut out to `octopus_knight_billboard.png`) with a dark-steel fallback mesh (tentacle pauldrons, teal/violet glow) until the texture loads. View combat stats: 220 HP, speed 16.5, melee range 16 m, damage 24.

## Tank losses

Before this rule no order ever lowered `*_tanks` (or `*_heavy_tanks`, or `*_harvesters`): tanks were invulnerable, and
the opt-in wrecks view (#97) never showed a tank wreck in real play. All numbers are in `HT_TANK_LOSS` (and
`HT_FACTION.heavy.heavyTankArmor`) in [`src/web/browser-arena.mjs`](../src/web/browser-arena.mjs) (`_htLoseTanks`).
Like every other rule here it is deterministic: no randomness.

- **Tank hits.** Losses are counted in hits. Regular tanks die first, one hit each. Further hits go into the heavy
  tanks' armour: a heavy tank takes **6** hits (`heavyTankArmor`; it is worth 4 tank-equivalents, so heavy armour loses
  less ground power per hit), and the damage **accumulates** in `*_heavy_damage` (hits on the front heavy tank, never
  repaired), so single missile hits wear a heavy tank down. Hits with no tank left to take them do nothing. A destroyed
  heavy tank lowers `*_tanks` by 4 and `*_heavy_tanks` by 1.
- **Ground combat (`ground_offensive`).** Ground power p = tanks x 24 + troops x 6 + drones x 3, taken before the
  fight. The attacker still wins when its power is strictly greater, and the troop and HP losses are unchanged. New:
  * the **loser** takes max(1, floor(|p_attacker - p_defender| / 48)) hits: one per full 48 (two tanks' worth) of
    power the winner has over it, and at least one (a margin of 0-95 gives 1 hit, 96-143 gives 2, ...);
  * the **winner** takes floor(p_loser / 96) hits: beating a force of four tanks' worth (96) or more costs a tank.
  * So a repulsed attacker can lose tanks (at least one, if it has any), and a defender that repulses a strong attack
    can lose some too. 48 and 96 were chosen from the scale of the power numbers (a tank is 24) and not tuned beyond
    the baselines below.
- **Missiles.** The rules have **no tank positions** (they track counts; the 3D view places the units). So the rule is
  tied to the base: a warhead that is a **base hit** (lands, not intercepted, within 24 m of the base, as before) and
  lands **within 10 m** of the base centre destroys **1 hit** of the victim's tanks, standing for the tank park. 10 m is
  the radius at which a base hit already costs 2 districts instead of 1. It applies to `fire` and to every missile of a
  `salvo` or `precision_strike` whose warhead is at least 0.5x a standard missile (Swarm missiles 0.6x, Heavy 1x,
  precision 2.5x), **not** to Swarm rockets (0.4x). Strikes on pumps, reactors and silos do not touch tanks.
- **Not causes of tank loss (decisions):** drone strikes (tanks are what shoots the drones down, 2 per tank, and the
  strike's damage already goes to the base), ABM shrapnel (it already costs troops), meltdowns, dehydration and
  unrest. **Harvesters are still never destroyed:** they are the ore economy, the rules have no position for them, and
  destroying them would change the economy, which this change leaves alone.
- **Board and verdicts.** The verdict says what was lost (`🔥 2 East tanks destroyed (1 heavy).`, or for a salvo
  `..., 1 East tank destroyed, ...`) and the board gets `last_tank_losses` = `[{ side, tanks, heavy, cause, round }]`
  per order. The outcome kinds are unchanged (`ground_offensive`, `fire`, `salvo`, ...), so the order log, the
  in-context recap and the SEL outcome codes did not change.
- **Interactions.** Losing tanks frees unit supply (3 per tank, 12 per heavy) under the population cap, lowers the
  garrison calm of its cities (3 per tank), lowers ground power (so a side can become outgunned, +3 unrest per tick),
  and lowers the round-cap score (4 per tank-equivalent). Each enemy tank still shoots down 2 drones of a drone strike,
  so fewer tanks means more drones get through; and with a human commander, a base's tanks are part of the garrison
  that shoots down the human's recon drone (`HT_DRONE.garrison`), so that defence weakens too (not measured).
- **The board prompt did not change** (still `tanks=N`, max 397 tokens). Heavy damage is not shown.
- **3D view:** the opt-in "Keep destroyed units" setting now shows tank wrecks from these losses (it compares tank
  counts between boards; a heavy tank leaves 4 hulls since it is 4 tank-equivalents in the count), with the cause read
  from the order log.
- **SEL port:** ported, with the diff at 0 (see the SEL section).

- **Measured** (reference player vs reference player, 200 games per pairing, seeds 50000 + 37k, first mover alternating
  by game; before = `origin/main` at 9fce7ed on the same seeds; a scratch script, not in the repo; "after" is this
  rule with the reference player unchanged):

  | Pairing (West / East) | Wins W-E-draw before | after | KOs before / after | Avg rounds before / after | Tanks lost per game, W / E (after) | Games with a tank loss | Games where the cap blocked a unit (orders), before / after |
  |---|---|---|---|---|---|---|---|
  | Swarm / Heavy | 175-25-0 | 166-34-0 | 109 / 108 | 28.0 / 27.9 | 0.71 / 0.08 | 151 | 34 (132) / 31 (117) |
  | Heavy / Swarm | 92-108-0 | 97-103-0 | 55 / 52 | 31.1 / 31.1 | 0.16 / 0.86 | 181 | 37 (141) / 26 (115) |
  | Swarm / Swarm | 134-65-1 | 136-61-3 | 93 / 119 | 29.1 / 27.4 | 0.80 / 0.79 | 200 | 75 (445) / 67 (255) |
  | Heavy / Heavy | 98-98-4 | 98-98-4 | 1 / 1 | 32 / 32 | 0.01 / 0 | 1 | 0 / 0 |

  * **What destroys tanks in reference play:** missile base hits within 10 m, almost only. Tank-equivalents lost, by
    the order that destroyed them: Swarm / Heavy fire 129, salvo 28, ground_offensive 2; Heavy / Swarm fire 144,
    salvo 55, ground_offensive 5; Swarm mirror salvo 285, fire 32; Heavy mirror fire 1. The reference players almost
    never order a ground offensive (they fire whenever they can), so the ground-combat rule hardly acts here; it does
    act in random play (the SEL diff below) and for a person or a model that attacks on the ground. No heavy tank was
    lost in these 800 games (the reference players never build one).
  * **The reference players never build tanks, before or after** (0 `build_tank` / `build_heavy_tank` orders in all
    1,600 games), so a lost tank is never replaced: Swarm ends with 0.2-0.3 tanks on average, Heavy with 0.8-1.0.
    **Should the reference player rebuild tanks? Measured: no, so it was not changed.** A test rule (in the scratch
    script, applied to one seat at a time: order `build_tank` when it has no tank, 60 ore to spare and room under the
    cap, unless it is pumping water, arming ABMs or rebuilding a silo) made Swarm clearly worse and did not help Heavy,
    on the same 200 seeds:
    - Swarm rebuilding as West vs Heavy: West wins 166 → 129 (472 tanks built, 2.6 lost per game: they die again to
      missile base hits, and each costs 120 ore);
    - Swarm rebuilding as East vs Heavy: East wins 103 → 67 (452 built);
    - Heavy rebuilding as East vs Swarm: East wins 34 → 33 (13 built); as West vs Swarm: West wins 97 → 95 (37 built).
    Tanks matter to these players mainly through the round-cap score (4 per tank-equivalent), the garrison calm and the
    2 drones each one shoots down, and that is worth less than the ore.
  * **Balance:** Swarm as West still wins most games against Heavy (175 → 166 of 200 on these seeds; 9 fewer). With
    Swarm as East the split stays close to even (108 → 103 Swarm wins). The Heavy mirror is unchanged (its warheads
    almost never land within 10 m of a base: lasers and ABMs). The Swarm mirror ends by KO more often (93 → 119 games)
    and 1.7 rounds sooner; the cause was not measured (one candidate: each tank shoots down 2 drones of an enemy drone
    strike, so without tanks more drones get through). Per-game winner changes were not recorded. No balance tuning
    was done beyond this rule.
  * **Cap:** fewer games and far fewer orders where the cap blocked a unit (Swarm mirror 445 → 255 blocked orders),
    because lost tanks free supply. No order failed with `*_no_population` (0 in 1,600 games).
  * **Not measured:** any model playing under these rules; a person or a model that uses ground offensives; games with
    heavy tanks; seeds beyond these 200 per pairing.

## Human commander: avatar, decapitation and recon drone

Only a side played by a person has these (`HT_CMDR` in `src/web/browser-arena.mjs`; AI-vs-AI worlds are unchanged and
the SEL-ported subset never sees them). Turned on by the coordinator when East is human (`?east=human`) or West is
human (coop). There is no fog of war: the human sees the whole board, as the AI does (a fog-of-war version shipped in
#94 and was removed at the owner's request).

- **The avatar** (`w.<side>_cmdr`) starts at its base. You walk it in first person (👣 camera, WASD + mouse look; the
  view sends input to `/game/ht_input`). The rules move it (`hairTriggerWalkCommander`): at most `walkSpeed` 7 m/s,
  `maxStepSec` 0.5 s per input and `walkPerRound` 150 m per round, in `subStep` 2 m steps, never into water
  (ground at or below sea + `shoreMargin` 0.5 m), never up a slope steeper than `maxSlope` 0.9, never past the map
  edge. Deterministic: the same inputs give the same path. **The 👣 view is first person: the camera is the
  commander** (at the drawn body's eye height, following the rules position every frame), and your own body is not
  drawn in it. Other cameras show the body at the rules position: that side's general figure (East: Lily's VRM,
  `kaldera.vrm`; West: the Twin's VRM; both female). It has no patrol or wander, stands still without input, is not
  thrown by the view-only blast ragdoll, and lies down only when the rules kill it. A dedicated commander model can
  replace it with one line, `HT_COMMANDER_MODEL_URL` in `files/avatar/index.html` (falls back to the VRM on error).
- **Decapitation loses the match** (`end_reason: "decapitated"`, the other side wins). Causes, all from what the rules
  resolved: a new crater within `blastRadius` 24 m (12 m for a rocket crater), ABM shrapnel within 6 m, an enemy
  drone strike that got through with its target within 40 m, an enemy ground offensive while the avatar is within
  80 m of its own base, or standing within 80 m of the enemy base while it has any troops or tanks (garrison). Within
  `bunkerRadius` 10 m of its own base the avatar is safe from craters, shrapnel and drones. Friendly fire counts.
- **The AI learns where the avatar is only if it is spotted:** within 150 m of one of the AI's structures (base, pump,
  silos, reactors, standing turbines), or within 200 m of the AI's own drone-strike target that round. Then, and only
  then, the AI's board prompt gets ` leader@X,Z` (in units of 100 m) after the enemy troops, and the order `snipe`
  (a missile at the spotted position; fire control uses the exact spot) is offered. The opponent's quoted words are
  dropped from the prompt while the line shows, so the line costs no tokens in the worst case (397 with or without
  it, measured on the current main with cities). The reference player snipes when it can (or forges a warhead to).
  **The shipped model was never trained on this line or on `snipe`.**
- **The recon drone can be shot down** (`HT_DRONE`, rules-resolved, deterministic). You fly it in the 🚁 view; the
  view sends its target to `/game/ht_input` and the rules move it at most 60 m/s (`hairTriggerFlyRecon`). Near the
  enemy base its integrity (1.0) drops every second it spends in range of: the base air defence (140 m, 0.12/s), an
  armed ABM (320 m, 0.35/s), each laser (260 m, 0.25/s per laser) and the garrison (110 m, 0.02/s per troop and
  0.05/s per tank, at most 0.3/s). At 0 it is shot down where it is, by the threat that did the most damage on that
  step; the view shows it falling and burning there. A replacement launches at your base 2 round ticks later
  (`relaunchRounds`), at no cost: the economy is the SEL-ported subset and the AI's prompt, and neither knows about
  the recon drone, so it stays outside both. Losing the drone does not lose the match. Damage is not repaired until
  the drone is lost. A drone left parked also takes 20 s of fire at its position at every round tick
  (`loiterSecPerRound`), so it cannot hover over the enemy base for free. The AI's prompt says nothing about the recon drone.

## SEL rules port (in progress: economy, basic orders, missiles and salvos)

The plan is to run the rules as a batched SEL program on a GPU for self-play ([`src/sel/SEL_PORT_PLAN.md`](../src/sel/SEL_PORT_PLAN.md)). The JavaScript rulebook stays the reference; the SEL version is only trusted where a differential test shows it matches.

- **Ported (stages 0–4b):** the round economy tick (`advanceHairTriggerRoundEconomy`: water, reactors with cooling and scram, wind output from the SEL wind field, energy, laser upkeep and charges, silo construction timers, dehydration, ore income with irradiation, KO); the basic orders of `executeHairTriggerSideAction` (silence, reject_diplomacy, hold_fire, invalid_order, harvest, pump_water, craft_ammo, build_harvester, build_tank, train_troops, build_city, abm_defense arming, ground_offensive, diplomacy, move_north/south); `harden_silo`; and single missiles: `fire` (aimed by the solver, or with the order's own angle/azimuth/power), `cut_water`, `strike_reactor` and `strike_silo`, and salvos (`hairTriggerSalvoPlan`: up to 24 missiles, round-robin over the ready silos, cycling the targets with the spiral offset for repeats, each missile its own deviation, then resolved one after another against the order-time craters), with the launch-silo choice, the aim solver and trajectory over cratered terrain ([`src/sel/hair_trigger_aim.sel`](../src/sel/hair_trigger_aim.sel)), laser, decoy and ABM intercepts, ABM shrapnel fallout, reactor meltdowns, silo and turbine hits, damage and craters. Also `finalize` (KO, winner, the 32-round cap after the second mover, the outcome kind and the points). The rules are in [`src/sel/hair_trigger_rules.sel`](../src/sel/hair_trigger_rules.sel). One round is two steps (economy + first mover, second mover). Costs and damage come from the JS tables (`HT_POWER`, `HT_DAMAGE`, `HT_SILO`, `HT_FACTION`) at run time, so they are not copied.
- **Cities (population rules):** the city slots (owner, population, unrest; 5 x 3 values after the craters) and the
  skyline buildings as static inputs (up to 70: centre, half-diagonal, city slot) are in the state. Ported: the
  population and cap check of `train_troops` and `build_tank` (`*_no_population`), city hits and shakes from every
  landing warhead of a single missile or a salvo, the unrest after a won `ground_offensive`, and the city tick (outgunned,
  calm, defection). The random worlds move about half the cities next to a base or pump so warheads reach them, and draw
  owners, population and unrest from their own generator (so the existing seeds play the same orders as before).
  Measured at the final constants (CPU backend): basic orders **0 of 13,195,000** values differ (1,000 games x 32
  rounds, seed 7; all 33 ported outcome kinds reached; 1,210 city owner changes); single missiles **0 of 345,100**
  (100 x 8, seed 21; 81 city population losses, 147 owner changes); salvos **0 of 48,720** (48 x 2, seed 11, 70%
  salvos; 44 salvos, 240 missiles; 30 population losses, 74 owner changes). Planted bugs in the city rules go red
  (`test/sel-rules-diff.test.ts`): the post-defection unrest, `>=` vs `>` at the defection line, the cap divisor,
  the garrison ignoring tanks, the offensive unrest going to the wrong side, the hit population, and salvo
  missiles not reaching cities.
- **Tank losses (`HT_TANK_LOSS`):** two per-side fields were added, `heavy` (heavy tanks) and `hdmg` (heavy damage),
  and two per-side constants from `HT_FACTION` (`heavyTankGain`, `heavyTankArmor`). Ported: the tank hits of a
  `ground_offensive` (both sides, won or repulsed), of a `fire` base hit and of every salvo base hit within 10 m, and
  `_htLoseTanks` (regular first, accumulated heavy armour). The random worlds give a Heavy side 1-3 heavy tanks in about
  half the games (half of those with no regular tank left, with 0-5 hits of damage), from their own generator.
  Measured (CPU backend): basic orders **0 of 13,455,000** values differ (1,000 games x 32 rounds, seed 3; all 33 ported
  outcome kinds; 4,044 side-steps with a tank loss, 6,268 tank-equivalents and 237 heavy tanks destroyed); single
  missiles **0 of 703,800** (200 x 8, seed 21; 189 side-steps with a tank loss: 99 ground offensives, 90 fire base
  hits; 9 heavy tanks); salvos **0 of 49,680** (48 x 2, seed 11, 70% salvos; 44 salvos, 240 missiles; 31 side-steps
  with a tank loss, 21 of them salvos). Planted bugs go red (`test/sel-rules-diff.test.ts`): the loser's margin divisor,
  the winner's divisor, heavy armour one hit tougher, heavy damage not carried over, heavy tanks counted as 3
  tank-equivalents, fire base hits never killing tanks, the 10 m radius widened to 16 m, and salvo base hits never
  killing tanks (each changed the `tanks`, `heavy` or `hdmg` field).
- **Not ported:** building silos/reactors/turbines and placement, faction specials (drones, launching decoys, building lasers, heavy tanks, rocket barrage, precision strike), wrong-tree checks, and stopping play at the end of a match. A full game cannot be played in SEL yet. The order *parser* is not part of the port: SEL takes order codes (and the numbers of an explicit-coordinate fire order).
- **Test:** [`src/training/sel_rules_diff.mjs`](../src/training/sel_rules_diff.mjs) starts each game from a seeded world with every field the rules read set at random (structures are often placed near the bases and pumps so warheads reach them), plays two random orders per round (as text in JS, checked to parse as intended; as codes in SEL), and compares all 207 state values per game after every step, including the outcome kind, the points and the 15 crater slots. Measured on an M3 Ultra with `sel2metal --backend cpu` (float64):
  - with missiles (half the orders), after adding strike_silo and harden_silo: **0 of 639,200 values differ** over 200 random games × 8 rounds (16 steps each; 109 silo-strike hits, 62 hardenings). The *miss* outcomes of the aimed orders (`cut_water_miss`, `strike_reactor_miss`, `strike_silo_miss`) were not reached, because the solver almost never misses a reachable target, so those branches are **untested** (an earlier stage-3 run reached `strike_reactor_miss` once).
  - the aim solver alone ([`src/training/sel_aim_diff.mjs`](../src/training/sel_aim_diff.mjs)): 1,000 of 1,000 random shots give the same aim and hit point on `cpu` and on `metal-df64`. On `metal-f32` only 130 of 200 aims and 9 of 200 hit points match (the trajectory is 440 float32 steps), so float32 is not usable for missiles.
  - missile flight and ABM shrapnel alone ([`src/training/sel_fallout_diff.mjs`](../src/training/sel_fallout_diff.mjs)): 300 of 300 random shots give the same hit point and fallout (collateral HP, cities and units damaged), on maps with their own sea level (110 at the highest level the game draws). **Correction:** after the JS moved to a per-map sea level, the SEL fragment ground still used a fixed −8.5 m, so the port was wrong for ABM shrapnel on most maps (fixed in #64). The random full-game diff did not notice (0 of 639,200 differ with and without the bug, 200 games × 8 rounds): the bug changes the fallout of about 1 shot in 100 (3 of these 300), and intercepts are rare in random games. This check exists for that reason, and the test plants the old −8.5 m to show it goes red.
  - salvos: **0 of 45,120 values differ** over 48 random games × 2 rounds with 70% of the missile orders salvos (seed 11; 45 salvos, 245 missiles: 110 base hits, 63 silo hits of which 43 destroyed a silo, 16 meltdowns, 2 reactor hits, 1 turbine, 41 lasered, 8 ABM intercepts, 4 decoyed, 46 misses), and in two more runs of 8 games × 1 round with every missile order a salvo (seeds 3 and 7: 3 and 9 salvos, 10 and 43 missiles; the no-ammo and no-silo failures reached). `salvo_no_energy` was not reached in these runs. Salvos of more than 15 missiles cannot happen in play (the largest magazine plus one craft), so those rows of the SEL program are computed but never checked against a real salvo.
  - **Cost:** every row of the missile batch is an aim solve per game per step (SEL evaluates both sides of a select). A program that can play a salvo has 24 rows per game and is about 10× slower than one with a single row: 24 games × 4 rounds takes about 474 s on cpu with 24 rows and 57 s with 1. The harness builds 1 row when no salvo is drawn, which plays every other order exactly; a 1-row program would play only the first missile of a salvo, so it is never used when one is drawn.
  - basic orders only: 0 differences in the test's 200 games × 32 rounds, and earlier (stage 2) 0 of 35,405,000 over 5,000 games × 32 rounds.
  - `test/sel-rules-diff.test.ts` runs a 200-game basic-order check, a 24-game × 4-round single-missile check, an 8-game salvo check, the economy alone, the shrapnel check, eleven planted bugs (two in the salvo rules) and eight in the tank-loss rules (each caught; a 3% change of one aim-loss weight and a change of the salvo spiral angle from 2.399963 to 2.4, which moves the aim by about half a millimetre, were *not* caught on the small runs and are not used). It is **skipped with a message** when the `sel2metal` binary is missing, which is the case in GitHub CI today.
- **Needs a fixed sel2metal:** its cpu backend used Apple's `vDSP_vdivD`, which is 1 ulp off for about a quarter of `k / 100` on long vectors, so positions rounded like `toFixed(2)` could not match. The fix (plain IEEE division) is on sel2metal branch `fix/cpu-exact-division`. The harness checks this first and stops with exit code 2 on a build without the fix.
- **What this does not show:** random orders from random states are not the states real games reach; they are only covered as far as these resemble them. No rule here uses randomness (the JS rules have none), so this says nothing about noise handling.
- **Speed: SEL is much slower here.** 200 games × 16 steps with missiles: the `sel2metal` process took 369 s on cpu, the JS loop 26 s (including recording the state). The aim solve dominates: every step solves for every game, also when nobody fires. Basic orders alone: 50 games × 16 steps in 1.3 s. Not a like-for-like benchmark and not optimised.

```bash
SEL2METAL=~/dev/sel2metal/build/sel2metal node src/training/sel_rules_diff.mjs --games 40 --rounds 8                # with missiles
SEL2METAL=~/dev/sel2metal/build/sel2metal node src/training/sel_rules_diff.mjs --games 1000 --rounds 32 --no-missiles
SEL2METAL=~/dev/sel2metal/build/sel2metal node src/training/sel_aim_diff.mjs --shots 200                            # the aim solver alone
SEL2METAL=~/dev/sel2metal/build/sel2metal node src/training/sel_fallout_diff.mjs --shots 300                       # flight + ABM shrapnel alone
```

## Win rates

Measured 2026-12-28 with `src/training/eval_winrate.mjs` (how it plays a match: [`src/training/README.md`](../src/training/README.md)).

**Setup:**

* Rules at commit `64d6ce9` (`browser-arena.mjs` sha256 prefix `7d05843e7a1d1a95`). This is before the population/cities change.
* Factions as in the game: West Swarm, East Heavy.
* Every 4-match block uses one map seed and puts player A in each seat with each side moving first. The map seeds come
  from the game's range (10000–99998) and skip the training generator's maps.
* Model: `hair_trigger_lily_85m.npz` v3 (sha256 `2d17462f…`, the HF file).
  * The game's generation call: 28-token thought, 40-token reply, temperature 0.42 for West and 0.34 for East, full 512-token context.
  * Blank eyes, no in-context recaps, sampling seeded per move.
  * Node CPU path (`FULLCTX=1`). The browser runs the same engine code on WebGPU.
* Intervals are 95% Wilson.

| Pairing (A vs B) | N | A W / L / D | A win rate | A as West | A as East | A moves first | B moves first | Mean rounds |
|---|---|---|---|---|---|---|---|---|
| model vs reference | 24 | 7 / 17 / 0 | 29.2% (14.9–49.2%) | 4/8/0 | 3/9/0 | 4/8/0 | 3/9/0 | 29.9 |
| model vs random | 24 | 21 / 3 / 0 | 87.5% (69.0–95.7%) | 9/3/0 | 12/0/0 | 11/1/0 | 10/2/0 | 28.3 |
| model vs model | 8 | West 1, East 7 | n/a (mirror) | | | | | 32.0 |
| reference vs random | 200 | 195 / 5 / 0 | 97.5% (94.3–98.9%) | 96/4/0 | 99/1/0 | 98/2/0 | 97/3/0 | 25.5 |
| reference vs reference | 200 (100 distinct) | West 176, East 24 | n/a (mirror) | | | first mover won 88/200 | | 27.9 |

What this shows:

* **The model plays worse than the reference player it was trained to imitate.** It wins 29% against it. The interval
  (15–49%) only just excludes an even match. 85% agreement per board is not enough to keep the reference's strength
  over 32 rounds.
* **The gap is in the West (Swarm) seat.**
  * West vs the reference: the reference wins 88/100 distinct games (80–93%); the model wins 4/12 (14–61%).
  * East vs the reference: the reference wins 12/100 (7–20%); the model wins 3/12 (9–53%).
  * In the mirror, East won 7 of 8, the reverse of the reference mirror. N is small.
* **The model beats random play** (88%), but less clearly than the reference does (98%). All 3 of its losses to random
  came as West.
* **Orders:**
  * The model never wrote an unparseable order or stayed silent: 0 of 1,899 moves (95% interval 0–0.2%). The game would
    have scored such a reply as `invalid_order` or `silence`, a lost turn.
  * The rules refused 183 of 1,899 model orders (9.6%). The rules refused none of the reference player's: 0 of 717 in these matches, 0 of 5,074 against random. The most common refusals:
    `drone_strike` with no drones (47), `cut_water` when the enemy has no pumps left (29), and `abm_defense` with no
    interceptor, already armed or without energy (40).
* **Seat matters more than move order under these rules.** Between two reference players, West wins 88% and the first
  mover 44% (35–54%). The reference player is deterministic, so its mirror has 100 distinct games.
* **Speed:** 29 s per model move with one process on an M3 Ultra. With 12–16 processes in parallel plus other jobs, it
  was 35–68 s (median 51 s per match). A match against a scripted player is about 30 model moves.

Summary JSON: [`docs/results/winrate_2026-12-28_summary.json`](results/winrate_2026-12-28_summary.json). The raw per-match rows (about 1 MB) are not in git.

**Not measured:** play against humans, with vision on, other checkpoints (v2, the 382M/1.6B zigzag models), with
in-context recaps, or under the population/cities rules. After a rules change or retraining, rerun the harness. Each row
records the rules commit and the checkpoint hash.

## Prompt size

The board prompt must leave room for a reason and an order inside the model's 512-token context. The order list is plain names for your own tree (`Reply [ACTION: name], name in: build_reactor build_wind ... fire.`; the parser still reads `[ACTION: name]`). The prompt carries no wind line (the aim solver, not the model, uses wind), the enemy clause has no energy and no reactor or turbine detail, clauses use one bracket (`silos=1(main down,+1 building,2 lost)`), the opponent echo is capped at 28 characters (was 32, shortened for the population clause) and the build-failure reason at 20. The worst case over all four faction pairings and both seats (4 silos in mixed states, 3 turbines, reactors, irradiated, 48 drones, 12 decoys, 2 lasers, a build error, long opponent text, and the seat owning 5 cities with the cap at 99 and unrest at 99; `test/hair-trigger-behavioral.test.ts`) is measured with the real `default-bpe.json` and must stay at or under 400 tokens. **Measured max: 397 tokens** (395 before the population clause, which costs about 15; `irr=`, dropping the enemy's irradiation and the shorter echo paid for most of it). A fresh board is 302 (was 289). The human-commander line (` leader@X,Z`, only when an AI side has spotted a human avatar) costs 0 in the worst case because the quoted opponent words are dropped while it shows (`test/human-commander.test.ts`, 397 with the line).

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
   - *(Measured under older rules. Under the rules at `64d6ce9` it no longer holds: the first mover wins 44% and West wins 88%; see [Win rates](#win-rates).)* *Which order helps which faction:* in this engine **the second mover wins every episode, for either faction**, because it sees and answers the first mover's action inside the same round. Moving second as Swarm means a KO (34 of 40 and 32 of 40); moving second as Heavy means surviving the barrages behind lasers/ABMs and winning on points at round 32. So giving the first move to a "weaker" tree would hurt it, and a fixed order cannot be balanced by cost tuning alone (rocket pads, barrage cadence, drone damage moved the margin but never took either order out of 0-100%). The default `"alternate"` is what produces the 50/50 above, so the balance numbers above are balance *over both orders*, not under either one. **The live game now honours the same setting.** `BrowserGameCoordinator` and the localhost arena player resolve `first_side` per game (`"alternate"` = West first in game 1, East first in game 2, and so on; `west` / `east` pin a side) and store it on the world. With East first, East acts on the board and West answers inside the same round, with the same prompts, streaming bubbles, Sleep & Learn recording, ABM/solver worker paths and Human Commander mode (when the human plays West and East moves first, East opens the round, then the human is prompted). The round-32 cap ends the game after the *second* mover's action, so both sides always get all 32 actions. The transcript says "East moves first this game" and the HUD shows `▶ EAST moves first`. The model's prompt reports the opponent's *last* action as before: when East moves first that is West's action from the previous round, and in round 1 there is none (`init`, no clause). The worst-case prompt is unchanged at 395 tokens (tests assert <= 400 for both orders).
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

- [`.github/`](../.github/) — CI and GitHub Pages static WebGPU deployment workflows.
- [`src/`](../src/) — Pure-SEL terrain/ocean/ballistics equations ([`src/sel/hair_trigger_ballistics.sel`](../src/sel/hair_trigger_ballistics.sel)), `.sel -> WebGL2` compiler, WebGPU BPE engine ([`src/web/`](../src/web/)), simulation network ([`src/engine/sim-net/`](../src/engine/sim-net/)), and local Blue-Green hot-reload server ([`src/scripts/blue-green-serve.mjs`](../src/scripts/blue-green-serve.mjs)).
- [`files/`](../files/) — 3D WebGL2/VRM viewport template (`files/avatar/`), built static WebGPU bundle (`files/web/`), procedural biome assets, and screenshots.
- [`test/`](../test/) — Automated test suites (`npm test` inside `src/`).

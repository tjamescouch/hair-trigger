# arena-rulebook

single authoritative deterministic rule engine governing economy, asymmetric factions, free placement, ballistic and ground combat, civilian cities, human commander survival, prompt formatting, and match coordination.

## state

- match clock and turn state: round (`1..32`), `first_side` (`west`, `east`, or `alternate`), real-time mode flag with per-side command and silo cooldown timestamps, order log, and match verdict (`done`, `winner`, `end_reason`)
- per-side fortress and economy reserves: `100` starting HP (`0` = defeat, no floor), crystal ore, freshwater (`0` triggers dehydration attrition and reactor scram), coastal water pumps, harvesters, energy (`40` start, `+4`/round baseline, `300` cap), irradiation timer (`4` rounds at `0.5x` ore income after meltdown), and ammo magazine
- asymmetric faction assignment: West defaults to `swarm` (cheap `3`-energy `0.6x` missiles, `12`-round magazine, fragile pads, `build_drones`, `drone_strike`, `launch_decoys`, `rocket_barrage`) and East defaults to `heavy` (`15`-energy `1.0x` missiles, `6`-round magazine, tough silos, `build_heavy_tank`, `build_laser`, `precision_strike`)
- free-placed infrastructure slots and coordinates: up to `4` missile silos (online/building/destroyed, hit count, hardened flag, revealed-on-fire flag), up to `2` coastal nuclear reactors (`+20` energy/round consuming `6` water/round, `24` m meltdown radius when running), and up to `3` wind turbines (`min(9, 2 + 1.2 * |w_hub|)` energy/round at `30` m hub height, `15` m hit radius)
- ground forces and armor damage: infantry troops, regular battle tanks (`1` hit each), heavy battle tanks (`4` tank-equivalents, `6` accumulated hits to destroy), and per-turn `last_tank_losses`
- electronic warfare and air defense state: armed ABM flag and interceptor reserve (stops `1` warhead per arming, triggers mid-air shrapnel fallout), powered laser batteries (`2` warhead kills/round each with zero crater or shrapnel), and lofted radar/optical decoys (`launch_decoys`, up to `12`, each soaking `1` enemy laser charge or ABM intercept)
- skyline civilian cities (`3..5` clusters of `6..14` buildings): city owner, remaining population (`40` HQ town + owned cities), unit supply cap `min(99, floor(population / 4))`, unrest (`0..99`), calm rate, and `last_defections` (city defects to opponent when post-calm unrest `>= 80`, resetting unrest to `40`)
- optional human-side embodied assets: commander avatar position, round walk budget (`150` m in turn-based mode, unbounded in real-time mode), swimming state (`1.5x` spotting radius and ocean-current drift), `decapitations` record, and recon drone position, integrity (`0..1`), and `2`-round relaunch timer
- last-shot ballistic attribution (`last_aim`, `last_aim_ray`, `last_arc`, `last_arcs`) recording launch silo, trajectory points, impact coordinates, deterministic MINSTD LCG cannon deviation (`+-0.8` deg silo, `+-2.0` deg rocket), `commanderSource`, and `aimSource`

## capabilities

- advance round economy ticks deterministically: water inflow and drain, reactor cooling or scram, hub-wind turbine power, laser upkeep and charge refresh, silo/reactor build timers, dehydration, irradiated ore income, and city unrest/calm/defection
- parse structured `[ACTION: <name>]` orders (with optional `x`/`z` build coordinates or explicit `angle`/`azimuth`/`power` barrel parameters) and clause-level negation-aware natural language so negated clauses (`"do not launch"`, `"reject ceasefire"`) never trigger the negated action
- validate free placement of silos, reactors, and wind turbines against sea level (`> sea + 3` m), structure-specific terrain slope caps (`0.45` silo, `0.30` reactor, `0.60` turbine), map half bounds, `40` m structure spacing, craters, building footprints, and `120` m coastal reach for reactors, or deterministically rank a `20` m candidate grid when coordinates are omitted
- resolve single-missile strikes, multi-silo ripple salvos (up to `24` warheads with `7 * sqrt(j)` m target-repeat spiral offsets), drone strikes, rocket barrages, ground offensives, bilateral treaties, commander movement/spotting (`leader@X,Z` unlocking `snipe`), and deterministic recon drone AA attrition
- attribute every ballistic launch unmistakably between default solver auto-aim (`aimSource: "sel_argmin_solver"`, appending `[🧮 Auto-Aim: default SEL solver aimed barrel — order picked target only]`) and explicit barrel parameters (`aimSource: "explicit_angles"`, appending `[🎯 Direct Aim: explicit angle/power — no solver]`)
- format compact per-seat board prompts (`formatHairTriggerPrompt`) and optionally prepend up to `2` rule-resolved `<= 40`-token post-match recaps (`hairTriggerMatchRecap`)
- coordinate turn-based lockstep matches (with configurable `first_side`) and continuous real-time RTS matches where distinct West and East engines execute concurrently under per-side cooldowns
- provide a deterministic faction-aware heuristic baseline (`selectStateAwareHairTriggerAction`) and policy probe runner (`runHairTriggerPolicyProbe`)
- execute the full rulebook as a batched GPU selection calculus recurrence (`hair_trigger_rules.sel`) [partial: stages 0-4b (economy tick, basic orders, harden_silo, single missiles including strike_silo, salvos, deterministic tank losses, and base city population/unrest/defection) match JS with 0 differences on float64 cpu, while free structure placement, faction specials and electronic warfare (launch_decoys, build_laser, build_drones, drone_strike, rocket_barrage, precision_strike, build_heavy_tank), wrong-tree checks, human commander/recon drone rules, and match-end halting remain JS-only, and float32 GPU trajectories diverge over 440 steps (9/200 hit points match) with float64 SEL missile runs currently slower than V8 JS]
- track individual map coordinates and destruction for harvesters and ground platoons [partial: ground units and harvesters are tracked as per-side counts; tank missile losses tie to base hits within 10 m and harvesters are indestructible]
- advance physical ground-platoon and amphibious assaults across `.sel` terrain slopes (`<= 0.44` heavy tank, `<= 0.60` harvester, `<= 1.15` infantry) and shallow-water straits so armored columns visibly march, draw artillery fire, and contest neutral cities on the map [not-implemented: embodied ground-platoon maneuver]
- deploy mobile smoke/chaff thermal-obscurant canisters and radar-jammer decoys that physically blind enemy pure-pixel retinal cameras and FPV recon drones inside a wind-advected `.sel` smoke plume without cheating text state [not-implemented: pure-pixel visual countermeasures]
- trigger coastal tsunami run-up and harbor flooding from megaton shallow-water ocean impacts, coupling `2D` shallow-water wave surge momentum into coastal pump, reactor-intake, and low-lying unit damage [not-implemented: shallow-water impact wave coupling]
- resolve fallible ballistic bracketing & forward-observer spotting where first-salvo wind uncertainty narrows only as a human/AI walks a commander or flies an FPV drone into line-of-sight of the splash crater (`bracketing` artillery loop) [not-implemented: forward-observer wind bracketing]
- record deterministic compact seed + timestamped action-log match replays with an instant post-match " War-Room Replay & Kill-Cam Scrub" timeline (including split-screen `96 x 96` West vs East AI retina playback showing what each VLM actually saw when it pulled the trigger) [not-implemented: deterministic match replay & dual-retina kill-cam]

## interfaces

exposes:
- `createHairTriggerWorld`, `advanceHairTriggerRoundEconomy`, `parseHairTriggerOrder`, `executeHairTriggerSideAction`, `executeHairTriggerSideActionAsync` - deterministic world lifecycle and order execution
- `formatHairTriggerPrompt`, `hairTriggerMatchRecap`, `selectStateAwareHairTriggerAction`, `runHairTriggerPolicyProbe` - prompt formatting, ICL recap generation, and baseline evaluation
- `hairTriggerPlacementCheck`, `hairTriggerAutoSite`, `hairTriggerWalkCommander`, `hairTriggerFlyRecon`, `hairTriggerCommanderSpotted` - spatial placement and embodied commander/drone rules
- `BrowserGameCoordinator` - match state machine driving turn-based and concurrent real-time RTS play

depends on:
- [ballistics-and-world-physics](ballistics-and-world-physics.md)
- [browser-vlm-engine](browser-vlm-engine.md)

## invariants

- one rulebook governs browser play, localhost play, pixel Gym stepping, baseline probes, and SFT dataset generation with zero randomness outside world-seed initialization and shuffled-board diagnostic ablations
- every worst-case board prompt across all faction pairings, seats, mixed structure states, `5` cities, build failure notice, and spotted `leader@X,Z` token encodes to `<= 400` BPE tokens (measured maximum `397` tokens in `default-bpe.json`)
- orders lacking energy, ammo, ore, online silos, valid build terrain, population supply cap, or matching faction tech tree fail cleanly without spending resources
- round-cap scoring at round `32` triggers only after the second mover completes its turn so both sides receive an equal number of turns

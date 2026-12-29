# arena-rulebook

single authoritative deterministic rule engine governing economy, asymmetric factions, free placement, ballistic and ground combat, civilian cities, human commander survival, prompt formatting, and match coordination.

## state

- match clock and turn state: round (`1..32`), first-mover policy (`west`, `east`, or `alternate`), real-time Go-Ham mode flag (enabled by default in browser play) with per-side command and silo cooldown timestamps, order log, and match verdict (`done`, `winner`, `end_reason`)
- per-side fortress and economy reserves: `100` starting HP (`0` = defeat, no floor), crystal ore, freshwater (`0` triggers dehydration attrition and reactor scram), coastal water pumps, harvesters, energy (`40` start, `+4`/round baseline, `300` cap), irradiation timer (`4` rounds at `0.5x` ore income after meltdown), and ammo magazine
- asymmetric faction assignment: West defaults to `swarm` (`3`-energy `0.6x` missiles, `12`-round magazine, fragile pads, drone fabrication, drone strikes, radar/optical decoys, rocket barrages) and East defaults to `heavy` (`15`-energy `1.0x` missiles, `6`-round magazine, reinforced silos, heavy battle tanks, laser batteries, precision strikes)
- free-placed infrastructure slots and coordinates: up to `4` missile silos (online/building/destroyed, hit count, hardened flag, revealed-on-fire flag), up to `2` coastal nuclear reactors (`+20` energy/round consuming `6` water/round, `24` m meltdown radius when running), and up to `3` wind turbines (`min(9, 2 + 1.2 * |w_hub|)` energy/round at `30` m hub height, `15` m hit radius)
- ground forces and armor damage: infantry troops, regular battle tanks (`1` hit each), heavy battle tanks (`4` tank-equivalents, `6` accumulated hits to destroy), and per-turn tank loss tally
- electronic warfare and air defense state: armed ABM interceptor reserve (stops `1` warhead per arming and triggers mid-air shrapnel fallout), powered laser batteries (`2` warhead kills/round each with zero crater or shrapnel), and lofted decoys (up to `12`, each soaking `1` enemy laser charge or ABM intercept)
- skyline civilian cities (`3..5` clusters of `6..14` buildings): city owner, remaining population (`40` HQ town plus owned cities), unit supply cap `min(99, floor(population / 4))`, unrest (`0..99`), calm rate, and defection ledger (city defects to opponent when post-calm unrest `>= 80`, resetting unrest to `40`)
- optional embodied human/RL assets: commander avatar position, round walk budget (`150` m in turn-based mode, unbounded in real-time mode), swimming state (`1.5x` spotting radius and ocean-current drift), decapitation record, and recon drone position, integrity (`0..1`), and `2`-round relaunch timer
- last-shot ballistic attribution recording launch silo, trajectory points, impact coordinates, deterministic MINSTD LCG cannon deviation (`+-0.8` deg silo, `+-2.0` deg rocket), commander source, and aim source (solver auto-aim vs explicit barrel angles)

## capabilities

- advance round economy ticks deterministically: water inflow and drain, reactor cooling or scram, hub-wind turbine power, laser upkeep and charge refresh, silo/reactor build timers, dehydration, irradiated ore income, and city unrest, calming, and defection
- parse structured `[ACTION: <name>]` orders (with optional `x`/`z` build coordinates or explicit `angle`/`azimuth`/`power` barrel parameters) and clause-level negation-aware natural language so negated clauses (`"do not launch"`, `"reject ceasefire"`) never trigger the negated action
- validate free placement of silos, reactors, and wind turbines against sea level (`> sea + 3` m), structure-specific terrain slope caps (`0.45` silo, `0.30` reactor, `0.60` turbine), map half bounds, `40` m structure spacing, craters, building footprints, and `120` m coastal reach for reactors, or deterministically rank a `20` m candidate grid when coordinates are omitted
- resolve single-missile strikes, multi-silo ripple salvos (up to `24` warheads with `7 * sqrt(j)` m target-repeat spiral offsets), drone strikes, rocket barrages, ground offensives, bilateral treaties, commander movement and spotting (`leader@X,Z` unlocking `snipe`), and deterministic recon drone air-defense attrition
- attribute every ballistic launch unmistakably between Selection Calculus crosswind auto-aim (`[🧮 Auto-Aim: default SEL solver aimed barrel — order picked target only]`) and explicit barrel parameters (`[🎯 Direct Aim: explicit angle/power — no solver]`)
- format compact per-seat board prompts (`<= 400` BPE tokens) and optionally prepend up to `2` rule-resolved `<= 40`-token post-match recaps
- coordinate turn-based lockstep matches (with configurable first mover) and continuous real-time Go-Ham matches where distinct West and East language models execute concurrently at their true hardware inference speeds under per-side cooldowns
- provide a deterministic faction-aware heuristic reference player and policy probe runner
- execute the rulebook as a batched GPU Selection Calculus recurrence (`hair_trigger_rules.sel`) [partial: stages 0-4b covering economy ticks, core orders, silo hardening, single missiles, salvos, tank losses, and city population/unrest/defection match JS with 0 differences on float64 CPU, while free structure placement, faction specials, electronic warfare, wrong-tree checks, embodied commander/drone rules, and match-end halting remain JS-only]
- track individual map coordinates and destruction for harvesters and ground platoons [partial: ground units and harvesters are tracked as per-side counts; tank missile losses tie to base hits within 10 m and harvesters are indestructible]
- maneuver amphibious landing craft across inter-island straits and march physical armored column formations along `.sel` terrain grade corridors (`<= 0.44` heavy tank, `<= 0.60` harvester, `<= 1.15` infantry) to draw live artillery fire and contest neutral cities [not-implemented: amphibious landing craft and armored column formations]
- deploy wind-advected `.sel` artillery smoke plumes and thermal-obscurant chaff canisters that physically occlude enemy pure-pixel AI retinas and FPV recon drones without altering text board state [not-implemented: wind-advected .sel artillery smoke plumes occluding pure-pixel AI retinas]
- record compact seed-plus-timestamped-order match logs supporting deterministic post-match warhead nose-cone kill-cam replay and synchronized dual-retina timeline scrubbing [not-implemented: deterministic match replay and warhead nose-cone kill-cam scrub]

## interfaces

exposes:
- deterministic world lifecycle, economy stepping, order parsing, and order execution functions
- seat-specific board prompt formatting, post-match recap formatting, heuristic reference policy, and policy probe runner
- spatial build-site validation, automatic site ranking, commander locomotion, recon drone flight, and spotting checks
- match coordinator driving turn-based lockstep and concurrent Go-Ham real-time RTS play

depends on:
- [ballistics-and-world-physics](ballistics-and-world-physics.md)
- [browser-vlm-engine](browser-vlm-engine.md)

## invariants

- one rulebook governs browser play, localhost play, pure-pixel Gym stepping, baseline probes, and training data generation with zero randomness outside world-seed initialization and shuffled-board diagnostic ablations
- every worst-case board prompt across all faction pairings, seats, mixed structure states, `5` cities, build failure notice, and spotted `leader@X,Z` token encodes to `<= 400` BPE tokens (measured maximum `397` tokens)
- orders lacking energy, ammo, ore, online silos, valid build terrain, population supply cap, or matching faction tech tree fail cleanly without spending resources
- round-cap scoring at round `32` triggers only after the second mover completes its turn so both sides receive an equal number of turns

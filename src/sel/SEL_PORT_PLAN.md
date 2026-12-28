# Plan: port the Hair Trigger rules to SEL (handoff brief)

This brief is for a coding agent picking up the work cold. Read it all before starting.

## Goal

Run **millions of Hair Trigger games on a GPU** (AlphaGo-style self-play) by expressing the game rules as a
**SEL program** and compiling it with **sel2metal** (Metal on the Mac Studio, CUDA on an H100). The current
JavaScript rulebook stays the **reference** until a differential test proves the SEL version matches it exactly.

## Ground truth (verified 2026-12-27, re-check before relying on it)

* **Repo:** `tjamescouch/hair-trigger`. Read `AGENTS.md` at the repo root first; its honesty rules are binding.
* **The rules live only in JavaScript:** `src/web/browser-arena.mjs` (about 4,000 lines, 56 functions). The key
  entry points are:
  * `createHairTriggerWorld`
  * `advanceHairTriggerRoundEconomy`
  * `parseHairTriggerOrder`
  * `executeHairTriggerSideAction`
  * `selectStateAwareHairTriggerAction` (the reference player)
  * `formatHairTriggerPrompt`
  * `runHairTriggerPolicyProbe`

  Constants: `HT_FACTION`, `HT_POWER`, `HT_DAMAGE`, `HT_MAX_ROUNDS` (32), `HT_FIRST_MOVER`, `HT_REPLY_TOKENS`.
* **Already in SEL:** `src/sel/hair_trigger_ballistics.sel` (50 lines). It holds the terrain and its analytic
  gradients, water, the wind field, the ocean wave step, and the aim solver `aim = @[u: [3]] …`. The JavaScript
  versions of these are generated from that file.
* **Toolchain:**
  * `sel` is the language and its Python/JAX runtime. Recurrences run as scans; indicator expressions are
    allowed; there are `draw`/`N`/`U` forms. See its `GUIDE.md`, `CHEATSHEET.md` and `docs/tour.md`.
  * `sel2metal` is the native compiler: `sel2metal run prog.sel target --data in.npz --backend cpu|metal-f32|cuda-f32 --out out.npz`.
    `make CUDA=1` builds it on Linux with NVIDIA.
  * `sel2rtl` compiles to Verilog. It is not needed here.
  * **There is no SEL→JavaScript backend.**
* **Example of a training program in SEL:** `ei-pure-sel/src/models/emergent_game_bpe.sel`, run by
  `Sel2MetalBpeRunner` (in `ei-pure-sel/emergent_inference/menagerie.py`).

## Status (update when a stage lands)

* **Tank losses (`HT_TANK_LOSS`): done (2026-12-28).** New per-side fields `heavy` and `hdmg` (heavy tanks, damage on
  the front heavy tank). Ported: tank hits from `ground_offensive` (both sides), `fire` and salvo base hits within 10 m,
  and `_htLoseTanks`. 0 differences on 1,000 x 32 basic, 200 x 8 single-missile and 48 x 2 salvo runs (numbers in
  `docs/rules-and-engine.md`); eight planted bugs caught. JS only (like their orders): rocket barrages and drone strikes
  (they never destroy tanks), precision strikes (they do; not ported, like the order).

* **Cities (population rules, `HT_POP`): done (2026-12-28).** City slots (owner, pop, unrest; up to 5) are in the
  state and the skyline buildings are static inputs (up to 70). Ported: the population cap of `train_troops` and
  `build_tank`, city hits and shakes from every landing warhead (single missiles and salvos), the unrest from a won
  `ground_offensive`, and the city tick (outgunned, calm, defection) in the economy step. JS only (like their orders):
  the cap of `build_heavy_tank` / `build_drones` and the drone-strike unrest. Diff results are in
  `docs/rules-and-engine.md` (SEL section).
* **Stage 4b (salvos): done (2026-12-28).** `hairTriggerSalvoPlan` (n = min(ammo, energy / fireEnergy, 24); ready
  silos round-robin; targets base, revealed online silos and the reactor, cycled, repeats offset on the golden-angle
  spiral) and the salvo branch of `executeHairTriggerSideAction` (every missile its own deviation, all aimed and flown
  against the order-time craters, then resolved in order: ABM, laser, decoy, reactor/silo/turbine impacts, base hits).
  All missiles of a step, single shots included, are one batch of B x SM rows (`batch` in the rules), resolved by a
  24-step loop (`sloop`). Measured on cpu: **0 of 45,120 values differ** (48 games x 2 rounds, 70% of missile orders
  salvos, 45 salvos, 245 missiles), plus two 8-game runs with only salvos. Not reached: `salvo_no_energy`. Salvos over
  15 missiles cannot happen in play. **Cost:** 24 rows per game make a step about 10x slower than 1 row (474 s vs 57 s
  for 24 games x 4 rounds); the harness uses 1 row when no salvo is drawn. Also: the map inputs of the aim solver are
  per row now (`WS`, [N, 8]) instead of globals, so one batch can mix games.
* **Stage 4a (strike_silo, harden_silo): done (2026-12-28).** `strike_silo` (target: `_htSiloTargetIndex`, a
  revealed non-main silo, online first; hit radius `HT_SILO.hitRadius`; outcome from whether this order hit any enemy
  silo) and `harden_silo`. Measured on `--backend cpu`: **0 of 639,200 values differ** over 200 random games x 8 rounds
  (seed 21; 109 silo-strike hits, 45 silo strikes lasered, 62 hardenings, 21 denied). Not reached: the *miss* outcomes
  of the aimed orders (`cut_water_miss`, `strike_reactor_miss`, `strike_silo_miss`): the solver almost never misses a
  reachable target, so those three branches are untested. `build_silo` moved to stage 5: every slot but the main one
  needs the placement rules (`_htResolveBuildSite`). Salvos are stage 4b.
* **Stage 3 (missiles): done (2026-12-28). `fire` (solved and with explicit angle/azimuth/power), `cut_water`,
  `strike_reactor`: launch silo choice (`hairTriggerPickLaunchSilo`, `_htMarkFired`), the aim solver
  (`solvePureSelArgminAim`: start point plus a 100-point grid, then a pattern search of up to 96 trials) and the
  trajectory (`integratePureSel3dArc`, with craters) in `src/sel/hair_trigger_aim.sel`, laser/decoy and ABM intercepts
  (`_htLaserOrDecoy`), the ABM shrapnel fallout (`simulateAbmInterceptShrapnelFallout`, 24 fragments x 120 steps),
  impacts on reactors (meltdown), silos (hits, destruction) and turbines (ruin), damage, craters as 15 slots. Measured on
  `--backend cpu`: **0 of 639,200 values differ** over 200 random games x 8 rounds (16 steps, half the orders missiles),
  and every missile outcome occurs except `cut_water_miss` (the solver never missed the pump in 132 shots, so the
  miss path of cut_water is untested). The aim solver alone: 1,000 of 1,000 random shots identical (aim and hit point)
  on cpu and on metal-df64. Stages 0-2 still: 0 differences on 200 games x 32 rounds of basic orders (the test).
* **Stages 0, 1 and 2: done (2026-12-28).** `src/sel/hair_trigger_rules.sel` mirrors the economy tick
  (`advanceHairTriggerRoundEconomy`) and the basic orders of `executeHairTriggerSideAction` (silence, reject_diplomacy,
  hold_fire, invalid_order, harvest, pump_water, craft_ammo, build_harvester, build_tank, train_troops, build_city,
  abm_defense arming, ground_offensive, diplomacy, move_north/south) with `finalize` (KO, winner, round cap after the
  second mover, outcome kind, points). `src/training/sel_rules_diff.mjs` plays random orders through both; numbers and
  limits are in the "SEL rules port" section of `docs/rules-and-engine.md`. Measured: **0 of 35,405,000 values differ** over 5,000 random
  games x 32 rounds (96 steps each) on `--backend cpu`, and every one of the 29 outcome kinds of the ported orders occurs.
* **How the program is laid out (stage 3 replaced the stage-2 layout):**
  * **One state recurrence.** `X[t]` is `[B, NX]`: per-side fields at `s * NP + j`, per-game fields at `OG + j`, crater
    slots at `OC + 5 i + f`. sel2metal lowers each equation, and each function call, separately and shares no common
    subexpressions: two equations that both use the aim solver compute it twice (measured), so there is one equation.
    The layout (accessors `p_*`/`g_*`, `putP`, `setP`, `putG`, `crs`, `setC`, `crpush`) and all codes are generated by
    the harness from its field lists.
  * **Compute once, pass down.** A function *argument* is computed once however often the body uses it. So the
    expensive or deeply nested results are computed once and passed as arguments: the missile result `M [B, 6]` (hit
    point, fallout), and every decision of the order in a packed per-side tensor `W [B, 2, 39]` built in five levels
    (checks; intercepts; what is hit; victim values; outcome and points). Without this one step was 1.02 million IR
    operations and 4 games x 2 steps took 820 s; with it, 42 thousand and 9.5 s.
  * **Steps.** One round is two steps chosen by `phase[t]`: 1 = economy tick then the first mover's order, 2 = the
    second mover's order (0 = economy only, for the economy-only check). Per-step inputs `actor[t]`, `act[t]` (order
    code), `second[t]`, `EX[t]` (explicit fire coordinates).
  * **Actor view.** Order helpers are written for side `s` as the actor; `mine(actor)` keeps the actor's column and
    `sw()` (swap sides) moves effects onto the victim.
  * **Integer fields change by adding deltas** (exact in float64); the two float fields (`z`, `y`) are set with `setf`
    (a select), never by adding a difference, which would round.
  * **Codes are fixed for later stages:** outcome codes cover every `actionKind` the JS can return, ported or not.
* **Departures from the plan as written, and things found:**
  * **The rules use no randomness at all** (checked 2026-12-28: in `browser-arena.mjs` above the probes, `Math.random`
    and `rng()` appear only in the world seed and in `shuffleHairTriggerBoardView`, the ablation view). Intercepts,
    decoys and lasers are decided by state. So there is no noise tensor, and principle 5 applies only if a random rule
    is added later.
  * "Random games" are random starting states (every field the rules read is randomised) plus uniformly random orders.
    Neither side stops at `done` (that is stage 7); both implementations keep applying the same rules.
  * The order *parser* is not ported (the prompt and text are not part of the port). The harness gives the JS a fixed
    text per order and checks that `parseHairTriggerOrder` returns the intended kind.
  * Not compared, because no rule reads them: `doctrine` (set from text by build_tank/train_troops), the diplomatic
    badge text, `last_*_text`, `action_count`, `last_shooter`.
  * `.npz` is written and read by the harness itself (stored zip, float64); `src/web/npz.mjs` writes float32 only.
  * Names from the ballistics file are taken (`water`, `g`, `dt`, `H`, `drag`), so the water reserve is `h2o`. `st` is a
    SEL keyword (it starts constraints) and cannot be a parameter name.
  * **sel2metal limits and bugs met** (binaries built from sel2metal `17c752f` and `origin/main` `360fb75`):
    * A recurrence takes one time index, so `x[t, b]` is refused; state is a whole tensor per step.
    * A state may read other states only at `t-1` (hence packing and sub-steps above).
    * An equation over `t` that does not read its own previous step is refused.
    * **Broadcasting aligns trailing axes** (numpy style): a `[B]` tensor next to a `[B, 2]` one is silently read as if
      indexed by the side. Every helper that mixes ranks uses explicit indices (`bs`, `sw`, `mine`, `sid`).
    * A scalar constant passed where a tensor is indexed (`packG(..., 0)`) is refused; pass `0 * x`.
    * **The cpu backend's division was not exact**: it used `vDSP_vdivD`, which is 1 ulp off for about a quarter of
      `k / 100` on long vectors (correct on short ones). That broke `toFixed(2)` positions. Fixed in sel2metal branch
      `fix/cpu-exact-division` (plain IEEE division); the harness refuses to run (exit 2) on a build without the fix.
    * `sel` and `sel2metal` are not installed in GitHub CI, so the test is skipped there (with a message).
  * **`metal-f32`:** every integer field matches; `z`/`y` (two-decimal positions) differ as expected for float32.
  * **Throughput: no gain measured, the SEL run is slower.** For 5,000 games x 96 steps the sel2metal process took about
    26 s (cpu) and 24 s (metal-f32), including compiling and file I/O; the JS loop took about 3 s including recording
    the state. Not optimised (every step evaluates every order branch and repacks the state). Measure properly before
    stage 8 depends on it.
* **Stage 3 findings:**
  * The JS aims with a grid plus pattern search (`solvePureSelArgminAim`), not with the SEL `aim` L-BFGS in
    `hair_trigger_ballistics.sel`; the port mirrors the JS solver step for step (nested scans: the trajectory inside the
    search).
  * V8's `Math.hypot` is not `sqrt(a*a + b*b)` (that differs in 41% of random cases): it scales by the largest argument
    and, with three arguments, sums with Kahan compensation. `hyp`/`hyp3` reproduce it (0 of 1,000,000 differ).
    Stage 1's hub wind speed used `sqrt`; it now uses `hyp`.
  * **metal-f32 is useless for missiles:** 130 of 200 aims and 9 of 200 hit points identical (the trajectory runs 440
    steps of float32). metal-df64 is exact (1,000 of 1,000) but not faster than cpu.
  * **Speed: SEL is far slower than the JS for missiles.** 200 games x 16 steps: sel2metal process 369 s on cpu, JS
    26 s. The aim solve dominates (every step solves for every game, also when nobody fires, because both branches of a
    select are evaluated).
* **Next: stage 5** (building silos, reactors and turbines, with the placement rules). Speed is the open problem:
  every row of the missile batch is an aim solve per game per step, used or not.

## Design principles

1. **One source of truth, enforced by tests.** Until SEL can generate the game's JavaScript, keep the JS as the
   reference. CI runs a differential test that fails on any divergence.
2. **Batched state, fixed shapes.** Every game is a row. Variable-length things (silos, craters, turbines,
   reactors) become fixed-size slot arrays with an "occupied" mask.
3. **One round = two recurrence steps** (economy + first mover, second mover; see Status). Orders come in as codes
   per step, `act[t]`, with the acting side `actor[t]`.
4. **Branches become indicator/`where` expressions.** No data-dependent control flow.
5. **Shared randomness.** Every random outcome (hit/miss, intercept, drone survival, placement tie-breaks) is drawn
   from **precomputed noise tensors** passed in as data. JS and SEL then consume identical noise, which is what
   makes the differential test exact.
6. **Exactness first, speed second.** Integer fields must match exactly; float fields within a stated tolerance.
   Measure throughput only after the test passes.

## Staged plan

| Stage | Scope | Done when |
|---|---|---|
| **0. Harness** | JS hook to inject noise and record full state per round. `src/training/sel_rules_diff.mjs` writes `.npz`, runs sel2metal, compares field by field. A trivial SEL program (economy tick only) to prove the plumbing. | Diff harness runs end to end on 1,000 games × 32 rounds |
| **1. Economy core** | Round economy: ore income, harvesters, water pumps/drain, dehydration, energy income, reactors (cooling and scram), wind output (from the SEL wind field at fixed hub sites), irradiation. | 0 differences over 1,000 random games |
| **2. Basic orders** | harvest, pump_water, craft_ammo, build_harvester, build_tank, train_troops, build_city, diplomacy/treaty, move_north/south, abm_defense (arming), ground_offensive. | 0 differences; all order types covered by random play |
| **3. Missiles** | fire, cut_water, strike_reactor, ABM intercepts, shrapnel fallout, damage tables, craters as fixed slots. **Aim:** call the existing SEL `aim` solver in-step, or a precomputed hit-offset table per (origin, target, wind) as a staged shortcut (state which in the README). | Exact on integer fields; floats within tolerance |
| **4. Silos and salvos** | Silo slots (main + up to 3), build/harden/strike_silo, reveal state, once-per-round firing, round-robin silo choice, salvo (ripple fire up to 24, target cycling, ABM stops one per interceptor), destroy/rebuild. | Exact |
| **5. Free placement** | Terrain-validated placement (above sea level + 3 m, slope limits per structure, own half, 40 m spacing, reactor ≤ 120 m from shore) via a **fixed candidate grid** evaluated in parallel with argmin by type preference; explicit-coordinate orders validated the same way. | Exact for auto placement, including tie-breaks |
| **6. Factions** | Swarm/Heavy tables (`HT_FACTION`), drones, drone_strike, decoys, rocket_barrage, heavy tanks, lasers, precision_strike, wrong-tree failures. | Exact for both pairings |
| **7. Turn order and end** | Alternating first mover, 32-round cap after the second mover, KO, winner. | Full games match end to end |
| **8. Self-play loop** | Batched games with a **small SEL policy network** (MLP over the board feature vector, actions as categorical), outcome reward, policy gradient/PPO or AlphaZero-style. Baselines are the JS reference players. | Policy beats the reference player (alternating first mover, held-out seeds) and the number is reported honestly |
| **9. Distil into Lily** | Use self-play games as data: board text → reason → order, train the 85M through the SEL pipeline (`src/training`), then hyperclone up. | In-game held-out evaluation, plus a win rate against the reference |

**Throughput benchmark** after stages 1, 4 and 7: games·rounds per second on Mac Studio `metal-f32`, on an H100
`cuda-f32`, and with JS in Node, all for the same subset.

## Deliverables per stage

* The `.sel` program(s) under `src/sel/` (for example `hair_trigger_rules.sel`), with comments mapping each block
  to the JS function it mirrors.
* Diff harness updates and a CI test on a small batch with `--backend cpu`. CI is Linux: build sel2metal portable,
  or skip with an explicit message if the binary is unavailable. Never pass silently.
* A README section listing what is ported, what is approximated, and the diff and throughput numbers.
* One PR per stage, branched from the latest `origin/main`. The owner merges.

## Known risks (report precisely if hit; do not hack around)

* **Control flow volume:** the JS has many early returns and order-specific branches. Each must become masked
  arithmetic. If a SEL construct is missing (for example integer modulo, or argmax with ties), report it with the
  program text and the compiler message.
* **Aim solver inside the step** may dominate the cost. Measure before choosing between in-step and a lookup table.
* **Placement grid search** is about 900 candidates per build. That's fine on a GPU, but must use the same
  tie-breaking as JS.
* **Float drift:** JS uses float64; `metal-f32` is float32. Compare on `--backend cpu` (float64) for exactness, and
  measure f32 drift separately.
* **Policy cost:** an LLM per move is far slower than the rules. Use the small SEL policy for bulk self-play and
  distil later.
* **The game still runs the JS.** Options for one true source later: a SEL→JS emitter, compiled WGSL in the
  browser, or keep JS plus the differential test permanently. Decide after stage 7.

## Rules of engagement

* Do not change gameplay while porting. If the JS has a bug, report it, fix it in JS in its own PR, then port.
* Keep the 400-token prompt test passing; the prompt is not part of the port.
* No model weights or large data in git.
* Claims need evidence: diff counts, test output, benchmark logs.

---

# Part 2: Vision plan (make the eyes real, or prove they don't help)

## Where vision stands today (verified 2026-12-27)

* **What exists:** each commander has a 96x96 first-person "eye" render (WebGL). `ingestRetinalRgba96` in
  `src/web/webgpu-bpe-engine.mjs` pools it to a **384-vector** (8x8 patches x [R, G, B, depth, relief, salience]).
  An adapter `vision0.Wv` [384 x d_model] is meant to project it into the layer-0 input.
* **Python server path** (`ei-pure-sel/scripts/kindera_server.py`): this one works. It adds the projected vector to
  every position, `h = Em[ids] + P + v`, with `||v|| <= 0.06 * mean||Em||`, and ignores it after 180 s.
* **Browser engine (the hosted game):** **not wired.** The vector is stored as `liveRetinalVec` and never read; the
  input step is `Em + P` only. The ingest also runs on the main-thread copy of the engine, not the LLM worker that
  holds the live weights.
* **Weights:** `vision0.Wv` is untrained. It is initialised from scaled embedding rows and nudged by a tiny
  predictive-coding rule that isn't tied to any task. The Hair Trigger model was fine-tuned on **text only**.
* **Measured effect:** an earlier live-vs-blank ablation on the older checkpoints found about 0.0001–0.005 nats KL
  and 0/4 top-1 flips. All three Hugging Face model cards now say this.
* **Unfinished work in progress:** a Phase A branch, `feat/vision-wiring`, in the worktree
  `scratch/hair-trigger-vision`. It has **uncommitted, untested** edits to 10 files (engine, worker, host, view,
  tests, README, AGENTS.md); its author stopped on a quota limit. **Review and test it before using any of it.**

## Phase A: wiring (no training)

1. Send the pooled vector from the main thread to the LLM worker, as a new worker message with a transferable
   Float32Array.
2. In the worker engine, compute `v = cap((r - 0.35) @ Wv)` once per update and add it to **every position** in
   `_buildTokenPosEmbedBatch`, so the GPU-fused prefill and the CPU single-token paths both get it. Mirror the
   Python cap and the staleness rule. Invalidate the KV cache when `v` changes materially.
3. Add a Settings toggle, "👁 Eyes feed the model (experimental)". **It is off by default**, and behaviour must be
   bit-identical when it's off. The online predictive update runs only where the weights live and only when
   enabled, or is removed.
4. Honest labels in the HUD, Settings, README and model cards. Show a status in the eye HUD:
   `eyes -> model: OFF | ON (|v| = x% of embedding)`.
5. Tests:
   * live ≠ blank when `Wv ≠ 0`
   * off/blank is identical to today
   * KV invalidation
   * the worker message path
   * stale vectors are ignored
6. `src/training/vision_ablation.mjs`: KL(live || blank), top-1 flips, and the change in the chosen order, on a
   fixed set of (prompt, eye) cases. Report the numbers as they are (expect ~0 before training).

## Phase B: training data where seeing matters

The images have to carry information the board text does not, or the model will learn to ignore them.

1. **Information check first.** For each candidate field, probe whether it can be decoded from the 384-vector
   (linear and small-MLP probes on held-out frames). Candidate fields: enemy silo positions/count, incoming
   missile bearing/time-to-impact, crater locations, enemy reactor/turbine presence, which structures are wrecked,
   and enemy unit masses. **Only fields that decode above chance go forward.** Report the per-field table.
2. **Frames at scale.** Two routes, chosen by measurement:
   * **(a) Real renderer.** Headless Chrome running the game fast-forwarded and logging (eye frame, board state,
     order) every turn. Perfect fidelity, slow.
   * **(b) A synthetic SEL retina.** A heightfield raycast written in SEL, using the same terrain/wind functions as
     `hair_trigger_ballistics.sel`, with structures and missiles as simple shapes, pooled to the same 384-vector.
     Compile with sel2metal (Metal/CUDA): thousands of frames per second, and it fits the batched SEL self-play
     loop (Part 1, stage 8).
   * **Domain-gap check (required for b):** render the same states with both (a) and (b); report the per-channel
     distance between the pooled vectors. Train on (b) only if the gap is small, or mix in (a) as needed.
3. **Optional fly-inspired channel.** A compound-eye style low-resolution array plus a **temporal-difference
   (motion) channel**: the change between consecutive pooled frames. Missiles in flight are motion cues.
   Validate it with the same ablations.

## Phase C: training regimen (text attenuated so the eyes must work)

* **Modality dropout with a curriculum:** in each example, replace decodable fields in the board text with `?`.
  The probability ramps from 0 to high over training. The eye frame is always present, and **the label is the
  reference order for the true state**, so the masked facts must be recovered from the image.
* **Model:** the 85M through the SEL training pipeline (`src/training`), with `vision0.Wv` trainable (and the
  trunk lightly, with an anchor). Later, the same recipe for larger models.
* **Controls:**
  * blank eyes
  * shuffled eyes (an eye frame from a different state)
  * text-only with the same masks
* **Success criterion:** per masked field, accuracy with live eyes far above all three controls, on held-out
  seeds and states. If not, report that vision does not help at this resolution. That is a valid result.
* **Only after that** may the model card and Hugging Face tags mention image input, and only for what the ablation
  shows.

## Phase D: the body (honest readout from the brain)

* Today, avatar motion comes from three sources:
  1. A 14-gesture readout `motor0.Wm` from pooled early, middle and late activations. It is partly
     hand-initialised and read from the **finished order text**.
  2. Keyword rules on text.
  3. Procedural blink, breath, gaze and lip sync.
* **Plan:**
  1. Log hidden states **during** the real reply.
  2. Find groups of units that fire together (the repo's sparse-autoencoder microscope).
  3. Learn a mapping from those groups to gesture groups, with targets from game events (intercepts, launches,
     losses).
  4. **Validate on held-out games:** does the readout predict the events better than chance and better than a
     text-keyword baseline? If not, say so and keep the gestures labelled as scripted.

## Ownership

* Phases A and B are suitable for the external coding agent, following the same rules as Part 1.
* The training runs and evaluation (Phase C) stay with the training co-pilot.

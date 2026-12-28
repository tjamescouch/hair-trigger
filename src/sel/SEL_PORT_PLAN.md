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

* **Stages 0 and 1: done for the economy tick (2026-12-28).** `src/sel/hair_trigger_rules.sel` mirrors
  `advanceHairTriggerRoundEconomy`; `src/training/sel_rules_diff.mjs` and `test/sel-rules-diff.test.ts` compare it
  with the JS. 0 of 29,700,000 values differ over 20,000 random states x 32 ticks on `--backend cpu`. Numbers and
  limits are in the README section "SEL rules port".
* **Departures from the plan as written, and things found:**
  * The tick has no randomness, so there is **no noise tensor yet**. The first random rule brings it in.
  * There are no orders yet, so "random games" are **random starting states** with the tick applied 32 times.
    Neither side stops at `done` (that is stage 7).
  * `.npz` is written and read by the harness itself (stored zip, float64); `src/web/npz.mjs` writes float32 only.
  * The program that runs is generated: constants from the JS tables + `hair_trigger_ballistics.sel` (wind) +
    `hair_trigger_rules.sel`. Names from the ballistics file are taken (`water`, `g`, `dt`, `H`, `drag`), so the
    water reserve is `h2o` in SEL.
  * **sel2metal limits met** (binary built from sel2metal `17c752f`):
    * A recurrence takes one time index, so `x[t, b]` is refused; state is a whole tensor per step (`x[t]` of shape
      `[B, 2]`), with elementwise arithmetic.
    * A state may read other states only at `t-1`. The tick's in-step chain (water, then reactor 0, then reactor 1,
      then dehydration, then ore) is therefore written as functions of the previous state and repeated in each
      equation. This will get long for orders; packing the state into one tensor with one step function is the
      likely way out.
    * An equation over `t` that does not read its own previous step is refused, so three outputs carry
      `0 * x[t-1] +`.
    * `sel` and `sel2metal` are not installed in GitHub CI, so the test is skipped there (with a message).
  * **Throughput: no gain measured** (README has the numbers). 20 outputs are requested from one process and the
    time includes compiling. Measure properly before stage 8 depends on it.
* **Next: stage 2** (basic orders). Needs the order as a per-round input tensor and the move order.

## Design principles

1. **One source of truth, enforced by tests.** Until SEL can generate the game's JavaScript, keep the JS as the
   reference. CI runs a differential test that fails on any divergence.
2. **Batched state, fixed shapes.** Every game is a row. Variable-length things (silos, craters, turbines,
   reactors) become fixed-size slot arrays with an "occupied" mask.
3. **One round = one recurrence step.** Orders come in as one-hot or categorical tensors `[B, sides, n_actions]`,
   applied in the round's move order (`first_mover` per game).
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

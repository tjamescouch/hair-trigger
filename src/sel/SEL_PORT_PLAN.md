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

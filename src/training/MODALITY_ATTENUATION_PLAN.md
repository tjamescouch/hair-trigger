# Plan: modality attenuation (text scaffolding → vision only)

This is a handoff brief for training the Hair Trigger model to play **from what it sees** and not from the board text.
It is a plan only: nothing here is implemented, trained or measured yet. Read `AGENTS.md` first. Its honesty rules apply
to every result this plan produces, and that includes negative ones.

## Goal

Train in three stages:
1. **Text scaffolding** (what exists today): board-state prompt → reason + order.
2. **Vision + text:** the same examples, plus a rendered frame of the same board state.
3. **Attenuate the text:** fade the board text out on a schedule until the model plays from the frame alone.

The model should play as well from the frame alone as from the text. If it can't, we report how close it gets.

## Ground truth (checked 2026-12-28; re-check before relying on it)

* **Text pipeline** (`src/training/README.md`):
  * `gen_ht_sft.mjs` plays matches with a mix of policies and labels every board with
    `selectStateAwareHairTriggerAction`, formatting it through the engine's `_formatMessages`.
  * `tok_ht_sft.mjs` turns those examples into game-BPE tokens.
  * `train_ht_sft_sel.py` drives `ei-pure-sel/src/models/emergent_game_bpe.sel` through `sel2metal`.
  * The prompt must stay at or under 400 BPE tokens (a test enforces this), and the context is 512 tokens.
  * There is no `score_options` module in this repo. The "options" in the prompt are the order list written by
    `formatHairTriggerPrompt`.
* **Transformer:** `src/web/sel/bpe_step.sel` mirrors `bigbabytalk/src/models/bpe.sel`. It is a pre-norm decoder: one
  qkv projection, multi-head attention, a ReLU FFN and a tied/untied output head.
* **Vision today:**
  * The browser renders a 96×96 "eye" from `lilyEyeCam` (`files/avatar/index.html`) and pools it to a
    384-number vector.
  * `webgpu-bpe-engine.mjs` attaches `vision0.Wv [384, DM]` and `vision0.Wf [384, DM]`, but in the browser it
    **never reads** `liveRetinalVec` (AGENTS.md §4).
  * Only the Python server adds the vector to the input embedding.
  * No checkpoint has been trained with vision.
* **Existing fade schedule:** in `src/python/textarena/arena_daemon.py`, `HINT_RUNG_NEURAL_PROB` sets the share of
  turns played by the same-weights twin brain instead of the oracle:
  * rungs 0 and 1: 0.0
  * rung 2: 0.5
  * rung 3: 0.8
  * rung 4: 1.0

  The labels are in `HINT_RUNG_LABELS`. We reuse the shape of this ladder (rungs 2-4) for the text fade.
* **SEL-first:** the rules are being ported to `src/sel/hair_trigger_rules.sel` (`SEL_PORT_PLAN.md`). New model code
  goes in SEL, and the JS reference is diff-tested against it. Do not add PyTorch models.

## Architecture changes (all in SEL)

1. **Patch embedding instead of the pooled 384-vector.** Split the 96×96×3 frame into 12×12 patches, which gives
   8×8 = 64 patches. Embed each one as `E_patch [432, DM]` plus a learned 2D position `P_patch [64, DM]`, and add
   `<img>` / `</img>` marker tokens.
   * This is the same kind of matmul as `qkv_proj` in `bpe_step.sel`, so it needs no new compiler features.
   * Budget: the 64 image tokens plus a text prompt of at most 400 tokens must leave room for the reason and
     order in 512. So the image is only safe at full text if the text is cut, or if L grows to 576 (needs a
     re-check of the attention memory in `sel2metal`).
   * **Alternative to measure:** 16 tokens from 24×24 patches.
2. **Modality-type embedding** `T_mod [2, DM]` (text, image), added to every token, so the model can tell the two
   apart once text starts to disappear.
3. **Text gate:** a scalar `g ∈ [0,1]` per example that multiplies the text-token embeddings (used by the gating
   option below). It is an input tensor, not a learned weight.
4. **Keep `vision0.Wv`** for one ablation, as a baseline: the pooled vector against patches.
5. **Browser / server parity:** wire the image tokens into the worker in `webgpu-bpe-engine.mjs` (today it is only
   in the Python server). Until then, any browser demo must be labelled "vision not wired".

## Data generation

* **Render frames from the same states that `gen_ht_sft.mjs` writes.** For every example, keep the full world `w`
  (seed, `sea_level`, positions, craters, structures) and render it headless with the same three.js scene and the
  `lilyEyeCam` pose.
* Store the frames as uint8 `.npz` shards **outside git**. AGENTS.md says to keep the repo lean.
* **Render several views per state:** fixed camera, jittered camera, and day/night phase (frames change with the
  tide and the lighting while the rules do not). This keeps the model from keying on pixels that carry no
  meaning.
* **Information check:** list which prompt fields can actually be seen in the frame and which cannot:
  * visible: positions, structures, craters, water level
  * not visible: energy, ore, water stock, ammo, DEFCON

  Fields that can't be seen need a **visual encoding**, i.e. HUD glyphs rendered into the frame. Otherwise
  vision-only parity is impossible by construction. Decide this before Stage 3 and write it down.
* **Counterfactual pairs** for Stage 2: the same text with a frame that differs in one decision-relevant detail,
  for example an enemy reactor that has been built or not. The label then follows the frame. This proves the
  model reads the image.
* **Regenerate whenever the rules or the prompt change**, the same rule as for text-only data.

## Attenuation schedule options (pick by measurement, not taste)

Each option uses the rung ladder with text-removal probability p = 0 / 0 / 0.5 / 0.8 / 1.0 for rungs 0-4, so it
matches `HINT_RUNG_NEURAL_PROB`. Within a rung, p can ramp linearly.

| option | what is removed | notes |
|---|---|---|
| A. Whole-prompt dropout | with prob p the board text is replaced by an empty board line | Simplest. Teaches both the full-text and no-text regimes. |
| B. Field/token dropout | each board field (or BPE token) is dropped with prob p | Smoother. Fields can be ordered by how visible they are, so non-visible fields are dropped last. |
| C. Attention masking | text tokens stay but get a large negative mask from image/answer positions with prob p | No change to sequence length. Needs a mask input in SEL. |
| D. Gating scalar | text embeddings × g, with g = 1 − p annealed per step | Continuous. Risk: the model learns to read faint text (check at g = 0 exactly). |

Recommended first try: **A + B**, keeping rung 4 fixed at p = 1. D is a later ablation.

## Metrics and gates for advancing

Evaluate on held-out boards (`src/training/eval_states.mjs`, currently 144) and on alternating-first-mover matches
(AGENTS.md: first mover matters). Always state n.

* **Stage 1 → 2:** text-only agreement with the reference player is at least the current 85.4% / 144 boards (v3; v2 had 88.9% under older rules).
* **Stage 2 → 3:**
  * Image+text is no worse than text-only (within 1 SE).
  * Counterfactual-pair accuracy is clearly above chance.
  * A blank-image ablation drops accuracy, which shows the image is used.
* **Rung k → k+1 (Stage 3):** agreement at the rung's p is within 3 points of rung 0, measured on ≥ 500 boards.
  If the gate is missed twice, stay on the rung and report it. Do not skip rungs.
* **Done:** vision-only (p = 1, text absent) against text-only parity on agreement, plus a match win-rate against
  the reference player with a CI.
* **Always report** blank-eyes and shuffled-frame ablations. Without them, any vision claim is unproven.

## Risks

* **Unseen state:** stocks and DEFCON are not visible, which caps vision-only play. Mitigate with HUD glyphs, or
  accept and report the ceiling.
* **Context budget:** image tokens compete with the 400-token prompt rule. That changes the prompt test and needs a
  retrain.
* **Shortcut learning:** the model may key on the biome palette or the skyline and not on game state. Mitigate with
  view/day jitter and counterfactual pairs.
* **Rendering cost:** headless WebGL for ~20k+ frames is slow. Batch it, and consider a simplified SEL rasteriser
  later.
* **Browser path out of date:** the engine still ignores vision. Fix that before any demo.
* **Rule churn:** the rules are still changing during the SEL port (sea level, skyline, damage). Every rule change
  invalidates the frames and the labels.

## Milestones

1. **M0:** decide the visual encoding of unseen fields; write the frame schema; render 1k frames and inspect them.
2. **M1:** SEL patch-embed + modality embedding in a copy of `emergent_game_bpe.sel`; unit-test the shapes with
   `sel2metal --backend cpu`.
3. **M2:** Stage 2 training run; gates for 2 → 3, including the counterfactual and blank-image ablations.
4. **M3:** Stage 3 rungs 2-4 with option A+B; per-rung report.
5. **M4:** wire image tokens into the browser worker; live-vs-blank-eyes ablation in the real game.
6. **M5:** model card update (what was and was not measured), with negative results included.

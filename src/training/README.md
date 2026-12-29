# Hair Trigger training pipeline

(Terms: a *simulation agent* is a model running inside the game harness with its prompt, memory and order pipeline; see AGENTS.md section 4. This pipeline trains the model, i.e. the weights.)

How the Hair Trigger checkpoints are made: supervised fine-tuning of a Lily `.npz` on
**board state -> reason + order**, where the training network, loss and optimiser are the
project's own SEL program (`ei-pure-sel/src/models/emergent_game_bpe.sel`) compiled and run by
`sel2metal` (Metal on a Mac, CUDA on NVIDIA). Python only moves data in and out of `.npz` files.

The rules are the single JS rulebook, `src/web/browser-arena.mjs`, so the training data always
matches the game exactly. **Regenerate the data and retrain after any change to the rules or the
prompt**: a model trained on an old prompt does not play the current game.

## 1. Generate examples (`gen_ht_sft.mjs`)

```bash
# 16 shards x 40 matches in parallel -> ~20k examples
for i in $(seq 0 15); do node src/training/gen_ht_sft.mjs part_$i.jsonl 40 $((i+21)) $((i*40)) & done; wait
cat part_*.jsonl > ht_sft.jsonl
node src/training/tok_ht_sft.mjs ht_sft.jsonl ht_sft_tok.jsonl      # game BPE; reports max token length
```

* States come from matches played by a mix of policies (smart / random / always-fire) so the model sees
  bad positions too. The **label** is always the hand-written reference policy's order for that board
  (`selectStateAwareHairTriggerAction`), plus a short reason that quotes numbers from the board.
* Examples use the engine's own prompt formatting (`_formatMessages`: `... said James.` / `Lily thought, "..."`).
* The board prompt plus reason plus order must fit the model's 512-token context. There is a test that the
  worst-case prompt is at most 400 tokens.

### Human commander (`leader@X,Z`, `snipe`): the shipped model was never trained on it

When a person plays a side, that side has a commander avatar (`HT_CMDR`, see `docs/rules-and-engine.md`). When an AI
side spots it, the AI's prompt gets ` leader@X,Z` and the order `snipe`; the reference player then snipes (or forges a
warhead to). `gen_ht_sft.mjs` now gives one side a commander in a share of matches (`HT_CMDR_SHARE`, default 0.3),
moved by a **scripted walker** (not a person, not a model): toward the nearest enemy structure (60%) or a random
point on its own half. A regenerated copy (not in git; same 16 x 40 matches, seeds 21-36) has **19,663 examples**
(fewer than before because decapitations end some matches early), longest 430 tokens, from 186 walker matches;
**150 prompts carry the leader line, 68 labels are `snipe` and 13 are "forge a warhead for the leader"**. That is a
small share; a model trained on it may not learn the line well, and none has been trained yet. **The default model,
`hair-trigger-lily-85m`, has never seen the line or the order.**

`cmdr_baseline.mjs` plays reference player vs reference player with one side's avatar moved by the scripted walker
(bunker / scout / wander) and reports wins, decapitations by cause and how often the leader line appeared.
Measured (`node src/training/cmdr_baseline.mjs 40 1`, 40 games per mode, first mover and walker side alternate;
scripted on both sides, so this says nothing about the model or about a person):

| walker | walker side wins | decapitations | prompts with the leader line | snipes ordered | mean rounds |
|---|---|---|---|---|---|
| bunker (stays home) | 18/40 | 0 | 0 / 1,155 | 0 | 29.0 |
| scout (walks to the nearest enemy structure) | 10/40 | 22 (all warhead impact) | 88 / 654 | 50 | 16.4 |
| wander (random point on its own half) | 18/40 | 2 (warhead impact, never spotted: stray hits) | 0 / 1,107 | 0 | 27.8 |

So walking up to the enemy as the scripted walker does is usually fatal against the reference player; 40 games per
mode is a small sample.

### Population rules (cities, unit cap, unrest): the shipped model predates them

The population rules (`HT_POP` in `browser-arena.mjs`, see `docs/rules-and-engine.md`) changed both the rules and the
board prompt: your clause now ends with `units=U/C unrest=M`, your own irradiation reads `irr=N` (was `irradiated=N`),
the enemy clause no longer shows irradiation, and the opponent echo is cut at 28 characters (was 32). **The default
model, `hair-trigger-lily-85m`, was trained before all of this.** It has never seen those fields, does not know that
unit orders can now fail with `*_no_population`, and was never shown the reference player's new "protect the cities"
orders. Expect it to order units past the cap (each such order fails and spends nothing) and to ignore unrest.

Retrain plan (not started; nothing on Hugging Face was changed):

1. Regenerate the SFT data with the current rules (step 1 above, same 16 x 40 matches, seeds 21-36). A regenerated
   copy made with this change (not in git; generated data stays out of the repo) has **20,464 examples**, longest
   430 tokens, every prompt with the `units=`/`unrest=` fields. Labels: build_reactor 3,885, build_silo 3,259,
   pump_water 2,250, build_wind 2,038, abm_defense 1,990, fire 1,173, rocket_barrage 1,142, build_laser 819,
   build_drones 792, craft_ammo 734, drone_strike 654, cut_water 481, launch_decoys 458, train_troops 344, salvo 315,
   precision_strike 97, strike_silo 22, strike_reactor 7, harvest 3, ground_offensive 1. 606 of the reasons are
   the new "restless cities" ones (ABM or garrison because a city reached unrest 40).
2. Fine-tune from the checkpoint behind `hair-trigger-lily-85m` (that is `lily_ht_v3_sel_85m.npz`: the same sha256,
   `2d17462f…`, as the HF file; checked 2026-12-28) rather than from the base model: most of the board is unchanged, and
   the new fields need only a short run. Start with the usual 1,500 steps at 3e-5 and compare with a from-base run of
   the same length if the agreement numbers below are poor.
3. Evaluate on held-out boards (step 3) and report, separately:
   * agreement with the reference player overall (v3: 85.4% on 144 boards; v2 had 88.9% under older rules);
   * agreement on the boards where the label is a population decision (a "protect the cities" order, or a unit
     order the cap allows), and how often the model orders a unit past the cap (a `*_no_population` failure);
   * the change in order when `units=`/`unrest=` are shuffled (does the model read them at all?).
   * win rates with `eval_winrate.mjs` (model-ref and model-random, at least 24 matches each), next to the
     pre-population baseline: 7/24 vs the reference and 21/24 vs random, at rules `64d6ce9`.
4. Only then publish a new model repo (or a new revision with a card that says which rules it was trained on), and
   update the labels in `src/web/inbrowser-host.mjs` that today say "trained before the population and tank-loss
   rules".

### Tank losses (`HT_TANK_LOSS`): the shipped model predates them too

Tanks can now be destroyed (ground combat, missile base hits within 10 m; see `docs/rules-and-engine.md#tank-losses`).
**The board prompt did not change** (`tanks=N` as before), but the states did: in the training games of the shipped
model no tank was ever lost, so it never saw a board where a side had lost its tanks. The reference player (the labels)
was **not** changed: a measured test rule that rebuilt lost tanks made it play worse (see the docs).

Regenerated with this change (step 1, same 16 x 40 matches, seeds 21-36; not in git) and compared with the same run on
`origin/main` before it (9fce7ed):

| | before | after |
|---|---|---|
| examples | 19,663 | 19,631 |
| longest (tokens) | 430 | 430 |
| prompts where your own side shows `tanks=0` | 0 | 6,921 (35%) |
| prompts with `tanks=1` | 17,622 | 11,386 |
| labels `build_tank` / `build_heavy_tank` | 0 / 0 | 0 / 0 |

Labels moved by a few percent at most (e.g. pump_water 1,971 → 2,075, train_troops 350 → 294, build_reactor 3,791 →
3,745). **Not retrained** (the shipped model is labelled "trained before the population and tank-loss rules"); the
retrain plan above applies unchanged, with this data.

## 2. Train through SEL (`train_ht_sft_sel.py`)

```bash
export EI_PURE_SEL=~/dev/ei-pure-sel SEL2METAL=~/dev/sel2metal/build/sel2metal
python3 src/training/train_ht_sft_sel.py --base lily_base_85m.npz --data ht_sft_tok.jsonl \
        --out lily_ht_85m.npz --steps 1500 --chunk-steps 50 --lr 3e-5 --backend metal-f32
```

* Loss: the SEL objective's masked supervised term only (`MsgMask`/`AnsMask`/`Adv` = 0), on the reason and
  order tokens; the board prompt is masked out.
* 85M on an M3 Ultra: about 45 minutes for 1,500 steps. Larger models: use a CUDA build of `sel2metal` on a
  GPU box (`--backend cuda-f32`).

## 3. Check it in the game's own engine

```bash
# Held-out: 144 board states the model never trained on (12 shards of 12), full 512-token context
for i in $(seq 0 11); do node src/training/eval_states.mjs lily_ht_85m.npz $i 12 12 > ev_$i.json & done; wait
# One short match against the hand-written West (see also src/scripts/hair-trigger-probe.mjs for policy baselines)
node src/training/probe_engine_ht.mjs lily_ht_85m.npz 1 8
```

Reported: how often the order is valid, how often it equals the reference policy's order, and how often it
changes when the board is shuffled (a model that ignores the board would not change). Agreement with the
hand-written player is a ceiling for this method: the model learns to imitate it, not to beat it.

### Win rates (`eval_winrate.mjs`)

Full matches through the rulebook, played the way the game's coordinator plays them: economy tick, then the first
mover, then the second mover. The model's text goes straight into `executeHairTriggerSideAction`, so an unparseable
reply is the game's `invalid_order`: the turn is used up and nothing happens on the board.

Players:

* `model`: the game's call, `generateThoughtAndReply` with a 28-token thought, an `HT_REPLY_TOKENS` reply,
  temperature 0.42 for West and 0.34 for East, full context, blank eyes, ICL off, sampling seeded per move.
* `reference`: `selectStateAwareHairTriggerAction`.
* `random`: uniform over the offered orders that a dry run shows the rules would not refuse.

Matches come in blocks of 4 on one map: each player in each seat, and each side moving first. Every row records the
map seed, the git commit and hash of `browser-arena.mjs`, and the `.npz` sha256, so runs after a rules change or
retraining can be compared.

```bash
cd src
# pairings: model-ref model-random model-model ref-random ref-ref; resumable (rerun = continue); shard i/k per process
npm run eval:winrate -- play model-ref 24 ../wr_model-ref_s0.jsonl ~/dev/lily_ht_v3_sel_85m.npz 0/6
node training/eval_winrate.mjs summary ../wr_*.jsonl --md    # W/L/D, Wilson 95% intervals, seat and first-mover split
```

The 85M model on the Node CPU path takes about 30 s per move (one core of an M3 Ultra, with other jobs running), so
a match takes 15–25 minutes. Run several shards in parallel. The reference player is deterministic, so in `ref-ref`
the two seat assignments of a block play the same game (100 distinct games per 200 matches).

## 4. Zigzag run (`zigzag.sh`): 85M → 382M → 1.61B → 382M → 85M

One script runs the whole thing end to end. In order:

1. Regenerates the SFT data. This is required: the rules changed in #50, #53 and #56.
2. Fine-tunes at every size through the SEL toolchain.
3. Evaluates each stage on held-out boards.

Finished stages are skipped on re-run: each one leaves a `.done` marker next to its checkpoint in `WORK/ckpt/`.

```bash
# Google Colab one-command convenience script (installs deps, builds sel2metal CUDA=1, fetches base 85M, runs zigzag):
!git clone https://github.com/tjamescouch/hair-trigger.git /content/hair-trigger
!bash /content/hair-trigger/src/training/colab_zigzag.sh

# show every step (incl. the GPU request order) without running anything
src/training/zigzag.sh --dry-run --vision-scale-max off --base lily_ht_85m.npz --acquire-gpu
# local Mac (Metal), real run (uses src/training/hyperclone.py --dir up|down by default)
src/training/zigzag.sh --vision-scale-max off --base lily_ht_85m.npz --work ./zz --backend metal-f32
# resume / single stage
src/training/zigzag.sh --vision-scale-max off --base lily_ht_85m.npz --work ./zz --from sft_382m_a
```

Stages:

| stage | what it does |
|---|---|
| `sft_85m_a` | SFT at 85M |
| `up_382m` | clone up to 382M |
| `sft_382m_a` | SFT at 382M |
| `up_1610m` | clone up to 1.61B |
| `sft_1610m` | SFT at 1.61B |
| `down_382m` | clone down to 382M |
| `sft_382m_b` | SFT at 382M |
| `down_85m` | clone down to 85M |
| `sft_85m_b` | SFT at 85M |

Logs go to `WORK/logs/` (`zigzag.log` plus one log per stage), and eval JSON is written per stage.

**HyperClone up/down step (`hyperclone.py`).** Clone stages invoke `src/training/hyperclone.py --dir up|down --target <size>`
by default (overridable via `HYPERCLONE_CMD`). `--dir up` performs function-preserving 2x-width twin duplication with
interior identity layers (`85m=11L → 382m=13L → 1610m=14L`); `--dir down` performs exact block-half folding
(`1610m=14L → 382m=13L → 85m=11L`, exact algebraic left-inverse at step 0).

**Google Colab (`colab_zigzag.sh`).** Run `bash src/training/colab_zigzag.sh` in a Colab GPU notebook (A100/H100
recommended for the 1.61B rung). If Google Drive is mounted at `/content/drive/MyDrive`, checkpoints and `.done` markers
are stored in `/content/drive/MyDrive/hair_trigger_zigzag` automatically so disconnected Colab sessions resume where they
stopped. Remember to disconnect & delete the Colab GPU runtime when finished.

**GPU (`--acquire-gpu`).** The script tries H100, then A100, L4 and T4, using the request command you supply in
`ZZ_GPU_REQUEST_CMD` (`{gpu}` is substituted). It then switches to `--backend cuda-f32` and scales the batch size by
GPU memory and model size.

* On exit or failure it runs `ZZ_GPU_RELEASE_CMD`, then `ZZ_GPU_STATUS_CMD` (default `colab sessions`) to check that
  the session really stopped (AGENTS.md).
* The `colab` CLI was not installed where this was written, so no request syntax is guessed.

**`--text-attenuation dropout|field-dropout|gate`** (see `MODALITY_ATTENUATION_PLAN.md`) **fails on purpose today.**
The training network has no vision input and the checkpoints have no `vision0.*` tensors, so removing text would
just train a blind model. The error message lists what has to be built first.

## 4. Grow a model: HyperClone (`hyperclone.py`)

```bash
python3 src/training/hyperclone.py --in lily_ht_85m.npz --out lily_ht_382m_clone.npz --extra-layers 2
```

Doubles width and adds interleaved identity layers (85M -> 381.5M; 382M -> ~1.6B) while computing exactly the
same function at step 0 (verified: max |logit diff| 4.3e-14 in float64 on the v3 85M). The clone is not better
than the original until it is trained (step 2). Copied from the original implementation in
`ei-pure-sel/emergent_inference/upscale_incontext.py`, which produced the 382M and 1.6B Lily checkpoints.

### Vision ramp and text attenuation (`--vision-scale-max`, `--vision-ramp`, `--text-attenuation`)

The vision input scale ramps from 0 to X. **X defaults to 0.1**; pass `--vision-scale-max off` (or 0) to disable it.
Because the vision ramp can't take effect yet (see below), a real run needs `--vision-scale-max off` until the
training network has a vision input.

* `linear` or `cosine`: over `--vision-ramp-steps` global SFT steps (default: two stages' worth).
* `rungs`: per SFT stage, at 0, ¼, ½, 1 and 1 of X.

The text-removal probability follows `--attn-schedule`. The default `0,0,0.5,0.8,1.0` is the arena_daemon rungs 0-4;
a `start:end` form ramps linearly instead.

Both are pure functions of the **global SFT step** (SFT-stage index × `--steps` + step within the stage), so a resumed
run continues the schedule exactly where it stopped. `--dry-run` prints the per-stage table.

How they compose: vision ramps up while text removal ramps up. The suggested ordering is that vision reaches X before
text removal exceeds 0.5; the script warns when a schedule violates this. Example:
`--vision-scale-max 0.5 --vision-ramp cosine --text-attenuation dropout` reaches the full vision scale by the end of
`sft_382m_a`, before text removal goes to 0.5 in `sft_1610m`.

**Both flags fail on purpose today** (a real run exits non-zero; a dry run prints the schedule and then says where a
real run would stop). They need three things first:

1. A vision input and a `vision0.Wv` parameter in the SEL training network. `emergent_game_bpe.sel` has none, and the
   checkpoints have no `vision0.*` tensors.
2. The scale and the text-removal probability passed to the training loop at every step.
3. Rendered frames paired with the `gen_ht_sft` board states, with blank-image and counterfactual gates.

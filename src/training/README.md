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

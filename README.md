# Hair Trigger

![Hair Trigger: two island fortresses, wind streamlines and a ballistic arc](files/images/01_hair_trigger_island_cities.png)

**Play it in the browser (WebGPU, also Meta Quest WebXR): [tjamescouch.github.io/hair-trigger](https://tjamescouch.github.io/hair-trigger/)**

Hair Trigger is a two-player missile and resource strategy game in which a small language model commands one side. Two
island bases, West and East, trade turns: each turn a side reads a compact text board and replies with a reason and an
order, such as `[ACTION: salvo]` or `[ACTION: build_reactor]`. The rules resolve the order, and a 3D view shows what
they resolved: wind-bent missile arcs, ABM intercepts, craters, reactors, wind turbines and silos.

The model runs in the browser on WebGPU. The physics (terrain, wind field, ballistics) is written once in
[Selection Calculus](src/sel/hair_trigger_ballistics.sel) (`.sel`) and compiled to WebGL2, WGSL, JavaScript and Python.

| Rainforest base with harvesters and a water station | Settings and physics options |
| :---: | :---: |
| ![West base with harvesters, forest and water station](files/images/02_hair_trigger_west_fortress_rts.png) | ![Settings popup](files/images/03_hair_trigger_coop_and_settings.png) |

## Status: what is and isn't true today

- **The default model (`SmolVLM-256M-Instruct` via `hf2sel`):** by default, the browser streams Apache-2.0
  [`HuggingFaceTB/SmolVLM-256M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) directly from
  Hugging Face (`safetensors` → Selection Calculus tensors + fused WebGPU `RMSNorm` + `RoPE` + `GQA` + `SwiGLU`, zero
  Python or PyTorch required), instructed automatically with the universal **Hair Trigger Commander** system prompt
  (`HT_COMMANDER_SYSTEM_PROMPT`, with one-click doctrine presets in the System Prompt bar and Context Inspector).
- **The SFT fine-tune (`Hair Trigger Lily 85M`, `?model=ht`):** [`tjamescouch/hair-trigger-lily-85m`](https://huggingface.co/tjamescouch/hair-trigger-lily-85m)
  (available in the model dropdown or via `?model=ht`, raw board without a system prompt) was trained to imitate a hand-written
  reference player and agrees with it on 85.4% of 144 held-out boards (123/144; the 88.9% quoted here before was v2's).
  **It was trained before the population rules** (cities, unit cap, unrest; see below): it has never seen the
  `units=` / `unrest=` board fields and needs retraining ([plan](src/training/README.md)).
  **It was also trained before the tank-loss rules** (tanks destroyed in ground combat and by missile base hits within
  10 m, [docs](docs/rules-and-engine.md#tank-losses)): no tank was ever lost in its training games.
- **Win rates (measured 2026-12-28 with `src/training/eval_winrate.mjs`, rules at commit `64d6ce9`):** these rules are
  from before the population rules. They already differ from the rules the model card says it was trained on (PR #44):
  later changes include cannon accuracy, base placement, sea level and East taking 1.5x damage. Blank eyes, seats and first mover
  balanced, 95% Wilson intervals.
  **The model loses to the reference player it imitates: 7 wins, 17 losses in 24 matches (29%, 15–49%).**
  It beats a random legal player 21 of 24 (88%, 69–96%). The reference player beats the same random player
  195 of 200 (98%, 94–99%). The model never wrote an unparseable order (0 of 1,899 moves), but the rules refused about
  10% of its orders (for example `drone_strike` with no drones), and they never refused the reference player's.
  Not measured: the current rules (population, the human commander, tank losses), play against humans, with vision on, or other
  checkpoints. The details are in [docs/rules-and-engine.md](docs/rules-and-engine.md#win-rates).
- **Playing as a human, you are on the ground:** your commander avatar walks the map in first person and can be
  killed by what the rules resolve (warheads, salvos, shrapnel, drone strikes, enemy troops); that loses the match.
  You can also fly a recon drone, which the enemy's air defences can shoot down (rules-resolved; you get a new one two
  rounds later). There is no fog of war: you and the AI both see the whole board, but the AI learns where your
  commander is only when it spots you. The shipped model was not trained on that `leader@` line or the `snipe` order;
  only the reference player uses them so far. Details: [docs](docs/rules-and-engine.md#human-commander-avatar-decapitation-and-recon-drone).
- **No fakes:** speech and thought bubbles show the model's raw output. There is no canned fallback text and no
  hand-tuned logit mask. The 3D view shows only what the rules resolved.
- **Vision is wired in but untrained:** the eye image is added to the model's input in the browser engine. The
  checkpoints were trained on text only, and a small ablation (24 boards) showed no gain. Settings → Vision input can
  turn it off.
- **Seat matters more than move order (rules at `64d6ce9`, before population):** between two reference players,
  West (Swarm) won 88 of 100 distinct games (80–93%) and the first mover won 44 of 100 (35–54%). An earlier probe,
  under older rules, had the second mover winning every game. Fair comparisons put each player in both seats and
  alternate who moves first.
- **SEL port of the rules (for GPU self-play) is partial:** the economy, basic orders, missiles, salvos and the city
  rules (population cap, hits, unrest, defection) match the JavaScript rulebook exactly in differential tests. Building, placement and faction specials are not ported yet.

The details, numbers and limits are in [docs/rules-and-engine.md](docs/rules-and-engine.md).

## How a game works

- **Resources:** ore, water and energy (⚡). Harvesters gather ore; pumps bring water; reactors (which need cooling water)
  and wind turbines make energy.
- **Missiles:** each launch costs ammo and energy. An argmin solver aims through a 3D wind field. ABMs, lasers and
  decoys can stop warheads; ABM shrapnel drifts with the wind.
- **Silos, reactors and turbines** are built where you choose, or at an automatic site. All of them can be destroyed
  and rebuilt. A **salvo** fires up to 24 missiles from every ready silo at once.
- **Two tech trees:** West plays **Swarm** (cheap missiles, drones, decoys, rocket barrages) and East plays **Heavy**
  (expensive missiles, lasers, heavy tanks, precision strikes).
- **Cities are the civilian resource:** the skyscraper clusters belong to the nearer base at the start. Their
  population (from building size) sets a cap on troops, tanks and drones. Warheads landing on or near a city cost
  population and raise unrest, as do lost ground battles, drone strikes and being outgunned; an armed ABM, lasers and a
  garrison calm it. A city whose unrest stays at 80 or more defects to the other side.
- A match lasts at most 32 rounds; a side at 0 HP loses.

## Documentation

| | |
|---|---|
| [examples/](examples/README.md) | Gallery: screenshots of the in-browser game with the 85M model playing, each captioned with what is and isn't model output |
| [docs/rules-and-engine.md](docs/rules-and-engine.md) | The rules in full (power, silos and salvos, tech trees, placement), engine features, prompt budget, baselines and known limitations |
| [src/sel/SEL_PORT_PLAN.md](src/sel/SEL_PORT_PLAN.md) | Porting the rules to SEL for batched GPU self-play: stages, status and measurements |
| [src/training/README.md](src/training/README.md) | Training data and the SEL training toolchain |
| [AGENTS.md](AGENTS.md) | Working rules for contributors (human or AI) and the current verified facts |

## Loading Custom Hugging Face Models (`hf2sel` On-the-Fly & Offline `.sel`)

Hair Trigger's in-browser WebGPU engine (`src/web/hf2sel-loader.mjs`) can stream and hot-swap external open-weights Hugging Face `safetensors` repositories (such as Apache-2.0 `SmolVLM-256M-Instruct`, `SmolLM2-135M-Instruct`, `Qwen2.5-0.5B-Instruct`, `Llama`, `Gemma`, and `GPT-2`) directly in the browser—zero Python or PyTorch required:

1. **On-the-fly in the browser**:
   - Open the model selector in the top toolbar (or **Settings → Model**) and choose **Load Hugging Face Repo or `.npz` URL**.
   - Click the **`SmolVLM-256M (hf2sel)`** preset (or paste `HuggingFaceTB/SmolVLM-256M-Instruct`, `HuggingFaceTB/SmolLM2-135M-Instruct`, or any `owner/repo` hosting `config.json` + `*.safetensors` + `tokenizer.json`), then click **Stream & Load**.
   - `hf2sel-loader.mjs` streams the `BF16`/`F16`/`F32` `safetensors` shards, lowers them into Selection Calculus tensor layout (`RMSNorm + RoPE + GQA + SwiGLU/GeGLU`), binds `tokenizer.json`, and hot-swaps the weights into WebGPU. *(Note: in-browser `hf2sel` currently runs the 30-layer GQA text decoder of `SmolVLM-256M-Instruct`; for full end-to-end 512×512 SigLIP + `4×4` pixel-shuffle vision-tower execution and training in `sel2metal`, use the standalone [`tjamescouch/hf2sel`](https://github.com/tjamescouch/hf2sel) CLI below.)*
2. **Offline `(model.sel, tensors.npz)` export for `sel2metal` training & GPU evaluation**:
   ```bash
   git clone https://github.com/tjamescouch/hf2sel.git && cd hf2sel
   pip install -e ".[hub]"
   python3 -m hf2sel HuggingFaceTB/SmolVLM-256M-Instruct -o ./smolvlm_sel --seq-len 128
   sel2metal run ./smolvlm_sel/model.sel logits --data ./smolvlm_sel/tensors.npz --backend metal-f32 --out ./logits.npz
   ```

## Run locally

```bash
cd src
npm install
npm run build
npm run build:web
npm test

# Serve on http://localhost:5174 with blue-green hot reload:
node scripts/blue-green-serve.mjs 5174
```

## Repository layout

- [`src/web/browser-arena.mjs`](src/web/browser-arena.mjs): the rulebook, the one source of the rules for the game, probes and training data.
- [`src/sel/`](src/sel/): Selection Calculus sources (terrain, wind and ballistics; the rules port).
- [`src/web/`](src/web/): the WebGPU language-model engine, its worker and the in-browser host.
- [`files/avatar/`](files/avatar/): the 3D view; [`files/web/`](files/web/) is the built static bundle (generated).
- [`test/`](test/): the test suites (`npm test` inside `src/`).

## License

MIT.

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

- **The model:** the default is [`tjamescouch/hair-trigger-lily-85m`](https://huggingface.co/tjamescouch/hair-trigger-lily-85m)
  (v3, the same file as the local `lily_ht_v3_sel_85m.npz`: identical sha256). It was trained to imitate a hand-written
  reference player and agrees with it on 85.4% of 144 held-out boards (123/144; the 88.9% quoted here before was v2's).
- **Win rates (measured 2026-12-28, `src/training/eval_winrate.mjs`):** full matches under the rules at commit
  `64d6ce9`, blank eyes, seats and first mover balanced, 95% Wilson intervals.
  **The model loses to the reference player it imitates: 7 wins, 17 losses in 24 matches (29%, 15–49%).**
  It beats a random legal player 21 of 24 (88%, 69–96%). The reference player beats the same random player
  195 of 200 (98%, 94–99%). The model never wrote an unparseable order (0 of 1,899 moves), but the rules refused about
  10% of its orders (for example `drone_strike` with no drones), and they never refused the reference player's.
  Not measured: play against humans, with vision on, other checkpoints, or the population/cities rules. The details are in
  [docs/rules-and-engine.md](docs/rules-and-engine.md#win-rates).
- **No fakes:** speech and thought bubbles show the model's raw output. There is no canned fallback text and no
  hand-tuned logit mask. The 3D view shows only what the rules resolved.
- **Vision is wired in but untrained:** the eye image is added to the model's input in the browser engine. The
  checkpoints were trained on text only, and a small ablation (24 boards) showed no gain. Settings → Vision input can
  turn it off.
- **Seat matters more than move order (current rules):** between two reference players, West (Swarm) won 88 of
  100 distinct games (80–93%) and the first mover won 44 of 100 (35–54%). An earlier probe, under older rules, had the
  second mover winning every game. Fair comparisons still put each player in both seats and alternate who moves first.
- **SEL port of the rules (for GPU self-play) is partial:** the economy, basic orders, missiles and salvos match the
  JavaScript rulebook exactly in differential tests. Building, placement and faction specials are not ported yet.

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
- A match lasts at most 32 rounds; a side at 0 HP loses.

## Documentation

| | |
|---|---|
| [examples/](examples/README.md) | Gallery: screenshots of the in-browser game with the 85M model playing, each captioned with what is and isn't model output |
| [docs/rules-and-engine.md](docs/rules-and-engine.md) | The rules in full (power, silos and salvos, tech trees, placement), engine features, prompt budget, baselines and known limitations |
| [src/sel/SEL_PORT_PLAN.md](src/sel/SEL_PORT_PLAN.md) | Porting the rules to SEL for batched GPU self-play: stages, status and measurements |
| [src/training/README.md](src/training/README.md) | Training data and the SEL training toolchain |
| [AGENTS.md](AGENTS.md) | Working rules for contributors (human or AI) and the current verified facts |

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

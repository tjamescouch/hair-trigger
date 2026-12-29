# pixel-gym-and-training

pure-pixel embodied gymnasium reinforcement-learning bridge, sft dataset generator, sel2metal training and hyperclone zigzag pipeline, and differential/win-rate evaluation suite.

## state

- localhost binary WebSocket session (`?gym_ws=ws://127.0.0.1:PORT`) exchanging `9`-D `float32` motor vectors for `24 + H * W * 3` byte RGB frame packets
- SFT rollout shards (`gen_ht_sft.mjs`) and BPE-tokenized prompt/target records (`tok_ht_sft.mjs`) with prompt loss masked out
- HyperClone Zigzag stage checkpoints and `.done` markers across `85M (11L) <-> 382M (13L) <-> 1.61B (14L)`
- win-rate evaluation logs recording map seed, `browser-arena.mjs` commit/sha256, checkpoint `.npz` sha256, seat, first mover, outcome, and Wilson `95%` confidence intervals

## capabilities

- expose `HairTriggerPixelEnv` (`gymnasium.Env`) delivering pure `(H, W, 3)` `uint8` WebGL canvas RGB pixels from the `1.6` m commander eye or FPV recon drone camera (including the physical launcher barrel ray and spread cone) with zero HTML DOM HUD text, zero text prompts, zero `[ACTION: ...]` strings, and `info = {"round": int}`
- map `9`-D continuous/discrete embodied motor actions (`move_fwd`, `move_strafe`, `look_dyaw`, `look_dpitch`, `view_select`, `aim_daz`, `aim_del`, `aim_dpower`, `action_slot` `0..16`) directly into walking/swimming, drone flight, manual barrel slewing, explicit-angle `fire`/`salvo`, and build/defense buttons against either instant `opponent="reference"` or live WebGPU `opponent="model"`
- generate ~`20`k diverse board-to-reason-and-order SFT examples from mixed exploration policies labeled by `selectStateAwareHairTriggerAction` and verify worst-case token length fits the `512`-token context
- fine-tune `.npz` checkpoints through the Selection Calculus training network (`emergent_game_bpe.sel`) compiled by `sel2metal` (`metal-f32` or `cuda-f32`)
- upscale (`85M -> 382M -> 1.61B` via `2x`-width twin duplication and interleaved identity layers) and downscale (`1.61B -> 382M -> 85M` via exact block-half left-inverse folding) with `<= 4.3e-14` step-0 float64 logit drift (`hyperclone.py`, `zigzag.sh`, `colab_zigzag.sh`)
- run seat-balanced and first-mover-balanced `4`-match evaluation blocks (`eval_winrate.mjs`), `144`-board held-out agreement and shuffled-board ablations (`eval_states.mjs`), `24`-board vision scale sweeps (`vision_ablation.mjs`), and JS-vs-SEL differential rule checks (`sel_rules_diff.mjs`, `sel_aim_diff.mjs`, `sel_fallout_diff.mjs`)
- train vision-grounded checkpoints via modality-dropout and vision-scale ramp flags (`--vision-scale-max`, `--text-attenuation`) [not-implemented: flags exit non-zero on purpose because emergent_game_bpe.sel has no vision0.Wv input parameter and paired rendered eye-frame datasets are not yet built]
- run batched GPU AlphaZero/PPO self-play and distil self-play trajectories into 85M checkpoints [not-implemented: SEL_PORT_PLAN stages 8-9 await completion of stages 5-7 of hair_trigger_rules.sel and batch aim-solver optimization]

## interfaces

exposes:
- `HairTriggerPixelEnv` (`src/python/hair_trigger_gym.py`) and opt-in `?gym_ws=` browser bridge
- `gen_ht_sft.mjs`, `tok_ht_sft.mjs`, `train_ht_sft_sel.py`, `hyperclone.py`, `zigzag.sh`, `colab_zigzag.sh` - offline training and distillation CLI tools
- `eval_winrate.mjs`, `eval_states.mjs`, `vision_ablation.mjs`, `sel_rules_diff.mjs`, `sel_aim_diff.mjs`, `sel_fallout_diff.mjs` - empirical evaluation and differential verification scripts

depends on:
- [arena-rulebook](arena-rulebook.md)
- [ballistics-and-world-physics](ballistics-and-world-physics.md)
- [embodied-viewport-and-xr](embodied-viewport-and-xr.md)
- external `sel2metal` compiler and `ei-pure-sel` model definition for offline weight training

## invariants

- `?gym_ws` is strictly opt-in and performs zero work when the query parameter is absent
- pixel Gym observations read exclusively from `renderer.domElement` so HTML HUD overlays and board coordinates never leak into RL pixel tensors
- win-rate comparisons always run in `4`-match blocks per map seed alternating both seats (West Swarm / East Heavy) and who moves first
- differential SEL rule tests skip with an explicit message rather than passing silently when the `sel2metal` binary is absent, and refuse with exit code `2` on unpatched `vDSP_vdivD` CPU division builds

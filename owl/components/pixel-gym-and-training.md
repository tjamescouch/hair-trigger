# pixel-gym-and-training

pure-pixel embodied gymnasium reinforcement-learning bridge, supervised rollout generator, sel2metal training and hyperclone zigzag pipeline, and differential/win-rate evaluation suite.

## state

- opt-in localhost binary WebSocket session (`?gym_ws=ws://127.0.0.1:PORT`) exchanging `9`-D `float32` embodied motor vectors for `24 + H * W * 3` byte RGB frame packets
- supervised rollout shards and BPE-tokenized prompt/target records with prompt loss masked out
- HyperClone Zigzag stage checkpoints and completion markers across `85M (11L) <-> 382M (13L) <-> 1.61B (14L)`
- win-rate evaluation logs recording map seed, rulebook commit and `sha256`, checkpoint `sha256`, seat, first mover, outcome, and Wilson `95%` confidence intervals

## capabilities

- expose `HairTriggerPixelEnv` (`gymnasium.Env`) delivering pure `(H, W, 3)` `uint8` WebGL canvas RGB pixels from the `1.6` m commander eye or FPV recon drone camera (including the physical launcher barrel ray and spread cone) with zero HTML HUD text, zero text prompts, zero `[ACTION: ...]` strings, and `info = {"round": int}`
- map `9`-D continuous and discrete embodied motor actions (`move_fwd`, `move_strafe`, `look_dyaw`, `look_dpitch`, `view_select`, `aim_daz`, `aim_del`, `aim_dpower`, `action_slot` `0..16`) directly into walking/swimming, drone flight, manual barrel slewing, explicit-angle `fire`/`salvo`, and build/defense orders against either the instant heuristic reference player or a live WebGPU opponent model
- generate `~20k` diverse board-to-reason-and-order supervised examples from mixed exploration policies labeled by the heuristic reference policy and verify worst-case token length fits the `512`-token context
- fine-tune `.npz` checkpoints through the Selection Calculus training network (`emergent_game_bpe.sel`) compiled by `sel2metal` (`metal-f32` or `cuda-f32`)
- upscale (`85M -> 382M -> 1.61B` via `2x`-width twin duplication and interleaved identity layers) and downscale (`1.61B -> 382M -> 85M` via exact block-half left-inverse folding) with `<= 4.3e-14` step-0 `float64` logit drift
- run seat-balanced and first-mover-balanced `4`-match evaluation blocks, `144`-board held-out agreement and shuffled-board ablations, `24`-board vision-scale sweeps, and JS-vs-SEL differential rule/ballistics/fallout checks
- train vision-grounded native checkpoints via modality-dropout and vision-scale ramp flags (`--vision-scale-max`, `--text-attenuation`) [not-implemented: training network lacks a trained visual projection input parameter and paired rendered eye-frame datasets]
- evolve pure-pixel embodied policy weights across multi-match rollouts via group-relative policy optimization (GRPO) directly from `(H, W, 3)` retinal streams and `9`-D motor trajectories without text-prompt supervision [not-implemented: multi-match pure-pixel GRPO policy weight evolution]

## interfaces

exposes:
- `HairTriggerPixelEnv` (`src/python/hair_trigger_gym.py`) and opt-in `?gym_ws=` browser WebSocket bridge
- offline supervised rollout generator, BPE tokenizer, `sel2metal` trainer, and HyperClone Zigzag CLI tools
- seat-balanced win-rate evaluator, held-out state agreement benchmark, vision ablation runner, and JS-vs-SEL differential test suites

depends on:
- [arena-rulebook](arena-rulebook.md)
- [ballistics-and-world-physics](ballistics-and-world-physics.md)
- [embodied-viewport-and-xr](embodied-viewport-and-xr.md)
- external `sel2metal` compiler and `emergent_game_bpe.sel` model definition for offline weight training

## invariants

- `?gym_ws` is strictly opt-in and performs zero work when the query parameter is absent
- pure-pixel Gym observations read exclusively from the `3`D WebGL canvas buffer so DOM HUD overlays and board coordinates never leak into RL pixel tensors
- win-rate comparisons always run in `4`-match blocks per map seed alternating both seats (`West Swarm` / `East Heavy`) and who moves first
- differential `.sel` rule tests skip with an explicit message rather than passing silently when the `sel2metal` binary is absent, and exit with code `2` on unpatched CPU vector-division builds

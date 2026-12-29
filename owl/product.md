# hair-trigger

two-island ballistic missile and combined-arms strategy game commanded client-side by vision-language models, embodied human players, and pure-pixel reinforcement-learning agents.

## components

- [arena-rulebook](components/arena-rulebook.md) - deterministic match rules, asymmetric factions, civilian cities, order parser, prompt formatter, and reference policy
- [ballistics-and-world-physics](components/ballistics-and-world-physics.md) - terrain, 3d wind field, crosswind missile solver, shrapnel fallout, ocean solvers, and 3d cloud tensor field
- [browser-vlm-engine](components/browser-vlm-engine.md) - client-side transformer and vision-language runtime, safetensors loader, sparse autoencoder microscope, and post-match adaptation
- [embodied-viewport-and-xr](components/embodied-viewport-and-xr.md) - rule-truth 3d renderer, speed-of-sound ballistic audio, binocular rangefinder, embodied walk and drone controls, and hand-tracked vr
- [pixel-gym-and-training](components/pixel-gym-and-training.md) - pure-pixel embodied reinforcement-learning bridge, supervised dataset generator, scaling pipeline, and win-rate harness

## behaviors

- [combat-turn-and-realtime-order](behaviors/combat-turn-and-realtime-order.md) - prompt assembly, concurrent or turn-based model generation, order parsing, aim attribution, rule resolution, and 3d sync
- [model-boot-and-hotswap](behaviors/model-boot-and-hotswap.md) - streaming and hot-swapping checkpoints across independent east and west inference workers
- [embodied-xr-and-pixel-gym](behaviors/embodied-xr-and-pixel-gym.md) - first-person commander locomotion, manual barrel aiming, vr hand-tracked drone flight, and pure-pixel gym stepping

## constraints

see [constraints.md](constraints.md)

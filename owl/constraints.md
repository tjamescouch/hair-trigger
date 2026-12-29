# constraints

global scientific honesty, single-rulebook, stack, prompt-budget, and rendering invariants for hair-trigger.

## scientific honesty and no fakes

> show only what the model actually generated and what the rules actually resolved: zero canned fallback replies, zero hand-patched sampler logit masks, and zero visual-only combat outcomes.

- display raw model tokens verbatim in thought and speech transcripts, even when the model outputs gibberish or malformed tags
- label scripted reference play, bootstrap candidate ranking, untrained visual adapters (`85M` pooled-patch projection), unmeasured adaptation features (post-match weight updates and in-context recaps), and rulebook-era mismatches explicitly in the interface and model cards
- report sample sizes, rulebook commit hashes, checkpoint `sha256` hashes, `95%` Wilson intervals, and negative results on every benchmark; balance all win-rate evaluations across both seats (`West Swarm` and `East Heavy`) and alternating first movers (`4`-match blocks per map seed)

## single rulebook and prompt budget

> keep `src/web/browser-arena.mjs` as the single authoritative rulebook across browser play, localhost servers, pure-pixel Gym stepping, probes, and training data; never create a duplicate Python rulebook, and enforce `0` divergences in `src/training/sel_rules_diff.mjs` for every stage ported to `src/sel/hair_trigger_rules.sel`.

> keep the worst-case board prompt at or under `400` BPE tokens (`default-bpe.json`) across all faction pairings, seats, mixed infrastructure states, `5` cities, build failure notices, and spotted commander coordinates so prompt, thought, and order always fit inside the `512`-token native context window.

- attribute every ballistic shot unmistakably in match state and referee verdicts between Selection Calculus crosswind auto-aim and explicit elevation/azimuth/power barrel aim
- regenerate supervised rollouts and retrain native checkpoints after any rulebook or prompt format change, or explicitly label older checkpoints with the rules they predate

## stack and toolchain

- run the playable game `100%` client-side in modern browsers over WebGPU (with portable CPU `F32`/`FP16` fallback), Three.js WebGL2, dedicated Web Workers for language inference and ballistic solving, `24` MB sharded IndexedDB checkpoint caching, Web Audio `HRTF` spatialization, and WebXR (`immersive-vr`, `local-floor`), requiring zero Python or PyTorch at play time
- author physical terrain, deep-water ocean dispersion, shallow-water fluxes, `3`D wind fields, architectural micro-relief surfaces, and ballistic `argmin` objectives in Selection Calculus (`.sel`), lowering shaders to flat `3`-address SSA WebGL2 (`#version 300 es`, AST depth `< 256`), WebGPU WGSL, and JavaScript ESM
- route all offline native `.npz` supervised fine-tuning and HyperClone Zigzag (`85M <-> 382M <-> 1.61B`) training exclusively through `emergent_game_bpe.sel` compiled by `sel2metal` (`metal-f32` or `cuda-f32`), never ad-hoc PyTorch model re-implementations
- rebuild `files/web/` from `files/avatar/` and `src/web/` via `cd src && npm run build && npm run build:web` and run `cd src && npm test` on changes
- commit zero model weights (`.npz`, `.safetensors`), zero generated rollout datasets (`.jsonl`), and zero prefilled public federated WebSocket endpoints to git
- license repository code and `.sel` programs under MIT while respecting bundled third-party asset notices

## performance and viewport bounds

- execute neural inference, checkpoint unpacking, post-match weight updates, ballistic `argmin` solves, and voice synthesis off the main render thread so `3`D rendering never freezes for multiple seconds
- default expensive visual-only physics (shallow-water framebuffers, `C^2` NURBS control nets, `7,200` grass tufts, `1,100` wind streamlines, blast boulders, Retina `2x` shadows) to off, and shed active heavy effects automatically in stages below `38` FPS
- clamp desktop cameras after orbit-control updates to at least `1.55` m above the maximum of analytical rules terrain, near-plane drawn mesh triangles, and live ocean waves (omitting sea level on waterless biomes)

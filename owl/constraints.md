# constraints

global scientific honesty, single-rulebook, stack, prompt-budget, and rendering invariants for hair-trigger.

## scientific honesty and no fakes

> show only what the model actually generated and what the rules actually resolved: zero canned fallback replies, zero hand-patched sampler logit masks, and zero visual-only combat outcomes.

- display raw model tokens verbatim in thought and speech bubbles, even when the model outputs gibberish or malformed tags
- label scripted reference play, bootstrap candidate ranking, untrained visual adapters (`vision0.Wv` on 85M), unmeasured adaptation features (Sleep & Learn, post-match ICL recaps), and rulebook-era mismatches explicitly in the UI, docs, and model cards
- report sample sizes, rulebook commit hashes, checkpoint sha256 hashes, `95%` Wilson intervals, and negative results on every benchmark; balance all win-rate evaluations across both seats (West Swarm / East Heavy) and alternating first movers (`4`-match blocks per map seed)

## single rulebook and prompt budget

> keep `src/web/browser-arena.mjs` as the single authoritative rulebook across browser play, localhost servers, pixel Gym stepping, probes, and SFT training data; never create a duplicate Python rulebook, and enforce `0` divergences in `src/training/sel_rules_diff.mjs` for every stage ported to `src/sel/hair_trigger_rules.sel`.

> keep the worst-case board prompt at or under `400` BPE tokens (`default-bpe.json`) across all faction pairings, seats, mixed infrastructure states, `5` cities, build errors, and spotted `leader@X,Z` lines so prompt + thought + order always fit inside the `512`-token native context window.

- attribute every ballistic shot unmistakably in `board.last_aim` and referee verdicts between default Selection Calculus crosswind auto-aim (`sel_argmin_solver`) and explicit angle/azimuth/power barrel aim (`explicit_angles`)
- regenerate SFT rollouts and retrain native checkpoints after any rulebook or prompt format change, or explicitly label older checkpoints with the rules they predate

## stack and toolchain

- run the playable game `100%` client-side in modern browsers over WebGPU (with portable CPU F32/FP16 fallback), Three.js WebGL2, Web Workers (`llm-worker.mjs`, `aim-worker.mjs`), IndexedDB `24` MB shard caching, Web Audio, and WebXR (`immersive-vr`, `local-floor`), requiring zero Python or PyTorch at play time
- author physical terrain, ocean dispersion, shallow-water fluxes, `3`D wind fields, and ballistic `argmin` objectives in Selection Calculus (`.sel`), lowering shaders to flat `3`-address SSA WebGL2 (`#version 300 es`, AST depth `< 256`), WebGPU WGSL, and JavaScript ESM
- route all offline native `.npz` SFT and HyperClone Zigzag (`85M <-> 382M <-> 1.61B`) training exclusively through `emergent_game_bpe.sel` compiled by `sel2metal` (`metal-f32` or `cuda-f32`), never ad-hoc PyTorch model re-implementations
- rebuild `files/web/` from `files/avatar/` and `src/web/` via `cd src && npm run build && npm run build:web` and run `cd src && npm test` on changes
- commit zero model weights (`.npz`, `.safetensors`), zero generated SFT datasets (`.jsonl`), and zero prefilled public DiLoCo WebSocket endpoints to git
- license repository code and `.sel` programs under MIT (respecting bundled third-party asset notices such as TextArena MIT and VRM model terms)

## performance and viewport bounds

- execute neural inference, `.npz` / `safetensors` unpacking, Sleep & Learn updates, ballistic `argmin` solves, and TTS voice synthesis off the main render thread so `3`D rendering never freezes for multiple seconds
- default expensive visual-only physics (shallow-water FBOs, `C^2` NURBS control nets, `7,200` grass tufts, `1,100` wind streamlines, blast boulders, Retina `2x` shadows) to off, and shed active heavy effects automatically below `38` FPS
- clamp desktop cameras after `orbitControls.update()` to at least `1.55` m above the maximum of analytical rules terrain, near-plane drawn mesh triangles, and live ocean waves (omitting sea level on waterless biomes)

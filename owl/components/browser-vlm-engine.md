# browser-vlm-engine

client-side web worker transformer and vision-language inference runtime with on-the-fly hugging face safetensors loading, dual retinal vision pathways, sparse autoencoder interpretability, and bounded post-match weight updates.

## state

- independent East and West model worker instances, each owning its off-thread Web Worker, weight tensors, KV cache, BPE or Hugging Face JSON tokenizer, and active commander system prompt
- loaded architecture descriptor: either native Selection Calculus `.npz` BPE decoder (`512`-token context, `28`-token Stage-1 thought, `40`-token reply) or `hf2sel`-converted Hugging Face architecture (`RMSNorm + RoPE + GQA + SwiGLU/GeGLU`, `1024`-token context, `112`-token reply, optional `12`-layer SigLIP vision tower with `4 x 4` pixel-shuffle connector)
- `24` MB sharded browser IndexedDB cache storing streamed Hugging Face `safetensors` and `.npz` checkpoints
- per-seat `96 x 96` RGBA retinal frame buffer, `384`-D pooled patch vector, vision mode (`live` or diagnostic `blank`), and KV-cache-versioned vision scale (`0..2`, default `0.1`)
- checkpoint anchor copies and edited-tensor ledger enabling bit-exact rollback of interpretability edits, weight filters, federated merges, and post-match updates
- per-target Vox Dei interrogation histories across primary, twin, and non-twin seats

## capabilities

- stream and hot-swap `BF16`, `F16`, or `F32` Hugging Face `safetensors` repositories (`HuggingFaceTB/SmolVLM-256M-Instruct` default, `SmolLM2`, `Qwen2.5`, `Llama`, `Gemma`, `GPT-2`, or custom `owner/repo@branch`) directly in the browser within `< 1e-5` logit parity against `Float64` reference forward passes
- load distinct models onto West and East seats simultaneously (via independent East and West model selectors) for asymmetric Go-Ham multi-LLM face-offs
- tokenize Hugging Face chat prompts with atomic special tokens, byte-level and metaspace merges, and individual-digit splitting
- encode live `96 x 96` commander eye renders through SmolVLM's `12` trained SigLIP encoder layers and `4 x 4` pixel-shuffle projection into native `<image>` visual tokens while disabling legacy pooled-patch bias injection
- project `384`-D pooled eye frames into token embeddings on native `.npz` checkpoints [partial: shipped 85M supervised checkpoints contain no trained visual projection weights; synthesized token-embedding projection yields 18/24 reference agreement live vs 18/24 blank on 24 held-out boards and degrades ACTION-tag formatting at scale >= 2.0]
- play Hair Trigger matches from the shipped native `85M` checkpoint (`tjamescouch/hair-trigger-lily-85m`) [partial: shipped v3 85M checkpoint predates civilian city population/unit-cap/unrest rules, tank-loss rules, and embodied commander spotting/snipe rules; under pre-population rules it achieves 29.2% win rate (7/24) vs the deterministic reference player and 87.5% (21/24) vs random legal play with 0/1,899 unparseable orders]
- run East and West inference concurrently in separate Web Workers with inter-token GPU frame pacing (defaulting to WebGPU with live Settings override to CPU `F32`/`FP16`) so faster models think and fire more often than slower opponents
- generate two-stage causally conditioned `[thought -> spoken reply]` turns on native `.npz` checkpoints and single-pass tactical reasoning plus `[ACTION: <name>]` turns on instruction-tuned models with zero canned fallbacks and zero sampler logit masks
- probe and steer internal activations via a scale-invariant Top-K Sparse Autoencoder microscope (orthonormal FFN subspace boost/ablation preserving readout and orthogonal directions to `< 1e-5`), Frobenius-norm-preserving weight filters, sparse subnetwork extraction, `14`-gesture motor readout, and Vox Dei direct `user`/`system` prose queries
- adapt weights between matches via opt-in worker-side post-match updates using match-outcome reward (`10 * result + 0.2 * turn_hp_edge_delta`) clamped to a `0.65` Frobenius trust ball [partial: updates only top readout and final FFN projection matrices via a last-layer REINFORCE approximation rather than full backpropagation, with unmeasured win-rate lift]
- adapt across matches via opt-in post-match in-context recaps [partial: shipped models were not trained on match recaps, and win-rate lift is unmeasured]
- aggregate peer weight deltas via a `5`-layer Byzantine-robust DiLoCo aggregator rejecting `NaN` payloads, scaling bombs, sign-flip attacks, and canary-loss regressions (`> 0.03` degradation triggers automatic rollback), with zero prefilled public WebSocket URLs

## interfaces

exposes:
- WebGPU and CPU `FP16`/`F32` transformer and VLM worker runtime
- Hugging Face `safetensors` parser, weight converter, and JSON tokenizer
- Top-K Sparse Autoencoder microscope, orthonormal subspace projector, and Weight Filter Lab
- Byzantine-robust federated delta aggregator
- Vox Dei direct interrogation routes (`/voxdei`, `/voxdei/targets`) and independent East/West model loader routes (`/model/west`)

depends on:
- board prompts and match outcomes from [arena-rulebook](arena-rulebook.md)
- `96 x 96` first-person eye frames captured by [embodied-viewport-and-xr](embodied-viewport-and-xr.md)

## invariants

- raw model output is returned verbatim without fallback strings or hidden logit penalties
- KV caches invalidate automatically whenever vision mode, vision scale, or retinal frame version changes
- untrained pooled-patch visual bias is strictly disabled whenever an `hf2sel` Hugging Face / VLM architecture is loaded
- rolling back edited weights restores every modified tensor bit-for-bit (`maxDiff === 0`) to the loaded checkpoint anchor

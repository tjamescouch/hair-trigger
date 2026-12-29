# browser-vlm-engine

client-side web worker transformer and vision-language inference runtime with on-the-fly hugging face safetensors loading, dual retinal vision pathways, sparse autoencoder interpretability, and bounded post-match weight updates.

## state

- primary East model instance (`engine`) and independent West model instance (`nonTwinEngine`), each backed by its own off-thread Web Worker, weight dictionary, KV cache, BPE or HF JSON tokenizer, and active system prompt
- loaded architecture descriptor: either native Selection Calculus `.npz` BPE decoder (`L = 512`, `HT_REPLY_TOKENS = 40`, `28`-token Stage-1 thought) or `hf2sel`-converted Hugging Face model (`RMSNorm + RoPE + GQA + SwiGLU/GeGLU`, `L = 1024`, `HT_HF_REPLY_TOKENS = 112`, optional `12`-layer SigLIP vision tower + `4 x 4` pixel-shuffle connector)
- `24` MB sharded browser IndexedDB cache storing streamed Hugging Face `safetensors` and `.npz` checkpoints
- live `96 x 96` RGBA retinal frame buffer, `384`-D pooled patch vector (`liveRetinalVec`), vision mode (`live` or diagnostic `blank`), and vision scale (`0..2`, default `0.1`, KV-cache versioned)
- checkpoint anchor copies (`anchorW2`, `out0.Wo`, edited tensor ledger) enabling bit-exact rollback of interpretability edits, weight filters, DiLoCo merges, and Sleep & Learn updates
- per-target Vox Dei conversation histories (`lily`, `twin`, `nontwin`)

## capabilities

- stream and hot-swap `BF16`, `F16`, or `F32` Hugging Face `safetensors` repositories (`HuggingFaceTB/SmolVLM-256M-Instruct` default, `SmolLM2`, `Qwen2.5`, `Llama`, `Gemma`, `GPT-2`, or custom `owner/repo@branch`) directly in the browser within `< 1e-5` logit parity against Float64 reference forward passes
- tokenize Hugging Face chat prompts with atomic special tokens (`<|im_start|>`, `<end_of_utterance>`), `ByteLevel`/`Metaspace` merges, and `Digits(individual_digits=true)` splitting
- encode live `96 x 96` commander eye renders through SmolVLM's `12` trained SigLIP encoder layers and `4 x 4` pixel-shuffle projection into native `<image>` visual tokens while suppressing `vision0.Wv`
- project `384`-D pooled eye frames through `vision0.Wv` into token embeddings on native `.npz` checkpoints [partial: local 85M SFT checkpoints contain no trained vision0.* tensors; vision0.Wv is synthesized from token embeddings x0.015 at load, yields 18/24 reference agreement live vs 18/24 blank on 24 held-out boards, and corrupts ACTION-tag output formatting at scale >= 2.0]
- play current full-rule Hair Trigger matches from the shipped native 85M SFT checkpoint (`tjamescouch/hair-trigger-lily-85m`) [partial: shipped v3 85M checkpoint predates civilian city population/unit-cap/unrest rules, tank-loss rules, and human commander leader@X,Z / snipe rules; under pre-population rules it achieves 29.2% win rate (7/24) vs the deterministic reference player, 87.5% (21/24) vs random legal play, 0/1,899 unparseable orders, and 9.6% rule-refused orders]
- run East (`engine`) and West (`nonTwinEngine`) inference concurrently in separate Web Workers with inter-token GPU frame pacing so faster models act at their true cadence without waiting for slower opponents
- generate two-stage causally conditioned `[thought -> spoken reply]` turns on native `.npz` checkpoints and single-pass tactical reasoning + `[ACTION: <name>]` turns on instruction-tuned HF models with zero canned fallbacks and zero sampler logit masks
- probe and steer internal activations via a scale-invariant Top-K Sparse Autoencoder microscope (`TopKSparseAutoencoder`, orthonormal subspace `ffn.W2` boost/ablation preserving `out0.Wo` and orthogonal directions to `< 1e-5`), Weight Filter Lab (`preserveNorm`, Frobenius-invariant sharpen/dull/Sobel/Laplacian), Sparse Subnetwork Extractor, `14`-gesture `motor0.Wm` readout, and Vox Dei direct `user`/`system` prose queries
- adapt weights between matches via opt-in "Sleep & Learn" in the LLM Web Worker using match-outcome reward (`10 * result + 0.2 * turn_hp_edge_delta`) clamped to a `0.65` Frobenius trust ball [partial: updates only top readout layers out0.Wo and final ffn.W2 via a last-layer REINFORCE approximation rather than full backprop, with unmeasured win-rate lift]
- adapt across matches via opt-in post-match in-context recaps (`HT_ICL`) [partial: models were not trained with match recaps, and win-rate lift is unmeasured]
- aggregate peer weight deltas via a 5-layer Byzantine-robust DiLoCo aggregator rejecting `NaN` payloads, scaling bombs, sign-flip attacks, and canary-loss regressions (`> 0.03` degradation triggers automatic rollback), with zero prefilled public WebSocket URLs

## interfaces

exposes:
- `KinderaBrowserEngine` - WebGPU and CPU FP16/F32 transformer/VLM runtime and worker proxy
- `parseSafetensorsBuffer`, `convertHfWeightsToEngine`, `HfJsonTokenizer` - `hf2sel` browser model loader
- `TopKSparseAutoencoder`, `buildOrthonormalSubspace`, `projectFfnW2SubspaceInPlace` - SAE microscope and subspace steering
- `aggregateByzantineRobustDeltas` - anti-poisoning DiLoCo swarm aggregator
- `voxDeiTargets`, `voxDeiSend` - direct `user`/`system` model interrogation routes (`/voxdei`, `/voxdei/targets`)
- `/model/west` and primary model loader routes in `inbrowser-host.mjs`

depends on:
- board prompts and match outcomes from [arena-rulebook](arena-rulebook.md)
- `96 x 96` eye frames captured by [embodied-viewport-and-xr](embodied-viewport-and-xr.md)

## invariants

- raw model output is returned verbatim without fallback strings or hidden logit penalties
- KV caches invalidate automatically whenever `visionMode`, `visionScale`, or retinal frame version changes
- untrained `vision0.Wv` bias is strictly null (`_visionBias() === null`) whenever an `hf2sel` HF/VLM architecture is loaded
- `revertEditedWeights({ all: true })` restores modified weight tensors bit-for-bit to the loaded checkpoint anchor

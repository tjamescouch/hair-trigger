# model-boot-and-hotswap

loading, caching, hot-swapping, and post-match adaptation of hugging face safetensors and native selection calculus checkpoints across independent east and west workers.

## flow

1. on browser startup, [embodied-viewport-and-xr](../components/embodied-viewport-and-xr.md) mounts the `3`D scene immediately using instant `1.87`M bootstrap engines, retaining the `0` MB instant tier automatically on Meta Quest headset browsers while queueing the default `HuggingFaceTB/SmolVLM-256M-Instruct` download on desktop (or `tjamescouch/hair-trigger-lily-85m` when `?model=ht` is set).
2. when loading a Hugging Face `owner/repo` onto East or independently onto West (`/model/west`), [browser-vlm-engine](../components/browser-vlm-engine.md) fetches `config.json`, `tokenizer.json`, and `*.safetensors` shards, reading from or persisting to `24` MB browser IndexedDB shards.
3. [browser-vlm-engine](../components/browser-vlm-engine.md) parses `BF16`, `F16`, or `F32` tensors into Selection Calculus layout (`RMSNorm + RoPE + GQA + SwiGLU/GeGLU` plus SmolVLM's `12`-layer SigLIP encoder and `4 x 4` pixel-shuffle connector when present), binds atomic special tokens, disables untrained pooled-patch bias injection, and attaches the commander system prompt.
4. the target Web Worker uploads weight buffers to WebGPU by default (or retains `FP16`/`F32` typed arrays when WebGPU is unavailable or CPU mode is selected in Settings), resets its KV cache, snapshots checkpoint anchors for bit-exact rollback, and exits bootstrap mode.
5. when a match finishes with opt-in post-match adaptation enabled on a loaded checkpoint, [arena-rulebook](../components/arena-rulebook.md) pauses the next match while the worker applies one bounded last-layer REINFORCE update (clamped within a `0.65` Frobenius ball around the checkpoint anchor) per recorded turn using `10 * match_result + 0.2 * hp_edge_delta`.

## failure modes

- network failure, missing repository, or unsupported Hugging Face architecture during hot-swap: [browser-vlm-engine](../components/browser-vlm-engine.md) aborts the swap cleanly, surfaces the load error in the Settings status bar, and keeps the previously active engine running rather than fabricating simulated model replies.
- WebGPU adapter unavailable or user selects CPU compute device in Settings: [browser-vlm-engine](../components/browser-vlm-engine.md) switches both East and West workers to the portable CPU `F32`/`FP16` forward path (`< 1e-5` logit diff vs `Float64` reference).
- user triggers Rollback after post-match adaptation, Weight Filter Lab edits, Sparse Autoencoder subspace steering, or a degraded federated canary check: [browser-vlm-engine](../components/browser-vlm-engine.md) restores the exact checkpoint anchor weights (`maxDiff === 0`).

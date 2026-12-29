# model-boot-and-hotswap

loading, caching, hot-swapping, and post-match adaptation of hugging face safetensors and native selection calculus checkpoints across east and west workers.

## flow

1. on browser startup, [embodied-viewport-and-xr](../components/embodied-viewport-and-xr.md) and `inbrowser-host.mjs` initialize instant bootstrap engines (`1.87`M parameters) so the `3`D scene and UI mount immediately, automatically retaining the `0` MB instant tier on Meta Quest headset browsers while queueing the default `HuggingFaceTB/SmolVLM-256M-Instruct` (`hf2sel`) download on desktop (or `tjamescouch/hair-trigger-lily-85m` when `?model=ht` is set).
2. when loading a Hugging Face `owner/repo` (for East via Settings/start card or independently for West via `/model/west`), [browser-vlm-engine](../components/browser-vlm-engine.md) fetches `config.json`, `tokenizer.json`, and `*.safetensors` shards, reading from or persisting to `24` MB browser IndexedDB shards.
3. `hf2sel-loader.mjs` parses `BF16`/`F16`/`F32` tensors, converts weights into Selection Calculus layout (`RMSNorm + RoPE + GQA + SwiGLU/GeGLU` plus SmolVLM's `12`-layer SigLIP encoder and `4 x 4` pixel-shuffle connector when present), binds atomic special tokens in `HfJsonTokenizer`, suppresses `vision0.Wv`, and attaches `HT_COMMANDER_SYSTEM_PROMPT`.
4. the target Web Worker (`llm-worker.mjs`) uploads weight buffers to WebGPU (or retains FP16/F32 typed arrays when WebGPU is unavailable or CPU mode is selected in Settings), resets its KV cache, snapshots checkpoint anchors for rollback, and marks `isBootstrap = false`.
5. when a match finishes and opt-in "Sleep & Learn" is enabled on a loaded checkpoint, [arena-rulebook](../components/arena-rulebook.md) pauses the next match while the LLM worker applies one bounded last-layer REINFORCE step (`out0.Wo` and final `ffn.W2`, clamped within a `0.65` Frobenius ball around the anchor) per recorded turn using `10 * match_result + 0.2 * hp_edge_delta`.

## failure modes

- network failure, missing repository, or unsupported Hugging Face architecture during hot-swap: [browser-vlm-engine](../components/browser-vlm-engine.md) aborts the swap cleanly, surfaces the load error in the Settings status bar, and keeps the previously active engine running rather than fabricating simulated model replies.
- WebGPU adapter unavailable or user selects CPU compute device in Settings: `applyComputeDeviceChoice` switches both `engine` and `nonTwinEngine` workers to the portable CPU F32/FP16 forward path (`< 1e-5` logit diff vs Float64 reference).
- user triggers Rollback after Sleep & Learn, Weight Filter Lab edits, SAE subspace steering, or a degraded DiLoCo canary check: [browser-vlm-engine](../components/browser-vlm-engine.md) restores the exact checkpoint anchor weights (`maxDiff === 0`).

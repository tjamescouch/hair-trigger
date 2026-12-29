# Loading Hugging Face Models (`hf2sel` On-the-Fly & Offline `.sel`)

Hair Trigger's in-browser WebGPU engine ([`src/web/hf2sel-loader.mjs`](../src/web/hf2sel-loader.mjs)) streams and hot-swaps open-weights Hugging Face `safetensors` repositories (such as Apache-2.0 [`HuggingFaceTB/SmolVLM-256M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), `SmolLM2-135M-Instruct`, `Qwen2.5-0.5B-Instruct`, `Llama`, `Gemma`, and `GPT-2`) directly in the browser—zero Python or PyTorch required.

## 1. On-the-Fly Browser Loading

1. Open **Settings → Model** (or the start card model dropdown) and choose **Custom HF Repo…** (or select **`SmolVLM 256M Instruct`**, the default tier).
2. Click a preset chip or paste any `owner/repo` (or `owner/repo@branch`) hosting `config.json` + `*.safetensors` + `tokenizer.json`, then click **Stream & Load**.
3. `hf2sel-loader.mjs` streams the `BF16`/`F16`/`F32` `safetensors` shards (caching them locally in 24 MB browser disk shards), lowers weights into Selection Calculus layout (`RMSNorm + RoPE + GQA + SwiGLU/GeGLU`), and binds `tokenizer.json` (including `Digits(individual_digits=true)` and special chat/image tokens).
4. For **`SmolVLM-256M-Instruct`** (`Idefics3ForConditionalGeneration`), the browser engine also ingests all 12 trained **SigLIP** vision encoder layers (`v_embed0`, `v_attn0..11`, `v_mlp0..11` with `gelu_pytorch_tanh`) and the `4×4` `pixel_shuffle` linear connector (`v_conn0.Wproj`), encoding live `96×96 → 128×128` eye frames into native `<fake_token_around_image><image>...<fake_token_around_image>` visual tokens while suppressing the legacy untrained `vision0.Wv` bias.
5. Instruction-tuned HF models automatically receive the universal **Hair Trigger Commander** system prompt (`HT_COMMANDER_SYSTEM_PROMPT`), with one-click doctrine presets available in the System Prompt bar and Context Inspector.

## 2. Offline `(model.sel, tensors.npz)` Export for `sel2metal`

For offline GPU evaluation, autodiff, or reinforcement learning in [`sel2metal`](https://github.com/tjamescouch/sel2metal), use the standalone [`tjamescouch/hf2sel`](https://github.com/tjamescouch/hf2sel) CLI:

```bash
git clone https://github.com/tjamescouch/hf2sel.git && cd hf2sel
pip install -e ".[hub]"
python3 -m hf2sel HuggingFaceTB/SmolVLM-256M-Instruct -o ./smolvlm_sel --seq-len 128
sel2metal run ./smolvlm_sel/model.sel logits --data ./smolvlm_sel/tensors.npz --backend metal-f32 --out ./logits.npz
```

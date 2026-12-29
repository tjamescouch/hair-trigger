/**
 * Browser & Node ESM HuggingFace / safetensors -> pure Selection Calculus (.sel) + WebGPU tensor runtime loader.
 *
 * Zero dependencies: parses `config.json`, `tokenizer.json` (GPT-2 ByteLevel BPE & SentencePiece `▁` BPE),
 * and single or sharded `*.safetensors` (`F32`, `F16`, `BF16`), emitting:
 *   1. `selSource`: the canonical 25-50 line `.sel` program for `gpt2`, `llama`/`qwen2`/`mistral`/`smollm`, `gemma`, or `vlm`.
 *   2. `tensors` & `shapes`: aligned typed arrays (`Float32Array` or packed `Uint16Array` fp16 for large models)
 *      ready to hot-swap directly into Hair Trigger's `KinderaBrowserEngine.hotSwapTensors(...)`!
 */

export const HF_SEL_TEMPLATES = {
  gpt2: `-- Canonical GPT-2 Decoder (Learned PosEnc + Affine LayerNorm + Causal MHA + GELU MLP)
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 * ((pos[j] - pos[i]) > 0)

ln(x, w, b, eps) = w * ((x - mu) / sqrt(mean((x - mu) * (x - mu)) + eps)) + b
  where mu = mean(x)
gelu(u) = 0.5 * u * (1.0 + erf(u / sqrt(2.0)))

embed(v, n, d) ? Em[v, d], P[n, d] = \\toks. y
  where y[i: 0..n-1] = Em[toks[i]] + P[i]

attn(dm, dk, nh) ? LnW[dm], LnB[dm], Wq[nh, dk, dm], bq[nh, dk], Wk[nh, dk, dm], bk[nh, dk], Wv[nh, dk, dm], bv[nh, dk], Wo[nh, dm, dk], bo[dm] = \\xs. y
  where nx[i] = ln(xs[i], LnW, LnB, EPS),
        q[h, i] = Wq[h] nx[i] + bq[h],
        k[h, j] = Wk[h] nx[j] + bk[h],
        v[h, j] = Wv[h] nx[j] + bv[h],
        y[i] = xs[i] + bo + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dh) ? LnW[dm], LnB[dm], W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] =
  map(\\x. x + W2 gelu(W1 ln(x, LnW, LnB, EPS) + b1) + b2)

out(dm, v) ? LnW[dm], LnB[dm], Wo[v, dm] = map(\\x. Wo ln(x, LnW, LnB, EPS))

net = embed(V, L, DM) >> ((attn(DM, DK, NH) >> ffn(DM, DH)) ** NL) >> out(DM, V)

fit = @ +[i] xent(net(Toks)[i], Toks[i]) / L
logits = net(Toks)
`,

  llama: `-- Canonical RoPE-GQA-SwiGLU Decoder (Llama 2/3, Mistral, SmolLM, Qwen2/2.5)
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 * ((pos[j] - pos[i]) > 0)

rms(x, w, eps) = w * (x / sqrt(mean(x * x) + eps))
silu(u) = u * sigmoid(u)
rope(v, c, s) = v * c + (Rot v) * s

embed(v, d) ? Em[v, d] = \\toks. Em[toks]

attn(dm, dk, nkv, ng) ? RmsW[dm], Wq[nkv, ng, dk, dm], bq[nkv, ng, dk], Wk[nkv, dk, dm], bk[nkv, dk], Wv[nkv, dk, dm], bv[nkv, dk], Wo[nkv, ng, dm, dk] = \\xs. y
  where nx[i] = rms(xs[i], RmsW, EPS),
        q[kv, g, i] = rope(Wq[kv, g] nx[i] + bq[kv, g], Cos[i], Sin[i]),
        k[kv, j]    = rope(Wk[kv] nx[j] + bk[kv], Cos[j], Sin[j]),
        v[kv, j]    = Wv[kv] nx[j] + bv[kv],
        y[i] = xs[i] + +[kv: 0..nkv-1] +[g: 0..ng-1] Wo[kv, g] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[kv, g, i] . k[kv, j])] v[kv, j]

ffn(dm, dh) ? RmsW[dm], Wg[dh, dm], Wu[dh, dm], Wd[dm, dh] =
  map(\\x. (\\nx. x + Wd (silu(Wg nx) * (Wu nx))) (rms(x, RmsW, EPS)))

out(dm, v) ? RmsW[dm], Wo[v, dm] = map(\\x. Wo rms(x, RmsW, EPS))

net = embed(V, DM) >> ((attn(DM, DK, NKV, NG) >> ffn(DM, DH)) ** NL) >> out(DM, V)

fit = @ +[i] xent(net(Toks)[i], Toks[i]) / L
logits = net(Toks)
`,

  gemma: `-- Canonical Gemma Decoder (sqrt(DM) Scaled Embed + Unit-Offset RMSNorm + RoPE-GQA + GeGLU)
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 * ((pos[j] - pos[i]) > 0)

rms(x, w, eps) = (1.0 + w) * (x / sqrt(mean(x * x) + eps))
gelu(u) = 0.5 * u * (1.0 + erf(u / sqrt(2.0)))
rope(v, c, s) = v * c + (Rot v) * s

embed(v, d) ? Em[v, d] = \\toks. sqrt(d) * Em[toks]

attn(dm, dk, nkv, ng) ? RmsW[dm], Wq[nkv, ng, dk, dm], Wk[nkv, dk, dm], Wv[nkv, dk, dm], Wo[nkv, ng, dm, dk] = \\xs. y
  where nx[i] = rms(xs[i], RmsW, EPS),
        q[kv, g, i] = rope(Wq[kv, g] nx[i], Cos[i], Sin[i]),
        k[kv, j]    = rope(Wk[kv] nx[j], Cos[j], Sin[j]),
        v[kv, j]    = Wv[kv] nx[j],
        y[i] = xs[i] + +[kv: 0..nkv-1] +[g: 0..ng-1] Wo[kv, g] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[kv, g, i] . k[kv, j])] v[kv, j]

ffn(dm, dh) ? RmsW[dm], Wg[dh, dm], Wu[dh, dm], Wd[dm, dh] =
  map(\\x. (\\nx. x + Wd (gelu(Wg nx) * (Wu nx))) (rms(x, RmsW, EPS)))

out(dm, v) ? RmsW[dm], Wo[v, dm] = map(\\x. Wo rms(x, RmsW, EPS))

net = embed(V, DM) >> ((attn(DM, DK, NKV, NG) >> ffn(DM, DH)) ** NL) >> out(DM, V)

fit = @ +[i] xent(net(Toks)[i], Toks[i]) / L
logits = net(Toks)
`,

  smolvlm: `-- Canonical SmolVLM / Idefics3 Visual LLM (SigLIP Tanh-GELU + Pixel-Shuffle Connector + RoPE-GQA-SwiGLU)
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 * ((pos[j] - pos[i]) > 0)
rms(x, w, eps) = w * (x / sqrt(mean(x * x) + eps))
ln(x, w, b, eps) = w * ((x - mu) / sqrt(mean((x - mu) * (x - mu)) + eps)) + b where mu = mean(x)
silu(u) = u * sigmoid(u)
gelu_tanh(u) = 0.5 * u * (1.0 + tanh(sqrt(2.0 / pi) * (u + 0.044715 * u * u * u)))
rope(v, c, s) = v * c + (Rot v) * s
v_embed(ni, dv, pd) ? Wp[dv, pd], bp[dv], Pv[ni, dv] = \\patches. y where y[t: 0..ni-1] = Wp patches[t] + bp + Pv[t]
v_attn(dv, dkv, nhv) ? LnW[dv], LnB[dv], Wq[nhv, dkv, dv], bq[nhv, dkv], Wk[nhv, dkv, dv], bk[nhv, dkv], Wv[nhv, dkv, dv], bv[nhv, dkv], Wo[nhv, dv, dkv], bo[dv] = \\xs. y
  where nx[i] = ln(xs[i], LnW, LnB, VEPS), q[h, i] = Wq[h] nx[i] + bq[h], k[h, j] = Wk[h] nx[j] + bk[h], v[h, j] = Wv[h] nx[j] + bv[h],
        y[i] = xs[i] + bo + +[h: 0..nhv-1] Wo[h] E[j ~ %[j; sqrt(dkv)] (0.0 - q[h, i] . k[h, j])] v[h, j]
v_mlp(dv, dhv) ? LnW[dv], LnB[dv], W1[dhv, dv], b1[dhv], W2[dv, dhv], b2[dv] = map(\\x. x + W2 gelu_tanh(W1 ln(x, LnW, LnB, VEPS) + b1) + b2)
v_conn(nv, sf2, dv, dm) ? LnW[dv], LnB[dv], Wc[sf2, dm, dv] = \\xs. y where nx[i] = ln(xs[i], LnW, LnB, VEPS), y[t: 0..nv-1] = +[s: 0..sf2-1] Wc[s] (Ps[s, t] nx)
`,
};

// Fast IEEE 754 float16 -> float32 lookup table (65536 entries)
const F16_LUT = (() => {
  const lut = new Float32Array(65536);
  const u32 = new Uint32Array(1);
  const f32 = new Float32Array(u32.buffer);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) << 16;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x03ff;
    if (e === 0) {
      if (m === 0) u32[0] = s;
      else {
        let mm = m;
        let ee = -14;
        while ((mm & 0x0400) === 0) { mm <<= 1; ee--; }
        mm &= 0x03ff;
        u32[0] = s | ((ee + 127) << 23) | (mm << 13);
      }
    } else if (e === 31) {
      u32[0] = s | 0x7f800000 | (m << 13);
    } else {
      u32[0] = s | ((e - 15 + 127) << 23) | (m << 13);
    }
    lut[h] = f32[0];
  }
  return lut;
})();

export function detectHfFamily(cfg) {
  const mt = String(cfg?.model_type || "").toLowerCase();
  const archs = Array.isArray(cfg?.architectures) ? cfg.architectures.join(" ").toLowerCase() : "";
  if (/idefics3|smolvlm/.test(`${mt} ${archs}`) || (cfg?.vision_config && cfg?.scale_factor)) return "smolvlm";
  if (cfg?.vision_config || /llava|paligemma|idefics|qwen2_vl/.test(`${mt} ${archs}`)) return "vlm";
  if (mt.includes("gpt2") || archs.includes("gpt2")) return "gpt2";
  if (mt.includes("gemma") || archs.includes("gemma")) return "gemma";
  if (/llama|mistral|qwen2|qwen3|smollm/.test(`${mt} ${archs}`)) return "llama";
  throw new Error(`Unsupported Hugging Face architecture: model_type="${mt}" (${archs || "no architectures"})`);
}

export function parseSafetensorsBuffer(arrayBuffer) {
  const u8 = arrayBuffer instanceof Uint8Array
    ? arrayBuffer
    : new Uint8Array(arrayBuffer);
  if (u8.byteLength < 8) throw new Error("Truncated safetensors buffer (< 8 bytes)");
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const lo = dv.getUint32(0, true);
  const hi = dv.getUint32(4, true);
  const hdrLen = lo + hi * 4294967296;
  const hdrEnd = 8 + hdrLen;
  if (hdrEnd > u8.byteLength) throw new Error(`Corrupt safetensors header length (${hdrLen})`);
  const metaJson = new TextDecoder("utf-8").decode(u8.subarray(8, hdrEnd));
  const meta = JSON.parse(metaJson);
  const out = new Map();

  const tmpU32 = new Uint32Array(1);
  const tmpF32 = new Float32Array(tmpU32.buffer);

  for (const [key, info] of Object.entries(meta)) {
    if (key === "__metadata__") continue;
    const [start, end] = info.data_offsets;
    const shape = (info.shape || []).map((d) => Number(d));
    const byteLen = end - start;
    const sliceOffset = u8.byteOffset + hdrEnd + start;
    const dtype = String(info.dtype || "F32");
    let f32 = null;

    if (dtype === "F32") {
      if (sliceOffset % 4 === 0) {
        f32 = new Float32Array(u8.buffer, sliceOffset, byteLen / 4).slice();
      } else {
        const cp = u8.slice(hdrEnd + start, hdrEnd + end);
        f32 = new Float32Array(cp.buffer, cp.byteOffset, byteLen / 4);
      }
    } else if (dtype === "F16") {
      const n = byteLen >> 1;
      f32 = new Float32Array(n);
      const sv = new DataView(u8.buffer, sliceOffset, byteLen);
      for (let i = 0; i < n; i++) f32[i] = F16_LUT[sv.getUint16(i << 1, true)];
    } else if (dtype === "BF16") {
      const n = byteLen >> 1;
      f32 = new Float32Array(n);
      const sv = new DataView(u8.buffer, sliceOffset, byteLen);
      for (let i = 0; i < n; i++) {
        tmpU32[0] = sv.getUint16(i << 1, true) << 16;
        f32[i] = tmpF32[0];
      }
    } else if (dtype === "F64") {
      const n = byteLen >> 3;
      f32 = new Float32Array(n);
      const sv = new DataView(u8.buffer, sliceOffset, byteLen);
      for (let i = 0; i < n; i++) f32[i] = sv.getFloat64(i << 3, true);
    } else {
      continue;
    }
    out.set(key, { data: f32, shape });
  }
  return out;
}

function transpose2d(src, rows, cols) {
  const dst = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rOff = r * cols;
    for (let c = 0; c < cols; c++) {
      dst[c * rows + r] = src[rOff + c];
    }
  }
  return dst;
}

/**
 * Permute HF `o_proj.weight` `[DM, NH * DK]` into Hair Trigger's `[NH, DM, DK]` layout.
 */
function permuteOutProjToHeads(srcDmByHd, dm, nh, dk) {
  const hd = nh * dk;
  const dst = new Float32Array(nh * dm * dk);
  for (let m = 0; m < dm; m++) {
    const srcRow = m * hd;
    for (let h = 0; h < nh; h++) {
      const dstBase = (h * dm + m) * dk;
      const srcBase = srcRow + h * dk;
      for (let k = 0; k < dk; k++) {
        dst[dstBase + k] = srcDmByHd[srcBase + k];
      }
    }
  }
  return dst;
}

function pickTensor(weightMap, keys, required = true) {
  for (const k of keys) {
    if (weightMap.has(k)) return weightMap.get(k);
  }
  if (required) throw new Error(`Missing safetensors weight; tried: ${keys.join(", ")}`);
  return null;
}

/**
 * Convert parsed HuggingFace `config.json` + `weightMap` (`Map<string, { data: Float32Array, shape: number[] }>`)
 * into `{ family, selSource, tensors, shapes, hfSpec }` ready for `KinderaBrowserEngine.hotSwapTensors`.
 */
export function convertHfWeightsToEngine(cfg, weightMap, { maxContextLen = 1024 } = {}) {
  const rawFamily = detectHfFamily(cfg);
  const isVlmContainer = rawFamily === "vlm" || rawFamily === "smolvlm";
  const tcfg = isVlmContainer ? (cfg.text_config || cfg) : cfg;
  const family = isVlmContainer ? detectHfFamily(tcfg) : rawFamily;

  const tensors = {};
  const shapes = {};
  const put = (name, arr, shape) => {
    tensors[name] = arr;
    shapes[name] = shape;
  };

  if (family === "gpt2") {
    const dm = Number(tcfg.n_embd ?? tcfg.hidden_size);
    const nh = Number(tcfg.n_head ?? tcfg.num_attention_heads);
    const nl = Number(tcfg.n_layer ?? tcfg.num_hidden_layers);
    const v = Number(tcfg.vocab_size);
    const dh = Number(tcfg.n_inner || 4 * dm);
    const dk = Math.floor(dm / nh);
    const eps = Number(tcfg.layer_norm_epsilon ?? 1e-5);

    const wte = pickTensor(weightMap, ["transformer.wte.weight", "wte.weight"]).data;
    const wpeEntry = pickTensor(weightMap, ["transformer.wpe.weight", "wpe.weight"]);
    const L = Math.min(maxContextLen, wpeEntry.shape[0]);
    const wpe = wpeEntry.data.subarray(0, L * dm).slice();

    put("embed0.Em", wte, [v, dm]);
    put("posenc0.P", wpe, [L, dm]);

    for (let b = 0; b < nl; b++) {
      const pfx = weightMap.has(`transformer.h.${b}.ln_1.weight`) ? `transformer.h.${b}.` : `h.${b}.`;
      const caEntry = pickTensor(weightMap, [`${pfx}attn.c_attn.weight`]);
      const caW = (caEntry.shape[0] === dm && caEntry.shape[1] === 3 * dm)
        ? transpose2d(caEntry.data, dm, 3 * dm)
        : caEntry.data;
      const caB = pickTensor(weightMap, [`${pfx}attn.c_attn.bias`]).data;
      const hd = nh * dk;

      put(`attn${b}.LnW`, pickTensor(weightMap, [`${pfx}ln_1.weight`]).data, [dm]);
      put(`attn${b}.LnB`, pickTensor(weightMap, [`${pfx}ln_1.bias`]).data, [dm]);
      put(`attn${b}.Wq`, caW.slice(0, hd * dm), [nh, dk, dm]);
      put(`attn${b}.Wk`, caW.slice(hd * dm, 2 * hd * dm), [nh, dk, dm]);
      put(`attn${b}.Wv`, caW.slice(2 * hd * dm, 3 * hd * dm), [nh, dk, dm]);
      put(`attn${b}.bq`, caB.slice(0, hd), [nh, dk]);
      put(`attn${b}.bk`, caB.slice(hd, 2 * hd), [nh, dk]);
      put(`attn${b}.bv`, caB.slice(2 * hd, 3 * hd), [nh, dk]);

      const cpEntry = pickTensor(weightMap, [`${pfx}attn.c_proj.weight`]);
      // GPT-2 Conv1D stores (in=hd, out=dm)
      const cpLin = transpose2d(cpEntry.data, hd, dm);
      put(`attn${b}.Wo`, permuteOutProjToHeads(cpLin, dm, nh, dk), [nh, dm, dk]);
      put(`attn${b}.bo`, pickTensor(weightMap, [`${pfx}attn.c_proj.bias`]).data, [dm]);

      const fcEntry = pickTensor(weightMap, [`${pfx}mlp.c_fc.weight`]);
      const fcW = (fcEntry.shape[0] === dm && fcEntry.shape[1] === dh)
        ? transpose2d(fcEntry.data, dm, dh)
        : fcEntry.data;
      const mpEntry = pickTensor(weightMap, [`${pfx}mlp.c_proj.weight`]);
      const mpW = (mpEntry.shape[0] === dh && mpEntry.shape[1] === dm)
        ? transpose2d(mpEntry.data, dh, dm)
        : mpEntry.data;

      put(`ffn${b}.LnW`, pickTensor(weightMap, [`${pfx}ln_2.weight`]).data, [dm]);
      put(`ffn${b}.LnB`, pickTensor(weightMap, [`${pfx}ln_2.bias`]).data, [dm]);
      put(`ffn${b}.W1`, fcW, [dh, dm]);
      put(`ffn${b}.b1`, pickTensor(weightMap, [`${pfx}mlp.c_fc.bias`]).data, [dh]);
      put(`ffn${b}.W2`, mpW, [dm, dh]);
      put(`ffn${b}.b2`, pickTensor(weightMap, [`${pfx}mlp.c_proj.bias`]).data, [dm]);
    }

    put("out0.LnW", pickTensor(weightMap, ["transformer.ln_f.weight", "ln_f.weight"]).data, [dm]);
    put("out0.LnB", pickTensor(weightMap, ["transformer.ln_f.bias", "ln_f.bias"]).data, [dm]);
    const lmHead = pickTensor(weightMap, ["lm_head.weight"], false);
    put("out0.Wo", lmHead ? lmHead.data : wte.slice(), [v, dm]);

    const hfSpec = {
      arch: "gpt2",
      normKind: "layernorm_affine",
      posKind: "learned",
      ffnKind: "gelu",
      eps,
      NKV: nh,
      ropeTheta: 0,
      embedScale: 1.0,
    };
    return { family: "gpt2", selSource: HF_SEL_TEMPLATES.gpt2, tensors, shapes, hfSpec };
  }

  // Llama / Mistral / Qwen2 / SmolLM / Gemma / SmolVLM (`RMSNorm + RoPE + GQA + SwiGLU/GeGLU`)
  const isGemma = family === "gemma";
  const dm = Number(tcfg.hidden_size);
  const nh = Number(tcfg.num_attention_heads);
  const nkv = Number(tcfg.num_key_value_heads ?? nh);
  const dk = Number(tcfg.head_dim ?? Math.floor(dm / nh));
  const dh = Number(tcfg.intermediate_size);
  const nl = Number(tcfg.num_hidden_layers);
  const v = Number(tcfg.vocab_size);
  const eps = Number(tcfg.rms_norm_eps ?? 1e-6);
  const ropeTheta = Number(tcfg.rope_theta ?? 10000.0);
  const L = Math.min(maxContextLen, Number(tcfg.max_position_embeddings || 2048));

  const em = pickTensor(weightMap, [
    "model.embed_tokens.weight",
    "model.text_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "embed_tokens.weight",
  ]).data;

  put("embed0.Em", em, [v, dm]);
  // Zero positional table placeholder so Neural CT & legacy shape inspectors always find `posenc0.P [L, DM]`
  put("posenc0.P", new Float32Array(L * dm), [L, dm]);

  for (let b = 0; b < nl; b++) {
    const lp = weightMap.has(`model.layers.${b}.self_attn.q_proj.weight`)
      ? `model.layers.${b}.`
      : (weightMap.has(`model.text_model.layers.${b}.self_attn.q_proj.weight`)
          ? `model.text_model.layers.${b}.`
          : `language_model.model.layers.${b}.`);

    put(`attn${b}.RmsW`, pickTensor(weightMap, [`${lp}input_layernorm.weight`]).data, [dm]);
    put(`attn${b}.Wq`, pickTensor(weightMap, [`${lp}self_attn.q_proj.weight`]).data, [nh, dk, dm]);
    put(`attn${b}.Wk`, pickTensor(weightMap, [`${lp}self_attn.k_proj.weight`]).data, [nkv, dk, dm]);
    put(`attn${b}.Wv`, pickTensor(weightMap, [`${lp}self_attn.v_proj.weight`]).data, [nkv, dk, dm]);

    const bq = pickTensor(weightMap, [`${lp}self_attn.q_proj.bias`], false);
    const bk = pickTensor(weightMap, [`${lp}self_attn.k_proj.bias`], false);
    const bv = pickTensor(weightMap, [`${lp}self_attn.v_proj.bias`], false);
    if (bq) put(`attn${b}.bq`, bq.data, [nh, dk]);
    if (bk) put(`attn${b}.bk`, bk.data, [nkv, dk]);
    if (bv) put(`attn${b}.bv`, bv.data, [nkv, dk]);

    const oProj = pickTensor(weightMap, [`${lp}self_attn.o_proj.weight`]).data;
    put(`attn${b}.Wo`, permuteOutProjToHeads(oProj, dm, nh, dk), [nh, dm, dk]);

    put(`ffn${b}.RmsW`, pickTensor(weightMap, [`${lp}post_attention_layernorm.weight`]).data, [dm]);
    const wg = pickTensor(weightMap, [`${lp}mlp.gate_proj.weight`]).data;
    const wu = pickTensor(weightMap, [`${lp}mlp.up_proj.weight`]).data;
    const wd = pickTensor(weightMap, [`${lp}mlp.down_proj.weight`]).data;
    // Map gate_proj -> W1, up_proj -> Wu, down_proj -> W2 (with zero b1/b2 so Neural CT & plasticity hooks work unchanged!)
    put(`ffn${b}.W1`, wg, [dh, dm]);
    put(`ffn${b}.Wu`, wu, [dh, dm]);
    put(`ffn${b}.b1`, new Float32Array(dh), [dh]);
    put(`ffn${b}.W2`, wd, [dm, dh]);
    put(`ffn${b}.b2`, new Float32Array(dm), [dm]);
  }

  put(
    "out0.RmsW",
    pickTensor(weightMap, [
      "model.norm.weight",
      "model.text_model.norm.weight",
      "language_model.model.norm.weight",
      "norm.weight",
    ]).data,
    [dm],
  );
  const tie = Boolean(tcfg.tie_word_embeddings ?? cfg.tie_word_embeddings);
  const lmHead = tie
    ? null
    : pickTensor(weightMap, ["lm_head.weight", "model.text_model.lm_head.weight", "language_model.lm_head.weight"], false);
  put("out0.Wo", lmHead ? lmHead.data : em.slice(), [v, dm]);

  // Extract real SmolVLM / Idefics3 SigLIP vision tower + 4x4 pixel_shuffle connector weights when present!
  let visionSpec = null;
  if (rawFamily === "smolvlm" && cfg.vision_config) {
    const vcfg = cfg.vision_config;
    const vp = weightMap.has("model.vision_model.embeddings.patch_embedding.weight")
      ? "model.vision_model."
      : (weightMap.has("vision_tower.vision_model.embeddings.patch_embedding.weight")
          ? "vision_tower.vision_model."
          : (weightMap.has("vision_model.embeddings.patch_embedding.weight") ? "vision_model." : ""));
    const wProj = pickTensor(weightMap, [
      "model.connector.modality_projection.proj.weight",
      "connector.modality_projection.proj.weight",
    ], false);
    if (vp && wProj) {
      const dv = Number(vcfg.hidden_size);
      const nhv = Number(vcfg.num_attention_heads);
      const dkv = Math.floor(dv / nhv);
      const dhv = Number(vcfg.intermediate_size);
      const nvl = Number(vcfg.num_hidden_layers);
      const fullImgSize = Number(vcfg.image_size || 512);
      const patchSize = Number(vcfg.patch_size || 16);
      const channels = Number(vcfg.num_channels || 3);
      const sf = Number(cfg.scale_factor ?? tcfg.pixel_shuffle_factor ?? 4);
      const fullGh = Math.floor(fullImgSize / patchSize);
      const fullGw = fullGh;
      const sf2 = sf * sf;
      const pd = channels * patchSize * patchSize;
      const veps = Number(vcfg.layer_norm_eps ?? 1e-6);

      put("v_embed0.Wp", pickTensor(weightMap, [`${vp}embeddings.patch_embedding.weight`]).data, [dv, pd]);
      const bp = pickTensor(weightMap, [`${vp}embeddings.patch_embedding.bias`], false);
      put("v_embed0.bp", bp ? bp.data : new Float32Array(dv), [dv]);
      put("v_embed0.Pv", pickTensor(weightMap, [`${vp}embeddings.position_embedding.weight`]).data.subarray(0, fullGh * fullGw * dv).slice(), [fullGh * fullGw, dv]);

      for (let l = 0; l < nvl; l++) {
        const lp = `${vp}encoder.layers.${l}.`;
        put(`v_attn${l}.LnW`, pickTensor(weightMap, [`${lp}layer_norm1.weight`]).data, [dv]);
        put(`v_attn${l}.LnB`, pickTensor(weightMap, [`${lp}layer_norm1.bias`]).data, [dv]);
        put(`v_attn${l}.Wq`, pickTensor(weightMap, [`${lp}self_attn.q_proj.weight`]).data, [nhv, dkv, dv]);
        put(`v_attn${l}.bq`, pickTensor(weightMap, [`${lp}self_attn.q_proj.bias`]).data, [nhv, dkv]);
        put(`v_attn${l}.Wk`, pickTensor(weightMap, [`${lp}self_attn.k_proj.weight`]).data, [nhv, dkv, dv]);
        put(`v_attn${l}.bk`, pickTensor(weightMap, [`${lp}self_attn.k_proj.bias`]).data, [nhv, dkv]);
        put(`v_attn${l}.Wv`, pickTensor(weightMap, [`${lp}self_attn.v_proj.weight`]).data, [nhv, dkv, dv]);
        put(`v_attn${l}.bv`, pickTensor(weightMap, [`${lp}self_attn.v_proj.bias`]).data, [nhv, dkv]);
        const vOut = pickTensor(weightMap, [`${lp}self_attn.out_proj.weight`]).data;
        put(`v_attn${l}.Wo_flat`, vOut, [dv, dv]);
        put(`v_attn${l}.bo`, pickTensor(weightMap, [`${lp}self_attn.out_proj.bias`]).data, [dv]);

        put(`v_mlp${l}.LnW`, pickTensor(weightMap, [`${lp}layer_norm2.weight`]).data, [dv]);
        put(`v_mlp${l}.LnB`, pickTensor(weightMap, [`${lp}layer_norm2.bias`]).data, [dv]);
        put(`v_mlp${l}.W1`, pickTensor(weightMap, [`${lp}mlp.fc1.weight`]).data, [dhv, dv]);
        put(`v_mlp${l}.b1`, pickTensor(weightMap, [`${lp}mlp.fc1.bias`]).data, [dhv]);
        put(`v_mlp${l}.W2`, pickTensor(weightMap, [`${lp}mlp.fc2.weight`]).data, [dv, dhv]);
        put(`v_mlp${l}.b2`, pickTensor(weightMap, [`${lp}mlp.fc2.bias`]).data, [dv]);
      }

      const postLnW = pickTensor(weightMap, [`${vp}post_layernorm.weight`], false);
      const postLnB = pickTensor(weightMap, [`${vp}post_layernorm.bias`], false);
      const onesDv = new Float32Array(dv);
      onesDv.fill(1.0);
      put("v_conn0.LnW", postLnW ? postLnW.data : onesDv, [dv]);
      put("v_conn0.LnB", postLnB ? postLnB.data : new Float32Array(dv), [dv]);
      // Store raw `[dm, sf2 * dv]` connector weight directly for fast pixel_shuffle matvec!
      put("v_conn0.Wproj", wProj.data, [dm, sf2 * dv]);

      visionSpec = {
        kind: "smolvlm_siglip",
        DV: dv,
        NHV: nhv,
        DKV: dkv,
        DHV: dhv,
        NVL: nvl,
        patchSize,
        channels,
        PD: pd,
        scaleFactor: sf,
        SF2: sf2,
        fullGrid: fullGh,
        // Native fast grid for 128x128 eye capture (`8x8 = 64` patches -> `2x2 = 4` visual tokens via 4x4 pixel_shuffle)
        fastGrid: Math.max(sf, Math.min(fullGh, sf * 2)),
        veps,
        imageTokenId: Number(cfg.image_token_id ?? 49190),
      };
    }
  }

  const hfSpec = {
    arch: rawFamily === "smolvlm" ? "smolvlm" : family,
    normKind: isGemma ? "rmsnorm_unit" : "rmsnorm",
    posKind: "rope",
    ffnKind: isGemma ? "geglu" : "swiglu",
    eps,
    NKV: nkv,
    ropeTheta,
    embedScale: isGemma ? Math.sqrt(dm) : 1.0,
    hasVisionTower: Boolean(visionSpec),
    visionSpec,
  };
  return {
    family: rawFamily === "smolvlm" ? "smolvlm" : family,
    selSource: rawFamily === "smolvlm"
      ? HF_SEL_TEMPLATES.smolvlm
      : (isGemma ? HF_SEL_TEMPLATES.gemma : HF_SEL_TEMPLATES.llama),
    tensors,
    shapes,
    hfSpec,
  };
}

// GPT-2 ByteLevel unicode-to-byte inverse map (256 printable chars -> raw bytes 0..255)
const GPT2_UNICODE_TO_BYTE = (() => {
  const bs = [];
  for (let c = 33; c <= 126; c++) bs.push(c);
  for (let c = 161; c <= 172; c++) bs.push(c);
  for (let c = 174; c <= 255; c++) bs.push(c);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map();
  for (let i = 0; i < bs.length; i++) {
    map.set(String.fromCodePoint(cs[i]), bs[i]);
  }
  return map;
})();

/**
 * Lightweight universal HuggingFace `tokenizer.json` BPE wrapper (supports GPT-2/Llama-3/Qwen2/SmolLM ByteLevel BPE
 * and Llama-2/Mistral/Gemma SentencePiece `▁` BPE + `added_tokens`) implementing `.encode(text)` / `.decode(ids)`.
 */
export class HfJsonTokenizer {
  constructor(tokJson) {
    const model = tokJson?.model || {};
    const vocabObj = model.vocab || {};
    const rawMerges = Array.isArray(model.merges) ? model.merges : [];
    const preTokStr = JSON.stringify(tokJson?.pre_tokenizer || tokJson?.decoder || "");
    this.isMetaspace = preTokStr.includes("Metaspace") || Object.prototype.hasOwnProperty.call(vocabObj, "\u2581the");
    this.isByteLevel = !this.isMetaspace;
    this.individualDigits = preTokStr.includes('"individual_digits":true') || preTokStr.includes('"individual_digits": true');

    this.tokenToId = new Map();
    this.idToToken = [];
    for (const [tok, id] of Object.entries(vocabObj)) {
      const idx = Number(id);
      this.tokenToId.set(tok, idx);
      this.idToToken[idx] = tok;
    }
    this.specialTokens = [];
    this.eosTokenIds = new Set();
    for (const at of (tokJson?.added_tokens || [])) {
      if (typeof at?.content === "string" && typeof at?.id === "number") {
        this.tokenToId.set(at.content, at.id);
        this.idToToken[at.id] = at.content;
        if (at.special) this.specialTokens.push(at.content);
      }
    }
    for (const eosStr of ["<end_of_utterance>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>", "<eos>"]) {
      const eid = this.tokenToId.get(eosStr);
      if (typeof eid === "number") this.eosTokenIds.add(eid);
    }
    const sortedSpecials = [...new Set(this.specialTokens)]
      .filter((t) => t.length >= 2)
      .sort((a, b) => b.length - a.length);
    this._specialSplitRe = sortedSpecials.length
      ? new RegExp(`(${sortedSpecials.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "g")
      : null;
    this.vocabSize = Math.max(this.idToToken.length, this.tokenToId.size);

    this.mergeRanks = new Map();
    for (let r = 0; r < rawMerges.length; r++) {
      const m = rawMerges[r];
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : String(m);
      this.mergeRanks.set(key, r);
    }

    this.byteToUnicode = new Array(256);
    for (const [ch, b] of GPT2_UNICODE_TO_BYTE.entries()) {
      this.byteToUnicode[b] = ch;
    }
    this._utf8Enc = new TextEncoder();
    this._utf8Dec = new TextDecoder("utf-8", { fatal: false });
    this._cache = new Map();
  }

  _bpeWord(symbols) {
    let word = symbols;
    while (word.length >= 2) {
      let bestRank = 1e12;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.mergeRanks.get(`${word[i]} ${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx < 0) break;
      const next = [];
      for (let i = 0; i < word.length; i++) {
        if (i < word.length - 1 && word[i] === word[bestIdx] && word[i + 1] === word[bestIdx + 1]) {
          next.push(word[i] + word[i + 1]);
          i++;
        } else {
          next.push(word[i]);
        }
      }
      word = next;
    }
    return word;
  }

  _encodePlainChunk(s, isFirstChunk = false) {
    if (!s) return [];
    if (this.isMetaspace) {
      const norm = ((isFirstChunk ? "\u2581" : "") + s.replace(/ /g, "\u2581"));
      const syms = this._bpeWord(Array.from(norm));
      const ids = [];
      for (const tok of syms) {
        const id = this.tokenToId.get(tok);
        if (id !== undefined) ids.push(id);
        else {
          for (const b of this._utf8Enc.encode(tok.replace(/\u2581/g, " "))) {
            const hex = `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`;
            const bid = this.tokenToId.get(hex);
            if (bid !== undefined) ids.push(bid);
          }
        }
      }
      return ids;
    }

    const pieceRe = this.individualDigits
      ? /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g
      : /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;
    const pieces = s.match(pieceRe) || [s];
    const out = [];
    for (const piece of pieces) {
      let cached = this._cache.get(piece);
      if (!cached) {
        const bytes = this._utf8Enc.encode(piece);
        const chars = new Array(bytes.length);
        for (let i = 0; i < bytes.length; i++) chars[i] = this.byteToUnicode[bytes[i]];
        const merged = this._bpeWord(chars);
        cached = [];
        for (const m of merged) {
          const id = this.tokenToId.get(m);
          if (id !== undefined) cached.push(id);
        }
        if (this._cache.size < 50_000) this._cache.set(piece, cached);
      }
      for (let i = 0; i < cached.length; i++) out.push(cached[i]);
    }
    return out;
  }

  encode(text) {
    const s = String(text ?? "");
    if (!s) return [];
    if (!this._specialSplitRe) return this._encodePlainChunk(s, true);
    const parts = s.split(this._specialSplitRe);
    const out = [];
    let plainCount = 0;
    for (const part of parts) {
      if (!part) continue;
      const spId = this.tokenToId.get(part);
      if (spId !== undefined && this.specialTokens.includes(part)) {
        out.push(spId);
      } else {
        const chunkIds = this._encodePlainChunk(part, plainCount === 0 && out.length === 0);
        plainCount++;
        for (let i = 0; i < chunkIds.length; i++) out.push(chunkIds[i]);
      }
    }
    return out;
  }

  decode(ids) {
    if (!ids || !ids.length) return "";
    if (this.isMetaspace) {
      const parts = [];
      for (const id of ids) {
        const tok = this.idToToken[id];
        if (!tok || this.specialTokens.includes(tok)) continue;
        const hexMatch = /^<0x([0-9A-Fa-f]{2})>$/.exec(tok);
        if (hexMatch) parts.push(String.fromCharCode(parseInt(hexMatch[1], 16)));
        else parts.push(tok);
      }
      return parts.join("").replace(/\u2581/g, " ").replace(/^ /, "");
    }
    const bytes = [];
    for (const id of ids) {
      const tok = this.idToToken[id];
      if (!tok || this.specialTokens.includes(tok)) continue;
      for (const ch of tok) {
        const b = GPT2_UNICODE_TO_BYTE.get(ch);
        if (b !== undefined) bytes.push(b);
        else {
          for (const ub of this._utf8Enc.encode(ch)) bytes.push(ub);
        }
      }
    }
    return this._utf8Dec.decode(new Uint8Array(bytes));
  }
}

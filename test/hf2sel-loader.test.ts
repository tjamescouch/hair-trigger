import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { BPETokenizer } from "../src/web/bpe.mjs";
import defaultBpeSpec from "../src/web/default-bpe.json" with { type: "json" };
import { convertHfWeightsToEngine, HfJsonTokenizer, parseSafetensorsBuffer } from "../src/web/hf2sel-loader.mjs";
import { KinderaBrowserEngine } from "../src/web/webgpu-bpe-engine.mjs";

function makeSafetensorsBytes(tensorsObj, useBf16 = false) {
  const header = {};
  const chunks = [];
  let offset = 0;
  const tmpF32 = new Float32Array(1);
  const tmpU32 = new Uint32Array(tmpF32.buffer);

  for (const [name, { data, shape }] of Object.entries(tensorsObj)) {
    let raw = null;
    let dtype = "F32";
    if (useBf16) {
      dtype = "BF16";
      const u16 = new Uint16Array(data.length);
      for (let i = 0; i < data.length; i++) {
        tmpF32[0] = data[i];
        u16[i] = (tmpU32[0] >>> 16) & 0xffff;
      }
      raw = Buffer.from(u16.buffer, u16.byteOffset, u16.byteLength);
    } else {
      const f32 = Float32Array.from(data);
      raw = Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength);
    }
    header[name] = { dtype, shape, data_offsets: [offset, offset + raw.length] };
    chunks.push(raw);
    offset += raw.length;
  }
  let hdrBuf = Buffer.from(JSON.stringify(header), "utf-8");
  const pad = (8 - (hdrBuf.length % 8)) % 8;
  if (pad) hdrBuf = Buffer.concat([hdrBuf, Buffer.alloc(pad, 0x20)]);
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(hdrBuf.length), 0);
  return Buffer.concat([lenBuf, hdrBuf, ...chunks]);
}

function detVec(n, seed = 1, scale = 0.12) {
  const out = new Float32Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = (((s / 4294967296) * 2) - 1) * scale;
  }
  return out;
}

/**
 * Independent portable Float64 reference forward pass for Llama/Qwen2/SmolVLM GQA + RoPE + SwiGLU
 * so Ubuntu CI runs 100% self-contained with zero external Python paths!
 */
function refLlamaGqaForwardF64(cfg, weightMap, toks) {
  const tcfg = cfg.text_config || cfg;
  const dm = tcfg.hidden_size;
  const nh = tcfg.num_attention_heads;
  const nkv = tcfg.num_key_value_heads ?? nh;
  const ng = Math.floor(nh / nkv);
  const dk = tcfg.head_dim ?? Math.floor(dm / nh);
  const dh = tcfg.intermediate_size;
  const nl = tcfg.num_hidden_layers;
  const v = tcfg.vocab_size;
  const eps = tcfg.rms_norm_eps ?? 1e-5;
  const theta = tcfg.rope_theta ?? 10000.0;
  const L = toks.length;
  const pfx = weightMap.has("model.text_model.embed_tokens.weight") ? "model.text_model." : "model.";
  if (cfg.vision_config && !weightMap.has("model.vision_model.embeddings.patch_embedding.weight")) {
    const dv = cfg.vision_config.hidden_size;
    const nhv = cfg.vision_config.num_attention_heads;
    const dhv = cfg.vision_config.intermediate_size;
    const nvl = cfg.vision_config.num_hidden_layers;
    const ps = cfg.vision_config.patch_size;
    const ni = (cfg.vision_config.image_size / ps) ** 2;
    const sf = cfg.scale_factor || 2;
    const pd = 3 * ps * ps;
    const putV = (k, n, s) => { if (!weightMap.has(k)) weightMap.set(k, { data: detVec(n, s), shape: [n] }); };
    putV("model.vision_model.embeddings.patch_embedding.weight", dv * pd, 91);
    putV("model.vision_model.embeddings.patch_embedding.bias", dv, 92);
    putV("model.vision_model.embeddings.position_embedding.weight", ni * dv, 93);
    for (let l = 0; l < nvl; l++) {
      const lp = `model.vision_model.encoder.layers.${l}.`;
      putV(`${lp}layer_norm1.weight`, dv, 100 + l);
      putV(`${lp}layer_norm1.bias`, dv, 110 + l);
      putV(`${lp}self_attn.q_proj.weight`, dv * dv, 120 + l);
      putV(`${lp}self_attn.q_proj.bias`, dv, 130 + l);
      putV(`${lp}self_attn.k_proj.weight`, dv * dv, 140 + l);
      putV(`${lp}self_attn.k_proj.bias`, dv, 150 + l);
      putV(`${lp}self_attn.v_proj.weight`, dv * dv, 160 + l);
      putV(`${lp}self_attn.v_proj.bias`, dv, 170 + l);
      putV(`${lp}self_attn.out_proj.weight`, dv * dv, 180 + l);
      putV(`${lp}self_attn.out_proj.bias`, dv, 190 + l);
      putV(`${lp}layer_norm2.weight`, dv, 200 + l);
      putV(`${lp}layer_norm2.bias`, dv, 210 + l);
      putV(`${lp}mlp.fc1.weight`, dhv * dv, 220 + l);
      putV(`${lp}mlp.fc1.bias`, dhv, 230 + l);
      putV(`${lp}mlp.fc2.weight`, dv * dhv, 240 + l);
      putV(`${lp}mlp.fc2.bias`, dv, 250 + l);
    }
    putV("model.vision_model.post_layernorm.weight", dv, 260);
    putV("model.vision_model.post_layernorm.bias", dv, 261);
    putV("model.connector.modality_projection.proj.weight", dm * sf * sf * dv, 262);
  }

  const get = (k) => Float64Array.from(weightMap.get(k).data);
  const rms = (x, w) => {
    let sq = 0;
    for (let i = 0; i < dm; i++) sq += x[i] * x[i];
    const inv = 1 / Math.sqrt(sq / dm + eps);
    const out = new Float64Array(dm);
    for (let i = 0; i < dm; i++) out[i] = x[i] * inv * w[i];
    return out;
  };
  const mv = (W, x, rows, cols, b = null) => {
    const out = new Float64Array(rows);
    for (let r = 0; r < rows; r++) {
      let acc = b ? b[r] : 0;
      const base = r * cols;
      for (let c = 0; c < cols; c++) acc += W[base + c] * x[c];
      out[r] = acc;
    }
    return out;
  };
  const rope = (vec, heads, pos) => {
    const half = dk >> 1;
    for (let i = 0; i < half; i++) {
      const ang = pos / Math.pow(theta, (2 * i) / dk);
      const cs = Math.cos(ang), sn = Math.sin(ang);
      for (let h = 0; h < heads; h++) {
        const b = h * dk;
        const v1 = vec[b + i], v2 = vec[b + half + i];
        vec[b + i] = v1 * cs - v2 * sn;
        vec[b + half + i] = v2 * cs + v1 * sn;
      }
    }
  };

  const em = get(`${pfx}embed_tokens.weight`);
  let xs = toks.map((t) => em.slice(t * dm, (t + 1) * dm));

  for (let l = 0; l < nl; l++) {
    const lp = `${pfx}layers.${l}.`;
    const inW = get(`${lp}input_layernorm.weight`);
    const wq = get(`${lp}self_attn.q_proj.weight`);
    const wk = get(`${lp}self_attn.k_proj.weight`);
    const wv = get(`${lp}self_attn.v_proj.weight`);
    const wo = get(`${lp}self_attn.o_proj.weight`);
    const bq = weightMap.has(`${lp}self_attn.q_proj.bias`) ? get(`${lp}self_attn.q_proj.bias`) : null;
    const bk = weightMap.has(`${lp}self_attn.k_proj.bias`) ? get(`${lp}self_attn.k_proj.bias`) : null;
    const bv = weightMap.has(`${lp}self_attn.v_proj.bias`) ? get(`${lp}self_attn.v_proj.bias`) : null;

    const qs = [], ks = [], vs = [];
    for (let t = 0; t < L; t++) {
      const nx = rms(xs[t], inW);
      const q = mv(wq, nx, nh * dk, dm, bq);
      const k = mv(wk, nx, nkv * dk, dm, bk);
      const vv = mv(wv, nx, nkv * dk, dm, bv);
      rope(q, nh, t);
      rope(k, nkv, t);
      qs.push(q); ks.push(k); vs.push(vv);
    }

    for (let t = 0; t < L; t++) {
      const ctx = new Float64Array(nh * dk);
      for (let h = 0; h < nh; h++) {
        const kv = Math.floor(h / ng);
        const sc = new Float64Array(t + 1);
        let mx = -1e30;
        for (let j = 0; j <= t; j++) {
          let dot = 0;
          for (let d = 0; d < dk; d++) dot += qs[t][h * dk + d] * ks[j][kv * dk + d];
          sc[j] = dot / Math.sqrt(dk);
          if (sc[j] > mx) mx = sc[j];
        }
        let sum = 0;
        for (let j = 0; j <= t; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
        for (let j = 0; j <= t; j++) {
          const p = sc[j] / sum;
          for (let d = 0; d < dk; d++) ctx[h * dk + d] += p * vs[j][kv * dk + d];
        }
      }
      const o = mv(wo, ctx, dm, nh * dk);
      for (let i = 0; i < dm; i++) xs[t][i] += o[i];
    }

    const postW = get(`${lp}post_attention_layernorm.weight`);
    const wg = get(`${lp}mlp.gate_proj.weight`);
    const wu = get(`${lp}mlp.up_proj.weight`);
    const wd = get(`${lp}mlp.down_proj.weight`);
    for (let t = 0; t < L; t++) {
      const nx = rms(xs[t], postW);
      const g = mv(wg, nx, dh, dm);
      const u = mv(wu, nx, dh, dm);
      const act = new Float64Array(dh);
      for (let i = 0; i < dh; i++) act[i] = (g[i] / (1 + Math.exp(-g[i]))) * u[i];
      const down = mv(wd, act, dm, dh);
      for (let i = 0; i < dm; i++) xs[t][i] += down[i];
    }
  }

  const normW = get(`${pfx}norm.weight`);
  const tie = Boolean(tcfg.tie_word_embeddings ?? cfg.tie_word_embeddings);
  const lmW = (!tie && weightMap.has("lm_head.weight")) ? get("lm_head.weight") : em;
  const nf = rms(xs[L - 1], normW);
  return mv(lmW, nf, v, dm);
}

test("hf2sel-loader hot-swaps Qwen2 and SmolVLM (Idefics3) GQA + RoPE + SwiGLU BF16 safetensors into KinderaBrowserEngine", async () => {
  for (const isSmolVlm of [false, true]) {
    const dm = 18, nh = 6, nkv = 2, dk = 4, dh = 32, nl = 2, v = 32;
    const cfg = isSmolVlm
      ? {
          architectures: ["Idefics3ForConditionalGeneration"],
          model_type: "idefics3",
          scale_factor: 2,
          tie_word_embeddings: false,
          vision_config: { hidden_size: 16, num_attention_heads: 2, intermediate_size: 32, num_hidden_layers: 1, image_size: 8, patch_size: 4 },
          text_config: {
            model_type: "llama",
            hidden_size: dm,
            num_attention_heads: nh,
            num_key_value_heads: nkv,
            head_dim: dk,
            intermediate_size: dh,
            num_hidden_layers: nl,
            vocab_size: v,
            rms_norm_eps: 1e-5,
            rope_theta: 100000.0,
            tie_word_embeddings: false,
          },
        }
      : {
          model_type: "qwen2",
          hidden_size: dm,
          num_attention_heads: nh,
          num_key_value_heads: nkv,
          head_dim: dk,
          intermediate_size: dh,
          num_hidden_layers: nl,
          vocab_size: v,
          rms_norm_eps: 1e-5,
          rope_theta: 10000.0,
          tie_word_embeddings: true,
        };

    const pfx = isSmolVlm ? "model.text_model." : "model.";
    const raw = {
      [`${pfx}embed_tokens.weight`]: { data: detVec(v * dm, 11), shape: [v, dm] },
      [`${pfx}norm.weight`]: { data: detVec(dm, 12, 0.05).map((x) => 1 + x), shape: [dm] },
    };
    if (isSmolVlm) {
      raw["lm_head.weight"] = { data: detVec(v * dm, 15), shape: [v, dm] };
      const dv = cfg.vision_config.hidden_size;
      const dhv = cfg.vision_config.intermediate_size;
      const nvl = cfg.vision_config.num_hidden_layers;
      const ps = cfg.vision_config.patch_size;
      const ni = (cfg.vision_config.image_size / ps) ** 2;
      const sf = cfg.scale_factor || 2;
      const pd = 3 * ps * ps;
      raw["model.vision_model.embeddings.patch_embedding.weight"] = { data: detVec(dv * pd, 91), shape: [dv, 3, ps, ps] };
      raw["model.vision_model.embeddings.patch_embedding.bias"] = { data: detVec(dv, 92), shape: [dv] };
      raw["model.vision_model.embeddings.position_embedding.weight"] = { data: detVec(ni * dv, 93), shape: [ni, dv] };
      for (let vl = 0; vl < nvl; vl++) {
        const vlp = `model.vision_model.encoder.layers.${vl}.`;
        raw[`${vlp}layer_norm1.weight`] = { data: detVec(dv, 140 + vl, 0.05).map((x) => 1 + x), shape: [dv] };
        raw[`${vlp}layer_norm1.bias`] = { data: detVec(dv, 150 + vl, 0.02), shape: [dv] };
        raw[`${vlp}self_attn.q_proj.weight`] = { data: detVec(dv * dv, 160 + vl), shape: [dv, dv] };
        raw[`${vlp}self_attn.q_proj.bias`] = { data: detVec(dv, 170 + vl, 0.02), shape: [dv] };
        raw[`${vlp}self_attn.k_proj.weight`] = { data: detVec(dv * dv, 180 + vl), shape: [dv, dv] };
        raw[`${vlp}self_attn.k_proj.bias`] = { data: detVec(dv, 190 + vl, 0.02), shape: [dv] };
        raw[`${vlp}self_attn.v_proj.weight`] = { data: detVec(dv * dv, 200 + vl), shape: [dv, dv] };
        raw[`${vlp}self_attn.v_proj.bias`] = { data: detVec(dv, 210 + vl, 0.02), shape: [dv] };
        raw[`${vlp}self_attn.out_proj.weight`] = { data: detVec(dv * dv, 220 + vl), shape: [dv, dv] };
        raw[`${vlp}self_attn.out_proj.bias`] = { data: detVec(dv, 230 + vl, 0.02), shape: [dv] };
        raw[`${vlp}layer_norm2.weight`] = { data: detVec(dv, 240 + vl, 0.05).map((x) => 1 + x), shape: [dv] };
        raw[`${vlp}layer_norm2.bias`] = { data: detVec(dv, 250 + vl, 0.02), shape: [dv] };
        raw[`${vlp}mlp.fc1.weight`] = { data: detVec(dhv * dv, 260 + vl), shape: [dhv, dv] };
        raw[`${vlp}mlp.fc1.bias`] = { data: detVec(dhv, 270 + vl, 0.02), shape: [dhv] };
        raw[`${vlp}mlp.fc2.weight`] = { data: detVec(dv * dhv, 280 + vl), shape: [dv, dhv] };
        raw[`${vlp}mlp.fc2.bias`] = { data: detVec(dv, 290 + vl, 0.02), shape: [dv] };
      }
      raw["model.vision_model.post_layernorm.weight"] = { data: detVec(dv, 300, 0.05).map((x) => 1 + x), shape: [dv] };
      raw["model.vision_model.post_layernorm.bias"] = { data: detVec(dv, 301, 0.02), shape: [dv] };
      raw["model.connector.modality_projection.proj.weight"] = { data: detVec(dm * sf * sf * dv, 302), shape: [dm, sf * sf * dv] };
    }
    for (let l = 0; l < nl; l++) {
      const p = `${pfx}layers.${l}.`;
      raw[`${p}input_layernorm.weight`] = { data: detVec(dm, 20 + l, 0.05).map((x) => 1 + x), shape: [dm] };
      raw[`${p}self_attn.q_proj.weight`] = { data: detVec(nh * dk * dm, 30 + l), shape: [nh * dk, dm] };
      raw[`${p}self_attn.k_proj.weight`] = { data: detVec(nkv * dk * dm, 40 + l), shape: [nkv * dk, dm] };
      raw[`${p}self_attn.v_proj.weight`] = { data: detVec(nkv * dk * dm, 50 + l), shape: [nkv * dk, dm] };
      if (!isSmolVlm) {
        raw[`${p}self_attn.q_proj.bias`] = { data: detVec(nh * dk, 60 + l, 0.03), shape: [nh * dk] };
        raw[`${p}self_attn.k_proj.bias`] = { data: detVec(nkv * dk, 70 + l, 0.03), shape: [nkv * dk] };
        raw[`${p}self_attn.v_proj.bias`] = { data: detVec(nkv * dk, 80 + l, 0.03), shape: [nkv * dk] };
      }
      raw[`${p}self_attn.o_proj.weight`] = { data: detVec(dm * nh * dk, 90 + l), shape: [dm, nh * dk] };
      raw[`${p}post_attention_layernorm.weight`] = { data: detVec(dm, 100 + l, 0.05).map((x) => 1 + x), shape: [dm] };
      raw[`${p}mlp.gate_proj.weight`] = { data: detVec(dh * dm, 110 + l), shape: [dh, dm] };
      raw[`${p}mlp.up_proj.weight`] = { data: detVec(dh * dm, 120 + l), shape: [dh, dm] };
      raw[`${p}mlp.down_proj.weight`] = { data: detVec(dm * dh, 130 + l), shape: [dm, dh] };
    }

    const stBytes = makeSafetensorsBytes(raw, true);
    const weightMap = parseSafetensorsBuffer(stBytes);
    const converted = convertHfWeightsToEngine(cfg, weightMap, { maxContextLen: 32 });
    assert.equal(converted.family, isSmolVlm ? "smolvlm" : "llama");
    assert.ok(converted.selSource.includes("rope("));

    const tok = new BPETokenizer(defaultBpeSpec);
    const engine = new KinderaBrowserEngine(tok);
    engine.visionScale = 0.0;
    await engine.hotSwapTensors(converted.tensors, converted.shapes, "hf-mini.sel.npz", {
      hfSpec: converted.hfSpec,
      selSource: converted.selSource,
    });

    const toks = [3, 7, 11, 5, 19];
    const refLastLogits = refLlamaGqaForwardF64(cfg, weightMap, toks);

    engine.clearKvCache("test");
    let browserLastLogits = null;
    for (let pos = 0; pos < toks.length; pos++) {
      browserLastLogits = engine._stepSingleTokenCpu(toks[pos], pos);
    }
    let maxDiff = 0;
    for (let i = 0; i < v; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(browserLastLogits[i] - refLastLogits[i]));
    }
    assert.ok(maxDiff < 1e-5, `Expected browser hf2sel logits (${converted.family}) to match reference within 1e-5, got ${maxDiff}`);

    if (isSmolVlm) {
      // Verify 12-layer SigLIP + 4x4 pixel_shuffle vision tower executes end-to-end on a 96x96 eye frame!
      engine.visionScale = 1.0;
      engine.visionMode = "live";
      const fakeRgba = new Uint8Array(96 * 96 * 4);
      for (let i = 0; i < fakeRgba.length; i += 4) {
        fakeRgba[i] = (i * 17) & 255;
        fakeRgba[i + 1] = (i * 31) & 255;
        fakeRgba[i + 2] = (i * 47) & 255;
        fakeRgba[i + 3] = 255;
      }
      engine.ingestRetinalRgba96(fakeRgba, "test_eye");
      const visToks = engine._encodeSmolVlmSiglipRgba96(fakeRgba);
      assert.ok(visToks instanceof Float32Array && visToks.length > 0, "SigLIP vision tower must output projected visual tokens");
      assert.ok(visToks.every((x) => Number.isFinite(x)), "SigLIP visual tokens must be finite");
    }

    // Optional local sel2metal cross-check when present on developer machine (skipped automatically on Ubuntu CI!)
    const localPy = "/Users/jamescouch/dev/owavefront/.venv/bin/python";
    const localS2m = "/Users/jamescouch/dev/sel2rtl/.claude/worktrees/sel2metal/build/sel2metal";
    const localHf2sel = "/Users/jamescouch/dev/hf2sel";
    if (!isSmolVlm && existsSync(localPy) && existsSync(localS2m) && existsSync(localHf2sel)) {
      const td = mkdtempSync(join(tmpdir(), "ht-hf2sel-"));
      try {
        writeFileSync(join(td, "config.json"), JSON.stringify(cfg));
        writeFileSync(join(td, "model.safetensors"), stBytes);
        const pyOut = execFileSync(
          localPy,
          [
            "-c",
            `
import json, subprocess, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "${localHf2sel}")
from hf2sel import ingest_model
td = Path(sys.argv[1])
res = ingest_model(td, td / "out", seq_len=5)
z = dict(np.load(res.npz_path))
z["Toks"] = np.array([3, 7, 11, 5, 19], dtype=np.int32)
np.savez(td / "in.npz", **z)
subprocess.run(["${localS2m}", "run", str(res.sel_path), "logits", "--data", str(td / "in.npz"), "--backend", "cpu", "--out", str(td / "out.npz")], check=True, capture_output=True)
lg = np.load(td / "out.npz")["logits"]
print(json.dumps(lg[-1].tolist()))
`,
            td,
          ],
          { encoding: "utf-8" },
        );
        const s2mLogits = JSON.parse(pyOut.trim());
        for (let i = 0; i < v; i++) {
          assert.ok(Math.abs(browserLastLogits[i] - s2mLogits[i]) < 1e-5);
        }
      } finally {
        rmSync(td, { recursive: true, force: true });
      }
    }
  }
});

test("HfJsonTokenizer round-trips ByteLevel, Metaspace, and SmolVLM special chat tokens (<|im_start|>, <end_of_utterance>)", () => {
  const tok = new HfJsonTokenizer({
    model: {
      vocab: { H: 0, i: 1, "\u0120": 2, w: 3, o: 4, Hi: 5, "\u0120wo": 6, S: 10, y: 11, s: 12, ":": 13, "\u0120Hi": 14 },
      merges: ["H i", "\u0120 w", "\u0120w o", "\u0120 H", "\u0120H i"],
    },
    added_tokens: [
      { id: 7, content: "<|endoftext|>", special: true },
      { id: 8, content: "<|im_start|>", special: true },
      { id: 9, content: "<end_of_utterance>", special: true },
    ],
  });
  const ids = tok.encode("Hi wo");
  assert.deepEqual(ids, [5, 6]);
  assert.equal(tok.decode([5, 6, 7]), "Hi wo");

  // Special tokens MUST stay atomic IDs (8 and 9), never fractured into '<', '|', 'im_start', etc.
  const chatIds = tok.encode("<|im_start|>S: Hi<end_of_utterance>");
  assert.equal(chatIds[0], 8);
  assert.equal(chatIds[chatIds.length - 1], 9);
  assert.equal(tok.eosTokenIds.has(9), true);

  // Verify SmolVLM native chat formatting in KinderaBrowserEngine
  const eng = new KinderaBrowserEngine(new BPETokenizer(defaultBpeSpec));
  eng.tokenizer = tok;
  eng.spec.isHfArch = true;
  eng.hfSpec = { arch: "smolvlm" };
  const fmt = eng._formatMessages(
    [
      { role: "system", content: "Play Hair Trigger." },
      { role: "user", content: "[Round 1/32] Reply [ACTION: harvest]." },
    ],
    1024,
    56,
  );
  assert.ok(fmt.promptStr.startsWith("<|im_start|>System: Play Hair Trigger.<end_of_utterance>\n"));
  assert.ok(fmt.promptStr.includes("User: [Round 1/32] Reply [ACTION: harvest].<end_of_utterance>\nAssistant:"));
  // Untrained vision0.Wv MUST NEVER pollute HF/VLM models!
  assert.equal(eng._visionBias(), null);

  // Verify individual_digits pre-tokenizer splits "100" into 3 single-digit pieces
  const digTok = new HfJsonTokenizer({
    pre_tokenizer: { type: "Sequence", pretokenizers: [{ type: "Digits", individual_digits: true }, { type: "ByteLevel" }] },
    model: { vocab: { "1": 1, "0": 2 }, merges: [] },
  });
  assert.deepEqual(digTok.encode("100"), [1, 2, 2]);
});

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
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

test("hf2sel-loader hot-swaps Llama/Qwen2 GQA + RoPE + SwiGLU BF16 safetensors into KinderaBrowserEngine", async () => {
  const dm = 16, nh = 4, nkv = 2, dk = 4, dh = 32, nl = 2, v = 32;
  const cfg = {
    model_type: "qwen2",
    hidden_size: dm,
    num_attention_heads: nh,
    num_key_value_heads: nkv,
    intermediate_size: dh,
    num_hidden_layers: nl,
    vocab_size: v,
    rms_norm_eps: 1e-5,
    rope_theta: 10000.0,
    tie_word_embeddings: true,
  };
  const raw = {
    "model.embed_tokens.weight": { data: detVec(v * dm, 11), shape: [v, dm] },
    "model.norm.weight": { data: detVec(dm, 12, 0.05).map((x) => 1 + x), shape: [dm] },
  };
  for (let l = 0; l < nl; l++) {
    const p = `model.layers.${l}.`;
    raw[`${p}input_layernorm.weight`] = { data: detVec(dm, 20 + l, 0.05).map((x) => 1 + x), shape: [dm] };
    raw[`${p}self_attn.q_proj.weight`] = { data: detVec(nh * dk * dm, 30 + l), shape: [nh * dk, dm] };
    raw[`${p}self_attn.k_proj.weight`] = { data: detVec(nkv * dk * dm, 40 + l), shape: [nkv * dk, dm] };
    raw[`${p}self_attn.v_proj.weight`] = { data: detVec(nkv * dk * dm, 50 + l), shape: [nkv * dk, dm] };
    raw[`${p}self_attn.q_proj.bias`] = { data: detVec(nh * dk, 60 + l, 0.03), shape: [nh * dk] };
    raw[`${p}self_attn.k_proj.bias`] = { data: detVec(nkv * dk, 70 + l, 0.03), shape: [nkv * dk] };
    raw[`${p}self_attn.v_proj.bias`] = { data: detVec(nkv * dk, 80 + l, 0.03), shape: [nkv * dk] };
    raw[`${p}self_attn.o_proj.weight`] = { data: detVec(dm * nh * dk, 90 + l), shape: [dm, nh * dk] };
    raw[`${p}post_attention_layernorm.weight`] = { data: detVec(dm, 100 + l, 0.05).map((x) => 1 + x), shape: [dm] };
    raw[`${p}mlp.gate_proj.weight`] = { data: detVec(dh * dm, 110 + l), shape: [dh, dm] };
    raw[`${p}mlp.up_proj.weight`] = { data: detVec(dh * dm, 120 + l), shape: [dh, dm] };
    raw[`${p}mlp.down_proj.weight`] = { data: detVec(dm * dh, 130 + l), shape: [dm, dh] };
  }

  const stBytes = makeSafetensorsBytes(raw, true);
  const weightMap = parseSafetensorsBuffer(stBytes);
  const converted = convertHfWeightsToEngine(cfg, weightMap, { maxContextLen: 32 });
  assert.equal(converted.family, "llama");
  assert.ok(converted.selSource.includes("rope("));

  const tok = new BPETokenizer(defaultBpeSpec);
  const engine = new KinderaBrowserEngine(tok);
  engine.visionScale = 0.0;
  await engine.hotSwapTensors(converted.tensors, converted.shapes, "qwen2-mini.sel.npz", {
    hfSpec: converted.hfSpec,
    selSource: converted.selSource,
  });

  // Cross-check browser engine forward logits directly against Python hf2sel + sel2metal!
  const td = mkdtempSync(join(tmpdir(), "ht-hf2sel-"));
  try {
    writeFileSync(join(td, "config.json"), JSON.stringify(cfg));
    writeFileSync(join(td, "model.safetensors"), stBytes);
    const toks = [3, 7, 11, 5, 19];
    const pyOut = execFileSync(
      "/Users/jamescouch/dev/owavefront/.venv/bin/python",
      [
        "-c",
        `
import json, subprocess, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/Users/jamescouch/dev/hf2sel")
from hf2sel import ingest_model
td = Path(sys.argv[1])
res = ingest_model(td, td / "out", seq_len=5)
z = dict(np.load(res.npz_path))
z["Toks"] = np.array([3, 7, 11, 5, 19], dtype=np.int32)
np.savez(td / "in.npz", **z)
subprocess.run(["/Users/jamescouch/dev/sel2rtl/.claude/worktrees/sel2metal/build/sel2metal", "run", str(res.sel_path), "logits", "--data", str(td / "in.npz"), "--backend", "cpu", "--out", str(td / "out.npz")], check=True, capture_output=True)
lg = np.load(td / "out.npz")["logits"]
print(json.dumps(lg[-1].tolist()))
`,
        td,
      ],
      { encoding: "utf-8" },
    );
    const sel2metalLastLogits = JSON.parse(pyOut.trim());

    engine.clearKvCache("test");
    let browserLastLogits = null;
    for (let pos = 0; pos < toks.length; pos++) {
      browserLastLogits = engine._stepSingleTokenCpu(toks[pos], pos);
    }
    let maxDiff = 0;
    for (let i = 0; i < v; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(browserLastLogits[i] - sel2metalLastLogits[i]));
    }
    assert.ok(maxDiff < 1e-5, `Expected browser hf2sel logits to match sel2metal within 1e-5, got ${maxDiff}`);
  } finally {
    rmSync(td, { recursive: true, force: true });
  }
});

test("HfJsonTokenizer round-trips ByteLevel and Metaspace vocabularies", () => {
  const tok = new HfJsonTokenizer({
    model: {
      vocab: { H: 0, i: 1, "\u0120": 2, w: 3, o: 4, Hi: 5, "\u0120wo": 6 },
      merges: ["H i", "\u0120 w", "\u0120w o"],
    },
    added_tokens: [{ id: 7, content: "<|endoftext|>", special: true }],
  });
  const ids = tok.encode("Hi wo");
  assert.deepEqual(ids, [5, 6]);
  assert.equal(tok.decode([5, 6, 7]), "Hi wo");
});

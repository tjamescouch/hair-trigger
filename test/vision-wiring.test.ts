import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Vision input wired into the browser engine (live / blank eyes)", async () => {
  const { KinderaBrowserEngine } = await import("../src/web/webgpu-bpe-engine.mjs");

  // A minimal engine object exercising the real methods (no weights needed).
  const mk = () => {
    const DM = 4;
    const e: any = Object.create(KinderaBrowserEngine.prototype);
    e.spec = { DM, V: 8, L: 16 };
    const wv = new Float32Array(384 * DM);
    for (let r = 0; r < 384; r++) for (let c = 0; c < DM; c++) wv[r * DM + c] = (r % 7 === c ? 0.01 : 0);
    e.tensors = { "vision0.Wv": wv, "embed0.Em": new Float32Array(8 * DM).fill(0.5), "posenc0.P": new Float32Array(16 * DM) };
    e.liveRetinalVec = new Float32Array(384);
    e._visionFrames = 0; e._visionVersion = 1; e.visionMode = "live";
    return e;
  };

  it("adds liveRetinalVec x vision0.Wv to every token's input embedding in live mode", () => {
    const e = mk();
    e.setVisionScale(1); // unit scale so the expected bias is the raw liveRetinalVec x Wv (default is 0.1)
    const base = e._buildTokenPosEmbedBatch([1, 2], 0);
    assert.deepEqual(Array.from(base), new Array(8).fill(0.5), "no frame yet: identical to blank");
    e.liveRetinalVec.fill(1); e._visionFrames = 1; e._visionVersion++;
    const live = e._buildTokenPosEmbedBatch([1, 2], 0);
    const b = e._visionBias();
    for (let s = 0; s < 2; s++) for (let c = 0; c < 4; c++) {
      let want = 0; for (let r = 0; r < 384; r++) want += 1 * e.tensors["vision0.Wv"][r * 4 + c];
      assert.ok(Math.abs(live[s * 4 + c] - (0.5 + want)) < 1e-6);
      assert.ok(Math.abs(b[c] - want) < 1e-6);
    }
  });

  it("blank mode adds nothing; the KV-cache key changes with mode and frames", () => {
    const e = mk();
    e.liveRetinalVec.fill(1); e._visionFrames = 1;
    const kLive = e._visionKey();
    e.setVisionMode("blank");
    assert.equal(e._visionBias(), null);
    assert.deepEqual(Array.from(e._buildTokenPosEmbedBatch([1], 0)), [0.5, 0.5, 0.5, 0.5]);
    assert.equal(e._visionKey(), "none");
    e.setVisionMode("live");
    assert.notEqual(e._visionKey(), kLive, "new version after a mode switch");
  });

  it("vision scale multiplies the input; 0 turns vision off completely", () => {
    const e = mk();
    e.liveRetinalVec.fill(1); e._visionFrames = 1;
    const dflt = Array.from(e._visionBias());
    assert.equal(e.setVisionScale(1), 1);
    const full = Array.from(e._visionBias());
    for (let c = 0; c < 4; c++) assert.ok(Math.abs(dflt[c] - 0.1 * full[c]) < 1e-7, "default scale is 0.1");
    assert.equal(e.setVisionScale(0.5), 0.5);
    const half = Array.from(e._visionBias());
    for (let c = 0; c < 4; c++) assert.ok(Math.abs(half[c] - 0.5 * full[c]) < 1e-7);
    assert.equal(e.setVisionScale(0), 0);
    assert.equal(e._visionBias(), null, "scale 0 adds nothing");
    assert.deepEqual(Array.from(e._buildTokenPosEmbedBatch([1], 0)), [0.5, 0.5, 0.5, 0.5]);
    assert.equal(e._visionKey(), "none");
    assert.equal(e.setVisionScale(7), 2, "clamped to 2");
    assert.equal(e.setVisionScale("x"), 0.1, "not a number: back to the 0.1 default");
    assert.deepEqual(Array.from(e._visionBias()), dflt);
    const wk = readFileSync(join(repoRoot, "src", "web", "llm-worker.mjs"), "utf8");
    assert.ok(wk.includes('type === "setVisionScale"'));
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf8");
    assert.ok(host.includes('route === "/vision/scale"'));
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.match(html, /id="ht-vision-scale" type="range" min="0" max="2" step="0.05" value="0.1"/);
    assert.ok(html.includes('localStorage.setItem(KEY') && html.includes('"ht_vision_scale"'), "scale persisted");
    assert.ok(readFileSync(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs"), "utf8").includes("if (!Number.isFinite(this.visionScale)) this.visionScale = 0.1;"), "kept across checkpoint swaps");
    assert.ok(readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8").includes("ht-vision-scale"), "files/web rebuilt");
  });

  it("frames are forwarded to the worker that generates; worker handles them; Settings toggle defaults to live and labels trained SigLIP vs untrained Lily", () => {
    const eng = readFileSync(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs"), "utf8");
    assert.ok(eng.includes('this._callWorker("ingestRetina"'));
    assert.ok(eng.includes("if (this._kvVisionKey !== visKey) matchLen = 0;"));
    const wk = readFileSync(join(repoRoot, "src", "web", "llm-worker.mjs"), "utf8");
    assert.ok(wk.includes('type === "ingestRetina"') && wk.includes('type === "setVisionMode"'));
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.match(html, /name="ht-vision-mode" value="live" checked/);
    assert.match(html, /Blank eyes \(diagnostic\)/);
    assert.match(html, /Vision input \(trained SigLIP 12L on SmolVLM · untrained on Lily 85M\)/);
    assert.ok(readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8").includes("ht-vision-mode"), "files/web rebuilt");
  });
});

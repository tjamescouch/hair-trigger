// Live-vs-blank-eyes ablation on held-out Hair Trigger boards, in the game's own engine (CPU path in Node).
// For each board the model answers twice with the SAME sampling seed: once with blank eyes (no visual input) and once
// with live eyes (an eye frame ingested through ingestRetinalRgba96 -> liveRetinalVec x vision0.Wv added at layer 0).
// FRAME SOURCE: Node has no WebGL, so the frame is a PROXY: a 96x96 top-down render of that board's terrain (SEL
// heightmap), sea level, bases and craters - not the in-game eye camera. Results say nothing about the real eye feed.
// Reports agreement with the hand-written reference label in both conditions, and drift (order kind / reply text
// changed between blank and live).
// Usage: FULLCTX=1 node --max-old-space-size=4096 --expose-gc src/training/vision_ablation.mjs <npz> [boards=24] [seed=1] [out.jsonl]
// Memory-safe: one engine, boards run one at a time, each finished board is appended to out.jsonl (resume = rerun the
// same command; done boards are skipped), and the run aborts if free system memory drops below ABL_MIN_FREE_MB
// (default 2048) or the process RSS exceeds ABL_MAX_RSS_MB (default 6144).
// ABL_VISION_SCALE (default 0.1, the game's default; range 0..2 like the Settings slider) sets the scale on the live-eye
// path, so a sweep is one run per scale with its own out.jsonl. The blank-eye answer does not depend on the scale.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const repo = process.env.HT_REPO || path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const A = await import(pathToFileURL(path.join(repo, "src/web/browser-arena.mjs")).href);
const { BPETokenizer } = await import(pathToFileURL(path.join(repo, "src/web/bpe.mjs")).href);
const { KinderaBrowserEngine } = await import(pathToFileURL(path.join(repo, "src/web/webgpu-bpe-engine.mjs")).href);
const { loadNpzTensors } = await import(pathToFileURL(path.join(repo, "src/web/npz.mjs")).href);
const { sel_terrain_seeded_js: T } = await import(pathToFileURL(path.join(repo, "files/avatar/sel_ballistics_webgl.js")).href);

const [npz, nBoards, seedArg] = [process.argv[2], Number(process.argv[3] || 24), Number(process.argv[4] || 1)];
const outPath = process.argv[5] || `vision_ablation_${seedArg}.jsonl`;
const os = await import("node:os");
const MIN_FREE = Number(process.env.ABL_MIN_FREE_MB || 2048), MAX_RSS = Number(process.env.ABL_MAX_RSS_MB || 6144);
// os.freemem() on macOS counts only truly free pages (often < 1 GB with tens of GB reclaimable), which tripped the guard
// on an idle machine. On darwin count free + inactive + speculative + purgeable pages from vm_stat instead.
const { execFileSync } = await import("node:child_process");
function availableMB() {
  if (process.platform !== "darwin") return os.freemem() / 1048576;
  try {
    const out = execFileSync("vm_stat", { encoding: "utf8" });
    const page = Number(/page size of (\d+)/.exec(out)?.[1] || 16384);
    const n = (k) => Number(new RegExp(`Pages ${k}:\\s+(\\d+)`).exec(out)?.[1] || 0);
    return (n("free") + n("inactive") + n("speculative") + n("purgeable")) * page / 1048576;
  } catch { return os.freemem() / 1048576; }
}
function memCheck(tag) {
  const free = availableMB(), rss = process.memoryUsage().rss / 1048576;
  process.stderr.write(`[mem ${tag}] free ${free.toFixed(0)} MB, rss ${rss.toFixed(0)} MB\n`);
  if (rss > MAX_RSS) { process.stderr.write(`ABORT: rss ${rss.toFixed(0)} MB > ${MAX_RSS}\n`); process.exit(3); }
  if (free < MIN_FREE) { process.stderr.write(`ABORT: free memory ${free.toFixed(0)} MB < ${MIN_FREE}\n`); process.exit(3); }
}
memCheck("start");
const tok = new BPETokenizer(JSON.parse(fs.readFileSync(path.join(repo, "src/web/default-bpe.json"), "utf8")));
const engine = new KinderaBrowserEngine(tok);
const buf = fs.readFileSync(npz);
const { tensors, shapes } = await loadNpzTensors(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
await engine.hotSwapTensors(tensors, shapes, path.basename(npz), { isBootstrap: false });
engine.autoSleepEnabled = false;
const visionScale = engine.setVisionScale(Number(process.env.ABL_VISION_SCALE ?? 0.1));
if (process.env.FULLCTX === "1") Object.defineProperty(engine, "paramCount", { get: () => 19_000_000 });
const hadWv = Object.prototype.hasOwnProperty.call(tensors, "vision0.Wv");

let s = (seedArg * 2654435761 + 99) >>> 0;
const rng = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
const kindOf = (t) => { const p = A.parseHairTriggerOrder(t); return p && p.valid ? p.kind : "invalid"; };

function proxyFrame(w) {
  const px = new Uint8Array(96 * 96 * 4);
  const t = [w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2];
  const sea = A.hairTriggerSeaLevel(w);
  for (let j = 0; j < 96; j++) for (let i = 0; i < 96; i++) {
    const x = -700 + (i / 95) * 1400, z = -420 + (j / 95) * 840;
    const y = T(x, z, ...t);
    const o = (j * 96 + i) * 4;
    if (y <= sea) { px[o] = 20; px[o + 1] = 60; px[o + 2] = 120; }
    else { const k = Math.max(0, Math.min(1, (y - sea) / 120)); px[o] = 60 + 120 * k; px[o + 1] = 110 + 60 * k; px[o + 2] = 50 + 80 * k; }
    px[o + 3] = 255;
  }
  const dot = (x, z, rgb, r = 2) => {
    const ci = Math.round(((x + 700) / 1400) * 95), cj = Math.round(((z + 420) / 840) * 95);
    for (let dj = -r; dj <= r; dj++) for (let di = -r; di <= r; di++) {
      const i = ci + di, j = cj + dj; if (i < 0 || j < 0 || i > 95 || j > 95) continue;
      const o = (j * 96 + i) * 4; px[o] = rgb[0]; px[o + 1] = rgb[1]; px[o + 2] = rgb[2];
    }
  };
  for (const c of w.craters || []) dot(c.x, c.z, [15, 15, 15], 1);
  dot(w.twin_x, w.twin_z, [255, 90, 54]);
  dot(w.lily_x, w.lily_z, [94, 234, 212]);
  return px;
}

// held-out boards (same recipe as eval_states.mjs, different seed range)
const boards = [];
for (let ep = 0; boards.length < nBoards && ep < 400; ep++) {
  const w = A.createHairTriggerWorld(810000 + ep * 61 + seedArg);
  for (let r = 0; r < 32 && !w.done; r++) {
    A.advanceHairTriggerRoundEconomy(w);
    if (w.done) break;
    const wt = A.selectStateAwareHairTriggerAction(w, "west");
    A.executeHairTriggerSideAction(w, "west", wt);
    if (w.done) break;
    if (r % 4 === 2 && boards.length < nBoards && rng() < 0.7) {
      boards.push({ prompt: A.formatHairTriggerPrompt(w, "east", wt, w.last_west_action), label: kindOf(A.selectStateAwareHairTriggerAction(w, "east")), frame: proxyFrame(w) });
    }
    A.executeHairTriggerSideAction(w, "east", A.selectStateAwareHairTriggerAction(w, "east"));
  }
}

const realRandom = Math.random;
const seeded = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
async function answer(prompt, seed) {
  Math.random = seeded(seed);
  try {
    return await engine.generateThoughtAndReply([{ role: "user", content: prompt }], { maxThoughtTokens: 28, maxNewTokens: 24, temperature: 0.34, fullContext: true });
  } finally { Math.random = realRandom; }
}

const rows = fs.existsSync(outPath) ? fs.readFileSync(outPath, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)) : [];
const doneIdx = new Set(rows.map((r) => r.i));
const t0 = Date.now();
for (let i = 0; i < boards.length; i++) {
  if (doneIdx.has(i)) continue;
  memCheck(`board ${i}`);
  const b = boards[i];
  engine.setVisionMode("blank");
  const g0 = await answer(b.prompt, 1000 + i);
  engine.setVisionMode("live");
  engine.ingestRetinalRgba96(b.frame, "ablation_proxy_topdown");
  const g1 = await answer(b.prompt, 1000 + i);
  const row = { i, label: b.label, blank: kindOf(g0.reply), live: kindOf(g1.reply), sameText: g0.reply === g1.reply && g0.thought === g1.thought, blankReply: g0.reply, liveReply: g1.reply };
  rows.push(row);
  fs.appendFileSync(outPath, JSON.stringify(row) + "\n");
  b.frame = null;
  engine.kvCachedIds = [];
  if (typeof globalThis.gc === "function") globalThis.gc();
  process.stderr.write(`board ${i + 1}/${boards.length} ${((Date.now() - t0) / 1000).toFixed(0)}s\n`);
}
const n = rows.length;
const agreeB = rows.filter((r) => r.blank === r.label).length, agreeL = rows.filter((r) => r.live === r.label).length;
const kindChanged = rows.filter((r) => r.blank !== r.live).length, textChanged = rows.filter((r) => !r.sameText).length;
const validB = rows.filter((r) => r.blank !== "invalid").length, validL = rows.filter((r) => r.live !== "invalid").length;
console.log(JSON.stringify({ seed: seedArg, npz: path.basename(npz), visionScale, checkpointHasVisionWv: hadWv, frameSource: "proxy top-down terrain render (not the in-game eye)", n,
  agreement: { blank: agreeB, live: agreeL }, valid: { blank: validB, live: validL }, drift: { orderKindChanged: kindChanged, replyTextChanged: textChanged }, rows }, null, 1));

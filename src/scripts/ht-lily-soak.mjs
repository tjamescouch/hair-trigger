#!/usr/bin/env node
/**
 * Headless Lily-vs-Lily soak through BrowserGameCoordinator with a real .npz.
 * Uses the same generateThoughtAndReply path as the browser game (headless=false).
 * A turn that produces no model progress is a stall: the run fails instead of hanging.
 *
 * Usage (from src/):
 *   FULLCTX=1 node --max-old-space-size=4096 scripts/ht-lily-soak.mjs <npz> [matches=2] [stallMs=180000]
 */
import fs from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "../..");
const npzPath = process.argv[2];
const matches = Math.max(1, Number(process.argv[3] || 2));
const stallMs = Math.max(30_000, Number(process.argv[4] || 180_000));
if (!npzPath) {
  console.error("usage: node scripts/ht-lily-soak.mjs <npz> [matches=2] [stallMs=180000]");
  process.exit(2);
}

const { BPETokenizer } = await import(pathToFileURL(join(repo, "src/web/bpe.mjs")).href);
const { KinderaBrowserEngine } = await import(pathToFileURL(join(repo, "src/web/webgpu-bpe-engine.mjs")).href);
const { loadNpzTensors } = await import(pathToFileURL(join(repo, "src/web/npz.mjs")).href);
const { BrowserGameCoordinator } = await import(pathToFileURL(join(repo, "src/web/browser-arena.mjs")).href);

const tok = new BPETokenizer(JSON.parse(fs.readFileSync(join(repo, "src/web/default-bpe.json"), "utf8")));
const engine = new KinderaBrowserEngine(tok);
engine.autoSleepEnabled = false;
const buf = fs.readFileSync(npzPath);
const { tensors, shapes } = await loadNpzTensors(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
await engine.hotSwapTensors(tensors, shapes, npzPath.split("/").pop(), { isBootstrap: false });
if (process.env.FULLCTX === "1") {
  Object.defineProperty(engine, "paramCount", { get: () => 19_000_000 });
}

const coord = new BrowserGameCoordinator(engine);
coord.setRealtimeMode(false, { emit: false });
coord.sleepLearnEnabled = false;

function withStall(promise, label) {
  let timer;
  const stall = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`soak stall: ${label} produced no result in ${stallMs} ms`)), stallMs);
  });
  return Promise.race([promise, stall]).finally(() => clearTimeout(timer));
}

const t0 = Date.now();
let turns = 0;
let failedCalls = 0;
for (let g = 0; g < matches; g++) {
  coord.startArenaMatch("hair_trigger", false);
  let guard = 0;
  while (!coord.currentMatch?.scenario?.meta?.ht?.done && guard++ < 80) {
    const before = turns;
    const snap = await withStall(coord.stepArenaMatch("", false), `match ${g + 1} step ${guard}`);
    turns += 1;
    const failed = (snap.transcript || []).some((t) => /model call failed/.test(String(t.text || "")));
    if (failed) failedCalls += 1;
    const last = (snap.transcript || []).slice(-3).map((t) => `${t.speaker}:${String(t.text || "").slice(0, 60)}`).join(" | ");
    console.log(`match ${g + 1}/${matches} step ${guard} turn=${coord.currentMatch?.turn} round=${coord.currentMatch?.scenario?.meta?.ht?.round} ${last}`);
    if (turns === before) throw new Error("step returned without advancing");
  }
  const w = coord.currentMatch?.scenario?.meta?.ht;
  console.log(`match ${g + 1} done winner=${w?.winner || "none"} hp W${w?.twin_hp}/E${w?.lily_hp} rounds=${w?.round}`);
}
const rss = Math.round(process.memoryUsage().rss / 1024 / 1024);
console.log(JSON.stringify({
  matches,
  turns,
  failedCalls,
  seconds: Math.round((Date.now() - t0) / 1000),
  rssMb: rss,
  backend: engine.backendLabel,
}, null, 2));
if (failedCalls) process.exit(1);

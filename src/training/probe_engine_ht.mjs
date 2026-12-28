// In-engine Hair Trigger probe: loads an .npz into the SAME KinderaBrowserEngine the game uses (CPU path in
// Node), and plays East with the game's exact call (generateThoughtAndReply on formatHairTriggerPrompt)
// against the hand-written state-aware West. Reports valid-order rate, agreement with the hand-written
// label, board sensitivity (does the order change when the board is shuffled?), and win rate.
// Usage: node probe_engine_ht.mjs <npz> [episodes=6] [rounds=10]
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const repo = process.env.HT_REPO || path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const A = await import(pathToFileURL(path.join(repo, "src/web/browser-arena.mjs")).href);
const { BPETokenizer } = await import(pathToFileURL(path.join(repo, "src/web/bpe.mjs")).href);
const { KinderaBrowserEngine } = await import(pathToFileURL(path.join(repo, "src/web/webgpu-bpe-engine.mjs")).href);
const { loadNpzTensors } = await import(pathToFileURL(path.join(repo, "src/web/npz.mjs")).href);

const npz = process.argv[2];
const episodes = Number(process.argv[3] || 6);
const rounds = Number(process.argv[4] || 10);
const tok = new BPETokenizer(JSON.parse(fs.readFileSync(path.join(repo, "src/web/default-bpe.json"), "utf8")));
const engine = new KinderaBrowserEngine(tok);
const buf = fs.readFileSync(npz);
const { tensors, shapes } = await loadNpzTensors(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
await engine.hotSwapTensors(tensors, shapes, path.basename(npz), { isBootstrap: false });
engine.autoSleepEnabled = false;
// The engine's CPU path caps context at 96 tokens for models >= 20M params (isHeavyCpu), which cuts the ~330-token
// board prompt. FULLCTX=1 makes the probe see the full 512-token context like the WebGPU path does.
if (process.env.FULLCTX === "1") Object.defineProperty(engine, "paramCount", { get: () => 19_000_000 });
const seedOff = Number(process.argv[5] || 0);

const kindOf = (t) => { const p = A.parseHairTriggerOrder(t); return p && p.valid ? p.kind : "invalid"; };
async function eastSays(view, westText) {
  const prompt = A.formatHairTriggerPrompt(view, "east", westText, view.last_west_action);
  const g = await engine.generateThoughtAndReply([{ role: "user", content: prompt }], { maxThoughtTokens: 28, maxNewTokens: 24, temperature: 0.34, fullContext: true });
  return g;
}
let s = 777 >>> 0;
const rng = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
let turns = 0, valid = 0, agree = 0, changed = 0, wins = 0, losses = 0, draws = 0;
const kinds = {}, samples = [];
const t0 = Date.now();
for (let ep = 0; ep < episodes; ep++) {
  const w = A.createHairTriggerWorld(90000 + (ep + seedOff) * 37);
  let westText = "";
  for (let r = 0; r < rounds && !w.done; r++) {
    A.advanceHairTriggerRoundEconomy(w);
    if (w.done) break;
    westText = A.selectStateAwareHairTriggerAction(w, "west");
    A.executeHairTriggerSideAction(w, "west", westText);
    if (w.done) break;
    const g = await eastSays(w, westText);
    const k = kindOf(g.reply);
    const label = kindOf(A.selectStateAwareHairTriggerAction(w, "east"));
    const gs = await eastSays(A.shuffleHairTriggerBoardView(w, rng), westText);
    turns++; if (k !== "invalid") valid++; if (k === label) agree++; if (kindOf(gs.reply) !== k) changed++;
    kinds[k] = (kinds[k] || 0) + 1;
    if (samples.length < 6) samples.push({ thought: g.thought, reply: g.reply, label });
    A.executeHairTriggerSideAction(w, "east", g.reply);
  }
  const d = w.lily_hp - w.twin_hp;
  if (w.winner === "east" || (!w.winner && d > 0)) wins++; else if (w.winner === "west" || (!w.winner && d < 0)) losses++; else draws++;
}
const pct = (x) => Number(((100 * x) / Math.max(1, turns)).toFixed(1));
console.log(JSON.stringify({ fullctx: process.env.FULLCTX === "1", seedOff, npz: path.basename(npz), episodes, turns, validPct: pct(valid), agreeWithHandWrittenPct: pct(agree), changesWhenBoardShuffledPct: pct(changed), wins, losses, draws, kinds, samples, seconds: Math.round((Date.now() - t0) / 1000) }, null, 1));

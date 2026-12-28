// Held-out evaluation of a checkpoint on DIVERSE board states (not the training seeds), in the game's own engine.
// For each sampled East turn: prompt = formatHairTriggerPrompt; the model writes reason + order exactly like the game
// (generateThoughtAndReply, full context). Compared with the hand-written reference label for that board.
// Also reports validity and the order's sensitivity to a shuffled board.
// Usage: node eval_states.mjs <npz> <shard> <nshards> <statesPerShard>
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const repo = process.env.HT_REPO || path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const A = await import(pathToFileURL(path.join(repo, "src/web/browser-arena.mjs")).href);
const { BPETokenizer } = await import(pathToFileURL(path.join(repo, "src/web/bpe.mjs")).href);
const { KinderaBrowserEngine } = await import(pathToFileURL(path.join(repo, "src/web/webgpu-bpe-engine.mjs")).href);
const { loadNpzTensors } = await import(pathToFileURL(path.join(repo, "src/web/npz.mjs")).href);
const [npz, shardS, nS, perS] = [process.argv[2], Number(process.argv[3] || 0), Number(process.argv[4] || 1), Number(process.argv[5] || 10)];

const tok = new BPETokenizer(JSON.parse(fs.readFileSync(path.join(repo, "src/web/default-bpe.json"), "utf8")));
const engine = new KinderaBrowserEngine(tok);
const buf = fs.readFileSync(npz);
const { tensors, shapes } = await loadNpzTensors(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
await engine.hotSwapTensors(tensors, shapes, path.basename(npz), { isBootstrap: false });
engine.autoSleepEnabled = false;

let s = ((shardS + 1) * 2654435761 + 777) >>> 0;
const rng = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
const kindOf = (t) => { const p = A.parseHairTriggerOrder(t); return p && p.valid ? p.kind : "invalid"; };
const RANDOM = ["fire", "cut_water", "pump_water", "abm_defense", "build_tank", "harvest", "craft_ammo", "build_reactor", "build_silo", "build_wind", "salvo"];
// Held-out states: seeds well away from training (1000..) and different mixes.
const states = [];
for (let ep = 0; states.length < perS && ep < 400; ep++) {
  const w = A.createHairTriggerWorld(700000 + (ep * nS + shardS) * 53);
  const mode = rng() < 0.5 ? "smart" : "random";
  for (let r = 0; r < 32 && !w.done; r++) {
    A.advanceHairTriggerRoundEconomy(w);
    if (w.done) break;
    const wt = A.selectStateAwareHairTriggerAction(w, "west");
    A.executeHairTriggerSideAction(w, "west", wt);
    if (w.done) break;
    if (r % 4 === 2 && states.length < perS && rng() < 0.7) {
      states.push({ prompt: A.formatHairTriggerPrompt(w, "east", wt, w.last_west_action), label: kindOf(A.selectStateAwareHairTriggerAction(w, "east")),
        shuffled: A.formatHairTriggerPrompt(A.shuffleHairTriggerBoardView(w, rng), "east", wt, w.last_west_action) });
    }
    const eo = mode === "smart" ? A.selectStateAwareHairTriggerAction(w, "east") : `[ACTION: ${RANDOM[Math.floor(rng() * RANDOM.length)]}]`;
    A.executeHairTriggerSideAction(w, "east", eo);
  }
}
const out = [];
for (const st of states) {
  const g = await engine.generateThoughtAndReply([{ role: "user", content: st.prompt }], { maxThoughtTokens: 28, maxNewTokens: 24, temperature: 0.34, fullContext: true });
  const k = kindOf(g.reply);
  const gs = await engine.generateThoughtAndReply([{ role: "user", content: st.shuffled }], { maxThoughtTokens: 28, maxNewTokens: 24, temperature: 0.34, fullContext: true });
  out.push({ label: st.label, kind: k, shufKind: kindOf(gs.reply), thought: g.thought, reply: g.reply });
}
console.log(JSON.stringify({ shard: shardS, n: out.length, rows: out }));

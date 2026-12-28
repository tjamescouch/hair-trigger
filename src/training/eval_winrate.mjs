// Win-rate evaluation harness: full Hair Trigger matches through the one rulebook (src/web/browser-arena.mjs), played
// the way the game's coordinator plays them (BrowserGameCoordinator: economy tick, first mover, second mover; the
// model's order text goes straight into executeHairTriggerSideAction).
//
// Players:
//   model      KinderaBrowserEngine (CPU path in Node) on an .npz, with the game's call for a Hair Trigger turn:
//              generateThoughtAndReply([{user: formatHairTriggerPrompt(w, side, oppText, oppAction)}],
//              { maxThoughtTokens: 28, maxNewTokens: HT_REPLY_TOKENS, temperature: 0.42 West / 0.34 East, fullContext })
//              ICL recaps off (the game's default). Eyes blank by default (vision is untrained; EVAL_VISION=live gives
//              live mode with no frame ingested, which is NOT the game's eye feed). Sampling is seeded per move.
//   reference  selectStateAwareHairTriggerAction (hand-written reference player; scripted, not a simulation agent).
//   random     uniform over the LEGAL orders the prompt offers (hairTriggerOrderNames), seeded. "Legal" = a dry run
//              on a copy of the world is not refused by the rules (refusals are the action kinds ending in _denied,
//              _no_<x>, _wrong_tree, _redundant, _full, _already_armed). Misses, intercepts and repulsed attacks count
//              as legal: they are outcomes, not refusals.
//   (no noop/hold player: the rules offer no such order; "hold_fire" is only what a negated "do not fire" parses to.)
//
// Pairings: model-ref, model-random, model-model, ref-random, ref-ref. Matches come in blocks of 4 on one map seed:
// player A in West and in East, x West moves first and East moves first. Factions are the game's (West = swarm,
// East = heavy), so swapping seats also swaps factions; results are reported per seat.
// Map seeds: the game draws 10000..89998 at random; here they are drawn from that range with a fixed seed, skipping
// seeds of the form 1000 + 37k (the training-data generator's maps). Recorded in every row.
//
// Usage (from src/):
//   FULLCTX=1 node --max-old-space-size=4096 --expose-gc training/eval_winrate.mjs play <pairing> <matches> <out.jsonl> [npz] [shard=0/1]
//   node training/eval_winrate.mjs summary <out1.jsonl> [out2.jsonl ...] [--md]
// `matches` is rounded up to a multiple of 4. Resumable: finished matches are appended to out.jsonl and skipped on a
// rerun. Shards (i/k) split the match list across processes (each with its own out file; whole 4-match blocks when k <= blocks). Memory guards as in
// vision_ablation.mjs: abort if free memory < EVAL_MIN_FREE_MB (2048) or RSS > EVAL_MAX_RSS_MB (6144).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { execSync } from "node:child_process";
import { pathToFileURL } from "node:url";

const repo = process.env.HT_REPO || path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const arenaPath = path.join(repo, "src/web/browser-arena.mjs");
const A = await import(pathToFileURL(arenaPath).href);

const PAIRINGS = {
  "model-ref": ["model", "reference"],
  "model-random": ["model", "random"],
  "model-model": ["model", "model"],
  "ref-random": ["reference", "random"],
  "ref-ref": ["reference", "reference"],
};
const GEN = Object.freeze({ maxThoughtTokens: 28, maxNewTokens: A.HT_REPLY_TOKENS, temperature: { west: 0.42, east: 0.34 }, fullContext: true });
const REFUSED_RE = /(_denied|_no_[a-z]+|_wrong_tree|_redundant|_full|_already_armed)$/;

// ---------- seeded helpers ----------
const mulberry = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
const hash32 = (s) => { let h = 2166136261; for (const c of String(s)) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };

export function mapSeeds(n, base = 20261228) {
  const r = mulberry(base), out = [];
  while (out.length < n) {
    const s = Math.floor(10000 + r() * 89999);
    if ((s - 1000) % 37 === 0 || out.includes(s)) continue;
    out.push(s);
  }
  return out;
}

/** Match list for a pairing: blocks of 4 on one map (A seat x first mover). */
export function matchList(pairing, n) {
  const blocks = Math.ceil(n / 4), seeds = mapSeeds(blocks), list = [];
  for (let b = 0; b < blocks; b++) {
    for (const aSeat of ["west", "east"]) for (const first of ["west", "east"]) {
      list.push({ id: `${pairing}:${b}:A${aSeat[0]}:F${first[0]}`, block: b, mapSeed: seeds[b], aSeat, first });
    }
  }
  return list;
}

export function wilson(k, n, z = 1.96) {
  if (!n) return [0, 1];
  const p = k / n, d = 1 + (z * z) / n, c = p + (z * z) / (2 * n), h = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n));
  return [Math.max(0, (c - h) / d), Math.min(1, (c + h) / d)];
}

// ---------- players ----------
export function randomLegalOrder(w, side, rng) {
  const names = A.hairTriggerOrderNames(w, side);
  const legal = [];
  for (const k of names) {
    const text = `[ACTION: ${k}]`;
    const res = A.executeHairTriggerSideAction(structuredClone(w), side, text);
    if (!REFUSED_RE.test(res.actionKind) && res.parsed?.valid) legal.push(text);
  }
  const pool = legal.length ? legal : names.map((k) => `[ACTION: ${k}]`);
  return { text: pool[Math.floor(rng() * pool.length)], nLegal: legal.length, nOffered: names.length };
}

async function loadModel(npz) {
  const { BPETokenizer } = await import(pathToFileURL(path.join(repo, "src/web/bpe.mjs")).href);
  const { KinderaBrowserEngine } = await import(pathToFileURL(path.join(repo, "src/web/webgpu-bpe-engine.mjs")).href);
  const { loadNpzTensors } = await import(pathToFileURL(path.join(repo, "src/web/npz.mjs")).href);
  const tok = new BPETokenizer(JSON.parse(fs.readFileSync(path.join(repo, "src/web/default-bpe.json"), "utf8")));
  const engine = new KinderaBrowserEngine(tok);
  const buf = fs.readFileSync(npz);
  const sha = crypto.createHash("sha256").update(buf).digest("hex");
  const { tensors, shapes } = await loadNpzTensors(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
  await engine.hotSwapTensors(tensors, shapes, path.basename(npz), { isBootstrap: false });
  engine.autoSleepEnabled = false;
  // The CPU path cuts the context to 96 tokens for >= 20M params; the game (WebGPU/worker path) sees the full board.
  if (process.env.FULLCTX === "1") Object.defineProperty(engine, "paramCount", { get: () => 19_000_000 });
  const vision = process.env.EVAL_VISION === "live" ? "live" : "blank";
  engine.setVisionMode(vision);
  return { engine, sha, vision, fullctx: process.env.FULLCTX === "1" };
}

async function modelOrder(M, w, side, seed) {
  const opp = side === "west" ? "east" : "west";
  const prompt = A.formatHairTriggerPrompt(w, side, w[`last_${opp}_text`], w[`last_${opp}_action`]);
  const real = Math.random;
  Math.random = mulberry(seed);
  const t0 = Date.now();
  try {
    const g = await M.engine.generateThoughtAndReply([{ role: "user", content: prompt }], {
      maxThoughtTokens: GEN.maxThoughtTokens, maxNewTokens: GEN.maxNewTokens, temperature: GEN.temperature[side], fullContext: GEN.fullContext,
    });
    return { text: String(g.reply || "").trim(), thought: String(g.thought || "").trim(), sec: (Date.now() - t0) / 1000 };
  } finally { Math.random = real; }
}

// ---------- one match ----------
async function playMatch(m, kinds, M) {
  const w = A.createHairTriggerWorld(m.mapSeed, { firstSide: m.first, firstMover: m.first });
  const rng = mulberry(hash32(m.id));
  const kindOf = { [m.aSeat]: kinds[0], [m.aSeat === "west" ? "east" : "west"]: kinds[1] };
  const stats = { west: { moves: 0, invalid: 0, silence: 0, refused: 0, sec: 0, kinds: {} }, east: { moves: 0, invalid: 0, silence: 0, refused: 0, sec: 0, kinds: {} } };
  const log = [];
  let endReason = null;
  const act = async (side) => {
    let text, extra = {};
    const who = kindOf[side];
    if (who === "reference") text = A.selectStateAwareHairTriggerAction(w, side);
    else if (who === "random") { const r = randomLegalOrder(w, side, rng); text = r.text; extra = { nLegal: r.nLegal }; }
    else { const g = await modelOrder(M, w, side, hash32(`${m.id}|${w.round}|${side}`)); text = g.text; extra = { thought: g.thought }; stats[side].sec += g.sec; if (process.env.EVAL_VERBOSE) process.stderr.write(`  r${w.round} ${side} ${g.sec.toFixed(1)}s ${JSON.stringify(g.text).slice(0, 90)}\n`); }
    const res = A.executeHairTriggerSideAction(w, side, text);
    const st = stats[side];
    st.moves += 1;
    if (!res.parsed?.valid) st.invalid += 1;
    if (res.actionKind === "silence") st.silence += 1;
    if (REFUSED_RE.test(res.actionKind)) st.refused += 1;
    st.kinds[res.actionKind] = (st.kinds[res.actionKind] || 0) + 1;
    if (who === "model") log.push({ r: w.round, side, text, ...extra, kind: res.actionKind });
  };
  const order = m.first === "east" ? ["east", "west"] : ["west", "east"];
  for (let r = 0; r < A.HT_MAX_ROUNDS + 1 && !w.done; r++) {
    A.advanceHairTriggerRoundEconomy(w);
    if (w.done) { endReason = "economy_ko"; break; }
    await act(order[0]);
    if (w.done) break;
    await act(order[1]);
  }
  if (!endReason) endReason = w.twin_hp <= 0 || w.lily_hp <= 0 ? "ko" : (w.done ? "round_cap_score" : "unfinished");
  const winner = w.winner || "unfinished";
  const result = winner === "draw" ? "draw" : (winner === m.aSeat ? "A" : (winner === "west" || winner === "east" ? "B" : "unfinished"));
  const score = (s) => w[`${s}_hp`] + w[`${s}_cities`] * 2 + w[`${s}_tanks`] * 4 + w[`${s}_water_pumps`] * 5;
  return {
    winner, result, endReason, rounds: w.round,
    hp: { west: w.twin_hp, east: w.lily_hp }, capScore: { west: score("twin"), east: score("lily") },
    factions: { west: w.twin_faction, east: w.lily_faction }, stats, modelLog: log,
  };
}

function rulesVersion() {
  const sh = (c) => { try { return execSync(c, { cwd: repo, stdio: ["ignore", "pipe", "ignore"] }).toString().trim(); } catch { return null; } };
  return {
    head: sh("git rev-parse HEAD"),
    rulesCommit: sh("git log -1 --format=%H -- src/web/browser-arena.mjs"),
    rulesDirty: Boolean(sh("git status --porcelain -- src/web/browser-arena.mjs")),
    rulesSha256: crypto.createHash("sha256").update(fs.readFileSync(arenaPath)).digest("hex").slice(0, 16),
  };
}

// ---------- summary ----------
export function summarize(rows) {
  const by = {};
  for (const r of rows) (by[r.pairing] ||= []).push(r);
  const out = {};
  for (const [p, rs] of Object.entries(by)) {
    const cnt = (xs) => {
      const W = xs.filter((r) => r.result === "A").length, L = xs.filter((r) => r.result === "B").length, D = xs.filter((r) => r.result === "draw").length, n = xs.length;
      return { n, W, L, D, winRate: n ? W / n : null, winCI: wilson(W, n), lossCI: wilson(L, n) };
    };
    const ms = (side) => (r) => r.players[side] === "model";
    let mMoves = 0, mInv = 0, mSil = 0, mRef = 0, mSec = 0;
    for (const r of rs) for (const s of ["west", "east"]) if (ms(s)(r)) { const st = r.stats[s]; mMoves += st.moves; mInv += st.invalid; mSil += st.silence; mRef += st.refused; mSec += st.sec; }
    out[p] = {
      players: PAIRINGS[p], all: cnt(rs),
      aWest: cnt(rs.filter((r) => r.aSeat === "west")), aEast: cnt(rs.filter((r) => r.aSeat === "east")),
      aFirst: cnt(rs.filter((r) => r.aSeat === r.first)), bFirst: cnt(rs.filter((r) => r.aSeat !== r.first)),
      westWins: rs.filter((r) => r.winner === "west").length, eastWins: rs.filter((r) => r.winner === "east").length,
      firstMoverWins: rs.filter((r) => r.winner === r.first).length,
      meanRounds: rs.reduce((a, r) => a + r.rounds, 0) / rs.length,
      endReasons: rs.reduce((a, r) => ((a[r.endReason] = (a[r.endReason] || 0) + 1), a), {}),
      model: mMoves ? { moves: mMoves, invalid: mInv, invalidRate: mInv / mMoves, invalidCI: wilson(mInv, mMoves), silence: mSil, refused: mRef, refusedRate: mRef / mMoves, secPerMove: mSec / mMoves } : null,
      rules: [...new Set(rs.map((r) => `${r.rules.rulesCommit?.slice(0, 7)}${r.rules.rulesDirty ? "+dirty" : ""}/${r.rules.rulesSha256}`))],
      npz: [...new Set(rs.map((r) => r.npzSha256).filter(Boolean).map((s) => s.slice(0, 12)))],
      vision: [...new Set(rs.map((r) => r.vision).filter(Boolean))],
    };
  }
  return out;
}

function pct(x) { return `${(100 * x).toFixed(1)}%`; }
function ci(c) { return `${pct(c[0])}–${pct(c[1])}`; }
export function markdown(S) {
  const lines = ["| Pairing (A vs B) | N | A W / L / D | A win rate (95% Wilson) | A as West | A as East | A moves first | B moves first | Mean rounds |", "|---|---|---|---|---|---|---|---|---|"];
  const f = (c) => `${c.W}/${c.L}/${c.D} (n=${c.n})`;
  for (const [p, s] of Object.entries(S)) {
    lines.push(`| ${s.players[0]} vs ${s.players[1]} | ${s.all.n} | ${s.all.W} / ${s.all.L} / ${s.all.D} | ${pct(s.all.winRate)} (${ci(s.all.winCI)}) | ${f(s.aWest)} | ${f(s.aEast)} | ${f(s.aFirst)} | ${f(s.bFirst)} | ${s.meanRounds.toFixed(1)} |`);
  }
  return lines.join("\n");
}

// ---------- main ----------
const isMain = import.meta.url === pathToFileURL(process.argv[1] || "").href;
if (isMain) {
  const [cmd, ...args] = process.argv.slice(2);
  if (cmd === "summary") {
    const files = args.filter((a) => !a.startsWith("--"));
    const rows = files.flatMap((f) => fs.readFileSync(f, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)));
    const seen = new Set(), uniq = rows.filter((r) => (seen.has(r.id) ? false : (seen.add(r.id), true)));
    const S = summarize(uniq);
    console.log(args.includes("--md") ? markdown(S) : JSON.stringify(S, null, 1));
  } else if (cmd === "play") {
    const [pairing, nArg, outPath, npzArg, shardArg = "0/1"] = args;
    if (!PAIRINGS[pairing] || !outPath) { console.error(`pairings: ${Object.keys(PAIRINGS).join(", ")}`); process.exit(2); }
    const kinds = PAIRINGS[pairing];
    const [si, sk] = shardArg.split("/").map(Number);
    const MIN_FREE = Number(process.env.EVAL_MIN_FREE_MB || 2048), MAX_RSS = Number(process.env.EVAL_MAX_RSS_MB || 6144);
    const memCheck = (tag) => {
      const free = os.freemem() / 1048576, rss = process.memoryUsage().rss / 1048576;
      process.stderr.write(`[mem ${tag}] free ${free.toFixed(0)} MB, rss ${rss.toFixed(0)} MB\n`);
      if (rss > MAX_RSS) { process.stderr.write(`ABORT: rss ${rss.toFixed(0)} MB > ${MAX_RSS}\n`); process.exit(3); }
      if (free < MIN_FREE) { process.stderr.write(`ABORT: free memory ${free.toFixed(0)} MB < ${MIN_FREE}\n`); process.exit(3); }
    };
    memCheck("start");
    const needsModel = kinds.includes("model");
    const npz = npzArg || process.env.EVAL_NPZ;
    if (needsModel && !npz) { console.error("model pairing needs an .npz path"); process.exit(2); }
    if (needsModel && process.env.FULLCTX !== "1") process.stderr.write("WARNING: FULLCTX!=1: the CPU path cuts the board prompt to 96 tokens; the game does not.\n");
    const M = needsModel ? await loadModel(npz) : null;
    const rules = rulesVersion();
    const done = new Set(fs.existsSync(outPath) ? fs.readFileSync(outPath, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).id) : []);
    // Shard by whole blocks when there are enough (a stopped shard then still has balanced seats and first movers).
    const all = matchList(pairing, Number(nArg || 20)), nBlocks = all.length / 4;
    const list = all.filter((m, i) => (sk <= nBlocks ? m.block % sk : i % sk) === si);
    const t0 = Date.now();
    for (const m of list) {
      if (done.has(m.id)) continue;
      memCheck(m.id);
      const tm = Date.now();
      const res = await playMatch(m, kinds, M);
      const row = {
        ...m, pairing, players: { [m.aSeat]: kinds[0], [m.aSeat === "west" ? "east" : "west"]: kinds[1] }, ...res,
        rules, npz: M ? path.basename(npz) : null, npzSha256: M?.sha ?? null, vision: M?.vision ?? null, fullctx: M?.fullctx ?? null,
        gen: M ? GEN : null, icl: false, wallSec: (Date.now() - tm) / 1000, node: process.version, at: new Date().toISOString(),
      };
      fs.appendFileSync(outPath, JSON.stringify(row) + "\n");
      if (M) M.engine.kvCachedIds = [];
      if (typeof globalThis.gc === "function") globalThis.gc();
      process.stderr.write(`${m.id} -> ${res.result} (${res.winner}, ${res.endReason}, ${res.rounds} rounds) ${row.wallSec.toFixed(0)}s, total ${((Date.now() - t0) / 1000).toFixed(0)}s\n`);
    }
  } else {
    console.error("usage: eval_winrate.mjs play <pairing> <matches> <out.jsonl> [npz] [shard i/k] | summary <files...> [--md]");
    process.exit(2);
  }
}

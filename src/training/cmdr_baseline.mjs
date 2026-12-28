#!/usr/bin/env node
// Human-commander baseline (HT_CMDR): reference player vs reference player, where one side ALSO has a commander avatar
// moved by a SCRIPTED walker (not a person, not a model). Walker modes:
//   bunker - never leaves its base (control);
//   scout  - walks its full budget every round toward the nearest enemy structure (base or pump), stopping 100 m short;
//   wander - walks toward a random point on its own half (seeded).
// Reports, per mode: matches, wins of the walker's side, decapitations by cause, mean rounds, and how often the other
// side's prompt carried the leader line. Moves alternate (even game = West first). Usage:
//   node src/training/cmdr_baseline.mjs [games=40] [seed=1]
import { pathToFileURL } from "node:url";
import path from "node:path";
const repo = path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const A = await import(pathToFileURL(path.join(repo, "src/web/browser-arena.mjs")).href);
const games = Number(process.argv[2] || 40);
let s = (Number(process.argv[3] || 1) * 2654435761) >>> 0;
const rng = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);

function walk(w, side, target, stop) {
  for (let i = 0; i < 60; i++) {
    const c = w[`${side}_cmdr`];
    if (!c || !c.alive || w.done) return;
    const dx = target.x - c.x, dz = target.z - c.z;
    if (Math.hypot(dx, dz) < stop) return;
    const a0 = Math.atan2(dz, dx);
    let moved = false;
    for (const da of [0, 30, -30, 60, -60, 90, -90, 120, -120]) {
      const a = a0 + (da * Math.PI) / 180;
      const r = A.hairTriggerWalkCommander(w, side, Math.cos(a), Math.sin(a), 0.5);
      if (r.moved > 0) { moved = true; break; }
      if (!r.ok || r.left <= 0) return;
    }
    if (!moved) return;
  }
}

const out = {};
for (const mode of ["bunker", "scout", "wander"]) {
  const R = { games: 0, walkerWins: 0, otherWins: 0, draws: 0, decap: {}, rounds: 0, leaderPrompts: 0, prompts: 0, snipes: 0 };
  for (let g = 0; g < games; g++) {
    const firstSide = g % 2 === 0 ? "west" : "east";
    const w = A.createHairTriggerWorld(5000 + g * 41, { firstSide });
    const side = g % 4 < 2 ? "east" : "west"; // walker side alternates too
    const other = side === "west" ? "east" : "west";
    A.hairTriggerEnableCommander(w, side);
    const e = side === "west" ? "lily" : "twin";
    const enemyPts = [{ x: w[`${e}_x`], z: w[`${e}_z`] }, { x: side === "west" ? 455 : -455, z: side === "west" ? 135 : -135 }];
    const c0 = w[`${side}_cmdr`];
    enemyPts.sort((p, q) => Math.hypot(p.x - c0.x, p.z - c0.z) - Math.hypot(q.x - c0.x, q.z - c0.z));
    const target = mode === "scout" ? enemyPts[0] : { x: (side === "west" ? -1 : 1) * (100 + rng() * 500), z: (rng() * 2 - 1) * 380 };
    for (let r = 0; r < A.HT_MAX_ROUNDS && !w.done; r++) {
      A.advanceHairTriggerRoundEconomy(w);
      A.advanceHairTriggerCommanders(w);
      if (w.done) break;
      if (mode !== "bunker") walk(w, side, target, 100);
      for (const sd of firstSide === "west" ? ["west", "east"] : ["east", "west"]) {
        if (w.done) break;
        if (sd === other) {
          R.prompts++;
          if (/ leader@/.test(A.formatHairTriggerPrompt(w, sd))) R.leaderPrompts++;
        }
        const order = A.selectStateAwareHairTriggerAction(w, sd);
        if (sd === other && /\[ACTION: snipe\]/.test(order)) R.snipes++;
        A.executeHairTriggerSideAction(w, sd, order);
      }
    }
    R.games++;
    R.rounds += w.round;
    if (w.winner === side) R.walkerWins++; else if (w.winner === other) R.otherWins++; else R.draws++;
    if (w.end_reason === "decapitated") for (const d of w.decapitations || []) R.decap[d.cause] = (R.decap[d.cause] || 0) + 1;
  }
  R.meanRounds = Number((R.rounds / R.games).toFixed(1));
  delete R.rounds;
  out[mode] = R;
}
console.log(JSON.stringify({ games, scripted: "both sides = hand-written reference player; the avatar is moved by a scripted walker", ...out }, null, 1));

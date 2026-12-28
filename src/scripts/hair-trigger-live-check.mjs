#!/usr/bin/env node
// Plays N full games through the LIVE BrowserGameCoordinator turn machine (headless, no LLM): both sides use the
// faction-aware reference players. The move order alternates per game (HT_FIRST_MOVER), so the win rate should match the
// policy probe's. Usage: node scripts/hair-trigger-live-check.mjs [games=20] [west=swarm] [east=heavy]
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { BPETokenizer } from "../web/bpe.mjs";
import { KinderaBrowserEngine } from "../web/webgpu-bpe-engine.mjs";
import { BrowserGameCoordinator, selectStateAwareHairTriggerAction } from "../web/browser-arena.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const [games, west, east] = [Number(process.argv[2] || 20), process.argv[3] || "swarm", process.argv[4] || "heavy"];
const tok = new BPETokenizer(JSON.parse(readFileSync(join(here, "..", "web", "default-bpe.json"), "utf-8")));
const coord = new BrowserGameCoordinator(new KinderaBrowserEngine(tok));
coord.htWorldOpts = { west, east };
coord.htEastPolicy = (w) => selectStateAwareHairTriggerAction(w, "east");
const tally = { west: { first: 0, firstWins: 0 }, east: { first: 0, firstWins: 0 } };
let eastWins = 0, westWins = 0, draws = 0, ko = 0;
coord.startArenaMatch("hair_trigger", false);
for (let g = 0; g < games; g++) {
  const w = coord._htWorld;
  let guard = 0;
  while (!w.done && guard++ < 200) await coord.stepArenaMatch("", true);
  if (w.winner === "east") eastWins++; else if (w.winner === "west") westWins++; else draws++;
  if (w.lily_hp <= 0 || w.twin_hp <= 0) ko++;
  tally[w.first_side].first++;
  if (w.winner === w.first_side) tally[w.first_side].firstWins++;
  coord.startArenaMatch("hair_trigger", false);
}
const pct = (n) => `${((100 * n) / games).toFixed(1)}%`;
console.log(`live coordinator, ${games} games, West=${west} East=${east}: East wins ${pct(eastWins)}, West wins ${pct(westWins)}, draws ${pct(draws)}, KO games ${ko}; West moved first in ${tally.west.first} games, East in ${tally.east.first}`);

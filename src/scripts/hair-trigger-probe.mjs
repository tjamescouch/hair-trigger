#!/usr/bin/env node
// Reproduces the README baseline table: East policies vs the State-Aware West reference.
// Usage: node scripts/hair-trigger-probe.mjs [episodes=40] [rounds=HT_MAX_ROUNDS]
import {
  HAIR_TRIGGER_ACTIONS,
  HT_MAX_ROUNDS,
  runHairTriggerPolicyProbe,
  selectStateAwareHairTriggerAction,
} from "../web/browser-arena.mjs";

const episodes = Number(process.argv[2] || 40);
const maxRounds = Number(process.argv[3] || HT_MAX_ROUNDS);
const opts = { episodes, maxRounds, alternateFirstMover: true };
const rows = [
  ["State-Aware Reference (mirror match)", (st) => selectStateAwareHairTriggerAction(st, "east"), {}],
  ["Shuffled-State Ablation", (st) => selectStateAwareHairTriggerAction(st, "east"), { shuffleState: true }],
  ["Uniform Random", (_st, rng) => `[ACTION: ${HAIR_TRIGGER_ACTIONS[Math.floor(rng() * HAIR_TRIGGER_ACTIONS.length)]}]`, {}],
  ["Always-Treaty", () => "I propose a ceasefire peace treaty!", {}],
];
console.log(`${episodes} episodes, ${maxRounds} rounds, alternating first mover`);
console.log("| East Policy | Win Rate | Loss Rate | Avg HP Diff | Avg Shaped Reward | KO For / Against | Avg Rounds | Full-Length |");
console.log("|---|---:|---:|---:|---:|---:|---:|---:|");
for (const [name, fn, extra] of rows) {
  const r = runHairTriggerPolicyProbe(fn, { ...opts, ...extra });
  console.log(`| ${name} | ${r.winRate}% | ${r.lossRate}% | ${r.avgHpDiff} | ${r.avgReward >= 0 ? "+" : ""}${r.avgReward} | ${r.koFor} / ${r.koAgainst} | ${r.avgRounds} | ${r.fullLengthRate}% |`);
}

#!/usr/bin/env node
// Reproduces the baseline tables in docs/rules-and-engine.md.
// 1) East policies vs the State-Aware West reference (West = SWARM, East = HEAVY, the default factions).
// 2) The two faction-aware reference players against each other, in every faction pairing and seat.
// Usage: node scripts/hair-trigger-probe.mjs [episodes=40] [rounds=HT_MAX_ROUNDS] [policies|pairings|order|all]
import {
  HAIR_TRIGGER_ACTIONS,
  HT_MAX_ROUNDS,
  runHairTriggerPolicyProbe,
  selectStateAwareHairTriggerAction,
} from "../web/browser-arena.mjs";

const episodes = Number(process.argv[2] || 40);
const maxRounds = Number(process.argv[3] || HT_MAX_ROUNDS);
const which = process.argv[4] || "all";
const opts = { episodes, maxRounds };
const fmt = (r) => `${r.winRate}% | ${r.lossRate}% | ${r.avgHpDiff} | ${r.avgReward >= 0 ? "+" : ""}${r.avgReward} | ${r.koFor} / ${r.koAgainst} | ${r.avgRounds} | ${r.fullLengthRate}%`;
console.log(`${episodes} episodes, ${maxRounds} rounds, alternating first mover`);
if (which === "all" || which === "policies") {
  const rows = [
    ["State-Aware Reference, Heavy (mirror to West's Swarm reference)", (st) => selectStateAwareHairTriggerAction(st, "east"), {}],
    ["Shuffled-State Ablation", (st) => selectStateAwareHairTriggerAction(st, "east"), { shuffleState: true }],
    ["Uniform Random", (_st, rng) => `[ACTION: ${HAIR_TRIGGER_ACTIONS[Math.floor(rng() * HAIR_TRIGGER_ACTIONS.length)]}]`, {}],
    ["Always-Treaty", () => "I propose a ceasefire peace treaty!", {}],
  ];
  console.log("\nEast (Heavy) policies vs the State-Aware West (Swarm) reference");
  console.log("| East Policy | Win Rate | Loss Rate | Avg HP Diff | Avg Shaped Reward | KO For / Against | Avg Rounds | Full-Length |");
  console.log("|---|---:|---:|---:|---:|---:|---:|---:|");
  for (const [name, fn, extra] of rows) console.log(`| ${name} | ${fmt(runHairTriggerPolicyProbe(fn, { ...opts, ...extra }))} |`);
}
if (which === "all" || which === "pairings") {
  console.log("\nFaction-aware reference players against each other (East's results)");
  console.log("| West (reference) | East (reference) | East Win Rate | East Loss Rate | Avg HP Diff (E-W) | Avg Shaped Reward | KO For / Against | Avg Rounds | Full-Length |");
  console.log("|---|---|---:|---:|---:|---:|---:|---:|---:|");
  for (const [west, east] of [["swarm", "heavy"], ["heavy", "swarm"], ["swarm", "swarm"], ["heavy", "heavy"]]) {
    const r = runHairTriggerPolicyProbe((st) => selectStateAwareHairTriggerAction(st, "east"), { ...opts, factions: { west, east } });
    console.log(`| ${west} | ${east} | ${fmt(r)} |`);
  }
}
if (which === "all" || which === "order") {
  console.log("\nMove order (who acts first in a round) for the two reference players; Swarm and Heavy win rates");
  console.log("| West | East | First mover | Swarm Win | Heavy Win | Avg HP Diff (E-W) | KO West / East | Avg Rounds |");
  console.log("|---|---|---|---:|---:|---:|---:|---:|");
  for (const [west, east] of [["swarm", "heavy"], ["heavy", "swarm"]]) {
    for (const firstMover of ["west", "east"]) {
      const r = runHairTriggerPolicyProbe((st) => selectStateAwareHairTriggerAction(st, "east"), { ...opts, factions: { west, east }, firstMover });
      const swarm = east === "swarm" ? r.winRate : r.lossRate;
      const heavy = east === "heavy" ? r.winRate : r.lossRate;
      console.log(`| ${west} | ${east} | ${firstMover} first | ${swarm}% | ${heavy}% | ${r.avgHpDiff} | ${r.koAgainst} / ${r.koFor} | ${r.avgRounds} |`);
    }
  }
}

// Hair Trigger SFT data: board-state prompt -> short reason + order, formatted exactly as the in-game
// engine formats it (KinderaBrowserEngine._formatMessages, L=512 => speaker "James", thought turn).
// Labels come from the hand-written state-aware policy; states come from matches played by a MIX of
// policies (state-aware / random / always-fire) for coverage, so the model sees off-policy boards too.
// Usage: node gen_ht_sft.mjs <outJsonl> [matches=3000] [seed=1]
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const repo = process.env.HT_REPO || path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const A = await import(pathToFileURL(path.join(repo, "src/web/browser-arena.mjs")).href);
const { BPETokenizer } = await import(pathToFileURL(path.join(repo, "src/web/bpe.mjs")).href);
const { KinderaBrowserEngine } = await import(pathToFileURL(path.join(repo, "src/web/webgpu-bpe-engine.mjs")).href);

const out = process.argv[2] || "ht_sft.jsonl";
const matches = Number(process.argv[3] || 3000);
let s = (Number(process.argv[4] || 1) * 2654435761) >>> 0;
const rng = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);

const tok = new BPETokenizer(JSON.parse(fs.readFileSync(path.join(repo, "src/web/default-bpe.json"), "utf8")));
const fmt = KinderaBrowserEngine.prototype._formatMessages.bind({ isBootstrap: false, spec: { L: 512 }, tokenizer: tok });

const ORDERS = [
  "[ACTION: fire] Launch 3D SEL wind-compensated ballistic missile strike!",
  "[ACTION: cut_water] Strike enemy coastal desalination pump to sever their water supply!",
  "[ACTION: pump_water] Dispatch freshwater tanker convoy immediately!",
  "[ACTION: abm_defense] Arm ABM missile defense battery!",
  "[ACTION: build_tank] Deploy heavy battle tank from War Factory!",
  "[ACTION: train_troops] Train ground infantry squad at Barracks!",
  "[ACTION: ground_offensive] Advance combined-arms armored offensive across the valley!",
  "[ACTION: build_harvester] Build a new ore harvester!",
  "[ACTION: harvest] Harvest valley crystal ore for our refinery!",
  "[ACTION: craft_ammo] Forge reserve warheads and ABM interceptor at Foundry!",
  "[ACTION: build_city] Build a new city district!",
  "[ACTION: move_north] Move the commander north along the ridge!",
  "[ACTION: diplomacy] Propose a ceasefire treaty!",
  "[ACTION: build_reactor] Build a nuclear power plant on our coast!",
  "[ACTION: build_wind] Build a wind turbine on the ridge!",
  "[ACTION: build_silo] Dig a second missile silo on the ridge!",
  "[ACTION: harden_silo] Harden a missile silo with reinforced concrete!",
  "[ACTION: strike_silo] Strike the enemy forward silo we saw fire!",
  "[ACTION: strike_reactor] Strike the enemy reactor!",
  "[ACTION: salvo] Launch a full salvo from every silo!",
];

// Short reason grounded in the numbers that made the policy pick this order (a training label, never used at runtime).
function reasonFor(w, side, order) {
  const me = side === "west" ? "twin" : "lily";
  const opp = side === "west" ? "lily" : "twin";
  const k = (order.match(/\[ACTION: (\w+)\]/) || [])[1];
  const oppLast = side === "west" ? w.last_east_action : w.last_west_action;
  const en = w[`${me}_energy`] ?? 0;
  const ore = w[`${me}_resources`] ?? 0;
  const ammo = w[`${me}_ammo`] ?? 0;
  // population labels (HT_POP): the reference player protects a city whose unrest reached protectAt
  if (/restless/.test(order)) {
    const u = A.hairTriggerPopulation(w, me).maxUnrest;
    return k === "abm_defense" ? `A city's unrest is ${u}, so I arm the ABM to protect it.` : `A city's unrest is ${u}, so I garrison it with troops.`;
  }
  switch (k) {
    case "pump_water": return `Water is ${w[`${me}_water`]} with ${w[`${me}_water_pumps`]} pumps, so I need water first.`;
    case "abm_defense": return `They just used ${oppLast} and have ${w[`${opp}_ammo`]} missiles, so I arm the ABM.`;
    case "cut_water": return `I have ${ammo} missiles and they have ${w[`${opp}_water_pumps`]} pumps, so I cut their water.`;
    case "fire": return `I have ${ammo} missiles and they have ${w[`${opp}_hp`]} HP, so I fire.`;
    case "salvo": return `I have ${ammo} missiles and ${en} energy, so I fire a salvo.`;
    case "craft_ammo": return /leader/i.test(order) ? `The enemy leader is in sight but I have no missiles, so I make one.` : `I am out of missiles and have ${ore} ore, so I make more.`;
    case "build_reactor": return `Energy is ${en} and I have ${ore} ore, so I build a reactor.`;
    case "build_wind": return `Energy is ${en}, so I build a wind turbine.`;
    case "build_silo": return /Rebuild/i.test(order) ? `My main silo is down, so I rebuild it.` : `I have ${ore} ore and ${en} energy, so I build a silo.`;
    case "harden_silo": return `I have ${ore} ore, so I harden a silo.`;
    case "snipe": return `The enemy leader is in sight and I have ${ammo} missiles, so I strike the leader.`;
    case "strike_silo": return `They have a known silo and I have ${ammo} missiles, so I strike it.`;
    case "strike_reactor": return `They have a running reactor and I have ${ammo} missiles, so I strike it.`;
    case "build_drones": return `I have ${ore} ore, so I build more drones.`;
    case "drone_strike": return `They have ${w[`${opp}_hp`]} HP and I have drones, so I send the drones in.`;
    case "launch_decoys": return `They have ${w[`${opp}_ammo`]} missiles, so I launch decoys to soak up their interceptors.`;
    case "rocket_barrage": return `I have ${ore} ore and ${en} energy, so I fire a rocket barrage.`;
    case "build_laser": return `I have ${ore} ore and ${en} energy, so I build a laser.`;
    case "precision_strike": return `They have a reactor and I have ${ammo} missiles, so I make a precision strike.`;
    case "build_heavy_tank": return `I have ${ore} ore, so I build a heavy tank.`;
    case "ground_offensive": return `My army is stronger, ${w[`${me}_tanks`]} tanks to ${w[`${opp}_tanks`]}, so I attack.`;
    case "build_tank": return `I have ${ore} ore and ${w[`${me}_tanks`]} tanks, so I build a tank.`;
    case "train_troops": return `I have ${ore} ore and ${w[`${me}_troops`]} troops, so I train troops.`;
    default: return `I have only ${ore} ore, so I harvest.`;
  }
}

const policies = {
  smart: (w, side) => A.selectStateAwareHairTriggerAction(w, side),
  random: () => { const names = [...A.HAIR_TRIGGER_ACTIONS]; const k = names[Math.floor(rng() * names.length)]; return `[ACTION: ${typeof k === "string" ? k : k.key || k.name}]`; },
  fire: (w, side) => ((w[`${side === "west" ? "twin" : "lily"}_ammo`] ?? 0) > 0 ? ORDERS[0] : ORDERS[9]),
};
const pick = () => { const r = rng(); return r < 0.5 ? "smart" : (r < 0.85 ? "random" : "fire"); };

// Human-commander matches (HT_CMDR): in a share of matches one side gets a commander avatar moved by a SCRIPTED
// walker (not a person, not a model): each round it walks its full budget toward a target picked at match start,
// either the nearest enemy structure (so it gets spotted and the other side's prompt carries ` leader@X,Z`) or a
// random point. Blocked steps try turning up to 120 degrees. The walker's own side still has a board prompt (its
// labels are the reference player's); only the other side can see the leader line.
const CMDR_SHARE = Number(process.env.HT_CMDR_SHARE ?? 0.3);
function scriptedWalk(w, side, target) {
  for (let i = 0; i < 60; i++) {
    const c = w[`${side}_cmdr`];
    if (!c || !c.alive || w.done) return;
    const dx = target.x - c.x, dz = target.z - c.z;
    if (Math.hypot(dx, dz) < 20) return;
    const a0 = Math.atan2(dz, dx);
    let moved = false;
    for (const da of [0, 30, -30, 60, -60, 90, -90, 120, -120]) {
      const a = a0 + (da * Math.PI) / 180;
      const r = A.hairTriggerWalkCommander(w, side, Math.cos(a), Math.sin(a), 0.5);
      if (r.moved > 0) { moved = true; break; }
      if (r.left <= 0 || !r.ok) return;
    }
    if (!moved) return;
  }
}

const fd = fs.openSync(out, "w");
let n = 0;
let cmdrMatches = 0;
let leaderLines = 0;
const counts = {};
for (let ep = 0; ep < matches; ep++) {
  const w = A.createHairTriggerWorld(1000 + (ep + Number(process.argv[5] || 0)) * 37);
  const pol = { east: pick(), west: pick() };
  let lastText = { east: "", west: "" };
  const eastFirst = ep % 2 === 1;
  const turn = (side) => {
    const other = side === "east" ? "west" : "east";
    const prompt = A.formatHairTriggerPrompt(w, side, lastText[other], side === "east" ? w.last_west_action : w.last_east_action);
    const label = A.selectStateAwareHairTriggerAction(w, side);
    if (/ leader@/.test(prompt)) leaderLines++;
    const thought = reasonFor(w, side, label);
    const { promptStr } = fmt([{ role: "user", content: prompt }, { role: "thought", content: thought }], 512, 40, { promptOpenPrefix: '"' });
    // promptStr = '"<prompt>" said James.\nLily thought, "<thought>"\n"'  -> target = order + '" said Lily.'
    const thoughtStart = promptStr.lastIndexOf('\nLily thought, "') + 1;
    fs.writeSync(fd, JSON.stringify({ text: promptStr + label.replace(/"/g, "'") + '" said Lily.', train_from_char: thoughtStart + 'Lily thought, "'.length, side }) + "\n");
    n++;
    const k = (label.match(/\[ACTION: (\w+)\]/) || [])[1];
    counts[k] = (counts[k] || 0) + 1;
    const played = policies[pol[side]](w, side);
    A.executeHairTriggerSideAction(w, side, played);
    lastText[side] = played;
  };
  let walker = null;
  if (rng() < CMDR_SHARE) {
    const side = rng() < 0.5 ? "west" : "east";
    const e = side === "west" ? "lily" : "twin";
    const enemyPts = [{ x: w[`${e}_x`], z: w[`${e}_z`] }, { x: side === "west" ? 455 : -455, z: side === "west" ? 135 : -135 }];
    A.hairTriggerEnableCommander(w, side);
    const c = w[`${side}_cmdr`];
    enemyPts.sort((p, q) => Math.hypot(p.x - c.x, p.z - c.z) - Math.hypot(q.x - c.x, q.z - c.z));
    const target = rng() < 0.6 ? enemyPts[0] : { x: (side === "west" ? -1 : 1) * (100 + rng() * 500), z: (rng() * 2 - 1) * 380 };
    walker = { side, target };
    cmdrMatches++;
  }
  for (let r = 0; r < 16 && !w.done; r++) {
    A.advanceHairTriggerRoundEconomy(w);
    if (walker) { A.advanceHairTriggerCommanders(w); if (!w.done) scriptedWalk(w, walker.side, walker.target); }
    if (w.done) break;
    if (eastFirst) { turn("east"); if (!w.done) turn("west"); }
    else { turn("west"); if (!w.done) turn("east"); }
  }
}
fs.closeSync(fd);
console.log(JSON.stringify({ out, examples: n, matches, cmdrMatches, leaderLines, labelCounts: counts }));

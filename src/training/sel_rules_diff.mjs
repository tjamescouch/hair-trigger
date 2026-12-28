#!/usr/bin/env node
/**
 * Differential test: the JavaScript rulebook (src/web/browser-arena.mjs, the reference) against the SEL port
 * (src/sel/hair_trigger_rules.sel, compiled and run by sel2metal). See src/sel/SEL_PORT_PLAN.md.
 *
 * WHAT IS COVERED (stages 0-2): the round economy tick and the basic orders (see ORDERS below). Each game starts from
 * a seeded world whose fields are RANDOMISED (water, pumps, reactors, turbines, silos under construction, lasers,
 * ore, ammo, troops, tanks, drones, position, diplomacy, last actions, first mover, ...). Every round is
 *   economy tick -> first mover's order -> second mover's order
 * with orders drawn uniformly at random from ORDERS, played as text through `executeHairTriggerSideAction` in JS
 * (the parser is checked to return the intended kind) and as codes in SEL. The whole state, the outcome kind and the
 * points are compared after every one of the 3 x rounds steps. No randomness is used by these rules, so there is no
 * noise tensor yet. Neither side stops at `done` (stopping is stage 7): both keep applying the same rules.
 *
 *   node src/training/sel_rules_diff.mjs [--games 1000] [--rounds 32] [--seed 1] [--backend cpu] [--economy-only]
 *                                        [--sel2metal PATH] [--keep]
 *
 * Exit code 0 = no differences, 1 = differences, 2 = sel2metal not found / failed.
 */
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { inflateRawSync } from "node:zlib";
import {
  createHairTriggerWorld, advanceHairTriggerRoundEconomy, executeHairTriggerSideAction, parseHairTriggerOrder,
  hairTriggerTurbineWindSpeed, HT_POWER, HT_DAMAGE, HT_FACTION, HT_SILO, HT_PLACE, HT_MAX_ROUNDS,
} from "../web/browser-arena.mjs";
import { sel_terrain_seeded_js } from "../../files/avatar/sel_ballistics_webgl.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const SEL_DIR = join(HERE, "..", "sel");
const SIDES = ["twin", "lily"]; // side 0 = West, side 1 = East
const SIDE_KEYS = ["west", "east"];
const REACTOR_CODE = { building: 1, online: 2, scrammed: 3 };
const SILO_CODE = { building: 1, online: 2, destroyed: 3 };
const WINNER_CODE = { west: 1, east: 2, draw: 3 };
const DIPL_CODE = { hot_war: 0, west_truce_offered: 1, east_truce_offered: 2, ceasefire_active: 3 };

/** Order codes (A_*). Code 0 is unused. Only these orders are ported; their text is what the JS side is given. */
export const ORDERS = [
  ["silence", ""], ["reject_diplomacy", "[ACTION: reject_diplomacy]"], ["hold_fire", "do not fire"],
  ["invalid_order", "xyzzy"], ["harvest"], ["pump_water"], ["craft_ammo"], ["build_harvester"], ["build_tank"],
  ["train_troops"], ["build_city"], ["abm_defense"], ["ground_offensive"], ["diplomacy"], ["move_north"], ["move_south"],
].map(([kind, text], i) => ({ kind, code: i + 1, text: text ?? `[ACTION: ${kind}]` }));

/**
 * Outcome codes (O_*): every `actionKind` that executeHairTriggerSideAction can return, ported or not, so the codes
 * stay fixed as stages land. 0 = "init" (no action yet). A kind missing here makes the harness throw.
 */
export const OUTCOMES = [
  "init", "silence", "reject_diplomacy", "hold_fire", "invalid_order",
  "harvest", "pump_water", "pump_water_redundant", "pump_water_no_ore", "craft_ammo", "craft_ammo_full", "craft_ammo_no_ore",
  "build_harvester", "build_harvester_denied", "build_tank", "build_tank_denied", "train_troops", "train_troops_denied",
  "build_city", "build_city_denied", "abm_defense", "abm_no_ammo", "abm_already_armed", "abm_no_energy",
  "ground_offensive", "ground_offensive_repulsed", "diplomacy", "diplomacy_unreciprocated", "appeasement_under_fire", "move",
  // stage 3 and later (codes reserved)
  "fire", "fire_miss", "fire_no_ammo", "fire_no_energy", "fire_no_silo", "fire_abm_intercepted", "fire_laser_intercepted",
  "cut_water", "cut_water_miss", "cut_water_no_ammo", "cut_water_no_energy", "cut_water_no_silo", "cut_water_redundant",
  "cut_water_laser_intercepted", "strike_reactor", "strike_reactor_miss", "strike_reactor_no_ammo", "strike_reactor_no_energy",
  "strike_reactor_no_silo", "strike_reactor_no_target", "strike_reactor_laser_intercepted", "reactor_meltdown",
  "strike_silo", "strike_silo_miss", "strike_silo_no_ammo", "strike_silo_no_energy", "strike_silo_no_silo",
  "strike_silo_no_target", "strike_silo_laser_intercepted", "build_silo", "build_silo_denied", "harden_silo",
  "harden_silo_denied", "build_reactor", "build_reactor_denied", "build_wind", "build_wind_denied",
  "build_drones", "build_drones_denied", "drone_strike", "drone_strike_no_drones", "drone_strike_wiped",
  "launch_decoys", "launch_decoys_denied", "build_heavy_tank", "build_heavy_tank_denied", "build_laser", "build_laser_denied",
  ...["salvo", "rocket_barrage", "precision_strike"].flatMap((k) => [k, `${k}_no_ammo`, `${k}_no_ore`, `${k}_no_energy`, `${k}_no_silo`]),
  ...["build_drones", "drone_strike", "launch_decoys", "rocket_barrage", "build_heavy_tank", "build_laser", "precision_strike"].map((k) => `${k}_wrong_tree`),
];
const OUTCOME_CODE = Object.fromEntries(OUTCOMES.map((k, i) => [k, i]));
/** `diplomacy` treats the opponent's last action as an attack when it is one of these (the list in the JS). */
const ATTACK_KINDS = ["fire", "cut_water", "ground_offensive", "fire_abm_intercepted", "strike_reactor", "reactor_meltdown", "strike_silo", "salvo"];

/** Per-side state, packed as PS[b, side, j] in this order. `float` fields are compared exactly too, but reported apart. */
export const SIDE_FIELDS = [
  "h2o", "energy", "hp", "troops", "ore", "irr", "r0s", "r0e", "r1s", "r1e",
  "ss0", "ss1", "ss2", "ss3", "se0", "se1", "se2", "se3", "lch", "einc", "rout",
  "pumps", "cities", "harv", "ammo", "abm", "armed", "tanks", "drones", "z", "y", "stat", "last",
];
/** Per-game state, packed as GS[b, j]. `outcome` and `reward` are the acting side's actionKind and rawDelta. */
export const GAME_FIELDS = ["rnd", "done", "winner", "defcon", "dipl", "outcome", "reward"];
const NP = SIDE_FIELDS.length;
const NG = GAME_FIELDS.length;
/** Per-game inputs that the rules read but do not change. */
const STATIC_FIELDS = [
  { name: "lasers", shape: [2] }, { name: "laser_upkeep", shape: [2] }, { name: "laser_shots", shape: [2] },
  { name: "f_craftOre", shape: [2] }, { name: "f_craftGain", shape: [2] }, { name: "f_magazine", shape: [2] }, { name: "f_tankOre", shape: [2] },
  { name: "base_x", shape: [2] },
  { name: "stand", shape: [2, 3] }, { name: "site_x", shape: [2, 3] }, { name: "site_y", shape: [2, 3] }, { name: "site_z", shape: [2, 3] },
  { name: "wind_w0", shape: [] }, { name: "wind_wz0", shape: [] }, { name: "wind_swirl", shape: [] },
  { name: "tseed", shape: [] }, { name: "tc0", shape: [] }, { name: "tc1", shape: [] }, { name: "tc2", shape: [] },
];
/** Float tolerance for the hub wind speed (JS Math.sin/hypot vs Accelerate; both float64). */
export const WIND_TOL = 1e-9;

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A seeded world with every field the ported rules read set at random (see the file header). */
export function randomWorld(rng) {
  const rInt = (lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
  const pick = (xs) => xs[Math.floor(rng() * xs.length)];
  const faction = () => (rng() < 0.5 ? "swarm" : "heavy");
  const w = createHairTriggerWorld(rInt(10000, 99998), { west: faction(), east: faction(), firstSide: rng() < 0.5 ? "west" : "east" });
  w.defcon = rInt(1, 5);
  w.diplomatic_state = pick(Object.keys(DIPL_CODE));
  w.last_west_action = pick(["init", "harvest", "diplomacy", "build_city", ...ATTACK_KINDS]);
  w.last_east_action = pick(["init", "harvest", "diplomacy", "build_city", ...ATTACK_KINDS]);
  SIDES.forEach((s, si) => {
    const F = HT_FACTION[w[`${s}_faction`]];
    w[`${s}_water`] = rng() < 0.15 ? 0 : rInt(0, 360);
    w[`${s}_water_pumps`] = rInt(0, 4);
    w[`${s}_cities`] = rInt(0, 21);
    w[`${s}_troops`] = rInt(0, 22);
    w[`${s}_harvesters`] = rInt(0, 8);
    w[`${s}_hp`] = rng() < 0.05 ? 0 : rInt(1, 100);
    w[`${s}_energy`] = rng() < 0.15 ? rInt(0, HT_POWER.abmEnergy) : rInt(0, HT_POWER.energyCap);
    w[`${s}_resources`] = rng() < 0.2 ? rInt(0, 60) : rInt(0, 600);
    w[`${s}_irradiated`] = rng() < 0.3 ? rInt(1, HT_POWER.irradiatedRounds) : 0;
    w[`${s}_lasers`] = F.laserOre ? rInt(0, F.maxLasers) : 0;
    w[`${s}_ammo`] = rInt(0, F.magazine + 1);
    w[`${s}_abm_ammo`] = rInt(0, 3);
    w[`${s}_abm_armed`] = rng() < 0.3;
    w[`${s}_tanks`] = rInt(0, 9);
    w[`${s}_drones`] = F.droneOre ? rInt(0, F.maxDrones) : 0;
    w[`${s}_stationary_turns`] = rInt(0, 3);
    w[`${s}_z`] = Number((rng() * 280 - 140).toFixed(2));
    w[`${s}_reactor_slots`] = Array.from({ length: HT_POWER.maxReactors }, () => {
      const r = rng();
      if (r < 0.35) return null;
      if (r < 0.6) return { state: "building", eta: rInt(1, HT_POWER.reactorBuildRounds) };
      return { state: r < 0.85 ? "online" : "scrammed" };
    });
    for (let i = 1; i < HT_SILO.maxSilos; i++) {
      const r = rng();
      if (r < 0.4) continue;
      w[`${s}_silos`][i] = r < 0.7
        ? { state: "building", eta: rInt(1, HT_SILO.buildRounds), hits: 0, hard: false, fired: -1, revealed: false }
        : { state: r < 0.85 ? "online" : "destroyed", hits: 0, hard: false, fired: -1, revealed: false };
    }
    // Turbines: every slot gets a stored site so the tick never calls auto-placement (not ported yet).
    const slots = [];
    for (let i = 0; i < HT_POWER.maxWindTurbines; i++) {
      const r = rng();
      slots.push(r < 0.3 ? null : (r < 0.85 ? "standing" : "ruin"));
      const x = (si === 0 ? -1 : 1) * (HT_PLACE.minAbsX + rng() * (HT_PLACE.maxAbsX - HT_PLACE.minAbsX));
      const z = (rng() * 2 - 1) * HT_PLACE.maxAbsZ;
      const y = sel_terrain_seeded_js(x, z, w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2);
      w.power_sites[SIDE_KEYS[si]].turbines[i] = { x, y, z };
    }
    w[`${s}_wind_slots`] = slots;
    w[`${s}_wind_turbines`] = slots.filter((q) => q === "standing").length;
  });
  return w;
}

const code = (table, key, what) => {
  if (!(key in table)) throw new Error(`no ${what} code for '${key}' (add it to sel_rules_diff.mjs)`);
  return table[key];
};

/** One world as { PS: [2 * NP] (side-major), GS: [NG] }. `outcome` / `reward` belong to the step, passed in. */
export function encodeState(w, outcome = 0, reward = 0) {
  const PS = new Float64Array(2 * NP);
  SIDES.forEach((s, si) => {
    const slot = (arr, i) => (arr || [])[i];
    const rs = (i) => { const q = slot(w[`${s}_reactor_slots`], i); return q ? REACTOR_CODE[q.state] : 0; };
    const re = (i) => { const q = slot(w[`${s}_reactor_slots`], i); return q && q.state === "building" ? q.eta : 0; };
    const ss = (i) => { const q = slot(w[`${s}_silos`], i); return q ? SILO_CODE[q.state] : 0; };
    const se = (i) => { const q = slot(w[`${s}_silos`], i); return q && q.state === "building" ? q.eta : 0; };
    const v = {
      h2o: w[`${s}_water`], energy: w[`${s}_energy`], hp: w[`${s}_hp`], troops: w[`${s}_troops`], ore: w[`${s}_resources`],
      irr: w[`${s}_irradiated`], r0s: rs(0), r0e: re(0), r1s: rs(1), r1e: re(1),
      ss0: ss(0), ss1: ss(1), ss2: ss(2), ss3: ss(3), se0: se(0), se1: se(1), se2: se(2), se3: se(3),
      lch: w[`${s}_laser_charges`], einc: w[`${s}_energy_income`], rout: w[`${s}_reactor_output`],
      pumps: w[`${s}_water_pumps`], cities: w[`${s}_cities`], harv: w[`${s}_harvesters`], ammo: w[`${s}_ammo`],
      abm: w[`${s}_abm_ammo`], armed: w[`${s}_abm_armed`] ? 1 : 0, tanks: w[`${s}_tanks`], drones: w[`${s}_drones`],
      z: w[`${s}_z`], y: w[`${s}_y`], stat: w[`${s}_stationary_turns`],
      last: code(OUTCOME_CODE, si === 0 ? w.last_west_action : w.last_east_action, "outcome"),
    };
    SIDE_FIELDS.forEach((f, j) => { PS[si * NP + j] = v[f]; });
  });
  const g = {
    rnd: w.round, done: w.done ? 1 : 0, winner: WINNER_CODE[w.winner] ?? 0, defcon: w.defcon,
    dipl: code(DIPL_CODE, w.diplomatic_state, "diplomatic_state"), outcome, reward,
  };
  const GS = Float64Array.from(GAME_FIELDS.map((f) => g[f]));
  return { PS, GS };
}

function encodeStatic(w) {
  const side = (f) => SIDES.map(f);
  const turb = (f) => SIDES.flatMap((s, si) => Array.from({ length: HT_POWER.maxWindTurbines }, (_, i) => f(s, si, i)));
  const site = (si, i) => w.power_sites[SIDE_KEYS[si]].turbines[i];
  const F = (s) => HT_FACTION[w[`${s}_faction`]];
  return {
    lasers: side((s) => w[`${s}_lasers`]), laser_upkeep: side((s) => F(s).laserUpkeep ?? 0), laser_shots: side((s) => F(s).laserShots ?? 0),
    f_craftOre: side((s) => F(s).craftOre), f_craftGain: side((s) => F(s).craftGain), f_magazine: side((s) => F(s).magazine),
    f_tankOre: side((s) => F(s).tankOre), base_x: side((s) => w[`${s}_x`]),
    stand: turb((s, si, i) => (w[`${s}_wind_slots`][i] === "standing" ? 1 : 0)),
    site_x: turb((s, si, i) => site(si, i).x), site_y: turb((s, si, i) => site(si, i).y), site_z: turb((s, si, i) => site(si, i).z),
    wind_w0: [w.wind_w0], wind_wz0: [w.wind_wz0], wind_swirl: [w.wind_swirl],
    tseed: [w.terrain_seed], tc0: [w.terrain_c0], tc1: [w.terrain_c1], tc2: [w.terrain_c2],
  };
}

// ---- minimal .npz (stored zip of little-endian float64 .npy) ---------------------------------------------------
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function npyBytes(f64, shape) {
  let header = `{'descr': '<f8', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
  header += " ".repeat((64 - ((10 + header.length + 1) % 64)) % 64) + "\n";
  const head = Buffer.alloc(10);
  head.write("\x93NUMPY", 0, "latin1");
  head[6] = 1;
  head[7] = 0;
  head.writeUInt16LE(header.length, 8);
  return Buffer.concat([head, Buffer.from(header, "latin1"), Buffer.from(f64.buffer, f64.byteOffset, f64.byteLength)]);
}
export function writeNpz(path, arrays) {
  const locals = [];
  const centrals = [];
  let offset = 0;
  for (const [name, { data, shape }] of Object.entries(arrays)) {
    const body = npyBytes(data, shape);
    const fname = Buffer.from(`${name}.npy`, "latin1");
    const crc = crc32(body);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(body.length, 18);
    local.writeUInt32LE(body.length, 22);
    local.writeUInt16LE(fname.length, 26);
    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(body.length, 20);
    central.writeUInt32LE(body.length, 24);
    central.writeUInt16LE(fname.length, 28);
    central.writeUInt32LE(offset, 42);
    locals.push(local, fname, body);
    centrals.push(central, fname);
    offset += 30 + fname.length + body.length;
  }
  const cd = Buffer.concat(centrals);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(centrals.length / 2, 8);
  end.writeUInt16LE(centrals.length / 2, 10);
  end.writeUInt32LE(cd.length, 12);
  end.writeUInt32LE(offset, 16);
  writeFileSync(path, Buffer.concat([...locals, cd, end]));
}
export function readNpz(path) {
  const buf = readFileSync(path);
  let e = buf.length - 22;
  while (e >= 0 && buf.readUInt32LE(e) !== 0x06054b50) e--;
  if (e < 0) throw new Error(`${path}: not a zip file`);
  const count = buf.readUInt16LE(e + 10);
  let p = buf.readUInt32LE(e + 16);
  const out = {};
  for (let i = 0; i < count; i++) {
    if (buf.readUInt32LE(p) !== 0x02014b50) throw new Error(`${path}: bad central directory`);
    const method = buf.readUInt16LE(p + 10);
    const csize = buf.readUInt32LE(p + 20);
    const nlen = buf.readUInt16LE(p + 28);
    const xlen = buf.readUInt16LE(p + 30);
    const clen = buf.readUInt16LE(p + 32);
    const lo = buf.readUInt32LE(p + 42);
    const name = buf.toString("latin1", p + 46, p + 46 + nlen).replace(/\.npy$/, "");
    const dataStart = lo + 30 + buf.readUInt16LE(lo + 26) + buf.readUInt16LE(lo + 28);
    const raw = buf.subarray(dataStart, dataStart + csize);
    const npy = method === 0 ? raw : inflateRawSync(raw);
    const hlen = npy[6] === 1 ? npy.readUInt16LE(8) : npy.readUInt32LE(8);
    const hoff = npy[6] === 1 ? 10 : 12;
    const header = npy.toString("latin1", hoff, hoff + hlen);
    const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
    const shape = /'shape':\s*\(([^)]*)\)/.exec(header)[1].split(",").map((q) => q.trim()).filter(Boolean).map(Number);
    const n = shape.reduce((a, b) => a * b, 1);
    const body = npy.subarray(hoff + hlen);
    const data = new Float64Array(n);
    if (descr === "<f8") for (let k = 0; k < n; k++) data[k] = body.readDoubleLE(k * 8);
    else if (descr === "<f4") for (let k = 0; k < n; k++) data[k] = body.readFloatLE(k * 4);
    else throw new Error(`${path}: ${name} has unsupported dtype ${descr}`);
    out[name] = { data, shape };
    p += 46 + nlen + xlen + clen;
  }
  return out;
}

// ---- sel2metal -------------------------------------------------------------------------------------------------
export function findSel2Metal(explicit = null) {
  const candidates = [explicit, process.env.SEL2METAL, join(HERE, "..", "..", "..", "sel2metal", "build", "sel2metal")].filter(Boolean);
  for (const c of candidates) if (existsSync(c)) return c;
  try {
    return execFileSync("which", ["sel2metal"], { encoding: "utf8" }).trim() || null;
  } catch {
    return null;
  }
}

/**
 * Preflight: does this sel2metal build divide exactly (IEEE float64)? Builds before the fix in sel2metal branch
 * `fix/cpu-exact-division` used vDSP_vdivD on the cpu backend, which is 1 ulp off for about a quarter of k / 100
 * (measured), so `toFixed(2)` positions (z, y) cannot match. Returns null if exact, else a message.
 */
export function checkExactDivision(sel2metal, backend = "cpu") {
  const dir = mkdtempSync(join(tmpdir(), "ht-sel-div-"));
  try {
    const rng = mulberry32(12345);
    const k = Float64Array.from({ length: 1000 }, () => Math.round(rng() * 28000 - 14000));
    writeNpz(join(dir, "in.npz"), { k: { data: k, shape: [k.length] } });
    writeFileSync(join(dir, "div.sel"), "q[i] = k[i] / 100\n");
    execFileSync(sel2metal, ["run", join(dir, "div.sel"), "q", "--data", join(dir, "in.npz"), "--backend", backend, "--out", join(dir, "out.npz")], { stdio: ["ignore", "pipe", "pipe"] });
    const q = readNpz(join(dir, "out.npz")).q.data;
    let bad = 0;
    for (let i = 0; i < k.length; i++) if (q[i] !== k[i] / 100) bad += 1;
    return bad ? `${sel2metal} (backend ${backend}) divides inexactly: k / 100 is wrong for ${bad} of ${k.length} values. Rebuild sel2metal with the exact-division fix (branch fix/cpu-exact-division).` : null;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/** The program sel2metal runs: a generated header (constants and state layout), the ballistics file, the rules. */
export function buildRulesProgram(steps) {
  const lines = [
    "-- GENERATED by src/training/sel_rules_diff.mjs: constants from HT_POWER / HT_DAMAGE in browser-arena.mjs,",
    "-- order and outcome codes, and the packed state layout.",
    `T = ${steps}`,
    `MAXR = ${HT_MAX_ROUNDS}`,
    ...Object.entries(HT_POWER).filter(([, v]) => typeof v === "number").map(([k, v]) => `P_${k} = ${v}`),
    ...Object.entries(HT_DAMAGE).filter(([, v]) => typeof v === "number").map(([k, v]) => `D_${k} = ${v}`),
    ...ORDERS.map((o) => `A_${o.kind} = ${o.code}`),
    ...OUTCOMES.map((k, i) => `O_${k} = ${i}`),
    `isatk(c) = ${ATTACK_KINDS.map((k) => `(c = O_${k})`).join(" + ")}`,
    ...SIDE_FIELDS.map((f, j) => `F_${f} = ${j}`),
    ...SIDE_FIELDS.map((f, j) => `p_${f}(S)[b, s] = S[b, s, ${j}]`),
    ...GAME_FIELDS.map((f, j) => `g_${f}(G)[b] = G[b, ${j}]`),
    `put(v, j0)[b, s, j: 0..${NP - 1}] = (j = j0) * v[b, s]`,
    `setf(S, j0, v)[b, s, j: 0..${NP - 1}] = select(j = j0, v[b, s], S[b, s, j])`,
    `packG(${GAME_FIELDS.map((_, j) => `a${j}`).join(", ")})[b, j: 0..${NG - 1}] = ${GAME_FIELDS.map((_, j) => `(j = ${j}) * a${j}[b]`).join(" + ")}`,
    "",
  ];
  return [
    ...lines,
    readFileSync(join(SEL_DIR, "hair_trigger_ballistics.sel"), "utf8"),
    readFileSync(join(SEL_DIR, "hair_trigger_rules.sel"), "utf8"),
  ].join("\n");
}

/**
 * Play `games` random games for `rounds` rounds in JS and in SEL and compare after every step.
 * `orders: false` plays the economy tick only (one step per round), as stages 0-1 did.
 * Returns { games, rounds, steps, compared, mismatches, perField, examples, coverage, windMaxAbsDiff, windOutMismatches, ... }.
 * Throws if sel2metal fails. `mutateProgram` lets a test plant a bug in the SEL text.
 */
export function runRulesDiff({ games = 1000, rounds = HT_MAX_ROUNDS, seed = 1, backend = "cpu", sel2metal, orders = true, keepDir = false, mutateProgram = null } = {}) {
  const rng = mulberry32(seed);
  const B = games;
  const perRound = orders ? 3 : 1;
  const T = rounds * perRound;
  const T1 = T + 1;
  const jsPS = new Float64Array(T1 * B * 2 * NP);
  const jsGS = new Float64Array(T1 * B * NG);
  const phase = new Float64Array(T1);
  const actor = new Float64Array(T1 * B);
  const act = new Float64Array(T1 * B);
  const second = new Float64Array(T1 * B);
  for (let t = 1; t <= T; t++) phase[t] = (t - 1) % perRound;
  const stat = Object.fromEntries(STATIC_FIELDS.map((f) => [f.name, new Float64Array(B * f.shape.reduce((a, c) => a * c, 1))]));
  const jsHub = new Float64Array(B * 6);
  const jsWindOut = new Float64Array(B * 2);
  const coverage = {};
  const put = (t, b, enc) => {
    jsPS.set(enc.PS, (t * B + b) * 2 * NP);
    jsGS.set(enc.GS, (t * B + b) * NG);
  };
  for (const o of ORDERS) {
    const k = parseHairTriggerOrder(o.text).kind;
    if (k !== o.kind) throw new Error(`order text ${JSON.stringify(o.text)} parses as ${k}, not ${o.kind}`);
  }

  const worlds = [];
  for (let b = 0; b < B; b++) {
    const w = randomWorld(rng);
    worlds.push(w);
    const st = encodeStatic(w);
    for (const f of STATIC_FIELDS) stat[f.name].set(st[f.name], b * f.shape.reduce((a, c) => a * c, 1));
    SIDES.forEach((s, si) => {
      for (let i = 0; i < 3; i++) jsHub[b * 6 + si * 3 + i] = hairTriggerTurbineWindSpeed(w, w.power_sites[SIDE_KEYS[si]].turbines[i]);
    });
    put(0, b, encodeState(w));
    for (let t = 1; t <= T; t++) {
      if (phase[t] === 0) continue;
      const firstSide = w.first_side === "east" ? 1 : 0;
      actor[t * B + b] = phase[t] === 1 ? firstSide : 1 - firstSide;
      second[t * B + b] = phase[t] === 2 ? 1 : 0;
      act[t * B + b] = 1 + Math.floor(rng() * ORDERS.length);
    }
  }
  const t0 = performance.now();
  for (let b = 0; b < B; b++) {
    const w = worlds[b];
    for (let t = 1; t <= T; t++) {
      if (phase[t] === 0) {
        advanceHairTriggerRoundEconomy(w);
        put(t, b, encodeState(w));
        continue;
      }
      const o = ORDERS[act[t * B + b] - 1];
      const res = executeHairTriggerSideAction(w, actor[t * B + b] === 0 ? "west" : "east", o.text);
      const oc = code(OUTCOME_CODE, res.actionKind, "outcome");
      coverage[res.actionKind] = (coverage[res.actionKind] || 0) + 1;
      put(t, b, encodeState(w, oc, res.rawDelta));
    }
    SIDES.forEach((s, si) => { jsWindOut[b * 2 + si] = w[`${s}_wind_output`]; });
  }
  const jsMs = performance.now() - t0; // includes encoding the state after every step

  const dir = mkdtempSync(join(tmpdir(), "ht-sel-diff-"));
  try {
    const inputs = {
      PS_0: { data: jsPS.subarray(0, B * 2 * NP), shape: [B, 2, NP] },
      GS_0: { data: jsGS.subarray(0, B * NG), shape: [B, NG] },
      phase: { data: phase, shape: [T1] },
      actor: { data: actor, shape: [T1, B] },
      act: { data: act, shape: [T1, B] },
      second: { data: second, shape: [T1, B] },
    };
    for (const f of STATIC_FIELDS) inputs[f.name] = { data: stat[f.name], shape: [B, ...f.shape] };
    writeNpz(join(dir, "in.npz"), inputs);
    const program = buildRulesProgram(T);
    writeFileSync(join(dir, "rules.sel"), mutateProgram ? mutateProgram(program) : program);
    const t1 = performance.now();
    execFileSync(sel2metal, ["run", join(dir, "rules.sel"), "PS", "GS", "hub_speed", "windout", "--data", join(dir, "in.npz"), "--backend", backend, "--out", join(dir, "out.npz")],
      { stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 28 });
    const selMs = performance.now() - t1; // whole process: parse, lower, run every target, write the .npz
    const sel = readNpz(join(dir, "out.npz"));
    for (const [name, want] of [["PS", [T1, B, 2, NP]], ["GS", [T1, B, NG]]]) {
      if (!sel[name] || sel[name].shape.join() !== want.join()) throw new Error(`SEL output '${name}' has shape [${sel[name]?.shape}] (wanted [${want}])`);
    }

    const perField = Object.fromEntries([...SIDE_FIELDS, ...GAME_FIELDS].map((f) => [f, { compared: 0, mismatches: 0 }]));
    const examples = [];
    let compared = 0;
    let mismatches = 0;
    const check = (field, got, want, t, b, sideIdx) => {
      perField[field].compared += 1;
      compared += 1;
      // Object.is would call -0 and 0 different; SEL can produce -0 from masked arithmetic. Compare by value.
      if (got === want) return;
      perField[field].mismatches += 1;
      mismatches += 1;
      if (examples.length < 12) {
        const p = phase[t];
        examples.push({ field, step: t, round: Math.ceil(t / perRound), phase: p, game: b, side: sideIdx,
          order: p ? ORDERS[act[t * B + b] - 1].kind : "economy", actor: p ? actor[t * B + b] : null, js: want, sel: got });
      }
    };
    for (let t = 0; t < T1; t++) {
      for (let b = 0; b < B; b++) {
        for (let si = 0; si < 2; si++) {
          for (let j = 0; j < NP; j++) {
            const k = ((t * B + b) * 2 + si) * NP + j;
            check(SIDE_FIELDS[j], sel.PS.data[k], jsPS[k], t, b, si);
          }
        }
        for (let j = 0; j < NG; j++) {
          const k = (t * B + b) * NG + j;
          check(GAME_FIELDS[j], sel.GS.data[k], jsGS[k], t, b, null);
        }
      }
    }
    let windMaxAbsDiff = 0;
    for (let k = 0; k < jsHub.length; k++) windMaxAbsDiff = Math.max(windMaxAbsDiff, Math.abs(jsHub[k] - sel.hub_speed.data[k]));
    let windOutMismatches = 0;
    if (rounds > 0) for (let k = 0; k < jsWindOut.length; k++) if (jsWindOut[k] !== sel.windout.data[k]) windOutMismatches += 1;
    return {
      games, rounds, steps: T, orders, backend, compared, mismatches, perField, examples, coverage,
      windMaxAbsDiff, windOutMismatches, windOutCompared: rounds > 0 ? jsWindOut.length : 0, jsMs, selMs,
      js: { PS: jsPS, GS: jsGS }, dir: keepDir ? dir : null,
    };
  } finally {
    if (!keepDir) rmSync(dir, { recursive: true, force: true });
  }
}

/** Outcome kinds of the ported orders that random play must reach (all of them can be). */
export const PORTED_OUTCOMES = OUTCOMES.slice(1, OUTCOME_CODE.move + 1);

function main() {
  const args = process.argv.slice(2);
  const opt = (name, dflt) => {
    const i = args.indexOf(`--${name}`);
    return i >= 0 ? args[i + 1] : dflt;
  };
  const sel2metal = findSel2Metal(opt("sel2metal", null));
  if (!sel2metal) {
    console.error("sel2metal binary not found. Set SEL2METAL=/path/to/sel2metal or pass --sel2metal PATH. Nothing was compared.");
    process.exit(2);
  }
  const divProblem = opt("backend", "cpu") === "cpu" ? checkExactDivision(sel2metal) : null;
  if (divProblem) {
    console.error(`${divProblem}\nNothing was compared.`);
    process.exit(2);
  }
  let r;
  try {
    r = runRulesDiff({
      games: Number(opt("games", 1000)), rounds: Number(opt("rounds", HT_MAX_ROUNDS)), seed: Number(opt("seed", 1)),
      backend: opt("backend", "cpu"), sel2metal, orders: !args.includes("--economy-only"), keepDir: args.includes("--keep"),
    });
  } catch (err) {
    console.error(`sel2metal run failed: ${err.message}\n${err.stderr ? err.stderr.toString() : ""}`);
    process.exit(2);
  }
  console.log(`JS vs SEL (${sel2metal}, backend ${r.backend}): ${r.games} random games x ${r.rounds} rounds = ${r.steps} steps each (${r.orders ? "economy + 2 random orders per round" : "economy tick only"})`);
  for (const [name, f] of Object.entries(r.perField)) console.log(`  ${name.padEnd(10)} ${String(f.mismatches).padStart(8)} / ${f.compared} differ`);
  console.log(`  wind output ${String(r.windOutMismatches).padStart(7)} / ${r.windOutCompared} differ`);
  console.log(`  hub wind speed max |JS - SEL| = ${r.windMaxAbsDiff.toExponential(2)} m/s (tolerance ${WIND_TOL})`);
  console.log(`TOTAL: ${r.mismatches} of ${r.compared} values differ.`);
  for (const e of r.examples) console.log(`  e.g. ${JSON.stringify(e)}`);
  if (r.orders) {
    const missing = PORTED_OUTCOMES.filter((k) => !r.coverage[k]);
    console.log(`Outcome coverage (JS side): ${Object.entries(r.coverage).sort((a, c) => c[1] - a[1]).map(([k, n]) => `${k}=${n}`).join(" ")}`);
    console.log(missing.length ? `NOT REACHED: ${missing.join(" ")}` : `All ${PORTED_OUTCOMES.length} outcome kinds of the ported orders were reached.`);
  }
  console.log(`Time (not a like-for-like benchmark): JS ${r.jsMs.toFixed(0)} ms incl. state encoding; sel2metal process ${r.selMs.toFixed(0)} ms incl. compile and file I/O.`);
  if (r.dir) console.log(`Kept ${r.dir}`);
  process.exit(r.mismatches || r.windOutMismatches || r.windMaxAbsDiff > WIND_TOL ? 1 : 0);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();

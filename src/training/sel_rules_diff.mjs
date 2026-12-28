#!/usr/bin/env node
/**
 * Differential test: the JavaScript rulebook (src/web/browser-arena.mjs, the reference) against the SEL port
 * (src/sel/hair_trigger_rules.sel, compiled and run by sel2metal). See src/sel/SEL_PORT_PLAN.md.
 *
 * WHAT IS COVERED TODAY (stages 0-1): the round economy tick only, `advanceHairTriggerRoundEconomy`.
 * No orders are played. Each game starts from a seeded world whose economy fields are RANDOMISED (water, pumps,
 * reactor slots, turbines at random sites, silos under construction, lasers, irradiation, ...), then the tick is
 * applied `rounds` times in both implementations and every recorded field is compared after every tick.
 * The tick uses no randomness, so there is no noise tensor yet; that arrives with the first random rule.
 * Neither side stops at `done` here (the game loop does that; it is stage 7).
 *
 *   node src/training/sel_rules_diff.mjs [--games 1000] [--rounds 32] [--seed 1] [--backend cpu] [--sel2metal PATH]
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
  createHairTriggerWorld, advanceHairTriggerRoundEconomy, hairTriggerTurbineWindSpeed,
  HT_POWER, HT_DAMAGE, HT_FACTION, HT_SILO, HT_PLACE, HT_MAX_ROUNDS,
} from "../web/browser-arena.mjs";
import { sel_terrain_seeded_js } from "../../files/avatar/sel_ballistics_webgl.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const SEL_DIR = join(HERE, "..", "sel");
const SIDES = ["twin", "lily"]; // side 0 = West, side 1 = East
const SIDE_KEYS = ["west", "east"];
const REACTOR_CODE = { building: 1, online: 2, scrammed: 3 };
const SILO_CODE = { building: 1, online: 2, destroyed: 3 };
const WINNER_CODE = { west: 1, east: 2, draw: 3 };

/** Fields compared after every tick. `shape` is per game. All are integer-valued and must match exactly. */
export const STATE_FIELDS = [
  { name: "h2o", shape: [2] }, { name: "energy", shape: [2] }, { name: "hp", shape: [2] },
  { name: "troops", shape: [2] }, { name: "ore", shape: [2] }, { name: "irradiated", shape: [2] },
  { name: "r0s", shape: [2] }, { name: "r0e", shape: [2] }, { name: "r1s", shape: [2] }, { name: "r1e", shape: [2] },
  { name: "silo_s", shape: [2, 4] }, { name: "silo_e", shape: [2, 4] },
  { name: "laser_charges", shape: [2] }, { name: "energy_income", shape: [2] }, { name: "reactor_output", shape: [2] },
  { name: "round", shape: [] }, { name: "done", shape: [] }, { name: "winner", shape: [] },
];
/** Per-game inputs that the tick reads but does not change. */
const STATIC_FIELDS = [
  { name: "pumps", shape: [2] }, { name: "cities", shape: [2] }, { name: "harvesters", shape: [2] },
  { name: "lasers", shape: [2] }, { name: "laser_upkeep", shape: [2] }, { name: "laser_shots", shape: [2] },
  { name: "stand", shape: [2, 3] }, { name: "site_x", shape: [2, 3] }, { name: "site_y", shape: [2, 3] }, { name: "site_z", shape: [2, 3] },
  { name: "wind_w0", shape: [] }, { name: "wind_wz0", shape: [] }, { name: "wind_swirl", shape: [] },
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

/** A seeded world with every field the economy tick reads set at random (see the file header). */
export function randomEconomyWorld(rng) {
  const rInt = (lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
  const faction = () => (rng() < 0.5 ? "swarm" : "heavy");
  const w = createHairTriggerWorld(rInt(10000, 99998), { west: faction(), east: faction() });
  SIDES.forEach((s, si) => {
    const F = HT_FACTION[w[`${s}_faction`]];
    w[`${s}_water`] = rng() < 0.15 ? 0 : rInt(0, 360);
    w[`${s}_water_pumps`] = rInt(0, 4);
    w[`${s}_cities`] = rInt(0, 20);
    w[`${s}_troops`] = rInt(0, 12);
    w[`${s}_harvesters`] = rInt(0, 8);
    w[`${s}_hp`] = rng() < 0.05 ? 0 : rInt(1, 100);
    w[`${s}_energy`] = rInt(0, HT_POWER.energyCap);
    w[`${s}_resources`] = rInt(0, 600);
    w[`${s}_irradiated`] = rng() < 0.3 ? rInt(1, HT_POWER.irradiatedRounds) : 0;
    w[`${s}_lasers`] = F.laserOre ? rInt(0, F.maxLasers) : 0;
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

/** The compared state of one world, as flat number arrays keyed by STATE_FIELDS names. */
export function encodeState(w) {
  const side = (f) => SIDES.map(f);
  const reactor = (i, key) => side((s) => {
    const sl = (w[`${s}_reactor_slots`] || [])[i];
    if (!sl) return 0;
    return key === "s" ? REACTOR_CODE[sl.state] : (sl.state === "building" ? sl.eta : 0);
  });
  const silo = (key) => SIDES.flatMap((s) => Array.from({ length: HT_SILO.maxSilos }, (_, i) => {
    const sl = (w[`${s}_silos`] || [])[i];
    if (!sl) return 0;
    return key === "s" ? SILO_CODE[sl.state] : (sl.state === "building" ? sl.eta : 0);
  }));
  return {
    h2o: side((s) => w[`${s}_water`]), energy: side((s) => w[`${s}_energy`]), hp: side((s) => w[`${s}_hp`]),
    troops: side((s) => w[`${s}_troops`]), ore: side((s) => w[`${s}_resources`]), irradiated: side((s) => w[`${s}_irradiated`]),
    r0s: reactor(0, "s"), r0e: reactor(0, "e"), r1s: reactor(1, "s"), r1e: reactor(1, "e"),
    silo_s: silo("s"), silo_e: silo("e"),
    laser_charges: side((s) => w[`${s}_laser_charges`]), energy_income: side((s) => w[`${s}_energy_income`]),
    reactor_output: side((s) => w[`${s}_reactor_output`]),
    round: [w.round], done: [w.done ? 1 : 0], winner: [WINNER_CODE[w.winner] ?? 0],
  };
}

function encodeStatic(w) {
  const side = (f) => SIDES.map(f);
  const turb = (f) => SIDES.flatMap((s, si) => Array.from({ length: HT_POWER.maxWindTurbines }, (_, i) => f(s, si, i)));
  const site = (si, i) => w.power_sites[SIDE_KEYS[si]].turbines[i];
  return {
    pumps: side((s) => w[`${s}_water_pumps`]), cities: side((s) => w[`${s}_cities`]), harvesters: side((s) => w[`${s}_harvesters`]),
    lasers: side((s) => w[`${s}_lasers`]),
    laser_upkeep: side((s) => HT_FACTION[w[`${s}_faction`]].laserUpkeep ?? 0),
    laser_shots: side((s) => HT_FACTION[w[`${s}_faction`]].laserShots ?? 0),
    stand: turb((s, si, i) => (w[`${s}_wind_slots`][i] === "standing" ? 1 : 0)),
    site_x: turb((s, si, i) => site(si, i).x), site_y: turb((s, si, i) => site(si, i).y), site_z: turb((s, si, i) => site(si, i).z),
    wind_w0: [w.wind_w0], wind_wz0: [w.wind_wz0], wind_swirl: [w.wind_swirl],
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

/** The program sel2metal runs: constants from the JS tables, then the ballistics (wind) file, then the rules. */
export function buildRulesProgram(rounds) {
  const consts = [
    `T = ${rounds}`,
    ...Object.entries(HT_POWER).filter(([, v]) => typeof v === "number").map(([k, v]) => `P_${k} = ${v}`),
    ...Object.entries(HT_DAMAGE).filter(([, v]) => typeof v === "number").map(([k, v]) => `D_${k} = ${v}`),
  ];
  return [
    "-- GENERATED by src/training/sel_rules_diff.mjs: constants from HT_POWER / HT_DAMAGE in browser-arena.mjs",
    ...consts,
    "",
    readFileSync(join(SEL_DIR, "hair_trigger_ballistics.sel"), "utf8"),
    readFileSync(join(SEL_DIR, "hair_trigger_rules.sel"), "utf8"),
  ].join("\n");
}

/**
 * Run `games` random economy states for `rounds` ticks in JS and in SEL and compare.
 * Returns { games, rounds, compared, mismatches, perField, examples, windMaxAbsDiff, windOutMismatches, jsMs, selMs }.
 * Throws if sel2metal fails. `sel2metal` must be the path of the binary. Also returns the JS-side states in `js`.
 */
export function runEconomyDiff({ games = 1000, rounds = HT_MAX_ROUNDS, seed = 1, backend = "cpu", sel2metal, keepDir = false, mutateProgram = null } = {}) {
  const rng = mulberry32(seed);
  const B = games;
  const T1 = rounds + 1;
  const size = (shape) => shape.reduce((a, b) => a * b, 1);
  const js = Object.fromEntries(STATE_FIELDS.map((f) => [f.name, new Float64Array(T1 * B * size(f.shape))]));
  const stat = Object.fromEntries(STATIC_FIELDS.map((f) => [f.name, new Float64Array(B * size(f.shape))]));
  const jsHub = new Float64Array(B * 6);
  const jsWindOut = new Float64Array(B * 2);
  const put = (t, b, enc) => {
    for (const f of STATE_FIELDS) js[f.name].set(enc[f.name], (t * B + b) * size(f.shape));
  };

  const worlds = [];
  for (let b = 0; b < B; b++) {
    const w = randomEconomyWorld(rng);
    worlds.push(w);
    const st = encodeStatic(w);
    for (const f of STATIC_FIELDS) stat[f.name].set(st[f.name], b * size(f.shape));
    SIDES.forEach((s, si) => {
      for (let i = 0; i < 3; i++) jsHub[b * 6 + si * 3 + i] = hairTriggerTurbineWindSpeed(w, w.power_sites[SIDE_KEYS[si]].turbines[i]);
    });
    put(0, b, encodeState(w));
  }
  const t0 = performance.now();
  for (let b = 0; b < B; b++) {
    for (let t = 1; t <= rounds; t++) {
      advanceHairTriggerRoundEconomy(worlds[b]);
      put(t, b, encodeState(worlds[b]));
    }
    SIDES.forEach((s, si) => { jsWindOut[b * 2 + si] = worlds[b][`${s}_wind_output`]; });
  }
  const jsMs = performance.now() - t0; // includes encoding the state after every tick

  const dir = mkdtempSync(join(tmpdir(), "ht-sel-diff-"));
  try {
    const inputs = {};
    for (const f of STATIC_FIELDS) inputs[f.name] = { data: stat[f.name], shape: [B, ...f.shape] };
    for (const f of STATE_FIELDS) inputs[`${f.name}_0`] = { data: js[f.name].subarray(0, B * size(f.shape)), shape: [B, ...f.shape] };
    writeNpz(join(dir, "in.npz"), inputs);
    const program = buildRulesProgram(rounds);
    // `mutateProgram` exists so a test can plant a bug in the SEL text and check that the comparison catches it.
    writeFileSync(join(dir, "rules.sel"), mutateProgram ? mutateProgram(program) : program);
    const targets = [...STATE_FIELDS.map((f) => f.name), "hub_speed", "windout"];
    const t1 = performance.now();
    execFileSync(sel2metal, ["run", join(dir, "rules.sel"), ...targets, "--data", join(dir, "in.npz"), "--backend", backend, "--out", join(dir, "out.npz")],
      { stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 28 });
    const selMs = performance.now() - t1; // whole process: parse, lower, run every target, write the .npz
    const sel = readNpz(join(dir, "out.npz"));

    const perField = {};
    const examples = [];
    let compared = 0;
    let mismatches = 0;
    for (const f of STATE_FIELDS) {
      const got = sel[f.name];
      const want = [T1, B, ...f.shape];
      if (!got || got.shape.join() !== want.join()) throw new Error(`SEL output '${f.name}' has shape [${got?.shape}] (wanted [${want}])`);
      const per = size(f.shape);
      let bad = 0;
      for (let k = 0; k < got.data.length; k++) {
        // Object.is would call -0 and 0 different; SEL can produce -0 from masked arithmetic. Compare by value.
        if (got.data[k] === js[f.name][k]) continue;
        bad += 1;
        if (examples.length < 10) {
          const cell = Math.floor(k / per);
          examples.push({ field: f.name, round: Math.floor(cell / B), game: cell % B, index: k % per, js: js[f.name][k], sel: got.data[k] });
        }
      }
      perField[f.name] = { compared: got.data.length, mismatches: bad };
      compared += got.data.length;
      mismatches += bad;
    }
    let windMaxAbsDiff = 0;
    for (let k = 0; k < jsHub.length; k++) windMaxAbsDiff = Math.max(windMaxAbsDiff, Math.abs(jsHub[k] - sel.hub_speed.data[k]));
    let windOutMismatches = 0;
    if (rounds > 0) for (let k = 0; k < jsWindOut.length; k++) if (jsWindOut[k] !== sel.windout.data[k]) windOutMismatches += 1;
    return { games, rounds, backend, compared, mismatches, perField, examples, windMaxAbsDiff, windOutMismatches, windOutCompared: rounds > 0 ? jsWindOut.length : 0, jsMs, selMs, js, dir: keepDir ? dir : null };
  } finally {
    if (!keepDir) rmSync(dir, { recursive: true, force: true });
  }
}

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
  let r;
  try {
    r = runEconomyDiff({ games: Number(opt("games", 1000)), rounds: Number(opt("rounds", HT_MAX_ROUNDS)), seed: Number(opt("seed", 1)), backend: opt("backend", "cpu"), sel2metal, keepDir: args.includes("--keep") });
  } catch (err) {
    console.error(`sel2metal run failed: ${err.message}\n${err.stderr ? err.stderr.toString() : ""}`);
    process.exit(2);
  }
  console.log(`Economy tick, JS vs SEL (${sel2metal}, backend ${r.backend}): ${r.games} random states x ${r.rounds} ticks`);
  for (const [name, f] of Object.entries(r.perField)) console.log(`  ${name.padEnd(16)} ${String(f.mismatches).padStart(8)} / ${f.compared} differ`);
  console.log(`  wind output      ${String(r.windOutMismatches).padStart(8)} / ${r.windOutCompared} differ`);
  console.log(`  hub wind speed   max |JS - SEL| = ${r.windMaxAbsDiff.toExponential(2)} m/s (tolerance ${WIND_TOL})`);
  console.log(`TOTAL: ${r.mismatches} of ${r.compared} values differ.`);
  for (const e of r.examples) console.log(`  e.g. ${e.field}[round ${e.round}, game ${e.game}, ${e.index}]: JS ${e.js} vs SEL ${e.sel}`);
  console.log(`Time (not a like-for-like benchmark): JS ${r.jsMs.toFixed(0)} ms incl. state encoding; sel2metal process ${r.selMs.toFixed(0)} ms incl. compile and file I/O.`);
  if (r.dir) console.log(`Kept ${r.dir}`);
  process.exit(r.mismatches || r.windOutMismatches || r.windMaxAbsDiff > WIND_TOL ? 1 : 0);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();

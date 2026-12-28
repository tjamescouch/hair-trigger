#!/usr/bin/env node
/**
 * Differential test: the JavaScript rulebook (src/web/browser-arena.mjs, the reference) against the SEL port
 * (src/sel/hair_trigger_rules.sel + hair_trigger_aim.sel, compiled and run by sel2metal). See src/sel/SEL_PORT_PLAN.md.
 *
 * WHAT IS COVERED (stages 0-4b): the economy tick, the basic orders, single missiles, salvos and harden_silo (see ORDERS),
 * the population rules, and the tank losses (HT_TANK_LOSS: ground_offensive both ways, fire and salvo base hits). Each game starts
 * from a seeded world whose fields are RANDOMISED (water, pumps, reactors and their sites, turbines, silos with hits /
 * hardening / last firing round, ammo, ABMs, lasers, decoys, craters, position, diplomacy, last actions, first mover, ...;
 * some structures are placed near the targets so impacts happen). Every round is two steps:
 *   economy tick + first mover's order, then the second mover's order
 * with orders drawn at random from ORDERS, given to the JS as text through `executeHairTriggerSideAction` (the parser
 * is checked to return the intended kind and coordinates) and to SEL as codes. The whole state, the outcome kind and
 * the points are compared after every step. The rules use no randomness, so there is no noise tensor. Neither side
 * stops at `done` (stopping is stage 7): both keep applying the same rules.
 *
 * Modes: default = all orders, missiles included (slow: one aim solve per game per step);
 *        --no-missiles = basic orders only (fast; the SEL program gets a zero missile result);
 *        --economy-only = the tick alone, one step per round.
 *
 *   node src/training/sel_rules_diff.mjs [--games 40] [--rounds 8] [--seed 1] [--backend cpu] [--no-missiles]
 *                                        [--economy-only] [--sel2metal PATH] [--keep]
 *
 * Exit code 0 = no differences, 1 = differences, 2 = sel2metal not found / failed / divides inexactly.
 */
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  createHairTriggerWorld, advanceHairTriggerRoundEconomy, executeHairTriggerSideAction, parseHairTriggerOrder,
  hairTriggerTurbineWindSpeed, hairTriggerSeaLevel, HT_POWER, HT_DAMAGE, HT_ACCURACY, HT_FACTION, HT_SILO, HT_PLACE, HT_MAX_ROUNDS, HT_SALVO,
  HT_POP, HT_SKYLINE, HT_TANK_LOSS,
} from "../web/browser-arena.mjs";
import { sel_terrain_seeded_js } from "../../files/avatar/sel_ballistics_webgl.js";
import { mulberry32, writeNpz, readNpz, findSel2Metal, checkExactDivision } from "./sel_io.mjs";
import { NC, hatDefinition, encodeCraters } from "./sel_aim_diff.mjs";

export { mulberry32, writeNpz, readNpz, findSel2Metal, checkExactDivision };

const HERE = dirname(fileURLToPath(import.meta.url));
const SEL_DIR = join(HERE, "..", "sel");
const SIDES = ["twin", "lily"]; // side 0 = West, side 1 = East
const SIDE_KEYS = ["west", "east"];
const REACTOR_CODE = { building: 1, online: 2, scrammed: 3 };
const SILO_CODE = { building: 1, online: 2, destroyed: 3 };
const WINNER_CODE = { west: 1, east: 2, draw: 3 };
const DIPL_CODE = { hot_war: 0, west_truce_offered: 1, east_truce_offered: 2, ceasefire_active: 3 };

/** Order codes (A_*). Code 0 is unused. `text` is what the JS side is given (fire_coords gets its numbers per step). */
export const ORDERS = [
  ["silence", ""], ["reject_diplomacy", "[ACTION: reject_diplomacy]"], ["hold_fire", "do not fire"],
  ["invalid_order", "xyzzy"], ["harvest"], ["pump_water"], ["craft_ammo"], ["build_harvester"], ["build_tank"],
  ["train_troops"], ["build_city"], ["abm_defense"], ["ground_offensive"], ["diplomacy"], ["move_north"], ["move_south"],
  ["fire"], ["fire_coords", null], ["cut_water"], ["strike_reactor"], ["strike_silo"], ["harden_silo"], ["salvo"],
].map(([kind, text], i) => ({ kind, code: i + 1, text: text === undefined ? `[ACTION: ${kind}]` : text }));
const ORDER = Object.fromEntries(ORDERS.map((o) => [o.kind, o]));
export const MISSILE_ORDERS = ["fire", "fire_coords", "cut_water", "strike_reactor", "strike_silo", "salvo"];
const SINGLE_MISSILE_ORDERS = MISSILE_ORDERS.filter((k) => k !== "salvo");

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
  "fire", "fire_miss", "fire_no_ammo", "fire_no_energy", "fire_no_silo", "fire_abm_intercepted", "fire_laser_intercepted",
  "cut_water", "cut_water_miss", "cut_water_no_ammo", "cut_water_no_energy", "cut_water_no_silo", "cut_water_redundant",
  "cut_water_laser_intercepted", "strike_reactor", "strike_reactor_miss", "strike_reactor_no_ammo", "strike_reactor_no_energy",
  "strike_reactor_no_silo", "strike_reactor_no_target", "strike_reactor_laser_intercepted", "reactor_meltdown",
  // stage 4 and later (codes reserved)
  "strike_silo", "strike_silo_miss", "strike_silo_no_ammo", "strike_silo_no_energy", "strike_silo_no_silo",
  "strike_silo_no_target", "strike_silo_laser_intercepted", "build_silo", "build_silo_denied", "harden_silo",
  "harden_silo_denied", "build_reactor", "build_reactor_denied", "build_wind", "build_wind_denied",
  "build_drones", "build_drones_denied", "drone_strike", "drone_strike_no_drones", "drone_strike_wiped",
  "launch_decoys", "launch_decoys_denied", "build_heavy_tank", "build_heavy_tank_denied", "build_laser", "build_laser_denied",
  ...["salvo", "rocket_barrage", "precision_strike"].flatMap((k) => [k, `${k}_no_ammo`, `${k}_no_ore`, `${k}_no_energy`, `${k}_no_silo`]),
  ...["build_drones", "drone_strike", "launch_decoys", "rocket_barrage", "build_heavy_tank", "build_laser", "precision_strike"].map((k) => `${k}_wrong_tree`),
  // population cap (HT_POP)
  "train_troops_no_population", "build_tank_no_population", "build_heavy_tank_no_population", "build_drones_no_population",
];
const OUTCOME_CODE = Object.fromEntries(OUTCOMES.map((k, i) => [k, i]));
/** `diplomacy` treats the opponent's last action as an attack when it is one of these (the list in the JS). */
const ATTACK_KINDS = ["fire", "cut_water", "ground_offensive", "fire_abm_intercepted", "strike_reactor", "reactor_meltdown", "strike_silo", "salvo"];
/** Outcome kinds of the ported orders that random play must reach. */
export const BASIC_OUTCOMES = [...OUTCOMES.slice(1, OUTCOME_CODE.move + 1), "harden_silo", "harden_silo_denied", "train_troops_no_population", "build_tank_no_population"];
export const MISSILE_OUTCOMES = [
  ...OUTCOMES.slice(OUTCOME_CODE.fire, OUTCOME_CODE.reactor_meltdown + 1),
  ...OUTCOMES.slice(OUTCOME_CODE.strike_silo, OUTCOME_CODE.strike_silo_laser_intercepted + 1),
  "salvo", "salvo_no_ammo", "salvo_no_energy", "salvo_no_silo",
];

/** Per-side state, packed at X[b, side * NP + j]. z and y are floats (two decimals); all others are integers. */
export const SIDE_FIELDS = [
  "h2o", "energy", "hp", "troops", "ore", "irr", "r0s", "r0e", "r1s", "r1e",
  "ss0", "ss1", "ss2", "ss3", "se0", "se1", "se2", "se3", "lch", "einc", "rout",
  "pumps", "cities", "harv", "ammo", "abm", "armed", "tanks", "drones", "z", "y", "stat", "last",
  "sh0", "sh1", "sh2", "sh3", "sk0", "sk1", "sk2", "sk3", "sf0", "sf1", "sf2", "sf3", "sr0", "sr1", "sr2", "sr3",
  "decoys", "st0", "st1", "st2", "heavy", "hdmg",
];
/** Per-game state at X[b, OG + j]. `outcome` / `reward` are the acting side's actionKind code and rawDelta. */
export const GAME_FIELDS = ["rnd", "done", "winner", "defcon", "dipl", "outcome", "reward"];
export const CRATER_FIELDS = ["x", "z", "radius", "depth", "occupied"];
/** City slots (HT_POP.maxCities), after the craters: owner (0 West, 1 East, -1 no city), population, unrest. */
export const CITY_FIELDS = ["owner", "pop", "unrest"];
export const NCY = HT_POP.maxCities;
/** Skyline building slots (static inputs): every map has at most nCitiesMax x perCityMax buildings. */
export const NB = HT_SKYLINE.nCitiesMax * HT_SKYLINE.perCityMax;
const NP = SIDE_FIELDS.length;
const NG = GAME_FIELDS.length;
const OG = 2 * NP;
const OC = OG + NG;
const OY = OC + NC * CRATER_FIELDS.length;
const NX = OY + NCY * CITY_FIELDS.length;
/** Names of the NX state columns, for reports. */
export const X_NAMES = [
  ...SIDE_FIELDS.map((f) => `w.${f}`), ...SIDE_FIELDS.map((f) => `e.${f}`), ...GAME_FIELDS,
  ...Array.from({ length: NC }, (_, i) => CRATER_FIELDS.map((f) => `crater${i}.${f}`)).flat(),
  ...Array.from({ length: NCY }, (_, i) => CITY_FIELDS.map((f) => `city${i}.${f}`)).flat(),
];
const STATIC_FIELDS = [
  { name: "lasers", shape: [2] }, { name: "laser_upkeep", shape: [2] }, { name: "laser_shots", shape: [2] },
  { name: "f_craftOre", shape: [2] }, { name: "f_craftGain", shape: [2] }, { name: "f_magazine", shape: [2] }, { name: "f_tankOre", shape: [2] },
  { name: "f_heavyGain", shape: [2] }, { name: "f_heavyArmor", shape: [2] },
  { name: "f_fireEnergy", shape: [2] }, { name: "f_missileDmg", shape: [2] }, { name: "f_siloHp", shape: [2] }, { name: "f_siloHardHp", shape: [2] }, { name: "f_hardenOre", shape: [2] },
  { name: "base_x", shape: [2] },
  { name: "site_x", shape: [2, 3] }, { name: "site_y", shape: [2, 3] }, { name: "site_z", shape: [2, 3] },
  { name: "sil_x", shape: [2, 3] }, { name: "sil_y", shape: [2, 3] }, { name: "sil_z", shape: [2, 3] },
  { name: "rea_x", shape: [2, 2] }, { name: "rea_y", shape: [2, 2] }, { name: "rea_z", shape: [2, 2] },
  { name: "wind_w0", shape: [] }, { name: "wind_wz0", shape: [] }, { name: "wind_swirl", shape: [] },
  { name: "tseed", shape: [] }, { name: "sea", shape: [] }, { name: "tc0", shape: [] }, { name: "tc1", shape: [] }, { name: "tc2", shape: [] },
  // skyline buildings: centre, half-diagonal (Math.hypot(w, d) / 2, as the JS computes it), city slot (-1 = empty)
  { name: "bx", shape: [NB] }, { name: "bz", shape: [NB] }, { name: "brad", shape: [NB] }, { name: "bcity", shape: [NB] },
];
/**
 * Relative tolerance for state values: |js - sel| <= VALUE_TOL * max(1, |js|, |sel|). This absorbs float64 rounding
 * (e.g. 42.49 vs 42.489999999999995, a few ulps) and nothing else: every state field is a count, an HP/ore/energy value,
 * a code or a coordinate rounded to 0.01 m, so a real rule difference is >= 0.01 and is still caught. Integer JS values
 * additionally require the SEL value to round to the same integer.
 */
export const VALUE_TOL = 1e-9;
export function valuesMatch(js, sel) {
  if (js === sel) return true;
  if (!Number.isFinite(js) || !Number.isFinite(sel)) return false;
  if (Math.abs(js - sel) > VALUE_TOL * Math.max(1, Math.abs(js), Math.abs(sel))) return false;
  return !Number.isInteger(js) || Math.round(sel) === js;
}

/** Float tolerance for the hub wind speed (JS Math.sin vs Accelerate; both float64). */
export const WIND_TOL = 1e-9;

/** A seeded world with every field the ported rules read set at random (see the file header). */
export function randomWorld(rng) {
  const rInt = (lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
  const pick = (xs) => xs[Math.floor(rng() * xs.length)];
  const faction = () => (rng() < 0.5 ? "swarm" : "heavy");
  const w = createHairTriggerWorld(rInt(10000, 99998), { west: faction(), east: faction(), firstSide: rng() < 0.5 ? "west" : "east" });
  const T = (x, z) => sel_terrain_seeded_js(x, z, w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2);
  w.defcon = rInt(1, 5);
  w.diplomatic_state = pick(Object.keys(DIPL_CODE));
  w.last_west_action = pick(["init", "harvest", "diplomacy", "build_city", ...ATTACK_KINDS]);
  w.last_east_action = pick(["init", "harvest", "diplomacy", "build_city", ...ATTACK_KINDS]);
  w.round = rInt(0, 3);
  SIDES.forEach((s, si) => {
    const F = HT_FACTION[w[`${s}_faction`]];
    const sign = si === 0 ? -1 : 1;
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
    w[`${s}_laser_charges`] = w[`${s}_lasers`] ? rInt(0, w[`${s}_lasers`] * F.laserShots) : 0;
    w[`${s}_ammo`] = rng() < 0.15 ? 0 : rInt(1, F.magazine + 1);
    w[`${s}_abm_ammo`] = rInt(0, 3);
    w[`${s}_abm_armed`] = rng() < 0.4;
    w[`${s}_tanks`] = rInt(0, 9);
    w[`${s}_drones`] = F.droneOre ? rInt(0, F.maxDrones) : 0;
    w[`${s}_decoys`] = F.decoyOre ? (rng() < 0.5 ? 0 : rInt(1, F.maxDecoys)) : 0;
    w[`${s}_stationary_turns`] = rInt(0, 3);
    w[`${s}_z`] = Number((rng() * 280 - 140).toFixed(2));
    w[`${s}_y`] = Number(T(w[`${s}_x`], w[`${s}_z`]).toFixed(2));
    // Structure sites: random on the own half, often near the base or the own pump so warheads reach them.
    const pumpX = sign * 455;
    const pumpZ = sign * 135;
    const site = () => {
      const r = rng();
      const [cx, cz] = r < 0.35 ? [w[`${s}_x`], w[`${s}_z`]] : (r < 0.6 ? [pumpX, pumpZ] : [sign * (HT_PLACE.minAbsX + rng() * (HT_PLACE.maxAbsX - HT_PLACE.minAbsX)), (rng() * 2 - 1) * HT_PLACE.maxAbsZ]);
      const x = r < 0.6 ? cx + rng() * 50 - 25 : cx;
      const z = r < 0.6 ? cz + rng() * 50 - 25 : cz;
      return { x, y: T(x, z), z };
    };
    w[`${s}_reactor_slots`] = Array.from({ length: HT_POWER.maxReactors }, () => {
      const r = rng();
      if (r < 0.35) return null;
      if (r < 0.6) return { state: "building", eta: rInt(1, HT_POWER.reactorBuildRounds) };
      return { state: r < 0.85 ? "online" : "scrammed" };
    });
    w.power_sites[SIDE_KEYS[si]].reactors = [site(), site()];
    const silo = (main) => {
      const hard = rng() < 0.3;
      const max = hard ? F.siloHardHp : F.siloHp;
      const r = rng();
      const state = main ? (r < 0.8 ? "online" : "destroyed") : (r < 0.3 ? "building" : (r < 0.85 ? "online" : "destroyed"));
      return { state, ...(state === "building" ? { eta: rInt(1, HT_SILO.buildRounds) } : {}), hits: rInt(0, max - 1), hard,
        fired: rng() < 0.5 ? -1 : rInt(0, w.round), revealed: main || rng() < 0.5 };
    };
    w[`${s}_silos`] = [silo(true), ...Array.from({ length: HT_SILO.maxSilos - 1 }, () => (rng() < 0.4 ? null : silo(false)))];
    w.silo_sites[SIDE_KEYS[si]] = [site(), site(), site()];
    const slots = [];
    for (let i = 0; i < HT_POWER.maxWindTurbines; i++) {
      const r = rng();
      slots.push(r < 0.3 ? null : (r < 0.85 ? "standing" : "ruin"));
      w.power_sites[SIDE_KEYS[si]].turbines[i] = site();
    }
    w[`${s}_wind_slots`] = slots;
    w[`${s}_wind_turbines`] = slots.filter((q) => q === "standing").length;
  });
  // Craters near the bases and pumps (they change the ground the warheads meet).
  const nc = rInt(0, NC);
  for (let i = 0; i < nc; i++) {
    const kind = rInt(0, 3);
    const [cx, cz] = pick([[w.twin_x, w.twin_z], [w.lily_x, w.lily_z], [455, 135], [-455, -135]]);
    w.craters.push({ x: cx + rng() * 60 - 30, y: 0, z: cz + rng() * 60 - 30, radius: [4.6, 8.5, 10.5, 16][kind], depth: [2.4, 3.2, 4.0, 5.5][kind] });
  }
  // Cities: about half of them moved next to a base or a pump (whole city, buildings keep their layout) so warheads
  // land on and near them; random owner, population and unrest (so the unit cap binds and cities defect). Drawn from
  // their OWN generator (seeded by the map), so the shared rng, and with it every world and order of a given seed,
  // is the same as before the city rules existed.
  const crng = mulberry32((w.terrain_seed * 7919) ^ 0x5c17);
  const cInt = (lo, hi) => lo + Math.floor(crng() * (hi - lo + 1));
  for (const c of w.cities) {
    if (crng() < 0.5) {
      const [tx, tz] = [[w.twin_x, w.twin_z], [w.lily_x, w.lily_z], [455, 135], [-455, -135]][Math.floor(crng() * 4)];
      const dx = tx + crng() * 120 - 60 - c.x;
      const dz = tz + crng() * 120 - 60 - c.z;
      for (const b of w.skyline) if (b.city === c.id) { b.x = Number((b.x + dx).toFixed(2)); b.z = Number((b.z + dz).toFixed(2)); }
      c.x = Number((c.x + dx).toFixed(2));
      c.z = Number((c.z + dz).toFixed(2));
    }
    c.owner = crng() < 0.5 ? "west" : "east";
    c.pop = cInt(0, c.pop0);
    c.unrest = crng() < 0.3 ? cInt(HT_POP.defectAt - 15, HT_POP.unrestMax) : cInt(0, HT_POP.unrestMax);
  }
  // Heavy tanks (HT_TANK_LOSS): a HEAVY side gets 1-3 of them (each worth heavyTankGain tank-equivalents) in about half
  // the games, half of those with no regular tanks left (so hits reach the heavy armour), and 0..armour-1 hits of
  // damage already on the front one. Own generator, like the
  // cities, so existing seeds keep their orders.
  const hrng = mulberry32((w.terrain_seed * 104729) ^ 0x7a11);
  SIDES.forEach((s) => {
    const F = HT_FACTION[w[`${s}_faction`]];
    const h = F.heavyTankGain && hrng() < 0.5 ? 1 + Math.floor(hrng() * 3) : 0;
    w[`${s}_heavy_tanks`] = h;
    if (h) w[`${s}_tanks`] = (hrng() < 0.5 ? 0 : w[`${s}_tanks`]) + h * F.heavyTankGain;
    if (h) w[`${s}_heavy_damage`] = Math.floor(hrng() * F.heavyTankArmor);
  });
  return w;
}

const code = (table, key, what) => {
  if (!(key in table)) throw new Error(`no ${what} code for '${key}' (add it to sel_rules_diff.mjs)`);
  return table[key];
};

/** One world as the state row X [NX]. `outcome` / `reward` belong to the step, passed in. */
export function encodeState(w, outcome = 0, reward = 0) {
  const X = new Float64Array(NX);
  SIDES.forEach((s, si) => {
    const rslot = (i) => (w[`${s}_reactor_slots`] || [])[i] || null;
    const rawSilos = Array.isArray(w[`${s}_silos`]) ? w[`${s}_silos`] : [];
    // as _htSilos normalises them: slot 0 always exists and is always revealed
    const silo = (i) => (i === 0 ? { state: "online", hits: 0, hard: false, fired: -1, ...(rawSilos[0] || {}), revealed: true } : rawSilos[i] || null);
    // as _htTurbineSlots reads them
    const n = Math.max(0, Math.min(HT_POWER.maxWindTurbines, w[`${s}_wind_turbines`] ?? 0));
    const raw = w[`${s}_wind_slots`];
    const tslots = Array.isArray(raw) && raw.filter((x) => x === "standing").length === n ? raw : Array.from({ length: 3 }, (_, i) => (i < n ? "standing" : null));
    const v = {
      h2o: w[`${s}_water`], energy: w[`${s}_energy`], hp: w[`${s}_hp`], troops: w[`${s}_troops`], ore: w[`${s}_resources`],
      irr: w[`${s}_irradiated`], lch: w[`${s}_laser_charges`], einc: w[`${s}_energy_income`], rout: w[`${s}_reactor_output`],
      pumps: w[`${s}_water_pumps`], cities: w[`${s}_cities`], harv: w[`${s}_harvesters`], ammo: w[`${s}_ammo`],
      abm: w[`${s}_abm_ammo`], armed: w[`${s}_abm_armed`] ? 1 : 0, tanks: w[`${s}_tanks`], drones: w[`${s}_drones`],
      z: w[`${s}_z`], y: w[`${s}_y`], stat: w[`${s}_stationary_turns`], decoys: w[`${s}_decoys`] ?? 0, heavy: w[`${s}_heavy_tanks`] ?? 0, hdmg: w[`${s}_heavy_damage`] ?? 0,
      last: code(OUTCOME_CODE, si === 0 ? w.last_west_action : w.last_east_action, "outcome"),
    };
    for (let i = 0; i < 2; i++) {
      const q = rslot(i);
      v[`r${i}s`] = q ? REACTOR_CODE[q.state] : 0;
      v[`r${i}e`] = q && q.state === "building" ? q.eta : 0;
    }
    for (let i = 0; i < 4; i++) {
      const q = silo(i);
      v[`ss${i}`] = q ? SILO_CODE[q.state] : 0;
      v[`se${i}`] = q && q.state === "building" ? q.eta : 0;
      v[`sh${i}`] = q ? (q.hits ?? 0) : 0;
      v[`sk${i}`] = q && q.hard ? 1 : 0;
      v[`sf${i}`] = q ? (q.fired ?? -1) : -1;
      v[`sr${i}`] = q && q.revealed ? 1 : 0;
    }
    for (let i = 0; i < 3; i++) v[`st${i}`] = tslots[i] === "standing" ? 1 : 0;
    SIDE_FIELDS.forEach((f, j) => {
      if (v[f] === undefined || Number.isNaN(v[f])) throw new Error(`state field ${f} of ${s} is ${v[f]}`);
      X[si * NP + j] = v[f];
    });
  });
  const g = {
    rnd: w.round, done: w.done ? 1 : 0, winner: WINNER_CODE[w.winner] ?? 0, defcon: w.defcon,
    dipl: code(DIPL_CODE, w.diplomatic_state, "diplomatic_state"), outcome, reward,
  };
  GAME_FIELDS.forEach((f, j) => { X[OG + j] = g[f]; });
  X.set(encodeCraters(w.craters || []), OC);
  const cities = Array.isArray(w.cities) ? w.cities : [];
  if (cities.length > NCY) throw new Error(`${cities.length} cities > ${NCY} slots`);
  for (let i = 0; i < NCY; i++) {
    const c = cities[i];
    X[OY + 3 * i] = c ? (c.owner === "west" ? 0 : 1) : -1;
    X[OY + 3 * i + 1] = c ? c.pop : 0;
    X[OY + 3 * i + 2] = c ? c.unrest : 0;
  }
  return X;
}

function encodeStatic(w) {
  const side = (f) => SIDES.map(f);
  const slots = (n, f) => SIDES.flatMap((s, si) => Array.from({ length: n }, (_, i) => f(s, si, i)));
  const F = (s) => HT_FACTION[w[`${s}_faction`]];
  const tsite = (si, i) => w.power_sites[SIDE_KEYS[si]].turbines[i];
  const ssite = (si, i) => w.silo_sites[SIDE_KEYS[si]][i];
  const rsite = (si, i) => w.power_sites[SIDE_KEYS[si]].reactors[i];
  return {
    lasers: side((s) => w[`${s}_lasers`]), laser_upkeep: side((s) => F(s).laserUpkeep ?? 0), laser_shots: side((s) => F(s).laserShots ?? 0),
    f_craftOre: side((s) => F(s).craftOre), f_craftGain: side((s) => F(s).craftGain), f_magazine: side((s) => F(s).magazine),
    f_tankOre: side((s) => F(s).tankOre), f_heavyGain: side((s) => F(s).heavyTankGain ?? 0), f_heavyArmor: side((s) => F(s).heavyTankArmor ?? 1), f_fireEnergy: side((s) => F(s).fireEnergy), f_missileDmg: side((s) => F(s).missileDmg),
    f_siloHp: side((s) => F(s).siloHp), f_siloHardHp: side((s) => F(s).siloHardHp), f_hardenOre: side((s) => F(s).hardenOre), base_x: side((s) => w[`${s}_x`]),
    site_x: slots(3, (s, si, i) => tsite(si, i).x), site_y: slots(3, (s, si, i) => tsite(si, i).y), site_z: slots(3, (s, si, i) => tsite(si, i).z),
    sil_x: slots(3, (s, si, i) => ssite(si, i).x), sil_y: slots(3, (s, si, i) => ssite(si, i).y), sil_z: slots(3, (s, si, i) => ssite(si, i).z),
    rea_x: slots(2, (s, si, i) => rsite(si, i).x), rea_y: slots(2, (s, si, i) => rsite(si, i).y), rea_z: slots(2, (s, si, i) => rsite(si, i).z),
    wind_w0: [w.wind_w0], wind_wz0: [w.wind_wz0], wind_swirl: [w.wind_swirl],
    tseed: [w.terrain_seed], sea: [hairTriggerSeaLevel(w)], tc0: [w.terrain_c0], tc1: [w.terrain_c1], tc2: [w.terrain_c2],
    ...encodeBuildings(w),
  };
}

/** Skyline buildings as NB static slots (padding: far away, city -1). */
function encodeBuildings(w) {
  const sky = w.skyline || [];
  if (sky.length > NB) throw new Error(`${sky.length} buildings > ${NB} slots`);
  const slot = (b) => (w.cities || []).findIndex((c) => c.id === b.city);
  const pad = (f, dflt) => Array.from({ length: NB }, (_, i) => (i < sky.length ? f(sky[i]) : dflt));
  return {
    bx: pad((b) => b.x, 1e6), bz: pad((b) => b.z, 1e6), brad: pad((b) => Math.hypot(b.w, b.d) / 2, 0), bcity: pad(slot, -1),
  };
}

/** The generated header: constants from the JS tables, codes, and the state layout. */
function header(steps, games, rows = HT_SALVO.maxMissiles) {
  const sum = (terms) => terms.join(" + ");
  return [
    "-- GENERATED by src/training/sel_rules_diff.mjs: constants from HT_POWER / HT_DAMAGE / HT_SILO in browser-arena.mjs,",
    "-- order and outcome codes, and the packed state layout.",
    `T = ${steps}`,
    `MAXR = ${HT_MAX_ROUNDS}`,
    ...Object.entries(HT_POWER).filter(([, v]) => typeof v === "number").map(([k, v]) => `P_${k} = ${v}`),
    ...Object.entries(HT_DAMAGE).filter(([, v]) => typeof v === "number").map(([k, v]) => `D_${k} = ${v}`),
    ...Object.entries(HT_SILO).filter(([, v]) => typeof v === "number").map(([k, v]) => `HS_${k} = ${v}`),
    ...Object.entries(HT_ACCURACY).map(([k, v]) => `ACC_${k} = ${v}`),
    ...Object.entries(HT_POP).filter(([, v]) => typeof v === "number").map(([k, v]) => `PO_${k} = ${v}`),
    ...Object.entries(HT_TANK_LOSS).map(([k, v]) => `TL_${k} = ${v}`),
    `NCY = ${NCY}`,
    `NB = ${NB}`,
    ...ORDERS.map((o) => `A_${o.kind} = ${o.code}`),
    ...OUTCOMES.map((k, i) => `O_${k} = ${i}`),
    `isatk(c) = ${ATTACK_KINDS.map((k) => `(c = O_${k})`).join(" + ")}`,
    ...SIDE_FIELDS.map((f, j) => `F_${f} = ${j}`),
    ...GAME_FIELDS.map((f, j) => `F_${f} = ${j}`),
    ...SIDE_FIELDS.map((f, j) => `p_${f}(X)[b, s: 0..1] = X[b, s * ${NP} + ${j}]`),
    ...GAME_FIELDS.map((f, j) => `g_${f}(X)[b] = X[b, ${OG + j}]`),
    `putP(v, j0)[b, m: 0..${NX - 1}] = (m = j0) * v[b, 0] + (m = ${NP} + j0) * v[b, 1]`,
    `setP(X, j0, v)[b, m: 0..${NX - 1}] = select(m = j0, v[b, 0], select(m = ${NP} + j0, v[b, 1], X[b, m]))`,
    `putG(v, j0)[b, m: 0..${NX - 1}] = (m = ${OG} + j0) * v[b]`,
    `crs(X)[b, i: 0..${NC - 1}, f: 0..4] = X[b, ${OC} + 5 * i + f]`,
    `setC(X, C)[b, m: 0..${NX - 1}] = select(m < ${OC}, X[b, m], select(m < ${OY}, ${sum(Array.from({ length: NC * 5 }, (_, q) => `(m = ${OC + q}) * C[b, ${Math.floor(q / 5)}, ${q % 5}]`))}, X[b, m]))`,
    // city slots: owner, pop, unrest
    `cys(X)[b, c: 0..${NCY - 1}, f: 0..2] = X[b, ${OY} + 3 * c + f]`,
    `setY(X, Y)[b, m: 0..${NX - 1}] = select(m < ${OY}, X[b, m], ${sum(Array.from({ length: NCY * 3 }, (_, q) => `(m = ${OY + q}) * Y[b, ${Math.floor(q / 3)}, ${q % 3}]`))})`,
    // [...slice(-14), new]: slot i takes slot i + 1, the last slot takes the new crater (when `on`).
    `crpush(C, on, cx, cz, r, d)[b, i: 0..${NC - 1}, f: 0..4] = select(on[b] > 0, ${sum(Array.from({ length: NC - 1 }, (_, i) => `(i = ${i}) * C[b, ${i + 1}, f]`))} + (i = ${NC - 1}) * ((f = 0) * cx[b] + (f = 1) * cz[b] + (f = 2) * r[b] + (f = 3) * d[b] + (f = 4)), C[b, i, f])`,
    "MZ(X)[b, j: 0..5] = 0 * X[b, 0]",
    // the missile batch: row b * SM + k is missile k of game b (SM = rows per game, MAXMIS = HT_SALVO.maxMissiles)
    `MAXMIS = ${HT_SALVO.maxMissiles}`,
    `SM = ${rows}`,
    `exR(RW, c)[m: 0..${games * rows - 1}] = RW[floor(m / ${rows}), mod(m, ${rows}), c]`,
    `exW(W)[m: 0..${games * rows - 1}, j: 0..7] = W[floor(m / ${rows}), j]`,
    `exC(C)[m: 0..${games * rows - 1}, i: 0..${NC - 1}, f: 0..4] = C[floor(m / ${rows}), i, f]`,
    `fold8(MN)[b: 0..${games - 1}, k: 0..${rows - 1}, j: 0..7] = MN[${rows} * b + k, j]`,
    hatDefinition(),
    "",
  ].join("\n");
}

/** The header and the SEL rule files, without a recurrence (other checks add their own targets). */
export function buildRulesLibrary(steps = 1, games = 1, rows = HT_SALVO.maxMissiles) {
  return [
    header(steps, games, rows),
    readFileSync(join(SEL_DIR, "hair_trigger_ballistics.sel"), "utf8"),
    readFileSync(join(SEL_DIR, "hair_trigger_aim.sel"), "utf8"),
    readFileSync(join(SEL_DIR, "hair_trigger_rules.sel"), "utf8"),
  ].join("\n");
}

/** The program sel2metal runs. mode: "full" | "nomissile" | "economy". */
export function buildRulesProgram(steps, mode = "full", games = 1, rows = HT_SALVO.maxMissiles) {
  const rec = {
    full: "X[t: 0..T] = step(X[t-1], phase[t], act[t], actor[t], second[t], EX[t])",
    nomissile: "X[t: 0..T] = select(phase[t] = 0, econX(X[t-1]), ordM(select(phase[t] = 1, econX(X[t-1]), X[t-1]), bs(act[t]), mine(actor[t]), second[t], MZ(X[t-1])))",
    economy: "X[t: 0..T] = econX(X[t-1])",
  }[mode];
  return [
    buildRulesLibrary(steps, games, rows),
    "-- GENERATED: the game",
    rec,
    "X[0] = X_0",
    "",
  ].join("\n");
}

/** Text for an explicit-coordinate fire order, and the numbers SEL gets. */
function fireCoords(rng, w, side) {
  const me = side === "west" ? "twin" : "lily";
  const opp = side === "west" ? "lily" : "twin";
  const el = Math.round(15 + rng() * 55);
  const spd = Math.round(60 + rng() * 160);
  const hasAz = rng() < 0.6;
  const bearing = (Math.atan2(w[`${opp}_z`] - w[`${me}_z`], w[`${opp}_x`] - w[`${me}_x`]) * 180) / Math.PI;
  const az = Math.round(bearing + rng() * 20 - 10);
  const text = hasAz ? `fire angle ${el} azimuth ${az} power ${spd}` : `fire angle ${el} power ${spd}`;
  const p = parseHairTriggerOrder(text);
  if (p.kind !== "fire" || !p.explicitCoords || p.explicitCoords.el !== el || p.explicitCoords.spd !== spd || p.explicitCoords.az !== (hasAz ? az : null)) {
    throw new Error(`order text ${JSON.stringify(text)} parses as ${JSON.stringify(p)}`);
  }
  return { text, ex: [el, hasAz ? az : 0, hasAz ? 1 : 0, spd] };
}

/** How much the city rules did in the JS run: defections (owner changes), population lost, unrest rises. */
function cityTally(jsX, T1, B) {
  const t = { ownerChanges: 0, popLost: 0, unrestRises: 0 };
  for (let s = 1; s < T1; s++) {
    for (let b = 0; b < B; b++) {
      for (let i = 0; i < NCY; i++) {
        const k0 = ((s - 1) * B + b) * NX + OY + 3 * i;
        const k1 = (s * B + b) * NX + OY + 3 * i;
        if (jsX[k0] < 0) continue;
        if (jsX[k1] !== jsX[k0]) t.ownerChanges += 1;
        if (jsX[k1 + 1] < jsX[k0 + 1]) t.popLost += 1;
        if (jsX[k1 + 2] > jsX[k0 + 2]) t.unrestRises += 1;
      }
    }
  }
  return t;
}

/** Per-missile results of a salvo, read from the JS verdict ("3 missiles from 2 silos ... -> 1 base hit, 2 intercepted, ..."). */
const SALVO_PARTS = [["base", /(\d+) base hits?/], ["abm", /(\d+) intercepted/], ["laser", /(\d+) lasered/], ["decoyed", /(\d+) interceptors? wasted on decoys/],
  ["silo_hit", /(\d+) silo hits?/], ["silo_killed", /\((\d+) destroyed\)/], ["meltdown", /(\d+) reactor meltdown/], ["reactor", /(\d+) reactor destroyed/],
  ["turbine", /(\d+) turbine destroyed/], ["miss", /(\d+) missed/], ["missiles", /: (\d+) missiles from/]];
function countSalvo(t, verdict) {
  t.salvos += 1;
  for (const [k, re] of SALVO_PARTS) {
    const m = re.exec(verdict);
    if (m) t[k] = (t[k] || 0) + Number(m[1]);
  }
}

/**
 * Play `games` random games for `rounds` rounds in JS and in SEL and compare after every step.
 * mode: "full" (all orders), "nomissile" (basic orders only) or "economy" (the tick alone).
 */
export function runRulesDiff({ games = 40, rounds = 8, seed = 1, backend = "cpu", sel2metal, mode = "full", keepDir = false, mutateProgram = null, seaLevel = null, salvoShare = null } = {}) {
  const rng = mulberry32(seed);
  const B = games;
  const perRound = mode === "economy" ? 1 : 2;
  const T = rounds * perRound;
  const T1 = T + 1;
  const jsX = new Float64Array(T1 * B * NX);
  const phase = new Float64Array(T1);
  const actor = new Float64Array(T1 * B);
  const act = new Float64Array(T1 * B);
  const second = new Float64Array(T1 * B);
  const EX = new Float64Array(T1 * B * 4);
  const texts = new Array(T1 * B).fill(null);
  for (let t = 1; t <= T; t++) phase[t] = mode === "economy" ? 0 : 1 + ((t - 1) % 2);
  const stat = Object.fromEntries(STATIC_FIELDS.map((f) => [f.name, new Float64Array(B * f.shape.reduce((a, c) => a * c, 1))]));
  const jsHub = new Float64Array(B * 6);
  const salvoTally = { salvos: 0 };
  // tank losses in the JS run (HT_TANK_LOSS): per order kind, the side-steps where tanks fell, tank-equivalents and heavy tanks lost
  const tankTally = { sideSteps: 0, tanks: 0, heavy: 0, byOrder: {} };
  let salvoRows = HT_SALVO.maxMissiles;
  const coverage = {};
  // with salvoShare set, salvos come only from the missile draw (salvoShare 0: none)
  const pool = ORDERS.filter((o) => (mode === "full" || !MISSILE_ORDERS.includes(o.kind)) && !(salvoShare !== null && o.kind === "salvo"));
  for (const o of pool) {
    if (o.text === null) continue;
    const k = parseHairTriggerOrder(o.text).kind;
    if (k !== o.kind) throw new Error(`order text ${JSON.stringify(o.text)} parses as ${k}, not ${o.kind}`);
  }

  const worlds = [];
  for (let b = 0; b < B; b++) {
    const w = randomWorld(rng);
    if (seaLevel !== null) w.sea_level = seaLevel; // e.g. a high sea, so shrapnel lands on water
    worlds.push(w);
    const st = encodeStatic(w);
    for (const f of STATIC_FIELDS) stat[f.name].set(st[f.name], b * f.shape.reduce((a, c) => a * c, 1));
    SIDES.forEach((s, si) => {
      for (let i = 0; i < 3; i++) jsHub[b * 6 + si * 3 + i] = hairTriggerTurbineWindSpeed(w, w.power_sites[SIDE_KEYS[si]].turbines[i]);
    });
    jsX.set(encodeState(w), b * NX);
    for (let t = 1; t <= T; t++) {
      if (phase[t] === 0) continue;
      const firstSide = w.first_side === "east" ? 1 : 0;
      actor[t * B + b] = phase[t] === 1 ? firstSide : 1 - firstSide;
      second[t * B + b] = phase[t] === 2 ? 1 : 0;
      // missiles are drawn more often (they are what this stage tests)
      // salvoShare: the share of missile draws that are salvos, the rest uniform over the other missile orders
      // (default null: uniform over MISSILE_ORDERS, salvo included; 0: no salvos)
      const missile = () => {
        if (salvoShare === null) return ORDER[MISSILE_ORDERS[Math.floor(rng() * MISSILE_ORDERS.length)]];
        if (rng() < salvoShare) return ORDER.salvo;
        return ORDER[SINGLE_MISSILE_ORDERS[Math.floor(rng() * SINGLE_MISSILE_ORDERS.length)]];
      };
      const o = mode === "full" && rng() < 0.5 ? missile() : pool[Math.floor(rng() * pool.length)];
      act[t * B + b] = o.code;
    }
  }
  const t0 = performance.now();
  for (let b = 0; b < B; b++) {
    const w = worlds[b];
    for (let t = 1; t <= T; t++) {
      if (phase[t] === 0 || phase[t] === 1) advanceHairTriggerRoundEconomy(w);
      if (phase[t] === 0) {
        jsX.set(encodeState(w), (t * B + b) * NX);
        continue;
      }
      const o = ORDERS[act[t * B + b] - 1];
      const side = actor[t * B + b] === 0 ? "west" : "east";
      let text = o.text;
      if (o.kind === "fire_coords") {
        const fc = fireCoords(rng, w, side);
        text = fc.text;
        EX.set(fc.ex, (t * B + b) * 4);
      }
      texts[t * B + b] = text;
      const tk0 = SIDES.map((s) => [w[`${s}_tanks`], w[`${s}_heavy_tanks`] ?? 0]);
      const res = executeHairTriggerSideAction(w, side, text);
      SIDES.forEach((s, si) => {
        const dT = tk0[si][0] - w[`${s}_tanks`];
        if (dT <= 0) return;
        tankTally.sideSteps += 1;
        tankTally.tanks += dT;
        tankTally.heavy += tk0[si][1] - (w[`${s}_heavy_tanks`] ?? 0);
        tankTally.byOrder[o.kind] = (tankTally.byOrder[o.kind] || 0) + 1;
      });
      const oc = code(OUTCOME_CODE, res.actionKind, "outcome");
      coverage[res.actionKind] = (coverage[res.actionKind] || 0) + 1;
      if (res.actionKind === "salvo") countSalvo(salvoTally, res.verdict);
      jsX.set(encodeState(w, oc, res.rawDelta), (t * B + b) * NX);
    }
  }
  const jsMs = performance.now() - t0; // includes encoding the state after every step

  const dir = mkdtempSync(join(tmpdir(), "ht-sel-diff-"));
  try {
    const inputs = {
      X_0: { data: jsX.subarray(0, B * NX), shape: [B, NX] },
      phase: { data: phase, shape: [T1] }, actor: { data: actor, shape: [T1, B] }, act: { data: act, shape: [T1, B] },
      second: { data: second, shape: [T1, B] }, EX: { data: EX, shape: [T1, B, 4] },
    };
    for (const f of STATIC_FIELDS) inputs[f.name] = { data: stat[f.name], shape: [B, ...f.shape] };
    writeNpz(join(dir, "in.npz"), inputs);
    // Missile rows per game: every row costs an aim solve per step. The full HT_SALVO.maxMissiles when a salvo is
    // drawn; otherwise 1, which plays every other order exactly (they use row 0 only).
    const anySalvo = act.some((c) => c === ORDER.salvo.code);
    salvoRows = anySalvo ? HT_SALVO.maxMissiles : 1;
    const program = buildRulesProgram(T, mode, B, salvoRows);
    writeFileSync(join(dir, "rules.sel"), mutateProgram ? mutateProgram(program) : program);
    const t1 = performance.now();
    execFileSync(sel2metal, ["run", join(dir, "rules.sel"), "X", "--data", join(dir, "in.npz"), "--backend", backend, "--out", join(dir, "out.npz")],
      { stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 28 });
    const selMs = performance.now() - t1; // whole process: parse, lower, run, write the .npz
    const sel = readNpz(join(dir, "out.npz")).X;
    if (!sel || sel.shape.join() !== [T1, B, NX].join()) throw new Error(`SEL output 'X' has shape [${sel?.shape}] (wanted [${[T1, B, NX]}])`);
    // hub wind speed, from a second tiny program (not part of X)
    writeFileSync(join(dir, "hub.sel"), `${program}\nHUB = hub_speed\n`);
    execFileSync(sel2metal, ["run", join(dir, "hub.sel"), "HUB", "--data", join(dir, "in.npz"), "--backend", backend, "--out", join(dir, "hub.npz")], { stdio: ["ignore", "pipe", "pipe"] });
    const hub = readNpz(join(dir, "hub.npz")).HUB.data;

    const field = (m) => (m < OG ? SIDE_FIELDS[m % NP] : (m < OC ? GAME_FIELDS[m - OG] : (m < OY ? `crater.${CRATER_FIELDS[(m - OC) % 5]}` : `city.${CITY_FIELDS[(m - OY) % 3]}`)));
    const perField = {};
    const examples = [];
    let compared = 0;
    let mismatches = 0;
    for (let t = 0; t < T1; t++) {
      for (let b = 0; b < B; b++) {
        for (let m = 0; m < NX; m++) {
          const k = (t * B + b) * NX + m;
          const f = field(m);
          perField[f] ??= { compared: 0, mismatches: 0 };
          perField[f].compared += 1;
          compared += 1;
          // Object.is would call -0 and 0 different; SEL can produce -0 from masked arithmetic. Compare by value,
          // within VALUE_TOL (float64 rounding of e.g. k / 100 differs between JS and some sel2metal builds).
          if (valuesMatch(jsX[k], sel.data[k])) continue;
          perField[f].mismatches += 1;
          mismatches += 1;
          if (examples.length < 12) {
            examples.push({ column: X_NAMES[m], step: t, phase: phase[t], game: b, order: phase[t] ? ORDERS[act[t * B + b] - 1].kind : "economy",
              text: texts[t * B + b], actor: phase[t] ? actor[t * B + b] : null, js: jsX[k], sel: sel.data[k] });
          }
        }
      }
    }
    let windMaxAbsDiff = 0;
    for (let k = 0; k < jsHub.length; k++) windMaxAbsDiff = Math.max(windMaxAbsDiff, Math.abs(jsHub[k] - hub[k]));
    return { games, rounds, steps: T, mode, backend, compared, mismatches, perField, examples, coverage, salvoTally, tankTally, salvoRows, windMaxAbsDiff, jsMs, selMs, js: jsX, NX, OG, OY, cityTally: cityTally(jsX, T1, B), dir: keepDir ? dir : null };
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
  const backend = opt("backend", "cpu");
  const divProblem = backend === "cpu" ? checkExactDivision(sel2metal) : null;
  if (divProblem) {
    console.error(`${divProblem}\nNothing was compared.`);
    process.exit(2);
  }
  const mode = args.includes("--economy-only") ? "economy" : (args.includes("--no-missiles") ? "nomissile" : "full");
  let r;
  try {
    const share = opt("salvo-share", null);
    r = runRulesDiff({ games: Number(opt("games", 40)), rounds: Number(opt("rounds", 8)), seed: Number(opt("seed", 1)), backend, sel2metal, mode, keepDir: args.includes("--keep"), salvoShare: share === null ? null : Number(share) });
  } catch (err) {
    console.error(`run failed: ${err.message}\n${err.stderr ? err.stderr.toString() : ""}`);
    process.exit(2);
  }
  console.log(`JS vs SEL (${sel2metal}, backend ${r.backend}, mode ${r.mode}): ${r.games} random games x ${r.rounds} rounds = ${r.steps} steps each`);
  for (const [name, f] of Object.entries(r.perField)) if (f.mismatches) console.log(`  ${name.padEnd(16)} ${String(f.mismatches).padStart(8)} / ${f.compared} differ`);
  console.log(`  hub wind speed max |JS - SEL| = ${r.windMaxAbsDiff.toExponential(2)} m/s (tolerance ${WIND_TOL})`);
  console.log(`TOTAL: ${r.mismatches} of ${r.compared} values differ (${Object.keys(r.perField).length} kinds of field).`);
  for (const e of r.examples) console.log(`  e.g. ${JSON.stringify(e)}`);
  if (r.mode !== "economy") {
    const want = r.mode === "full" ? [...BASIC_OUTCOMES, ...MISSILE_OUTCOMES] : BASIC_OUTCOMES;
    const missing = want.filter((k) => !r.coverage[k]);
    console.log(`Outcome coverage (JS side): ${Object.entries(r.coverage).sort((a, c) => c[1] - a[1]).map(([k, n]) => `${k}=${n}`).join(" ")}`);
    console.log(missing.length ? `NOT REACHED: ${missing.join(" ")}` : `All ${want.length} outcome kinds of the ported orders were reached.`);
  }
  console.log(`Cities (JS side, slot-steps): ${r.cityTally.ownerChanges} owner changes (defections), ${r.cityTally.popLost} population losses, ${r.cityTally.unrestRises} unrest rises.`);
  console.log(`Tank losses (JS side): ${r.tankTally.sideSteps} side-steps, ${r.tankTally.tanks} tank-equivalents, ${r.tankTally.heavy} heavy tanks; by order: ${JSON.stringify(r.tankTally.byOrder)}`);
  console.log(`Missile rows per game in the SEL program: ${r.salvoRows}${r.salvoRows === 1 ? " (no salvo drawn: every order but salvo uses row 0 only)" : ""}`);
  if (r.salvoTally.salvos) console.log(`Salvo missiles (JS verdicts, ${r.salvoTally.salvos} salvos): ${Object.entries(r.salvoTally).filter(([k]) => k !== "salvos").map(([k, n]) => `${k}=${n}`).join(" ")}`);
  console.log(`Time (not a like-for-like benchmark): JS ${r.jsMs.toFixed(0)} ms incl. state encoding; sel2metal process ${r.selMs.toFixed(0)} ms incl. compile and file I/O.`);
  if (r.dir) console.log(`Kept ${r.dir}`);
  process.exit(r.mismatches || r.windMaxAbsDiff > WIND_TOL ? 1 : 0);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();

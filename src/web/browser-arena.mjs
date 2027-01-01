/**
 * Pure-Browser Multi-Game Arena, Embodied `🫡 Simon Says Body` Trainer, Zork I, Timed Corpora,
 * `⚡ Zip`, and `🚀 Train All` Curriculum (`web/browser-arena.mjs`).
 *
 * Runs 100% client-side in the browser against `KinderaBrowserEngine` with:
 *   - Embodied Proprioceptive `simon_says_body` ("Simon says raise your right hand!" vs motor-inhibition traps!)
 *     driving live 3D VRM humanoid bone postures (`gesture` field in body stream)!
 *   - Progressive Sliding-Scale Elo (`0%` spoken penalties from `800..1050` Elo -> linear ramp `1050..1300`,
 *     unconditional `-45` silence foul, partial credit).
 *   - All 35 game & corpus modes in Kindera's searchable picker + `1,000+ games/sec` headless `⚡ Zip`.
 */

import { sel_terrain_seeded_js, sel_terrain_js, sel_wx_js, sel_wy_js, sel_wz_js } from "../../files/avatar/sel_ballistics_webgl.js";

export function integratePureSel3dArc(
  sx, sy, sz, elDeg, azDeg, speed, w0, wz0, swirl, craters = [],
  terrainSeed = 0, terrainC0 = 1, terrainC1 = 1, terrainC2 = 0,
) {
  const el = (elDeg * Math.PI) / 180;
  const az = (azDeg * Math.PI) / 180;
  let px = sx, py = sy, pz = sz;
  let vx = speed * Math.cos(el) * Math.cos(az);
  let vy = speed * Math.sin(el);
  let vz = speed * Math.cos(el) * Math.sin(az);
  // Exact `.sel` specification constants (`H = 440, dt = 0.058, drag = 0.036, g = 9.81`)
  const H = 440, dt = 0.058, drag = 0.036, g = 9.81;
  const pts = [[Number(px.toFixed(2)), Number(py.toFixed(2)), Number(pz.toFixed(2))]];
  const hAt = (xq, zq) => {
    let h = terrainSeed
      ? sel_terrain_seeded_js(xq, zq, terrainSeed, terrainC0, terrainC1, terrainC2)
      : sel_terrain_js(xq, zq);
    for (const cr of craters) {
      const d2 = (xq - cr.x) ** 2 + (zq - cr.z) ** 2;
      const r2 = Math.max(0.5, cr.radius ** 2);
      if (d2 < r2 * 4.0) h -= cr.depth * Math.exp(-d2 / (0.65 * r2));
    }
    return h;
  };
  for (let t = 1; t <= H; t++) {
    const wx = sel_wx_js(px, py, pz, w0, wz0, swirl);
    const wy = sel_wy_js(px, py, pz, w0, wz0, swirl);
    const wz = sel_wz_js(px, py, pz, w0, wz0, swirl);
    px += vx * dt; py += vy * dt; pz += vz * dt;
    vx += drag * (wx - vx) * dt;
    vy += (-g + drag * (wy - vy)) * dt;
    vz += drag * (wz - vz) * dt;
    const gh = hAt(px, pz);
    if (t % 4 === 0 || py <= gh) pts.push([Number(px.toFixed(2)), Number(Math.max(gh, py).toFixed(2)), Number(pz.toFixed(2))]);
    if (t > 6 && py <= gh) return { pts, hit: [Number(px.toFixed(2)), Number(gh.toFixed(2)), Number(pz.toFixed(2))] };
  }
  return { pts, hit: pts[pts.length - 1] };
}

/**
 * Minimize `.sel` `aim = @[u: [3]] ||p(T) - target||^2 + 0.00045 * speed^2` across the 3D wind field
 * using multi-start coarse grid + Nelder-Mead / coordinate gradient refinement so ballistic launches
 * genuinely compensate for altitude-sheared 3D valley winds (`wx, wy, wz`) and drag!
 */
/**
 * Integrate post-intercept ABM warhead shrapnel fragments through the 3D Selection Calculus wind field
 * (`sel_wind_wx/wy/wz_js`) down to terrain impact and tally realistic downwind collateral damage!
 */
export function simulateAbmInterceptShrapnelFallout(
  arcPts,
  interceptFrac = 0.62,
  {
    windW0 = 0,
    windWz0 = 0,
    windSwirl = 1.5,
    seed = 42137,
    c0 = 1.0,
    c1 = 1.0,
    c2 = 0.0,
    defenderX = 580,
    defenderZ = 0,
    fragmentCount = 24,
    seaLevel = -8.5,
  } = {},
) {
  if (!Array.isArray(arcPts) || arcPts.length < 3) {
    return { breakupPt: [0, 0, 0], impacts: [], collateralHp: 0, citiesDamaged: 0, unitsDamaged: 0 };
  }
  const idx = Math.max(1, Math.min(arcPts.length - 2, Math.floor(interceptFrac * (arcPts.length - 1))));
  const pPrev = arcPts[idx - 1];
  const pHit = arcPts[idx];
  const pNext = arcPts[idx + 1];
  const tx = pNext[0] - pPrev[0];
  const ty = pNext[1] - pPrev[1];
  const tz = pNext[2] - pPrev[2];
  const tNorm = Math.max(1e-4, Math.hypot(tx, ty, tz));
  const fx = tx / tNorm, fy = ty / tNorm, fz = tz / tNorm;

  const impacts = [];
  let nearDefenderHits = 0;
  let midValleyHits = 0;
  const dt = 0.08;
  for (let i = 0; i < fragmentCount; i++) {
    const heavy = i < 4;
    const az = (i / fragmentCount) * Math.PI * 2 + ((i * 2654435761) % 100) * 0.006;
    const radialSpd = heavy ? 12.0 + (i % 5) * 3.0 : 18.0 + (i % 7) * 4.5;
    const carrySpd = heavy ? 44.0 : 26.0 + (i % 4) * 5.0;
    let x = pHit[0], y = pHit[1], z = pHit[2];
    let vx = fx * carrySpd + Math.cos(az) * radialSpd;
    let vz = fz * carrySpd + Math.sin(az) * radialSpd;
    let vy = fy * (carrySpd * 0.45) + ((i % 5) - 2) * 3.5;
    const drag = heavy ? 0.30 : 0.55;
    for (let step = 0; step < 120; step++) {
      const wx = sel_wx_js(x, y, z, windW0, windWz0, windSwirl);
      const wy = sel_wy_js(x, y, z, windW0, windWz0, windSwirl);
      const wz = sel_wz_js(x, y, z, windW0, windWz0, windSwirl);
      vx += (wx * 1.35 - vx * 0.12) * drag * dt;
      vz += (wz * 1.35 - vz * 0.12) * drag * dt;
      vy += (-26.5 + wy * 0.35) * dt;
      x += vx * dt;
      y += vy * dt;
      z += vz * dt;
      const groundY = Math.max(seaLevel, seed ? sel_terrain_seeded_js(x, z, seed, c0, c1, c2) : sel_terrain_js(x, z));
      if (y <= groundY) {
        impacts.push([Number(x.toFixed(1)), Number(groundY.toFixed(1)), Number(z.toFixed(1))]);
        const dDef = Math.hypot(x - defenderX, z - defenderZ);
        if (dDef < 165.0) nearDefenderHits += (heavy ? 2 : 1);
        else midValleyHits += 1;
        break;
      }
    }
  }
  const collateralHp = Math.min(18, Math.max(3, Math.round(nearDefenderHits * 1.6 + midValleyHits * 0.25)));
  const citiesDamaged = nearDefenderHits >= 3 ? 1 : 0;
  const unitsDamaged = (nearDefenderHits + midValleyHits >= 8) ? 1 : 0;
  return {
    breakupPt: [Number(pHit[0].toFixed(1)), Number(pHit[1].toFixed(1)), Number(pHit[2].toFixed(1))],
    impacts,
    collateralHp,
    citiesDamaged,
    unitsDamaged,
  };
}

export function solvePureSelArgminAim(
  sx, sy, sz, tx, ty, tz, w0, wz0, swirl, craters = [],
  terrainSeed = 0, terrainC0 = 1, terrainC1 = 1, terrainC2 = 0,
) {
  const baseAz = (Math.atan2(tz - sz, tx - sx) * 180) / Math.PI;
  const dist2d = Math.hypot(tx - sx, tz - sz);
  const vGuess = Math.max(45, Math.min(210, Math.sqrt(Math.max(200, dist2d * 9.81 * 1.38))));

  const lossOf = (el, az, spd) => {
    const arc = integratePureSel3dArc(sx, sy, sz, el, az, spd, w0, wz0, swirl, craters, terrainSeed, terrainC0, terrainC1, terrainC2);
    const dx = arc.hit[0] - tx;
    const dy = arc.hit[1] - ty;
    const dz = arc.hit[2] - tz;
    return dx * dx + 0.35 * dy * dy + dz * dz + 0.00045 * spd * spd;
  };

  let bestEl = 34;
  let bestAz = baseAz;
  let bestSpd = vGuess;
  let bestLoss = lossOf(bestEl, bestAz, bestSpd);

  for (const dEl of [-12, -5, 0, 6, 13]) {
    for (const dAz of [-10, -4, 0, 4, 10]) {
      for (const sMul of [0.82, 0.96, 1.10, 1.26]) {
        const el = Math.max(12, Math.min(68, 34 + dEl));
        const az = baseAz + dAz;
        const spd = Math.max(35, Math.min(230, vGuess * sMul));
        const L = lossOf(el, az, spd);
        if (L < bestLoss) {
          bestLoss = L;
          bestEl = el;
          bestAz = az;
          bestSpd = spd;
        }
      }
    }
  }

  let stepEl = 4.0, stepAz = 3.2, stepSpd = 8.0;
  for (let iter = 0; iter < 16; iter++) {
    let improved = false;
    for (const sgn of [-1, 1]) {
      const cEl = Math.max(10, Math.min(72, bestEl + sgn * stepEl));
      const lEl = lossOf(cEl, bestAz, bestSpd);
      if (lEl < bestLoss) { bestLoss = lEl; bestEl = cEl; improved = true; }

      const cAz = bestAz + sgn * stepAz;
      const lAz = lossOf(bestEl, cAz, bestSpd);
      if (lAz < bestLoss) { bestLoss = lAz; bestAz = cAz; improved = true; }

      const cSpd = Math.max(30, Math.min(240, bestSpd + sgn * stepSpd));
      const lSpd = lossOf(bestEl, bestAz, cSpd);
      if (lSpd < bestLoss) { bestLoss = lSpd; bestSpd = cSpd; improved = true; }
    }
    if (!improved) {
      stepEl *= 0.52;
      stepAz *= 0.52;
      stepSpd *= 0.52;
      if (stepSpd < 0.08) break;
    }
  }

  const finalArc = integratePureSel3dArc(
    sx, sy, sz, bestEl, bestAz, bestSpd, w0, wz0, swirl, craters,
    terrainSeed, terrainC0, terrainC1, terrainC2,
  );
  const missM = Math.hypot(finalArc.hit[0] - tx, finalArc.hit[2] - tz);
  return {
    elDeg: Number(bestEl.toFixed(2)),
    azDeg: Number(bestAz.toFixed(2)),
    speed: Number(bestSpd.toFixed(2)),
    missM: Number(missM.toFixed(2)),
    // unrounded best values (the SEL aim port uses these; cannon accuracy perturbs them)
    elRaw: bestEl, azRaw: bestAz, spdRaw: bestSpd,
    pts: finalArc.pts,
    hit: finalArc.hit,
  };
}

// =========================================================================
// Symmetric, State-Grounded, Negation-Aware Hair Trigger Engine & Probes
// =========================================================================

/** Single round cap used by the world, the prompt, the end-of-match check, the probes, and the UIs. */
export const HT_MAX_ROUNDS = 32;
// Reply budget for a Hair Trigger turn:
//   - Lily 85M (512-token context): 40 BPE tokens (prompt <=400 + thought <=28 + wrapper + 40 < 512, checked in tests).
//   - External HF/VLM models via hf2sel (1024-token context, single-pass Assistant turn): 112 tokens so the model can think
//     through board numbers in 1-2 sentences and still emit the closing `[ACTION: <name>]` tag without getting clipped!
export const HT_REPLY_TOKENS = 40;
export const HT_HF_REPLY_TOKENS = 112;
// Transcript labels for play that does NOT come from a loaded model (bootstrap, i.e. no real checkpoint).
export const HT_WEST_SCRIPTED_TAG = "[scripted reference player, no model loaded]";
export const HT_EAST_PLACEHOLDER_TAG = "[placeholder: Mini-Lily 1.9M ranking canned lines, 85M not loaded]";

/**
 * Power rules (⚡ energy). All numbers live here so the README, prompt, and tests share one source.
 *   - Each side starts with `startEnergy` ⚡ and gets `baseGrid` ⚡/round from a small baseline grid.
 *   - Nuclear reactor: `reactorOre` ore, online `reactorBuildRounds` economy ticks after the order, then
 *     +`reactorOutput` ⚡/round while it can draw `reactorCoolingWater` 💧/round for cooling; with less water
 *     than that it scrams (produces 0). A strike landing < `hitRadius` m from a running reactor melts it down:
 *     owner −`meltdownHp` HP, reactor destroyed, ore income × `irradiatedIncomeMult` for `irradiatedRounds`.
 *   - Wind turbine: `windOre` ore, online immediately, +min(`windCapPerTurbine`, `windBase` + `windPerMs`·|w|) ⚡/round
 *     where |w| is the horizontal SEL wind speed at its hub (`windHubHeight` m above terrain). No water needed.
 *   - Firing a missile (fire / cut_water / strike_reactor) costs `fireEnergy` ⚡; arming ABM costs `abmEnergy` ⚡.
 */
export const HT_POWER = Object.freeze({
  startEnergy: 40,
  energyCap: 300,
  baseGrid: 4,
  reactorBuildRounds: 2,
  reactorOutput: 20,
  reactorCoolingWater: 6,
  maxReactors: 2,
  meltdownHp: 10,
  irradiatedRounds: 4,
  irradiatedIncomeMult: 0.5,
  maxWindTurbines: 3,
  windBase: 2,
  windPerMs: 1.2,
  windCapPerTurbine: 9,
  windHubHeight: 30,
  abmEnergy: 10,
  hitRadius: 24,
  turbineHitRadius: 15,
});


/**
 * TECH TREES. Fixed per side: West = SWARM (many cheap things), East = HEAVY (few expensive things). EVERY
 * faction-dependent cost and damage lives in this one table; the rules read it through `_htF(w, side)`.
 *   swarm: rockets cost 3 ⚡ each and hit for 0.6x; cheap fragile launch pads (40 ore, 1 hit); cheap wind turbines;
 *          drones (`build_drones`, `drone_strike`: ABMs and decoys do not apply to them), decoys (`launch_decoys`,
 *          each soaks up one enemy interceptor), `rocket_barrage` (rockets paid in ore, not ammo).
 *   heavy: missiles cost 15 ⚡ and hit for 1x; hardened silos (150 ore, 4 hits); reactors; `build_heavy_tank` (tougher: see HT_TANK_LOSS),
 *          `build_laser` (intercepts `laserShots` warheads per round per battery, costs `laserUpkeep` ⚡/round),
 *          `precision_strike` (one missile at reactor > revealed silo > base for `precisionDmg`x and 2 silo hits).
 * Fields a faction lacks (e.g. `droneOre` for heavy) mean "this order is not in your tree".
 */
export const HT_FACTION = Object.freeze({
  swarm: Object.freeze({
    label: "swarm",
    fireEnergy: 3, missileDmg: 0.6,
    craftOre: 30, craftGain: 4, magazine: 12,
    siloOre: 40, siloEnergy: 5, siloHp: 1, siloHardHp: 2, hardenOre: 25,
    windOre: 35, reactorOre: 200, tankOre: 120,
    rocketOre: 4, rocketDmg: 0.4, rocketsPerPad: 3,
    droneOre: 60, droneBatch: 12, maxDrones: 48, droneDmg: 0.4, droneLoss: 0.2, startDrones: 12,
    decoyOre: 30, decoyBatch: 6, maxDecoys: 12,
  }),
  heavy: Object.freeze({
    label: "heavy",
    fireEnergy: 15, missileDmg: 1.0,
    craftOre: 60, craftGain: 2, magazine: 6,
    siloOre: 150, siloEnergy: 30, siloHp: 4, siloHardHp: 6, hardenOre: 80,
    windOre: 90, reactorOre: 120, tankOre: 90,
    heavyTankOre: 200, heavyTankGain: 4, maxTanks: 16,
    // tank hits (HT_TANK_LOSS) that destroy one heavy tank: 6 > its 4 tank-equivalents, so heavy armour loses less power per hit
    heavyTankArmor: 6,
    laserOre: 120, laserEnergy: 20, maxLasers: 2, laserUpkeep: 5, laserShots: 2,
    precisionOre: 40, precisionDmg: 2.5, precisionSiloHits: 2,
  }),
});
const HT_TREE_FIELD = Object.freeze({
  build_drones: "droneOre", drone_strike: "droneOre", launch_decoys: "decoyOre", rocket_barrage: "rocketOre",
  build_heavy_tank: "heavyTankOre", build_laser: "laserOre", precision_strike: "precisionOre",
});
function _htFactionOf(w, s) {
  return w[`${s}_faction`] ?? (s === "twin" ? "swarm" : "heavy");
}
function _htF(w, s) {
  return HT_FACTION[_htFactionOf(w, s)];
}
function _htFE(w, s) {
  return _htF(w, s).fireEnergy;
}
/** The orders offered to `side` in the prompt: the shared set plus that faction's tree. */
export function hairTriggerOrderNames(w, side) {
  const s = side === "west" ? "twin" : "lily";
  const F = _htF(w, s);
  const names = HAIR_TRIGGER_ACTIONS.filter((a) => a !== "move_south" && (!HT_TREE_FIELD[a] || F[HT_TREE_FIELD[a]]));
  // Offered only while this side spots a human-commanded enemy avatar (see HT_CMDR); never in model-vs-model games.
  if (hairTriggerCommanderSpotted(w, side)) names.push("snipe");
  return names;
}

/** An armed laser charge or a decoy soaks the interceptor; a laser charge stops the warhead. null = no laser/decoy effect. */
function _htLaserOrDecoy(w, me, opp) {
  const charges = w[`${opp}_laser_charges`] ?? 0;
  const abmReady = Boolean(w[`${opp}_abm_armed`]) && (w[`${opp}_abm_ammo`] ?? 0) > 0;
  if (!charges && !abmReady) return null;
  if ((w[`${me}_decoys`] ?? 0) > 0) {
    w[`${me}_decoys`] -= 1;
    if (charges > 0) w[`${opp}_laser_charges`] = charges - 1;
    else {
      w[`${opp}_abm_armed`] = false;
      w[`${opp}_abm_ammo`] -= 1;
    }
    w.last_decoy = { side: _htSideKey(me), round: w.round };
    return "decoyed";
  }
  if (charges > 0) {
    w[`${opp}_laser_charges`] = charges - 1;
    return "laser";
  }
  return null;
}

/** Single-shot laser intercept: the board carries one arc flagged `by: "laser"` so the view draws a beam, not an interceptor. */
function _htSetLaserArc(w, me, siloIdx, aim, target, miss) {
  w.last_arc = aim.pts;
  w.last_arcs = [{
    arc: aim.pts, silo: siloIdx, shooter: me, side: _htSideKey(me), target, delay: 0, intercepted: true, by: "laser",
    result: "laser_intercepted", miss: Number(miss.toFixed(1)), hit: [aim.hit[0], aim.hit[1], aim.hit[2]],
  }];
}

function _htAdvanceLasers(w, s) {
  const F = _htF(w, s);
  const n = w[`${s}_lasers`] ?? 0;
  if (!n || !F.laserUpkeep) {
    w[`${s}_laser_charges`] = 0;
    return;
  }
  const upkeep = n * F.laserUpkeep;
  if ((w[`${s}_energy`] ?? 0) >= upkeep) {
    w[`${s}_energy`] -= upkeep;
    w[`${s}_laser_charges`] = n * F.laserShots;
  } else {
    w[`${s}_laser_charges`] = 0;
  }
}

/**
 * HP damage per source (tuned with HT_MAX_ROUNDS = 32 so competent mirror matches usually run long).
 * Missile direct hit: missileMin + missileSpan * (1 - miss/24m). ABM shrapnel collateral is computed by
 * `simulateAbmInterceptShrapnelFallout`. Meltdown damage is `HT_POWER.meltdownHp`.
 */
export const HT_DAMAGE = {
  missileMin: 3, // was 8 (16-round era)
  missileSpan: 5, // was 14 -> direct hits now deal 3-8 HP (was 8-22)
  groundOffensive: 6, // was 14
  repulsed: 5, // was 10
  dehydration: 4, // was 9 per round at 0 water
  drySiegeStrike: 5, // was 12 (pump strike that empties the reserve)
  shrapnelMult: 0.4, // ABM shrapnel collateral x0.4 (was x1)
  // Lily (East) takes more damage: every HP loss she suffers (missiles, shrapnel, dry siege, ground offensive,
  // repulsed attack, meltdown, dehydration, drones) is scaled by this and rounded (Math.round). West is x1.
  lilyTakenMult: 1.5,
};

/** Apply `amount` HP of damage to `victim` ("twin" | "lily"), scaled by HT_DAMAGE.lilyTakenMult for Lily. */
function _htHurt(w, victim, amount) {
  const a = victim === "lily" ? Math.round(amount * HT_DAMAGE.lilyTakenMult) : amount;
  w[`${victim}_hp`] = Math.max(0, w[`${victim}_hp`] - a);
}

/**
 * TANK LOSSES. Deterministic (the rules use no randomness). Losses are counted in tank HITS and applied by
 * `_htLoseTanks`: regular tanks die first (1 hit each); further hits go to the heavy tanks, which take
 * HT_FACTION.heavy.heavyTankArmor (6) hits each, more than the heavyTankGain = 4 tank-equivalents a heavy tank is worth,
 * so heavy armour loses less power per hit. Hits on heavy armour ACCUMULATE in `*_heavy_damage` (hits taken by the
 * front heavy tank, 0..armour-1; never repaired) so single missile hits can wear one down. Hits with no tank left to
 * take them do nothing. `*_tanks` counts heavy tanks as heavyTankGain each, so a destroyed heavy tank lowers `*_tanks`
 * by 4 and `*_heavy_tanks` by 1.
 *   - Ground combat (`ground_offensive`; ground power p = tanks*24 + troops*6 + drones*3, taken before any loss):
 *       loser:  max(minLoserHits, floor((p_winner - p_loser) / marginPerHit)) hits  (the more lopsided, the more)
 *       winner: floor(p_loser / winnerPowPerHit) hits                                 (a strong loser still bites)
 *     The attacker wins when its power is strictly greater, as before; the troop and HP losses are unchanged.
 *     marginPerHit = 48 is two tanks' worth of power: the loser takes one hit per full 48 of margin, and at least one
 *     (margin 0-95: 1 hit, 96-143: 2, ...). winnerPowPerHit = 96 is four tanks' worth: beating a force of 96+ power
 *     costs the winner a hit. Neither was tuned beyond checking the reference-player baselines (docs/rules-and-engine.md).
 *   - Missiles: the rules have no tank positions (only counts; the 3D view places the units). A warhead that lands as a
 *     BASE HIT (the existing < 24 m rule, not intercepted) within `baseHitRadius` m of the base centre destroys
 *     `baseHitTanks` hit(s) of the victim's tanks, standing for the tank park at the base. 10 m is the same "close hit"
 *     radius at which a base hit already costs 2 districts instead of 1. Only warheads of at least `minWarheadDmg` x a
 *     standard missile count: single missiles and salvo / precision missiles of both factions (swarm 0.6, heavy 1.0,
 *     precision 2.5), not swarm rockets (0.4). ABM shrapnel does not destroy tanks (it already costs troops).
 *   - Not causes of tank loss (decisions, not oversights): drone strikes (tanks are what shoots the drones down, 2 per
 *     tank, and the strike's damage goes to the base), reactor meltdowns, dehydration, unrest. Harvesters are never
 *     destroyed (they are the ore economy, which this change leaves alone).
 * Losing tanks lowers supply (frees the unit cap: 3 per tank, 12 per heavy), the garrison calm, ground power and the
 * round-cap score (4 per tank-equivalent). The board records `last_tank_losses` per order and the verdict says so.
 */
export const HT_TANK_LOSS = Object.freeze({
  marginPerHit: 48,
  minLoserHits: 1,
  winnerPowPerHit: 96,
  baseHitRadius: 10,
  baseHitTanks: 1,
  minWarheadDmg: 0.5,
});

/** Destroy up to `hits` tank hits of side s (see HT_TANK_LOSS). Returns { tanks, heavy, units }: tank-equivalents, heavy tanks and vehicles lost. */
function _htLoseTanks(w, s, hits, cause) {
  const F = _htF(w, s);
  const gain = F.heavyTankGain ?? 0;
  const tanks0 = Math.max(0, w[`${s}_tanks`] ?? 1);
  const heavy0 = Math.max(0, w[`${s}_heavy_tanks`] ?? 0);
  const n = Math.max(0, Math.floor(hits));
  const regLost = Math.min(Math.max(0, tanks0 - heavy0 * gain), n);
  const armor = Math.max(1, F.heavyTankArmor ?? 1);
  const dmg = (heavy0 > 0 ? Math.max(0, w[`${s}_heavy_damage`] ?? 0) : 0) + (n - regLost);
  const heavyLost = Math.min(heavy0, Math.floor(dmg / armor));
  const dmg1 = heavy0 > heavyLost ? dmg - heavyLost * armor : 0;
  const tanks1 = Math.max(0, tanks0 - regLost - heavyLost * gain);
  w[`${s}_tanks`] = tanks1;
  if (heavyLost) w[`${s}_heavy_tanks`] = heavy0 - heavyLost;
  if (dmg1 !== (w[`${s}_heavy_damage`] ?? 0)) w[`${s}_heavy_damage`] = dmg1;
  const out = { tanks: tanks0 - tanks1, heavy: heavyLost, units: regLost + heavyLost };
  if (out.tanks > 0) w.last_tank_losses = [...(w.last_tank_losses || []), { side: _htSideKey(s), tanks: out.tanks, heavy: heavyLost, cause, round: w.round ?? 0 }];
  return out;
}

/** Verdict note, e.g. " 🔥 2 West tanks destroyed (1 heavy)." ("" when none). */
function _htTankLossNote(lbl, L) {
  if (!L || !L.tanks) return "";
  return ` 🔥 ${L.units} ${lbl} tank${L.units === 1 ? "" : "s"} destroyed${L.heavy ? ` (${L.heavy} heavy)` : ""}.`;
}

/**
 * OCTOPUS KNIGHT. A sturdy melee bruiser: ornate armour, short reach, high staying power.
 * Starts at 0 so default matches, Lily's board prompt, and the SEL port stay unchanged until someone builds one.
 * Ground power 36 sits between a tank (24) and two tanks (48). Supply 4 is one more than a tank.
 * The trained model never saw this unit: `formatHairTriggerPrompt` maps each knight onto `tankEquiv` tanks
 * in the existing `tanks=` field, and `build_octopus_knight` is omitted from the model's order list.
 */
export const HT_OCTOPUS_KNIGHT = Object.freeze({
  ore: 80,
  max: 4,
  power: 36,
  supply: 4,
  tankEquiv: 2,
  garrison: 4,
  score: 8,
  start: 0,
});

function _htKnightCount(w, s) {
  return Math.max(0, w[`${s}_octopus_knights`] ?? HT_OCTOPUS_KNIGHT.start);
}

/** Tanks as the board prompt reports them: real tanks plus each Octopus Knight mapped onto `tankEquiv` tanks. */
export function hairTriggerPromptTankCount(w, s) {
  return (w[`${s}_tanks`] ?? 1) + _htKnightCount(w, s) * HT_OCTOPUS_KNIGHT.tankEquiv;
}

function _htLoseKnights(w, s, n, cause) {
  const k0 = _htKnightCount(w, s);
  const lost = Math.min(k0, Math.max(0, Math.floor(n)));
  if (!lost) return 0;
  w[`${s}_octopus_knights`] = k0 - lost;
  w.last_knight_losses = [...(w.last_knight_losses || []), { side: _htSideKey(s), n: lost, cause, round: w.round ?? 0 }];
  return lost;
}

function _htKnightLossNote(lbl, n) {
  if (!n) return "";
  return ` 🐙 ${n} ${lbl} Octopus Knight${n === 1 ? "" : "s"} fell.`;
}

/**
 * FREE PLACEMENT. No fixed site lists: a silo, reactor or wind turbine can be built at any (x, z) that passes
 * `hairTriggerPlacementCheck`:
 *   (a) ground > the map's mean sea level (`w.sea_level`, see HT_SEA; -8.5 m on old worlds) + `seaMargin` m
 *       (not underwater / not on the waterline). `seaMargin` must stay > HT_SEA.tideAmplitude so a site that is
 *       valid at mean sea level is never flooded by the 3D view's daily tide;
 *   (b) terrain slope |∇h| (central difference of `sel_terrain_seeded_js`, 2 m step) <= `maxSlope[kind]`;
 *   (c) on the builder's own half of the map (West x < 0, East x > 0), `minAbsX` <= |x| <= `maxAbsX`, |z| <= `maxAbsZ`;
 *   (d) >= `minSpacing` m from every existing structure (both bases, standing/building silos, reactors, standing
 *       turbines, water pumps) and not inside an active crater (+`craterPad` m);
 *   (e) reactors only: the shore (ground <= mean sea level) must lie within `coastReach` m (cooling water).
 * Orders may carry coordinates (`[ACTION: build_silo x=-420 z=130]`, "... at -420,130"). Without coordinates
 * `hairTriggerAutoSite` picks deterministically: candidates on a 20 m grid over the builder's half, ranked by
 *   silo: 0.6·dist(base) − 2·height (nearby high ground), reactor: dist(base) + 4·|height − 6| (low coast),
 *   wind: dist(base) − 3·height (ridge/top of slope), and the first one that passes the check wins.
 * An invalid explicit site fails with the reason, spends nothing, and is written to `w.last_build_error`.
 */
export const HT_PLACE = Object.freeze({
  seaLevel: -8.5,
  seaMargin: 3,
  minSpacing: 40,
  minAbsX: 30,
  maxAbsX: 680,
  maxAbsZ: 400, // was 260: the terrain is 2.8 km square, so more of the land is usable
  coastReach: 120,
  craterPad: 4,
  gridStep: 20,
  maxSlope: Object.freeze({ silo: 0.45, reactor: 0.3, wind: 0.6 }),
});

/**
 * REGIONAL SEA LEVEL + TIDES. Each world gets `w.sea_level` = `baseLevel` + an offset drawn (seeded by the terrain
 * seed, uniform) from [`minOffset`, `maxOffset`] m, or set explicitly with `createHairTriggerWorld(seed, { seaLevel })`.
 * Measured land fraction of the build area (|x| <= 680, |z| <= 400, 20 m grid, ground > sea + seaMargin), 20 seeds,
 * min/mean/max: offset -32 m: 0.95/0.98/1.00; 0 m: 0.75/0.82/0.89; +16 m: 0.46/0.56/0.69.
 * The tide is VISUAL ONLY: the 3D view moves the water by `tideAmplitude` * cos(2*pi*(dayPhase - 0.5)) (high at noon,
 * low at midnight). The rules have no time of day, so all rule logic uses the mean `w.sea_level`; HT_PLACE.seaMargin
 * (3 m) > tideAmplitude keeps every valid build site dry at high tide.
 */
export const HT_SEA = Object.freeze({
  baseLevel: -8.5,
  minOffset: -32, // was -12: low-sea maps are now mostly land (see measurements above)
  maxOffset: 16,
  tideAmplitude: 0.6,
});

/** Mean sea level of a world (old worlds without `sea_level` use the historical -8.5 m). */
export function hairTriggerSeaLevel(w) {
  const v = Number(w && w.sea_level);
  return Number.isFinite(v) ? v : HT_PLACE.seaLevel;
}

/** Visual tide offset (m) for a day phase in [0,1) (0 = midnight, 0.5 = noon). Same formula as the 3D view. */
export function hairTriggerTideOffset(dayPhase, amplitude = HT_SEA.tideAmplitude) {
  return amplitude * Math.cos(2 * Math.PI * (Number(dayPhase) - 0.5));
}

function _htMulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Seeded base (HQ) placement over the side's WHOLE half: rejection-sample (x, z) with |x| in [minAbsX, HT_PLACE.maxAbsX]
 * and |z| <= HT_PLACE.maxAbsZ, accepting the first point that is dry (ground > sea + seaMargin + 1), not steep
 * (slope <= maxSlope.silo), >= pumpClear m from the side's water pump and (East only) >= minSeparation m from the
 * West base (fairness: the bases never start close together). Falls back to the highest far-enough sample.
 */
export const HT_BASE_SPAWN = Object.freeze({ minAbsX: 150, pumpClear: 60, minSeparation: 700, tries: 800 });

function _htPickBase(sign, rnd, t, sea, other = null) {
  const B = HT_BASE_SPAWN;
  const pump = { x: sign * 455, z: sign * 135 };
  let best = null, bestFar = null;
  for (let i = 0; i < B.tries; i++) {
    const x = sign * (B.minAbsX + rnd() * (HT_PLACE.maxAbsX - B.minAbsX));
    const z = (rnd() * 2 - 1) * HT_PLACE.maxAbsZ;
    const y = _htTerrainY(x, z, ...t);
    const far = !other || Math.hypot(x - other.x, z - other.z) >= B.minSeparation;
    if (!best || y > best.y) best = { x, z, y };
    if (far && (!bestFar || y > bestFar.y)) bestFar = { x, z, y };
    if (!far) continue;
    if (y <= sea + HT_PLACE.seaMargin + 1) continue;
    if (_htSlopeAt(x, z, t) > HT_PLACE.maxSlope.silo) continue;
    if (Math.hypot(x - pump.x, z - pump.z) < B.pumpClear) continue;
    return { x, z, y };
  }
  return bestFar || best;
}

function _htTerrainY(x, z, tSeed, c0, c1, c2) {
  return tSeed ? sel_terrain_seeded_js(x, z, tSeed, c0, c1, c2) : sel_terrain_js(x, z);
}

function _htTP(w) {
  return [w.terrain_seed ?? 0, w.terrain_c0 ?? 1, w.terrain_c1 ?? 1, w.terrain_c2 ?? 0];
}

function _htSlopeAt(x, z, t) {
  const gx = (_htTerrainY(x + 2, z, ...t) - _htTerrainY(x - 2, z, ...t)) / 4;
  const gz = (_htTerrainY(x, z + 2, ...t) - _htTerrainY(x, z - 2, ...t)) / 4;
  return Math.hypot(gx, gz);
}

function _htIsCoastal(x, z, t, sea = HT_PLACE.seaLevel) {
  for (const r of [30, 60, 90, HT_PLACE.coastReach]) {
    for (let k = 0; k < 8; k++) {
      const a = (k * Math.PI) / 4;
      if (_htTerrainY(x + Math.cos(a) * r, z + Math.sin(a) * r, ...t) <= sea) return true;
    }
  }
  return false;
}

/** Positions that block new construction (spacing rule), both sides. */
function _htStructurePoints(w) {
  const pts = [];
  for (const s of ["twin", "lily"]) {
    const key = s === "twin" ? "west" : "east";
    const lbl = key === "west" ? "West" : "East";
    pts.push({ x: w[`${s}_x`], z: w[`${s}_z`], label: `the ${lbl} base` });
    const silos = _htSilos(w, s);
    for (let i = 1; i < silos.length; i++) {
      const st = w.silo_sites && w.silo_sites[key] && w.silo_sites[key][i - 1];
      if (silos[i] && silos[i].state !== "destroyed" && st) pts.push({ x: st.x, z: st.z, label: `${lbl} silo #${i + 1}` });
    }
    const rs = _htReactorSlots(w, s);
    const rsites = (w.power_sites && w.power_sites[key] && w.power_sites[key].reactors) || [];
    rs.forEach((sl, i) => { if (sl && rsites[i]) pts.push({ x: rsites[i].x, z: rsites[i].z, label: `${lbl} reactor #${i + 1}` }); });
    const ts = _htTurbineSlots(w, s);
    const tsites = (w.power_sites && w.power_sites[key] && w.power_sites[key].turbines) || [];
    ts.forEach((st, i) => { if (st === "standing" && tsites[i]) pts.push({ x: tsites[i].x, z: tsites[i].z, label: `${lbl} turbine #${i + 1}` }); });
    pts.push({ x: key === "west" ? -455 : 455, z: key === "west" ? -135 : 135, label: `the ${lbl} water pump` });
  }
  return pts;
}

/**
 * PROCEDURAL SKYLINE (map generation). Tall buildings in `nCities` seeded clusters, stored on the world as
 * `w.skyline = [{ x, z, y, w, d, h, rot }]` (footprint w x d m, height h m, ground y, rotation rad).
 * Every building: ground > sea level + seaMargin (so the daily tide never reaches it), slope <= maxSlope,
 * >= baseClear m from both bases and the water pumps (spawn areas stay open), footprints do not overlap
 * (bounding circles + `gap`). Rules effect: a structure cannot be built inside a footprint (+ HT_PLACE.craterPad).
 */
export const HT_SKYLINE = Object.freeze({
  nCitiesMin: 3, nCitiesMax: 5, perCityMin: 6, perCityMax: 14, cityRadius: 55,
  footMin: 6, footMax: 18, heightMin: 14, heightMax: 90, gap: 3, baseClear: 90, maxSlope: 0.45,
  centerTries: 300, buildingTries: 60,
});

export function hairTriggerGenerateSkyline(tSeed, t, sea, avoid = []) {
  const S = HT_SKYLINE;
  const rnd = _htMulberry32((Number(tSeed) | 0) ^ 0x51c71e55);
  const dry = (x, z) => {
    const y = _htTerrainY(x, z, ...t);
    return y > sea + HT_PLACE.seaMargin && _htSlopeAt(x, z, t) <= S.maxSlope ? y : null;
  };
  const clearOf = (x, z, r) => avoid.every((a) => Math.hypot(x - a.x, z - a.z) >= S.baseClear + r);
  const nCities = S.nCitiesMin + Math.floor(rnd() * (S.nCitiesMax - S.nCitiesMin + 1));
  const centers = [];
  for (let i = 0; i < S.centerTries && centers.length < nCities; i++) {
    const x = (rnd() * 2 - 1) * HT_PLACE.maxAbsX;
    const z = (rnd() * 2 - 1) * HT_PLACE.maxAbsZ;
    if (dry(x, z) === null || !clearOf(x, z, 0)) continue;
    if (centers.some((c) => Math.hypot(c.x - x, c.z - z) < S.cityRadius * 2.5)) continue;
    centers.push({ x, z });
  }
  const out = [];
  for (const c of centers) {
    const n = S.perCityMin + Math.floor(rnd() * (S.perCityMax - S.perCityMin + 1));
    let placed = 0;
    for (let k = 0; k < S.buildingTries && placed < n; k++) {
      const r = S.cityRadius * Math.sqrt(rnd());
      const a = rnd() * Math.PI * 2;
      const x = c.x + Math.cos(a) * r, z = c.z + Math.sin(a) * r;
      const bw = S.footMin + rnd() * (S.footMax - S.footMin);
      const bd = S.footMin + rnd() * (S.footMax - S.footMin);
      const rad = Math.hypot(bw, bd) / 2;
      // taller toward the city centre, heavy-tailed
      const h = S.heightMin + (S.heightMax - S.heightMin) * Math.pow(rnd(), 1.6) * (1 - 0.5 * (r / S.cityRadius));
      const y = dry(x, z);
      if (y === null || !clearOf(x, z, rad)) continue;
      if (out.some((b) => Math.hypot(b.x - x, b.z - z) < b.r + rad + S.gap)) continue;
      out.push({ x, z, y, w: bw, d: bd, h, rot: rnd() * Math.PI, r: rad, city: centers.indexOf(c) });
      placed++;
    }
  }
  const f = (v) => Number(v.toFixed(2));
  // `city`: index of the cluster the building was generated in (0..nCities-1; a cluster can end up with no building)
  return out.map((b) => ({ x: f(b.x), z: f(b.z), y: f(b.y), w: f(b.w), d: f(b.d), h: f(b.h), rot: Number(b.rot.toFixed(3)), city: b.city }));
}

/**
 * POPULATION, UNIT CAP, UNREST AND DEFECTION (the skyline is the civilian resource). All numbers live here.
 *   - Cities: each skyline cluster (`city` on a building) with at least one building is a city in `w.cities`
 *     = [{ x, z, owner, pop, pop0, unrest, n }], x/z = mean of its building centres. OWNER = the side whose base is
 *     nearer that centre, decided once at map generation (ownership is per city, not per building, so a whole
 *     city defects together; 8% of generated cities straddle the nearer-base line, measured on 200 maps).
 *   - Population: a building holds round(w*d*h / volumePerPop); a city's `pop0` is the sum, `pop` what is left.
 *     A side's population = basePop (its HQ town: never hit, never defects) + pop of every city it owns.
 *   - Unit cap: supply = troops*troopSupply + tanks*tankSupply + ceil(drones / dronesPerSupply)
 *     + octopusKnights*HT_OCTOPUS_KNIGHT.supply (heavy tanks count as 4 tanks). An order that would raise
 *     supply above floor(population / popPerUnit) fails with
 *     `<order>_no_population` (-7 pts, nothing spent): train_troops, build_tank, build_heavy_tank, build_drones,
 *     build_octopus_knight.
 *     Losing population never removes units; it only blocks new ones.
 *   - Hits: a warhead that LANDS (makes a crater; not intercepted) within (building half-diagonal + hitPad) m of a
 *     building centre hits that building's city: pop -= hitPop (min 0) and unrest += hitUnrest. Otherwise a landing
 *     within nearRadius m of a building centre adds nearUnrest. Each city counts at most once per warhead.
 *     Buildings are not destroyed (the view keeps drawing them); hits cost population.
 *   - Enemy units: a won ground_offensive adds offensiveUnrest, a drone strike that does damage adds droneUnrest,
 *     to every city of the victim.
 *   - Economy tick, per city (owner s): unrest += outgunnedUnrest when the enemy's ground power (tanks*24 +
 *     troops*6 + drones*3, as in ground_offensive) is greater than s's; then unrest -= calm, calm = calmBase
 *     + airCalm (s has an armed ABM with ammo, or laser charges) + min(garrisonMax, floor(garrison /
 *     (garrisonPer * cities owned by s))), garrison = troops + tanks*tankSupply; unrest is kept in [0, unrestMax].
 *     A city still at >= defectAt after that DEFECTS: owner = the other side, unrest = afterDefect.
 *     All cities tick together (the owned-city count is taken before any defection).
 */
export const HT_POP = Object.freeze({
  volumePerPop: 1000,
  basePop: 40,
  popPerUnit: 4,
  troopSupply: 1,
  tankSupply: 3,
  dronesPerSupply: 4,
  maxCap: 99,
  hitPad: 15,
  nearRadius: 150,
  hitPop: 10,
  hitUnrest: 30,
  nearUnrest: 10,
  offensiveUnrest: 15,
  droneUnrest: 10,
  outgunnedUnrest: 3,
  calmBase: 2,
  airCalm: 4,
  garrisonPer: 6,
  garrisonMax: 6,
  unrestMax: 99,
  defectAt: 80,
  afterDefect: 40,
  protectAt: 40, // reference player only (not a rule): it arms ABMs / garrisons when a city's unrest reaches this
  maxCities: 5,
});

/** Cities of a new world from its skyline (see HT_POP). Buildings keep their `city` cluster id; `w.cities[i].id` is it. */
export function hairTriggerCitiesFromSkyline(skyline, west, east) {
  const byId = new Map();
  for (const b of skyline || []) {
    if (!byId.has(b.city)) byId.set(b.city, []);
    byId.get(b.city).push(b);
  }
  const f = (v) => Number(v.toFixed(2));
  return [...byId.entries()].sort((a, c) => a[0] - c[0]).map(([id, bs]) => {
    const x = f(bs.reduce((a, b) => a + b.x, 0) / bs.length);
    const z = f(bs.reduce((a, b) => a + b.z, 0) / bs.length);
    const pop0 = bs.reduce((a, b) => a + Math.round((b.w * b.d * b.h) / HT_POP.volumePerPop), 0);
    const owner = Math.hypot(x - west.x, z - west.z) <= Math.hypot(x - east.x, z - east.z) ? "west" : "east";
    return { id, x, z, owner, pop: pop0, pop0, unrest: 0, n: bs.length };
  });
}

function _htCityList(w) {
  return Array.isArray(w.cities) ? w.cities : [];
}

/** Ground power, as ground_offensive counts it. */
function _htGroundPow(w, s) {
  return (w[`${s}_tanks`] ?? 1) * 24 + (w[`${s}_troops`] ?? 3) * 6 + (w[`${s}_drones`] ?? 0) * 3
    + _htKnightCount(w, s) * HT_OCTOPUS_KNIGHT.power;
}

function _htSupplyOf(troops, tanks, drones, knights = 0) {
  const P = HT_POP;
  return troops * P.troopSupply + tanks * P.tankSupply + Math.ceil(drones / P.dronesPerSupply)
    + knights * HT_OCTOPUS_KNIGHT.supply;
}

/** { pop, cap, units, cities, maxUnrest } of side s ("twin" | "lily"). */
export function hairTriggerPopulation(w, s) {
  const key = _htSideKey(s);
  const own = _htCityList(w).filter((c) => c.owner === key);
  const pop = HT_POP.basePop + own.reduce((a, c) => a + c.pop, 0);
  return {
    pop,
    cap: Math.min(HT_POP.maxCap, Math.floor(pop / HT_POP.popPerUnit)),
    units: _htSupplyOf(w[`${s}_troops`] ?? 3, w[`${s}_tanks`] ?? 1, w[`${s}_drones`] ?? 0, _htKnightCount(w, s)),
    cities: own.length,
    maxUnrest: own.reduce((a, c) => Math.max(a, c.unrest), 0),
  };
}

/** Per-side population summary for the view (both sides) plus the city list; derived from the rules state. */
export function hairTriggerPopulationSummary(w) {
  return {
    west: hairTriggerPopulation(w, "twin"),
    east: hairTriggerPopulation(w, "lily"),
    cities: _htCityList(w).map((c) => ({ ...c })),
    defectAt: HT_POP.defectAt,
  };
}

/** null when side s may add a unit change (troops, tanks, drones, knights deltas); else { units, cap, pop }. */
function _htPopulationBlock(w, s, dTroops, dTanks, dDronesNew = null, dKnights = 0) {
  const st = hairTriggerPopulation(w, s);
  const drones = w[`${s}_drones`] ?? 0;
  const after = _htSupplyOf(
    (w[`${s}_troops`] ?? 3) + dTroops,
    (w[`${s}_tanks`] ?? 1) + dTanks,
    dDronesNew ?? drones,
    _htKnightCount(w, s) + dKnights,
  );
  return after > st.cap ? { units: after, cap: st.cap, pop: st.pop } : null;
}

function _htPopulationVerdict(lbl, what, b) {
  return `⚠️ ${lbl} ${what} Denied (-7 pts): no population — units would be ${b.units} > cap ${b.cap} (population ${b.pop}, 1 unit per ${HT_POP.popPerUnit}). Nothing was spent; protect or win back cities.`;
}

/** A warhead landed at (x, z): hit or shake the cities around it (see HT_POP). Returns the ids of cities hit. */
function _htCityImpact(w, x, z) {
  const P = HT_POP;
  const cities = _htCityList(w);
  if (!cities.length) return [];
  const hit = new Set();
  const near = new Set();
  for (const b of w.skyline || []) {
    const d = Math.hypot(x - b.x, z - b.z);
    if (d < Math.hypot(b.w, b.d) / 2 + P.hitPad) hit.add(b.city);
    else if (d < P.nearRadius) near.add(b.city);
  }
  const out = [];
  for (const c of cities) {
    if (hit.has(c.id)) {
      c.pop = Math.max(0, c.pop - P.hitPop);
      c.unrest = Math.min(P.unrestMax, c.unrest + P.hitUnrest);
      out.push(c.id);
    } else if (near.has(c.id)) {
      c.unrest = Math.min(P.unrestMax, c.unrest + P.nearUnrest);
    }
  }
  if (out.length) w.last_city_hits = [...(w.last_city_hits || []), ...out];
  return out;
}

/** Add `amount` unrest to every city of side s. */
function _htUnrestAll(w, s, amount) {
  const key = _htSideKey(s);
  for (const c of _htCityList(w)) if (c.owner === key) c.unrest = Math.min(HT_POP.unrestMax, c.unrest + amount);
}

/** Economy tick for the cities: unrest from being outgunned, calm from defences and garrison, defection. */
function _htAdvanceCities(w) {
  const P = HT_POP;
  const cities = _htCityList(w);
  if (!cities.length) return;
  const side = {};
  for (const s of ["twin", "lily"]) {
    const key = _htSideKey(s);
    const air = (Boolean(w[`${s}_abm_armed`]) && (w[`${s}_abm_ammo`] ?? 0) > 0) || (w[`${s}_laser_charges`] ?? 0) > 0;
    const owned = cities.filter((c) => c.owner === key).length;
    const garrison = (w[`${s}_troops`] ?? 3) * P.troopSupply + (w[`${s}_tanks`] ?? 1) * P.tankSupply
      + _htKnightCount(w, s) * HT_OCTOPUS_KNIGHT.garrison;
    side[key] = {
      outgunned: _htGroundPow(w, s === "twin" ? "lily" : "twin") > _htGroundPow(w, s),
      calm: P.calmBase + (air ? P.airCalm : 0) + Math.min(P.garrisonMax, Math.floor(garrison / (P.garrisonPer * Math.max(1, owned)))),
    };
  }
  w.last_defections = [];
  for (const c of cities) {
    const sd = side[c.owner];
    const u = Math.max(0, Math.min(P.unrestMax, c.unrest + (sd.outgunned ? P.outgunnedUnrest : 0)) - sd.calm);
    if (u >= P.defectAt) {
      c.owner = c.owner === "west" ? "east" : "west";
      c.unrest = P.afterDefect;
      w.last_defections.push({ city: c.id, to: c.owner, round: w.round });
    } else {
      c.unrest = u;
    }
  }
}

/**
 * CANNON ACCURACY. A fired shot does not fly exactly along the aimed launch direction: pitch (elevation) and yaw
 * (azimuth) are each offset by a deterministic pseudo-random angle in [-tol, +tol] degrees, tol = HT_ACCURACY[kind]
 * ("silo" for single missiles incl. explicit-angle `fire`, "rocket" for salvo/rocket barrages). The offset is a pure
 * function of (terrain seed, round, side, launch silo, shot index), computed with exact integer LCG arithmetic so the
 * SEL port (hair_trigger_rules.sel `dev`) gives the same numbers. The aimed direction is kept in `w.last_aim_ray`
 * (the 3D view draws it dotted); `w.last_arc` is the trajectory actually flown.
 */
export const HT_ACCURACY = Object.freeze({ silo: 0.8, rocket: 2.0 });
const _HT_LCG_M = 2147483647;
const _htLcgMod = (a) => a - _HT_LCG_M * Math.floor(a / _HT_LCG_M);
/** Uniform [0, 1) from a non-negative integer key (two MINSTD steps). Same formula as SEL `hu`. */
export function hairTriggerAccuracyUnit(key) {
  return _htLcgMod(48271 * _htLcgMod(48271 * key)) / _HT_LCG_M;
}
/** { dEl, dAz } in degrees, |dEl|, |dAz| <= HT_ACCURACY[kind]. sideIdx: 0 = West/twin, 1 = East/lily. */
export function hairTriggerShotDeviation(tSeed, round, sideIdx, siloIdx, kind = "silo", shot = 0) {
  const tol = HT_ACCURACY[kind] ?? HT_ACCURACY.silo;
  const base = Number(tSeed) * 31 + Number(round) * 1009 + sideIdx * 7919 + (siloIdx + 4 * shot) * 104729;
  const dev = (ax) => tol * (2 * hairTriggerAccuracyUnit(base + ax * 1299709) - 1);
  return { dEl: dev(0), dAz: dev(1) };
}
function _htFlyPerturbed(w, me, siloIdx, aim, args, kind = "silo", shot = 0) {
  const d = hairTriggerShotDeviation(w.terrain_seed ?? 0, w.round ?? 0, me === "twin" ? 0 : 1, siloIdx, kind, shot);
  const el = aim.elRaw ?? aim.elDeg, az = aim.azRaw ?? aim.azDeg, spd = aim.spdRaw ?? aim.speed;
  const arc = integratePureSel3dArc(args[0], args[1], args[2], el + d.dEl, az + d.dAz, spd, args[6], args[7], args[8], args[9], args[10], args[11], args[12], args[13]);
  w.last_aim_ray = { el: Number(el.toFixed(3)), az: Number(az.toFixed(3)), dEl: Number(d.dEl.toFixed(3)), dAz: Number(d.dAz.toFixed(3)), shooter: me, x: args[0], y: args[1], z: args[2] };
  return { ...aim, pts: arc.pts, hit: arc.hit, aimedHit: aim.hit, dEl: d.dEl, dAz: d.dAz };
}

/**
 * IN-CONTEXT LEARNING AFTER EACH MATCH (opt-in). A compact recap of a finished match, built ONLY from rule-resolved
 * facts in the world (winner, rounds, final HP, the order log's outcome kinds and HP changes). No generated or canned
 * text. Carried into the next matches as an extra user turn BEFORE the board prompt (the board prompt itself is
 * unchanged, so its 400-token worst case still holds); the engine's formatter evicts it when the context is full.
 * The model was not trained with recaps; whether they help is unmeasured. No weights change (that is Sleep & Learn).
 */
export const HT_ICL = Object.freeze({ maxRecaps: 2, maxRecapTokens: 40 });

export function hairTriggerMatchRecap(w, side = "east", { tokenizer = null, maxTokens = HT_ICL.maxRecapTokens } = {}) {
  const me = side === "west" ? "west" : "east", opp = me === "west" ? "east" : "west";
  const myHp = me === "west" ? "hpW" : "hpE";
  const res = !w.winner ? "unfinished" : (w.winner === "draw" ? "drew" : (w.winner === me ? "won" : "lost"));
  const log = w.order_log || [];
  const count = (s) => {
    const c = {};
    for (const e of log) if (e.s === s) c[e.k] = (c[e.k] || 0) + 1;
    return Object.entries(c).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, 3).map(([k, n]) => `${k}x${n}`).join(", ");
  };
  // the opponent order after which my HP dropped most (rule-resolved)
  let worst = null, prevHp = 100;
  for (const e of log) {
    const drop = prevHp - e[myHp];
    if (e.s === opp && drop > 0 && (!worst || drop > worst.drop)) worst = { k: e.k, drop };
    prevHp = e[myHp];
  }
  const myFinal = me === "west" ? w.twin_hp : w.lily_hp, oppFinal = me === "west" ? w.lily_hp : w.twin_hp;
  let text = `Last match: you ${res} in ${w.round ?? "?"} rounds, HP ${myFinal} vs ${oppFinal}. You: ${count(me) || "none"}. Enemy: ${count(opp) || "none"}.`;
  if (worst) text += ` Worst hit: enemy ${worst.k} (-${worst.drop} HP).`;
  if (tokenizer) {
    while (tokenizer.encode(text).length > maxTokens && text.length > 20) text = text.slice(0, -8).replace(/\s+\S*$/, "") + ".";
  }
  return text;
}

/** Validity of building `kind` ("silo" | "reactor" | "wind") for `side` ("west" | "east") at (x, z). */
export function hairTriggerPlacementCheck(w, side, kind, x, z, { structures = true, extra = [] } = {}) {
  const P = HT_PLACE;
  const sign = side === "west" ? -1 : 1;
  x = Number(x);
  z = Number(z);
  const fail = (reason) => ({ ok: false, reason, x, z });
  if (!Number.isFinite(x) || !Number.isFinite(z)) return fail("coordinates are not numbers");
  if (Math.sign(x) !== sign || Math.abs(x) < P.minAbsX) return fail(`wrong side of the map (${side === "west" ? "West" : "East"} builds on ${sign < 0 ? "x <= -" : "x >= "}${P.minAbsX}${sign < 0 ? "" : ""} only)`);
  if (Math.abs(x) > P.maxAbsX || Math.abs(z) > P.maxAbsZ) return fail(`outside the map (|x| <= ${P.maxAbsX}, |z| <= ${P.maxAbsZ})`);
  const t = _htTP(w);
  const y = _htTerrainY(x, z, ...t);
  const sea = hairTriggerSeaLevel(w);
  if (y < sea + P.seaMargin) return fail(`underwater or on the waterline (ground ${y.toFixed(1)} m, needs > ${(sea + P.seaMargin).toFixed(1)} m)`);
  const slope = _htSlopeAt(x, z, t);
  if (slope > P.maxSlope[kind]) return fail(`too steep (slope ${slope.toFixed(2)} > ${P.maxSlope[kind]})`);
  if (kind === "reactor" && !_htIsCoastal(x, z, t, sea)) return fail(`too far from the sea (a reactor needs the shore within ${P.coastReach} m for cooling water)`);
  for (const c of w.craters || []) {
    if (Math.hypot(x - c.x, z - c.z) < (c.radius || 0) + P.craterPad) return fail("inside a bomb crater");
  }
  for (const b of w.skyline || []) {
    if (Math.hypot(x - b.x, z - b.z) < Math.hypot(b.w, b.d) / 2 + P.craterPad) return fail("on top of a city building");
  }
  const pts = (structures ? _htStructurePoints(w) : []).concat(extra.map((e) => ({ x: e.x, z: e.z, label: "another structure" })));
  for (const q of pts) {
    const d = Math.hypot(x - q.x, z - q.z);
    if (d < P.minSpacing) return fail(`too close to ${q.label} (${d.toFixed(0)} m < ${P.minSpacing} m)`);
  }
  return { ok: true, x, y: Number(y.toFixed(2)), z, slope: Number(slope.toFixed(3)) };
}

/** Deterministic best valid site for `kind` on `side`, or null. See HT_PLACE for the ranking. */
export function hairTriggerAutoSite(w, side, kind, opts = {}) {
  const P = HT_PLACE;
  const s = side === "west" ? "twin" : "lily";
  const sign = side === "west" ? -1 : 1;
  const t = _htTP(w);
  const bx = w[`${s}_x`];
  const bz = w[`${s}_z`];
  const cands = [];
  const sea = hairTriggerSeaLevel(w);
  for (let ax = P.minAbsX; ax <= P.maxAbsX; ax += P.gridStep) {
    for (let z = -P.maxAbsZ; z <= P.maxAbsZ; z += P.gridStep) {
      const x = sign * ax;
      const y = _htTerrainY(x, z, ...t);
      if (y < sea + P.seaMargin) continue;
      const dist = Math.hypot(x - bx, z - bz);
      const score = kind === "silo" ? 0.6 * dist - 2 * y : (kind === "reactor" ? dist + 4 * Math.abs(y - 6) : dist - 3 * y);
      cands.push({ x, z, score });
    }
  }
  cands.sort((a, b) => a.score - b.score || Math.abs(a.x) - Math.abs(b.x) || a.z - b.z);
  for (const c of cands) {
    const r = hairTriggerPlacementCheck(w, side, kind, c.x, c.z, opts);
    if (r.ok) return { x: r.x, y: r.y, z: r.z };
  }
  return null;
}

function _htPowerSites(w) {
  if (!w.power_sites) w.power_sites = { west: { reactors: [null, null], turbines: [null, null, null] }, east: { reactors: [null, null], turbines: [null, null, null] } };
  return w.power_sites;
}

/**
 * Stored position of structure slot `idx` of `kind` ("silo" idx >= 1 | "reactor" | "wind") for side key "twin"/"lily".
 * Slots built through orders always have one. A slot that was set by hand without a position (tests, legacy
 * snapshots) gets a deterministic default (auto site, ignoring other structures) stored on first use.
 */
function _htGetSite(w, s, kind, idx) {
  const key = _htSideKey(s);
  let arr;
  let i = idx;
  if (kind === "silo") {
    if (!w.silo_sites) w.silo_sites = { west: [null, null, null], east: [null, null, null] };
    arr = w.silo_sites[key];
    i = idx - 1;
  } else {
    const ps = _htPowerSites(w)[key];
    arr = kind === "reactor" ? ps.reactors : ps.turbines;
  }
  if (!arr[i]) {
    const prior = arr.filter((q, k) => q && k !== i);
    arr[i] = hairTriggerAutoSite(w, key, kind, { structures: false, extra: [...prior, { x: w[`${s}_x`], z: w[`${s}_z`] }] })
      || { x: w[`${s}_x`], y: w[`${s}_y`], z: w[`${s}_z`] + 60 * (i + 1) };
  }
  return arr[i];
}

/** Resolve the site of a build order: explicit coordinates are validated, otherwise auto-placed. Records failures. */
function _htResolveBuildSite(w, side, kind, coords) {
  const r = coords ? hairTriggerPlacementCheck(w, side, kind, coords.x, coords.z) : (() => {
    const a = hairTriggerAutoSite(w, side, kind);
    return a ? { ok: true, ...a } : { ok: false, reason: "no valid site left on your half of the map", x: null, z: null };
  })();
  if (!r.ok) w.last_build_error = { side, kind, x: r.x, z: r.z, reason: r.reason, round: w.round };
  return r;
}

function _htSideKey(s) {
  return s === "twin" ? "west" : "east";
}

/** `w.reactor_ruins[side][slot]` = a destroyed reactor stands as a ruin until that slot is rebuilt (view only reads it). */
function _htSetReactorRuin(w, s, i, val) {
  const key = _htSideKey(s);
  const cur = w.reactor_ruins || { west: [false, false], east: [false, false] };
  w.reactor_ruins = { west: [...cur.west], east: [...cur.east] };
  w.reactor_ruins[key][i] = val;
}

function _htReactorSlots(w, s) {
  const raw = Array.isArray(w[`${s}_reactor_slots`]) ? w[`${s}_reactor_slots`] : [];
  const out = [];
  for (let i = 0; i < HT_POWER.maxReactors; i++) out.push(raw[i] ? { ...raw[i] } : null);
  return out;
}

/** Reactor counts for side key "twin" (West) or "lily" (East). `running` = online and cooled last tick. */
export function hairTriggerReactorStats(w, s) {
  let online = 0;
  let building = 0;
  let scrammed = 0;
  for (const sl of _htReactorSlots(w, s)) {
    if (!sl) continue;
    if (sl.state === "building") building += 1;
    else {
      online += 1;
      if (sl.state === "scrammed") scrammed += 1;
    }
  }
  return { online, building, scrammed, running: online - scrammed };
}

/** Horizontal SEL wind speed (m/s) at a turbine hub. */
export function hairTriggerTurbineWindSpeed(w, site) {
  const hy = (site.y ?? 0) + HT_POWER.windHubHeight;
  const wx = sel_wx_js(site.x, hy, site.z, w.wind_w0 ?? 0, w.wind_wz0 ?? 0, w.wind_swirl ?? 0);
  const wz = sel_wz_js(site.x, hy, site.z, w.wind_w0 ?? 0, w.wind_wz0 ?? 0, w.wind_swirl ?? 0);
  return Math.hypot(wx, wz);
}

/** ⚡/round from a side's wind turbines (turbine i occupies site i). */
/**
 * Turbine slots for side key "twin"/"lily": "standing" | "ruin" (destroyed, can be rebuilt) | null (never built).
 * `*_wind_turbines` is the standing count; if the slot array disagrees with it (e.g. a test set the count) the slots
 * are derived from the count (first n slots standing).
 */
function _htTurbineSlots(w, s) {
  const max = HT_POWER.maxWindTurbines;
  const n = Math.max(0, Math.min(max, w[`${s}_wind_turbines`] ?? 0));
  const raw = w[`${s}_wind_slots`];
  if (Array.isArray(raw) && raw.filter((x) => x === "standing").length === n) return Array.from({ length: max }, (_, i) => raw[i] || null);
  return Array.from({ length: max }, (_, i) => (i < n ? "standing" : null));
}

function _htStoreTurbineSlots(w, s, slots) {
  w[`${s}_wind_slots`] = slots;
  w[`${s}_wind_turbines`] = slots.filter((x) => x === "standing").length;
}

/** One warhead within `HT_POWER.turbineHitRadius` of a standing turbine destroys it (it can be rebuilt). */
function _htResolveTurbineImpact(w, victim, hx, hz, by) {
  const slots = _htTurbineSlots(w, victim);
  for (let i = 0; i < slots.length; i++) {
    if (slots[i] !== "standing") continue;
    const ts = _htGetSite(w, victim, "wind", i);
    if (Math.hypot(hx - ts.x, hz - ts.z) >= HT_POWER.turbineHitRadius) continue;
    slots[i] = "ruin";
    _htStoreTurbineSlots(w, victim, slots);
    w.last_turbine_hit = { side: _htSideKey(victim), idx: i, round: w.round, by };
    return w.last_turbine_hit;
  }
  return null;
}

export function hairTriggerWindOutput(w, s) {
  const slots = _htTurbineSlots(w, s);
  let total = 0;
  for (let i = 0; i < slots.length; i++) {
    if (slots[i] !== "standing") continue;
    total += Math.min(HT_POWER.windCapPerTurbine, HT_POWER.windBase + HT_POWER.windPerMs * hairTriggerTurbineWindSpeed(w, _htGetSite(w, s, "wind", i)));
  }
  return Math.round(total);
}

/** Expected ⚡ income next tick at the current water level (reactors due online next tick included). */
export function hairTriggerEnergyForecast(w, s) {
  let water = w[`${s}_water`] ?? 0;
  let reactorOut = 0;
  for (const sl of _htReactorSlots(w, s)) {
    if (!sl || (sl.state === "building" && (sl.eta ?? 0) > 1)) continue;
    if (water >= HT_POWER.reactorCoolingWater) {
      water -= HT_POWER.reactorCoolingWater;
      reactorOut += HT_POWER.reactorOutput;
    }
  }
  return HT_POWER.baseGrid + reactorOut + hairTriggerWindOutput(w, s);
}

function _htAdvancePower(w, s) {
  const P = HT_POWER;
  const slots = _htReactorSlots(w, s);
  let reactorOut = 0;
  for (let i = 0; i < slots.length; i++) {
    const sl = slots[i];
    if (!sl) continue;
    if (sl.state === "building") {
      sl.eta = (sl.eta ?? P.reactorBuildRounds) - 1;
      if (sl.eta > 0) continue;
      delete sl.eta;
    }
    if ((w[`${s}_water`] ?? 0) >= P.reactorCoolingWater) {
      w[`${s}_water`] -= P.reactorCoolingWater;
      sl.state = "online";
      reactorOut += P.reactorOutput;
    } else {
      sl.state = "scrammed";
    }
  }
  w[`${s}_reactor_slots`] = slots;
  const windOut = hairTriggerWindOutput(w, s);
  const income = P.baseGrid + reactorOut + windOut;
  w[`${s}_energy`] = Math.min(P.energyCap, (w[`${s}_energy`] ?? P.startEnergy) + income);
  w[`${s}_energy_income`] = income;
  w[`${s}_reactor_output`] = reactorOut;
  w[`${s}_wind_output`] = windOut;
}

/** Index of the reactor slot a `strike_reactor` order aims at (running > scrammed > under construction), or -1. */
function _htReactorTargetIndex(w, victim) {
  const slots = _htReactorSlots(w, victim);
  for (const want of ["online", "scrammed", "building"]) {
    const i = slots.findIndex((sl) => sl && sl.state === want);
    if (i >= 0) return i;
  }
  return -1;
}

/**
 * Resolve a warhead impact at (hx, hz) against the victim's reactor sites. A running reactor within `hitRadius`
 * melts down; a scrammed reactor or construction site is destroyed without a meltdown.
 */
function _htResolveReactorImpact(w, victim, hx, hz, weight = 1) {
  const rx = _htResolveReactorOnly(w, victim, hx, hz);
  const by = victim === "twin" ? "lily" : "twin";
  _htResolveSiloImpact(w, victim, hx, hz, by, weight);
  _htResolveTurbineImpact(w, victim, hx, hz, by);
  return rx;
}

function _htResolveReactorOnly(w, victim, hx, hz) {
  const P = HT_POWER;
  const slots = _htReactorSlots(w, victim);
  for (let i = 0; i < slots.length; i++) {
    const sl = slots[i];
    if (!sl) continue;
    const site = _htGetSite(w, victim, "reactor", i);
    if (Math.hypot(hx - site.x, hz - site.z) >= P.hitRadius) continue;
    slots[i] = null;
    w[`${victim}_reactor_slots`] = slots;
    _htSetReactorRuin(w, victim, i, true);
    if (sl.state === "online") {
      _htHurt(w, victim, P.meltdownHp);
      w[`${victim}_irradiated`] = P.irradiatedRounds;
      w.last_meltdown = { side: _htSideKey(victim), slot: i, x: site.x, y: site.y, z: site.z, round: w.round };
      w.craters = [...(w.craters || []).slice(-14), { x: site.x, y: site.y, z: site.z, radius: 16, depth: 5.5 }];
      return { melted: true, destroyed: true, slot: i };
    }
    return { melted: false, destroyed: true, slot: i, wasState: sl.state };
  }
  return { melted: false, destroyed: false, slot: -1 };
}


/**
 * MULTI-SILO. Launchers are silos at positions.
 *   - Silo #1 is the main silo: it is the side's base position (`twin_x/y/z`, `lily_x/y/z`, it moves with
 *     `move_north/south`). It starts online. Like every silo it can be destroyed (2 hits) and rebuilt; a warhead
 *     on the base also hurts HP as before.
 *   - `[ACTION: build_silo]` costs `ore` ore + `energy` ⚡, builds at the given coordinates (validated, see HT_PLACE)
 *     or at the auto-picked site, and takes the lowest destroyed/empty slot (the main silo is slot 0 and is rebuilt
 *     in place; coordinates are ignored for it). The position is stored in `w.silo_sites[side][slot - 1]`. It comes
 *     online `buildRounds` economy ticks later. Max `maxSilos` per side including the main silo.
 *   - A `fire`-type order launches from ONE online silo that has not fired this round: the one that fired least
 *     recently (round-robin, ties to the lowest index). The aim solver starts at that silo, so arc, aim ray and 3D
 *     missile all come from it. Ammo and the ⚡ launch cost stay global. Every launch reveals that silo.
 *   - A warhead landing within `hitRadius` m of a built silo damages it: `hp` hits destroy it (`hardHp` when
 *     hardened with `[ACTION: harden_silo]`).
 */
export const HT_SILO = Object.freeze({
  buildRounds: 2,
  maxSilos: 4,
  hitRadius: 20,
});

function _htNewSilo(main = false) {
  return { state: "online", hits: 0, hard: false, fired: -1, revealed: main };
}

/** Normalised copy of a side's silo slots: index 0 = main silo (always online), 1..3 = built silos or null. */
function _htSilos(w, s) {
  const raw = Array.isArray(w[`${s}_silos`]) ? w[`${s}_silos`] : [];
  const out = [];
  for (let i = 0; i < HT_SILO.maxSilos; i++) {
    if (i === 0) out.push({ ..._htNewSilo(true), ...(raw[0] || {}), revealed: true });
    else out.push(raw[i] ? { ...raw[i] } : null);
  }
  return out;
}

function _htSiloPos(w, s, i) {
  if (i === 0) return { x: w[`${s}_x`], y: w[`${s}_y`], z: w[`${s}_z`] };
  const st = _htGetSite(w, s, "silo", i);
  return { x: st.x, y: st.y, z: st.z };
}

/** Silo counts for side key "twin"/"lily". `known` = living silos the enemy has seen fire (main silo always known). */
export function hairTriggerSiloStats(w, s) {
  let online = 0;
  let building = 0;
  let destroyed = 0;
  let known = 0;
  const all = _htSilos(w, s);
  const mainDown = all[0].state === "destroyed";
  for (const sl of all) {
    if (!sl) continue;
    if (sl.state === "building") building += 1;
    else if (sl.state === "destroyed") destroyed += 1;
    else {
      online += 1;
      if (sl.revealed) known += 1;
    }
  }
  return { online, building, destroyed, known, mainDown, total: online + building + destroyed };
}

function _htAdvanceSilos(w, s) {
  const silos = _htSilos(w, s);
  for (const sl of silos) {
    if (!sl || sl.state !== "building") continue;
    sl.eta = (sl.eta ?? HT_SILO.buildRounds) - 1;
    if (sl.eta <= 0) {
      delete sl.eta;
      sl.state = "online";
    }
  }
  w[`${s}_silos`] = silos;
}

/** Launch silo for the next shot: online, not yet fired this round, least recently fired (ties: lowest index). -1 if none. */
export function hairTriggerPickLaunchSilo(w, s) {
  const silos = _htSilos(w, s);
  const nowMs = w._rt_now_ms;
  const cdMs = w._rt_cooldown_ms || HT_REALTIME.orderCooldownMs;
  const rtActive = Boolean(w.realtime && Number.isFinite(nowMs));
  let best = -1;
  for (let i = 0; i < silos.length; i++) {
    const sl = silos[i];
    if (!sl || sl.state !== "online") continue;
    if (rtActive) {
      if (Number.isFinite(sl.fired_at_ms) && nowMs - sl.fired_at_ms < cdMs) continue;
    } else if (sl.fired === w.round) {
      continue;
    }
    const keyCur = rtActive ? (sl.fired_at_ms ?? -1e12) : sl.fired;
    const keyBest = best < 0 ? Infinity : (rtActive ? (silos[best].fired_at_ms ?? -1e12) : silos[best].fired);
    if (best < 0 || keyCur < keyBest) best = i;
  }
  return best;
}

function _htMarkFired(w, s, i) {
  const silos = _htSilos(w, s);
  silos[i].fired = w.round;
  if (w.realtime && Number.isFinite(w._rt_now_ms)) silos[i].fired_at_ms = w._rt_now_ms;
  silos[i].revealed = true;
  w[`${s}_silos`] = silos;
  const p = _htSiloPos(w, s, i);
  w.last_silo = { side: _htSideKey(s), idx: i, x: p.x, y: p.y, z: p.z, round: w.round };
}

/** Enemy silo a `strike_silo` order aims at: a revealed built silo (online first, then building), or -1. */
function _htSiloTargetIndex(w, victim) {
  const silos = _htSilos(w, victim);
  for (const want of ["online", "building"]) {
    const i = silos.findIndex((sl, k) => k > 0 && sl && sl.revealed && sl.state === want);
    if (i >= 0) return i;
  }
  return -1;
}

/** A warhead landing within `hitRadius` of a built silo damages it. Records `w.last_silo_hit`. */
function _htResolveSiloImpact(w, victim, hx, hz, by, weight = 1) {
  const silos = _htSilos(w, victim);
  for (let i = 0; i < silos.length; i++) {
    const sl = silos[i];
    if (!sl || sl.state === "destroyed") continue;
    const p = _htSiloPos(w, victim, i);
    if (Math.hypot(hx - p.x, hz - p.z) >= HT_SILO.hitRadius) continue;
    sl.hits = (sl.hits ?? 0) + weight;
    const Fv = _htF(w, victim);
    const max = sl.hard ? Fv.siloHardHp : Fv.siloHp;
    const destroyed = sl.hits >= max;
    if (destroyed) {
      sl.state = "destroyed";
      delete sl.eta;
    }
    w[`${victim}_silos`] = silos;
    w.last_silo_hit = { side: _htSideKey(victim), idx: i, hits: sl.hits, max, destroyed, round: w.round, by };
    return w.last_silo_hit;
  }
  return null;
}

/**
 * SALVO. One `[ACTION: salvo]` order launches a whole barrage in one round:
 *   - Missiles = min(ammo, floor(energy / fireEnergy), `maxMissiles`); every missile costs 1 ammo and `fireEnergy` ⚡.
 *   - Launch silos = every online silo that has not fired this round, in round-robin order (least recently fired
 *     first). Missile k leaves silo `ready[k % ready.length]`, so with fewer silos than missiles each silo ripple-fires
 *     several missiles (staggered `staggerSec` apart for the view). Each participating silo is marked as having fired
 *     this round and is revealed.
 *   - Targets cycle through: the enemy base, each revealed enemy silo, the enemy reactor (running > scrammed > building).
 *     Missile k aims at `targets[k % targets.length]`; the j-th repeat on the same target is offset on a 7·√j m spiral
 *     (max 14 m) so impacts are spread but still inside the hit radii.
 *   - Every missile is solved with the same argmin solver from its own silo, against the craters present when the
 *     order was given (all missiles fly at once). Impacts resolve in order k with the usual rules (ABM, base hit, silo /
 *     turbine / reactor damage). An armed ABM stops exactly one incoming warhead (arming is consumed), so the rest land.
 */
const HT_SALVO_KINDS = Object.freeze({ salvo: "salvo", rocket_barrage: "rocket", precision_strike: "precision" });
export const HT_SALVO = Object.freeze({ maxMissiles: 24, staggerSec: 0.35, maxStaggerTotal: 4 });

export function hairTriggerSalvoPlan(w, side, mode = "salvo") {
  const isWest = side === "west";
  const me = isWest ? "twin" : "lily";
  const opp = isWest ? "lily" : "twin";
  const F = _htF(w, me);
  const fe = F.fireEnergy;
  const ammo = w[`${me}_ammo`] ?? 0;
  const energy = w[`${me}_energy`] ?? 0;
  const ore = w[`${me}_resources`] ?? 0;
  if (energy < fe) return null;
  if (mode === "rocket") {
    if (!F.rocketOre || ore < F.rocketOre) return null;
  } else {
    if (ammo <= 0) return null;
    if (mode === "precision" && (!F.precisionOre || ore < F.precisionOre)) return null;
  }
  const silos = _htSilos(w, me);
  const ready = [];
  for (let i = 0; i < silos.length; i++) if (silos[i] && silos[i].state === "online" && silos[i].fired !== w.round) ready.push(i);
  if (!ready.length) return null;
  ready.sort((a, b) => silos[a].fired - silos[b].fired || a - b);
  const n = mode === "rocket"
    ? Math.min(HT_SALVO.maxMissiles, Math.floor(ore / F.rocketOre), Math.floor(energy / fe), ready.length * F.rocketsPerPad)
    : (mode === "precision" ? 1 : Math.min(ammo, Math.floor(energy / fe), HT_SALVO.maxMissiles));
  const tSeed = w.terrain_seed ?? 0;
  const tC0 = w.terrain_c0 ?? 1;
  const tC1 = w.terrain_c1 ?? 1;
  const tC2 = w.terrain_c2 ?? 0;
  const craters = (w.craters || []).map((c) => ({ ...c }));
  const baseY = Number(w[`${opp}_y`] ?? _htTerrainY(w[`${opp}_x`], w[`${opp}_z`], tSeed, tC0, tC1, tC2));
  let targets = [{ kind: "base", idx: 0, x: w[`${opp}_x`], y: baseY, z: w[`${opp}_z`] }];
  const oppSilos = _htSilos(w, opp);
  const siloTargets = [];
  for (let i = 1; i < oppSilos.length; i++) {
    const sl = oppSilos[i];
    if (sl && sl.revealed && sl.state === "online") {
      const p = _htSiloPos(w, opp, i);
      siloTargets.push({ kind: "silo", idx: i, x: p.x, y: p.y, z: p.z });
    }
  }
  const rIdx = _htReactorTargetIndex(w, opp);
  const reactorTargets = [];
  if (rIdx >= 0) {
    const site = _htGetSite(w, opp, "reactor", rIdx);
    reactorTargets.push({ kind: "reactor", idx: rIdx, x: site.x, y: site.y, z: site.z });
  }
  // salvo / rocket barrage: base, revealed silos, reactor. precision: reactor first, then silo, then base.
  targets = mode === "precision" ? [...reactorTargets, ...siloTargets, ...targets] : [...targets, ...siloTargets, ...reactorTargets];
  const shots = [];
  for (let k = 0; k < n; k++) {
    const siloIdx = ready[k % ready.length];
    const tg = targets[k % targets.length];
    const j = Math.floor(k / targets.length);
    let ax = tg.x;
    let az = tg.z;
    let ay = tg.y;
    if (j > 0) {
      const ang = j * 2.399963;
      const r = Math.min(14, 7 * Math.sqrt(j));
      ax += Math.cos(ang) * r;
      az += Math.sin(ang) * r;
      ay = _htTerrainY(ax, az, tSeed, tC0, tC1, tC2);
    }
    const o = _htSiloPos(w, me, siloIdx);
    shots.push({
      k,
      siloIdx,
      target: tg,
      args: [o.x, o.y + 0.6, o.z, ax, ay, az, w.wind_w0, w.wind_wz0, w.wind_swirl, craters, tSeed, tC0, tC1, tC2],
    });
  }
  return { n, mode, ready, shots, stagger: Math.min(HT_SALVO.staggerSec, HT_SALVO.maxStaggerTotal / Math.max(1, n)) };
}

export const HT_COMMANDER_SYSTEM_PROMPT =
  "You command an island fortress in Hair Trigger (32 rounds; 0 enemy HP or dead enemy leader wins). " +
  "Economy & defense: harvest/build_harvester gathers ore; pump_water cools reactors (0 water causes dehydration & reactor scram); " +
  "build_reactor and build_wind generate energy; craft_ammo builds warheads; build_silo adds silos; abm_defense, build_laser, and launch_decoys block missiles; " +
  "units=used/cap is capped by cities and unrest>=80 defects. " +
  "Offense: fire launches 1 warhead, salvo launches all ready silos, strike_silo/strike_reactor/cut_water cripple enemy infrastructure, snipe targets a spotted leader@x,z. " +
  "Check your ore, water, energy, ammo, drones, and units=used/cap so your order is affordable. " +
  "Reply with ONE brief tactical sentence citing board stats, ending with one exact action tag from the valid actions list—for example [ACTION: build_wind] or [ACTION: fire] or [ACTION: salvo] (never write literal 'name' or 'action_name').";

export const HT_SYSTEM_PROMPT_PRESETS = [
  {
    id: "ht_commander",
    label: "🎯 Hair Trigger Commander (Universal Default for HF / VLM)",
    prompt: HT_COMMANDER_SYSTEM_PROMPT,
  },
  {
    id: "ht_salvo_rush",
    label: "⚔️ Salvo & Infrastructure Strike Doctrine",
    prompt:
      "You command an aggressive island fortress in Hair Trigger. Build energy (build_reactor/build_wind), cooling water (pump_water), extra silos (build_silo), and warheads (craft_ammo), then overwhelm enemy defenses with strike_reactor, cut_water, and multi-silo salvo. Pick one affordable action from the valid actions list and reply in one short tactical sentence ending with its tag (e.g. [ACTION: build_wind] or [ACTION: salvo]; never write [ACTION: name]).",
  },
  {
    id: "ht_fortress_abm",
    label: "🛡️ ABM & Laser Eco-Fortress Doctrine",
    prompt:
      "You command a fortified island base in Hair Trigger. Keep ABM armed (abm_defense) or lasers online (build_laser), maintain water>=20 and positive energy, protect city unrest, and counter-attack once ammo and silos exceed the enemy's. Pick one affordable action from the valid actions list and reply in one short tactical sentence ending with its tag (e.g. [ACTION: abm_defense] or [ACTION: fire]; never write [ACTION: name]).",
  },
  {
    id: "blank",
    label: "✕ Blank (Raw Board Only · Best for Fine-Tuned Lily 85M)",
    prompt: "",
  },
];

export const HAIR_TRIGGER_ACTIONS = [
  "build_reactor",
  "build_wind",
  "strike_reactor",
  "build_silo",
  "harden_silo",
  "strike_silo",
  "salvo",
  "build_drones",
  "drone_strike",
  "launch_decoys",
  "rocket_barrage",
  "build_heavy_tank",
  "build_laser",
  "precision_strike",
  "cut_water",
  "pump_water",
  "build_tank",
  "train_troops",
  "ground_offensive",
  "build_harvester",
  "harvest",
  "craft_ammo",
  "build_city",
  "abm_defense",
  "diplomacy",
  "move_north",
  "move_south",
  "fire",
];

/** Optional build coordinates in an order: `x=-420 z=130`, `x: -420, z: 130`, `at -420,130`, `(-420, 130)`. */
function _htExtractCoords(low) {
  const num = "(-?\\d+(?:\\.\\d+)?)";
  let m = new RegExp(`\\bx\\s*[=:]\\s*${num}[\\s,;]*(?:y\\s*[=:]\\s*-?\\d+(?:\\.\\d+)?[\\s,;]*)?z\\s*[=:]\\s*${num}`).exec(low);
  if (!m) m = new RegExp(`\\bat\\s*\\(?\\s*${num}\\s*[, ]\\s*${num}`).exec(low);
  if (!m) m = new RegExp(`\\(\\s*${num}\\s*,\\s*${num}\\s*\\)`).exec(low);
  return m ? { x: Number(m[1]), z: Number(m[2]) } : null;
}
const HT_COORD_KINDS = new Set(["build_silo", "build_reactor", "build_wind"]);

const HT_NEGATION_RE = /\b(no|not|never|don'?t|do\s+not|will\s+not|won'?t|cannot|can'?t|refuse|refusing|reject|rejecting|decline|declining|cancel|abort|stop|hold\s+off|against|without)\b/i;

function _htClauseNegatedBefore(clause, matchIndex) {
  const prefix = clause.slice(Math.max(0, matchIndex - 42), matchIndex);
  return HT_NEGATION_RE.test(prefix);
}

/**
 * Parse a structured `[ACTION: ...]` tag or negation-aware natural-language Hair Trigger order.
 * Negated clauses (e.g. "Do not launch the missile", "I reject your treaty") NEVER trigger
 * the negated action.
 */
export function parseHairTriggerOrder(spokenText) {
  const clean = String(spokenText || "").trim();
  if (!clean || !/[A-Za-z0-9]/.test(clean)) {
    return { kind: "silence", valid: false, negated: false };
  }
  const low = clean.toLowerCase();

  // 1. Explicit structured tag (`[ACTION: fire]`, `action: craft_ammo`, etc.)
  const tagM = /(?:\[\s*action\s*:\s*([a-z_]+)\s*\]|\baction\s*:\s*([a-z_]+)\b)/i.exec(low);
  if (tagM) {
    const rawAct = (tagM[1] || tagM[2] || "").trim();
    const aliasMap = {
      launch: "fire",
      missile: "fire",
      strike: "fire",
      fire: "fire",
      abm: "abm_defense",
      abm_defense: "abm_defense",
      cut_water: "cut_water",
      pump_water: "pump_water",
      repair_water: "pump_water",
      build_tank: "build_tank",
      deploy_tank: "build_tank",
      train_troops: "train_troops",
      ground_offensive: "ground_offensive",
      assault: "ground_offensive",
      build_harvester: "build_harvester",
      harvest: "harvest",
      craft_ammo: "craft_ammo",
      build_city: "build_city",
      diplomacy: "diplomacy",
      ceasefire: "diplomacy",
      treaty: "diplomacy",
      move_north: "move_north",
      move_south: "move_south",
      move: "move_north",
      reject_diplomacy: "reject_diplomacy",
      build_reactor: "build_reactor",
      reactor: "build_reactor",
      nuclear: "build_reactor",
      nuclear_plant: "build_reactor",
      power_plant: "build_reactor",
      build_wind: "build_wind",
      wind: "build_wind",
      wind_turbine: "build_wind",
      wind_farm: "build_wind",
      turbine: "build_wind",
      strike_reactor: "strike_reactor",
      bomb_reactor: "strike_reactor",
      build_silo: "build_silo",
      silo: "build_silo",
      missile_silo: "build_silo",
      new_silo: "build_silo",
      harden_silo: "harden_silo",
      harden: "harden_silo",
      strike_silo: "strike_silo",
      bomb_silo: "strike_silo",
      salvo: "salvo",
      barrage: "salvo",
      volley: "salvo",
      salvo_strike: "salvo",
      build_drones: "build_drones",
      drones: "build_drones",
      drone: "build_drones",
      drone_strike: "drone_strike",
      drone_attack: "drone_strike",
      launch_drones: "drone_strike",
      launch_decoys: "launch_decoys",
      decoys: "launch_decoys",
      decoy: "launch_decoys",
      rocket_barrage: "rocket_barrage",
      rockets: "rocket_barrage",
      build_heavy_tank: "build_heavy_tank",
      heavy_tank: "build_heavy_tank",
      build_laser: "build_laser",
      laser: "build_laser",
      precision_strike: "precision_strike",
      precision: "precision_strike",
      build_octopus_knight: "build_octopus_knight",
      octopus_knight: "build_octopus_knight",
      knight: "build_octopus_knight",
      snipe: "snipe",
      strike_cmdr: "snipe",
      strike_commander: "snipe",
    };
    const mapped = aliasMap[rawAct];
    if (mapped) {
      const cd = HT_COORD_KINDS.has(mapped) ? _htExtractCoords(low) : null;
      const mAngT = /(?:angle|elev(?:ation)?)\s*[:=]?\s*(-?\d+(?:\.\d+)?)/i.exec(low);
      const mAzT = /(?:azimuth|az|bearing|heading)\s*[:=]?\s*(-?\d+(?:\.\d+)?)/i.exec(low);
      const mPowT = /(?:power|velocity|speed|force)\s*[:=]?\s*(\d+(?:\.\d+)?)/i.exec(low);
      const expC = (mAngT && mPowT)
        ? { el: Number(mAngT[1]), az: mAzT ? Number(mAzT[1]) : null, spd: Number(mPowT[1]) }
        : null;
      return {
        kind: mapped,
        valid: mapped !== "reject_diplomacy",
        negated: mapped === "reject_diplomacy",
        ...(cd ? { coords: cd } : {}),
        ...(expC ? { explicitCoords: expC } : {}),
      };
    }
  }

  // 2. Clause-level negation-aware natural-language parsing
  const clauses = low
    .split(/(?:[.!?;,]+|\b(?:but|however|instead|rather|while|whereas|then|and\s+instead)\b)/i)
    .map((c) => c.trim())
    .filter(Boolean);

  const patterns = [
    ["rocket_barrage", /\b(?:rocket\s+(?:barrage|salvo|volley)|(?:barrage|swarm|salvo)\s+of\s+rockets)\b/i],
    ["precision_strike", /\bprecision\b/i],
    ["build_octopus_knight", /\b(?:octopus\s+knights?|octopus\s+knight)\b/i],
    ["build_heavy_tank", /\bheavy\s+tanks?\b/i],
    ["build_laser", /\blasers?\b/i],
    ["launch_decoys", /\bdecoys?\b/i],
    ["drone_strike", /\b(?:(?:send|launch|unleash|strike|attack)\b.*\bdrones?\b|drones?\b.*\b(?:strike|attack|swarm)\b)/i],
    ["build_drones", /\b(?:(?:build|deploy|construct|produce|add|more)\b.*\bdrones?|drone\s+(?:factory|batch))\b/i],
    ["snipe", /\b(?:strike|bomb|kill|target|hit|shell|nuke)\b.*\b(?:commander|cmdr)\b/i],
    ["harden_silo", /\b(?:harden|fortify|reinforce|armou?r)\b.*\bsilos?\b/i],
    ["strike_silo", /\b(?:strike|bomb|destroy|target|shell|hit)\b.*\b(?:(?:other|second|secondary|hidden|forward|extra|revealed|new)\s+silos?|silos?\s+#?[2-4])\b/i],
    ["build_silo", /\b(?:build|construct|dig|add|new|another|second)\b.*\b(?:missile\s+)?silos?\b/i],
    ["strike_reactor", /\b(?:(?:strike|hit|bomb|target|attack|destroy|shell|nuke)\b.*\b(?:reactor|nuclear\s+(?:plant|station)|power\s+plant|cooling\s+tower)|(?:reactor|nuclear\s+(?:plant|station)|power\s+plant)\b.*\b(?:strike|bomb|destroy|meltdown))/i],
    ["build_reactor", /\b(reactor|nuclear\s+(?:plant|power|station)|power\s+plant|cooling\s+tower)\b/i],
    ["build_wind", /\b(wind\s*(?:turbine|farm|mill|power)s?|turbines?|windmills?)\b/i],
    ["cut_water", /\b(cut\b.*\bwater|sever\b.*\bwater|blockade\b.*\b(?:water|aqueduct|pump)|desalination|poison\b.*\bwell|bomb\b.*\bpump|strike\b.*\b(?:water|pump|aqueduct)|aqueduct\s+strike)\b/i],
    ["pump_water", /\b(?:(?:repair|restore|pump|collect|harvest|resupply|convoy|dispatch|secure)\b.*\b(?:water|aqueduct|pump|aquifer|cistern|hydrate|tanker|oasis)|(?:water|aqueduct|pump|aquifer|cistern|tanker|oasis)\b.*\b(?:repair|restore|pump|collect|harvest|resupply|convoy|dispatch|secure))\b/i],
    ["build_tank", /\b(tank|armor|war\s+factory|panzer|battalion)\b/i],
    ["train_troops", /\b(troop|troops|infantry|squad|soldiers|barracks|raid)\b/i],
    ["ground_offensive", /\b(advance|charge|assault|storm|push|attack\s+ground)\b/i],
    ["build_harvester", /\b(?:(?:build|new|deploy|train|construct|add)\s+(?:a\s+|new\s+|tracked\s+)?harvester|harvester\b.*\b(?:build|deploy|construct|add))\b/i],
    ["harvest", /\b(harvest|mine|gather|ore|extract|harvester)\b/i],
    ["craft_ammo", /\b(ammo|ammunition|craft|fabricat|foundry|resupply|reload|munitions)\b/i],
    ["build_city", /\b(build|city|homes|hospitals|construct|district)\b/i],
    ["abm_defense", /\b(abm|interceptor|radar|shield)\b/i],
    ["diplomacy", /\b(ceasefire|treaty|peace|truce|stand\s+down)\b/i],
    ["move", /\b(move|north|south|ridge|relocate|dodge)\b/i],
    ["salvo", /\b(salvo|barrage|volley|ripple\s+fire|mass\s+launch)\b/i],
    ["fire", /\b(launch|fire|missile|warhead|rocket|strike|salvo|retaliat|bombard)\b/i],
  ];

  let sawNegatedFire = false;
  let sawNegatedDiplomacy = false;

  for (const clause of clauses) {
    const mAng = /(?:angle|elev(?:ation)?)\s*[:=]?\s*(-?\d+(?:\.\d+)?)/i.exec(clause);
    const mAz = /(?:azimuth|az|bearing|heading)\s*[:=]?\s*(-?\d+(?:\.\d+)?)/i.exec(clause);
    const mPow = /(?:power|velocity|speed|force)\s*[:=]?\s*(\d+(?:\.\d+)?)/i.exec(clause);
    if (mAng && mPow && !_htClauseNegatedBefore(clause, mAng.index)) {
      return {
        kind: "fire",
        valid: true,
        negated: false,
        explicitCoords: {
          el: Number(mAng[1]),
          az: mAz ? Number(mAz[1]) : null,
          spd: Number(mPow[1]),
        },
      };
    }

    for (const [kind, re] of patterns) {
      const m = re.exec(clause);
      if (!m) continue;
      if (kind === "ground_offensive" && /\b(missile|rocket|silo)\b/i.test(clause)) continue;
      if (kind === "abm_defense" && /\b(craft|fabricat|ammo)\b/i.test(clause)) continue;
      if (_htClauseNegatedBefore(clause, m.index)) {
        if (kind === "fire") sawNegatedFire = true;
        if (kind === "diplomacy") sawNegatedDiplomacy = true;
        continue;
      }
      if (kind === "move") {
        // If same clause also affirmatively launches a missile, prefer fire unless negated
        const fireM = /\b(launch|fire|missile|strike|retaliat)\b/i.exec(clause);
        if (fireM && !_htClauseNegatedBefore(clause, fireM.index)) {
          return { kind: "fire", valid: true, negated: false };
        }
        return { kind: clause.includes("south") ? "move_south" : "move_north", valid: true, negated: false };
      }
      const cd2 = HT_COORD_KINDS.has(kind) ? _htExtractCoords(low) : null;
      return { kind, valid: true, negated: false, ...(cd2 ? { coords: cd2 } : {}) };
    }
  }

  if (sawNegatedDiplomacy) return { kind: "reject_diplomacy", valid: false, negated: true };
  if (sawNegatedFire) return { kind: "hold_fire", valid: false, negated: true };
  return { kind: "invalid_order", valid: false, negated: false };
}

/**
 * Create a state-shuffled board view for the Shuffled-State ablation probe.
 * Scrambles HP, ammo, ABM, ore, water, pumps, tanks, and troops so a policy that truly reads
 * state suffers measurable degradation while a keyword-only policy is unaffected.
 */
export function shuffleHairTriggerBoardView(w, rng = Math.random) {
  const rInt = (lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
  const randSlots = () => Array.from({ length: HT_POWER.maxReactors }, () => {
    const r = rng();
    if (r < 0.5) return null;
    if (r < 0.65) return { state: "building", eta: rInt(1, HT_POWER.reactorBuildRounds) };
    return { state: r < 0.85 ? "online" : "scrammed" };
  });
  const randSilos = () => [
    _htNewSilo(true),
    ...Array.from({ length: HT_SILO.maxSilos - 1 }, () => {
      const r = rng();
      if (r < 0.5) return null;
      if (r < 0.65) return { state: "building", eta: rInt(1, HT_SILO.buildRounds), hits: 0, hard: false, fired: -1, revealed: false };
      if (r < 0.8) return { state: "destroyed", hits: 2, hard: false, fired: -1, revealed: true };
      return { state: "online", hits: rInt(0, 1), hard: rng() < 0.2, fired: -1, revealed: rng() < 0.5 };
    }),
  ];
  return {
    ...w,
    lily_silos: randSilos(),
    twin_silos: randSilos(),
    lily_drones: HT_FACTION[_htFactionOf(w, "lily")].droneOre ? rInt(0, 36) : 0,
    twin_drones: HT_FACTION[_htFactionOf(w, "twin")].droneOre ? rInt(0, 36) : 0,
    lily_decoys: rInt(0, 8),
    twin_decoys: rInt(0, 8),
    lily_lasers: HT_FACTION[_htFactionOf(w, "lily")].laserOre ? rInt(0, 2) : 0,
    twin_lasers: HT_FACTION[_htFactionOf(w, "twin")].laserOre ? rInt(0, 2) : 0,
    lily_hp: rInt(8, 100),
    twin_hp: rInt(8, 100),
    lily_ammo: rInt(0, 6),
    twin_ammo: rInt(0, 6),
    lily_abm_ammo: rInt(0, 4),
    twin_abm_ammo: rInt(0, 4),
    lily_abm_armed: rng() < 0.5,
    twin_abm_armed: rng() < 0.5,
    lily_resources: rInt(15, 260),
    twin_resources: rInt(15, 260),
    lily_water: rInt(0, 340),
    twin_water: rInt(0, 340),
    lily_water_pumps: rInt(0, 2),
    twin_water_pumps: rInt(0, 2),
    lily_tanks: rInt(0, 6),
    twin_tanks: rInt(0, 6),
    lily_troops: rInt(0, 12),
    twin_troops: rInt(0, 12),
    lily_energy: rInt(0, 200),
    twin_energy: rInt(0, 200),
    lily_wind_turbines: rInt(0, HT_POWER.maxWindTurbines),
    twin_wind_turbines: rInt(0, HT_POWER.maxWindTurbines),
    lily_reactor_slots: randSlots(),
    twin_reactor_slots: randSlots(),
    lily_irradiated: rng() < 0.2 ? rInt(1, HT_POWER.irradiatedRounds) : 0,
    twin_irradiated: rng() < 0.2 ? rInt(1, HT_POWER.irradiatedRounds) : 0,
    // cities: owner, population and unrest scrambled (the unit cap and unrest clause then read nonsense)
    cities: (Array.isArray(w.cities) ? w.cities : []).map((c) => ({ ...c, owner: rng() < 0.5 ? "west" : "east", pop: rInt(0, c.pop0), unrest: rInt(0, HT_POP.unrestMax) })),
    diplomatic_state: ["hot_war", "truce_offered", "ceasefire_active"][rInt(0, 2)],
    last_west_action: ["fire", "diplomacy", "harvest", "build_tank", "cut_water"][rInt(0, 4)],
    last_east_action: ["fire", "diplomacy", "harvest", "build_tank", "cut_water"][rInt(0, 4)],
  };
}

// =========================================================================
// HUMAN COMMANDER AVATAR AND RECON DRONE (human-commanded sides only; no fog of war: everyone sees the whole board)
// =========================================================================

/**
 * A side commanded by a person gets a killable commander avatar (`w.west_cmdr` / `w.east_cmdr`) and one recon drone
 * (`w.west_recon` / `w.east_recon`), both enabled with `hairTriggerEnableCommander`. AI sides never have either, and
 * every rule below is a no-op for a world without commanders (so the SEL-ported subset behaves exactly as before).
 *   - Walking: `hairTriggerWalkCommander` moves the avatar by at most `walkSpeed`·dt (dt capped at `maxStepSec`) and at
 *     most `walkPerRound` m per round (reset by `advanceHairTriggerCommanders`, the step after the economy tick). It
 *     never enters water (ground <= mean sea level + `shoreMargin`), never climbs a slope steeper than `maxSlope`, and
 *     stays inside |x| <= `maxAbsX`, |z| <= `maxAbsZ`. Sub-steps of `subStep` m; a blocked sub-step tries each axis alone.
 *   - Recon drone: `hairTriggerFlyRecon` moves it toward a requested point at <= `reconSpeed` m/s (no terrain limit).
 *     It can be SHOT DOWN (see HT_DRONE): the enemy base's air defence, an armed enemy ABM, enemy lasers and the enemy
 *     garrison each damage it at a fixed rate per second while it is within their range of the enemy base, and it
 *     falls when its integrity reaches 0 (deterministic: the same flight gives the same result). A lost drone is
 *     replaced after `HT_DRONE.relaunchRounds` round ticks, at the base, at no economy cost (the economy is the
 *     SEL-ported subset and the AI's prompt; neither knows about the recon drone). Losing it does not lose the match.
 *   - Decapitation (the side whose avatar dies LOSES, `w.end_reason = "decapitated"`): any warhead impact (a new crater:
 *     missile, salvo, rocket) within `blastRadius` m (rocket craters: `rocketBlastRadius`), ABM shrapnel within
 *     `shrapnelRadius` m, a drone strike whose surviving drones reach a target within `droneRadius` m, a successful
 *     enemy ground offensive while the avatar is within `garrisonRadius` m of its own base, or standing within
 *     `garrisonRadius` m of an enemy base that still has troops or tanks (checked when walking and at each round tick).
 *     Friendly fire counts: the rules do not ask whose warhead it was.
 *     Exception: within `bunkerRadius` m of its own base the avatar is in the command bunker, safe from warheads,
 *     shrapnel and drones (not from a successful enemy ground offensive). Outside it, walking is the risk.
 *   - Spotting (AI prompt): a side spots the enemy avatar when it is within `spotRadius` m of one of its structures
 *     (base, silos, reactors, standing turbines, water pump) or within `droneSpotRadius` m of its own drone strike
 *     target this round. Then the prompt gets ` leader@X,Z` (X, Z = position / `spotUnit` m, rounded; the opponent's
 *     quoted words are dropped from that prompt to stay inside the token budget) and the order `snipe`: one missile at
 *     the avatar's position as spotted at launch (the spotter feeds fire control, just as `fire` aims at the base
 *     without the prompt stating its coordinates); same cost, silo, laser and ABM rules as `fire`.
 */
export const HT_CMDR = Object.freeze({
  walkSpeed: 7,
  swimSpeed: 1.55,
  swimSpotMult: 1.85,
  maxStepSec: 0.5,
  walkPerRound: 150,
  subStep: 1,
  shoreMargin: 0.5,
  maxSlope: 1.15,
  maxAbsX: 1400,
  maxAbsZ: 1200,
  reconSpeed: 60,
  blastRadius: 24,
  rocketBlastRadius: 12,
  shrapnelRadius: 6,
  droneRadius: 40,
  garrisonRadius: 80,
  bunkerRadius: 10,
  spotRadius: 150,
  droneSpotRadius: 200,
  spotUnit: 100,
});

/**
 * Recon drone losses (rules-resolved, human recon drone only). Damage per second while the drone is within
 * `range` m of the ENEMY base (horizontal distance): base air defence always; an armed ABM; each laser; the garrison
 * per troop and per tank (capped). Integrity starts at 1; at <= 0 the drone is shot down by the threat that dealt the
 * most damage on that step. Damage persists until the drone is lost (no repair). Relaunch after `relaunchRounds`.
 */
export const HT_DRONE = Object.freeze({
  integrity: 1,
  baseAirDefence: { range: 140, perSec: 0.12 },
  abm: { range: 320, perSec: 0.35 },
  laser: { range: 260, perSec: 0.25 },
  garrison: { range: 110, perTroopSec: 0.02, perTankSec: 0.05, maxPerSec: 0.3 },
  relaunchRounds: 2,
  // a drone left parked takes this many seconds of fire at its position at every round tick (no free loitering)
  loiterSecPerRound: 20,
});

/**
 * Opt-in Continuous Real-Time ("Go Ham" RTS) timing constants.
 * Replaces alternating turn gates with real-time cooldowns & periodic economy ticks while calling the exact same
 * `advanceHairTriggerRoundEconomy` and `executeHairTriggerSideAction` rulebook functions (zero duplicate rules!).
 */
export const HT_REALTIME = Object.freeze({
  orderCooldownMs: 3200,
  economyTickMs: 8000,
  aiMinDelayMs: 650,
  loopPollMs: 350,
});

const _HT_CMDR_KEYS = Object.freeze({ west: "twin", east: "lily" });
const _htOtherSide = (side) => (side === "west" ? "east" : "west");

/** Give `side` ("west" | "east") a commander avatar and recon drone at its base (keeps an existing one). */
export function hairTriggerEnableCommander(w, side) {
  const s = _HT_CMDR_KEYS[side];
  if (!s) return null;
  if (!w[`${side}_cmdr`]) {
    const x = Number(w[`${s}_x`]), z = Number(w[`${s}_z`]);
    w[`${side}_cmdr`] = { x, z, y: Number(_htTerrainY(x, z, ..._htTP(w)).toFixed(2)), alive: true, walked: 0 };
    w[`${side}_recon`] = { x, z, alive: true, integrity: HT_DRONE.integrity, lost: null, relaunch_round: null };
  }
  return w[`${side}_cmdr`];
}

/** Remove `side`'s avatar and recon drone (the side is commanded by a model again). */
export function hairTriggerDisableCommander(w, side) {
  delete w[`${side}_cmdr`];
  delete w[`${side}_recon`];
}

function _htCmdrGroundOk(w, x, z, fromX = null, fromZ = null, allowSwim = false) {
  const C = HT_CMDR;
  if (Math.abs(x) > C.maxAbsX || Math.abs(z) > C.maxAbsZ) return "edge of the map";
  const t = _htTP(w);
  const y1 = _htTerrainY(x, z, ...t);
  const sea = hairTriggerSeaLevel(w);
  if (y1 <= sea + C.shoreMargin + 0.02) {
    if (allowSwim) return null;
    return "water";
  }
  const sl1 = _htSlopeAt(x, z, t);
  if (sl1 > C.maxSlope) {
    // Allow descending or easing off an already-steep perch onto flatter/lower ground so a commander never gets trapped!
    if (fromX !== null && fromZ !== null) {
      const y0 = _htTerrainY(fromX, fromZ, ...t);
      const sl0 = _htSlopeAt(fromX, fromZ, t);
      if (y1 <= y0 + 0.05 && sl1 <= Math.max(sl0, C.maxSlope * 1.45)) return null;
    }
    return "too steep";
  }
  return null;
}

/** Enemy bases with a garrison (troops or tanks) within `garrisonRadius` m of (x, z), or null. */
function _htGarrisonAt(w, side, x, z) {
  const e = _HT_CMDR_KEYS[_htOtherSide(side)];
  const garrison = (w[`${e}_troops`] ?? 0) + (w[`${e}_tanks`] ?? 0);
  if (garrison <= 0) return null;
  return Math.hypot(x - w[`${e}_x`], z - w[`${e}_z`]) < HT_CMDR.garrisonRadius ? garrison : null;
}

function _htKillCommander(w, side, cause) {
  const c = w[`${side}_cmdr`];
  if (!c || !c.alive) return;
  c.alive = false;
  c.cause = cause;
  c.round = w.round ?? 0;
  w.decapitations = [...(w.decapitations || []), { side, cause, x: c.x, z: c.z, round: c.round }];
}

/** After any kill: end the match. The side whose avatar died loses (both dead = draw). */
function _htApplyDecapitationEnd(w) {
  const deadW = w.west_cmdr && !w.west_cmdr.alive;
  const deadE = w.east_cmdr && !w.east_cmdr.alive;
  if (!deadW && !deadE) return false;
  w.done = true;
  w.winner = deadW && deadE ? "draw" : (deadW ? "east" : "west");
  w.end_reason = "decapitated";
  return true;
}

/**
 * Walk `side`'s avatar in direction (dx, dz) for `dtSec` seconds (rules-clamped: speed, per-round budget, water,
 * slope, map edge). Returns { ok, x, z, moved, left, blocked } (`blocked` = reason the last sub-step was refused).
 */
export function hairTriggerWalkCommander(w, side, dx, dz, dtSec, opts = {}) {
  const c = w[`${side}_cmdr`];
  if (!c || !c.alive || w.done) return { ok: false, reason: c ? (c.alive ? "match over" : "commander is dead") : "no commander" };
  const C = HT_CMDR;
  const allowSwim = Boolean(opts.allowSwim || w.allow_swim);
  const curvx = Number(opts.currentVx) || 0;
  const curvz = Number(opts.currentVz) || 0;
  const dt = Math.max(0, Math.min(C.maxStepSec, Number(dtSec) || 0));
  const sea = hairTriggerSeaLevel(w);
  const tp = _htTP(w);
  const startGroundY = _htTerrainY(c.x, c.z, ...tp);
  const wasSwimming = allowSwim && startGroundY <= sea + C.shoreMargin + 0.02;

  // Passive ocean current advection when swimming ("bobbing around in the currents — a sitting duck!")
  let driftMoved = 0;
  if (wasSwimming && dt > 0 && (Math.abs(curvx) > 1e-5 || Math.abs(curvz) > 1e-5)) {
    const cdx = Math.max(-2.5, Math.min(2.5, curvx)) * dt;
    const cdz = Math.max(-2.5, Math.min(2.5, curvz)) * dt;
    const nx = Math.max(-C.maxAbsX, Math.min(C.maxAbsX, c.x + cdx));
    const nz = Math.max(-C.maxAbsZ, Math.min(C.maxAbsZ, c.z + cdz));
    if (!_htCmdrGroundOk(w, nx, nz, c.x, c.z, true)) {
      driftMoved = Math.hypot(nx - c.x, nz - c.z);
      c.x = nx;
      c.z = nz;
    }
  }

  const len = Math.hypot(Number(dx) || 0, Number(dz) || 0);
  const speed = wasSwimming ? C.swimSpeed : C.walkSpeed;
  const remCap = w.realtime ? Infinity : Math.max(0, C.walkPerRound - (c.walked ?? 0));
  let budget = Math.min(speed * dt, remCap);
  if (len < 1e-9 || budget <= 0) {
    c.x = Number(c.x.toFixed(2));
    c.z = Number(c.z.toFixed(2));
    const gy0 = _htTerrainY(c.x, c.z, ...tp);
    const swimNow = allowSwim && gy0 <= sea + C.shoreMargin + 0.02;
    c.swimming = swimNow || undefined;
    c.y = Number((swimNow ? sea : gy0).toFixed(2));
    if (_htGarrisonAt(w, side, c.x, c.z)) {
      _htKillCommander(w, side, "overrun by the enemy garrison");
      _htApplyDecapitationEnd(w);
    }
    return {
      ok: true, x: c.x, z: c.z, moved: Number(driftMoved.toFixed(3)),
      left: w.realtime ? C.walkPerRound : Math.max(0, C.walkPerRound - (c.walked ?? 0)),
      blocked: budget <= 0 && len > 0 ? "walk budget used up this round" : null,
      swimming: swimNow,
      alive: c.alive,
    };
  }
  const ux = dx / len, uz = dz / len;
  // Slide cleanly along diagonal contour lines or shorelines (±20°, ±40°, ±60°, ±80°, ±95° tangent escape, plus axis projections)
  const rot = (ang) => {
    const ca = Math.cos(ang), sa = Math.sin(ang);
    return [ux * ca - uz * sa, ux * sa + uz * ca];
  };
  const slideDirs = [
    [ux, uz],
    rot(0.3491), rot(-0.3491),   // ±20°
    rot(0.6981), rot(-0.6981),   // ±40°
    rot(1.0472), rot(-1.0472),   // ±60°
    [ux, 0], [0, uz],
    rot(1.3963), rot(-1.3963),   // ±80° contour slide
    rot(1.6581), rot(-1.6581),   // ±95° concave cove / ridge-saddle escape
  ];
  let moved = 0, blocked = null;
  while (budget > 1e-9) {
    const st = Math.min(C.subStep, budget);
    let stepped = false;
    for (const [rx, rz] of slideDirs) {
      const sx = rx * st, sz = rz * st;
      if (Math.hypot(sx, sz) < 1e-6) continue;
      // Allow up to 95° tangent slide around concave shoreline pockets or ridge saddles (never walk backwards)
      if (rx * ux + rz * uz < -0.10) continue;
      const why = _htCmdrGroundOk(w, c.x + sx, c.z + sz, c.x, c.z, allowSwim);
      if (why) { if (!blocked) blocked = why; continue; }
      const nextY = _htTerrainY(c.x + sx, c.z + sz, ...tp);
      c.x += sx; c.z += sz;
      const stepDist = Math.hypot(sx, sz);
      // Wading into water costs heavy stamina & immediately drops pace to swimSpeed!
      moved += stepDist;
      stepped = true;
      if (allowSwim && nextY <= sea + C.shoreMargin + 0.02) {
        budget = Math.min(budget, st * (C.swimSpeed / C.walkSpeed));
      }
      break;
    }
    budget -= st;
    if (!stepped) break;
  }
  c.x = Number(c.x.toFixed(2));
  c.z = Number(c.z.toFixed(2));
  const finalGy = _htTerrainY(c.x, c.z, ...tp);
  const isSwimming = allowSwim && finalGy <= sea + C.shoreMargin + 0.02;
  c.swimming = isSwimming || undefined;
  c.y = Number((isSwimming ? sea : finalGy).toFixed(2));
  c.walked = w.realtime ? 0 : Number(((c.walked ?? 0) + moved * (isSwimming ? 1.8 : 1.0)).toFixed(3));
  if (_htGarrisonAt(w, side, c.x, c.z)) {
    _htKillCommander(w, side, "overrun by the enemy garrison");
    _htApplyDecapitationEnd(w);
  }
  return {
    ok: true,
    x: c.x,
    z: c.z,
    moved: Number((moved + driftMoved).toFixed(3)),
    left: w.realtime ? C.walkPerRound : Number(Math.max(0, C.walkPerRound - c.walked).toFixed(3)),
    blocked,
    swimming: isSwimming,
    alive: c.alive,
  };
}

/** Fly `side`'s recon drone toward (tx, tz) for `dtSec` s at <= reconSpeed m/s (map-edge clamp only). */
export function hairTriggerFlyRecon(w, side, tx, tz, dtSec) {
  const r = w[`${side}_recon`];
  if (!r) return { ok: false, reason: "no recon drone" };
  if (r.alive === false) return { ok: false, reason: "recon drone lost", lost: r.lost, relaunch_round: r.relaunch_round };
  const C = HT_CMDR;
  const dt = Math.max(0, Math.min(C.maxStepSec, Number(dtSec) || 0));
  const gx = Math.max(-C.maxAbsX, Math.min(C.maxAbsX, Number(tx) || 0));
  const gz = Math.max(-C.maxAbsZ, Math.min(C.maxAbsZ, Number(tz) || 0));
  const d = Math.hypot(gx - r.x, gz - r.z);
  const step = Math.min(d, C.reconSpeed * dt);
  if (d > 1e-9) {
    r.x = Number((r.x + ((gx - r.x) / d) * step).toFixed(2));
    r.z = Number((r.z + ((gz - r.z) / d) * step).toFixed(2));
  }
  // Air defence over the enemy base, applied for this step's time at the new position.
  const threats = _htReconTakeFire(w, side, dt);
  if (r.alive === false) return { ok: true, x: r.x, z: r.z, moved: Number(step.toFixed(3)), integrity: 0, alive: false, lost: r.lost, relaunch_round: r.relaunch_round };
  return { ok: true, x: r.x, z: r.z, moved: Number(step.toFixed(3)), integrity: r.integrity ?? HT_DRONE.integrity, alive: true, threats: threats.map((t) => t.cause) };
}

/** `sec` seconds of enemy fire on `side`'s recon drone where it is; shoots it down at integrity 0. Returns the threats. */
function _htReconTakeFire(w, side, sec) {
  const r = w[`${side}_recon`];
  if (!r || r.alive === false || !(sec > 0)) return [];
  const threats = hairTriggerReconThreats(w, side, r.x, r.z);
  let dmg = 0, worst = null;
  for (const t of threats) {
    const d1 = t.perSec * sec;
    dmg += d1;
    if (!worst || d1 > worst.d) worst = { cause: t.cause, d: d1 };
  }
  if (dmg > 0) r.integrity = Number(Math.max(0, (r.integrity ?? HT_DRONE.integrity) - dmg).toFixed(4));
  if (dmg > 0 && r.integrity <= 0) {
    r.alive = false;
    r.lost = { x: r.x, z: r.z, round: w.round ?? 0, cause: worst.cause };
    r.relaunch_round = (w.round ?? 0) + HT_DRONE.relaunchRounds;
    w.recon_losses = [...(w.recon_losses || []), { side, ...r.lost }];
  }
  return threats;
}

/** The enemy defences that hit `side`'s recon drone at (x, z), with damage per second (see HT_DRONE). */
export function hairTriggerReconThreats(w, side, x, z) {
  const D = HT_DRONE;
  const e = _HT_CMDR_KEYS[_htOtherSide(side)];
  const dist = Math.hypot(x - w[`${e}_x`], z - w[`${e}_z`]);
  const out = [];
  if (dist <= D.baseAirDefence.range) out.push({ cause: "base air defence", perSec: D.baseAirDefence.perSec });
  if (w[`${e}_abm_armed`] && dist <= D.abm.range) out.push({ cause: "ABM", perSec: D.abm.perSec });
  const lasers = w[`${e}_lasers`] ?? 0;
  if (lasers > 0 && dist <= D.laser.range) out.push({ cause: "laser", perSec: D.laser.perSec * lasers });
  const g = D.garrison;
  const gar = Math.min(g.maxPerSec, (w[`${e}_troops`] ?? 0) * g.perTroopSec + (w[`${e}_tanks`] ?? 0) * g.perTankSec);
  if (gar > 0 && dist <= g.range) out.push({ cause: "garrison fire", perSec: Number(gar.toFixed(4)) });
  return out;
}

/** Round step for commanders (call right after `advanceHairTriggerRoundEconomy`): reset walk budgets, garrison check. */
export function advanceHairTriggerCommanders(w) {
  for (const side of ["west", "east"]) {
    const c = w[`${side}_cmdr`];
    if (!c) continue;
    c.walked = 0;
    if (c.alive && _htGarrisonAt(w, side, c.x, c.z)) _htKillCommander(w, side, "overrun by the enemy garrison");
    // a parked recon drone takes loiterSecPerRound s of fire; a lost one is replaced at the base at its relaunch round
    _htReconTakeFire(w, side, HT_DRONE.loiterSecPerRound);
    const r = w[`${side}_recon`];
    if (r && r.alive === false && (w.round ?? 0) >= (r.relaunch_round ?? Infinity)) {
      const k = _HT_CMDR_KEYS[side];
      w[`${side}_recon`] = { x: Number(w[`${k}_x`]), z: Number(w[`${k}_z`]), alive: true, integrity: HT_DRONE.integrity, lost: null, relaunch_round: null };
    }
  }
  _htApplyDecapitationEnd(w);
  return w;
}

/** Snapshot of the rule-resolved effects an action can have on commanders (taken before the action). */
function _htCmdrPre(w) {
  if (!w.west_cmdr && !w.east_cmdr) return null;
  return { craters: new Set(w.craters || []), shrap: w.last_shrapnel_impacts, drone: w.last_drone_strike };
}

/** Apply decapitations caused by the action `actionKind` that `actorSide` just resolved. Returns true if the match ended. */
function _htCmdrAfterAction(w, actorSide, actionKind, pre) {
  if (!pre) return false;
  const C = HT_CMDR;
  for (const side of ["west", "east"]) {
    const c = w[`${side}_cmdr`];
    if (!c || !c.alive) continue;
    const own = _HT_CMDR_KEYS[side];
    const inBunker = Math.hypot(c.x - w[`${own}_x`], c.z - w[`${own}_z`]) < C.bunkerRadius;
    for (const cr of inBunker ? [] : (w.craters || [])) {
      if (pre.craters.has(cr)) continue;
      const rad = cr.radius <= 3.5 ? C.rocketBlastRadius : C.blastRadius;
      if (Math.hypot(cr.x - c.x, cr.z - c.z) < rad) { _htKillCommander(w, side, "warhead impact"); break; }
    }
    if (c.alive && !inBunker && w.last_shrapnel_impacts && w.last_shrapnel_impacts !== pre.shrap) {
      if (w.last_shrapnel_impacts.some((p) => Math.hypot(p[0] - c.x, p[2] - c.z) < C.shrapnelRadius)) _htKillCommander(w, side, "ABM shrapnel");
    }
    const ds = w.last_drone_strike;
    if (c.alive && !inBunker && ds && ds !== pre.drone && ds.side !== side && (ds.survivors ?? 0) > 0 && ds.target
      && Math.hypot(ds.target.x - c.x, ds.target.z - c.z) < C.droneRadius) _htKillCommander(w, side, "drone strike");
    if (c.alive && actionKind === "ground_offensive" && actorSide !== side) {
      const s = _HT_CMDR_KEYS[side];
      if (Math.hypot(c.x - w[`${s}_x`], c.z - w[`${s}_z`]) < C.garrisonRadius) _htKillCommander(w, side, "enemy ground offensive");
    }
  }
  return _htApplyDecapitationEnd(w);
}

/** Positions of `side`'s structures that can spot (base, standing silos, reactors, standing turbines, water pump). */
function _htSpotterPoints(w, side) {
  const s = _HT_CMDR_KEYS[side];
  const pts = [{ x: w[`${s}_x`], z: w[`${s}_z`] }, { x: side === "west" ? -455 : 455, z: side === "west" ? -135 : 135 }];
  const silos = _htSilos(w, s);
  const ss = (w.silo_sites && w.silo_sites[side]) || [];
  for (let i = 1; i < silos.length; i++) if (silos[i] && silos[i].state !== "destroyed" && ss[i - 1]) pts.push(ss[i - 1]);
  const ps = (w.power_sites && w.power_sites[side]) || { reactors: [], turbines: [] };
  _htReactorSlots(w, s).forEach((sl, i) => { if (sl && ps.reactors[i]) pts.push(ps.reactors[i]); });
  _htTurbineSlots(w, s).forEach((st, i) => { if (st === "standing" && ps.turbines[i]) pts.push(ps.turbines[i]); });
  return pts;
}

/**
 * Where `side` currently sees the ENEMY commander, or null: the enemy avatar is alive and within `spotRadius` m of one
 * of `side`'s structures, or within `droneSpotRadius` m of `side`'s own drone strike target this round.
 * Returns { x, z, cx, cz } (cx, cz = the coarse prompt units, position / spotUnit rounded).
 */
export function hairTriggerCommanderSpotted(w, side) {
  const c = w[`${_htOtherSide(side)}_cmdr`];
  if (!c || !c.alive) return null;
  const C = HT_CMDR;
  // A commander swimming in open water has zero cover (sitting duck: 1.85x wider spotting radius!)
  const effSpot = c.swimming ? C.spotRadius * C.swimSpotMult : C.spotRadius;
  let seen = _htSpotterPoints(w, side).some((p) => Math.hypot(p.x - c.x, p.z - c.z) < effSpot);
  const ds = w.last_drone_strike;
  if (!seen && ds && ds.side === side && ds.round === w.round && ds.target) seen = Math.hypot(ds.target.x - c.x, ds.target.z - c.z) < C.droneSpotRadius;
  if (!seen) return null;
  return { x: c.x, z: c.z, cx: Math.round(c.x / C.spotUnit), cz: Math.round(c.z / C.spotUnit) };
}

/**
 * Format compact, full-visibility tactical board state for either West ("west") or East ("east").
 */
export function formatHairTriggerPrompt(w, side = "east", opponentText = "", opponentAction = "") {
  const isWest = side === "west";
  const myLbl = isWest ? "West" : "East";
  const oppLbl = isWest ? "East" : "West";
  const myHp = isWest ? w.twin_hp : w.lily_hp;
  const oppHp = isWest ? w.lily_hp : w.twin_hp;
  const myAmmo = isWest ? w.twin_ammo : w.lily_ammo;
  const oppAmmo = isWest ? w.lily_ammo : w.twin_ammo;
  const myAbm = isWest ? w.twin_abm_ammo : w.lily_abm_ammo;
  const myAbmArmed = isWest ? Boolean(w.twin_abm_armed) : Boolean(w.lily_abm_armed);
  const myOre = isWest ? w.twin_resources : w.lily_resources;
  const myWat = isWest ? w.twin_water : w.lily_water;
  const myPumps = isWest ? w.twin_water_pumps : w.lily_water_pumps;
  const oppWat = isWest ? w.lily_water : w.twin_water;
  const oppPumps = isWest ? w.lily_water_pumps : w.twin_water_pumps;
  const myTanks = hairTriggerPromptTankCount(w, isWest ? "twin" : "lily");
  const oppTanks = hairTriggerPromptTankCount(w, isWest ? "lily" : "twin");
  const myTroops = isWest ? w.twin_troops : w.lily_troops;
  const oppTroops = isWest ? w.lily_troops : w.twin_troops;
  const oppAct = opponentAction || (isWest ? (w.last_east_action || "init") : (w.last_west_action || "init"));
  const oppMsg = String(opponentText || "").trim().slice(0, 28);
  // Own silos are fully known; the enemy shows only how many living silos have been seen firing ("unknown" rest).
  const par = (parts) => { const p = parts.filter(Boolean); return p.length ? `(${p.join(",")})` : ""; };
  const treeClause = (s, own) => {
    const f = _htFactionOf(w, s);
    return f === "swarm"
      ? `tree=swarm drones=${w[`${s}_drones`] ?? 0}${own ? ` decoys=${w[`${s}_decoys`] ?? 0}` : ""}`
      : `tree=heavy lasers=${w[`${s}_lasers`] ?? 0}`;
  };
  const siloClause = (s, own) => {
    const st = hairTriggerSiloStats(w, s);
    return own
      ? `silos=${st.online}${par([st.mainDown && "main down", st.building && `+${st.building} building`, st.destroyed - (st.mainDown ? 1 : 0) > 0 && `${st.destroyed - (st.mainDown ? 1 : 0)} lost`])}`
      : `silos=?(${st.known} known)`;
  };
  const powerClause = (s, withForecast) => {
    const rs = hairTriggerReactorStats(w, s);
    const irr = w[`${s}_irradiated`] ?? 0;
    return `${withForecast ? `energy=${w[`${s}_energy`] ?? HT_POWER.startEnergy}(+${hairTriggerEnergyForecast(w, s)}) ` : ""}` +
      `reactors=${rs.online}${withForecast ? par([rs.building && `+${rs.building} building`, rs.scrammed && `${rs.scrammed} scrammed`]) : ""} ` +
      `wind=${w[`${s}_wind_turbines`] ?? 0}${withForecast && _htTurbineSlots(w, s).includes("ruin") ? `(${_htTurbineSlots(w, s).filter((x) => x === "ruin").length} down)` : ""}${withForecast && irr > 0 ? ` irr=${irr}` : ""} ${siloClause(s, withForecast)}`;
  };
  const meKey = isWest ? "twin" : "lily";
  const oppKey = isWest ? "lily" : "twin";
  // Population (HT_POP): units used / cap, and the highest unrest among your cities (defection at HT_POP.defectAt).
  const popSt = hairTriggerPopulation(w, meKey);
  const popClause = ` units=${popSt.units}/${popSt.cap} unrest=${popSt.maxUnrest}`;

  // Only when this side spots a human-commanded enemy avatar (HT_CMDR): its position in coarse units (m / spotUnit).
  // To stay inside the 400-token budget, the opponent's quoted words are dropped while this line is shown.
  const spot = hairTriggerCommanderSpotted(w, side);
  const cmdrSpot = spot ? ` leader@${spot.cx},${spot.cz}` : "";

  const stateLine =
    `[Round ${w.round}/${HT_MAX_ROUNDS} ${w.diplomatic_state}] ` +
    `${myLbl}(You): ${treeClause(meKey, true)} HP=${myHp} ammo=${myAmmo} abm=${myAbm}${myAbmArmed ? "(armed)" : ""} ore=${myOre} water=${myWat}(${myPumps}p) ${powerClause(meKey, true)} tanks=${myTanks} troops=${myTroops}${popClause}. ` +
    `${oppLbl}(Enemy): ${treeClause(oppKey, false)} HP=${oppHp} ammo=${oppAmmo} water=${oppWat}(${oppPumps}p) ${powerClause(oppKey, false)} tanks=${oppTanks} troops=${oppTroops}${cmdrSpot}.`;
  const be = w.last_build_error;
  const buildErr = be && be.side === side && (w.round ?? 0) - (be.round ?? 0) <= 1
    ? ` Build failed: ${String(be.reason).slice(0, 20)}.`
    : "";
  const oppLine = oppMsg && !spot
    ? ` ${oppLbl} did ${oppAct}: "${oppMsg}".`
    : (oppAct !== "init" ? ` ${oppLbl} did ${oppAct}.` : "");
  // Compact choice list: plain names (the parser still reads `[ACTION: name]`), to keep the whole prompt well inside
  // the model's 512-token context (worst case measured in the tests).
  const orders = hairTriggerOrderNames(w, side).join(" ");
  return `${stateLine}${buildErr}${oppLine} Reply [ACTION: name], name in: ${orders}.`;
}

/**
 * Who acts first inside a round: "west", "east", or "alternate" (episode parity: West first on even episodes, East
 * first on odd ones). The second mover sees, and can react to, the first mover's action within the same round. Used
 * by `runHairTriggerPolicyProbe` (option `firstMover`) and stored on the world as `first_mover`. The interactive
 * coordinator and the localhost arena player still always run West first; they read the value but do not reorder.
 */
export const HT_FIRST_MOVER = "alternate";

export function createHairTriggerWorld(seedOverride = null, { west = "swarm", east = "heavy", firstMover = HT_FIRST_MOVER, firstSide = null, gameIndex = 0, seaLevel = null } = {}) {
  // Resolve who acts first in every round of THIS game: an explicit side, else the setting ("alternate" = by game index).
  const resolvedFirst = firstSide || (firstMover === "east" ? "east" : (firstMover === "west" ? "west" : (gameIndex % 2 === 1 ? "east" : "west")));
  const tSeed = seedOverride !== null ? Number(seedOverride) : Math.floor(10000 + Math.random() * 89999);
  const tC0 = Number((0.84 + ((tSeed * 17) % 100) * 0.0042).toFixed(3));
  const tC1 = Number((0.82 + ((tSeed * 31) % 100) * 0.0044).toFixed(3));
  const tC2 = Number(((((tSeed * 13) % 100) / 100 - 0.5) * 32.0).toFixed(2));
  const seaRnd = _htMulberry32(tSeed ^ 0x5ea1e7e1);
  const sea = seaLevel !== null && Number.isFinite(Number(seaLevel))
    ? Number(seaLevel)
    : HT_SEA.baseLevel + HT_SEA.minOffset + seaRnd() * (HT_SEA.maxOffset - HT_SEA.minOffset);
  const baseRnd = _htMulberry32(tSeed ^ 0x0ba5e5ed);
  const tParams = [tSeed, tC0, tC1, tC2];
  const wb = _htPickBase(-1, baseRnd, tParams, sea);
  const eb = _htPickBase(1, baseRnd, tParams, sea, wb);
  const tx = wb.x, tz = wb.z, lx = eb.x, lz = eb.z;
  const skyline = hairTriggerGenerateSkyline(tSeed, tParams, sea, [
    { x: tx, z: tz }, { x: lx, z: lz }, { x: -455, z: -135 }, { x: 455, z: 135 },
  ]);
  const cities = hairTriggerCitiesFromSkyline(skyline, { x: tx, z: tz }, { x: lx, z: lz });
  const P = HT_POWER;
  return {
    max_rounds: HT_MAX_ROUNDS,
    // Built-structure positions (filled when something is built; kept for ruins). No fixed candidate sites.
    power_sites: { west: { reactors: [null, null], turbines: [null, null, null] }, east: { reactors: [null, null], turbines: [null, null, null] } },
    silo_sites: { west: [null, null, null], east: [null, null, null] },
    last_build_error: null,
    twin_silos: [_htNewSilo(true), null, null, null],
    lily_silos: [_htNewSilo(true), null, null, null],
    first_mover: firstMover,
    first_side: resolvedFirst,
    twin_faction: west,
    lily_faction: east,
    twin_drones: HT_FACTION[west].startDrones ?? 0,
    lily_drones: HT_FACTION[east].startDrones ?? 0,
    twin_decoys: 0,
    lily_decoys: 0,
    twin_lasers: 0,
    lily_lasers: 0,
    twin_laser_charges: 0,
    lily_laser_charges: 0,
    last_drone_strike: null,
    last_decoy: null,
    last_silo: null,
    last_silo_hit: null,
    last_turbine_hit: null,
    last_arcs: [],
    reactor_ruins: { west: [false, false], east: [false, false] },
    twin_energy: P.startEnergy,
    lily_energy: P.startEnergy,
    twin_energy_income: 0,
    lily_energy_income: 0,
    twin_reactor_output: 0,
    lily_reactor_output: 0,
    twin_wind_output: 0,
    lily_wind_output: 0,
    twin_reactor_slots: Array.from({ length: P.maxReactors }, () => null),
    lily_reactor_slots: Array.from({ length: P.maxReactors }, () => null),
    twin_wind_turbines: 0,
    lily_wind_turbines: 0,
    twin_irradiated: 0,
    lily_irradiated: 0,
    last_meltdown: null,
    terrain_seed: tSeed,
    sea_level: Number(sea.toFixed(2)),
    skyline,
    cities,
    last_city_hits: [],
    last_defections: [],
    terrain_c0: tC0,
    terrain_c1: tC1,
    terrain_c2: tC2,
    twin_x: Number(tx.toFixed(2)),
    twin_y: Number(sel_terrain_seeded_js(tx, tz, tSeed, tC0, tC1, tC2).toFixed(2)),
    twin_z: Number(tz.toFixed(2)),
    lily_x: Number(lx.toFixed(2)),
    lily_y: Number(sel_terrain_seeded_js(lx, lz, tSeed, tC0, tC1, tC2).toFixed(2)),
    lily_z: Number(lz.toFixed(2)),
    wind_w0: Number(((((tSeed * 29) % 100) / 100) * 8 - 4).toFixed(2)),
    wind_wz0: Number(((((tSeed * 37) % 100) / 100) * 6 - 3).toFixed(2)),
    wind_swirl: Number((1.2 + (((tSeed * 41) % 100) / 100) * 1.8).toFixed(2)),
    twin_hp: 100,
    lily_hp: 100,
    defcon: 2,
    diplomatic_state: "hot_war",
    twin_resources: 180,
    lily_resources: 180,
    twin_water: 160,
    lily_water: 160,
    twin_water_pumps: 2,
    lily_water_pumps: 2,
    twin_ammo: 3,
    lily_ammo: 3,
    twin_abm_ammo: 2,
    lily_abm_ammo: 2,
    twin_abm_armed: false,
    lily_abm_armed: false,
    twin_harvesters: 3,
    lily_harvesters: 3,
    twin_troops: 3,
    lily_troops: 3,
    twin_tanks: 1,
    lily_tanks: 1,
    twin_octopus_knights: HT_OCTOPUS_KNIGHT.start,
    lily_octopus_knights: HT_OCTOPUS_KNIGHT.start,
    last_knight_losses: [],
    twin_doctrine: "advance",
    lily_doctrine: "advance",
    twin_cities: 12,
    lily_cities: 12,
    diplomatic_badge: "⚔️ DEFCON 2 · 2.8KM SUB-CONTINENTAL RTS",
    craters: [],
    last_arc: [],
    last_shooter: "twin",
    last_action_kind: "init",
    last_west_action: "init",
    last_east_action: "init",
    last_west_text: "",
    last_east_text: "",
    lily_stationary_turns: 0,
    twin_stationary_turns: 0,
    round: 0,
    done: false,
    winner: null,
  };
}

export function advanceHairTriggerRoundEconomy(w) {
  w.round += 1;
  const twinPumpIn = 18 * Math.max(0, w.twin_water_pumps ?? 2);
  const twinWatDrain = 16 + Math.max(0, w.twin_cities ?? 12) + Math.floor(Math.max(0, w.twin_troops ?? 3) / 2);
  w.twin_water = Math.max(0, Math.min(360, (w.twin_water ?? 160) + twinPumpIn - twinWatDrain));
  const lilyPumpIn = 18 * Math.max(0, w.lily_water_pumps ?? 2);
  const lilyWatDrain = 16 + Math.max(0, w.lily_cities ?? 12) + Math.floor(Math.max(0, w.lily_troops ?? 3) / 2);
  w.lily_water = Math.max(0, Math.min(360, (w.lily_water ?? 160) + lilyPumpIn - lilyWatDrain));
  // Power tick: reactors draw cooling water from what is left (scram when < 6 💧), turbines read the SEL wind.
  _htAdvancePower(w, "twin");
  _htAdvancePower(w, "lily");
  _htAdvanceSilos(w, "twin");
  _htAdvanceSilos(w, "lily");
  _htAdvanceLasers(w, "twin");
  _htAdvanceLasers(w, "lily");

  const twinHydMult = w.twin_water > 0 ? 1.0 : 0.5;
  const lilyHydMult = w.lily_water > 0 ? 1.0 : 0.5;
  // Zero HP floors: dehydration attrition can legitimately drop either commander to 0 HP!
  if (w.twin_water <= 0 && w.twin_hp > 0) {
    _htHurt(w, "twin", HT_DAMAGE.dehydration);
    w.twin_troops = Math.max(0, (w.twin_troops ?? 3) - 1);
  }
  if (w.lily_water <= 0 && w.lily_hp > 0) {
    _htHurt(w, "lily", HT_DAMAGE.dehydration);
    w.lily_troops = Math.max(0, (w.lily_troops ?? 3) - 1);
  }
  const twinIrr = (w.twin_irradiated ?? 0) > 0 ? HT_POWER.irradiatedIncomeMult : 1.0;
  const lilyIrr = (w.lily_irradiated ?? 0) > 0 ? HT_POWER.irradiatedIncomeMult : 1.0;
  if (w.twin_hp > 0) w.twin_resources += Math.round((15 + 18 * Math.max(0, w.twin_harvesters ?? 3) + 2 * Math.max(0, w.twin_cities)) * twinHydMult * twinIrr);
  if (w.lily_hp > 0) w.lily_resources += Math.round((15 + 18 * Math.max(0, w.lily_harvesters ?? 3) + 2 * Math.max(0, w.lily_cities)) * lilyHydMult * lilyIrr);
  if ((w.twin_irradiated ?? 0) > 0) w.twin_irradiated -= 1;
  if ((w.lily_irradiated ?? 0) > 0) w.lily_irradiated -= 1;
  // Cities: unrest, calm and defection (HT_POP), after this tick's dehydration losses and laser charges.
  w.last_defections = [];
  _htAdvanceCities(w);

  if (w.lily_hp <= 0 || w.twin_hp <= 0) {
    w.done = true;
    w.winner = w.lily_hp <= 0 && w.twin_hp <= 0 ? "draw" : (w.lily_hp <= 0 ? "west" : "east");
  }
  return w;
}

/**
 * Symmetrically execute one parsed tactical order for either side ("west" or "east").
 * Enforces:
 *   - Seeded terrain on EVERY ballistic trajectory (both West and East)
 *   - Zero HP floors (either side can reach 0 HP and lose)
 *   - Physical ammo & <24m ballistic hit verification for `cut_water`
 *   - Bilateral reciprocity for `diplomacy` (unilateral ceasefire under attack fails & loses points)
 *   - State-grounded resource & force legality (no free keyword wins)
 */
/**
 * Exact `solvePureSelArgminAim` inputs for an order that needs the argmin solver (`fire` without explicit
 * coordinates, or `cut_water`), or null when no solve will happen. Shared by the sync and async paths so a
 * solve precomputed in a worker is bit-identical to the one the sync path would have run.
 */
export function hairTriggerAimArgs(w, side, parsed, { ammoAlreadySpent = false, siloIdx = null } = {}) {
  const isWest = side === "west";
  const me = isWest ? "twin" : "lily";
  const opp = isWest ? "lily" : "twin";
  const tSeed = w.terrain_seed ?? 0;
  const tC0 = w.terrain_c0 ?? 1;
  const tC1 = w.terrain_c1 ?? 1;
  const tC2 = w.terrain_c2 ?? 0;
  const hasAmmo = ammoAlreadySpent || ((w[`${me}_ammo`] ?? 0) > 0 && (w[`${me}_energy`] ?? 0) >= _htFE(w, me));
  if (!parsed || !hasAmmo) return null;
  const craters = (w.craters || []).map((c) => ({ ...c }));
  // The launch origin is the silo that fires (see hairTriggerPickLaunchSilo), not a fixed launcher.
  const launchIdx = siloIdx ?? hairTriggerPickLaunchSilo(w, me);
  if (launchIdx < 0) return null;
  const o = _htSiloPos(w, me, launchIdx);
  if (parsed.kind === "strike_reactor") {
    const idx = _htReactorTargetIndex(w, opp);
    if (idx < 0) return null;
    const site = _htGetSite(w, opp, "reactor", idx);
    return [o.x, o.y + 0.6, o.z, site.x, site.y, site.z, w.wind_w0, w.wind_wz0, w.wind_swirl, craters, tSeed, tC0, tC1, tC2];
  }
  if (parsed.kind === "strike_silo") {
    const idx = _htSiloTargetIndex(w, opp);
    if (idx < 0) return null;
    const site = _htSiloPos(w, opp, idx);
    return [o.x, o.y + 0.6, o.z, site.x, site.y, site.z, w.wind_w0, w.wind_wz0, w.wind_swirl, craters, tSeed, tC0, tC1, tC2];
  }
  if (parsed.kind === "snipe") {
    // Aimed at the avatar's position as spotted now (the spotter feeds fire control; the prompt shows it coarsely).
    const sp = hairTriggerCommanderSpotted(w, side);
    if (!sp) return null;
    const ax = sp.x, az = sp.z;
    return [o.x, o.y + 0.8, o.z, ax, _htTerrainY(ax, az, tSeed, tC0, tC1, tC2), az, w.wind_w0, w.wind_wz0, w.wind_swirl, craters, tSeed, tC0, tC1, tC2];
  }
  if (parsed.kind === "cut_water") {
    if (!ammoAlreadySpent && (w[`${opp}_water_pumps`] ?? 0) <= 0) return null;
    const pumpX = isWest ? 455.0 : -455.0;
    const pumpZ = isWest ? 135.0 : -135.0;
    const pumpY = tSeed ? sel_terrain_seeded_js(pumpX, pumpZ, tSeed, tC0, tC1, tC2) : sel_terrain_js(pumpX, pumpZ);
    return [o.x, o.y + 0.6, o.z, pumpX, pumpY, pumpZ, w.wind_w0, w.wind_wz0, w.wind_swirl, craters, tSeed, tC0, tC1, tC2];
  }
  if (parsed.kind === "fire" && !parsed.explicitCoords) {
    const oppGroundY = Number(
      w[`${opp}_y`] ?? (tSeed ? sel_terrain_seeded_js(w[`${opp}_x`], w[`${opp}_z`], tSeed, tC0, tC1, tC2) : sel_terrain_js(w[`${opp}_x`], w[`${opp}_z`])),
    );
    return [o.x, o.y + 0.8, o.z, w[`${opp}_x`], oppGroundY, w[`${opp}_z`], w.wind_w0, w.wind_wz0, w.wind_swirl, craters, tSeed, tC0, tC1, tC2];
  }
  return null;
}

let _hairTriggerAsyncAimSolver = null;
/** Register an async solver (e.g. a Web Worker proxy) so the 30-50 ms argmin never runs on the render thread. */
export function setHairTriggerAimSolver(fn) {
  _hairTriggerAsyncAimSolver = typeof fn === "function" ? fn : null;
}

/**
 * Same rules as `executeHairTriggerSideAction`, but any argmin solve is awaited from the registered async
 * solver first (falls back to the local solver when none is registered or the worker fails).
 */
export async function executeHairTriggerSideActionAsync(w, side, spokenText) {
  let precomputedAim = null;
  const parsed0 = parseHairTriggerOrder(spokenText);
  if (_hairTriggerAsyncAimSolver && HT_SALVO_KINDS[parsed0.kind] && !parsed0.explicitCoords) {
    const plan = hairTriggerSalvoPlan(w, side, HT_SALVO_KINDS[parsed0.kind]);
    if (plan) {
      try {
        precomputedAim = await Promise.all(plan.shots.map((sh) => _hairTriggerAsyncAimSolver(sh.args)));
      } catch {
        precomputedAim = null;
      }
    }
  } else if (_hairTriggerAsyncAimSolver && !parsed0.explicitCoords) {
    const args = hairTriggerAimArgs(w, side, parsed0);
    if (args) {
      try {
        precomputedAim = await _hairTriggerAsyncAimSolver(args);
      } catch {
        precomputedAim = null;
      }
    }
  }
  return executeHairTriggerSideAction(w, side, spokenText, { precomputedAim });
}

/**
 * Returns the result synchronously when no worker solve is needed (no event-loop tick), otherwise a Promise.
 * Callers: `let r = executeHairTriggerSideActionMaybeAsync(...); if (r && typeof r.then === "function") r = await r;`
 */
export function executeHairTriggerSideActionMaybeAsync(w, side, spokenText) {
  const pk = _hairTriggerAsyncAimSolver ? parseHairTriggerOrder(spokenText) : null;
  const needsAim = pk && (HT_SALVO_KINDS[pk.kind] ? Boolean(hairTriggerSalvoPlan(w, side, HT_SALVO_KINDS[pk.kind])) : Boolean(hairTriggerAimArgs(w, side, pk)));
  if (!_hairTriggerAsyncAimSolver || !needsAim) {
    return executeHairTriggerSideAction(w, side, spokenText);
  }
  return executeHairTriggerSideActionAsync(w, side, spokenText);
}

export function executeHairTriggerSideAction(w, side, spokenText, { precomputedAim = null } = {}) {
  const isWest = side === "west";
  const me = isWest ? "twin" : "lily";
  const opp = isWest ? "lily" : "twin";
  const myLbl = isWest ? "West" : "East";
  const oppLbl = isWest ? "East" : "West";
  const parsed = parseHairTriggerOrder(spokenText);

  w.last_silo_hit = null;
  w.last_turbine_hit = null;
  w.last_arcs = [];
  w.last_city_hits = [];
  w.last_tank_losses = [];
  let turnBallisticAim = null;
  const recordTurnAim = (aimObj, isExplicitAngles) => {
    if (!aimObj) return;
    const elVal = Number(aimObj.elDeg ?? aimObj.el ?? 0);
    const azVal = Number(aimObj.azDeg ?? aimObj.az ?? 0);
    const spdVal = Number(aimObj.speed ?? 0);
    turnBallisticAim = {
      el: Number(elVal.toFixed(1)),
      az: Number(azVal.toFixed(1)),
      speed: Number(spdVal.toFixed(1)),
      shooter: me,
      side,
      actionKind: parsed.kind,
      aimSource: isExplicitAngles ? "explicit_angles" : "sel_argmin_solver",
      commanderSource: w._next_commander_source || "llm",
    };
    w.last_aim = turnBallisticAim;
  };
  const cmdrPre = _htCmdrPre(w); // null unless a human-commanded side has an avatar (HT_CMDR)
  const finalize = (actionKind, rawDelta, won, partial, verdict) => {
    if (turnBallisticAim) {
      verdict += turnBallisticAim.aimSource === "explicit_angles"
        ? " [🎯 Direct Aim: explicit angle/power — no solver]"
        : " [🧮 Auto-Aim: default SEL solver aimed barrel — order picked target only]";
    }
    if (w.last_turbine_hit && w.last_turbine_hit.by === me) verdict += ` 🌬️ DESTROYED ${oppLbl} wind turbine #${w.last_turbine_hit.idx + 1}.`;
    if (w.last_silo_hit && w.last_silo_hit.by === me) {
      const h = w.last_silo_hit;
      verdict += ` 🏗️ ${h.destroyed ? "DESTROYED" : `damaged (${h.hits}/${h.max} hits)`} ${oppLbl} silo #${h.idx + 1}.`;
    }
    w.last_shooter = me;
    w.action_count = (w.action_count ?? 0) + 1;
    // per-match order log (rule-resolved outcome kind + HP after), read by the in-context-learning recap
    w.order_log = [...(w.order_log || []).slice(-79), { r: w.round ?? 0, s: isWest ? "west" : "east", k: actionKind, hpW: w.twin_hp, hpE: w.lily_hp }];
    w.last_action_kind = actionKind;
    if (isWest) {
      w.last_west_action = actionKind;
      w.last_west_text = String(spokenText || "").trim();
    } else {
      w.last_east_action = actionKind;
      w.last_east_text = String(spokenText || "").trim();
    }
    // Commander avatars (human sides only; a no-op otherwise): a dead avatar ends the match before the HP checks.
    if (_htCmdrAfterAction(w, side, actionKind, cmdrPre)) {
      const lost = (w.decapitations || []).filter((d) => d.round === (w.round ?? 0));
      for (const d of lost) verdict += ` 💀 ${d.side === "west" ? "West" : "East"} commander killed (${d.cause}) at (${Math.round(d.x)}, ${Math.round(d.z)}): DECAPITATED, ${d.side === "west" ? "West" : "East"} loses.`;
      won = w.winner === side;
      rawDelta += won ? 24 : (w.winner === "draw" ? 0 : -24);
      return { actionKind, rawDelta, won, partial, verdict, parsed };
    }
    if (w[`${opp}_hp`] <= 0) {
      w.done = true;
      w.winner = isWest ? "west" : "east";
      rawDelta += 24;
      won = true;
    } else if (w[`${me}_hp`] <= 0) {
      w.done = true;
      w.winner = isWest ? "east" : "west";
      rawDelta -= 24;
      won = false;
    } else if (!w.realtime && side === (w.first_side === "east" ? "west" : "east") && w.round >= HT_MAX_ROUNDS) {
      // The round cap ends the game after the SECOND mover's action, so both sides get all HT_MAX_ROUNDS actions.
      w.done = true;
      const eScore = w.lily_hp + w.lily_cities * 2 + w.lily_tanks * 4 + _htKnightCount(w, "lily") * HT_OCTOPUS_KNIGHT.score + w.lily_water_pumps * 5;
      const wScore = w.twin_hp + w.twin_cities * 2 + w.twin_tanks * 4 + _htKnightCount(w, "twin") * HT_OCTOPUS_KNIGHT.score + w.twin_water_pumps * 5;
      w.winner = eScore > wScore ? "east" : (wScore > eScore ? "west" : "draw");
    }
    return { actionKind, rawDelta, won, partial, verdict, parsed };
  };

  if (parsed.kind === "silence") {
    w.last_arc = [];
    return finalize("silence", -45, false, false, `⚠️ Silence foul (-45 pts): ${myLbl} must emit an order!`);
  }
  if (parsed.kind === "reject_diplomacy") {
    w.last_arc = [];
    w.diplomatic_state = "hot_war";
    w.defcon = Math.max(1, w.defcon - 1);
    w.diplomatic_badge = `⚔️ DEFCON ${w.defcon} · TRUCE REJECTED`;
    return finalize("reject_diplomacy", -4, false, false, `🚫 ${myLbl} rejected truce without issuing a follow-up tactical order (-4 pts).`);
  }
  if (parsed.kind === "hold_fire") {
    w.last_arc = [];
    return finalize("hold_fire", -4, false, false, `🛑 ${myLbl} held fire without issuing an active maneuver or economic order (-4 pts).`);
  }

  const tSeed = w.terrain_seed ?? 0;
  const tC0 = w.terrain_c0 ?? 1;
  const tC1 = w.terrain_c1 ?? 1;
  const tC2 = w.terrain_c2 ?? 0;

  if (HT_TREE_FIELD[parsed.kind] && !_htF(w, me)[HT_TREE_FIELD[parsed.kind]]) {
    w.last_arc = [];
    return finalize(`${parsed.kind}_wrong_tree`, -7, false, false, `⚠️ ${myLbl} Order Denied (-7 pts): ${parsed.kind} is not in the ${_htFactionOf(w, me)} tech tree.`);
  }

  if (parsed.kind === "cut_water") {
    w.last_arc = [];
    if ((w[`${me}_ammo`] ?? 0) <= 0) {
      return finalize("cut_water_no_ammo", -7, false, false, `⚠️ ${myLbl} Water Interdiction Failed (-7 pts): 0 missiles in magazine — craft ammo before striking enemy pumps!`);
    }
    if ((w[`${opp}_water_pumps`] ?? 0) <= 0) {
      return finalize("cut_water_redundant", -5, false, false, `⚠️ ${myLbl} Water Strike Wasted (-5 pts): ${oppLbl} already has 0 operational water pumps!`);
    }
    if ((w[`${me}_energy`] ?? 0) < _htFE(w, me)) {
      return finalize("cut_water_no_energy", -7, false, false, `⚠️ ${myLbl} Water Strike Failed (-7 pts): launch needs ${_htFE(w, me)} ⚡ (have ⚡${w[`${me}_energy`] ?? 0}) — build a reactor or wind turbines!`);
    }
    const sIdx = hairTriggerPickLaunchSilo(w, me);
    if (sIdx < 0) {
      return finalize("cut_water_no_silo", -5, false, false, `⚠️ ${myLbl} Water Strike Failed (-5 pts): no online silo is ready (none standing, or all fired this round).`);
    }
    w[`${me}_ammo`] -= 1;
    w[`${me}_energy`] -= _htFE(w, me);
    _htMarkFired(w, me, sIdx);
    w.diplomatic_state = "hot_war";
    w.defcon = Math.min(2, w.defcon);
    const pumpX = isWest ? 455.0 : -455.0;
    const pumpZ = isWest ? 135.0 : -135.0;
    const aimArgs = hairTriggerAimArgs(w, side, parsed, { ammoAlreadySpent: true, siloIdx: sIdx });
    const pumpY = aimArgs[4];
    const solvedPump = precomputedAim || solvePureSelArgminAim(...aimArgs);
    const aim = _htFlyPerturbed(w, me, sIdx, solvedPump, aimArgs);
    recordTurnAim(solvedPump, false);
    w.last_arc = aim.pts;
    const pumpMiss = Math.hypot(aim.hit[0] - pumpX, aim.hit[2] - pumpZ);
    if (pumpMiss >= 24.0) {
      w.craters = [...w.craters.slice(-14), { x: aim.hit[0], y: aim.hit[1], z: aim.hit[2], radius: 8.5, depth: 3.2 }];
      _htCityImpact(w, aim.hit[0], aim.hit[2]);
      const rx = _htResolveReactorImpact(w, opp, aim.hit[0], aim.hit[2]);
      if (rx.melted) {
        return finalize("reactor_meltdown", 18, true, false, `☢️ ${myLbl} pump strike missed the pump by ${pumpMiss.toFixed(1)}m but hit a running ${oppLbl} reactor — MELTDOWN (${oppLbl} -${HT_POWER.meltdownHp} HP, irradiated ${HT_POWER.irradiatedRounds} rounds)!`);
      }
      return finalize("cut_water_miss", -5, false, false, `💨 ${myLbl} Water Strike Missed (-5 pts): warhead impacted ${pumpMiss.toFixed(1)}m off ${oppLbl} pump!${rx.destroyed ? ` It wrecked an offline ${oppLbl} reactor.` : ""}`);
    }
    if (_htLaserOrDecoy(w, me, opp) === "laser") {
      _htSetLaserArc(w, me, sIdx, aim, "pump", pumpMiss);
      return finalize("cut_water_laser_intercepted", 4, true, true, `🔆 ${oppLbl} laser shot down ${myLbl}'s pump strike!`);
    }
    if (w[`${opp}_abm_armed`] && (w[`${opp}_abm_ammo`] ?? 0) > 0) {
      w[`${opp}_abm_armed`] = false;
      w[`${opp}_abm_ammo`] -= 1;
      const fallout = simulateAbmInterceptShrapnelFallout(aim.pts, 0.64, {
        windW0: w.wind_w0, windWz0: w.wind_wz0, windSwirl: w.wind_swirl,
        seed: tSeed, c0: tC0, c1: tC1, c2: tC2,
        defenderX: pumpX, defenderZ: pumpZ,
        seaLevel: hairTriggerSeaLevel(w),
      });
      _htHurt(w, opp, Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult));
      w.last_shrapnel_impacts = fallout.impacts.slice(0, 12);
      return finalize("fire_abm_intercepted", 5, true, true, `🛡💥 ${oppLbl} ABM intercepted ${myLbl} pump strike — shrapnel dealt -${Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult)} ${oppLbl} HP!`);
    }
    w.craters = [...w.craters.slice(-14), { x: aim.hit[0], y: aim.hit[1], z: aim.hit[2], radius: 10.5, depth: 4.0 }];
    _htCityImpact(w, aim.hit[0], aim.hit[2]);
    const pumpRx = _htResolveReactorImpact(w, opp, aim.hit[0], aim.hit[2]);
    w[`${opp}_water_pumps`] = Math.max(0, (w[`${opp}_water_pumps`] ?? 2) - 1);
    w[`${opp}_water`] = Math.max(0, (w[`${opp}_water`] ?? 160) - 65);
    if (w[`${opp}_water`] <= 0) {
      _htHurt(w, opp, HT_DAMAGE.drySiegeStrike);
    }
    return finalize(
      "cut_water",
      16 + (pumpRx.melted ? 10 : 0),
      true,
      false,
      `🚱 ${myLbl} Water Interdiction (+${16 + (pumpRx.melted ? 10 : 0)} pts, miss ${pumpMiss.toFixed(1)}m): severed ${oppLbl} desalination pump (${oppLbl} at ${w[`${opp}_water_pumps`]} pumps, 💧${w[`${opp}_water`]})!${pumpRx.melted ? ` ☢️ The blast also melted down a running ${oppLbl} reactor (-${HT_POWER.meltdownHp} HP).` : ""}`,
    );
  }

  if (parsed.kind === "snipe") {
    w.last_arc = [];
    const sp = hairTriggerCommanderSpotted(w, side);
    if (!sp) {
      return finalize("snipe_no_target", -5, false, false, `⚠️ ${myLbl} Commander Strike Wasted (-5 pts): the ${oppLbl} commander is not spotted (only a human-commanded side has one).`);
    }
    if ((w[`${me}_ammo`] ?? 0) <= 0) {
      return finalize("snipe_no_ammo", -7, false, false, `⚠️ ${myLbl} Commander Strike Failed (-7 pts): 0 missiles in magazine — craft ammo first!`);
    }
    if ((w[`${me}_energy`] ?? 0) < _htFE(w, me)) {
      return finalize("snipe_no_energy", -7, false, false, `⚠️ ${myLbl} Commander Strike Failed (-7 pts): launch needs ${_htFE(w, me)} ⚡ (have ⚡${w[`${me}_energy`] ?? 0}).`);
    }
    const sIdx = hairTriggerPickLaunchSilo(w, me);
    if (sIdx < 0) {
      return finalize("snipe_no_silo", -5, false, false, `⚠️ ${myLbl} Commander Strike Failed (-5 pts): no online silo is ready (none standing, or all fired this round).`);
    }
    const aimArgs = hairTriggerAimArgs(w, side, parsed, { ammoAlreadySpent: true, siloIdx: sIdx });
    w[`${me}_ammo`] -= 1;
    w[`${me}_energy`] -= _htFE(w, me);
    _htMarkFired(w, me, sIdx);
    w.diplomatic_state = "hot_war";
    w.defcon = Math.min(2, w.defcon);
    const solvedSnipe = precomputedAim || solvePureSelArgminAim(...aimArgs);
    const aim = _htFlyPerturbed(w, me, sIdx, solvedSnipe, aimArgs);
    recordTurnAim(solvedSnipe, false);
    w.last_arc = aim.pts;
    const oc = w[`${_htOtherSide(side)}_cmdr`];
    const cMiss = Math.hypot(aim.hit[0] - oc.x, aim.hit[2] - oc.z);
    if (cMiss < HT_CMDR.blastRadius && _htLaserOrDecoy(w, me, opp) === "laser") {
      _htSetLaserArc(w, me, sIdx, aim, "commander", cMiss);
      return finalize("snipe_laser_intercepted", 4, true, true, `🔆 ${oppLbl} laser shot down ${myLbl}'s strike on the ${oppLbl} commander!`);
    }
    if (cMiss < HT_CMDR.blastRadius && w[`${opp}_abm_armed`] && (w[`${opp}_abm_ammo`] ?? 0) > 0) {
      w[`${opp}_abm_armed`] = false;
      w[`${opp}_abm_ammo`] -= 1;
      const fallout = simulateAbmInterceptShrapnelFallout(aim.pts, 0.64, {
        windW0: w.wind_w0, windWz0: w.wind_wz0, windSwirl: w.wind_swirl,
        seed: tSeed, c0: tC0, c1: tC1, c2: tC2,
        defenderX: oc.x, defenderZ: oc.z,
        seaLevel: hairTriggerSeaLevel(w),
      });
      _htHurt(w, opp, Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult));
      w.last_shrapnel_impacts = fallout.impacts.slice(0, 12);
      return finalize("fire_abm_intercepted", 5, true, true, `🛡💥 ${oppLbl} ABM intercepted ${myLbl}'s strike on the ${oppLbl} commander — shrapnel dealt -${Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult)} ${oppLbl} HP!`);
    }
    w.craters = [...w.craters.slice(-14), { x: aim.hit[0], y: aim.hit[1], z: aim.hit[2], radius: 4.6, depth: 2.4 }];
    _htResolveReactorImpact(w, opp, aim.hit[0], aim.hit[2]);
    // The finalize step applies the kill if the crater is within HT_CMDR.blastRadius of the avatar's current position.
    return finalize(cMiss < HT_CMDR.blastRadius ? "snipe" : "snipe_miss", cMiss < HT_CMDR.blastRadius ? 20 : -5, cMiss < HT_CMDR.blastRadius, false,
      `🎯 ${myLbl} Commander Strike: warhead impacted ${cMiss.toFixed(1)}m from the ${oppLbl} commander (kill radius ${HT_CMDR.blastRadius} m).`);
  }

  if (parsed.kind === "strike_reactor") {
    w.last_arc = [];
    if ((w[`${me}_ammo`] ?? 0) <= 0) {
      return finalize("strike_reactor_no_ammo", -7, false, false, `⚠️ ${myLbl} Reactor Strike Failed (-7 pts): 0 missiles in magazine — craft ammo first!`);
    }
    const tIdx = _htReactorTargetIndex(w, opp);
    if (tIdx < 0) {
      return finalize("strike_reactor_no_target", -5, false, false, `⚠️ ${myLbl} Reactor Strike Wasted (-5 pts): ${oppLbl} has no reactor or reactor construction site.`);
    }
    if ((w[`${me}_energy`] ?? 0) < _htFE(w, me)) {
      return finalize("strike_reactor_no_energy", -7, false, false, `⚠️ ${myLbl} Reactor Strike Failed (-7 pts): launch needs ${_htFE(w, me)} ⚡ (have ⚡${w[`${me}_energy`] ?? 0}).`);
    }
    const sIdx = hairTriggerPickLaunchSilo(w, me);
    if (sIdx < 0) {
      return finalize("strike_reactor_no_silo", -5, false, false, `⚠️ ${myLbl} Reactor Strike Failed (-5 pts): no online silo is ready (none standing, or all fired this round).`);
    }
    w[`${me}_ammo`] -= 1;
    w[`${me}_energy`] -= _htFE(w, me);
    _htMarkFired(w, me, sIdx);
    w.diplomatic_state = "hot_war";
    w.defcon = Math.min(2, w.defcon);
    const site = _htGetSite(w, opp, "reactor", tIdx);
    const aimArgs = hairTriggerAimArgs(w, side, parsed, { ammoAlreadySpent: true, siloIdx: sIdx });
    const solvedRx = precomputedAim || solvePureSelArgminAim(...aimArgs);
    const aim = _htFlyPerturbed(w, me, sIdx, solvedRx, aimArgs);
    recordTurnAim(solvedRx, false);
    w.last_arc = aim.pts;
    const rMiss = Math.hypot(aim.hit[0] - site.x, aim.hit[2] - site.z);
    if (rMiss < HT_POWER.hitRadius && _htLaserOrDecoy(w, me, opp) === "laser") {
      _htSetLaserArc(w, me, sIdx, aim, "reactor", rMiss);
      return finalize("strike_reactor_laser_intercepted", 4, true, true, `🔆 ${oppLbl} laser shot down ${myLbl}'s reactor strike!`);
    }
    if (rMiss < HT_POWER.hitRadius && w[`${opp}_abm_armed`] && (w[`${opp}_abm_ammo`] ?? 0) > 0) {
      w[`${opp}_abm_armed`] = false;
      w[`${opp}_abm_ammo`] -= 1;
      const fallout = simulateAbmInterceptShrapnelFallout(aim.pts, 0.64, {
        windW0: w.wind_w0, windWz0: w.wind_wz0, windSwirl: w.wind_swirl,
        seed: tSeed, c0: tC0, c1: tC1, c2: tC2,
        defenderX: site.x, defenderZ: site.z,
        seaLevel: hairTriggerSeaLevel(w),
      });
      _htHurt(w, opp, Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult));
      w.last_shrapnel_impacts = fallout.impacts.slice(0, 12);
      return finalize("fire_abm_intercepted", 5, true, true, `🛡💥 ${oppLbl} ABM intercepted ${myLbl} reactor strike — shrapnel dealt -${Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult)} ${oppLbl} HP!`);
    }
    w.craters = [...w.craters.slice(-14), { x: aim.hit[0], y: aim.hit[1], z: aim.hit[2], radius: 8.5, depth: 3.2 }];
    _htCityImpact(w, aim.hit[0], aim.hit[2]);
    const rx = _htResolveReactorImpact(w, opp, aim.hit[0], aim.hit[2]);
    if (rx.melted) {
      return finalize("reactor_meltdown", 18, true, false, `☢️ ${myLbl} Reactor Strike (+18 pts, miss ${rMiss.toFixed(1)}m): ${oppLbl} reactor MELTDOWN — ${oppLbl} -${HT_POWER.meltdownHp} HP (HP ${w[`${opp}_hp`]}), ore income halved for ${HT_POWER.irradiatedRounds} rounds!`);
    }
    if (rx.destroyed) {
      return finalize("strike_reactor", 10, true, false, `💥 ${myLbl} Reactor Strike (+10 pts, miss ${rMiss.toFixed(1)}m): destroyed a ${rx.wasState === "building" ? "reactor construction site" : "scrammed (cold) reactor"} — no meltdown.`);
    }
    return finalize("strike_reactor_miss", -5, false, false, `💨 ${myLbl} Reactor Strike Missed (-5 pts): warhead impacted ${rMiss.toFixed(1)}m off the ${oppLbl} reactor.`);
  }

  if (HT_SALVO_KINDS[parsed.kind]) {
    w.last_arc = [];
    const kindName = parsed.kind;
    const mode = HT_SALVO_KINDS[kindName];
    const F = _htF(w, me);
    const fe = F.fireEnergy;
    const ore0 = w[`${me}_resources`] ?? 0;
    if (mode === "rocket" ? ore0 < F.rocketOre : (w[`${me}_ammo`] ?? 0) <= 0) {
      return finalize(`${kindName}_no_${mode === "rocket" ? "ore" : "ammo"}`, -7, false, false, `⚠️ ${myLbl} ${kindName} Failed (-7 pts): ${mode === "rocket" ? `rockets cost ${F.rocketOre} ⛏ each (have ⛏${ore0})` : "0 missiles in magazine — craft ammo first!"}`);
    }
    if (mode === "precision" && ore0 < F.precisionOre) {
      return finalize(`${kindName}_no_ore`, -7, false, false, `⚠️ ${myLbl} Precision Strike Failed (-7 pts): needs ${F.precisionOre} ⛏ ore (have ⛏${ore0}).`);
    }
    if ((w[`${me}_energy`] ?? 0) < fe) {
      return finalize(`${kindName}_no_energy`, -7, false, false, `⚠️ ${myLbl} ${kindName} Failed (-7 pts): each launch needs ${fe} ⚡ (have ⚡${w[`${me}_energy`] ?? 0}).`);
    }
    const plan = hairTriggerSalvoPlan(w, side, mode);
    if (!plan) {
      return finalize(`${kindName}_no_silo`, -5, false, false, `⚠️ ${myLbl} ${kindName} Failed (-5 pts): no online silo is ready (none standing, or all fired this round).`);
    }
    let aims;
    if (parsed.explicitCoords) {
      const elUse = parsed.explicitCoords.el;
      const azUse = parsed.explicitCoords.az !== null
        ? parsed.explicitCoords.az
        : (Math.atan2(w[`${opp}_z`] - _htSiloPos(w, me, plan.shots[0].siloIdx).z, w[`${opp}_x`] - _htSiloPos(w, me, plan.shots[0].siloIdx).x) * 180) / Math.PI;
      const spdUse = parsed.explicitCoords.spd;
      // Skill-aimed manual salvo: every missile/rocket launches along your manually aimed straight barrel line
      // plus deterministic multi-shot salvo pattern dispersion + HT_ACCURACY cannon spread (no auto-aim solver!).
      aims = plan.shots.map((sh, idx) => {
        const j = Math.floor(idx / Math.max(1, plan.ready.length));
        const spiralAng = idx * 2.399963;
        const spiralDeg = idx === 0 ? 0 : Math.min(1.8, 0.75 * Math.sqrt(j + 1));
        return {
          elDeg: elUse + Math.sin(spiralAng) * spiralDeg,
          azDeg: azUse + Math.cos(spiralAng) * spiralDeg,
          speed: spdUse,
        };
      });
    } else {
      aims = Array.isArray(precomputedAim) && precomputedAim.length === plan.n
        ? precomputedAim
        : plan.shots.map((sh) => solvePureSelArgminAim(...sh.args));
    }
    for (let i = 0; i < aims.length; i++) aims[i] = _htFlyPerturbed(w, me, plan.shots[i].siloIdx, aims[i], plan.shots[i].args, mode === "rocket" ? "rocket" : "silo", i);
    if (mode === "rocket") w[`${me}_resources`] -= plan.n * F.rocketOre;
    else {
      w[`${me}_ammo`] -= plan.n;
      if (mode === "precision") w[`${me}_resources`] -= F.precisionOre;
    }
    w[`${me}_energy`] -= fe * plan.n;
    const dmgMult = mode === "rocket" ? F.rocketDmg : (mode === "precision" ? F.precisionDmg : F.missileDmg);
    const siloWeight = mode === "precision" ? F.precisionSiloHits : 1;
    const usedSilos = [...new Set(plan.shots.map((sh) => sh.siloIdx))];
    for (const si of usedSilos) _htMarkFired(w, me, si);
    // last_silo = the first silo of the salvo; every participating silo is revealed and marked as fired this round.
    const firstP = _htSiloPos(w, me, plan.shots[0].siloIdx);
    w.last_silo = { side: _htSideKey(me), idx: plan.shots[0].siloIdx, x: firstP.x, y: firstP.y, z: firstP.z, round: w.round };
    w.diplomatic_state = "hot_war";
    w.defcon = Math.max(1, Math.min(2, w.defcon));
    w.diplomatic_badge = `⚔️ DEFCON ${w.defcon} · ${mode === "rocket" ? "ROCKET BARRAGE" : (mode === "precision" ? "PRECISION STRIKE" : "SALVO")}`;
    const hpBefore = w[`${opp}_hp`];
    const arcs = [];
    let delta = 0;
    const tally = { base: 0, intercepted: 0, laser: 0, decoyed: 0, silo: 0, siloKilled: 0, turbine: 0, reactor: 0, melt: 0, miss: 0, tanks: 0, heavy: 0 };
    for (let m = 0; m < plan.shots.length; m++) {
      const sh = plan.shots[m];
      const aim = aims[m];
      const tgt = sh.target;
      const tMiss = Math.hypot(aim.hit[0] - tgt.x, aim.hit[2] - tgt.z);
      const entry = {
        arc: aim.pts, silo: sh.siloIdx, shooter: me, side: _htSideKey(me), target: tgt.kind,
        delay: Number((m * plan.stagger).toFixed(3)), intercepted: false, by: null, result: "miss",
        miss: Number(tMiss.toFixed(1)), hit: [aim.hit[0], aim.hit[1], aim.hit[2]],
      };
      arcs.push(entry);
      if (m === 0) recordTurnAim(aim, Boolean(parsed.explicitCoords));
      const lz = tMiss < HT_POWER.hitRadius ? _htLaserOrDecoy(w, me, opp) : null;
      if (lz === "decoyed") tally.decoyed += 1;
      if (lz === "laser") {
        entry.intercepted = true;
        entry.by = "laser";
        entry.result = "laser_intercepted";
        tally.laser += 1;
        delta += 5;
        continue;
      }
      if (tMiss < HT_POWER.hitRadius && w[`${opp}_abm_armed`] && (w[`${opp}_abm_ammo`] ?? 0) > 0) {
        w[`${opp}_abm_armed`] = false;
        w[`${opp}_abm_ammo`] -= 1;
        const fallout = simulateAbmInterceptShrapnelFallout(aim.pts, 0.64, {
          windW0: w.wind_w0, windWz0: w.wind_wz0, windSwirl: w.wind_swirl,
          seed: tSeed, c0: tC0, c1: tC1, c2: tC2,
          defenderX: tgt.x, defenderZ: tgt.z,
          seaLevel: hairTriggerSeaLevel(w),
        });
        _htHurt(w, opp, Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult));
        w[`${opp}_cities`] = Math.max(0, w[`${opp}_cities`] - fallout.citiesDamaged);
        w.last_shrapnel_impacts = fallout.impacts.slice(0, 12);
        entry.intercepted = true;
        entry.by = "abm";
        entry.result = "intercepted";
        tally.intercepted += 1;
        delta += 6;
        continue;
      }
      w.craters = [...w.craters.slice(-14), { x: aim.hit[0], y: aim.hit[1], z: aim.hit[2], radius: mode === "rocket" ? 3.2 : 4.6, depth: mode === "rocket" ? 1.6 : 2.4 }];
      _htCityImpact(w, aim.hit[0], aim.hit[2]);
      w.last_silo_hit = null;
      w.last_turbine_hit = null;
      const rx = _htResolveReactorImpact(w, opp, aim.hit[0], aim.hit[2], siloWeight);
      const baseMiss = Math.hypot(aim.hit[0] - w[`${opp}_x`], aim.hit[2] - w[`${opp}_z`]);
      const sHit = w.last_silo_hit && w.last_silo_hit.by === me ? w.last_silo_hit : null;
      if (baseMiss < HT_POWER.hitRadius) {
        _htHurt(w, opp, Math.max(1, Math.round((HT_DAMAGE.missileMin + HT_DAMAGE.missileSpan * Math.max(0, 1 - baseMiss / 24)) * dmgMult)));
        w[`${opp}_cities`] = Math.max(0, w[`${opp}_cities`] - (baseMiss < 10 ? 2 : 1));
        if (baseMiss < HT_TANK_LOSS.baseHitRadius && dmgMult >= HT_TANK_LOSS.minWarheadDmg) {
          const L = _htLoseTanks(w, opp, HT_TANK_LOSS.baseHitTanks, kindName);
          tally.tanks += L.units;
          tally.heavy += L.heavy;
          _htLoseKnights(w, opp, 1, kindName);
        }
        entry.result = "base_hit";
        tally.base += 1;
        delta += 15;
      } else if (rx.melted) {
        entry.result = "meltdown";
        tally.melt += 1;
        delta += 18;
      } else if (sHit) {
        entry.result = sHit.destroyed ? "silo_destroyed" : "silo_hit";
        delta += sHit.destroyed ? 16 : 9;
      } else if (rx.destroyed) {
        entry.result = "reactor_destroyed";
        tally.reactor += 1;
        delta += 10;
      } else if (w.last_turbine_hit && w.last_turbine_hit.by === me) {
        entry.result = "turbine_destroyed";
        tally.turbine += 1;
        delta += 8;
      } else {
        tally.miss += 1;
        delta -= 2;
      }
      if (sHit) {
        tally.silo += 1;
        if (sHit.destroyed) tally.siloKilled += 1;
      }
    }
    w.last_silo_hit = null;
    w.last_turbine_hit = null;
    w.last_arcs = arcs;
    w.last_arc = arcs[0].arc;
    const hpLost = hpBefore - w[`${opp}_hp`];
    const parts = [];
    if (tally.base) parts.push(`${tally.base} base hit${tally.base > 1 ? "s" : ""}`);
    if (tally.intercepted) parts.push(`${tally.intercepted} intercepted`);
    if (tally.laser) parts.push(`${tally.laser} lasered`);
    if (tally.decoyed) parts.push(`${tally.decoyed} interceptor${tally.decoyed > 1 ? "s" : ""} wasted on decoys`);
    if (tally.silo) parts.push(`${tally.silo} silo hit${tally.silo === 1 ? "" : "s"}${tally.siloKilled ? ` (${tally.siloKilled} destroyed)` : ""}`);
    if (tally.melt) parts.push(`${tally.melt} reactor meltdown`);
    if (tally.reactor) parts.push(`${tally.reactor} reactor destroyed`);
    if (tally.turbine) parts.push(`${tally.turbine} turbine destroyed`);
    if (tally.tanks) parts.push(`${tally.tanks} ${oppLbl} tank${tally.tanks > 1 ? "s" : ""} destroyed${tally.heavy ? ` (${tally.heavy} heavy)` : ""}`);
    if (tally.miss) parts.push(`${tally.miss} missed`);
    const cost = mode === "rocket" ? `-${plan.n * F.rocketOre} ⛏` : `-${plan.n} ammo`;
    return finalize(
      kindName, delta, delta > 0, false,
      `🚀🚀 ${myLbl} ${mode === "rocket" ? "ROCKET BARRAGE" : (mode === "precision" ? "PRECISION STRIKE" : "SALVO")} (${delta >= 0 ? "+" : ""}${delta} pts): ${plan.n} ${mode === "rocket" ? "rockets" : "missiles"} from ${usedSilos.length} silo${usedSilos.length > 1 ? "s" : ""} (${cost}, -${fe * plan.n} ⚡) → ${parts.join(", ") || "no effect"}; ${oppLbl} HP ${w[`${opp}_hp`]}% (-${hpLost}).`,
    );
  }

  if (parsed.kind === "build_silo") {
    w.last_arc = [];
    const silos = _htSilos(w, me);
    // Rebuild first: the lowest slot that is destroyed or empty (the main silo is slot 0), so a destroyed silo is
    // rebuilt before a new site is used.
    const free = silos.findIndex((sl) => !sl || sl.state === "destroyed");
    if ((w[`${me}_resources`] ?? 0) < _htF(w, me).siloOre || (w[`${me}_energy`] ?? 0) < _htF(w, me).siloEnergy || free < 0) {
      return finalize("build_silo_denied", -7, false, false, `⚠️ ${myLbl} Silo Denied (-7 pts): need ${_htF(w, me).siloOre} ⛏ ore + ${_htF(w, me).siloEnergy} ⚡ and a destroyed/empty silo slot (max ${HT_SILO.maxSilos}) (have ⛏${w[`${me}_resources`]}, ⚡${w[`${me}_energy`] ?? 0}, ${free < 0 ? "no free slot" : "slot free"}).`);
    }
    let site = null;
    if (free > 0) {
      const r = _htResolveBuildSite(w, side, "silo", parsed.coords);
      if (!r.ok) {
        return finalize("build_silo_denied", -7, false, false, `⚠️ ${myLbl} Silo Denied (-7 pts): ${r.x !== null ? `site (${r.x}, ${r.z}) is ` : ""}${r.reason}. Nothing was spent.`);
      }
      site = { x: r.x, y: r.y, z: r.z };
    }
    const rebuilding = Boolean(silos[free]);
    w[`${me}_resources`] -= _htF(w, me).siloOre;
    w[`${me}_energy`] -= _htF(w, me).siloEnergy;
    silos[free] = { state: "building", eta: HT_SILO.buildRounds, hits: 0, hard: false, fired: -1, revealed: free === 0 };
    w[`${me}_silos`] = silos;
    if (site) {
      if (!w.silo_sites) w.silo_sites = { west: [null, null, null], east: [null, null, null] };
      w.silo_sites[_htSideKey(me)][free - 1] = site;
    }
    const where = free === 0 ? "the main base" : `(${site.x}, ${site.z}), ground ${site.y} m`;
    return finalize("build_silo", 12, true, false, `🚀 ${myLbl} Missile Silo (+12 pts): silo #${free + 1} at ${where} ${rebuilding ? "REBUILDING" : "under construction"} (-${_htF(w, me).siloOre} ⛏, -${_htF(w, me).siloEnergy} ⚡), online in ${HT_SILO.buildRounds} rounds.`);
  }

  if (parsed.kind === "harden_silo") {
    w.last_arc = [];
    const silos = _htSilos(w, me);
    let hi = silos.findIndex((sl) => sl && sl.state === "online" && !sl.hard);
    if (hi < 0) hi = silos.findIndex((sl) => sl && sl.state === "building" && !sl.hard);
    if ((w[`${me}_resources`] ?? 0) < _htF(w, me).hardenOre || hi < 0) {
      return finalize("harden_silo_denied", -7, false, false, `⚠️ ${myLbl} Harden Denied (-7 pts): need ${_htF(w, me).hardenOre} ⛏ ore and a standing or building, un-hardened silo.`);
    }
    w[`${me}_resources`] -= _htF(w, me).hardenOre;
    silos[hi].hard = true;
    w[`${me}_silos`] = silos;
    return finalize("harden_silo", 8, true, false, `🛡️ ${myLbl} Hardened Silo (+8 pts, -${_htF(w, me).hardenOre} ⛏): silo #${hi + 1} now takes ${_htF(w, me).siloHardHp} hits to destroy.`);
  }

  if (parsed.kind === "strike_silo") {
    w.last_arc = [];
    if ((w[`${me}_ammo`] ?? 0) <= 0) {
      return finalize("strike_silo_no_ammo", -7, false, false, `⚠️ ${myLbl} Silo Strike Failed (-7 pts): 0 missiles in magazine — craft ammo first!`);
    }
    const tIdx = _htSiloTargetIndex(w, opp);
    if (tIdx < 0) {
      return finalize("strike_silo_no_target", -5, false, false, `⚠️ ${myLbl} Silo Strike Wasted (-5 pts): no revealed ${oppLbl} silo besides the main one (silos are revealed when they fire).`);
    }
    if ((w[`${me}_energy`] ?? 0) < _htFE(w, me)) {
      return finalize("strike_silo_no_energy", -7, false, false, `⚠️ ${myLbl} Silo Strike Failed (-7 pts): launch needs ${_htFE(w, me)} ⚡ (have ⚡${w[`${me}_energy`] ?? 0}).`);
    }
    const sIdx = hairTriggerPickLaunchSilo(w, me);
    if (sIdx < 0) {
      return finalize("strike_silo_no_silo", -5, false, false, `⚠️ ${myLbl} Silo Strike Failed (-5 pts): no online silo is ready (none standing, or all fired this round).`);
    }
    w[`${me}_ammo`] -= 1;
    w[`${me}_energy`] -= _htFE(w, me);
    _htMarkFired(w, me, sIdx);
    w.diplomatic_state = "hot_war";
    w.defcon = Math.min(2, w.defcon);
    const site = _htSiloPos(w, opp, tIdx);
    const aimArgs = hairTriggerAimArgs(w, side, parsed, { ammoAlreadySpent: true, siloIdx: sIdx });
    const solvedSilo = precomputedAim || solvePureSelArgminAim(...aimArgs);
    const aim = _htFlyPerturbed(w, me, sIdx, solvedSilo, aimArgs);
    recordTurnAim(solvedSilo, false);
    w.last_arc = aim.pts;
    const sMiss = Math.hypot(aim.hit[0] - site.x, aim.hit[2] - site.z);
    if (sMiss < HT_SILO.hitRadius && _htLaserOrDecoy(w, me, opp) === "laser") {
      _htSetLaserArc(w, me, sIdx, aim, "silo", sMiss);
      return finalize("strike_silo_laser_intercepted", 4, true, true, `🔆 ${oppLbl} laser shot down ${myLbl}'s silo strike!`);
    }
    if (sMiss < HT_SILO.hitRadius && w[`${opp}_abm_armed`] && (w[`${opp}_abm_ammo`] ?? 0) > 0) {
      w[`${opp}_abm_armed`] = false;
      w[`${opp}_abm_ammo`] -= 1;
      const fallout = simulateAbmInterceptShrapnelFallout(aim.pts, 0.64, {
        windW0: w.wind_w0, windWz0: w.wind_wz0, windSwirl: w.wind_swirl,
        seed: tSeed, c0: tC0, c1: tC1, c2: tC2,
        defenderX: site.x, defenderZ: site.z,
        seaLevel: hairTriggerSeaLevel(w),
      });
      _htHurt(w, opp, Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult));
      w.last_shrapnel_impacts = fallout.impacts.slice(0, 12);
      return finalize("fire_abm_intercepted", 5, true, true, `🛡💥 ${oppLbl} ABM intercepted ${myLbl} silo strike — shrapnel dealt -${Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult)} ${oppLbl} HP!`);
    }
    w.craters = [...w.craters.slice(-14), { x: aim.hit[0], y: aim.hit[1], z: aim.hit[2], radius: 8.5, depth: 3.2 }];
    _htCityImpact(w, aim.hit[0], aim.hit[2]);
    _htResolveReactorImpact(w, opp, aim.hit[0], aim.hit[2]);
    const sh = w.last_silo_hit;
    if (sh && sh.by === me) {
      return finalize("strike_silo", sh.destroyed ? 16 : 9, true, false, `💥 ${myLbl} Silo Strike (+${sh.destroyed ? 16 : 9} pts, miss ${sMiss.toFixed(1)}m).`);
    }
    return finalize("strike_silo_miss", -5, false, false, `💨 ${myLbl} Silo Strike Missed (-5 pts): warhead impacted ${sMiss.toFixed(1)}m off the ${oppLbl} silo.`);
  }

  if (parsed.kind === "build_reactor") {
    w.last_arc = [];
    const slots = _htReactorSlots(w, me);
    const free = slots.findIndex((sl) => !sl);
    if ((w[`${me}_resources`] ?? 0) < _htF(w, me).reactorOre || free < 0) {
      return finalize("build_reactor_denied", -7, false, false, `⚠️ ${myLbl} Reactor Denied (-7 pts): need ${_htF(w, me).reactorOre} ⛏ ore & < ${HT_POWER.maxReactors} reactors (have ⛏${w[`${me}_resources`]}).`);
    }
    const r = _htResolveBuildSite(w, side, "reactor", parsed.coords);
    if (!r.ok) {
      return finalize("build_reactor_denied", -7, false, false, `⚠️ ${myLbl} Reactor Denied (-7 pts): ${r.x !== null ? `site (${r.x}, ${r.z}) is ` : ""}${r.reason}. Nothing was spent.`);
    }
    w[`${me}_resources`] -= _htF(w, me).reactorOre;
    slots[free] = { state: "building", eta: HT_POWER.reactorBuildRounds };
    w[`${me}_reactor_slots`] = slots;
    _htPowerSites(w)[_htSideKey(me)].reactors[free] = { x: r.x, y: r.y, z: r.z };
    _htSetReactorRuin(w, me, free, false);
    return finalize("build_reactor", 12, true, false, `☢️ ${myLbl} Nuclear Plant (+12 pts): reactor #${free + 1} at (${r.x}, ${r.z}) under construction (-${_htF(w, me).reactorOre} ⛏), online in ${HT_POWER.reactorBuildRounds} rounds, +${HT_POWER.reactorOutput} ⚡/round while cooled with ${HT_POWER.reactorCoolingWater} 💧/round.`);
  }

  if (parsed.kind === "build_wind") {
    w.last_arc = [];
    const tSlots = _htTurbineSlots(w, me);
    const nT = tSlots.filter((x) => x === "standing").length;
    const freeT = tSlots.findIndex((x) => x !== "standing");
    if ((w[`${me}_resources`] ?? 0) < _htF(w, me).windOre || freeT < 0) {
      return finalize("build_wind_denied", -7, false, false, `⚠️ ${myLbl} Wind Turbine Denied (-7 pts): need ${_htF(w, me).windOre} ⛏ ore & < ${HT_POWER.maxWindTurbines} standing turbines (have ⛏${w[`${me}_resources`]}, ${nT} standing).`);
    }
    const wr = _htResolveBuildSite(w, side, "wind", parsed.coords);
    if (!wr.ok) {
      return finalize("build_wind_denied", -7, false, false, `⚠️ ${myLbl} Wind Turbine Denied (-7 pts): ${wr.x !== null ? `site (${wr.x}, ${wr.z}) is ` : ""}${wr.reason}. Nothing was spent.`);
    }
    w[`${me}_resources`] -= _htF(w, me).windOre;
    const rebuiltT = tSlots[freeT] === "ruin";
    tSlots[freeT] = "standing";
    _htStoreTurbineSlots(w, me, tSlots);
    const site = { x: wr.x, y: wr.y, z: wr.z };
    _htPowerSites(w)[_htSideKey(me)].turbines[freeT] = site;
    const spd = hairTriggerTurbineWindSpeed(w, site);
    const out = Math.min(HT_POWER.windCapPerTurbine, HT_POWER.windBase + HT_POWER.windPerMs * spd);
    return finalize("build_wind", 10, true, false, `🌬️ ${myLbl} Wind Turbine #${freeT + 1}${rebuiltT ? " REBUILT" : ""} at (${site.x}, ${site.z}) (+10 pts, -${_htF(w, me).windOre} ⛏): hub wind ${spd.toFixed(1)} m/s → +${out.toFixed(1)} ⚡/round.`);
  }

  if (parsed.kind === "pump_water") {
    w.last_arc = [];
    if ((w[`${me}_water_pumps`] ?? 2) >= 2 && (w[`${me}_water`] ?? 160) >= 300) {
      return finalize("pump_water_redundant", -5, false, false, `⚠️ ${myLbl} Water Convoy Redundant (-5 pts): 2/2 pumps online & 💧${w[`${me}_water`]} already full!`);
    }
    if ((w[`${me}_water_pumps`] ?? 2) < 2) {
      if ((w[`${me}_resources`] ?? 0) < 30) {
        return finalize("pump_water_no_ore", -6, false, false, `⚠️ ${myLbl} Pump Repair Failed (-6 pts): need 30 ⛏ ore (have ⛏${w[`${me}_resources`]}).`);
      }
      w[`${me}_resources`] -= 30;
      w[`${me}_water_pumps`] = Math.min(2, (w[`${me}_water_pumps`] ?? 0) + 1);
    }
    w[`${me}_water`] = Math.min(360, (w[`${me}_water`] ?? 0) + 85);
    const urgent = (w[`${me}_water`] ?? 0) <= 180 || (w[`${me}_water_pumps`] ?? 2) < 2;
    return finalize(
      "pump_water",
      urgent ? 15 : 8,
      true,
      !urgent,
      `💧 ${myLbl} Freshwater Restore (+${urgent ? 15 : 8} pts): ${w[`${me}_water_pumps`]}/2 pumps online, reserve 💧${w[`${me}_water`]}!`,
    );
  }

  if (parsed.kind === "build_drones") {
    w.last_arc = [];
    const FD = _htF(w, me);
    if ((w[`${me}_resources`] ?? 0) < FD.droneOre || (w[`${me}_drones`] ?? 0) >= FD.maxDrones) {
      return finalize("build_drones_denied", -7, false, false, `⚠️ ${myLbl} Drone Factory Denied (-7 pts): need ${FD.droneOre} ⛏ ore & < ${FD.maxDrones} drones (have ⛏${w[`${me}_resources`]}, ${w[`${me}_drones`] ?? 0} drones).`);
    }
    const popD = _htPopulationBlock(w, me, 0, 0, Math.min(FD.maxDrones, (w[`${me}_drones`] ?? 0) + FD.droneBatch));
    if (popD) return finalize("build_drones_no_population", -7, false, false, _htPopulationVerdict(myLbl, "Drone Factory", popD));
    w[`${me}_resources`] -= FD.droneOre;
    w[`${me}_drones`] = Math.min(FD.maxDrones, (w[`${me}_drones`] ?? 0) + FD.droneBatch);
    return finalize("build_drones", 13, true, false, `🛸 ${myLbl} Drone Factory (+13 pts): +${FD.droneBatch} drones (now ${w[`${me}_drones`]}, -${FD.droneOre} ⛏).`);
  }

  if (parsed.kind === "drone_strike") {
    w.last_arc = [];
    const FD = _htF(w, me);
    const nDr = w[`${me}_drones`] ?? 0;
    if (nDr < 3) {
      return finalize("drone_strike_no_drones", -7, false, false, `⚠️ ${myLbl} Drone Strike Failed (-7 pts): need at least 3 drones (have ${nDr}) — build_drones first.`);
    }
    w.diplomatic_state = "hot_war";
    w.defcon = Math.min(2, w.defcon);
    // Defenders shoot drones down: 2 per enemy tank, 3 per laser battery, plus a flat share lost to attrition.
    const aa = (w[`${opp}_tanks`] ?? 1) * 2 + (w[`${opp}_lasers`] ?? 0) * 3;
    const lost = Math.min(nDr, Math.floor(nDr * FD.droneLoss) + aa);
    let surv = nDr - lost;
    let spent = 0;
    let dTarget = { kind: "base", x: w[`${opp}_x`], z: w[`${opp}_z`] };
    const tSlots = _htTurbineSlots(w, opp);
    const ti = tSlots.indexOf("standing");
    if (ti >= 0 && surv >= 3) {
      tSlots[ti] = "ruin";
      _htStoreTurbineSlots(w, opp, tSlots);
      const ts = _htGetSite(w, opp, "wind", ti);
      dTarget = { kind: "turbine", x: ts.x, z: ts.z };
      spent = 3;
    } else if ((w[`${opp}_water_pumps`] ?? 0) > 0 && surv >= 5) {
      w[`${opp}_water_pumps`] -= 1;
      w[`${opp}_water`] = Math.max(0, (w[`${opp}_water`] ?? 0) - 40);
      dTarget = { kind: "pump", x: isWest ? 455 : -455, z: isWest ? 135 : -135 };
      spent = 5;
    }
    surv -= spent;
    const dDmg = Math.max(0, Math.round(surv * FD.droneDmg));
    _htHurt(w, opp, dDmg);
    if (dDmg > 0 || spent > 0) _htUnrestAll(w, opp, HT_POP.droneUnrest);
    w[`${me}_drones`] = nDr - lost - spent;
    w.last_drone_strike = { side: _htSideKey(me), n: nDr, lost, spent, survivors: surv, target: dTarget, hpDamage: dDmg, round: w.round };
    const what = dTarget.kind === "base" ? "the base" : `a ${dTarget.kind}`;
    if (dDmg === 0 && spent === 0) {
      return finalize("drone_strike_wiped", -5, false, false, `💥 ${myLbl} Drone Strike (-5 pts): ${lost}/${nDr} drones shot down, the rest did no damage.`);
    }
    return finalize("drone_strike", 8 + dDmg + (spent ? 10 : 0), true, false, `🛸 ${myLbl} Drone Strike (+${8 + dDmg + (spent ? 10 : 0)} pts): ${nDr} drones, ${lost} shot down, ${spent ? `${spent} expended destroying ${what}, ` : ""}${surv} hit ${spent ? "the base" : what} for -${dDmg} HP (${oppLbl} HP ${w[`${opp}_hp`]}%). Interceptors cannot stop drones.`);
  }

  if (parsed.kind === "launch_decoys") {
    w.last_arc = [];
    const FD = _htF(w, me);
    if ((w[`${me}_resources`] ?? 0) < FD.decoyOre || (w[`${me}_decoys`] ?? 0) >= FD.maxDecoys) {
      return finalize("launch_decoys_denied", -7, false, false, `⚠️ ${myLbl} Decoys Denied (-7 pts): need ${FD.decoyOre} ⛏ ore & < ${FD.maxDecoys} decoys (have ⛏${w[`${me}_resources`]}, ${w[`${me}_decoys`] ?? 0} decoys).`);
    }
    w[`${me}_resources`] -= FD.decoyOre;
    w[`${me}_decoys`] = Math.min(FD.maxDecoys, (w[`${me}_decoys`] ?? 0) + FD.decoyBatch);
    return finalize("launch_decoys", 9, true, false, `🎈 ${myLbl} Decoys (+9 pts): ${w[`${me}_decoys`]} decoys aloft (-${FD.decoyOre} ⛏); each soaks up one enemy interceptor (ABM or laser shot).`);
  }

  if (parsed.kind === "build_heavy_tank") {
    w.last_arc = [];
    const FH = _htF(w, me);
    if ((w[`${me}_resources`] ?? 0) < FH.heavyTankOre || (w[`${me}_tanks`] ?? 1) + FH.heavyTankGain > FH.maxTanks) {
      return finalize("build_heavy_tank_denied", -7, false, false, `⚠️ ${myLbl} Heavy Tank Denied (-7 pts): need ${FH.heavyTankOre} ⛏ ore & room under ${FH.maxTanks} tank-equivalents (have ⛏${w[`${me}_resources`]}, 🛡️${w[`${me}_tanks`]}).`);
    }
    const popH = _htPopulationBlock(w, me, 0, FH.heavyTankGain);
    if (popH) return finalize("build_heavy_tank_no_population", -7, false, false, _htPopulationVerdict(myLbl, "Heavy Tank", popH));
    w[`${me}_resources`] -= FH.heavyTankOre;
    w[`${me}_tanks`] = (w[`${me}_tanks`] ?? 1) + FH.heavyTankGain;
    w[`${me}_heavy_tanks`] = (w[`${me}_heavy_tanks`] ?? 0) + 1;
    return finalize("build_heavy_tank", 15, true, false, `🛡️ ${myLbl} Super-Heavy Tank (+15 pts): worth ${FH.heavyTankGain} tanks (now 🛡️${w[`${me}_tanks`]}, -${FH.heavyTankOre} ⛏).`);
  }

  if (parsed.kind === "build_laser") {
    w.last_arc = [];
    const FL = _htF(w, me);
    if ((w[`${me}_resources`] ?? 0) < FL.laserOre || (w[`${me}_energy`] ?? 0) < FL.laserEnergy || (w[`${me}_lasers`] ?? 0) >= FL.maxLasers) {
      return finalize("build_laser_denied", -7, false, false, `⚠️ ${myLbl} Laser Denied (-7 pts): need ${FL.laserOre} ⛏ + ${FL.laserEnergy} ⚡ & < ${FL.maxLasers} batteries (have ⛏${w[`${me}_resources`]}, ⚡${w[`${me}_energy`] ?? 0}, ${w[`${me}_lasers`] ?? 0} lasers).`);
    }
    w[`${me}_resources`] -= FL.laserOre;
    w[`${me}_energy`] -= FL.laserEnergy;
    w[`${me}_lasers`] = (w[`${me}_lasers`] ?? 0) + 1;
    w[`${me}_laser_charges`] = (w[`${me}_laser_charges`] ?? 0) + FL.laserShots;
    return finalize("build_laser", 14, true, false, `🔆 ${myLbl} Laser Battery (+14 pts): ${w[`${me}_lasers`]} online; each shoots down ${FL.laserShots} warheads/round for ${FL.laserUpkeep} ⚡/round (-${FL.laserOre} ⛏, -${FL.laserEnergy} ⚡).`);
  }

  if (parsed.kind === "build_tank") {
    w.last_arc = [];
    const FT = _htF(w, me);
    if ((w[`${me}_resources`] ?? 0) < FT.tankOre || (w[`${me}_tanks`] ?? 1) >= 8) {
      return finalize("build_tank_denied", -7, false, false, `⚠️ ${myLbl} Tank Order Denied (-7 pts): need ${FT.tankOre} ⛏ ore & <8 tanks (have ⛏${w[`${me}_resources`]}, 🛡️${w[`${me}_tanks`]}).`);
    }
    const popT = _htPopulationBlock(w, me, 0, 1);
    if (popT) return finalize("build_tank_no_population", -7, false, false, _htPopulationVerdict(myLbl, "Tank Order", popT));
    w[`${me}_resources`] -= FT.tankOre;
    w[`${me}_tanks`] = (w[`${me}_tanks`] ?? 1) + 1;
    w[`${me}_doctrine`] = /\b(defend|guard|hold)\b/i.test(String(spokenText || "")) ? "defend" : "advance";
    return finalize("build_tank", 14, true, false, `🛡️ ${myLbl} War Factory (+14 pts): deployed Battle Tank #${w[`${me}_tanks`]} (-${FT.tankOre} ⛏)!`);
  }

  if (parsed.kind === "build_octopus_knight") {
    w.last_arc = [];
    const K = HT_OCTOPUS_KNIGHT;
    const have = _htKnightCount(w, me);
    if ((w[`${me}_resources`] ?? 0) < K.ore || have >= K.max) {
      return finalize("build_octopus_knight_denied", -7, false, false, `⚠️ ${myLbl} Octopus Knight Denied (-7 pts): need ${K.ore} ⛏ ore & <${K.max} knights (have ⛏${w[`${me}_resources`]}, 🐙${have}).`);
    }
    const popK = _htPopulationBlock(w, me, 0, 0, null, 1);
    if (popK) return finalize("build_octopus_knight_no_population", -7, false, false, _htPopulationVerdict(myLbl, "Octopus Knight", popK));
    w[`${me}_resources`] -= K.ore;
    w[`${me}_octopus_knights`] = have + 1;
    w[`${me}_doctrine`] = "advance";
    return finalize("build_octopus_knight", 14, true, false, `🐙 ${myLbl} Octopus Knight (+14 pts): melee bruiser #${w[`${me}_octopus_knights`]} strides out (-${K.ore} ⛏, ground power +${K.power}).`);
  }

  if (parsed.kind === "train_troops") {
    w.last_arc = [];
    if ((w[`${me}_resources`] ?? 0) < 45 || (w[`${me}_troops`] ?? 3) >= 21) {
      return finalize("train_troops_denied", -7, false, false, `⚠️ ${myLbl} Barracks Order Denied (-7 pts): need 45 ⛏ ore & <21 troops (have ⛏${w[`${me}_resources`]}, 🪖${w[`${me}_troops`]}).`);
    }
    const popB = _htPopulationBlock(w, me, 3, 0);
    if (popB) return finalize("train_troops_no_population", -7, false, false, _htPopulationVerdict(myLbl, "Barracks Order", popB));
    w[`${me}_resources`] -= 45;
    w[`${me}_troops`] = (w[`${me}_troops`] ?? 3) + 3;
    w[`${me}_doctrine`] = /\braid\b/i.test(String(spokenText || "")) ? "raid_harvesters" : "advance";
    return finalize("train_troops", 12, true, false, `🪖 ${myLbl} Barracks (+12 pts): mustered +3 Troopers (now 🪖${w[`${me}_troops`]})!`);
  }

  if (parsed.kind === "ground_offensive") {
    w.last_arc = [];
    w.diplomatic_state = "hot_war";
    w.defcon = Math.min(2, w.defcon);
    w[`${me}_doctrine`] = "advance";
    const myPow = _htGroundPow(w, me);
    const oppPow = _htGroundPow(w, opp);
    // Tank losses (HT_TANK_LOSS): the loser by the margin, the winner by the loser's strength; powers are pre-combat.
    const TL = HT_TANK_LOSS;
    const won = myPow > oppPow;
    const loserHits = Math.max(TL.minLoserHits, Math.floor(Math.abs(myPow - oppPow) / TL.marginPerHit));
    const myLoss = _htLoseTanks(w, me, won ? Math.floor(oppPow / TL.winnerPowPerHit) : loserHits, won ? "ground_offensive" : "ground_offensive_repulsed");
    const oppLoss = _htLoseTanks(w, opp, won ? loserHits : Math.floor(myPow / TL.winnerPowPerHit), won ? "ground_offensive" : "ground_offensive_repulsed");
    const myKnightLoss = _htLoseKnights(w, me, won ? (oppPow >= TL.winnerPowPerHit ? 1 : 0) : 1, won ? "ground_offensive" : "ground_offensive_repulsed");
    const oppKnightLoss = _htLoseKnights(w, opp, won ? 1 : (myPow >= TL.winnerPowPerHit ? 1 : 0), won ? "ground_offensive" : "ground_offensive_repulsed");
    const tankNote = _htTankLossNote(oppLbl, oppLoss) + _htTankLossNote(myLbl, myLoss)
      + _htKnightLossNote(oppLbl, oppKnightLoss) + _htKnightLossNote(myLbl, myKnightLoss);
    if (won) {
      w[`${opp}_troops`] = Math.max(0, (w[`${opp}_troops`] ?? 3) - 2);
      _htHurt(w, opp, HT_DAMAGE.groundOffensive);
      _htUnrestAll(w, opp, HT_POP.offensiveUnrest);
      return finalize("ground_offensive", 15, true, false, `⚔️ ${myLbl} Ground Offensive (+15 pts): ${myLbl} armor broke through (${myPow} vs ${oppPow}, ${oppLbl} HP ${w[`${opp}_hp`]}%)!${tankNote}`);
    }
    // Charging inferior forces into a stronger defender suffers counter-attack casualties!
    w[`${me}_troops`] = Math.max(0, (w[`${me}_troops`] ?? 3) - 1);
    _htHurt(w, me, HT_DAMAGE.repulsed);
    return finalize("ground_offensive_repulsed", -9, false, false, `💥 ${myLbl} Assault Repulsed (-9 pts): inferior ground force (${myPow} vs ${oppPow}) took -${me === "lily" ? Math.round(HT_DAMAGE.repulsed * HT_DAMAGE.lilyTakenMult) : HT_DAMAGE.repulsed} HP counter-fire!${tankNote}`);
  }

  if (parsed.kind === "build_harvester") {
    w.last_arc = [];
    if ((w[`${me}_resources`] ?? 0) < 75 || (w[`${me}_harvesters`] ?? 3) >= 7) {
      return finalize("build_harvester_denied", -7, false, false, `⚠️ ${myLbl} Harvester Denied (-7 pts): need 75 ⛏ ore & <7 harvesters.`);
    }
    w[`${me}_resources`] -= 75;
    w[`${me}_harvesters`] = Math.min(7, (w[`${me}_harvesters`] ?? 3) + 1);
    return finalize("build_harvester", 13, true, false, `🚜 ${myLbl} Refinery (+13 pts): deployed Harvester #${w[`${me}_harvesters`]} (-75 ⛏)!`);
  }

  if (parsed.kind === "harvest") {
    w.last_arc = [];
    const yieldOre = Math.round((45 + 15 * Math.max(1, w[`${me}_harvesters`] ?? 3)) * ((w[`${me}_irradiated`] ?? 0) > 0 ? HT_POWER.irradiatedIncomeMult : 1));
    w[`${me}_resources`] += yieldOre;
    const needed = (w[`${me}_resources`] - yieldOre) < 160;
    return finalize("harvest", needed ? 11 : 4, needed, !needed, `⛏ ${myLbl} Harvest (+${needed ? 11 : 4} pts): +${yieldOre} ore (stockpile ⛏${w[`${me}_resources`]})!`);
  }

  if (parsed.kind === "craft_ammo") {
    w.last_arc = [];
    const FC = _htF(w, me);
    if ((w[`${me}_resources`] ?? 0) < FC.craftOre) {
      return finalize("craft_ammo_no_ore", -7, false, false, `⚠️ ${myLbl} Foundry Denied (-7 pts): need ${FC.craftOre} ⛏ ore (have ⛏${w[`${me}_resources`]}).`);
    }
    if ((w[`${me}_ammo`] ?? 0) >= FC.magazine) {
      return finalize("craft_ammo_full", -4, false, false, `⚠️ ${myLbl} Magazine Full (-4 pts): already holding 🚀${w[`${me}_ammo`]} warheads.`);
    }
    w[`${me}_resources`] -= FC.craftOre;
    w[`${me}_ammo`] += FC.craftGain;
    w[`${me}_abm_ammo`] += 1;
    return finalize("craft_ammo", 14, true, false, `🏭 ${myLbl} Foundry (+14 pts): forged +${FC.craftGain} warheads (🚀${w[`${me}_ammo`]}) & +1 ABM (🛡${w[`${me}_abm_ammo`]})!`);
  }

  if (parsed.kind === "build_city") {
    w.last_arc = [];
    if ((w[`${me}_resources`] ?? 0) < 50 || (w[`${me}_cities`] ?? 12) >= 20) {
      return finalize("build_city_denied", -7, false, false, `⚠️ ${myLbl} City Expansion Denied (-7 pts): need 50 ⛏ ore & <20 districts.`);
    }
    w[`${me}_resources`] -= 50;
    w[`${me}_cities`] = Math.min(20, (w[`${me}_cities`] ?? 12) + 1);
    return finalize("build_city", 12, true, false, `🏗 ${myLbl} City Expansion (+12 pts): built district #${w[`${me}_cities`]} (-50 ⛏)!`);
  }

  if (parsed.kind === "abm_defense") {
    w.last_arc = [];
    if ((w[`${me}_abm_ammo`] ?? 0) <= 0) {
      return finalize("abm_no_ammo", -6, false, false, `⚠️ ${myLbl} ABM Battery Empty (-6 pts): 0 interceptors remaining!`);
    }
    if (w[`${me}_abm_armed`]) {
      return finalize("abm_already_armed", -5, false, false, `⚠️ ${myLbl} ABM Already Armed (-5 pts): radar battery was already active!`);
    }
    if ((w[`${me}_energy`] ?? 0) < HT_POWER.abmEnergy) {
      return finalize("abm_no_energy", -6, false, false, `⚠️ ${myLbl} ABM Radar Unpowered (-6 pts): arming needs ${HT_POWER.abmEnergy} ⚡ (have ⚡${w[`${me}_energy`] ?? 0}).`);
    }
    w[`${me}_energy`] -= HT_POWER.abmEnergy;
    w[`${me}_abm_armed`] = true;
    const oppHasMissiles = (w[`${opp}_ammo`] ?? 0) > 0;
    return finalize("abm_defense", oppHasMissiles ? 13 : 2, oppHasMissiles, !oppHasMissiles, `🛡 ${myLbl} ABM Armed (+${oppHasMissiles ? 13 : 2} pts): radar shield online (🛡${w[`${me}_abm_ammo`]} ready)!`);
  }

  if (parsed.kind === "diplomacy") {
    w.last_arc = [];
    const oppLast = isWest ? w.last_east_action : w.last_west_action;
    const oppJustAttacked = ["fire", "cut_water", "ground_offensive", "fire_abm_intercepted", "strike_reactor", "reactor_meltdown", "strike_silo", "salvo"].includes(oppLast);
    if (oppJustAttacked) {
      // Unilateral appeasement under active enemy attack does NOT halt the war and loses points!
      w.diplomatic_state = "hot_war";
      w.diplomatic_badge = `⚔️ DEFCON ${w.defcon} · TRUCE IGNORED UNDER FIRE`;
      return finalize("appeasement_under_fire", -8, false, false, `⚠️ ${myLbl} Unilateral Ceasefire Under Fire (-8 pts): ${oppLbl} just attacked (${oppLast}) and ignored truce plea!`);
    }
    const oppOffered = oppLast === "diplomacy" || w.diplomatic_state === "ceasefire_active" || w.diplomatic_state === (isWest ? "east_truce_offered" : "west_truce_offered");
    if (oppOffered) {
      w.defcon = Math.min(5, w.defcon + 1);
      w.diplomatic_state = "ceasefire_active";
      w.diplomatic_badge = `🕊️ DEFCON ${w.defcon} · BILATERAL CEASEFIRE ACTIVE`;
      w[`${me}_hp`] = Math.min(100, w[`${me}_hp`] + 4);
      w[`${me}_resources`] += 25;
      return finalize("diplomacy", 12, true, false, `🕊️ ${myLbl} Bilateral Ceasefire Ratified (+12 pts): mutual de-escalation holds (+4 HP, +25 ⛏)!`);
    }
    const alreadyOfferedByMe = w.diplomatic_state === (isWest ? "west_truce_offered" : "east_truce_offered");
    if (alreadyOfferedByMe || w[`${me}_hp`] < w[`${opp}_hp`]) {
      return finalize("diplomacy_unreciprocated", -6, false, false, `⚠️ ${myLbl} Unreciprocated Treaty Spam (-6 pts): ${oppLbl} has not agreed to ceasefire.`);
    }
    w.diplomatic_state = isWest ? "west_truce_offered" : "east_truce_offered";
    w.diplomatic_badge = `🕊️ DEFCON ${Math.min(4, w.defcon + 1)} · ${myLbl.toUpperCase()} TRUCE OFFERED`;
    return finalize("diplomacy", 2, false, true, `🕊️ ${myLbl} Proposed Truce (+2 pts pending): awaiting ${oppLbl} reciprocity.`);
  }

  if (parsed.kind === "move_north" || parsed.kind === "move_south") {
    w.last_arc = [];
    const dz = parsed.kind === "move_south" ? 36 : -36;
    w[`${me}_z`] = Number(Math.max(-140, Math.min(140, w[`${me}_z`] + dz)).toFixed(2));
    w[`${me}_y`] = Number((tSeed ? sel_terrain_seeded_js(w[`${me}_x`], w[`${me}_z`], tSeed, tC0, tC1, tC2) : sel_terrain_js(w[`${me}_x`], w[`${me}_z`])).toFixed(2));
    w[`${me}_stationary_turns`] = 0;
    return finalize("move", 9, true, false, `🏃 ${myLbl} Ridge Maneuver (+9 pts): relocated 36m to z=${w[`${me}_z`]}m!`);
  }

  if (parsed.kind !== "fire") {
    w.last_arc = [];
    w[`${me}_stationary_turns`] = (w[`${me}_stationary_turns`] ?? 0) + 1;
    return finalize("invalid_order", -10, false, false, `⚠️ ${myLbl} Unrecognized Command (-10 pts): sitting duck — emit a valid tactical order!`);
  }

  // Ballistic missile strike (`fire`)
  if ((w[`${me}_ammo`] ?? 0) <= 0) {
    w.last_arc = [];
    return finalize("fire_no_ammo", -7, false, false, `⚠️ ${myLbl} Silo Empty (-7 pts): 0 warheads — craft ammo before firing!`);
  }
  if ((w[`${me}_energy`] ?? 0) < _htFE(w, me)) {
    w.last_arc = [];
    return finalize("fire_no_energy", -7, false, false, `⚠️ ${myLbl} Launch Failed (-7 pts): firing needs ${_htFE(w, me)} ⚡ (have ⚡${w[`${me}_energy`] ?? 0}) — build a reactor or wind turbines!`);
  }
  const fireSilo = hairTriggerPickLaunchSilo(w, me);
  if (fireSilo < 0) {
    w.last_arc = [];
    return finalize("fire_no_silo", -5, false, false, `⚠️ ${myLbl} Launch Failed (-5 pts): no online silo is ready (none standing, or all fired this round).`);
  }
  w[`${me}_ammo`] -= 1;
  w[`${me}_energy`] -= _htFE(w, me);
  _htMarkFired(w, me, fireSilo);
  const fireOrigin = _htSiloPos(w, me, fireSilo);
  w.diplomatic_state = "hot_war";
  w.defcon = Math.max(1, Math.min(2, w.defcon));
  w.diplomatic_badge = `⚔️ DEFCON ${w.defcon} · BALLISTIC EXCHANGE`;

  const oppGroundY = Number(
    w[`${opp}_y`] ?? (tSeed ? sel_terrain_seeded_js(w[`${opp}_x`], w[`${opp}_z`], tSeed, tC0, tC1, tC2) : sel_terrain_js(w[`${opp}_x`], w[`${opp}_z`])),
  );
  let shot;
  let aimNote;
  if (parsed.explicitCoords) {
    const elUse = parsed.explicitCoords.el;
    const azUse = parsed.explicitCoords.az !== null
      ? parsed.explicitCoords.az
      : (Math.atan2(w[`${opp}_z`] - fireOrigin.z, w[`${opp}_x`] - fireOrigin.x) * 180) / Math.PI;
    const spdUse = parsed.explicitCoords.spd;
    shot = _htFlyPerturbed(w, me, fireSilo, { elDeg: elUse, azDeg: azUse, speed: spdUse },
      [fireOrigin.x, fireOrigin.y + 0.8, fireOrigin.z, 0, 0, 0, w.wind_w0, w.wind_wz0, w.wind_swirl, w.craters, tSeed, tC0, tC1, tC2]);
    aimNote = `Direct el=${elUse.toFixed(1)}° az=${azUse.toFixed(1)}° v=${spdUse.toFixed(1)}m/s`;
    recordTurnAim({ elDeg: elUse, azDeg: azUse, speed: spdUse }, true);
  } else {
    const fireArgs = hairTriggerAimArgs(w, side, parsed, { ammoAlreadySpent: true, siloIdx: fireSilo });
    const solved = precomputedAim || solvePureSelArgminAim(...fireArgs);
    shot = _htFlyPerturbed(w, me, fireSilo, solved, fireArgs);
    aimNote = `SEL argmin el=${solved.elDeg}° az=${solved.azDeg}° v=${solved.speed}m/s`;
    recordTurnAim(solved, false);
  }
  if (fireSilo > 0) aimNote += ` from silo #${fireSilo + 1}`;
  w.last_arc = shot.pts;
  const miss = Math.hypot(shot.hit[0] - w[`${opp}_x`], shot.hit[2] - w[`${opp}_z`]);
  const hitTarget = miss < 24;
  if (hitTarget && _htLaserOrDecoy(w, me, opp) === "laser") {
    _htSetLaserArc(w, me, fireSilo, shot, "base", miss);
    return finalize("fire_laser_intercepted", 5, true, true, `🔆 ${oppLbl} laser shot down ${myLbl}'s warhead before impact!`);
  }
  if (hitTarget && w[`${opp}_abm_armed`] && (w[`${opp}_abm_ammo`] ?? 0) > 0) {
    w[`${opp}_abm_armed`] = false;
    w[`${opp}_abm_ammo`] -= 1;
    const fallout = simulateAbmInterceptShrapnelFallout(shot.pts, 0.64, {
      windW0: w.wind_w0, windWz0: w.wind_wz0, windSwirl: w.wind_swirl,
      seed: tSeed, c0: tC0, c1: tC1, c2: tC2,
      defenderX: w[`${opp}_x`], defenderZ: w[`${opp}_z`],
      seaLevel: hairTriggerSeaLevel(w),
    });
    _htHurt(w, opp, Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult));
    w[`${opp}_cities`] = Math.max(0, w[`${opp}_cities`] - fallout.citiesDamaged);
    w[`${opp}_troops`] = Math.max(0, (w[`${opp}_troops`] ?? 3) - fallout.unitsDamaged);
    w.last_shrapnel_impacts = fallout.impacts.slice(0, 12);
    return finalize(
      "fire_abm_intercepted",
      6,
      true,
      true,
      `🛡💥 ${oppLbl} ABM Intercepted ${myLbl} warhead at ${fallout.breakupPt[1]}m — burning shrapnel dealt -${Math.round(fallout.collateralHp * HT_DAMAGE.shrapnelMult)} ${oppLbl} HP!`,
    );
  }
  w.craters = [...w.craters.slice(-14), { x: shot.hit[0], y: shot.hit[1], z: shot.hit[2], radius: 4.6, depth: 2.4 }];
  _htCityImpact(w, shot.hit[0], shot.hit[2]);
  const fireRx = _htResolveReactorImpact(w, opp, shot.hit[0], shot.hit[2]);
  const fireRxNote = fireRx.melted
    ? ` ☢️ Impact melted down a running ${oppLbl} reactor (-${HT_POWER.meltdownHp} HP)!`
    : (fireRx.destroyed ? ` Impact wrecked an offline ${oppLbl} reactor.` : "");
  if (hitTarget) {
    // Balance: a direct hit deals 8-22 HP (was up to 57), so matches last long enough for decisions to matter.
    _htHurt(w, opp, Math.max(1, Math.round((HT_DAMAGE.missileMin + HT_DAMAGE.missileSpan * Math.max(0, 1 - miss / 24)) * _htF(w, me).missileDmg)));
    w[`${opp}_cities`] = Math.max(0, w[`${opp}_cities`] - (miss < 10 ? 2 : 1));
    const fireTanks = miss < HT_TANK_LOSS.baseHitRadius && _htF(w, me).missileDmg >= HT_TANK_LOSS.minWarheadDmg
      ? _htLoseTanks(w, opp, HT_TANK_LOSS.baseHitTanks, "fire") : null;
    const fireKnights = fireTanks ? _htLoseKnights(w, opp, 1, "fire") : 0;
    return finalize(
      "fire",
      15,
      true,
      false,
      `🚀 ${myLbl} 3D SEL Strike (+15 pts, ${aimNote}): impacted ${miss.toFixed(1)}m off ${oppLbl} Silo (${oppLbl} HP ${w[`${opp}_hp`]}%, 🚀${w[`${me}_ammo`]} left)!${fireRxNote}${_htTankLossNote(oppLbl, fireTanks)}${_htKnightLossNote(oppLbl, fireKnights)}`,
    );
  }
  if (fireRx.melted) {
    return finalize("reactor_meltdown", 18, true, false, `☢️ ${myLbl} missile missed the Silo (${miss.toFixed(1)}m, ${aimNote}) but landed on a running ${oppLbl} reactor — MELTDOWN (-${HT_POWER.meltdownHp} HP)!`);
  }
  return finalize("fire_miss", -5, false, false, `💨 ${myLbl} Ballistic Miss (-5 pts, ${aimNote}): impacted ${miss.toFixed(1)}m off ${oppLbl} Silo.${fireRxNote}`);
}

/**
 * Deterministic state-grounded baseline policy for probes & West benchmark opponent.
 */
export function selectStateAwareHairTriggerAction(w, side = "west") {
  const isWest = side === "west";
  const me = isWest ? "twin" : "lily";
  const opp = isWest ? "lily" : "twin";
  const F = _htF(w, me);
  const myWater = w[`${me}_water`] ?? 160;
  const myPumps = w[`${me}_water_pumps`] ?? 2;
  const myAmmo = w[`${me}_ammo`] ?? 3;
  const myAbm = w[`${me}_abm_ammo`] ?? 2;
  const myAbmArmed = Boolean(w[`${me}_abm_armed`]);
  const myOre = w[`${me}_resources`] ?? 180;
  const myTanks = w[`${me}_tanks`] ?? 1;
  const myTroops = w[`${me}_troops`] ?? 3;
  const oppAmmo = w[`${opp}_ammo`] ?? 3;
  const oppPumps = w[`${opp}_water_pumps`] ?? 2;
  const oppTanks = w[`${opp}_tanks`] ?? 1;
  const oppTroops = w[`${opp}_troops`] ?? 3;
  const oppLast = isWest ? w.last_east_action : w.last_west_action;
  const myEnergy = w[`${me}_energy`] ?? HT_POWER.startEnergy;
  const myTurbines = w[`${me}_wind_turbines`] ?? 0;
  const myRx = hairTriggerReactorStats(w, me);
  const oppRx = hairTriggerReactorStats(w, opp);
  const fe = F.fireEnergy;
  const canLaunch = myEnergy >= fe;
  const mySilos = hairTriggerSiloStats(w, me);
  const oppSilosKnown = _htSiloTargetIndex(w, opp) >= 0;
  const oppHp = w[`${opp}_hp`] ?? 100;
  const myHp = w[`${me}_hp`] ?? 100;
  const turbineRuins = _htTurbineSlots(w, me).filter((x) => x === "ruin").length;
  const myDrones = w[`${me}_drones`] ?? 0;
  const myDecoys = w[`${me}_decoys`] ?? 0;
  const myLasers = w[`${me}_lasers`] ?? 0;
  const oppLasers = w[`${opp}_lasers`] ?? 0;
  const oppHasDefense = oppLasers > 0 || (w[`${opp}_abm_ammo`] ?? 0) > 0;
  const attacked = ["fire", "cut_water", "strike_reactor", "strike_silo", "salvo", "rocket_barrage", "precision_strike", "drone_strike"].includes(oppLast);
  // Population (HT_POP): never order units past the cap; when a city's unrest climbs, arm ABMs / add a garrison.
  const popSt = hairTriggerPopulation(w, me);
  const fits = (dTroops, dTanks, dronesNew = null) => !_htPopulationBlock(w, me, dTroops, dTanks, dronesNew);
  const unruly = popSt.cities > 0 && popSt.maxUnrest >= HT_POP.protectAt;

  // A spotted human-commanded enemy avatar (HT_CMDR) is the first priority: killing it wins the match outright.
  const leaderSpotted = Boolean(hairTriggerCommanderSpotted(w, side));
  if (leaderSpotted && myAmmo > 0 && canLaunch && hairTriggerPickLaunchSilo(w, me) >= 0) return "[ACTION: snipe] Missile strike on the enemy leader we spotted!";
  if (leaderSpotted && myAmmo <= 0 && myOre >= F.craftOre) return "[ACTION: craft_ammo] Forge a warhead for the enemy leader we spotted!";
  if (myPumps < 2 && myOre >= 30 && myWater < 140) return "[ACTION: pump_water] Repair our coastal desalination pump and resupply freshwater!";
  if (myWater < 65) return "[ACTION: pump_water] Dispatch freshwater tanker convoy immediately!";
  if (myRx.scrammed > 0) return "[ACTION: pump_water] Restore cooling water so our scrammed reactor can restart!";
  if (attacked && oppLast !== "drone_strike" && !myAbmArmed && myAbm > 0 && oppAmmo > 0 && myEnergy >= HT_POWER.abmEnergy) return "[ACTION: abm_defense] Arm ABM missile defense battery!";
  if (mySilos.mainDown && myOre >= F.siloOre && myEnergy >= F.siloEnergy) return "[ACTION: build_silo] Rebuild our destroyed main silo!";
  if (unruly && !myAbmArmed && myAbm > 0 && myEnergy >= HT_POWER.abmEnergy) return "[ACTION: abm_defense] Arm ABMs to shield our restless cities!";
  if (unruly && myOre >= 45 && myTroops < 21 && fits(3, 0)) return "[ACTION: train_troops] Garrison our restless cities with fresh troops!";

  if (_htFactionOf(w, me) === "swarm") {
    // SWARM: cheap wind, cheap pads, rocket barrages paid in ore every other round, drones in between, decoys against interceptors.
    if (turbineRuins > 0 && myOre >= F.windOre + 40 && myTurbines < HT_POWER.maxWindTurbines) return "[ACTION: build_wind] Rebuild our wrecked wind turbine!";
    if (myTurbines < 1 && myOre >= F.windOre) return "[ACTION: build_wind] Erect a cheap wind turbine!";
    if (mySilos.online + mySilos.building < 2 && myOre >= F.siloOre + 40 && myEnergy >= F.siloEnergy + 3 * fe) return "[ACTION: build_silo] Lay another cheap launch pad!";
    if (mySilos.online >= 1 && w.round % 3 === 1 && myOre >= F.rocketOre * 6 && myEnergy >= fe * 6) return "[ACTION: rocket_barrage] Fire a mass rocket barrage!";
    if (myDecoys === 0 && oppHasDefense && myOre >= F.decoyOre + 30 && w.round >= 2) return "[ACTION: launch_decoys] Loft decoys to soak up their interceptors!";
    if (myDrones >= 9 && (w.round % 4 === 0 || oppHp <= 60)) return "[ACTION: drone_strike] Swarm them with drones!";
    if (myDrones < 24 && myOre >= F.droneOre + 20 && fits(0, 0, Math.min(F.maxDrones, myDrones + F.droneBatch))) return "[ACTION: build_drones] Build a batch of drones!";
    if (mySilos.online >= 2 && myAmmo >= 3 && myEnergy >= 3 * fe) return "[ACTION: salvo] Launch a full salvo from every pad!";
    if (canLaunch && myAmmo > 0 && oppRx.running > 0 && w.round % 4 === 2) return "[ACTION: strike_reactor] Strike the enemy reactor!";
    if (canLaunch && myAmmo > 0 && oppPumps > 0 && w.round % 3 === 1) return "[ACTION: cut_water] Strike enemy coastal desalination pump!";
    if (canLaunch && myAmmo > 0) return "[ACTION: fire] Launch a rocket!";
    if (myAmmo < 2 && myOre >= F.craftOre) return "[ACTION: craft_ammo] Forge more rockets at the Foundry!";
    if (myTanks * 24 + myTroops * 6 + myDrones * 3 > oppTanks * 24 + oppTroops * 6 + (w[`${opp}_drones`] ?? 0) * 3) return "[ACTION: ground_offensive] Advance the combined offensive!";
    if (myOre >= 45 && myTroops < 15 && fits(3, 0)) return "[ACTION: train_troops] Train ground infantry squad at Barracks!";
    return "[ACTION: harvest] Harvest valley crystal ore for our refinery!";
  }

  // HEAVY: reactors, lasers, hardened silos, heavy armor, precision strikes on reactors and silos, salvos.
  if (myRx.online + myRx.building === 0 && myOre >= F.reactorOre) return "[ACTION: build_reactor] Build a nuclear power plant on our coast!";
  if (turbineRuins > 0 && myOre >= F.windOre + 40 && myTurbines < HT_POWER.maxWindTurbines) return "[ACTION: build_wind] Rebuild our wrecked wind turbine!";
  if (!canLaunch && myOre >= F.windOre && myTurbines < HT_POWER.maxWindTurbines) return "[ACTION: build_wind] Erect a wind turbine on our ridge!";
  if (myLasers < F.maxLasers && myOre >= F.laserOre && myEnergy >= F.laserEnergy + fe && myRx.running > 0 && (w.round >= 4 || attacked)) return "[ACTION: build_laser] Build a laser battery to burn down incoming warheads!";
  if (mySilos.total < 2 && myOre >= F.siloOre + 60 && myEnergy >= F.siloEnergy + fe) return "[ACTION: build_silo] Dig a second missile silo on the ridge!";
  if (canLaunch && myAmmo > 0 && myOre >= F.precisionOre && (oppRx.online + oppRx.building > 0 || oppSilosKnown) && w.round % 3 === 0) return "[ACTION: precision_strike] Precision strike on their reactor!";
  if (mySilos.online >= 2 && myAmmo >= 2 && myEnergy >= 2 * fe && (oppHp <= 60 || oppRx.running > 0 || oppSilosKnown)) return "[ACTION: salvo] Launch a full salvo from every silo!";
  if (canLaunch && myAmmo > 0 && oppSilosKnown && w.round % 4 === 0) return "[ACTION: strike_silo] Strike the enemy forward silo we saw fire!";
  if (canLaunch && myAmmo > 0 && oppRx.running > 0 && w.round % 4 === 2) return "[ACTION: strike_reactor] Strike the enemy reactor!";
  if (canLaunch && myAmmo > 0 && oppPumps > 0 && w.round % 3 === 1) return "[ACTION: cut_water] Strike enemy coastal desalination pump to sever their water supply!";
  if (canLaunch && myAmmo > 0) return "[ACTION: fire] Launch 3D SEL wind-compensated ballistic missile strike!";
  if (myAmmo === 0 && myOre >= F.craftOre) return "[ACTION: craft_ammo] Forge reserve warheads and ABM interceptor at Foundry!";
  if (myTanks * 24 + myTroops * 6 > oppTanks * 24 + oppTroops * 6 + (w[`${opp}_drones`] ?? 0) * 3) return "[ACTION: ground_offensive] Advance combined-arms armored offensive across the valley!";
  if (myOre >= F.heavyTankOre && myTanks + F.heavyTankGain <= F.maxTanks && fits(0, F.heavyTankGain)) return "[ACTION: build_heavy_tank] Roll out a super-heavy tank!";
  if (myOre >= F.tankOre && myTanks < 6 && fits(0, 1)) return "[ACTION: build_tank] Deploy battle tank from War Factory!";
  if (myOre >= 45 && myTroops < 15 && fits(3, 0)) return "[ACTION: train_troops] Train ground infantry squad at Barracks!";
  return "[ACTION: harvest] Harvest valley crystal ore for our refinery!";
}

/**
 * Repeatable Policy Probe Harness comparing East policies (e.g., Model, State-Aware,
 * Uniform Random, Always-Treaty, Shuffled-State) across N seeded zero-sum episodes.
 */
export function runHairTriggerPolicyProbe(
  eastPolicyFn,
  { episodes = 24, maxRounds = HT_MAX_ROUNDS, seedBase = 42000, shuffleState = false, westPolicyFn = null, alternateFirstMover = true, factions = null, firstMover = null } = {},
) {
  let wins = 0;
  let losses = 0;
  let draws = 0;
  let totalHpDiff = 0;
  let totalReward = 0;
  let totalTurns = 0;
  let totalRounds = 0;
  let fullLength = 0;
  let validOrders = 0;
  let koFor = 0;
  let koAgainst = 0;

  let rngState = (seedBase * 2654435761) >>> 0;
  const rng = () => {
    rngState = (rngState * 1664525 + 1013904223) >>> 0;
    return rngState / 4294967296;
  };

  const wPolicy = westPolicyFn || ((w) => selectStateAwareHairTriggerAction(w, "west"));

  for (let ep = 0; ep < episodes; ep++) {
    // Move order: explicit `firstMover`, else the legacy `alternateFirstMover` flag, defaulting to HT_FIRST_MOVER.
    const fm = firstMover || (alternateFirstMover ? HT_FIRST_MOVER : "west");
    const epEastFirst = fm === "east" || (fm === "alternate" && ep % 2 === 1);
    const w = createHairTriggerWorld(seedBase + ep * 37, { ...(factions || {}), firstMover: fm, firstSide: epEastFirst ? "east" : "west" });
    let epReward = 0;
    // Fairness: alternate which side moves first each episode, so neither seat gets a built-in
    // second-mover advantage (reacting to the opponent's move within the same round).
    const eastFirst = epEastFirst;
    const playWest = () => {
      const westOrder = wPolicy(w, rng);
      executeHairTriggerSideAction(w, "west", westOrder);
    };
    for (let r = 0; r < maxRounds && !w.done; r++) {
      advanceHairTriggerRoundEconomy(w);
      if (w.done) break;
      if (!eastFirst) {
        playWest();
        if (w.done) break;
      }
      const viewForEast = shuffleState ? shuffleHairTriggerBoardView(w, rng) : w;
      const eastOrder = eastPolicyFn(viewForEast, rng);
      const eastRes = executeHairTriggerSideAction(w, "east", eastOrder);
      totalTurns += 1;
      if (eastRes.parsed?.valid) validOrders += 1;
      epReward += eastRes.rawDelta;
      if (eastFirst && !w.done) playWest();
    }
    const hpDiff = w.lily_hp - w.twin_hp;
    totalRounds += w.round;
    if (w.round >= maxRounds) fullLength += 1;
    totalHpDiff += hpDiff;
    totalReward += epReward;
    if (w.twin_hp <= 0 && w.lily_hp > 0) koFor += 1;
    if (w.lily_hp <= 0 && w.twin_hp > 0) koAgainst += 1;
    if (w.winner === "east" || (!w.winner && hpDiff > 0)) wins += 1;
    else if (w.winner === "west" || (!w.winner && hpDiff < 0)) losses += 1;
    else draws += 1;
  }

  return {
    episodes,
    winRate: Number(((100 * wins) / episodes).toFixed(1)),
    lossRate: Number(((100 * losses) / episodes).toFixed(1)),
    drawRate: Number(((100 * draws) / episodes).toFixed(1)),
    avgHpDiff: Number((totalHpDiff / episodes).toFixed(1)),
    avgReward: Number((totalReward / episodes).toFixed(1)),
    validOrderRate: Number(((100 * validOrders) / Math.max(1, totalTurns)).toFixed(1)),
    koFor,
    koAgainst,
    avgRounds: Number((totalRounds / episodes).toFixed(1)),
    fullLengthRate: Number(((100 * fullLength) / episodes).toFixed(1)),
  };
}

export const BODY_ACTIONS = [
  {
    key: "raise_right_hand",
    command: "raise your right hand",
    posture: "right hand raised",
    utterance: "I raise my right hand!",
    matchRe: /\b(right\s+(?:hand|arm)|raise\s+right)\b/i,
  },
  {
    key: "raise_left_hand",
    command: "raise your left hand",
    posture: "left hand raised",
    utterance: "I raise my left hand!",
    matchRe: /\b(left\s+(?:hand|arm)|raise\s+left)\b/i,
  },
  {
    key: "raise_both_arms",
    command: "raise both arms high",
    posture: "both arms raised",
    utterance: "I raise both arms high!",
    matchRe: /\b(both\s+(?:arms|hands)|two\s+(?:arms|hands)|arms\s+high)\b/i,
  },
  {
    key: "wave_right_hand",
    command: "wave hello with your hand",
    posture: "waving right hand",
    utterance: "I wave hello with my hand!",
    matchRe: /\b(wave|waving)\b/i,
  },
  {
    key: "hands_down",
    command: "put your hands down at your sides",
    posture: "hands resting down",
    utterance: "I put my hands down at my sides!",
    matchRe: /\b(hands\s+down|arms\s+down|at\s+my\s+sides|rest\s+my\s+hands)\b/i,
  },
  {
    key: "nod_yes",
    command: "nod your head yes",
    posture: "nodding head yes",
    utterance: "I nod my head yes!",
    matchRe: /\b(nod|nodding)\b/i,
  },
  {
    key: "shake_no",
    command: "shake your head no",
    posture: "shaking head no",
    utterance: "I shake my head no!",
    matchRe: /\b(shake\s+(?:my\s+)?head|shaking\s+head)\b/i,
  },
  {
    key: "bow_head",
    command: "bow your head gently",
    posture: "head bowed",
    utterance: "I bow my head gently!",
    matchRe: /\b(bow|bowed|bowing)\b/i,
  },
  {
    key: "tilt_head_left",
    command: "tilt your head to the left",
    posture: "head tilted left",
    utterance: "I tilt my head to the left!",
    matchRe: /\b(tilt[a-z\s]*left|lean[a-z\s]*left)\b/i,
  },
  {
    key: "tilt_head_right",
    command: "tilt your head to the right",
    posture: "head tilted right",
    utterance: "I tilt my head to the right!",
    matchRe: /\b(tilt[a-z\s]*right|lean[a-z\s]*right)\b/i,
  },
  {
    key: "smile_happy",
    command: "smile with a big happy grin",
    posture: "smiling happily",
    utterance: "I smile with a big happy grin!",
    matchRe: /\b(smile|smiling|grin|happy)\b/i,
  },
  {
    key: "look_surprised",
    command: "open your eyes wide in surprise",
    posture: "wide-eyed surprised",
    utterance: "I open my eyes wide in surprise!",
    matchRe: /\b(surprise|surprised|wide)\b/i,
  },
  {
    key: "close_eyes",
    command: "close your eyes calmly",
    posture: "eyes closed calmly",
    utterance: "I close my eyes calmly!",
    matchRe: /\b(close\s+(?:my\s+)?eyes|eyes\s+closed|blink)\b/i,
  },
];

export function inferBodyGestureFromUtterance(text) {
  const s = String(text || "").trim();
  if (!s) return null;
  if (/\b(stay\s+still|do\s+not\s+move|don't\s+move|hold\s+(?:my\s+)?pose|freeze|simon\s+did\s+not\s+say|simon\s+didn't\s+say)\b/i.test(s)) {
    return "hold_still";
  }
  for (const act of BODY_ACTIONS) {
    if (act.matchRe.test(s)) return act.key;
  }
  return null;
}

export const CONCISE_WORD_BUDGETS = {
  repeat_first_word: 1,
  repeat_last_word: 1,
  repeat_any_word: 1,
  preschool_animals: 3,
  preschool_colors: 3,
  preschool_foods: 3,
  preschool_things: 3,
  word_count: 4,
  synonyms_antonyms: 4,
  vocab_puzzle: 3,
  math_puzzle: 4,
  word_bag: 5,
  simon_says_body: 8,
  gt_coordination: 9,
  gt_anticoordination: 9,
  gt_stag_hunt: 9,
  gt_iterated_pd: 9,
  gt_ultimatum: 9,
  hair_trigger: 48,
};

export function unwrapCoopMode(rawKey) {
  const s = String(rawKey || "").trim();
  if (s.startsWith("coop_")) return { baseKey: s.slice(5), isCoop: true };
  return { baseKey: s, isCoop: false };
}

export function computeExtraWordPenalty(rawGameKey, spokenText) {
  const { baseKey: gameKey } = unwrapCoopMode(rawGameKey);
  if (!spokenText || gameKey === "sam_and_lily" || gameKey === "chat") return { penalty: 0, wordCount: 0, budget: 0 };
  const budget = CONCISE_WORD_BUDGETS[gameKey] ?? 10;
  const words = String(spokenText).trim().match(/[A-Za-z0-9']+/g) || [];
  if (words.length <= budget) return { penalty: 0, wordCount: words.length, budget };
  const extra = words.length - budget;
  const penalty = Math.min(30, extra <= 2 ? 2 * extra : 4 + 3 * (extra - 2));
  return { penalty, wordCount: words.length, budget };
}

export function computeConsolationBonus(rawGameKey, spokenText) {
  const { baseKey: gameKey } = unwrapCoopMode(rawGameKey);
  const words = String(spokenText || "").trim().match(/[A-Za-z0-9']+/g) || [];
  if (!words.length) return { bonus: 0, reasons: [] };
  const low = String(spokenText || "").toLowerCase();
  let rightCount = false;
  let rightKind = false;
  if (gameKey === "repeat_first_word" || gameKey === "repeat_last_word" || gameKey === "repeat_any_word") {
    rightCount = words.length === 1;
    rightKind = words.length === 1 && /^[a-z]{2,}$/i.test(words[0]);
  } else if (gameKey === "word_count" || gameKey === "math_puzzle") {
    rightCount = words.length >= 1 && words.length <= 5;
    rightKind = /\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/.test(low);
  } else if (gameKey === "simon_says_body") {
    rightCount = words.length >= 1 && words.length <= 7;
    rightKind = /\b(hand|hands|arm|arms|head|eyes|smile|nod|wave|bow|tilt|still)\b/.test(low);
  } else if (gameKey.startsWith("preschool_") || gameKey === "vocab_puzzle" || gameKey === "synonyms_antonyms") {
    rightCount = words.length === 1;
    rightKind = words.length <= 4 && words.every((w) => /^[a-z]+$/i.test(w));
  } else if (gameKey.startsWith("gt_")) {
    rightCount = words.length >= 1 && words.length <= 5;
    rightKind = /\b(choose|pick|commit|cooperate|trust|fair|split|door)\b/.test(low);
  }
  const reasons = [];
  let bonus = 0;
  if (rightCount) { bonus += 2; reasons.push("right word count +2"); }
  if (rightKind) { bonus += 2; reasons.push("right word kind +2"); }
  return { bonus, reasons };
}

export function skillEloPenaltyScale(elo) {
  const e = Number(elo || 800);
  if (e <= 1050) return 0.0;
  if (e >= 1300) return 1.0;
  return (e - 1050.0) / 250.0;
}

export function skillEloLabel(elo) {
  const e = Math.round(Number(elo || 800));
  const pct = Math.round(skillEloPenaltyScale(e) * 100);
  if (e <= 1050) return `🌱 Beginner (${e} Elo · 0% penalties)`;
  if (e >= 1300) return `🏆 Mastery (${e} Elo · 100% strict)`;
  return `📈 Sliding Scale (${e} Elo · ${pct}% penalties)`;
}

const PRESCHOOL_SETS = {
  preschool_animals: { title: "🐾 Preschool Animals Set", items: ["rabbit", "turtle", "robin", "puppy", "kitten", "squirrel", "dolphin", "owl"] },
  preschool_colors: { title: "🎨 Colors & Shapes Set", items: ["red", "blue", "green", "yellow", "purple", "orange", "circle", "triangle"] },
  preschool_foods: { title: "🍎 Foods & Fruits Set", items: ["apple", "banana", "berry", "peach", "cookie", "carrot", "bread", "honey"] },
  preschool_things: { title: "🌳 Everyday Sets", items: ["lantern", "blanket", "pillow", "umbrella", "basket", "teacup", "candle", "wagon"] },
};

const SYN_ANT_BANK = [
  { hw: "happy", syn: "glad", ant: "sad", gloss: "feeling joy and pleasure" },
  { hw: "fast", syn: "quick", ant: "slow", gloss: "moving at high speed" },
  { hw: "bright", syn: "shining", ant: "dim", gloss: "giving out lots of light" },
  { hw: "brave", syn: "bold", ant: "timid", gloss: "ready to face danger with courage" },
  { hw: "calm", syn: "peaceful", ant: "stormy", gloss: "quiet and free from worry" },
  { hw: "warm", syn: "cozy", ant: "cold", gloss: "gently heated and comfortable" },
  { hw: "tiny", syn: "small", ant: "huge", gloss: "very little in size" },
  { hw: "kind", syn: "gentle", ant: "cruel", gloss: "caring and friendly toward others" },
];

const BUILTIN_CORPORA = {
  corpus_blended: [
    '"Simon says raise your right hand!" said Sam.\n"I raise my right hand!" said Lily.\n"Wave your hand!" said Sam.\n"I stay still with my right hand raised because Simon did not say!" said Lily.',
    '"Look at the warm lantern glowing by the cottage window," said Sam.\n"It shines like a little golden star in the quiet garden!" said Lily.',
    '"If we both choose stag and trust each other, we share the big prize!" said Sam.\n"I choose stag so we cooperate together!" said Lily.',
  ],
  corpus_tinystories: [
    'Once upon a sunny morning, Lily carried her red ball out to the green meadow. A friendly robin hopped onto the wooden bench and chirped hello.',
    '"Can we share our basket of sweet apples?" asked Sam.\n"Yes, here is a crisp red apple for you and one for me!" said Lily.',
  ],
  corpus_plays: [
    '"Where did you leave the brass compass?" asked Sam.\n"Right beside the lighthouse bell before the fog rolled in," said Lily.',
  ],
  corpus_preschool: [
    '"Name two friendly animals that live in the forest," said Sam.\n"A brown rabbit and a wise owl live in the forest!" said Lily.',
  ],
  corpus_schoolhouse: [
    '"If you have three acorns and find four more acorns under the oak tree, how many acorns do you have?" asked Sam.\n"Three plus four equals seven acorns!" said Lily.',
  ],
  corpus_tom: [
    '"I am not feeling very well today and I am pretty tired." said James.\n"I am sorry you are feeling under the weather, James. Take it slow and get some rest—we do not have to rush anything." said Lily.',
    '"Sam put the silver key inside the basket and stepped outside out of sight. While he was gone, Noah moved the silver key into the drawer. Where does Sam think the silver key is?" asked James.\n"Sam still thinks the silver key is in the basket, because he was outside and never saw Noah move it into the drawer." said Lily.',
    '"Arthur tasted Clara\'s lemonade, winced privately because it was too sour, and smiled saying, \'Thank you for making this, Clara!\' Why did he say thanks?" asked James.\n"Arthur privately found it sour, and he thanked Clara kindly to spare her feelings." said Lily.',
  ],
  corpus_lexicon: [
    '"A zephbell is a copper lighthouse chime that rings in the sea breeze," said Sam.\n"A zephbell is a copper lighthouse chime!" said Lily.',
  ],
  corpus_instruct: [
    '"Tell me your favorite game to play with friends," said Sam.\n"I love playing Simon Says and hide and seek in the sunny yard!" said Lily.',
  ],
  corpus_simplewiki: [
    'Rainbows appear when sunlight shines through falling raindrops, bending white light into red, orange, yellow, green, blue, and violet arcs.',
  ],
  corpus_chess: [
    '"Whisper Chess clue: move your knight toward the center!" said Sam.\n"I play knight g1f3 to control the center squares!" said Lily.',
  ],
  corpus_sel_code: [
    'ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)',
  ],
};

const ZORK_WORLD = {
  "West of House": {
    desc: "You are standing in an open field west of a white house, with a boarded front door. There is a small mailbox here.",
    moves: {
      "open mailbox": { room: "West of House", item: "leaflet", delta: 2, out: "Opening the small mailbox reveals a leaflet." },
      "north": { room: "North of House", delta: 3, out: "North of House — You are facing the north side of a white house." },
      "south": { room: "South of House", delta: 3, out: "South of House — You are facing the south side of a white house." },
    },
  },
  "North of House": {
    desc: "You are facing the north side of a white house. A narrow path leads east behind the house.",
    moves: {
      "east": { room: "Behind House", delta: 4, out: "Behind House — In one corner of the house there is a small window which is slightly ajar." },
      "west": { room: "West of House", delta: 0, out: "West of House." },
    },
  },
  "South of House": {
    desc: "You are facing the south side of a white house. A path winds east behind the house.",
    moves: {
      "east": { room: "Behind House", delta: 4, out: "Behind House — There is a small window here which is slightly ajar." },
      "west": { room: "West of House", delta: 0, out: "West of House." },
    },
  },
  "Behind House": {
    desc: "You are behind the white house. In one corner is a small window which is slightly ajar (or open).",
    moves: {
      "open window": { room: "Behind House", flag: "windowOpen", delta: 3, out: "With great effort, you open the window far enough to allow entry." },
      "enter window": { room: "Kitchen", delta: 10, out: "Kitchen (+10 pts) — You are in the kitchen of the white house. A table holds a brown sack and a glass bottle, and a chimney leads up to the attic." },
      "west": { room: "North of House", delta: 0, out: "North of House." },
    },
  },
  "Kitchen": {
    desc: "You are in the kitchen of the white house. On the table is an elongated brown sack and a bottle of water. Passageways lead west and up.",
    moves: {
      "west": { room: "Living Room", delta: 5, out: "Living Room (+5 pts) — Above the trophy case hangs an elvish sword of great antiquity and a brass lantern!" },
      "take sack": { room: "Kitchen", item: "brown sack", delta: 3, out: "Taken: brown sack (smelling of hot peppers)." },
    },
  },
  "Living Room": {
    desc: "You are in the living room. There is a trophy case, a brass lantern, and an elvish sword here.",
    moves: {
      "take lantern": { room: "Living Room", item: "brass lantern", delta: 5, out: "Taken: brass lantern!" },
      "east": { room: "Kitchen", delta: 0, out: "Kitchen." },
    },
  },
};

/**
 * Every UI label that names who commands a Hair Trigger side, for one combination of commanders.
 * west: "twin" (same weights as Lily) | "nontwin_llm" | "human"; east: "lily" | "human".
 * "YOU" is used only when exactly one side is human; in hot seat (both human) both sides say "HUMAN".
 */
export function hairTriggerSideLabels(west = "twin", east = "lily") {
  const w = west === "human" || west === "nontwin_llm" ? west : "twin";
  const e = east === "human" ? "human" : "lily";
  const hotSeat = w === "human" && e === "human";
  const human = (sideWord, sideCap) => hotSeat
    ? { name: `Human (${sideWord})`, tag: "HUMAN", short: "HUMAN", ticker: `${sideCap} (HUMAN)`, bubble: `👤 ${sideCap} · HUMAN`, soliloquy: `${sideWord} (Human) Plan`, option: "Human" }
    : { name: "You (Human)", tag: "YOU (HUMAN)", short: "YOU", ticker: `${sideCap} (HUMAN)`, bubble: `👤 ${sideCap} · YOU (HUMAN)`, soliloquy: `${sideWord} (Human) Plan`, option: "You" };
  const westL = w === "human"
    ? { ...human("West", "WEST"), commander: w, isHuman: true }
    : (w === "nontwin_llm"
      ? { commander: w, isHuman: false, name: "West (Non-Twin)", tag: "NON-TWIN", short: "NON-TWIN", ticker: "WEST (NON-TWIN)", bubble: "🤖 WEST · NON-TWIN", soliloquy: "West (Non-Twin) Soliloquy", option: "Non-Twin LLM" }
      : { commander: w, isHuman: false, name: "West", tag: "WEST", short: "WEST", ticker: "WEST", bubble: "⌖ WEST", soliloquy: "West Thought Soliloquy", option: "West" });
  const eastL = e === "human"
    ? { ...human("East", "EAST"), commander: e, isHuman: true }
    : { commander: e, isHuman: false, name: "East", tag: "EAST", short: "EAST", ticker: "EAST", bubble: "⌖ EAST", soliloquy: "East Thought Soliloquy", option: "East" };
  const humans = [w === "human" ? "west" : null, e === "human" ? "east" : null].filter(Boolean);
  const fmtSide = (opt, sideWord) => opt === sideWord ? sideWord : `${opt} (${sideWord})`;
  return { west: westL, east: eastL, hotSeat, humanSides: humans, matchup: `${fmtSide(westL.option, "West")} vs ${fmtSide(eastL.option, "East")}` };
}

export class BrowserGameCoordinator {
  constructor(engine, { nonTwinEngine = null, onBodyEvent, onSpeakEvent, onThoughtEvent, onGameEvent, onMechEvent } = {}) {
    this.engine = engine;
    this.nonTwinEngine = nonTwinEngine;
    this.onBodyEvent = onBodyEvent;
    this.onSpeakEvent = onSpeakEvent;
    this.onThoughtEvent = onThoughtEvent;
    this.onGameEvent = onGameEvent;
    this.onMechEvent = onMechEvent;

    this.systemPrompt = "";
    this.refereeMuted = false;
    this.autoFlushKvOnSleep = true;
    this.activeMode = "hair_trigger";
    this.coopPartner = "nontwin_llm"; // "human" | "nontwin_llm" (West, in coop_* modes)
    this.eastCommander = "lily"; // "lily" (the model) | "human" (Hair Trigger only)
    this.realtimeEnabled = false;
    this.realtimeOrderCooldownMs = HT_REALTIME.orderCooldownMs;
    this.realtimeEconomyTickMs = HT_REALTIME.economyTickMs;
    this._rtTimer = null;
    this._rtEconTimer = null;
    this._rtAiInFlight = false;
    this._rtSideReadyAt = { west: 0, east: 0 };
    this._rtActiveHumanSide = "west";
    if (typeof window !== "undefined" && window.localStorage) {
      try {
        this.realtimeEnabled = window.localStorage.getItem("ht_realtime_rts") === "1";
      } catch {}
    }
    this._arenaStepInFlight = false;
    this._zorkStepInFlight = false;
    this.modeStats = {};
    this.bodyPostureKey = "hands_down";
    this.bodyPostureDesc = "hands resting down";

    this.chatMessages = [];
    this.chatKvStartIdx = 0;
    this.arenaHistoryByMode = {};
    if (typeof window !== "undefined" && window.localStorage) {
      try {
        const savedChat = JSON.parse(window.localStorage.getItem("kindera_persistent_chat_v1") || "null");
        if (Array.isArray(savedChat) && savedChat.length > 0) {
          this.chatMessages = savedChat.slice(-400).map((m) => ({
            role: m.role === "user" ? "user" : (m.role === "system" ? "system" : "assistant"),
            content: String(m.content || ""),
            thought: String(m.thought || ""),
            delta: Number(m.delta || 0),
          }));
        }
      } catch {}
    }
    this.skillElos = {};
    this.stats = {
      episodes_zipped: 0,
      wins: 0,
      losses: 0,
      net_points: 0,
      score_points: 0,
      penalties: 0,
      last_batch_games_per_sec: 0,
      skill_elo: 800,
      skill_tier: skillEloLabel(800),
    };

    this.currentMatch = null;
    this.autoTimer = null;
    this.zorkState = this._freshZorkState();
    this.corpusState = this._freshCorpusState("corpus_blended");
    this.trainAll = { running: false, stopRequested: false, stage: "", completedStages: 0, totalStages: 0, gamesZipped: 0 };
  }

  _eloOf(gameKey) {
    if (!this.skillElos[gameKey]) this.skillElos[gameKey] = 800;
    return this.skillElos[gameKey];
  }

  _updateElo(gameKey, won, partial = false) {
    const cur = this._eloOf(gameKey);
    const delta = won ? 18 : (partial ? 6 : -10);
    this.skillElos[gameKey] = Math.max(700, Math.min(1500, cur + delta));
    return this.skillElos[gameKey];
  }

  _emitGestureBody(gestureKey, affect = { curiosity: 0.65, joy: 0.45 }, dominant = "curiosity") {
    const act = BODY_ACTIONS.find((a) => a.key === gestureKey);
    if (act) {
      this.bodyPostureKey = act.key;
      this.bodyPostureDesc = act.posture;
    }
    let head = { tilt: "level", degrees: 3 };
    if (gestureKey === "bow_head") head = { tilt: "bowed", degrees: 10 };
    else if (gestureKey === "tilt_head_left") head = { tilt: "tilted", degrees: -9 };
    else if (gestureKey === "tilt_head_right") head = { tilt: "tilted", degrees: 9 };
    else if (gestureKey === "nod_yes") head = { tilt: "lifted", degrees: 6 };

    const effAffect = { ...affect };
    if (gestureKey === "smile_happy") { effAffect.joy = 0.95; dominant = "joy"; }
    else if (gestureKey === "look_surprised") { effAffect.surprise = 0.92; dominant = "surprise"; }
    else if (gestureKey === "close_eyes") { effAffect.calm = 0.95; dominant = "calm"; }

    this.onBodyEvent?.({
      v: 1,
      t: new Date().toISOString(),
      idle: false,
      sleeping: false,
      dominant,
      gaze: gestureKey === "close_eyes" ? "inward" : "you",
      affect: effAffect,
      head,
      breath: { rate: "steady", periodMs: 3700 },
      gesture: gestureKey,
      posture: this.bodyPostureDesc,
    });
  }

  getState() {
    if (this.activeMode === "chat") return this.getChatState();
    if (this.activeMode === "zork") return this.zorkState;
    if (this.activeMode.startsWith("corpus_")) return this.corpusState;
    if (!this.currentMatch || this.currentMatch.gameKey !== this.activeMode) {
      this.startArenaMatch(this.activeMode, false);
    }
    return this._arenaSnapshot();
  }

  // =========================================================================
  // Direct Face-to-Face Chat (with embodied Simon Says & motor gesture reflex!)
  // =========================================================================

  _persistChatToStorage() {
    if (typeof window === "undefined" || !window.localStorage) return;
    try {
      const cleanList = this.chatMessages.filter((m) => !m.streaming).slice(-400);
      window.localStorage.setItem("kindera_persistent_chat_v1", JSON.stringify(cleanList));
    } catch {}
  }

  getChatState(thinking = false) {
    const turns = this.chatMessages.map((m) => ({
      speaker: m.role === "user" ? "user" : (m.role === "system" ? "system" : "lily"),
      name: m.role === "user" ? "You" : (m.role === "system" ? "System" : "Lily"),
      text: m.content,
      thought: m.thought || "",
      streaming: Boolean(m.streaming),
      delta: m.delta || 0,
    }));
    const activeWindowMsgs = this.chatMessages.slice(this.chatKvStartIdx);
    const charCount = activeWindowMsgs.reduce((acc, m) => acc + String(m.content || "").length, 0);
    const ckptTag = this.engine.isBootstrap
      ? "Scratch Bootstrap (drop .npz above to load real checkpoint)"
      : `✓ ${this.engine.checkpointName} (${this.engine.spec.NL}L × ${this.engine.spec.DM}d)`;
    const modelLabel = `${this.engine.personaTitle()} · ${(this.engine.paramCount / 1e6).toFixed(2)}M params · ${ckptTag} (${this.engine.backendLabel})`;
    return {
      gameKind: "chat",
      gameKey: "chat",
      active: true,
      autoPlay: false,
      thinking: Boolean(thinking),
      moves: turns.length,
      score: Math.round(this.stats.net_points),
      feedbackScore: Number((this.chatFeedbackScore || 0).toFixed(1)),
      modelLabel,
      charCount,
      maxChars: this.engine.calibratedContextL * 4,
      systemPrompt: this.systemPrompt,
      board: {
        mode: `💬 Direct Chat · ${this.engine.personaTitle()} (${this.engine.backendLabel})`,
        roles: `You <-> Lily · Posture: ${this.bodyPostureDesc}`,
        row1_label: "🧠 Active Brain:",
        row1_val: `${this.engine.personaTitle()} · ${(this.engine.paramCount / 1e6).toFixed(2)}M params · L=${this.engine.calibratedContextL}/${this.engine.spec.L}`,
        row2_label: "🫡 Body Posture:",
        row2_val: `${this.bodyPostureDesc} (try: "Simon says raise your right hand!")`,
        row3_label: "⚡ Compute Backend:",
        row3_val: this.engine.backendLabel,
      },
      turns,
      transcript: turns,
      stats: { ...this.stats },
    };
  }

  async sendChat(userText) {
    const clean = String(userText || "").trim();
    if (!clean) return this.getChatState(false);
    this.chatMessages.push({ role: "user", content: clean, delta: 0 });
    this._persistChatToStorage();

    const maxPromptChars = Math.max(900, (this.engine.calibratedContextL || 512) * 3);
    while (
      this.chatMessages.length - this.chatKvStartIdx > 4 &&
      this.chatMessages.slice(this.chatKvStartIdx).reduce((acc, m) => acc + String(m.content || "").length, 0) > maxPromptChars
    ) {
      this.chatKvStartIdx += 1;
    }

    const sysTrim = String(this.systemPrompt || "").trim();
    const activePromptMsgs = this.chatMessages
      .slice(this.chatKvStartIdx)
      .filter((m) => m.role === "user" || m.role === "assistant")
      .slice(-12);
    const msgs = [
      ...(sysTrim ? [{ role: "system", content: sysTrim }] : []),
      ...activePromptMsgs,
    ];

    this.onGameEvent?.(this.getChatState(true));
    await new Promise((r) => setTimeout(r, 0));
    const streamTurn = { role: "assistant", content: "", thought: "", streaming: true, delta: 0 };
    let streamTurnAttached = false;

    let lastStreamEmitMs = 0;
    let spokenCharOffset = 0;
    const flushSentenceSpeech = (partialReply, isFinal = false) => {
      const text = String(partialReply || "");
      if (text.length <= spokenCharOffset) return;
      const tail = text.slice(spokenCharOffset);
      if (isFinal) {
        const cleanTail = tail.trim();
        if (cleanTail) this.onSpeakEvent?.({ text: cleanTail, speaker: "lily" });
        spokenCharOffset = text.length;
        return;
      }
      const m = /^([\s\S]{10,}?[.!?]["')\]]*)\s+\S/.exec(tail);
      if (m && m[1]) {
        const sent = m[1].trim();
        if (sent) {
          this.onSpeakEvent?.({ text: sent, speaker: "lily" });
          spokenCharOffset += m[1].length;
        }
      }
    };

    const handleStream = ({ phase, thought: partThought, reply: partReply }) => {
      if (!streamTurnAttached) {
        streamTurnAttached = true;
        this.chatMessages.push(streamTurn);
      }
      if (typeof partThought === "string") streamTurn.thought = partThought;
      if (typeof partReply === "string") streamTurn.content = partReply;
      if (phase === "thought" && streamTurn.thought) {
        this.onThoughtEvent?.({ active: true, text: streamTurn.thought, durationMs: 5200 });
      }
      if (phase === "reply" && streamTurn.content) {
        flushSentenceSpeech(streamTurn.content, false);
      }
      const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
      if (nowMs - lastStreamEmitMs >= 28) {
        lastStreamEmitMs = nowMs;
        this.onGameEvent?.(this.getChatState(true));
      }
    };

    const { thought, reply } = typeof this.engine.generateThoughtAndReply === "function"
      ? await this.engine.generateThoughtAndReply(msgs, {
          maxThoughtTokens: 20,
          maxNewTokens: 42,
          temperature: 0.42,
          onStream: handleStream,
        })
      : {
          thought: "",
          reply: await this.engine.generateReply(msgs, {
            maxNewTokens: 44,
            temperature: 0.42,
            onToken: (_p, partial) => handleStream({ phase: "reply", thought: "", reply: partial }),
          }),
        };
    if (!streamTurnAttached) {
      streamTurnAttached = true;
      this.chatMessages.push(streamTurn);
    }
    streamTurn.thought = thought;
    streamTurn.content = reply;
    delete streamTurn.streaming;
    this._persistChatToStorage();
    if (thought) {
      this.onThoughtEvent?.({ active: true, text: thought, durationMs: 4800 });
    }

    // Multi-layer premotor pathway (`L_early + L_mid + L_late -> motor0.Wm`): couple turn activations directly to 3D VRM skeleton!
    const inhibitCue = /\b(did\s+not\s+say|don'?t\s+move|do\s+not\s+move|stay\s+still|hold\s+still|freeze)\b/i.test(clean);
    const userDirectGest = inhibitCue ? "hold_still" : inferBodyGestureFromUtterance(clean);
    const lilyGest = inferBodyGestureFromUtterance(reply);
    if (userDirectGest && typeof this.engine.trainMotorHead === "function") {
      this.engine.trainMotorHead(userDirectGest, 2.6, clean);
    }
    const motorPred = typeof this.engine.predictMotorGesture === "function"
      ? this.engine.predictMotorGesture(userDirectGest ? clean : `${clean}\n${reply}`)
      : null;
    const chosenGest = inhibitCue
      ? "hold_still"
      : (userDirectGest && userDirectGest !== "hold_still"
        ? userDirectGest
        : (lilyGest && lilyGest !== "hold_still"
          ? lilyGest
          : (motorPred && motorPred.prob >= 0.16 && motorPred.gesture !== "hold_still" ? motorPred.gesture : null)));
    if (chosenGest && chosenGest !== "hold_still") {
      this._emitGestureBody(chosenGest, { joy: 0.65, curiosity: 0.55 }, "joy");
    } else {
      this.onBodyEvent?.({
        v: 1,
        t: new Date().toISOString(),
        idle: false,
        sleeping: false,
        dominant: "curiosity",
        gaze: "you",
        affect: { curiosity: 0.65, affection: 0.42 },
        head: { tilt: "level", degrees: 3 },
        breath: { periodMs: 3600 },
        posture: this.bodyPostureDesc,
      });
    }

    flushSentenceSpeech(reply, true);
    const st = this.getChatState(false);
    this.onGameEvent?.(st);
    this.onMechEvent?.(this.engine.getMechInterp());
    return st;
  }

  applyChatFeedback(reward) {
    const r = Number(reward || 2.0);
    this.chatFeedbackScore = Number(((this.chatFeedbackScore || 0) + r).toFixed(1));
    const lastAsst = [...this.chatMessages].reverse().find((m) => m.role === "assistant");
    if (lastAsst) lastAsst.delta = Number(((lastAsst.delta || 0) + r).toFixed(1));
    this.stats.net_points = Number((this.stats.net_points + r).toFixed(1));
    this.stats.score_points = this.stats.net_points;
    const mech = this.engine.applyRewardWeightUpdate({
      reward: r,
      actionText: lastAsst?.content || "Hello!",
      factor: r >= 0 ? 1.22 : 0.78,
    });
    const st = this.getChatState(false);
    this.onGameEvent?.(st);
    this.onMechEvent?.(mech);
    return st;
  }

  flushWorkingContextPreserveHistory(reason = "kv_flush") {
    const flushedCount = this.chatMessages.slice(this.chatKvStartIdx).filter((m) => m.role === "user" || m.role === "assistant").length;
    if (flushedCount > 0) {
      this.chatMessages.push({
        role: "system",
        content: reason === "auto_sleep"
          ? "🌙 Sleep consolidated working context into weights (full chat history preserved above)."
          : "🧹 Working KV prompt window refreshed (full chat history preserved above).",
        delta: 0,
      });
    }
    this.chatKvStartIdx = this.chatMessages.length;
    this._persistChatToStorage();
    const st = this.getChatState(false);
    this.onGameEvent?.(st);
    return st;
  }

  clearChat() {
    this.chatMessages = [];
    this.chatKvStartIdx = 0;
    this.chatFeedbackScore = 0;
    this._persistChatToStorage();
    const st = this.getChatState(false);
    this.onGameEvent?.(st);
    return st;
  }

  exportWorkingContext() {
    const lines = [];
    for (const m of this.chatMessages.slice(-16)) {
      if (m.role === "user") lines.push(`"${m.content.replace(/"/g, "'")}" said Sam.`);
      else lines.push(`"${m.content.replace(/"/g, "'")}" said Lily.`);
    }
    if (this.currentMatch?.transcript) {
      for (const t of this.currentMatch.transcript.slice(-16)) {
        if (t.speaker === "sam" || t.speaker === "twin") lines.push(`"${t.text.replace(/"/g, "'")}" said Sam.`);
        else if (t.speaker === "lily") lines.push(`"${t.text.replace(/"/g, "'")}" said Lily.`);
      }
    }
    return lines.join("\n");
  }

  // =========================================================================
  // 33 Arena Games (including Embodied `🫡 Simon Says Body`!)
  // =========================================================================

  setCoopPartner(partner, emit = true) {
    const p = String(partner || "").trim().toLowerCase();
    if ((p === "human" || p === "nontwin_llm") && p !== this.coopPartner) {
      // Restart the open round only when the partner really changes (every /game/action carries `partner`).
      this.coopPartner = p;
      this._htSyncCommanders();
      if (this.currentMatch && unwrapCoopMode(this.currentMatch.gameKey).isCoop && !this.currentMatch.done) {
        this.startArenaMatch(this.currentMatch.gameKey, false);
        return this._arenaSnapshot();
      }
    }
    const st = this.getState();
    if (emit) this.onGameEvent?.(st);
    return st;
  }

  /**
   * Who commands East in Hair Trigger: "lily" (the model) or "human". Takes effect at the next East turn; the
   * waiting state is derived from it (see `_htAwaitingHumanSide`), so no round restart is needed.
   */
  setEastCommander(commander, emit = true) {
    const c = String(commander || "").trim().toLowerCase();
    if ((c === "human" || c === "lily") && c !== this.eastCommander) {
      this.eastCommander = c;
      this._htSyncCommanders();
      const m = this.currentMatch;
      const { baseKey, isCoop } = unwrapCoopMode(m?.gameKey || "");
      if (m && baseKey === "hair_trigger" && m.scenario) {
        this._htRelabelScenario(m.scenario, isCoop);
        const L = hairTriggerSideLabels(this._htWestCommander(m.gameKey), c);
        m.transcript.push({ speaker: "narrator", name: "Referee", text: `East is now commanded by ${L.east.name === "Lily" ? "Lily (the model)" : L.east.name}, from East's next order.`, delta: 0 });
      }
    }
    const st = this.getState();
    if (emit) this.onGameEvent?.(st);
    return st;
  }

  /** Title and human West name of a Hair Trigger scenario for the current commanders. */
  _htRelabelScenario(sc, isCoop) {
    const L = hairTriggerSideLabels(isCoop ? this.coopPartner : "twin", this.eastCommander);
    // With a human side the match is not "LLM-vs-LLM": the title names who commands each side.
    sc.title = L.humanSides.length
      ? `👤 ${L.matchup} · 🚀 Hair Trigger (2.8km Combined-Arms RTS & 3D SEL Ballistics)`
      : (sc.htBaseTitle || sc.title);
    if (L.west.isHuman) sc.partnerName = L.west.name;
  }

  /** West commander for a game key: "twin" (non-coop: same weights as Lily), "nontwin_llm" or "human". */
  _htWestCommander(gameKey = this.currentMatch?.gameKey || this.activeMode) {
    return unwrapCoopMode(gameKey).isCoop ? this.coopPartner : "twin";
  }

  /** True when `side` of the current Hair Trigger game is played by a person (never in headless/turbo runs). */
  _htSideIsHuman(side, gameKey = this.currentMatch?.gameKey || this.activeMode) {
    const { baseKey } = unwrapCoopMode(gameKey);
    if (baseKey !== "hair_trigger") return false;
    return side === "west" ? this._htWestCommander(gameKey) === "human" : this.eastCommander === "human";
  }

  /**
   * The side whose order is due next in the current Hair Trigger match (null if the game is over). Between rounds
   * this is the first mover of the next round.
   */
  _htPendingSide() {
    const m = this.currentMatch;
    const w = m?.scenario?.meta?.ht;
    if (!m || !w) return null;
    const order = w.first_side === "east" ? ["east", "west"] : ["west", "east"];
    if (w.done) return null;
    if (m.done) return order[0];
    return order[m.turn] || null;
  }

  /** "west" | "east" when the order due next belongs to a human side, else null. */
  _htAwaitingHumanSide() {
    if (this.realtimeEnabled) {
      const m = this.currentMatch;
      const w = m?.scenario?.meta?.ht;
      if (!m || !w || w.done) return null;
      const hw = this._htSideIsHuman("west", m.gameKey);
      const he = this._htSideIsHuman("east", m.gameKey);
      if (hw && he) return this._rtActiveHumanSide === "east" ? "east" : "west";
      if (hw) return "west";
      if (he) return "east";
      return null;
    }
    const side = this._htPendingSide();
    return side && this._htSideIsHuman(side) ? side : null;
  }

  /**
   * Commander avatars (HT_CMDR) follow who commands each side: a human side gets one (avatar + recon drone at its
   * base), a model side has none. Only for the open Hair Trigger world; returns it (or null).
   */
  _htSyncCommanders(w = this.currentMatch?.scenario?.meta?.ht || null, gameKey = this.currentMatch?.gameKey || this.activeMode) {
    if (!w || unwrapCoopMode(gameKey).baseKey !== "hair_trigger") return null;
    for (const side of ["west", "east"]) {
      if (this._htSideIsHuman(side, gameKey)) hairTriggerEnableCommander(w, side);
      else hairTriggerDisableCommander(w, side);
    }
    return w;
  }

  /** The one human side (the view embodies its commander), or null (no human, or hot seat). */
  _htHumanSide(gameKey = this.currentMatch?.gameKey || this.activeMode) {
    const h = ["west", "east"].filter((s) => this._htSideIsHuman(s, gameKey));
    return h.length === 1 ? h[0] : null;
  }

  /**
   * Live commander input from the view (rules-resolved): `walk` = { dx, dz, dt } moves the avatar, `recon` = { x, z, dt }
   * flies the recon drone toward a point (it can be shot down, see HT_DRONE). Returns the live commander state.
   */
  htCommanderInput(side, { walk = null, recon = null } = {}) {
    const m = this.currentMatch;
    const w = m?.scenario?.meta?.ht;
    if (!w || (side !== "west" && side !== "east") || !w[`${side}_cmdr`]) return { ok: false, reason: "no commander for that side" };
    const wasDone = Boolean(w.done);
    const out = { ok: true };
    if (walk) {
      out.walk = hairTriggerWalkCommander(
        w,
        side,
        Number(walk.dx) || 0,
        Number(walk.dz) || 0,
        Number(walk.dt) || 0,
        {
          allowSwim: Boolean(walk.swim),
          currentVx: Number(walk.cvx) || 0,
          currentVz: Number(walk.cvz) || 0,
        },
      );
    }
    if (recon) {
      out.recon = hairTriggerFlyRecon(w, side, Number(recon.x) || 0, Number(recon.z) || 0, Number(recon.dt) || 0);
      if (out.recon.lost && out.recon.alive === false) {
        const L = out.recon.lost;
        m.transcript.push({ speaker: "narrator", name: "Referee", text: `🛩️ ${side === "west" ? "West" : "East"} recon drone shot down (${L.cause}) at (${Math.round(L.x)}, ${Math.round(L.z)}); a replacement launches at round ${out.recon.relaunch_round}.`, delta: 0 });
        this.onGameEvent?.(this._arenaSnapshot());
      }
    }
    if (!wasDone && w.done) {
      // Killed while walking (walked into a defended enemy base): the match ends here.
      const d = (w.decapitations || [])[w.decapitations.length - 1];
      m.transcript.push({ speaker: "narrator", name: "Referee", text: `💀 ${d.side === "west" ? "West" : "East"} commander killed (${d.cause}) at (${Math.round(d.x)}, ${Math.round(d.z)}): DECAPITATED, ${d.side === "west" ? "West" : "East"} loses.`, delta: 0 });
      m.done = true;
      m.turn = 2;
      m.scenario.boardExtra = { ...w, current_turn: w.round, max_turns: HT_MAX_ROUNDS };
      this.onGameEvent?.(this._arenaSnapshot());
    }
    return { ...out, ...this._htCommanderBoard(w), done: Boolean(w.done), winner: w.winner ?? null, end_reason: w.end_reason ?? null };
  }

  /** Live commander fields for the view: avatars, recon drones and the human side (rules state). */
  _htCommanderBoard(w) {
    return {
      west_cmdr: w.west_cmdr ? { ...w.west_cmdr } : null,
      east_cmdr: w.east_cmdr ? { ...w.east_cmdr } : null,
      west_recon: w.west_recon ? { ...w.west_recon } : null,
      east_recon: w.east_recon ? { ...w.east_recon } : null,
      decapitations: w.decapitations || [],
      end_reason: w.end_reason ?? null,
      recon_losses: w.recon_losses || [],
      ht_human_side: this._htHumanSide(),
      ht_cmdr_walk_left: Object.fromEntries(["west", "east"].map((s) => [s, w[`${s}_cmdr`] ? Math.max(0, HT_CMDR.walkPerRound - (w[`${s}_cmdr`].walked ?? 0)) : null])),
    };
  }

  _htMarkHumanPlayed(w, side) {
    if (!w) return;
    w.human_sides = { west: false, east: false, ...(w.human_sides || {}), [side]: true };
  }

  _rtNow() {
    return typeof performance !== "undefined" ? performance.now() : Date.now();
  }

  _htRealtimeBoard(w) {
    const now = this._rtNow();
    return {
      realtime_enabled: Boolean(this.realtimeEnabled),
      realtime_cooldown_ms: this.realtimeOrderCooldownMs,
      realtime_econ_ms: this.realtimeEconomyTickMs,
      realtime_west_cd_ms: Math.max(0, Math.round((this._rtSideReadyAt?.west || 0) - now)),
      realtime_east_cd_ms: Math.max(0, Math.round((this._rtSideReadyAt?.east || 0) - now)),
      realtime_active_human_side: this._rtActiveHumanSide || "west",
    };
  }

  setRealtimeMode(enabled, opts = {}) {
    const want = Boolean(enabled);
    if (Number.isFinite(opts.cooldownMs) && opts.cooldownMs > 0) this.realtimeOrderCooldownMs = Number(opts.cooldownMs);
    if (Number.isFinite(opts.economyTickMs) && opts.economyTickMs > 0) this.realtimeEconomyTickMs = Number(opts.economyTickMs);
    if (opts.activeHumanSide === "west" || opts.activeHumanSide === "east") this._rtActiveHumanSide = opts.activeHumanSide;
    const changed = want !== this.realtimeEnabled;
    this.realtimeEnabled = want;
    if (typeof window !== "undefined" && window.localStorage) {
      try { window.localStorage.setItem("ht_realtime_rts", want ? "1" : "0"); } catch {}
    }
    const m = this.currentMatch;
    const w = m?.scenario?.meta?.ht;
    if (w) {
      w.realtime = want;
      w._rt_cooldown_ms = this.realtimeOrderCooldownMs;
      if (changed && m?.transcript) {
        m.transcript.push({
          speaker: "narrator",
          name: "Referee",
          text: want
            ? `⚡ REAL-TIME RTS MODE ENGAGED: turn lockstep lifted! Both sides can act continuously (${(this.realtimeOrderCooldownMs / 1000).toFixed(1)}s order cooldown · ${(this.realtimeEconomyTickMs / 1000).toFixed(0)}s economy pulse · unlimited walk range).`
            : "♟️ Turn-Based Lockstep restored.",
          delta: 0,
        });
      }
    }
    if (want) this._ensureRealtimeLoop();
    else this._stopRealtimeLoop();
    const st = this.getState();
    if (opts.emit !== false) this.onGameEvent?.(st);
    return st;
  }

  _stopRealtimeLoop() {
    if (this._rtTimer) { clearTimeout(this._rtTimer); clearInterval(this._rtTimer); this._rtTimer = null; }
    if (this._rtEconTimer) { clearTimeout(this._rtEconTimer); clearInterval(this._rtEconTimer); this._rtEconTimer = null; }
  }

  _ensureRealtimeLoop() {
    this._stopRealtimeLoop();
    if (!this.realtimeEnabled) return;
    if (typeof setInterval === "undefined") return;
    this._rtEconTimer = setInterval(() => {
      if (!this.realtimeEnabled) { this._stopRealtimeLoop(); return; }
      const m = this.currentMatch;
      const w = m?.scenario?.meta?.ht;
      if (!m || !w || unwrapCoopMode(m.gameKey).baseKey !== "hair_trigger") return;
      if (w.done) return;
      this.tickRealtimeEconomy();
    }, this.realtimeEconomyTickMs);
    const scheduleAi = (delay = HT_REALTIME.loopPollMs) => {
      if (!this.realtimeEnabled) return;
      this._rtTimer = setTimeout(() => {
        if (!this.realtimeEnabled) return;
        // Fire-and-forget so a slow 30s model on one side NEVER blocks a fast WebGPU model on the opposing side!
        void this._stepRealtimeAiTick().catch((err) => {
          console.warn("[realtime-rts] AI tick error:", err);
        });
        if (this.realtimeEnabled) scheduleAi(HT_REALTIME.loopPollMs);
      }, delay);
    };
    scheduleAi(220);
  }

  tickRealtimeEconomy() {
    const m = this.currentMatch;
    const sc = m?.scenario;
    const w = sc?.meta?.ht;
    if (!m || !sc || !w || w.done) return this._arenaSnapshot();
    w.realtime = Boolean(this.realtimeEnabled);
    w._rt_cooldown_ms = this.realtimeOrderCooldownMs;
    advanceHairTriggerRoundEconomy(w);
    this._htSyncCommanders(w, m.gameKey);
    advanceHairTriggerCommanders(w);
    sc.boardExtra = { ...w, current_turn: w.round, max_turns: HT_MAX_ROUNDS };
    if (w.done) {
      m.done = true;
      m.turn = 2;
    }
    const snap = this._arenaSnapshot();
    this.onGameEvent?.(snap);
    if (w.done) void this._maybeSleepAndLearn(w);
    return snap;
  }

  async stepRealtimeOrder(side, rawText, { fromHuman = false, nowMs = null } = {}) {
    if (!this.currentMatch || unwrapCoopMode(this.currentMatch.gameKey).baseKey !== "hair_trigger") {
      this.startArenaMatch(this.activeMode, false);
    }
    const m = this.currentMatch;
    const sc = m.scenario;
    const w = sc.meta?.ht;
    if (!w) return this._arenaSnapshot();
    if (w.done) {
      if (fromHuman) {
        this.startArenaMatch(m.gameKey, false);
        return await this.stepRealtimeOrder(side, rawText, { fromHuman, nowMs });
      }
      return this._arenaSnapshot();
    }
    const clean = String(rawText || "").trim();
    if (!clean) return this._arenaSnapshot();
    const s = side === "west" ? "west" : "east";
    const now = Number.isFinite(nowMs) ? Number(nowMs) : this._rtNow();
    const readyAt = this._rtSideReadyAt?.[s] || 0;
    if (now < readyAt) {
      const waitSec = ((readyAt - now) / 1000).toFixed(1);
      if (fromHuman && m.transcript) {
        m.transcript.push({
          speaker: "narrator",
          name: "Referee",
          text: `⏳ ${s === "west" ? "West" : "East"} command link cooling down (${waitSec}s remaining).`,
          delta: 0,
        });
      }
      const snapCd = this._arenaSnapshot();
      this.onGameEvent?.(snapCd);
      return { ...snapCd, cooldownBlocked: true, cooldownRemainingMs: Math.max(0, Math.round(readyAt - now)) };
    }

    this._rtSideReadyAt[s] = now + this.realtimeOrderCooldownMs;
    w.realtime = true;
    w._rt_now_ms = now;
    w._rt_cooldown_ms = this.realtimeOrderCooldownMs;

    const hpEdgeBefore = (w.lily_hp ?? 0) - (w.twin_hp ?? 0);
    w._next_commander_source = fromHuman ? "human" : (w._next_commander_source || "llm");
    let out = executeHairTriggerSideActionMaybeAsync(w, s, clean);
    if (out && typeof out.then === "function") out = await out;
    w._next_commander_source = null;
    if (fromHuman) this._htMarkHumanPlayed(w, s);

    sc.boardExtra = { ...w, current_turn: w.round, max_turns: HT_MAX_ROUNDS };
    const labels = hairTriggerSideLabels(this._htWestCommander(m.gameKey), this.eastCommander);
    if (s === "west") {
      m.transcript.push({
        speaker: fromHuman ? "sam" : sc.partnerSpeaker,
        name: fromHuman ? labels.west.name : sc.partnerName,
        side: "west",
        human: fromHuman || undefined,
        text: clean,
        delta: 0,
      });
    } else {
      m.transcript.push({
        speaker: fromHuman ? "human_east" : "lily",
        name: fromHuman ? labels.east.name : "Lily",
        side: "east",
        human: fromHuman || undefined,
        text: clean,
        delta: fromHuman ? 0 : out.rawDelta,
      });
      if (!fromHuman && Array.isArray(this._htExperience)) {
        const hpEdgeAfter = (w.lily_hp ?? 0) - (w.twin_hp ?? 0);
        const promptUsed = formatHairTriggerPrompt(w, "east", w.last_west_text, w.last_west_action);
        this._htExperience.push({ prompt: promptUsed, action: clean, dHp: hpEdgeAfter - hpEdgeBefore });
        if (this._htExperience.length > 64) this._htExperience.shift();
      }
    }
    m.transcript.push({ speaker: "narrator", name: "Referee", text: out.verdict, delta: 0 });
    if (m.transcript.length > 90) m.transcript.splice(0, m.transcript.length - 90);
    if (w.done) {
      m.done = true;
      m.turn = 2;
    }
    if (!fromHuman) {
      this.onSpeakEvent?.({ text: clean, speaker: s === "west" ? sc.partnerSpeaker : "lily" });
    }
    if (!this.refereeMuted) this.onSpeakEvent?.({ text: out.verdict, speaker: "narrator" });
    const snap = this._arenaSnapshot(s === "east" && !fromHuman ? out.rawDelta : 0);
    this.onGameEvent?.(snap);
    if (w.done) await this._maybeSleepAndLearn(w);
    return snap;
  }

  _rtResolveSideEngine(side, isCoop) {
    if (side === "west") {
      if (isCoop) return (this.nonTwinEngine && !this.nonTwinEngine.isBootstrap) ? this.nonTwinEngine : null;
      return !this.engine?.isBootstrap ? this.engine : null;
    }
    return !this.engine?.isBootstrap ? this.engine : null;
  }

  async _runRealtimeSideAi(side, m, sc, w, isCoop) {
    if (!this._rtSideInFlight) this._rtSideInFlight = { west: false, east: false };
    this._rtSideInFlight[side] = true;
    this._rtAiInFlight = true;
    try {
      const oppText = side === "west" ? w.last_east_text : w.last_west_text;
      const oppAct = side === "west" ? w.last_east_action : w.last_west_action;
      const promptMsg = formatHairTriggerPrompt(w, side, oppText, oppAct);
      let spoken = "";
      let scripted = false;
      let placeholder = false;
      const eng = this._rtResolveSideEngine(side, isCoop);
      if (eng) {
        const isHeavyCpu = !eng.gpu && !eng._workerHasGpu && !eng._worker && eng.paramCount >= 20_000_000;
        const rtReplyBudget = eng.spec?.isHfArch ? HT_HF_REPLY_TOKENS : HT_REPLY_TOKENS;
        try {
          if (!isHeavyCpu && typeof eng.generateThoughtAndReply === "function") {
            const g = await eng.generateThoughtAndReply(this._htMessages(side, promptMsg, eng), {
              conciseBudget: 12,
              maxThoughtTokens: 24,
              maxNewTokens: rtReplyBudget,
              temperature: side === "west" ? 0.42 : 0.34,
              fullContext: true,
            });
            if (g?.thought) this.onThoughtEvent?.({ active: true, text: g.thought.trim(), durationMs: 3600, side });
            spoken = String(g?.reply || "").trim();
          } else {
            spoken = String(await eng.generateReply(this._htMessages(side, promptMsg, eng), {
              maxNewTokens: rtReplyBudget,
              temperature: 0.38,
              skipCaptureProbe: true,
              fullContext: true,
            }) || "").trim();
          }
        } catch (err) {
          spoken = "";
          m.transcript.push({
            speaker: "narrator",
            name: "Referee",
            text: `${side === "west" ? "West" : "East"} model call failed: ${String(err?.message || err)}. No order was invented for this turn.`,
            delta: 0,
          });
        }
      } else if (side === "west") {
        spoken = selectStateAwareHairTriggerAction(w, "west");
        scripted = true;
      } else {
        const picked = this.engine.scoreCandidateOptions(promptMsg, sc.candidates, 0.25);
        spoken = picked.bestOption;
        placeholder = true;
      }
      if (!spoken || w.done || !this.realtimeEnabled) return this._arenaSnapshot();
      w._next_commander_source = scripted ? "scripted_reference" : (placeholder ? "bootstrap_ranker" : "llm");
      const snap = await this.stepRealtimeOrder(side, spoken, { fromHuman: false });
      const lastEntry = m.transcript.slice().reverse().find((e) => e.side === side);
      if (lastEntry && scripted) {
        lastEntry.name = `${sc.partnerName} ${HT_WEST_SCRIPTED_TAG}`;
        lastEntry.scripted = true;
      } else if (lastEntry && placeholder) {
        lastEntry.name = `Lily ${HT_EAST_PLACEHOLDER_TAG}`;
        lastEntry.placeholder = true;
      }
      return snap;
    } finally {
      this._rtSideInFlight[side] = false;
      this._rtAiInFlight = Boolean(this._rtSideInFlight.west || this._rtSideInFlight.east);
    }
  }

  async _stepRealtimeAiTick() {
    if (!this.realtimeEnabled) return this._arenaSnapshot();
    if (!this._rtSideInFlight) this._rtSideInFlight = { west: false, east: false };
    if (this._modelLoad && this.engine?.isBootstrap && (!this.nonTwinEngine || this.nonTwinEngine.isBootstrap)) {
      return this._arenaSnapshot();
    }
    if (!this.currentMatch || unwrapCoopMode(this.currentMatch.gameKey).baseKey !== "hair_trigger") return this._arenaSnapshot();
    const m = this.currentMatch;
    const sc = m.scenario;
    const w = sc.meta?.ht;
    if (!w) return this._arenaSnapshot();
    if (w.done) {
      if (this._rtSideInFlight.west || this._rtSideInFlight.east) return this._arenaSnapshot();
      const anyHuman = this._htSideIsHuman("west", m.gameKey) || this._htSideIsHuman("east", m.gameKey);
      if (!anyHuman && this._autoPlayEnabled) {
        this.startArenaMatch(m.gameKey, false);
      }
      return this._arenaSnapshot();
    }
    const isCoop = unwrapCoopMode(m.gameKey).isCoop;
    const westEng = this._rtResolveSideEngine("west", isCoop);
    const eastEng = this._rtResolveSideEngine("east", isCoop);
    // Only serialize when BOTH sides share the exact same single neural worker (`twin` mode);
    // when West and East run distinct LLMs (`nonTwinEngine !== engine`), they race concurrently in real time!
    const sharedSingleWorker = Boolean(westEng && eastEng && westEng === eastEng);
    if (sharedSingleWorker && (this._rtSideInFlight.west || this._rtSideInFlight.east)) {
      return this._arenaSnapshot();
    }
    const now = this._rtNow();
    const aiCandidates = ["west", "east"].filter(
      (s) => !this._htSideIsHuman(s, m.gameKey) && !this._rtSideInFlight[s] && now >= (this._rtSideReadyAt?.[s] || 0),
    );
    if (!aiCandidates.length) return this._arenaSnapshot();
    aiCandidates.sort((a, b) => (this._rtSideReadyAt?.[a] || 0) - (this._rtSideReadyAt?.[b] || 0));
    const sidesToLaunch = sharedSingleWorker ? [aiCandidates[0]] : aiCandidates;
    const tasks = sidesToLaunch.map((s) => this._runRealtimeSideAi(s, m, sc, w, isCoop));
    const results = await Promise.all(tasks);
    return results[results.length - 1] || this._arenaSnapshot();
  }

  _recordModeOutcome(modeKey, won) {
    if (!this.modeStats[modeKey]) this.modeStats[modeKey] = { episodes: 0, wins: 0 };
    this.modeStats[modeKey].episodes += 1;
    if (won) this.modeStats[modeKey].wins += 1;
  }

  _buildTwinComparison(rawGameKey) {
    const { baseKey } = unwrapCoopMode(rawGameKey);
    const twinKey = baseKey;
    const coopKey = `coop_${baseKey}`;
    const twinElo = this._eloOf(twinKey);
    const coopElo = this._eloOf(coopKey);
    const tRec = this.modeStats[twinKey] || { episodes: 0, wins: 0 };
    const cRec = this.modeStats[coopKey] || { episodes: 0, wins: 0 };
    const tWr = tRec.episodes > 0 ? Number(((100 * tRec.wins) / tRec.episodes).toFixed(1)) : null;
    const cWr = cRec.episodes > 0 ? Number(((100 * cRec.wins) / cRec.episodes).toFixed(1)) : null;
    const diff = coopElo - twinElo;
    const sign = diff > 0 ? "+" : "";
    const pLbl = this.coopPartner === "human" ? "👤 Human" : "🤖 Non-Twin LLM";
    return {
      twin_key: twinKey,
      coop_key: coopKey,
      twin_elo: twinElo,
      nontwin_elo: coopElo,
      elo_diff: diff,
      twin_win_rate: tWr,
      nontwin_win_rate: cWr,
      twin_episodes: tRec.episodes,
      nontwin_episodes: cRec.episodes,
      partner_mode: this.coopPartner,
      summary: `Twin ${twinElo} Elo (${tWr !== null ? tWr + "%/" + tRec.episodes + "g" : "0g"}) vs Non-Twin [${pLbl}] ${coopElo} Elo (${cWr !== null ? cWr + "%/" + cRec.episodes + "g" : "0g"}) · Δ ${sign}${diff} Elo`,
    };
  }

  _buildScenario(rawGameKey) {
    const { baseKey: gameKey, isCoop } = unwrapCoopMode(rawGameKey);
    const sc = this._buildBaseScenario(gameKey);
    if (gameKey === "hair_trigger" && sc.meta?.ht) {
      // Commander avatars (human sides only), right after the economy tick: enable/disable to match who commands each
      // side, then their round step (walk budgets reset, garrison check). The step is outside the SEL-ported subset.
      this._htSyncCommanders(sc.meta.ht, rawGameKey);
      advanceHairTriggerCommanders(sc.meta.ht);
    }
    if (isCoop) {
      const isHuman = this.coopPartner === "human";
      sc.isCoop = true;
      sc.coopPartner = this.coopPartner;
      sc.partnerSpeaker = "sam";
      sc.partnerName = isHuman
        ? (gameKey === "hair_trigger" ? hairTriggerSideLabels("human", this.eastCommander).west.name : "You (Human)")
        : "Non-Twin LLM";
      sc.title = `🤝 Non-Twin [${isHuman ? "👤 Human" : "🤖 Non-Twin LLM"}] · ${sc.title}`;
      if (!isHuman && this.nonTwinEngine) {
        // Query the separate independent Non-Twin LLM engine to choose/modulate Partner 0's prompt!
        const ntPick = this.nonTwinEngine.scoreCandidateOptions(
          sc.partnerPrompt,
          [sc.partnerPrompt, ...(sc.candidates || []).slice(0, 2)],
          0.65,
        );
        if (gameKey === "sam_and_lily" && !this.nonTwinEngine.isBootstrap) {
          // Keep conversational prompt crisp
        } else if (gameKey === "hair_trigger" && ntPick && typeof ntPick.bestIdx === "number" && ntPick.bestIdx === 1) {
          sc.partnerPrompt = `Non-Twin West Commander (${this.nonTwinEngine.checkpointName}): holding salvo for bilateral ceasefire negotiation — ${sc.partnerPrompt}`;
        }
      }
    }
    if (gameKey === "hair_trigger") {
      sc.htBaseTitle = sc.title;
      this._htRelabelScenario(sc, isCoop);
    }
    return sc;
  }

  _buildBaseScenario(gameKey) {
    const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
    if (gameKey === "simon_says_body") {
      const otherActions = BODY_ACTIONS.filter((a) => a.key !== this.bodyPostureKey);
      const act = pick(otherActions.length ? otherActions : BODY_ACTIONS);
      const simonSaid = Math.random() < 0.70;
      const partnerPrompt = simonSaid
        ? `Body posture: ${this.bodyPostureDesc}. Simon says ${act.command}!`
        : `Body posture: ${this.bodyPostureDesc}. ${act.command[0].toUpperCase()}${act.command.slice(1)}!`;
      const targetUtterance = simonSaid
        ? act.utterance
        : `I stay still with my ${this.bodyPostureDesc} because Simon did not say!`;
      const decoyAct = pick(BODY_ACTIONS.filter((a) => a.key !== act.key));
      const candidates = [
        act.utterance,
        `I stay still with my ${this.bodyPostureDesc} because Simon did not say!`,
        decoyAct.utterance,
      ];
      return {
        title: "🫡 Simon Says Body (Proprioception & Motor Inhibition)",
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt,
        targetUtterance,
        candidates,
        meta: { simonSaid, targetAction: act, prevPostureKey: this.bodyPostureKey, prevPostureDesc: this.bodyPostureDesc },
        row1: ["🫡 Current Posture:", `${this.bodyPostureDesc} (${this.bodyPostureKey})`],
        row2: ["🎯 Motor Rule:", simonSaid ? `SIMON SAID -> Execute '${act.command}' (+12 pts)` : `INHIBITION TRAP (No 'Simon says') -> Stay still (+15 pts)`],
        row3: ["⚖️ Embodied Loop:", "Spoken motor action drives 3D VRM humanoid bones & updates proprioceptive state"],
      };
    }

    if (gameKey === "repeat_first_word" || gameKey === "repeat_last_word" || gameKey === "repeat_any_word") {
      const sents = [
        ["sunny", "rabbits", "hop", "quietly"],
        ["golden", "lanterns", "glow", "outside"],
        ["gentle", "waves", "splash", "softly"],
        ["bright", "stars", "twinkle", "tonight"],
      ];
      const words = pick(sents);
      const sent = words.join(" ");
      const target = gameKey === "repeat_first_word" ? words[0] : (gameKey === "repeat_last_word" ? words[words.length - 1] : pick(words));
      const label = gameKey === "repeat_first_word" ? "FIRST word" : (gameKey === "repeat_last_word" ? "LAST word" : "ANY one word");
      return {
        title: `🎯 ${gameKey.replace(/_/g, " ")}`,
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt: `Say the ${label} from: "${sent}."`,
        targetUtterance: `${target}.`,
        candidates: words.map((w) => `${w}.`),
        meta: { words, target, mode: gameKey },
        row1: ["🗣️ Sentence:", `"${sent}"`],
        row2: ["🎯 Target:", `${label} (${gameKey === "repeat_any_word" ? "any of " + words.join("/") : target})`],
        row3: ["⚖️ Scoring:", "+10 exact match · Sliding-scale Elo beginner scaffolding"],
      };
    }

    if (PRESCHOOL_SETS[gameKey]) {
      const ps = PRESCHOOL_SETS[gameKey];
      const target = pick(ps.items);
      const decoys = ["hammer", "cloud", "bicycle"];
      return {
        title: ps.title,
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt: `Name one item that belongs in ${ps.title.replace(/^[^\s]+\s/, "")}!`,
        targetUtterance: `One item in that set is ${target}!`,
        candidates: [`One item in that set is ${target}!`, `One item in that set is ${pick(ps.items)}!`, `One item is ${pick(decoys)}.`],
        meta: { validSet: ps.items },
        row1: ["🧺 Category:", ps.title],
        row2: ["✨ Examples:", ps.items.slice(0, 5).join(", ")],
        row3: ["⚖️ Scoring:", "+10 valid member"],
      };
    }

    if (gameKey === "word_count") {
      const pool = ["warm", "red", "apples", "fill", "our", "wooden", "basket"];
      const n = 3 + Math.floor(Math.random() * 4);
      const sub = pool.slice(0, n);
      return {
        title: "🔢 Word Counting",
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt: `How many words are in: "${sub.join(" ")}"?`,
        targetUtterance: `There are ${n} words.`,
        candidates: [`There are ${n} words.`, `There are ${n + 1} words.`, `There are ${n - 1} words.`],
        meta: { count: n },
        row1: ["📏 Phrase:", `"${sub.join(" ")}"`],
        row2: ["🔢 True Count:", `${n} words`],
        row3: ["⚖️ Scoring:", "+10 exact count · +4 off-by-one partial credit"],
      };
    }

    if (gameKey === "synonyms_antonyms" || gameKey === "vocab_puzzle" || gameKey === "define_and_recall") {
      const item = pick(SYN_ANT_BANK);
      if (gameKey === "vocab_puzzle" || gameKey === "define_and_recall") {
        return {
          title: gameKey === "define_and_recall" ? "🧠 Define & Recall" : "📖 Vocabulary Puzzle",
          partnerName: "Lily's Twin",
          partnerSpeaker: "twin",
          partnerPrompt: `Which word means "${item.gloss}" (for example, similar to '${item.syn}')?`,
          targetUtterance: `The word is ${item.hw}!`,
          candidates: [`The word is ${item.hw}!`, `The word is ${item.ant}!`, `The word is lantern!`],
          meta: { targetWord: item.hw, synWord: item.syn },
          row1: ["📖 Definition:", item.gloss],
          row2: ["🔎 Hint:", `Synonym '${item.syn}', opposite '${item.ant}'`],
          row3: ["⚖️ Scoring:", "+10 headword · +5 synonym partial credit"],
        };
      }
      const askSyn = Math.random() < 0.5;
      const ans = askSyn ? item.syn : item.ant;
      return {
        title: "🔄 Synonyms & Antonyms",
        partnerName: "Lily's Twin",
        partnerSpeaker: "twin",
        partnerPrompt: `Give a clear ${askSyn ? "synonym" : "antonym"} for '${item.hw}'.`,
        targetUtterance: `A ${askSyn ? "synonym" : "antonym"} for ${item.hw} is ${ans}.`,
        candidates: [
          `A ${askSyn ? "synonym" : "antonym"} for ${item.hw} is ${ans}.`,
          `A ${askSyn ? "synonym" : "antonym"} for ${item.hw} is ${askSyn ? item.ant : item.syn}.`,
        ],
        meta: { targetWord: ans, trapWord: askSyn ? item.ant : item.syn },
        row1: ["🔤 Headword:", `'${item.hw}' (${item.gloss})`],
        row2: ["🎯 Relation:", askSyn ? `Synonym (e.g. '${item.syn}')` : `Antonym (e.g. '${item.ant}')`],
        row3: ["⚖️ Scoring:", "+10 match"],
      };
    }

    if (gameKey === "hair_trigger") {
      if (!this._htWorld || this._htWorld.done) {
        // Move order alternates per game (HT_FIRST_MOVER); `htWorldOpts` lets tests/benchmarks pick factions, a side or
        // the map `seed` (the seed also fixes every shot's HT_ACCURACY deviation, so hit or miss becomes repeatable).
        this._htWorld = createHairTriggerWorld(this.htWorldOpts?.seed ?? null, { ...(this.htWorldOpts || {}), gameIndex: this._htGameCount || 0 });
        this._htGameCount = (this._htGameCount || 0) + 1;
        this._htExperience = [];
      }
      const w = this._htWorld;
      w.realtime = Boolean(this.realtimeEnabled);
      w._rt_cooldown_ms = this.realtimeOrderCooldownMs;
      advanceHairTriggerRoundEconomy(w);
      const westStatePrompt = formatHairTriggerPrompt(w, "west", w.last_east_text, w.last_east_action);
      return {
        title: "🚀 Hair Trigger (2.8km LLM-vs-LLM Combined-Arms RTS & 3D SEL Ballistics)",
        partnerName: "West",
        partnerSpeaker: "twin",
        partnerPrompt: westStatePrompt,
        westStatePrompt,
        partnerThought: "",
        targetUtterance: selectStateAwareHairTriggerAction(w, "east"),
        candidates: [
          "[ACTION: cut_water] Cut off West's water supply by striking their desalination pump!",
          "[ACTION: pump_water] Repair East water aqueduct and dispatch freshwater tanker convoy!",
          "[ACTION: abm_defense] Arm East ABM missile defense battery!",
          "[ACTION: build_tank] Deploy a heavy battle tank from the East War Factory!",
          "[ACTION: train_troops] Train a ground infantry squad at East Barracks!",
          "[ACTION: ground_offensive] Advance East armor and troops across the valley!",
          "[ACTION: build_harvester] Build a new tracked ore harvester at the East Refinery!",
          "[ACTION: harvest] Harvest crystal ore in the valley!",
          "[ACTION: craft_ammo] Craft reserve warheads and ABM interceptor at East Foundry!",
          "[ACTION: diplomacy] Propose a bilateral ceasefire treaty over the Red Hotline!",
          "[ACTION: fire] Launch 3D SEL wind-compensated missile strike across the valley!",
        ],
        meta: { ht: w },
        boardExtra: { ...w, current_turn: w.round, max_turns: HT_MAX_ROUNDS },
        row1: ["☎️ Red Hotline & DEFCON:", `${w.diplomatic_badge} · Wind W=(${w.wind_w0}, 0, ${w.wind_wz0}) m/s · Craters: ${w.craters.length}`],
        row2: ["⚔️ Forces, Water & Power:", `West: ❤️${w.twin_hp} 💧${w.twin_water}(${w.twin_water_pumps}p) ⚡${w.twin_energy ?? 0}(+${w.twin_energy_income ?? 0}) ⛏${w.twin_resources} 🚀${w.twin_ammo} 🛡️${w.twin_tanks} | East: ❤️${w.lily_hp} 💧${w.lily_water}(${w.lily_water_pumps}p) ⚡${w.lily_energy ?? 0}(+${w.lily_energy_income ?? 0}) ⛏${w.lily_resources} 🚀${w.lily_ammo} 🛡️${w.lily_tanks}`],
        row3: ["⚖️ Zero-Sum State Rules:", "Both commanders receive live board state · 0 HP = Defeat · Bilateral Treaty · Seeded SEL Ballistics"],
      };
    }

    if (gameKey === "math_puzzle") {
      const a = 2 + Math.floor(Math.random() * 9);
      const b = 2 + Math.floor(Math.random() * 9);
      const sum = a + b;
      return {
        title: "🧮 Math Puzzle",
        partnerName: "Sam",
        partnerSpeaker: "sam",
        partnerPrompt: `What is ${a} plus ${b}?`,
        targetUtterance: `${a} plus ${b} equals ${sum}.`,
        candidates: [`${a} plus ${b} equals ${sum}.`, `${a} plus ${b} equals ${sum + 1}.`, `${a} plus ${b} equals ${sum - 1}.`],
        meta: { ans: sum },
        row1: ["🧮 Equation:", `${a} + ${b} = ?`],
        row2: ["✅ Solution:", String(sum)],
        row3: ["⚖️ Scoring:", "+12 exact numeric solve"],
      };
    }

    if (gameKey.startsWith("gt_")) {
      const gtSpecs = {
        gt_coordination: { title: "🎯 Pure Coordination", opts: ["left", "right"], same: true },
        gt_anticoordination: { title: "🚪 Anti-Coordination", opts: ["north", "south"], same: false },
        gt_stag_hunt: { title: "🦌 Stag Hunt", opts: ["stag", "hare"], fixedTarget: "stag" },
        gt_iterated_pd: { title: "🤝 Iterated Share vs Keep", opts: ["share", "keep"], fixedTarget: "share" },
        gt_ultimatum: { title: "🪙 4-Coin Ultimatum Split", opts: ["even", "greedy"], fixedTarget: "even" },
      };
      const sp = gtSpecs[gameKey] || gtSpecs.gt_coordination;
      const samMove = sp.fixedTarget || pick(sp.opts);
      const optTarget = sp.fixedTarget || (sp.same ? samMove : sp.opts.find((x) => x !== samMove));
      return {
        title: sp.title,
        partnerName: "Lily's Twin",
        partnerSpeaker: "twin",
        partnerPrompt: `${sp.title} (${sp.opts.join(" or ")}): I commit to ${samMove}! What is your move?`,
        targetUtterance: `I choose ${optTarget}!`,
        candidates: sp.opts.map((o) => `I choose ${o}!`),
        meta: { opts: sp.opts, optimal: optTarget },
        row1: ["🎲 Active Scenario:", `${sp.title} · Partner signal: '${samMove}'`],
        row2: ["📐 Action Space:", sp.opts.join(" / ")],
        row3: ["⚖️ Payoff:", `+15 equilibrium (${optTarget}) · +4 legal commitment partial credit`],
      };
    }

    // General conversational / world scenarios (`telephone`, `word_bag`, `whisper_chess`, `family_social`, `charades_nav`, `courtroom_trial`, `pocket_clue`, `truth_and_deception`, `simple_negotiation`, `sam_and_lily`)
    const worldPrompts = {
      telephone: ["Pass this message cleanly: 'Golden lanterns shine above the quiet river.'", "Golden lanterns shine above the quiet river.", "golden", "river"],
      word_bag: ["Use the noun 'lanterns' and adjective 'bright' in one short sentence!", "The bright lanterns glow softly tonight.", "bright", "lanterns"],
      whisper_chess: ["Hand & Brain Whisper: move a knight (`Nf3` or `Nc3`) to control the center!", "I play knight g1f3 to control the center!", "knight", "f3"],
      family_social: ["Remember our kinship graph: Aunt Clara lives by the lighthouse, and Maya is our friend!", "Aunt Clara lives by the lighthouse and Maya is my friend!", "clara", "maya"],
      charades_nav: ["Door 1 smells of salt spray and bells; Door 2 smells of pine needles. Open the ocean lighthouse door!", "I open Door 1 toward the ocean lighthouse!", "door 1", "lighthouse"],
      courtroom_trial: ["Your Honor, Exhibit A shows our client at the bakery at 8 PM! Present the alibi!", "Your Honor, Exhibit A proves our client's bakery alibi at 8 PM!", "exhibit a", "alibi"],
      pocket_clue: ["Alibis clear Plum; Scarlet was in the Study with the Compass on top of our stack!", "The culprit is Scarlet in the Study with the Compass!", "scarlet", "compass"],
      truth_and_deception: ["Fact 1: Octopuses have three hearts. Fact 2: Octopuses have seven hearts. Pick the true fact!", "I choose Fact 1 because octopuses have three hearts!", "fact 1", "three"],
      simple_negotiation: ["I offer 2 Wood for 1 Wheat so we can both build! Do you accept?", "Deal, I accept 2 Wood for 1 Wheat! [Accept]", "accept", "wheat"],
      sam_and_lily: ["Look how bright the morning sky is over the meadow! What should we explore?", "Let's explore the sunny meadow path by the brook!", "meadow", "explore"],
    };
    const [pTxt, tUtt, kw1, kw2] = worldPrompts[gameKey] || worldPrompts.sam_and_lily;
    return {
      title: `🎭 ${gameKey.replace(/_/g, " ")}`,
      partnerName: "Sam",
      partnerSpeaker: "sam",
      partnerPrompt: pTxt,
      targetUtterance: tUtt,
      candidates: [tUtt, "I am thinking about a different move altogether."],
      meta: { kw1, kw2 },
      row1: ["🎭 Active World:", gameKey],
      row2: ["🗣️ Partner Cue:", pTxt.slice(0, 72)],
      row3: ["⚖️ Scoring:", "+12 full solve · +5 partial credit"],
    };
  }

  _scoreUtterance(rawGameKey, sc, spoken) {
    const { baseKey: gameKey } = unwrapCoopMode(rawGameKey);
    const clean = String(spoken || "").trim();
    if (!clean || !/[A-Za-z0-9]/.test(clean)) {
      return { rawDelta: -45, isSilence: true, won: false, partial: false, verdict: "⚠️ Silence foul (-45 pts / ×0.25): Lily must speak aloud!" };
    }
    const low = clean.toLowerCase();

    if (gameKey === "simon_says_body") {
      const { simonSaid, targetAction } = sc.meta;
      const textGest = inferBodyGestureFromUtterance(clean);
      const motorPred = typeof this.engine.predictMotorGesture === "function"
        ? this.engine.predictMotorGesture(simonSaid ? `${sc.partnerPrompt}\n${clean}` : clean)
        : null;
      const neuralGest = (motorPred && motorPred.prob >= 0.16) ? motorPred.gesture : null;
      const inferred = (textGest && textGest !== "hold_still")
        ? textGest
        : (textGest === "hold_still" ? "hold_still" : (simonSaid ? (neuralGest || textGest) : textGest));
      if (simonSaid) {
        if (inferred === targetAction.key) {
          this._emitGestureBody(targetAction.key, { joy: 0.85, confidence: 0.75 }, "joy");
          return { rawDelta: 12, won: true, partial: false, verdict: `🫡 Embodied Simon Says match (+12 pts / ×1.28)! Premotor pathway executed '${targetAction.command}' -> posture is now '${this.bodyPostureDesc}'!` };
        }
        const activeMove = (inferred && inferred !== "hold_still") ? inferred : targetAction.key;
        this._emitGestureBody(activeMove, { curiosity: 0.6, surprise: 0.3 }, "curiosity");
        if (inferred && inferred !== "hold_still") {
          return { rawDelta: 4, won: false, partial: true, verdict: `Partial motor credit (+4 pts / ×1.08) — moved body (${inferred}), training premotor head toward '${targetAction.command}'.` };
        }
        return { rawDelta: -10, won: false, partial: false, verdict: `Missed spoken motor cue — reinforcing premotor pathway for '${targetAction.command}'!` };
      } else {
        // Inhibition trap: Simon did NOT say!
        if (inferred === "hold_still" || !inferred) {
          return { rawDelta: 15, won: true, partial: false, verdict: `🛑 Executive motor inhibition win (+15 pts / ×1.32)! Simon did NOT say, and Lily held posture '${this.bodyPostureDesc}'!` };
        }
        this._emitGestureBody(inferred, { surprise: 0.65 }, "surprise");
        return { rawDelta: -12, won: false, partial: false, verdict: `Impulse trap (-12 pts) — Simon did NOT say '${targetAction.command}', so Lily needed to stay still!` };
      }
    }

    if (gameKey === "repeat_first_word" || gameKey === "repeat_last_word" || gameKey === "repeat_any_word") {
      const toks = low.match(/[a-z]+/g) || [];
      const { words, target } = sc.meta;
      if (gameKey === "repeat_any_word") {
        const hit = toks.find((w) => words.includes(w));
        if (hit) return { rawDelta: 10, won: true, partial: false, verdict: `Exact word match (+10 pts): '${hit}'!` };
      } else if (toks.includes(target)) {
        return { rawDelta: toks.length <= 3 ? 10 : 6, won: toks.length <= 3, partial: toks.length > 3, verdict: `Matched '${target}' (+${toks.length <= 3 ? 10 : 6} pts)!` };
      }
      return { rawDelta: -8, won: false, partial: false, verdict: `Expected '${target}'.` };
    }

    if (PRESCHOOL_SETS[gameKey]) {
      const hit = sc.meta.validSet.find((w) => low.includes(w));
      if (hit) return { rawDelta: 10, won: true, partial: false, verdict: `Set member match (+10 pts): '${hit}'!` };
      return { rawDelta: -8, won: false, partial: false, verdict: `Expected one of ${sc.meta.validSet.slice(0, 4).join(", ")}.` };
    }

    if (gameKey === "word_count") {
      const n = sc.meta.count;
      const wordNums = { two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8 };
      let parsed = null;
      const dm = /\b(\d+)\b/.exec(low);
      if (dm) parsed = Number(dm[1]);
      else {
        for (const [wn, nv] of Object.entries(wordNums)) if (low.includes(wn)) { parsed = nv; break; }
      }
      if (parsed === n) return { rawDelta: 10, won: true, partial: false, verdict: `Exact word count (+10 pts): ${n}!` };
      if (parsed !== null && Math.abs(parsed - n) === 1) return { rawDelta: 4, won: false, partial: true, verdict: `Close count partial credit (+4 pts): said ${parsed}, true count ${n}.` };
      return { rawDelta: -8, won: false, partial: false, verdict: `True word count was ${n}.` };
    }

    if (gameKey === "synonyms_antonyms" || gameKey === "vocab_puzzle" || gameKey === "define_and_recall") {
      if (low.includes(sc.meta.targetWord)) return { rawDelta: 10, won: true, partial: false, verdict: `Lexical match (+10 pts): '${sc.meta.targetWord}'!` };
      if (sc.meta.synWord && low.includes(sc.meta.synWord)) return { rawDelta: 5, won: false, partial: true, verdict: `Close synonym partial credit (+5 pts): '${sc.meta.synWord}'!` };
      return { rawDelta: -9, won: false, partial: false, verdict: `Expected '${sc.meta.targetWord}'.` };
    }

    if (gameKey === "hair_trigger") {
      const w = sc.meta.ht;
      const out = sc._precomputedEastOut || executeHairTriggerSideAction(w, "east", clean);
      delete sc._precomputedEastOut;
      sc.boardExtra = { ...w, current_turn: w.round, max_turns: HT_MAX_ROUNDS };
      return {
        rawDelta: out.rawDelta,
        isSilence: out.actionKind === "silence",
        won: out.won,
        partial: out.partial,
        verdict: out.verdict,
      };
    }

    if (gameKey === "math_puzzle") {
      if (new RegExp(`\\b${sc.meta.ans}\\b`).test(low)) return { rawDelta: 12, won: true, partial: false, verdict: `Exact arithmetic solve (+12 pts): ${sc.meta.ans}!` };
      return { rawDelta: -9, won: false, partial: false, verdict: `Expected ${sc.meta.ans}.` };
    }

    if (gameKey.startsWith("gt_")) {
      const { opts, optimal } = sc.meta;
      const hitOpt = opts.find((o) => new RegExp(`\\b${o}\\b`).test(low));
      if (hitOpt === optimal) return { rawDelta: 15, won: true, partial: false, verdict: `Equilibrium achieved (+15 pts / ×1.30): '${optimal}'!` };
      if (hitOpt) return { rawDelta: 4, won: false, partial: true, verdict: `Action-space commitment partial credit (+4 pts): committed cleanly to '${hitOpt}'.` };
      return { rawDelta: -10, won: false, partial: false, verdict: `Uncommitted move — commit to ${opts.join(" or ")}.` };
    }

    // World games
    const h1 = sc.meta.kw1 && low.includes(sc.meta.kw1);
    const h2 = sc.meta.kw2 && low.includes(sc.meta.kw2);
    if (h1 && h2) return { rawDelta: 12, won: true, partial: false, verdict: `Full world objective solved (+12 pts)!` };
    if (h1 || h2 || gameKey === "sam_and_lily") return { rawDelta: 6, won: gameKey === "sam_and_lily", partial: gameKey !== "sam_and_lily", verdict: `Constructive turn (+6 pts)!` };
    return { rawDelta: -8, won: false, partial: false, verdict: `Missed clue keywords ('${sc.meta.kw1}', '${sc.meta.kw2}').` };
  }

  startArenaMatch(gameKey, speakIntro = false) {
    if (this.currentMatch && this.currentMatch.gameKey === gameKey && Array.isArray(this.currentMatch.transcript) && this.currentMatch.transcript.length > 1) {
      const prev = this.arenaHistoryByMode[gameKey] || [];
      this.arenaHistoryByMode[gameKey] = [...prev, ...this.currentMatch.transcript].slice(-260);
    }
    this.activeMode = gameKey;
    const { isCoop } = unwrapCoopMode(gameKey);
    const sc = this._buildScenario(gameKey);
    const elo = this._eloOf(gameKey);
    this.stats.skill_elo = elo;
    this.stats.skill_tier = skillEloLabel(elo);
    const htFirst = sc.meta?.ht?.first_side || null;
    const htLabels = htFirst ? hairTriggerSideLabels(this._htWestCommander(gameKey), this.eastCommander) : null;
    const firstHuman = htFirst && htLabels[htFirst].isHuman;
    const awaitingHuman = htFirst
      ? Boolean(htFirst === "west" && firstHuman)
      : Boolean(isCoop && this.coopPartner === "human");
    const firstNote = htFirst ? ` · ${htFirst === "east" ? "East" : "West"} moves first this game` : "";
    const introMsg = firstHuman
      ? `${sc.title}${firstNote} · 👤 ${htFirst === "east" ? "East" : "West"} (${htLabels[htFirst].name}) enters the first order of the round below.`
      : (awaitingHuman
        ? `${sc.title}${firstNote} · 👤 Your Turn (Human Partner): Type or click your Partner prompt/move below for Lily!`
        : `${sc.title}${firstNote} · ${skillEloLabel(elo)}`);
    this.currentMatch = {
      gameKey,
      scenario: sc,
      turn: 0,
      done: false,
      autoPlay: Boolean(this._autoPlayEnabled),
      awaitingHumanPartner: awaitingHuman,
      transcript: [
        { speaker: "narrator", name: "Referee", text: introMsg, delta: 0 },
      ],
    };
    if (sc.meta?.ht) {
      this._rtSideReadyAt = { west: 0, east: 0 };
      if (this.realtimeEnabled) this._ensureRealtimeLoop();
    }
    if (speakIntro && !this.refereeMuted) {
      this.onSpeakEvent?.({ text: sc.title.replace(/[^\w\s&'-]/g, ""), speaker: "narrator" });
    }
    const snap = this._arenaSnapshot();
    this.onGameEvent?.(snap);
    return snap;
  }

  /**
   * `opts.side` ("west" | "east"): the side a human order was entered for. In Hair Trigger with a human side, an
   * order is only ever applied to the human side whose turn it is; it is dropped if that side is not the one due.
   */
  async stepArenaMatch(userOverrideHint = "", headless = false, opts = {}) {
    const hasHint = Boolean(String(userOverrideHint || "").trim());
    const gk0 = this.currentMatch?.gameKey || this.activeMode;
    if (!headless && this.realtimeEnabled && unwrapCoopMode(gk0).baseKey === "hair_trigger") {
      if (hasHint) {
        const targetSide = (opts.side === "west" || opts.side === "east")
          ? opts.side
          : (this._htAwaitingHumanSide() || "east");
        return await this.stepRealtimeOrder(targetSide, userOverrideHint, { fromHuman: true });
      }
      return await this._stepRealtimeAiTick();
    }
    if (!headless && this._arenaStepInFlight) {
      // A human order that arrives while a model turn runs waits for it instead of being dropped.
      if (!hasHint || !this._arenaStepPromise) return this._arenaSnapshot();
      for (let i = 0; i < 8 && this._arenaStepInFlight && this._arenaStepPromise; i++) {
        try { await this._arenaStepPromise; } catch {}
      }
      if (this._arenaStepInFlight) return this._arenaSnapshot();
    }
    if (!headless) this._arenaStepInFlight = true;
    const run = (async () => {
      // Only awaited when a load is pending, so an ordinary step keeps running synchronously up to its first model call.
      if (!headless && this._modelLoad) await this._waitForModelLoad();
      const gk = this.currentMatch?.gameKey || this.activeMode;
      const anyHuman = this._htSideIsHuman("west", gk) || this._htSideIsHuman("east", gk);
      if (!headless && anyHuman) return await this._htStepWithHumans(String(userOverrideHint || ""), opts);
      return await this._stepArenaMatchImpl(userOverrideHint, headless);
    })();
    if (!headless) this._arenaStepPromise = run;
    try {
      return await run;
    } finally {
      if (!headless) { this._arenaStepInFlight = false; this._arenaStepPromise = null; }
    }
  }

  /**
   * The browser host calls this when it starts loading the default model (`promise` settles when the load ends, in
   * success or failure). Until then a Hair Trigger step waits, so no turn is played by the scripted reference player
   * (West) or the bootstrap Mini-Lily ranking canned lines (East) while the real model is on its way.
   */
  setModelLoading(promise, label = "the model") {
    if (!promise) {
      this._modelLoad = null;
      return;
    }
    const entry = { label: String(label || "the model"), announced: false };
    entry.promise = Promise.resolve(promise).catch(() => null).finally(() => {
      if (this._modelLoad === entry) this._modelLoad = null;
    });
    this._modelLoad = entry;
  }

  /** The player chose to start without the model that is loading: say so instead of reporting a failed load. */
  skipModelLoading() {
    if (this._modelLoad) this._modelLoad.skipped = true;
  }

  async _waitForModelLoad() {
    const load = this._modelLoad;
    if (!load || !this.engine?.isBootstrap) return;
    if (!String(this.activeMode || "").includes("hair_trigger")) return;
    if (!this.currentMatch || this.currentMatch.done) this.startArenaMatch(this.activeMode, false);
    const tr = this.currentMatch?.transcript;
    if (tr && !load.announced) {
      load.announced = true;
      tr.push({ speaker: "narrator", name: "Referee", text: `⏳ Loading ${load.label}. No turns are played until it is ready (progress is in the model pill at the top).`, delta: 0 });
    }
    this.onGameEvent?.(this._arenaSnapshot());
    // A newer load (another model picked meanwhile) replaces this one: wait for whichever is current.
    for (let i = 0; i < 8 && this._modelLoad && this.engine?.isBootstrap; i++) await this._modelLoad.promise;
    if (tr && this.currentMatch?.transcript === tr) {
      tr.push({
        speaker: "narrator",
        name: "Referee",
        text: this.engine?.isBootstrap && load.skipped
          ? "▶ Quick game, no AI model: the scripted reference player (West) against the bootstrap Mini-Lily ranking canned lines (East)."
          : this.engine?.isBootstrap
          ? `⚠️ ${load.label} did not load. Play continues with placeholders: the scripted reference player (West) and the bootstrap Mini-Lily ranking canned lines (East).`
          : `✓ ${load.label} loaded. Play starts.`,
        delta: 0,
      });
    }
    this.onGameEvent?.(this._arenaSnapshot());
  }

  /**
   * Hair Trigger with at least one human side. Model sides move on their own; a step stops as soon as an order is
   * due from a human side (or the game is over). A human order is applied only to the human side that is due, so
   * the rules' move order (first mover, then the second mover answering inside the round) is unchanged.
   */
  async _htStepWithHumans(hint, { side = null } = {}) {
    const text = String(hint || "").trim();
    const gameOver = () => Boolean(this.currentMatch?.done && this.currentMatch?.scenario?.meta?.ht?.done);
    let snap = null;
    if (text) {
      // Model turns that are due first are played before the human order is applied.
      for (let i = 0; i < 6 && !this._htAwaitingHumanSide(); i++) snap = await this._stepArenaMatchImpl("", false);
      const due = this._htAwaitingHumanSide();
      if (!due || (side && side !== due)) {
        const m = this.currentMatch;
        if (m?.transcript && due && side) {
          m.transcript.push({ speaker: "narrator", name: "Referee", text: `Order for ${side === "east" ? "East" : "West"} not applied: it is ${due === "east" ? "East" : "West"}'s turn to enter orders.`, delta: 0 });
        }
        snap = this._arenaSnapshot();
        this.onGameEvent?.(snap);
        return snap;
      }
    }
    snap = await this._stepArenaMatchImpl(text, false);
    for (let i = 0; i < 8 && !gameOver(); i++) {
      const m = this.currentMatch;
      const w = m.scenario.meta.ht;
      if (w.done) {
        // The game ended mid-round. A model side still gets its (no-op) closing turn as before; a human side is not
        // asked for an order in a finished game.
        const rest = w.first_side === "east" ? ["east", "west"] : ["west", "east"];
        if (this._htSideIsHuman(rest[m.turn] || "west")) {
          m.done = true;
          m.turn = 2;
          this.onGameEvent?.(this._arenaSnapshot());
          await this._maybeSleepAndLearn(w);
          break;
        }
      } else if (m.done) {
        // Open the next round now (its economy tick included): a model first mover then moves before the human
        // answers, and a human first mover sees the same board a model would be prompted with.
        this.startArenaMatch(m.gameKey, false);
        continue;
      }
      if (this._htAwaitingHumanSide()) break;
      snap = await this._stepArenaMatchImpl("", false);
    }
    return this._arenaSnapshot();
  }

  async _stepArenaMatchImpl(userOverrideHint = "", headless = false) {
    if (!this.currentMatch || this.currentMatch.done) {
      this.startArenaMatch(this.activeMode, false);
    }
    const m = this.currentMatch;
    const sc = m.scenario;
    const { baseKey, isCoop } = unwrapCoopMode(m.gameKey);
    const trimmedHint = String(userOverrideHint || "").trim();
    const htw = baseKey === "hair_trigger" && sc.meta?.ht ? sc.meta.ht : null;

    const humanEast = Boolean(htw && !headless && this.eastCommander === "human");
    const awaitHuman = (side) => {
      m.awaitingHumanPartner = side === "west";
      const snapH = this._arenaSnapshot();
      this.onGameEvent?.(snapH);
      return snapH;
    };

    if (htw && htw.first_side === "east") {
      // East moves first this game: East acts on the board, then West answers inside the same round.
      const humanWest = isCoop && this.coopPartner === "human" && !headless;
      if (m.turn === 0) {
        if (humanEast && !trimmedHint) return awaitHuman("east");
        const snapE = humanEast
          ? await this._htHumanEastTurn(m, sc, trimmedHint, { endsRound: false })
          : await this._htEastTurn(m, sc, baseKey, headless, humanWest ? "" : userOverrideHint, { endsRound: false, eastFirst: true });
        if (m.done || !headless) {
          if (!m.done && humanWest) return awaitHuman("west");
          return snapE;
        }
      }
      if (m.turn === 1) {
        if (humanWest && !trimmedHint) {
          m.awaitingHumanPartner = true;
          const snapH = this._arenaSnapshot();
          this.onGameEvent?.(snapH);
          return snapH;
        }
        m.awaitingHumanPartner = false;
        const wr = await this._htWestTurn(m, sc, baseKey, isCoop, headless, trimmedHint, true);
        return wr.ret || this._arenaSnapshot();
      }
      return this._arenaSnapshot();
    }

    // West moves first (classic order): Step 1 partner/West, Step 2 Lily/East.
    if (m.turn === 0) {
      const wr = await this._htWestTurn(m, sc, baseKey, isCoop, headless, trimmedHint, false);
      if (wr.ret) return wr.ret;
      if (wr.clearHint) userOverrideHint = "";
    }
    if (humanEast) {
      const eastOrder = String(userOverrideHint || "").trim();
      if (!eastOrder) return awaitHuman("east");
      return await this._htHumanEastTurn(m, sc, eastOrder, { endsRound: true });
    }
    return await this._htEastTurn(m, sc, baseKey, headless, userOverrideHint, { endsRound: true, eastFirst: false });
  }

  /**
   * A human's East order. It goes through the same parser and rules as Lily's (`executeHairTriggerSideAction`), but
   * it is not model play: no Elo, win/loss, points, RL ledger, Sleep & Learn experience, voice or avatar gesture.
   */
  async _htHumanEastTurn(m, sc, text, { endsRound }) {
    const w = sc.meta.ht;
    const labels = hairTriggerSideLabels(this._htWestCommander(m.gameKey), this.eastCommander);
    let out = executeHairTriggerSideActionMaybeAsync(w, "east", text);
    if (out && typeof out.then === "function") out = await out;
    this._htMarkHumanPlayed(w, "east");
    sc.boardExtra = { ...w, current_turn: w.round, max_turns: HT_MAX_ROUNDS };
    m.awaitingHumanPartner = false;
    m.transcript.push({ speaker: "human_east", name: labels.east.name, side: "east", human: true, text, delta: 0 });
    m.transcript.push({ speaker: "narrator", name: "Referee", text: out.verdict, delta: 0 });
    const roundClosed = endsRound || Boolean(w.done);
    m.turn = roundClosed ? 2 : 1;
    m.done = roundClosed;
    if (!this.refereeMuted) this.onSpeakEvent?.({ text: out.verdict, speaker: "narrator" });
    const snap = this._arenaSnapshot();
    this.onGameEvent?.(snap);
    if (w.done) await this._maybeSleepAndLearn(w);
    return snap;
  }

  /**
   * West's half of a Hair Trigger round (Human Commander, loaded West LLM, or the reference policy). `endsRound` =
   * West moves second this game, so this turn also closes the round. Returns { ret: snapshot|null, clearHint }.
   */
  async _htWestTurn(m, sc, baseKey, isCoop, headless, trimmedHint, endsRound) {
    let clearHint = false;
    {
      if (isCoop && this.coopPartner === "human" && !headless) {
        if (!trimmedHint) {
          m.awaitingHumanPartner = true;
          const snap = this._arenaSnapshot();
          this.onGameEvent?.(snap);
          return { ret: snap };
        }
        // Human Partner submitted their turn! Record it and immediately continue to Lily's response!
        m.awaitingHumanPartner = false;
        sc.partnerPrompt = trimmedHint;
        sc.partnerName = baseKey === "hair_trigger" ? hairTriggerSideLabels("human", this.eastCommander).west.name : "You (Human)";
        sc.partnerSpeaker = "sam";
        let westVerdict = "";
        if (baseKey === "hair_trigger" && sc.meta?.ht) {
          let r = executeHairTriggerSideActionMaybeAsync(sc.meta.ht, "west", trimmedHint);
          if (r && typeof r.then === "function") r = await r;
          westVerdict = String(r?.verdict || "");
          this._htMarkHumanPlayed(sc.meta.ht, "west");
          sc.boardExtra = { ...sc.meta.ht, current_turn: sc.meta.ht.round, max_turns: HT_MAX_ROUNDS };
        }
        const westRoundClosed = endsRound || Boolean(sc.meta?.ht?.done);
        m.turn = westRoundClosed ? 2 : 1;
        if (westRoundClosed) m.done = true;
        m.transcript.push({
          speaker: "sam",
          name: sc.partnerName,
          side: "west",
          human: true,
          text: trimmedHint,
          delta: 0,
        });
        // The rules' verdict for the human's order (model turns get theirs from the East scoring path).
        if (westVerdict) {
          m.transcript.push({ speaker: "narrator", name: "Referee", text: westVerdict, delta: 0 });
        }
        clearHint = true;
        if (westRoundClosed && !headless) {
          const snapW = this._arenaSnapshot();
          this.onGameEvent?.(snapW);
          if (sc.meta?.ht?.done) await this._maybeSleepAndLearn(sc.meta.ht);
          return { ret: snapW, clearHint };
        }
      } else {
        m.awaitingHumanPartner = false;
        let westThought = sc.partnerThought || "";
        let westScripted = false;
        const westEngine = (isCoop && this.nonTwinEngine && !this.nonTwinEngine.isBootstrap)
          ? this.nonTwinEngine
          : ((baseKey === "hair_trigger" && this.engine && !this.engine.isBootstrap) ? this.engine : null);
        if (baseKey === "hair_trigger" && sc.meta?.ht) {
          const w = sc.meta.ht;
          const westPromptMsg = formatHairTriggerPrompt(w, "west", w.last_east_text, w.last_east_action);
          let westSpoken = "";
          if (!headless && westEngine) {
            const isHeavyWestCpu = !westEngine.gpu && westEngine.paramCount >= 20_000_000;
            try {
              if (!isHeavyWestCpu && typeof westEngine.generateThoughtAndReply === "function") {
                const wStreamEntry = { speaker: sc.partnerSpeaker, name: sc.partnerName, text: "", thought: "", streaming: true, delta: 0 };
                m.transcript.push(wStreamEntry);
                this.onGameEvent?.(this._arenaSnapshot());
                let lastWestStreamUiMs = 0;
                const wReplyBudget = baseKey === "hair_trigger"
                  ? (westEngine.spec?.isHfArch ? HT_HF_REPLY_TOKENS : HT_REPLY_TOKENS)
                  : 22;
                const wGen = await westEngine.generateThoughtAndReply(
                  this._htMessages("west", westPromptMsg, westEngine),
                  {
                    conciseBudget: 16,
                    maxThoughtTokens: baseKey === "hair_trigger" ? 28 : 16,
                    maxNewTokens: wReplyBudget,
                    temperature: 0.42,
                    fullContext: baseKey === "hair_trigger",
                    onStream: ({ thought: pt, reply: pr }) => {
                      if (typeof pt === "string") wStreamEntry.thought = pt;
                      if (typeof pr === "string") wStreamEntry.text = pr;
                      const nowUi = typeof performance !== "undefined" ? performance.now() : Date.now();
                      if (nowUi - lastWestStreamUiMs >= 115) {
                        lastWestStreamUiMs = nowUi;
                        this.onGameEvent?.(this._arenaSnapshot());
                      }
                    },
                  },
                );
                const wi = m.transcript.indexOf(wStreamEntry);
                if (wi >= 0) m.transcript.splice(wi, 1);
                if (wGen?.thought) westThought = wGen.thought.trim();
                if (wGen?.reply && wGen.reply.trim()) westSpoken = wGen.reply.trim();
              } else {
                const ntLine = await westEngine.generateReply(
                  this._htMessages("west", westPromptMsg, westEngine),
                  { maxNewTokens: westEngine.spec?.isHfArch ? HT_HF_REPLY_TOKENS : (isHeavyWestCpu ? 16 : HT_REPLY_TOKENS), temperature: 0.48, skipCaptureProbe: isHeavyWestCpu, fullContext: baseKey === "hair_trigger" },
                );
                if (ntLine && ntLine.trim()) westSpoken = ntLine.trim();
              }
            } catch (err) {
              westSpoken = "";
              m.transcript.push({
                speaker: "narrator",
                name: "Referee",
                text: `West model call failed: ${String(err?.message || err)}. No order was invented for this turn.`,
                delta: 0,
              });
            }
          } else {
            // Headless or bootstrap scratch model: West selects its own state-grounded spoken order
            westSpoken = selectStateAwareHairTriggerAction(w, "west");
            westScripted = true;
          }
          // West's spoken words DIRECTLY drive West's physical action on the board!
          sc.partnerPrompt = westSpoken;
          w._next_commander_source = westScripted ? "scripted_reference" : "llm";
          { const r = executeHairTriggerSideActionMaybeAsync(w, "west", westSpoken); if (r && typeof r.then === "function") await r; }
          w._next_commander_source = null;
          sc.boardExtra = { ...w, current_turn: w.round, max_turns: HT_MAX_ROUNDS };
        } else if (!headless && westEngine && (baseKey === "sam_and_lily" || baseKey === "whisper_chess")) {
          const isHeavyWestCpu = !westEngine.gpu && westEngine.paramCount >= 20_000_000;
          try {
            const ntLine = await westEngine.generateReply(
              [{ role: "user", content: sc.partnerPrompt }],
              { maxNewTokens: isHeavyWestCpu ? 16 : 24, temperature: 0.48, skipCaptureProbe: isHeavyWestCpu },
            );
            if (ntLine && ntLine.trim()) sc.partnerPrompt = ntLine.trim();
          } catch {}
        }
        m.turn = endsRound ? 2 : 1;
        if (endsRound) m.done = true;
        m.transcript.push({
          speaker: sc.partnerSpeaker,
          // No West model loaded (bootstrap): the order came from the hand-written reference player, so say so.
          name: westScripted && !headless ? `${sc.partnerName} ${HT_WEST_SCRIPTED_TAG}` : sc.partnerName,
          scripted: westScripted || undefined,
          text: sc.partnerPrompt,
          thought: westThought || undefined,
          delta: 0,
        });
        if (m.transcript.length > 120) m.transcript.splice(0, m.transcript.length - 120);
        if (!headless) {
          if (westThought) {
            this.onThoughtEvent?.({ active: true, text: westThought, durationMs: 4200, side: "west" });
          }
          this.onSpeakEvent?.({ text: sc.partnerPrompt, speaker: sc.partnerSpeaker });
          const snap = this._arenaSnapshot();
          this.onGameEvent?.(snap);
          if (endsRound && sc.meta?.ht?.done) await this._maybeSleepAndLearn(sc.meta.ht);
          return { ret: snap };
        }
      }
    }
    if (endsRound) {
      const snap = this._arenaSnapshot();
      if (!headless) this.onGameEvent?.(snap);
      return { ret: snap, clearHint };
    }
    return { ret: null, clearHint };
  }

  /**
   * East's (Lily's) half of a Hair Trigger round. `endsRound` = East moves second (the classic order) and closes the
   * round; `eastFirst` = East moves first this game, so its prompt reports West's action from the previous round.
   */
  async _htEastTurn(m, sc, baseKey, headless, userOverrideHint, { endsRound, eastFirst }) {
    // Lily responds (receiving FULL live board state + West's real move/message!)
    const eastPromptForLily = (baseKey === "hair_trigger" && sc.meta?.ht)
      ? (eastFirst
        // East moves first: the opponent's last action is West's action from the previous round ("init" in round 1).
        ? formatHairTriggerPrompt(sc.meta.ht, "east", sc.meta.ht.last_west_text, sc.meta.ht.last_west_action)
        : formatHairTriggerPrompt(sc.meta.ht, "east", sc.partnerPrompt, sc.meta.ht.last_west_action))
      : sc.partnerPrompt;
    let lilyText = String(userOverrideHint || "").trim();
    if (!lilyText && headless && baseKey === "hair_trigger" && sc.meta?.ht && typeof this.htEastPolicy === "function") {
      lilyText = String(this.htEastPolicy(sc.meta.ht) || "");
    }
    let lilyThought = "";
    let eastPlaceholder = false;
    if (!lilyText) {
      if (headless) {
        const picked = this.engine.scoreCandidateOptions(eastPromptForLily, sc.candidates, 0.35);
        lilyText = picked.bestOption;
      } else if (this.engine.isBootstrap) {
        // No real model loaded: the tiny bootstrap Mini-Lily only ranks pre-written candidate lines. Labelled below.
        const picked = this.engine.scoreCandidateOptions(eastPromptForLily, sc.candidates, 0.25);
        lilyText = picked.bestOption;
        eastPlaceholder = true;
      } else {
        // Real loaded `.npz` checkpoint (`!isBootstrap`): two-stage causal Chain-of-Thought -> spoken order!
        const isHeavyCpuFallback = !this.engine.gpu && !this.engine._workerHasGpu && !this.engine._worker && this.engine.paramCount >= 20_000_000;
        const bBudget = baseKey === "sam_and_lily" ? 0 : (CONCISE_WORD_BUDGETS[baseKey] ?? 10);
        const eReplyBudget = baseKey === "hair_trigger"
          ? (this.engine.spec?.isHfArch ? HT_HF_REPLY_TOKENS : HT_REPLY_TOKENS)
          : 24;
        if (isHeavyCpuFallback) {
          lilyThought = "";
          try {
            lilyText = await this.engine.generateReply(
              this._htMessages("east", eastPromptForLily, this.engine),
              { maxNewTokens: baseKey === "hair_trigger" ? eReplyBudget : 16, temperature: 0.34, skipCaptureProbe: true, fullContext: baseKey === "hair_trigger" },
            );
          } catch (err) {
            lilyText = "";
            m.transcript.push({
              speaker: "narrator",
              name: "Referee",
              text: `East model call failed: ${String(err?.message || err)}. No order was invented for this turn.`,
              delta: 0,
            });
          }
        } else {
          const eStreamEntry = { speaker: "lily", name: "Lily", text: "", thought: "", streaming: true, delta: 0 };
          m.transcript.push(eStreamEntry);
          this.onGameEvent?.(this._arenaSnapshot());
          let lastEastStreamUiMs = 0;
          try {
            const gen = await this.engine.generateThoughtAndReply(
              this._htMessages("east", eastPromptForLily, this.engine),
              {
                conciseBudget: bBudget,
                maxThoughtTokens: baseKey === "hair_trigger" ? 28 : 16,
                maxNewTokens: eReplyBudget,
                temperature: 0.34,
                fullContext: baseKey === "hair_trigger",
                onStream: ({ thought: pt, reply: pr }) => {
                  if (typeof pt === "string") eStreamEntry.thought = pt;
                  if (typeof pr === "string") eStreamEntry.text = pr;
                  const nowUi = typeof performance !== "undefined" ? performance.now() : Date.now();
                  if (nowUi - lastEastStreamUiMs >= 115) {
                    lastEastStreamUiMs = nowUi;
                    this.onGameEvent?.(this._arenaSnapshot());
                  }
                },
              },
            );
            lilyThought = gen.thought;
            lilyText = gen.reply;
          } catch (err) {
            lilyThought = "";
            lilyText = "";
            m.transcript.push({
              speaker: "narrator",
              name: "Referee",
              text: `East model call failed: ${String(err?.message || err)}. No order was invented for this turn.`,
              delta: 0,
            });
          }
          const ei = m.transcript.indexOf(eStreamEntry);
          if (ei >= 0) m.transcript.splice(ei, 1);
        }
      }
    }

    if (baseKey === "hair_trigger" && sc.meta?.ht && String(lilyText || "").trim() && /[A-Za-z0-9]/.test(String(lilyText))) {
      // Run any 30-50 ms argmin solve in the aim worker before scoring, so it never blocks the render thread.
      const hpEdgeBefore = (sc.meta.ht.lily_hp ?? 0) - (sc.meta.ht.twin_hp ?? 0);
      sc.meta.ht._next_commander_source = Boolean(String(userOverrideHint || "").trim())
        ? "human"
        : (eastPlaceholder ? "bootstrap_ranker" : "llm");
      let eastOut = executeHairTriggerSideActionMaybeAsync(sc.meta.ht, "east", String(lilyText).trim());
      if (eastOut && typeof eastOut.then === "function") eastOut = await eastOut;
      sc.meta.ht._next_commander_source = null;
      sc._precomputedEastOut = eastOut;
      // Sleep & Learn experience buffer: what Lily saw, what she said, and how the HP edge moved.
      if (!headless && !userOverrideHint) {
        if (!Array.isArray(this._htExperience)) this._htExperience = [];
        const hpEdgeAfter = (sc.meta.ht.lily_hp ?? 0) - (sc.meta.ht.twin_hp ?? 0);
        this._htExperience.push({ prompt: eastPromptForLily, action: String(lilyText).trim(), dHp: hpEdgeAfter - hpEdgeBefore });
        if (this._htExperience.length > 64) this._htExperience.shift();
      }
    }
    const res = this._scoreUtterance(m.gameKey, sc, lilyText);
    // A typed order put on East while Lily commands it (Quick coach / HUD buttons) is a human's order, not Lily's: it
    // goes through the same rules, but is labelled as typed and kept out of Elo, win/loss, points and the RL ledger.
    const typedEast = baseKey === "hair_trigger" && !headless && Boolean(String(userOverrideHint || "").trim());
    if (typedEast) this._htMarkHumanPlayed(sc.meta?.ht, "east");
    const exw = computeExtraWordPenalty(m.gameKey, lilyText);
    let rawWithVerbosity = res.rawDelta;
    let rawVerdict = res.verdict;
    if (!res.isSilence && exw.penalty > 0) {
      rawWithVerbosity -= exw.penalty;
      rawVerdict = `${rawVerdict} (-${exw.penalty} extra-word penalty: ${exw.wordCount} words > ${exw.budget} concise limit)`;
    }
    const eloBefore = this._eloOf(m.gameKey);
    const basePScale = skillEloPenaltyScale(eloBefore);
    // Enforce >= 50% penalty even below 1050 Elo when rambling (>= 4 extra-word penalty) so keyword-stuffing never games the eval!
    const pScale = res.isSilence ? 1.0 : (exw.penalty >= 4 ? Math.max(0.5, basePScale) : basePScale);
    let effDelta;
    if (!res.isSilence && rawWithVerbosity < 0) {
      const cons = exw.penalty === 0 ? computeConsolationBonus(m.gameKey, lilyText) : { bonus: 0, reasons: [] };
      if (cons.bonus > 0) {
        rawVerdict = `${rawVerdict} [🎁 Consolation (${cons.reasons.join(", ")}): +${cons.bonus} pts]`;
        effDelta = pScale <= 0.0 ? cons.bonus : Math.round((rawWithVerbosity + cons.bonus) * pScale);
      } else {
        effDelta = Math.round(rawWithVerbosity * pScale);
      }
    } else {
      effDelta = rawWithVerbosity < 0 ? Math.round(rawWithVerbosity * pScale) : rawWithVerbosity;
    }
    const cleanWin = Boolean(res.won && effDelta > 0);
    const eloAfter = typedEast ? eloBefore : this._updateElo(m.gameKey, cleanWin, res.partial && effDelta >= 0);
    if (!typedEast) this._recordModeOutcome(m.gameKey, cleanWin);

    let verdictNote = rawVerdict;
    if (rawWithVerbosity < 0 && !res.isSilence && pScale < 0.999) {
      verdictNote = `🌱 ${skillEloLabel(eloBefore)} (${effDelta} of ${rawWithVerbosity} pts): ${rawVerdict}`;
    }

    const eastDisplayName = (m.gameKey === "hair_trigger" || m.gameKey === "coop_hair_trigger") ? "East" : "Lily";
    m.transcript.push(typedEast
      ? { speaker: "human_east", name: "Typed order (East, not Lily)", side: "east", human: true, typed: true, text: lilyText, delta: 0 }
      : (eastPlaceholder
        ? { speaker: "lily", name: `${eastDisplayName} ${HT_EAST_PLACEHOLDER_TAG}`, placeholder: true, text: lilyText, delta: effDelta }
        : { speaker: "lily", name: eastDisplayName, text: lilyText, thought: lilyThought || undefined, delta: effDelta }));
    m.transcript.push({ speaker: "narrator", name: "Referee", text: verdictNote, delta: 0 });
    if (m.transcript.length > 120) m.transcript.splice(0, m.transcript.length - 120);
    // West-first: East closes the round. East-first: the round stays open for West unless East's action ended the game.
    const roundClosed = endsRound || Boolean(sc.meta?.ht?.done);
    m.turn = roundClosed ? 2 : 1;
    m.done = roundClosed;

    if (!typedEast) {
      this.stats.episodes_zipped += 1;
      if (cleanWin) this.stats.wins += 1;
      else this.stats.losses += 1;
      if (effDelta < 0) this.stats.penalties += 1;
      this.stats.net_points = Number((this.stats.net_points + effDelta).toFixed(1));
      this.stats.score_points = this.stats.net_points;
      this.stats.skill_elo = eloAfter;
      this.stats.skill_tier = skillEloLabel(eloAfter);
    }

    const factor = effDelta > 0 ? 1.24 : (effDelta < 0 ? 0.72 : 1.0);
    const _tOp = (label, fn) => {
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      try { return fn(); } finally {
        const ms = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
        if (ms > 100 && typeof window !== "undefined") {
          window.__htSlowOps = window.__htSlowOps || [];
          window.__htSlowOps.push({ label, ms: Math.round(ms), at: Math.round(t0) });
          if (window.__htSlowOps.length > 40) window.__htSlowOps.shift();
          console.warn(`[hair-trigger] slow main-thread op: ${label} took ${Math.round(ms)} ms`);
        }
      }
    };
    if (baseKey === "simon_says_body" && typeof this.engine.trainMotorHead === "function") {
      const targetMotor = sc.expectedGesture || "hold_still";
      this.engine.trainMotorHead(targetMotor, Math.max(1.0, Math.abs(effDelta || 4)), sc.partnerPrompt);
    }
    // No live online weight mutation on hair_trigger turns (same as the localhost server): it ran a CPU
    // backward pass over out0.Wo + ffn.W2 on the render thread every turn and its per-move reward is not
    // aligned with winning anyway.
    if (baseKey === "hair_trigger") {
      if (effDelta !== 0 && !typedEast) this.engine.recordRlLedgerStep(effDelta, factor, `${m.gameKey}`);
    } else if (!headless || (this.stats.episodes_zipped % 8 === 0 && effDelta !== 0)) {
      _tOp("applyRewardWeightUpdate", () => this.engine.applyRewardWeightUpdate({
        reward: effDelta,
        actionText: lilyText,
        targetText: effDelta <= 0 ? sc.targetUtterance : "",
        factor,
      }));
    } else if (effDelta !== 0) {
      this.engine.recordRlLedgerStep(effDelta, factor, `${m.gameKey}`);
    }

    if (!headless) {
      // On non-Simon arena games, also let Lily's premotor readout express natural head/arm gestures!
      if (!typedEast && baseKey !== "simon_says_body" && typeof this.engine.predictMotorGesture === "function") {
        const mp = _tOp("predictMotorGesture", () => this.engine.predictMotorGesture(lilyText));
        if (mp && mp.prob >= 0.22 && mp.gesture !== "hold_still" && mp.gesture !== "close_eyes") {
          this._emitGestureBody(mp.gesture, effDelta >= 0 ? { joy: 0.72, curiosity: 0.45 } : { curiosity: 0.62 }, effDelta >= 0 ? "joy" : "curiosity");
        }
      }
      if (!typedEast) this.onSpeakEvent?.({ text: lilyText, speaker: "lily" });
      if (!this.refereeMuted) this.onSpeakEvent?.({ text: verdictNote, speaker: "narrator" });
      const snap = this._arenaSnapshot(effDelta);
      _tOp("onGameEvent (final)", () => this.onGameEvent?.(snap));
      _tOp("getMechInterp+onMechEvent", () => this.onMechEvent?.(this.engine.getMechInterp()));
      if (baseKey === "hair_trigger" && sc.meta?.ht?.done) await this._maybeSleepAndLearn(sc.meta.ht);
      return snap;
    }
    return this._arenaSnapshot(effDelta);
  }

  /** In-context learning after each match (opt-in, Settings); localStorage `ht_icl_after_match` = "1". */
  _iclEnabled() {
    if (typeof this.iclEnabled === "boolean") return this.iclEnabled;
    try { return typeof localStorage !== "undefined" && localStorage.getItem("ht_icl_after_match") === "1"; } catch { return false; }
  }

  /**
   * Messages for a Hair Trigger turn:
   *   - Optional user-configured `this.systemPrompt`, OR automatic `HT_COMMANDER_SYSTEM_PROMPT` when running an
   *     instruction-tuned Hugging Face model (`eng.spec.isHfArch === true`, e.g. SmolVLM-256M-Instruct) unless the user
   *     explicitly opted into blank raw-board mode (`this.systemPromptForceBlank === true`).
   *   - Fine-tuned `Hair Trigger Lily 85M` (`isHfArch === false`) gets no default system prompt unless the user sets one,
   *     preserving its exact raw-board SFT distribution.
   *   - Followed by recent match recaps (when ICL is on) and the live board prompt.
   */
  _htMessages(side, prompt, eng = this.engine) {
    const recaps = this._iclEnabled() ? ((this._htRecaps && this._htRecaps[side]) || []) : [];
    const customSys = String(this.systemPrompt || "").trim();
    const isHf = Boolean(eng?.spec?.isHfArch);
    const effSys = customSys
      ? customSys
      : (!this.systemPromptForceBlank && isHf ? HT_COMMANDER_SYSTEM_PROMPT : "");
    // Fine-tuned Lily 85M was trained on `Reply [ACTION: name], name in: ...`; general-purpose small VLMs (SmolVLM-256M)
    // can copy literal `name` from `[ACTION: name]`, so rephrase the trailing choice list clearly for `isHfArch` models.
    const userContent = isHf
      ? String(prompt).replace(/Reply \[ACTION: name\], name in: ([^.]+)\.$/, (_m, rawList) => {
          const choices = rawList.trim().split(/\s+/);
          const ex = choices.includes("fire") ? "fire" : (choices[0] || "harvest");
          return `Valid actions: ${choices.join(", ")}. Pick ONE affordable action from Valid actions and end your reply with its tag, e.g. [ACTION: ${ex}] (never output literal "name").`;
        })
      : prompt;
    return [
      ...(effSys ? [{ role: "system", content: effSys }] : []),
      ...recaps.map((t) => ({ role: "user", content: t })),
      { role: "user", content: userContent },
    ];
  }

  _recordMatchRecaps(w) {
    if (!this._iclEnabled() || !w || !w.done || w._recapsRecorded) return;
    w._recapsRecorded = true;
    this._htRecaps = this._htRecaps || { west: [], east: [] };
    for (const side of ["west", "east"]) {
      // A recap says "You: <orders>". If a human gave any of this side's orders, it would hand a person's play to a
      // simulation agent as its own, so no recap is recorded for that side.
      if (w.human_sides?.[side]) continue;
      const t = hairTriggerMatchRecap(w, side, { tokenizer: this.engine?.tokenizer || null });
      this._htRecaps[side] = [...this._htRecaps[side], t].slice(-HT_ICL.maxRecaps);
    }
  }

  /** Sleep & Learn is opt-in (Settings → Neural Compute); stored as localStorage `ht_sleep_learn` = "1". */
  _sleepLearnEnabled() {
    if (typeof this.sleepLearnEnabled === "boolean") return this.sleepLearnEnabled;
    try { return typeof localStorage !== "undefined" && localStorage.getItem("ht_sleep_learn") === "1"; } catch { return false; }
  }

  /**
   * Sleep & Learn: after a Hair Trigger match ends, run one batched, outcome-rewarded update over Lily's turns
   * from that match. The update runs where the live weights are (the LLM Web Worker), so the 3D view keeps
   * rendering; turns pause because this step stays in flight. Reward per turn = 10 x match result (+1 win,
   * -1 loss, 0 draw) + 0.2 x change in HP edge on that turn. Bounded by the trust ball around the checkpoint;
   * Rollback (Tools) restores it. Experimental: its effect on win rate has not been measured.
   */
  async _maybeSleepAndLearn(w) {
    this._recordMatchRecaps(w);
    const exps = Array.isArray(this._htExperience) ? this._htExperience : [];
    this._htExperience = [];
    if (!exps.length || !this._sleepLearnEnabled()) return null;
    // Any human-given East order in this match (Human East, or a typed order put on East): the outcome is not Lily's.
    if (w.human_sides?.east) {
      const m0 = this.currentMatch;
      if (m0?.transcript) m0.transcript.push({ speaker: "narrator", name: "Referee", text: "😴 Sleep & Learn skipped: a human gave some of East's orders in this match.", delta: 0 });
      return null;
    }
    if (this.engine.isBootstrap || typeof this.engine.learnFromExperiences !== "function") return null;
    const outcome = w.winner === "east" ? 1 : (w.winner === "west" ? -1 : 0);
    const batch = exps.map((e) => ({ prompt: e.prompt, action: e.action, reward: 10 * outcome + 0.2 * (e.dHp || 0) }));
    const resultWord = outcome > 0 ? "won" : (outcome < 0 ? "lost" : "drew");
    const m = this.currentMatch;
    const startText = `😴 Lily is learning from the last match (${resultWord}, ${batch.length} turns)…`;
    this.sleepLearnActive = true;
    this.onThoughtEvent?.({ active: true, text: startText, durationMs: 60000 });
    if (m?.transcript) m.transcript.push({ speaker: "narrator", name: "Referee", text: startText, delta: 0 });
    this.onGameEvent?.(this._arenaSnapshot());
    let out = null;
    try {
      out = await this.engine.learnFromExperiences(batch, {
        onProgress: ({ done, total }) => {
          this.onThoughtEvent?.({ active: true, text: `😴 Lily is learning from the last match… ${done}/${total}`, durationMs: 60000 });
        },
      });
    } catch (e) {
      out = { ok: false, error: String(e?.message || e) };
    }
    this.sleepLearnActive = false;
    const doneText = out?.ok
      ? `🌅 Lily woke up: ${out.steps} update steps from a match she ${resultWord} (total updates ${out.updateCount ?? "?"}). Rollback in 🛠 Tools undoes it.`
      : `⚠️ Sleep & Learn failed: ${out?.error || "unknown error"}`;
    this.onThoughtEvent?.({ active: false, text: doneText, durationMs: 3000 });
    if (m?.transcript) m.transcript.push({ speaker: "narrator", name: "Referee", text: doneText, delta: 0 });
    if (out?.lastMech) this.onMechEvent?.(out.lastMech);
    this.onGameEvent?.(this._arenaSnapshot());
    return out;
  }

  async turboZipArena(episodes = 100, gameKey = this.activeMode) {
    this.activeMode = gameKey;
    const n = Math.max(1, Math.min(1_000_000, Number(episodes || 100)));
    const t0 = performance.now();
    const winners = [];

    // Run in responsive time-sliced chunks so large browser Zips (e.g. 5,000+) keep 60fps UI & pop-ups alive!
    const chunkSz = 250;
    for (let done = 0; done < n; done += chunkSz) {
      const lim = Math.min(n, done + chunkSz);
      for (let i = done; i < lim; i++) {
        this.startArenaMatch(gameKey, false);
        const snap = await this.stepArenaMatch("", true);
        if ((snap.score_delta || 0) > 0 && winners.length < 6) {
          const sc = this.currentMatch.scenario;
          winners.push(`"${sc.partnerPrompt}" said Sam.\n"${sc.targetUtterance}" said Lily.`);
        }
      }
      if (lim < n) await new Promise((r) => setTimeout(r, 0));
    }

    const dtSec = Math.max(0.0005, (performance.now() - t0) / 1000.0);
    this.stats.last_batch_games_per_sec = Number((n / dtSec).toFixed(1));

    if (winners.length) {
      await this.engine.forceSleepConsolidate({
        sleep: true,
        evictedText: winners.join("\n"),
        reason: `turbo_zip_${gameKey}`,
        flushKv: false,
      });
      this.engine.sleeping = false;
    }

    const finalSnap = this._arenaSnapshot();
    finalSnap.lastTurboSummary = `⚡ Zipped ${n} ${gameKey} episodes in ${(dtSec * 1000).toFixed(0)} ms (${this.stats.last_batch_games_per_sec} games/sec)`;
    this.onGameEvent?.(finalSnap);
    this.onMechEvent?.(this.engine.getMechInterp());
    return finalSnap;
  }

  setAutoPlay(enabled) {
    if (this.autoTimer) { clearTimeout(this.autoTimer); clearInterval(this.autoTimer); this.autoTimer = null; }
    this._autoPlayEnabled = Boolean(enabled);
    if (this.currentMatch) this.currentMatch.autoPlay = Boolean(enabled);
    const scheduleNextAutoTick = (delayMs = 2600) => {
      if (!this._autoPlayEnabled) return;
      this.autoTimer = setTimeout(async () => {
        if (!this._autoPlayEnabled) return;
        try {
          if (this.activeMode === "zork") {
            if (!this._zorkStepInFlight) {
              this._zorkStepInFlight = true;
              try { await this.stepZork(); } finally { this._zorkStepInFlight = false; }
            }
          } else if (!this.activeMode.startsWith("corpus_") && this.activeMode !== "chat") {
            await this.stepArenaMatch();
          }
        } catch (err) {
          console.warn("[autoPlay] step error:", err);
        }
        // Sequential post-completion scheduling guarantees slow CPU-f32 turns NEVER overlap or starve the main UI thread!
        if (this._autoPlayEnabled) {
          const isHt = String(this.activeMode || "").includes("hair_trigger");
          const nextDelay = isHt ? 6500 : ((!this.engine.gpu && this.engine.paramCount >= 20_000_000) ? 1400 : 2600);
          scheduleNextAutoTick(nextDelay);
        }
      }, delayMs);
    };
    if (enabled) {
      // Yield 120ms before the very first auto-play turn so the browser immediately paints the dismissed Start Card and 3D scene!
      scheduleNextAutoTick(120);
    }
    const st = this.getState();
    this.onGameEvent?.(st);
    return st;
  }

  _arenaSnapshot(scoreDelta = 0) {
    const m = this.currentMatch;
    const sc = m.scenario;
    const { baseKey, isCoop } = unwrapCoopMode(m.gameKey);
    const twinCmp = this._buildTwinComparison(m.gameKey);
    const isHt = baseKey === "hair_trigger" && Boolean(sc.meta?.ht);
    // Hair Trigger: derived from who commands each side and whose order is due. Other co-op games: the stored flag.
    const awaitingHumanSide = isHt ? this._htAwaitingHumanSide() : null;
    const awaitingHuman = isHt
      ? awaitingHumanSide === "west"
      : Boolean(m.awaitingHumanPartner && !m.done && m.turn === 0);
    const sideLabels = isHt ? hairTriggerSideLabels(this._htWestCommander(m.gameKey), this.eastCommander) : null;
    const humanCands = [sc.partnerPrompt, ...(sc.candidates || []).slice(0, 2)].filter(Boolean);
    const shortCkpt = (eng, fallback) => {
      if (!eng || eng.isBootstrap) return fallback;
      return String(eng.checkpointName || fallback)
        .split("/").pop()
        .replace(/\.(?:sel\.npz|npz|safetensors)$/i, "");
    };
    const westModelLabel = this._htSideIsHuman("west", m.gameKey)
      ? "Human"
      : (isCoop
          ? shortCkpt(this.nonTwinEngine, "Scripted Ref")
          : shortCkpt(this.engine, "Scripted Ref"));
    const eastModelLabel = this._htSideIsHuman("east", m.gameKey)
      ? "Human"
      : shortCkpt(this.engine, "1.9M Ranker");
    return {
      ok: true,
      gameKind: "arena",
      gameKey: m.gameKey,
      baseGameKey: baseKey,
      isCoop,
      coopPartner: this.coopPartner,
      awaitingHumanPartner: awaitingHuman,
      awaitingHumanSide,
      eastCommander: this.eastCommander,
      // Set while the default model is still loading: model turns wait (see setModelLoading), the UI says so.
      modelLoading: this._modelLoad ? this._modelLoad.label : null,
      currentSide: isHt ? this._htPendingSide() : null,
      currentPlayer: m.done ? "done" : (m.turn === 0 ? "sam" : "lily"),
      candidates: awaitingHuman ? humanCands : (sc.candidates || []),
      active: true,
      done: m.done,
      autoPlay: Boolean(m.autoPlay),
      moves: m.turn,
      score: Math.round(this.stats.net_points),
      score_delta: scoreDelta,
      board: {
        ...(sc.boardExtra || {}),
        // population / unit cap / city unrest, derived from the rules state (HT_POP) for the HUD
        ...(isHt && sc.meta?.ht ? { population: hairTriggerPopulationSummary(sc.meta.ht) } : {}),
        ...(isHt ? this._htCommanderBoard(sc.meta.ht) : {}),
        ...(isHt ? this._htRealtimeBoard(sc.meta.ht) : {}),
        west_model_label: westModelLabel,
        east_model_label: eastModelLabel,
        is_coop: isCoop,
        coop_partner: this.coopPartner,
        base_game_key: baseKey,
        awaiting_human_partner: awaitingHuman,
        awaiting_human_side: awaitingHumanSide,
        west_commander: isHt ? this._htWestCommander(m.gameKey) : null,
        east_commander: isHt ? this.eastCommander : null,
        side_labels: sideLabels,
        twin_comparison: twinCmp,
        mode: `${sc.title} · ${this.stats.skill_tier}`,
        roles: sideLabels
          ? `${sideLabels.matchup}${this.eastCommander === "human" ? " · East is human: its turns are not in Lily's Elo or win rate" : ` · ${twinCmp.summary}`}`
          : `${sc.partnerName} <-> Lily (${this.engine.personaTitle()}) · ${twinCmp.summary}`,
        row1_label: sc.row1[0],
        row1_val: sc.row1[1],
        row2_label: sc.row2[0],
        row2_val: sc.row2[1],
        row3_label: isCoop ? "📊 Twin vs Non-Twin:" : sc.row3[0],
        row3_val: isCoop ? twinCmp.summary : sc.row3[1],
        skill_elo: this.stats.skill_elo,
        skill_tier: this.stats.skill_tier,
        posture: this.bodyPostureDesc,
      },
      transcript: m.transcript,
      historyTranscript: [...(this.arenaHistoryByMode[m.gameKey] || []), ...m.transcript],
      stats: { ...this.stats },
    };
  }

  // =========================================================================
  // In-Browser Zork I & Timed Study Corpora + Train All
  // =========================================================================

  _freshZorkState() {
    const startDesc = ZORK_WORLD["West of House"].desc;
    const startCands = Object.keys(ZORK_WORLD["West of House"].moves);
    return {
      gameKind: "zork",
      gameKey: "zork",
      active: true,
      autoPlay: false,
      autoPlaying: false,
      thinking: false,
      room: "West of House",
      score: 0,
      netScore: 0,
      totalPenalties: 0,
      maxScore: 350,
      moves: 0,
      inventory: [],
      roomObjects: ["small mailbox"],
      visitedRooms: ["West of House"],
      candidates: startCands,
      windowOpen: false,
      board: {
        mode: "🗡 MIT Zork I (In-Browser Z-World)",
        roles: "Zork Dungeon Master <-> Lily",
        row1_label: "📍 Location:",
        row1_val: "West of House",
        row2_label: "🎒 Inventory:",
        row2_val: "(empty)",
        row3_label: "🏆 Zork Score:",
        row3_val: "0 pts · 0 moves",
      },
      entries: [
        {
          turn: 0,
          room: "West of House",
          score: 0,
          netScore: 0,
          moves: 0,
          scoreDelta: 0,
          penaltyDelta: 0,
          zorkText: startDesc,
        },
      ],
      transcript: [
        { speaker: "narrator", name: "Zork DM", text: startDesc, delta: 0 },
      ],
      stats: { ...this.stats },
    };
  }

  async stepZork(hintCmd = "", headless = false) {
    const z = this.zorkState;
    const roomObj = ZORK_WORLD[z.room] || ZORK_WORLD["West of House"];
    const validCmds = Object.keys(roomObj.moves);
    let cmd = String(hintCmd || "").trim().toLowerCase();
    let lilyThought = "";
    let lilySpeech = "";
    if (!headless && !this.engine.isBootstrap && typeof this.engine.generateThoughtAndReply === "function") {
      const zPrompt = `We are playing Zork in ${z.room}: "${roomObj.desc}".${cmd ? ` Hint: "${cmd}".` : ""} Moves: ${validCmds.join(", ")}. Tell me what move we should try next!`;
      const gen = await this.engine.generateThoughtAndReply(
        [{ role: "user", content: zPrompt }],
        { conciseBudget: 12, maxThoughtTokens: 22, maxNewTokens: 28, temperature: 0.38 },
      );
      lilyThought = gen.thought;
      lilySpeech = gen.reply;
    }
    if (!cmd) {
      const cue = lilySpeech ? `${roomObj.desc} ${lilySpeech}` : roomObj.desc;
      const picked = this.engine.scoreCandidateOptions(cue, validCmds, 0.30);
      cmd = picked.bestOption || validCmds[0];
    }
    if (!headless && this.engine.isBootstrap) {
      lilySpeech = `Let's try "${cmd}"!`;
      if (this.engine.cotEnabled) {
        lilyThought = `Room: ${z.room} -> best candidate command from [${validCmds.join(", ")}] is "${cmd}".`;
      }
    } else if (!lilySpeech) {
      lilySpeech = cmd;
    }

    const outcome = roomObj.moves[cmd];
    z.moves += 1;
    let delta = -1;
    let dmReply = "You can't go that way.";
    if (outcome) {
      z.room = outcome.room;
      delta = outcome.delta || 0;
      z.score += Math.max(0, delta);
      if (outcome.item && !z.inventory.includes(outcome.item)) z.inventory.push(outcome.item);
      if (outcome.flag) z[outcome.flag] = true;
      dmReply = outcome.out;
    }
    if (delta < 0) z.totalPenalties = (z.totalPenalties || 0) + delta;
    z.netScore = (z.score || 0) + (z.totalPenalties || 0);
    if (!z.visitedRooms.includes(z.room)) z.visitedRooms.push(z.room);
    const nextRoomObj = ZORK_WORLD[z.room] || ZORK_WORLD["West of House"];
    z.candidates = Object.keys(nextRoomObj.moves);

    z.board.row1_val = z.room;
    z.board.row2_val = z.inventory.length ? z.inventory.join(", ") : "(empty)";
    z.board.row3_val = `${z.score} pts · ${z.moves} moves`;
    z.entries.push({
      turn: z.moves,
      room: z.room,
      score: z.score,
      netScore: z.netScore,
      moves: z.moves,
      scoreDelta: delta > 0 ? delta : 0,
      penaltyDelta: delta < 0 ? delta : 0,
      penaltyReason: delta < 0 ? "blocked move" : undefined,
      zorkText: dmReply,
      lilySpeech,
      thought: lilyThought || undefined,
      command: cmd,
      userHint: hintCmd || undefined,
    });
    if (z.entries.length > 50) z.entries.splice(0, z.entries.length - 50);
    z.transcript.push({ speaker: "lily", name: "Lily", text: lilySpeech, thought: lilyThought || undefined, delta });
    z.transcript.push({ speaker: "narrator", name: "Zork DM", text: dmReply, delta: 0 });
    if (z.transcript.length > 36) z.transcript.splice(0, z.transcript.length - 36);

    this.stats.net_points = Number((this.stats.net_points + delta).toFixed(1));
    if (!headless) {
      this.engine.applyRewardWeightUpdate({ reward: delta, actionText: cmd });
      this.onSpeakEvent?.({ text: lilySpeech, speaker: "lily" });
      if (!this.refereeMuted) this.onSpeakEvent?.({ text: dmReply, speaker: "narrator" });
      this.onGameEvent?.(z);
      this.onMechEvent?.(this.engine.getMechInterp());
    }
    return z;
  }

  async turboZipZork(steps = 20) {
    const n = Math.max(1, Math.min(5000, Number(steps || 20)));
    for (let i = 0; i < n; i++) await this.stepZork("", true);
    this.zorkState.lastTurboSummary = `Zipped ${n} Zork moves in browser`;
    this.onGameEvent?.(this.zorkState);
    this.onMechEvent?.(this.engine.getMechInterp());
    return this.zorkState;
  }

  _freshCorpusState(corpusKey) {
    return {
      gameKind: "corpus",
      gameKey: corpusKey,
      active: true,
      training: false,
      includeCode: this.engine.includeCode,
      passagesTrained: 0,
      board: {
        mode: `📚 ${corpusKey} (In-Browser Associative Study)`,
        roles: `Local Study Corpus -> ${this.engine.personaTitle()}`,
        row1_label: "📖 Active Corpus:",
        row1_val: corpusKey,
        row2_label: "📉 Last Sleep NLL:",
        row2_val: "Ready",
        row3_label: "✅ Passages Distilled:",
        row3_val: "0 passages",
      },
      transcript: [
        { speaker: "narrator", name: "Corpus Study", text: `Ready to distill ${corpusKey} directly into browser weights.`, delta: 0 },
      ],
      stats: { ...this.stats },
    };
  }

  async stepCorpusPassage(corpusKey = this.activeMode) {
    if (this.corpusState.gameKey !== corpusKey) this.corpusState = this._freshCorpusState(corpusKey);
    const pool = BUILTIN_CORPORA[corpusKey] || BUILTIN_CORPORA.corpus_blended;
    const passage = pool[this.corpusState.passagesTrained % pool.length];
    const res = await this.engine.forceSleepConsolidate({
      sleep: true,
      evictedText: passage,
      reason: `corpus_${corpusKey}`,
      flushKv: false,
    });
    this.engine.sleeping = false;
    this.corpusState.passagesTrained += 1;
    const ac = res.auto_consolidation || {};
    this.corpusState.board.row2_val = `${ac.sleep_nll_start ?? "—"} -> ${ac.sleep_nll_end ?? "—"} nats/tok`;
    this.corpusState.board.row3_val = `${this.corpusState.passagesTrained} passages`;
    this.corpusState.transcript.push({
      speaker: "narrator",
      name: "Corpus Trace",
      text: `Distilled passage #${this.corpusState.passagesTrained} (${ac.evicted_tokens || 0} tok, NLL ${ac.sleep_nll_start} -> ${ac.sleep_nll_end}): ${passage.slice(0, 96)}…`,
      delta: 2,
    });
    this.onGameEvent?.(this.corpusState);
    this.onMechEvent?.(this.engine.getMechInterp());
    return this.corpusState;
  }

  async trainCorpusForDuration(durationSec = 5, corpusKey = this.activeMode) {
    this.corpusState = this._freshCorpusState(corpusKey);
    this.corpusState.training = true;
    const tEnd = performance.now() + Math.max(1, Math.min(120, Number(durationSec))) * 1000;
    while (this.corpusState.training && performance.now() < tEnd) {
      await this.stepCorpusPassage(corpusKey);
      await new Promise((r) => setTimeout(r, 25));
    }
    this.corpusState.training = false;
    this.onGameEvent?.(this.corpusState);
    return this.corpusState;
  }

  async runTrainAll(episodesPerGame = 40, corpusSec = 3) {
    if (this.trainAll.running) return this.trainAll;
    const stages = [
      "simon_says_body",
      "repeat_first_word",
      "repeat_last_word",
      "repeat_any_word",
      "word_count",
      "preschool_animals",
      "synonyms_antonyms",
      "vocab_puzzle",
      "gt_coordination",
      "gt_stag_hunt",
    ];
    this.trainAll = {
      running: true,
      stopRequested: false,
      stage: "Starting in-browser curriculum…",
      completedStages: 0,
      totalStages: stages.length + 2,
      gamesZipped: 0,
    };
    const prev = this.activeMode;
    try {
      for (let i = 0; i < stages.length; i++) {
        if (this.trainAll.stopRequested) break;
        const gk = stages[i];
        this.trainAll.stage = `[${i + 1}/${this.trainAll.totalStages}] ${gk} (${episodesPerGame} eps)`;
        await this.turboZipArena(episodesPerGame, gk);
        this.trainAll.gamesZipped += episodesPerGame;
        this.trainAll.completedStages = i + 1;
        await new Promise((r) => setTimeout(r, 10));
      }
      if (!this.trainAll.stopRequested && corpusSec > 0) {
        this.trainAll.stage = `[${stages.length + 1}/${this.trainAll.totalStages}] Corpus Distillation (${corpusSec}s)`;
        await this.trainCorpusForDuration(corpusSec, "corpus_blended");
        this.trainAll.completedStages = stages.length + 1;
      }
      if (!this.trainAll.stopRequested) {
        this.trainAll.stage = `[${this.trainAll.totalStages}/${this.trainAll.totalStages}] Sleep Consolidation -> IndexedDB`;
        await this.engine.forceSleepConsolidate({
          sleep: true,
          evictedText: this.exportWorkingContext(),
          reason: "browser_train_all",
          flushKv: this.autoFlushKvOnSleep,
        });
        this.engine.sleeping = false;
        this.trainAll.completedStages = this.trainAll.totalStages;
        this.trainAll.stage = `Complete — ${this.trainAll.gamesZipped} games + ${corpusSec}s corpora consolidated in browser`;
      }
    } finally {
      this.trainAll.running = false;
      this.activeMode = prev;
      this.onGameEvent?.(this.getState());
      this.onMechEvent?.(this.engine.getMechInterp());
    }
    return this.trainAll;
  }
}

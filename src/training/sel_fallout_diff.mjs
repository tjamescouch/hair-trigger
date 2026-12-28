#!/usr/bin/env node
/**
 * JS vs SEL: one missile's flight and its ABM shrapnel fallout, on its own.
 *
 * The full-game diff (sel_rules_diff.mjs) reaches an ABM intercept only a few times per run, so a rule that only matters
 * for shrapnel can be wrong and still pass it (it did: the SEL ground for fragments used a fixed -8.5 m sea level after the
 * JS moved to a per-map sea level). This check flies N random shots on N random maps (each with its own sea level, some
 * pushed to the top of the range) and compares, per shot:
 *   - the hit point (integratePureSel3dArc's `hit`) and the number of recorded arc points;
 *   - simulateAbmInterceptShrapnelFallout(pts, 0.64, ...) with the defender at the target: collateralHp, citiesDamaged,
 *     unitsDamaged.
 * SEL side: `mis3` in src/sel/hair_trigger_rules.sel (the same function the game uses), on the flight parameters given.
 *
 *   node src/training/sel_fallout_diff.mjs [--shots 300] [--seed 1] [--backend cpu] [--sel2metal PATH]
 */
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import {
  createHairTriggerWorld, integratePureSel3dArc, simulateAbmInterceptShrapnelFallout, hairTriggerSeaLevel, HT_SEA,
} from "../web/browser-arena.mjs";
import { sel_terrain_seeded_js } from "../../files/avatar/sel_ballistics_webgl.js";
import { mulberry32, writeNpz, readNpz, findSel2Metal } from "./sel_io.mjs";
import { buildRulesLibrary } from "./sel_rules_diff.mjs";
import { NC, encodeCraters, WS_DEF } from "./sel_aim_diff.mjs";

/** mutateProgram: (text) => text, to plant a bug (the test checks the diff goes red). */
export function runFalloutDiff({ shots = 300, seed = 1, backend = "cpu", sel2metal, mutateProgram = null } = {}) {
  const rng = mulberry32(seed);
  const N = shots;
  const cols = ["wind_w0", "wind_wz0", "wind_swirl", "tseed", "tc0", "tc1", "tc2", "sea"];
  const data = Object.fromEntries(cols.map((c) => [c, new Float64Array(N)]));
  const SH = new Float64Array(N * 6);
  const PR = new Float64Array(N * 3);
  const CR = new Float64Array(N * NC * 5);
  const js = [];
  for (let n = 0; n < N; n++) {
    // a third of the maps at the highest sea level the game draws, where most fragments land in water
    const sea = rng() < 0.34 ? HT_SEA.baseLevel + HT_SEA.maxOffset : null;
    const w = createHairTriggerWorld(10000 + Math.floor(rng() * 89998), { seaLevel: sea });
    const west = rng() < 0.5;
    const T = (x, z) => sel_terrain_seeded_js(x, z, w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2);
    const [me, opp] = west ? ["twin", "lily"] : ["lily", "twin"];
    const sx = w[`${me}_x`], sz = w[`${me}_z`], sy = w[`${me}_y`] + 0.6;
    const dx = w[`${opp}_x`], dz = w[`${opp}_z`];
    const az0 = (Math.atan2(dz - sz, dx - sx) * 180) / Math.PI;
    const el = 15 + rng() * 55, az = az0 + rng() * 30 - 15, sp = 60 + rng() * 150;
    const craters = [];
    const nc = Math.floor(rng() * (NC + 1));
    for (let i = 0; i < nc; i++) {
      const kind = Math.floor(rng() * 4);
      craters.push({ x: dx + rng() * 80 - 40, y: 0, z: dz + rng() * 80 - 40, radius: [4.6, 8.5, 10.5, 16][kind], depth: [2.4, 3.2, 4.0, 5.5][kind] });
    }
    const v = { wind_w0: w.wind_w0, wind_wz0: w.wind_wz0, wind_swirl: w.wind_swirl, tseed: w.terrain_seed,
      tc0: w.terrain_c0, tc1: w.terrain_c1, tc2: w.terrain_c2, sea: hairTriggerSeaLevel(w) };
    for (const c of cols) data[c][n] = v[c];
    SH.set([sx, sy, sz, dx, T(dx, dz), dz], n * 6);
    PR.set([el, az, sp], n * 3);
    CR.set(encodeCraters(craters), n * NC * 5);
    const arc = integratePureSel3dArc(sx, sy, sz, el, az, sp, w.wind_w0, w.wind_wz0, w.wind_swirl, craters, w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2);
    const fo = simulateAbmInterceptShrapnelFallout(arc.pts, 0.64, {
      windW0: w.wind_w0, windWz0: w.wind_wz0, windSwirl: w.wind_swirl, seed: w.terrain_seed, c0: w.terrain_c0, c1: w.terrain_c1, c2: w.terrain_c2,
      defenderX: dx, defenderZ: dz, seaLevel: hairTriggerSeaLevel(w),
    });
    js.push({ hit: arc.hit, fo: [fo.collateralHp, fo.citiesDamaged, fo.unitsDamaged], sea: v.sea });
  }
  const dir = mkdtempSync(join(tmpdir(), "ht-sel-fallout-"));
  try {
    const inputs = Object.fromEntries(cols.map((c) => [c, { data: data[c], shape: [N] }]));
    inputs.SH = { data: SH, shape: [N, 6] };
    inputs.PR = { data: PR, shape: [N, 3] };
    inputs.CR = { data: CR, shape: [N, NC, 5] };
    writeNpz(join(dir, "in.npz"), inputs);
    let prog = `${buildRulesLibrary()}\n-- GENERATED: one missile and its fallout per row\n${WS_DEF}\nM = mis3(SH, col(SH, 3), col(SH, 5), PR, CR, WSN)\n`;
    if (mutateProgram) prog = mutateProgram(prog);
    writeFileSync(join(dir, "fallout.sel"), prog);
    const t0 = performance.now();
    execFileSync(sel2metal, ["run", join(dir, "fallout.sel"), "M", "--data", join(dir, "in.npz"), "--backend", backend, "--out", join(dir, "out.npz")],
      { stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 28 });
    const selMs = performance.now() - t0;
    const M = readNpz(join(dir, "out.npz")).M.data;
    if (M.length !== N * 8) throw new Error(`unexpected output size ${M.length}`);
    const res = { shots: N, backend, selMs, hitSame: 0, falloutSame: 0, collateralNonMin: 0, highSea: 0, examples: [] };
    for (let n = 0; n < N; n++) {
      const m = (j) => M[n * 8 + j];
      const j = js[n];
      const hitOk = [0, 1, 2].every((k) => Number(m(k).toFixed(2)) === j.hit[k]);
      const foOk = [0, 1, 2].every((k) => m(3 + k) === j.fo[k]);
      res.hitSame += hitOk ? 1 : 0;
      res.falloutSame += foOk ? 1 : 0;
      res.collateralNonMin += j.fo[0] > 3 ? 1 : 0;
      res.highSea += j.sea === HT_SEA.baseLevel + HT_SEA.maxOffset ? 1 : 0;
      if ((!hitOk || !foOk) && res.examples.length < 8) {
        res.examples.push({ n, sea: j.sea, js: { hit: j.hit, fallout: j.fo }, sel: { hit: [m(0), m(1), m(2)], fallout: [m(3), m(4), m(5)] } });
      }
    }
    return res;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function main() {
  const args = process.argv.slice(2);
  const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
  const sel2metal = findSel2Metal(opt("sel2metal", null));
  if (!sel2metal) { console.error("sel2metal binary not found. Nothing was compared."); process.exit(2); }
  const r = runFalloutDiff({ shots: Number(opt("shots", 300)), seed: Number(opt("seed", 1)), backend: opt("backend", "cpu"), sel2metal });
  console.log(`Missile flight + ABM shrapnel fallout, JS vs SEL (backend ${r.backend}), ${r.shots} random shots (${r.highSea} at the highest sea level):`);
  console.log(`  hit point identical (toFixed(2)):                        ${r.hitSame} / ${r.shots}`);
  console.log(`  fallout identical (collateralHp, cities, units damaged): ${r.falloutSame} / ${r.shots}`);
  console.log(`  (shots whose JS collateral is above the minimum of 3:    ${r.collateralNonMin})`);
  console.log(`sel2metal process ${r.selMs.toFixed(0)} ms (incl. compile)`);
  for (const e of r.examples) console.log(`  e.g. ${JSON.stringify(e)}`);
  if (r.hitSame !== r.shots || r.falloutSame !== r.shots) process.exit(1);
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) main();

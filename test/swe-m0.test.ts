import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// M0 of src/sel/SHALLOW_WATER_PLAN.md: the shallow-water (depth-averaged 2D Navier–Stokes) step written in SEL
// (src/sel/hair_trigger_ballistics.sel, swe_*), compiled to JS/GLSL/Python by src/scripts/compile_sel_to_webgl.py,
// driven over a grid by src/training/swe_checks.mjs. No rendering yet. VISUAL ONLY: the rules never read it.
// Numbers in the comments were measured on this commit (2026-12-28).
describe("Shallow-water ocean M0 — SEL kernels (visual only)", async () => {
  const S = await import(join(repoRoot, "src", "training", "swe_checks.mjs"));
  const { createHairTriggerWorld } = await import(join(repoRoot, "src", "web", "browser-arena.mjs"));
  const { findSel2Metal } = await import(join(repoRoot, "src", "training", "sel_io.mjs"));
  const SEEDS = [12345, 40000, 77777]; // sea levels 2.88, -27.03, -22.39 m
  const lake = (seed: number, N = 64) => {
    const w = createHairTriggerWorld(seed);
    return S.terrainLake(N, 3400, { seed: w.terrain_seed, c0: w.terrain_c0, c1: w.terrain_c1, c2: w.terrain_c2, sea: w.sea_level });
  };

  it("lake at rest over real terrain stays at rest: 3 seeds, 64x64 over 3400 m, 10^4 steps, max |u| < 1e-10 m/s", () => {
    // Measured: max |u| = 4.4e-14, 4.6e-14, 3.4e-13 m/s after 10^4 steps (3147-3519 s simulated); volume change 0; min h 0.
    for (const seed of SEEDS) {
      const { s, b, dx } = lake(seed);
      const m0 = S.totalVolume(s, dx);
      const r = S.run(s, b, dx, 10000);
      const u = S.maxSpeed(r.s);
      assert.ok(u < 1e-10, `seed ${seed}: max |u| = ${u} m/s after 10^4 steps (${r.t.toFixed(0)} s)`);
      assert.ok(r.minH >= 0, `seed ${seed}: min h = ${r.minH}`);
      assert.ok(Math.abs(S.totalVolume(r.s, dx) - m0) / m0 < 1e-12);
    }
  });

  it("conserves mass with closed walls to fp tolerance (|dV|/V < 1e-12) and keeps h >= 0 while a 4 m hump floods the coast: 3 seeds, 2000 steps", () => {
    // Measured: worst |dV|/V over all steps 5.6e-15 .. 9.5e-15; min h >= 0 on every step.
    for (const seed of SEEDS) {
      const { s, b, dx } = lake(seed);
      for (let j = 0; j < 64; j++) {
        for (let i = 0; i < 64; i++) {
          const x = -1700 + (i + 0.5) * dx, z = -1700 + (j + 0.5) * dx;
          s.h[j * 64 + i] += 4 * Math.exp(-((x + 1000) ** 2 + (z - 600) ** 2) / 250 ** 2);
        }
      }
      const m0 = S.totalVolume(s, dx);
      let worst = 0;
      const r = S.run(s, b, dx, 2000, { onStep: (st: any) => { worst = Math.max(worst, Math.abs(S.totalVolume(st, dx) - m0) / m0); } });
      assert.ok(worst < 1e-12, `seed ${seed}: relative volume change ${worst}`);
      assert.ok(r.minH >= 0, `seed ${seed}: min h = ${r.minH}`);
      assert.ok(S.maxSpeed(r.s) > 1e-3, "the hump actually moved water");
    }
  });

  it("1-D dam break on a dry bed vs Ritter: 400 cells over 1000 m, h0 = 10 m, t = 20 s", () => {
    // Measured (dx = 2.5 m): the h = 9 / 5 / 1 m levels are -3.2 / +1.8 / +2.7 cells from Ritter; relative L1 error 0.0147.
    // The thin tip lags: h > 0.01 m reaches 810 m, Ritter's h = 0.01 m is at 877 m (27 cells). That is first-order
    // Rusanov smearing a film of < 1% of h0; it shrinks with refinement (checked below) but is NOT within a few cells.
    const db = S.damBreak({ NX: 400 });
    const g = 9.81, c0 = Math.sqrt(g * 10);
    const exactLevel = (H: number) => 500 + (2 * c0 - Math.sqrt(9 * g * H)) * db.t;
    const crossing = (H: number) => {
      for (let i = 0; i < db.s.NX - 1; i++) {
        const a = db.s.h[i], c = db.s.h[i + 1];
        if (a >= H && c < H) return (i + 0.5 + (a - H) / (a - c)) * db.dx;
      }
      return NaN;
    };
    for (const H of [9, 5, 1]) {
      const cells = (crossing(H) - exactLevel(H)) / db.dx;
      assert.ok(Math.abs(cells) <= 4, `h = ${H} m level is ${cells.toFixed(2)} cells from Ritter`);
    }
    assert.ok(db.relL1 < 0.02, `relative L1 error ${db.relL1}`);
    assert.ok(db.minH >= 0, `min h = ${db.minH}`);
    assert.ok(db.frontAt(1e-2) <= db.exactFront, "no water ahead of the exact front");
    // mass: 10 m x 500 m per unit width
    let vol = 0;
    for (let i = 0; i < db.s.NX; i++) vol += db.s.h[i] * db.dx;
    assert.ok(Math.abs(vol - 5000) / 5000 < 1e-12, `volume ${vol}`);
    // convergence: at 1600 cells the tip lag in metres and the L1 error both shrink (measured 67 -> 45 m, 0.0147 -> 0.0052)
    const fine = S.damBreak({ NX: 1600 });
    assert.ok(fine.relL1 < db.relL1 / 2, `L1 ${db.relL1} -> ${fine.relL1}`);
    assert.ok(fine.frontAt(1e-2) > db.frontAt(1e-2), `tip ${db.frontAt(1e-2)} -> ${fine.frontAt(1e-2)} m`);
    assert.ok(fine.minH >= 0);
  });

  const sel2metal = findSel2Metal(process.env.SEL2METAL_BIN || null);
  const skip = sel2metal ? false : "sel2metal binary not found (set SEL2METAL=/path/to/sel2metal): the generated JS was NOT compared with the SEL";
  it("generated JS equals `sel2metal run` on the SEL source (cpu, float64): 3000 random rows + every cell of a flooding state", { skip }, () => {
    // Measured: all 7096 rows bit-identical for all four functions.
    const rows = S.randomRows(3000, 99);
    const { s, b, dx } = lake(40000);
    for (let k = 0; k < s.h.length; k++) s.h[k] += 4 * Math.exp(-(((k % 64) - 12) ** 2 + (Math.floor(k / 64) - 44) ** 2) / 25);
    const r = S.run(s, b, dx, 200);
    const sp = S.maxWaveSpeed(r.s);
    for (let j = 0; j < 64; j++) for (let i = 0; i < 64; i++) rows.push(S.cellArgs(r.s, b, i, j, S.CFL / sp));
    const res = S.selAgreement(sel2metal, rows);
    for (const [fn, v] of Object.entries(res) as [string, any][]) {
      assert.equal(v.compared, rows.length);
      assert.ok(v.maxRel <= 1e-12, `${fn}: max relative difference ${v.maxRel} (${v.exact}/${v.compared} exact)`);
    }
  });

  const jsMod = await import(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js"));
  const jsEval = (rows: number[][]) => rows.map((r) => [jsMod.sel_swe_step_h_js(...r), jsMod.sel_swe_step_qx_js(...r), jsMod.sel_swe_step_qz_js(...r), jsMod.sel_swe_wave_speed_js(r[0], r[1], r[2])]);
  it("generated Python equals the generated JS on 500 random rows", () => {
    const rows = S.randomRows(500, 7);
    const pyDir = join(repoRoot, "src", "python", "textarena");
    const out = execFileSync("python3", ["-c", [
      "import json, sys",
      `sys.path.insert(0, ${JSON.stringify(pyDir)})`,
      "from sel_ballistics_compiled import sel_swe_step_h, sel_swe_step_qx, sel_swe_step_qz, sel_swe_wave_speed",
      "rows = json.load(sys.stdin)",
      "print(json.dumps([[sel_swe_step_h(*r), sel_swe_step_qx(*r), sel_swe_step_qz(*r), sel_swe_wave_speed(r[0], r[1], r[2])] for r in rows]))",
    ].join("\n")], { input: JSON.stringify(rows), encoding: "utf8", maxBuffer: 1 << 26 });
    const py = JSON.parse(out);
    const js = jsEval(rows);
    let maxRel = 0;
    for (let k = 0; k < rows.length; k++) for (let f = 0; f < 4; f++) maxRel = Math.max(maxRel, Math.abs(py[k][f] - js[k][f]) / Math.max(1, Math.abs(js[k][f])));
    assert.ok(maxRel <= 1e-12, `max relative difference ${maxRel}`);
  });

  it("rules isolation: the rulebook and the SEL rules never reference the shallow-water state", () => {
    const files = [
      join(repoRoot, "src", "web", "browser-arena.mjs"),
      join(repoRoot, "src", "sel", "hair_trigger_rules.sel"),
      join(repoRoot, "src", "sel", "hair_trigger_aim.sel"),
    ];
    for (const f of files) {
      const src = readFileSync(f, "utf8");
      assert.ok(!/\bswe_|sel_swe|SEL_SWE/.test(src), `${f} references the shallow-water functions`);
    }
    // The SWE GLSL is a separate export, not part of the GLSL used by the trajectory and aim shaders.
    assert.ok(!jsMod.SEL_GLSL_COMMON.includes("sel_swe_"));
    assert.ok(jsMod.SEL_SWE_GLSL.includes("float sel_swe_step_h("));
  });
});

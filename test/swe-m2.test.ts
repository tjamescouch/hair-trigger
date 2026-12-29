import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// M2 of src/sel/SHALLOW_WATER_PLAN.md: the second-order shallow-water step in SEL (swe2_*: MUSCL reconstruction with a
// generalised minmod limiter on the Audusse hydrostatic reconstruction, SSP-RK2), driven on the CPU by
// src/training/swe_checks.mjs (step2) with the generated JS, and on the GPU by files/avatar/index.html. VISUAL ONLY.
// Numbers in the comments were measured on this commit (2026-12-28).
describe("Shallow-water ocean M2 — second-order SEL kernels (visual only)", async () => {
  const S = await import(join(repoRoot, "src", "training", "swe_checks.mjs"));
  const { createHairTriggerWorld } = await import(join(repoRoot, "src", "web", "browser-arena.mjs"));
  const { findSel2Metal } = await import(join(repoRoot, "src", "training", "sel_io.mjs"));
  const SEEDS = [12345, 40000, 77777]; // sea levels 2.88, -27.03, -22.39 m
  const lake = (seed: number, N = 64) => {
    const w = createHairTriggerWorld(seed);
    return S.terrainLake(N, 3400, { seed: w.terrain_seed, c0: w.terrain_c0, c1: w.terrain_c1, c2: w.terrain_c2, sea: w.sea_level });
  };

  it("lake at rest over real terrain stays at rest: 3 seeds, 64x64, 600 second-order steps, max |u| < 1e-10 m/s", () => {
    // Measured over 2000 steps: max |u| 9.0e-14 / 1.0e-13 / 2.6e-13 m/s; volume change <= 4e-16; min h 0.
    for (const seed of SEEDS) {
      const { s, b, dx } = lake(seed);
      const m0 = S.totalVolume(s, dx);
      const r = S.run(s, b, dx, 600, { order: 2 });
      const u = S.maxSpeed(r.s);
      assert.ok(u < 1e-10, `seed ${seed}: max |u| = ${u} m/s`);
      assert.ok(r.minH >= 0, `seed ${seed}: min h = ${r.minH}`);
      assert.ok(Math.abs(S.totalVolume(r.s, dx) - m0) / m0 < 1e-12);
    }
  });

  it("conserves mass with closed walls (|dV|/V < 1e-12) and keeps h >= 0 while a 4 m hump floods the coast: 3 seeds, 600 steps", () => {
    // Measured over 2000 steps: worst |dV|/V 5.5e-15 .. 9.0e-15; min h >= 0 on every step.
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
      const r = S.run(s, b, dx, 600, { order: 2, onStep: (st: any) => { worst = Math.max(worst, Math.abs(S.totalVolume(st, dx) - m0) / m0); } });
      assert.ok(worst < 1e-12, `seed ${seed}: relative volume change ${worst}`);
      assert.ok(r.minH >= 0, `seed ${seed}: min h = ${r.minH}`);
      assert.ok(S.maxSpeed(r.s) > 1e-3, "the hump actually moved water");
    }
  });

  it("1-D dam break vs Ritter: second order is closer than first order and converges", () => {
    // Measured (h0 10 m, t 20 s), relative L1 error and the lag of the h > 0.01 m tip behind Ritter's h = 0.01 m point:
    //   first order:  400 cells 0.0147, 67 m (27 cells); 1600 cells 0.0052, 45 m
    //   second order: 200 0.0051, 47 m; 400 0.0025, 35 m (14 cells); 800 0.00125, 21 m; 1600 0.00062, 12 m
    // So L1 converges at about first order in dx (the dry front limits it) and the tip still lags 14 cells at 400.
    const g = 9.81, c0 = Math.sqrt(g * 10);
    const o1 = S.damBreak({ NX: 400 });
    const o2 = S.damBreak({ NX: 400, order: 2 });
    const exactLevel = (t: number, H: number) => 500 + (2 * c0 - Math.sqrt(9 * g * H)) * t;
    const crossing = (db: any, H: number) => {
      for (let i = 0; i < db.s.NX - 1; i++) {
        const a = db.s.h[i], c = db.s.h[i + 1];
        if (a >= H && c < H) return (i + 0.5 + (a - H) / (a - c)) * db.dx;
      }
      return NaN;
    };
    for (const H of [9, 5, 1]) {
      const cells = (crossing(o2, H) - exactLevel(o2.t, H)) / o2.dx;
      assert.ok(Math.abs(cells) <= 1, `second order: h = ${H} m level is ${cells.toFixed(2)} cells from Ritter`);
    }
    assert.ok(o2.relL1 < 0.003 && o2.relL1 < o1.relL1 / 4, `L1 ${o1.relL1} -> ${o2.relL1}`);
    assert.ok(o2.frontAt(1e-2) > o1.frontAt(1e-2), `tip ${o1.frontAt(1e-2)} -> ${o2.frontAt(1e-2)} m`);
    assert.ok(o2.frontAt(1e-2) <= o2.exactFront, "no water ahead of the exact front");
    assert.ok(o2.minH >= 0);
    let vol = 0;
    for (let i = 0; i < o2.s.NX; i++) vol += o2.s.h[i] * o2.dx;
    assert.ok(Math.abs(vol - 5000) / 5000 < 1e-12, `volume ${vol}`);
    const fine = S.damBreak({ NX: 800, order: 2 });
    assert.ok(fine.relL1 < o2.relL1 * 0.6, `L1 ${o2.relL1} -> ${fine.relL1} at 800 cells`);
  });

  const sel2metal = findSel2Metal(process.env.SEL2METAL_BIN || null);
  const skip = sel2metal ? false : "sel2metal binary not found (set SEL2METAL_BIN=/path/to/sel2metal): the generated JS was NOT compared with the SEL";
  it("generated JS equals `sel2metal run` on the SEL source (cpu, float64) for every swe2_ kernel", { skip }, () => {
    // Measured: 7160 face rows (3000 random + every x face of a flooding 64x64 state) and 3000 rows for each of the
    // other kernels, all bit-identical.
    const rows = S.randomRows2(3000, 99);
    const { s, b, dx } = lake(40000);
    for (let k = 0; k < s.h.length; k++) s.h[k] += 4 * Math.exp(-(((k % 64) - 12) ** 2 + (Math.floor(k / 64) - 44) ** 2) / 25);
    const r = S.run(s, b, dx, 100, { order: 2 });
    const live = S.faceRows2(r.s, b);
    for (const k of ["swe2_face_h", "swe2_face_qn_l", "swe2_face_qn_r", "swe2_face_qt"]) rows[k] = rows[k].concat(live);
    const res = S.selAgreement2(sel2metal, rows);
    for (const [fn, v] of Object.entries(res) as [string, any][]) {
      assert.equal(v.compared, rows[fn].length);
      assert.ok(v.maxRel <= 1e-12, `${fn}: max relative difference ${v.maxRel} (${v.exact}/${v.compared} exact)`);
    }
  });

  it("generated Python equals the generated JS for every swe2_ kernel on 300 random rows", () => {
    const rows = S.randomRows2(300, 7);
    const pyDir = join(repoRoot, "src", "python", "textarena");
    const names = Object.keys(S.SWE2_FNS);
    const out = execFileSync("python3", ["-c", [
      "import json, sys",
      `sys.path.insert(0, ${JSON.stringify(pyDir)})`,
      "import sel_ballistics_compiled as m",
      "rows = json.load(sys.stdin)",
      "print(json.dumps({k: [getattr(m, 'sel_' + k)(*r) for r in v] for k, v in rows.items()}))",
    ].join("\n")], { input: JSON.stringify(Object.fromEntries(names.map((k) => [k, rows[k]]))), encoding: "utf8", maxBuffer: 1 << 26 });
    const py = JSON.parse(out);
    for (const k of names) {
      const fn = S.SWE2_FNS[k][0];
      let maxRel = 0;
      rows[k].forEach((r: number[], q: number) => { const a = fn(...r); maxRel = Math.max(maxRel, Math.abs(py[k][q] - a) / Math.max(1, Math.abs(a))); });
      assert.ok(maxRel <= 1e-12, `${k}: max relative difference ${maxRel}`);
    }
  });
});

describe("Shallow-water ocean M2 — page wiring (visual only)", () => {
  const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");

  it("the GPU step calls the generated second-order SEL kernels, not a hand-written copy", () => {
    for (const f of ["sel_swe2_face_h(", "sel_swe2_face_qn_l(", "sel_swe2_face_qn_r(", "sel_swe2_face_qt(", "sel_swe2_src(", "sel_swe2_stage_h(", "sel_swe2_stage_q(", "sel_swe2_drag_q("]) {
      assert.ok(html.includes(f), f);
      assert.ok(!html.includes(`float ${f}`), `${f} must come from SEL_SWE_GLSL`);
    }
  });

  it("one ocean: far-field bed is deep (no -34 m shore bed beyond the map) and the solver blends over a wide band", () => {
    assert.ok(!html.includes("float landH = -34.0;"), "the old -34 m far-field bed made the open sea read as shore on low-sea maps");
    assert.ok(html.includes("float landH = -64.0;"));
    const m = html.match(/const HT_OCEAN_BLEND = \[([\d.]+), ([\d.]+)\]/);
    assert.ok(m && Number(m[2]) - Number(m[1]) >= 300, "blend band at least 300 m wide");
  });

  it("the far-field flow is labelled as visual forcing, with its amplitudes in code constants", () => {
    assert.ok(html.includes("FAR-FIELD OCEAN FLOW: VISUAL FORCING"));
    for (const c of ["HT_OCEAN_TIDE_U", "HT_OCEAN_TIDE_PERIOD_S", "HT_OCEAN_WIND_DRIFT", "HT_OCEAN_WIND_STRESS"]) assert.ok(new RegExp(`const ${c} = [\\d.e-]+;`).test(html), c);
    assert.ok(/far field made of VISUAL FORCING/.test(html), "Settings tooltip says so");
  });

  it("grid size lives in the one ocean selector (saved in localStorage) and the governor still sheds the solver", () => {
    assert.ok(html.includes('<option value="swe512">Shallow-water sim 512² (opt-in, heavier)</option>'));
    assert.ok(html.includes('localStorage.setItem("ht_swe_n", String(v))'));
    assert.ok(/hadOptInHeavy = [^;]*htUseOceanSwe/.test(html));
  });

  it("only rule-resolved impacts displace the water, with a size per event type", () => {
    const calls = html.match(/window\.htSweImpact\([^)]*\)/g) || [];
    assert.deepEqual(
      calls.sort(),
      [
        'window.htSweImpact(impactPt.x, impactPt.z, "main")',
        'window.htSweImpact(sl.hit[0], sl.hit[2], "salvo")',
        'window.htSweImpact(x, z, "meltdown")',
      ].sort(),
    );
  });
});

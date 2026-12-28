/**
 * M0 checks for the shallow-water (2D Navier–Stokes, depth-averaged) ocean of src/sel/SHALLOW_WATER_PLAN.md.
 *
 * The per-cell step is the SEL in src/sel/hair_trigger_ballistics.sel (swe_step_h / swe_step_qx / swe_step_qz,
 * swe_wave_speed), compiled to files/avatar/sel_ballistics_webgl.js by src/scripts/compile_sel_to_webgl.py. This file
 * only drives that generated step over a grid (closed walls) and measures it: lake at rest over real terrain, mass
 * conservation, a 1-D dam break against Ritter's solution, positivity, and agreement of the generated JS with
 * `sel2metal run` evaluating the SEL source itself. The ocean is VISUAL ONLY; nothing here is read by the rules.
 *
 * Grid: NX x NZ cells of size dx, cell (i, j) at index j * NX + i, i along +x (west -> east), j along +z (south -> north).
 */
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  sel_swe_step_h_js as stepH,
  sel_swe_step_qx_js as stepQx,
  sel_swe_step_qz_js as stepQz,
  sel_swe_wave_speed_js as waveSpeed,
  sel_terrain_seeded_js as terrainSeeded,
  sel_swe2_face_h_js as face2H,
  sel_swe2_face_qn_l_js as face2QnL,
  sel_swe2_face_qn_r_js as face2QnR,
  sel_swe2_face_qt_js as face2Qt,
  sel_swe2_src_js as src2,
  sel_swe2_stage_h_js as stage2H,
  sel_swe2_stage_q_js as stage2Q,
  sel_swe2_drag_q_js as drag2Q,
} from "../../files/avatar/sel_ballistics_webgl.js";
import { mulberry32, writeNpz, readNpz } from "./sel_io.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
export const SEL_BALLISTICS = join(HERE, "..", "sel", "hair_trigger_ballistics.sel");
export const G = 9.81;
/** CFL number. The 2-D unsplit first-order step keeps h >= 0 for dt * maxSpeed / dx <= 1/4 (each of the 4 faces
 * can drain at most dt/dx * a * h from a cell); the plan's 0.45 is the 1-D bound and is not used here. */
export const CFL = 0.25;

export function makeState(NX, NZ) {
  return { NX, NZ, h: new Float64Array(NX * NZ), qx: new Float64Array(NX * NZ), qz: new Float64Array(NX * NZ) };
}

/** Max over cells of swe_wave_speed (the SEL function). */
export function maxWaveSpeed(s) {
  let m = 0;
  for (let k = 0; k < s.h.length; k++) m = Math.max(m, waveSpeed(s.h[k], s.qx[k], s.qz[k]));
  return m;
}

/** The 21 arguments of swe_step_* for cell (i, j), with closed (reflective) walls: an outside neighbour is the
 * mirror of the cell (same h, b and tangential momentum, negated normal momentum). */
export function cellArgs(s, b, i, j, dtDx) {
  const { NX, NZ, h, qx, qz } = s;
  const k = j * NX + i;
  const nb = (ii, jj, flipX, flipZ) => {
    if (ii < 0 || ii >= NX || jj < 0 || jj >= NZ) return [h[k], flipX ? -qx[k] : qx[k], flipZ ? -qz[k] : qz[k], b[k]];
    const m = jj * NX + ii;
    return [h[m], qx[m], qz[m], b[m]];
  };
  return [h[k], qx[k], qz[k], b[k], ...nb(i - 1, j, true, false), ...nb(i + 1, j, true, false),
    ...nb(i, j - 1, false, true), ...nb(i, j + 1, false, true), dtDx];
}

/** One step of the generated SEL kernel over the whole grid (Jacobi: reads s, writes out). */
export function step(s, b, dtDx, out = makeState(s.NX, s.NZ)) {
  const { NX, NZ, h, qx, qz } = s;
  for (let j = 0; j < NZ; j++) {
    for (let i = 0; i < NX; i++) {
      const k = j * NX + i;
      const kw = i > 0 ? k - 1 : -1, ke = i < NX - 1 ? k + 1 : -1, ks = j > 0 ? k - NX : -1, kn = j < NZ - 1 ? k + NX : -1;
      const hc = h[k], xc = qx[k], zc = qz[k], bc = b[k];
      const hw = kw < 0 ? hc : h[kw], xw = kw < 0 ? -xc : qx[kw], zw = kw < 0 ? zc : qz[kw], bw = kw < 0 ? bc : b[kw];
      const he = ke < 0 ? hc : h[ke], xe = ke < 0 ? -xc : qx[ke], ze = ke < 0 ? zc : qz[ke], be = ke < 0 ? bc : b[ke];
      const hs = ks < 0 ? hc : h[ks], xs = ks < 0 ? xc : qx[ks], zs = ks < 0 ? -zc : qz[ks], bs = ks < 0 ? bc : b[ks];
      const hn = kn < 0 ? hc : h[kn], xn = kn < 0 ? xc : qx[kn], zn = kn < 0 ? -zc : qz[kn], bn = kn < 0 ? bc : b[kn];
      out.h[k] = stepH(hc, xc, zc, bc, hw, xw, zw, bw, he, xe, ze, be, hs, xs, zs, bs, hn, xn, zn, bn, dtDx);
      out.qx[k] = stepQx(hc, xc, zc, bc, hw, xw, zw, bw, he, xe, ze, be, hs, xs, zs, bs, hn, xn, zn, bn, dtDx);
      out.qz[k] = stepQz(hc, xc, zc, bc, hw, xw, zw, bw, he, xe, ze, be, hs, xs, zs, bs, hn, xn, zn, bn, dtDx);
    }
  }
  return out;
}

/**
 * Second order (M2): one SSP-RK2 (Heun) step of the generated SEL MUSCL kernels over the whole grid, closed walls.
 * Two ghost cells per side are mirrors (ghost -1 = cell 0, ghost -2 = cell 1, normal momentum negated). Each stage
 * computes every x face and z face flux once (swe2_face_*), then updates every cell (swe2_stage_*, swe2_src).
 */
function stage2(s, b, dtDx, w, s0, out, F) {
  const { NX, NZ, h, qx, qz } = s;
  // Padded copy with 2 mirrored ghost cells per side (closed walls), so the kernels below index without branches.
  const PX = NX + 4, PZ = NZ + 4;
  const P = F.pad;
  for (let pj = 0; pj < PZ; pj++) {
    for (let pi = 0; pi < PX; pi++) {
      let i = pi - 2, j = pj - 2, fx = false, fz = false;
      // reflect until inside (a 1-cell-wide axis reflects twice for the second ghost)
      while (i < 0 || i >= NX) { i = i < 0 ? -1 - i : 2 * NX - 1 - i; fx = !fx; }
      while (j < 0 || j >= NZ) { j = j < 0 ? -1 - j : 2 * NZ - 1 - j; fz = !fz; }
      const k = j * NX + i, p = pj * PX + pi;
      P.h[p] = h[k]; P.qx[p] = fx ? -qx[k] : qx[k]; P.qz[p] = fz ? -qz[k] : qz[k]; P.b[p] = b[k];
    }
  }
  const H = P.h, X = P.qx, Z = P.qz, B = P.b;
  // x faces: face (i, j) is between cell i-1 and i, i = 0..NX (qn = qx, qt = qz)
  const NXF = NX + 1;
  for (let j = 0; j < NZ; j++) {
    for (let i = 0; i <= NX; i++) {
      const a = (j + 2) * PX + i; // padded index of cell i-2
      const b0 = a + 1, c = a + 2, d = a + 3;
      const f = j * NXF + i;
      const args = [H[a], X[a], Z[a], B[a], H[b0], X[b0], Z[b0], B[b0], H[c], X[c], Z[c], B[c], H[d], X[d], Z[d], B[d]];
      F.xh[f] = face2H(...args); F.xl[f] = face2QnL(...args); F.xr[f] = face2QnR(...args); F.xt[f] = face2Qt(...args);
    }
  }
  // z faces: face (i, j) is between cell j-1 and j, j = 0..NZ (qn = qz, qt = qx)
  for (let j = 0; j <= NZ; j++) {
    for (let i = 0; i < NX; i++) {
      const a = j * PX + i + 2; // padded index of cell (i, j-2)
      const b0 = a + PX, c = a + 2 * PX, d = a + 3 * PX;
      const f = j * NX + i;
      const args = [H[a], Z[a], X[a], B[a], H[b0], Z[b0], X[b0], B[b0], H[c], Z[c], X[c], B[c], H[d], Z[d], X[d], B[d]];
      F.zh[f] = face2H(...args); F.zl[f] = face2QnL(...args); F.zr[f] = face2QnR(...args); F.zt[f] = face2Qt(...args);
    }
  }
  for (let j = 0; j < NZ; j++) {
    for (let i = 0; i < NX; i++) {
      const k = j * NX + i, p = (j + 2) * PX + i + 2;
      const fe = j * NXF + i + 1, fw = j * NXF + i, fn = (j + 1) * NX + i, fs = j * NX + i;
      const sx = src2(H[p - 1], B[p - 1], H[p], B[p], H[p + 1], B[p + 1]);
      const sz = src2(H[p - PX], B[p - PX], H[p], B[p], H[p + PX], B[p + PX]);
      out.h[k] = stage2H(s0.h[k], h[k], F.xh[fe], F.xh[fw], F.zh[fn], F.zh[fs], dtDx, w);
      out.qx[k] = stage2Q(s0.qx[k], qx[k], F.xl[fe], F.xr[fw], F.zt[fn], F.zt[fs], sx, dtDx, w);
      out.qz[k] = stage2Q(s0.qz[k], qz[k], F.xt[fe], F.xt[fw], F.zl[fn], F.zr[fs], sz, dtDx, w);
    }
  }
  return out;
}

function fluxBufs(NX, NZ) {
  const nx = (NX + 1) * NZ, nz = NX * (NZ + 1);
  const F = {};
  for (const k of ["xh", "xl", "xr", "xt"]) F[k] = new Float64Array(nx);
  for (const k of ["zh", "zl", "zr", "zt"]) F[k] = new Float64Array(nz);
  const np = (NX + 4) * (NZ + 4);
  F.pad = { h: new Float64Array(np), qx: new Float64Array(np), qz: new Float64Array(np), b: new Float64Array(np) };
  return F;
}

/** One second-order step (SSP-RK2 of the MUSCL stage). Returns a new state. */
export function step2(s, b, dtDx, ctx = null) {
  const c = ctx ?? { F: fluxBufs(s.NX, s.NZ), u1: makeState(s.NX, s.NZ) };
  const out = makeState(s.NX, s.NZ);
  stage2(s, b, dtDx, 0.0, s, c.u1, c.F);
  stage2(c.u1, b, dtDx, 0.5, s, out, c.F);
  return out;
}

/** Run `steps` steps with dt = CFL * dx / maxWaveSpeed each step (or a fixed dt). Returns the final state and stats. */
export function run(s0, b, dx, steps, { dt = null, onStep = null, order = 1 } = {}) {
  let s = s0;
  let spare = makeState(s0.NX, s0.NZ);
  let t = 0;
  let minH = Infinity;
  for (let n = 0; n < steps; n++) {
    const sp = maxWaveSpeed(s);
    const d = dt ?? (sp > 0 ? (CFL * dx) / sp : 1);
    let next;
    if (order === 2) next = step2(s, b, d / dx);
    else { next = step(s, b, d / dx, spare); spare = s; }
    s = next;
    t += d;
    for (let k = 0; k < s.h.length; k++) if (s.h[k] < minH) minH = s.h[k];
    if (onStep) onStep(s, t, n);
  }
  return { s, t, minH };
}

export function totalVolume(s, dx) {
  let m = 0;
  for (let k = 0; k < s.h.length; k++) m += s.h[k];
  return m * dx * dx;
}

/** Max |u| over wet cells (h >= wetMin). */
export function maxSpeed(s, wetMin = 1e-3) {
  let m = 0;
  for (let k = 0; k < s.h.length; k++) {
    if (s.h[k] < wetMin) continue;
    m = Math.max(m, Math.abs(s.qx[k] / s.h[k]), Math.abs(s.qz[k] / s.h[k]));
  }
  return m;
}

/** Bed b = terrain_seeded sampled at cell centres of an N x N grid over [-span/2, span/2]^2, and the lake-at-rest
 * state h = max(0, sea - b), q = 0. Terrain parameters and sea level are passed in (from createHairTriggerWorld). */
export function terrainLake(N, span, { seed, c0, c1, c2, sea }) {
  const dx = span / N;
  const b = new Float64Array(N * N);
  const s = makeState(N, N);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const k = j * N + i;
      b[k] = terrainSeeded(-span / 2 + (i + 0.5) * dx, -span / 2 + (j + 0.5) * dx, seed, c0, c1, c2);
      s.h[k] = Math.max(0, sea - b[k]);
    }
  }
  return { s, b, dx };
}

/** 1-D dam break on a dry flat bed (Ritter): NX x 1 cells over [0, L], h = h0 for x < x0, 0 beyond. */
export function damBreak({ NX = 400, L = 1000, x0 = 500, h0 = 10, tEnd = 20, order = 1 } = {}) {
  const dx = L / NX;
  const s = makeState(NX, 1);
  const b = new Float64Array(NX);
  for (let i = 0; i < NX; i++) s.h[i] = (i + 0.5) * dx < x0 ? h0 : 0;
  // step until tEnd exactly (last step shortened)
  let t = 0;
  let minH = Infinity;
  let steps = 0;
  let cur = s;
  let spare = makeState(NX, 1);
  while (t < tEnd - 1e-12) {
    const sp = maxWaveSpeed(cur);
    const d = Math.min((CFL * dx) / sp, tEnd - t);
    let next;
    if (order === 2) next = step2(cur, b, d / dx);
    else { next = step(cur, b, d / dx, spare); spare = cur; }
    cur = next;
    t += d;
    steps += 1;
    for (let k = 0; k < NX; k++) if (cur.h[k] < minH) minH = cur.h[k];
  }
  const c0 = Math.sqrt(G * h0);
  const ritter = (x) => {
    const xi = (x - x0) / t;
    if (xi <= -c0) return h0;
    if (xi >= 2 * c0) return 0;
    return ((2 * c0 - xi) ** 2) / (9 * G);
  };
  const exactFront = x0 + 2 * c0 * t;
  const frontAt = (thr) => {
    let last = -1;
    for (let i = 0; i < NX; i++) if (cur.h[i] > thr) last = i;
    return (last + 1) * dx; // right edge of the last wet cell
  };
  let l1 = 0;
  let l1Ref = 0;
  for (let i = 0; i < NX; i++) {
    const x = (i + 0.5) * dx;
    l1 += Math.abs(cur.h[i] - ritter(x)) * dx;
    l1Ref += ritter(x) * dx;
  }
  return { s: cur, dx, t, steps, minH, exactFront, frontAt, relL1: l1 / l1Ref, ritter };
}

/**
 * Evaluate swe_step_h / qx / qz and swe_wave_speed with `sel2metal run` (cpu, float64) on the given argument rows,
 * from the SEL source file itself, and return the largest relative difference to the generated JS.
 * rows: array of 21-number arrays (swe_step_* arguments).
 */
export function selAgreement(sel2metal, rows) {
  const K = rows.length;
  const names = ["hc", "qxc", "qzc", "bc", "hw", "qxw", "qzw", "bw", "he", "qxe", "qze", "be",
    "hs", "qxs", "qzs", "bs", "hn", "qxn", "qzn", "bn", "dt_dx"];
  const dir = mkdtempSync(join(tmpdir(), "ht-swe-diff-"));
  try {
    const inputs = {};
    names.forEach((n, a) => { inputs[`a_${n}`] = { data: Float64Array.from(rows, (r) => r[a]), shape: [K] }; });
    writeNpz(join(dir, "in.npz"), inputs);
    const call = names.map((n) => `a_${n}[i]`).join(", ");
    const src = readFileSync(SEL_BALLISTICS, "utf8");
    const programs = {
      swe_step_h: `OUT[i] = swe_step_h(${call})`,
      swe_step_qx: `OUT[i] = swe_step_qx(${call})`,
      swe_step_qz: `OUT[i] = swe_step_qz(${call})`,
      swe_wave_speed: "OUT[i] = swe_wave_speed(a_hc[i], a_qxc[i], a_qzc[i])",
    };
    const js = {
      swe_step_h: (r) => stepH(...r), swe_step_qx: (r) => stepQx(...r), swe_step_qz: (r) => stepQz(...r),
      swe_wave_speed: (r) => waveSpeed(r[0], r[1], r[2]),
    };
    const result = {};
    for (const [fn, line] of Object.entries(programs)) {
      writeFileSync(join(dir, "p.sel"), `${src}\n${line}\n`);
      execFileSync(sel2metal, ["run", join(dir, "p.sel"), "OUT", "--data", join(dir, "in.npz"), "--backend", "cpu", "--out", join(dir, "out.npz")],
        { stdio: ["ignore", "pipe", "pipe"] });
      const sel = readNpz(join(dir, "out.npz")).OUT.data;
      if (sel.length !== K) throw new Error(`${fn}: sel2metal returned ${sel.length} values, wanted ${K}`);
      let maxRel = 0;
      let maxAbs = 0;
      let exact = 0;
      for (let k = 0; k < K; k++) {
        const a = js[fn](rows[k]);
        const d = Math.abs(a - sel[k]);
        if (!Number.isFinite(a) || !Number.isFinite(sel[k])) { maxRel = Infinity; continue; }
        if (d === 0) exact += 1;
        maxAbs = Math.max(maxAbs, d);
        maxRel = Math.max(maxRel, d / Math.max(1, Math.abs(a)));
      }
      result[fn] = { compared: K, exact, maxAbs, maxRel };
    }
    return result;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/** Random argument rows: wet, near-dry (h < swe_dry) and dry cells, beds -150..+40 m, momenta up to 40 m^2/s. */
export function randomRows(K, seed) {
  const rng = mulberry32(seed);
  const cell = () => {
    const r = rng();
    const h = r < 0.2 ? 0 : (r < 0.3 ? rng() * 0.002 : rng() * 160);
    const q = () => (rng() < 0.15 ? 0 : (rng() * 2 - 1) * 40);
    return [h, q(), q(), -150 + rng() * 190];
  };
  return Array.from({ length: K }, () => [...cell(), ...cell(), ...cell(), ...cell(), ...cell(), 0.002 + rng() * 0.02]);
}

/** The second-order (M2) kernels: name -> [generated JS function, SEL argument names]. */
export const SWE2_FNS = {
  swe2_face_h: [face2H, ["hLL", "qnLL", "qtLL", "bLL", "hL", "qnL", "qtL", "bL", "hR", "qnR", "qtR", "bR", "hRR", "qnRR", "qtRR", "bRR"]],
  swe2_face_qn_l: [face2QnL, null],
  swe2_face_qn_r: [face2QnR, null],
  swe2_face_qt: [face2Qt, null],
  swe2_src: [src2, ["hm", "bm", "hc", "bc", "hp", "bp"]],
  swe2_stage_h: [stage2H, ["h0", "hc", "fe", "fw", "fn", "fs", "dt_dx", "w"]],
  swe2_stage_q: [stage2Q, ["q0", "qc", "fe", "fw", "fn", "fs", "src", "dt_dx", "w"]],
  swe2_drag_q: [drag2Q, ["q", "h", "speed", "tau", "dt"]],
};
for (const k of ["swe2_face_qn_l", "swe2_face_qn_r", "swe2_face_qt"]) SWE2_FNS[k][1] = SWE2_FNS.swe2_face_h[1];

/**
 * Evaluate each named M2 kernel with `sel2metal run` (cpu, float64) on its argument rows, from the SEL source file,
 * and compare with the generated JS. rowsByFn: { name: array of argument arrays }.
 */
export function selAgreement2(sel2metal, rowsByFn) {
  const dir = mkdtempSync(join(tmpdir(), "ht-swe2-diff-"));
  try {
    const src = readFileSync(SEL_BALLISTICS, "utf8");
    const result = {};
    for (const [fn, rows] of Object.entries(rowsByFn)) {
      const [jsFn, names] = SWE2_FNS[fn];
      const K = rows.length;
      const inputs = {};
      names.forEach((n, a) => { inputs[`a_${n}`] = { data: Float64Array.from(rows, (r) => r[a]), shape: [K] }; });
      writeNpz(join(dir, "in.npz"), inputs);
      writeFileSync(join(dir, "p.sel"), `${src}\nOUT[i] = ${fn}(${names.map((n) => `a_${n}[i]`).join(", ")})\n`);
      execFileSync(sel2metal, ["run", join(dir, "p.sel"), "OUT", "--data", join(dir, "in.npz"), "--backend", "cpu", "--out", join(dir, "out.npz")],
        { stdio: ["ignore", "pipe", "pipe"] });
      const sel = readNpz(join(dir, "out.npz")).OUT.data;
      if (sel.length !== K) throw new Error(`${fn}: sel2metal returned ${sel.length} values, wanted ${K}`);
      let maxRel = 0, exact = 0;
      for (let k = 0; k < K; k++) {
        const a = jsFn(...rows[k]);
        if (!Number.isFinite(a) || !Number.isFinite(sel[k])) { maxRel = Infinity; continue; }
        const d = Math.abs(a - sel[k]);
        if (d === 0) exact += 1;
        maxRel = Math.max(maxRel, d / Math.max(1, Math.abs(a)));
      }
      result[fn] = { compared: K, exact, maxRel };
    }
    return result;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/** Random rows for the M2 kernels: cells as in randomRows (wet, near-dry, dry), fluxes up to +-500, w in {0, 0.5}. */
export function randomRows2(K, seed) {
  const rng = mulberry32(seed);
  const cell = () => {
    const r = rng();
    const h = r < 0.2 ? 0 : (r < 0.3 ? rng() * 0.002 : (r < 0.4 ? rng() * 0.05 : rng() * 160));
    const q = () => (rng() < 0.15 ? 0 : (rng() * 2 - 1) * 40);
    return [h, q(), q(), -150 + rng() * 190];
  };
  const f = () => (rng() * 2 - 1) * 500;
  const out = {};
  out.swe2_face_h = Array.from({ length: K }, () => [...cell(), ...cell(), ...cell(), ...cell()]);
  for (const k of ["swe2_face_qn_l", "swe2_face_qn_r", "swe2_face_qt"]) out[k] = out.swe2_face_h;
  out.swe2_src = Array.from({ length: K }, () => { const a = cell(), c = cell(), p = cell(); return [a[0], a[3], c[0], c[3], p[0], p[3]]; });
  out.swe2_stage_h = Array.from({ length: K }, () => [rng() * 160, rng() * 160, f(), f(), f(), f(), 0.002 + rng() * 0.02, rng() < 0.5 ? 0 : 0.5]);
  out.swe2_stage_q = Array.from({ length: K }, () => [f(), f(), f(), f(), f(), f(), f(), 0.002 + rng() * 0.02, rng() < 0.5 ? 0 : 0.5]);
  out.swe2_drag_q = Array.from({ length: K }, () => { const c = cell(); return [c[1], c[0], Math.abs(c[1]) / Math.max(c[0], 1e-3), (rng() * 2 - 1) * 1e-3, 0.01 + rng() * 0.1]; });
  return out;
}

/** The face arguments (4 cells, padded with the wall ghosts) of every x face of a state. */
export function faceRows2(s, b) {
  const F = fluxBufs(s.NX, s.NZ);
  stage2(s, b, 0, 0, s, makeState(s.NX, s.NZ), F); // fills the padded copy
  const P = F.pad, PX = s.NX + 4, rows = [];
  for (let j = 0; j < s.NZ; j++) for (let i = 0; i <= s.NX; i++) {
    const a = (j + 2) * PX + i, r = [];
    for (let d = 0; d < 4; d++) r.push(P.h[a + d], P.qx[a + d], P.qz[a + d], P.b[a + d]);
    rows.push(r);
  }
  return rows;
}

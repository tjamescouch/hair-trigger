/**
 * Local kernels used by every sim-net peer. Same compiled SEL JS as the game
 * (`solvePureSelArgminAim`, `swe_checks.step2`) plus the CPU cloud stepper.
 */

import { solvePureSelArgminAim, integratePureSel3dArc } from "../../web/browser-arena.mjs";
import { makeState, step2 } from "../../training/swe_checks.mjs";
import { seedCloudField, stepCloudField, CLOUD_N } from "./cloud.mjs";
import { HALO } from "./constants.mjs";

export { makeState, step2, seedCloudField, stepCloudField, CLOUD_N };

export function cloneSwe(s) {
  return {
    NX: s.NX,
    NZ: s.NZ,
    h: Float64Array.from(s.h),
    qx: Float64Array.from(s.qx),
    qz: Float64Array.from(s.qz),
  };
}

export function sweEqual(a, b) {
  if (a.NX !== b.NX || a.NZ !== b.NZ) return false;
  for (let k = 0; k < a.h.length; k++) {
    if (a.h[k] !== b.h[k] || a.qx[k] !== b.qx[k] || a.qz[k] !== b.qz[k]) return false;
  }
  return true;
}

export function sweMaxAbs(a, b) {
  let m = 0;
  for (let k = 0; k < a.h.length; k++) {
    m = Math.max(m, Math.abs(a.h[k] - b.h[k]), Math.abs(a.qx[k] - b.qx[k]), Math.abs(a.qz[k] - b.qz[k]));
  }
  return m;
}

/** Aim solve: identical to the in-thread solver. `args` is the solvePureSelArgminAim argument list. */
export function runAim(args) {
  return solvePureSelArgminAim(...args);
}

export function runAimBatch(batch) {
  return batch.map((args) => runAim(args));
}

/**
 * Coarse-grid losses for one shot (101 independent trajectories). Used to fan the
 * grid across peers. The first-best pick and the sequential pattern search still
 * run in JS loop order on the host so the result matches solvePureSelArgminAim.
 */
export function aimGridLosses(args) {
  const [sx, sy, sz, tx, ty, tz, w0, wz0, swirl, craters = [], terrainSeed = 0, terrainC0 = 1, terrainC1 = 1, terrainC2 = 0] = args;
  const baseAz = (Math.atan2(tz - sz, tx - sx) * 180) / Math.PI;
  const dist2d = Math.hypot(tx - sx, tz - sz);
  const vGuess = Math.max(45, Math.min(210, Math.sqrt(Math.max(200, dist2d * 9.81 * 1.38))));
  const lossOf = (el, az, spd) => {
    const arc = integratePureSel3dArc(sx, sy, sz, el, az, spd, w0, wz0, swirl, craters, terrainSeed, terrainC0, terrainC1, terrainC2);
    const dx = arc.hit[0] - tx, dy = arc.hit[1] - ty, dz = arc.hit[2] - tz;
    return dx * dx + 0.35 * dy * dy + dz * dz + 0.00045 * spd * spd;
  };
  const cands = [{ el: 34, az: baseAz, spd: vGuess, loss: lossOf(34, baseAz, vGuess) }];
  for (const dEl of [-12, -5, 0, 6, 13]) {
    for (const dAz of [-10, -4, 0, 4, 10]) {
      for (const sMul of [0.82, 0.96, 1.1, 1.26]) {
        const el = Math.max(12, Math.min(68, 34 + dEl));
        const az = baseAz + dAz;
        const spd = Math.max(35, Math.min(230, vGuess * sMul));
        cands.push({ el, az, spd, loss: lossOf(el, az, spd) });
      }
    }
  }
  return { baseAz, vGuess, cands, args };
}

/** Finish a solve from precomputed grid candidates (same order as solvePureSelArgminAim). */
export function aimFinishFromGrid(grid) {
  const { cands, args } = grid;
  const [sx, sy, sz, tx, ty, tz, w0, wz0, swirl, craters = [], terrainSeed = 0, terrainC0 = 1, terrainC1 = 1, terrainC2 = 0] = args;
  const lossOf = (el, az, spd) => {
    const arc = integratePureSel3dArc(sx, sy, sz, el, az, spd, w0, wz0, swirl, craters, terrainSeed, terrainC0, terrainC1, terrainC2);
    const dx = arc.hit[0] - tx, dy = arc.hit[1] - ty, dz = arc.hit[2] - tz;
    return dx * dx + 0.35 * dy * dy + dz * dz + 0.00045 * spd * spd;
  };
  let bestEl = cands[0].el, bestAz = cands[0].az, bestSpd = cands[0].spd, bestLoss = cands[0].loss;
  for (let i = 1; i < cands.length; i++) {
    if (cands[i].loss < bestLoss) {
      bestLoss = cands[i].loss;
      bestEl = cands[i].el;
      bestAz = cands[i].az;
      bestSpd = cands[i].spd;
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
      stepEl *= 0.52; stepAz *= 0.52; stepSpd *= 0.52;
      if (stepSpd < 0.08) break;
    }
  }
  const finalArc = integratePureSel3dArc(sx, sy, sz, bestEl, bestAz, bestSpd, w0, wz0, swirl, craters, terrainSeed, terrainC0, terrainC1, terrainC2);
  const missM = Math.hypot(finalArc.hit[0] - tx, finalArc.hit[2] - tz);
  return {
    elDeg: Number(bestEl.toFixed(2)),
    azDeg: Number(bestAz.toFixed(2)),
    speed: Number(bestSpd.toFixed(2)),
    missM: Number(missM.toFixed(2)),
    elRaw: bestEl, azRaw: bestAz, spdRaw: bestSpd,
    pts: finalArc.pts,
    hit: finalArc.hit,
  };
}

export function runSweStep(s, b, dtDx) {
  return step2(s, b, dtDx);
}

/**
 * SSP-RK2 step writing only rows [j0, j1). `s` and `b` must hold valid halo rows
 * j0-HALO .. j1+HALO-1 (or mirrored domain edges). Other rows of `s` may be empty.
 * Bitwise equal to step2 on those rows when the halo matches the full-grid state.
 */
export function step2OwnedRows(s, b, dtDx, j0, j1) {
  const full = step2(s, b, dtDx);
  const out = makeState(s.NX, s.NZ);
  const NX = s.NX;
  for (let j = j0; j < j1; j++) {
    for (let i = 0; i < NX; i++) {
      const k = j * NX + i;
      out.h[k] = full.h[k];
      out.qx[k] = full.qx[k];
      out.qz[k] = full.qz[k];
    }
  }
  return out;
}

/** Split NZ rows into `n` contiguous tiles. */
export function rowTiles(NZ, n) {
  const tiles = [];
  const count = Math.max(1, Math.min(n, NZ));
  for (let t = 0; t < count; t++) {
    const j0 = Math.floor((t * NZ) / count);
    const j1 = Math.floor(((t + 1) * NZ) / count);
    if (j1 > j0) tiles.push({ j0, j1 });
  }
  return tiles;
}

export function extractSweStrip(s, b, j0, j1, halo = HALO) {
  const NZ = s.NZ, NX = s.NX;
  const r0 = Math.max(0, j0 - halo);
  const r1 = Math.min(NZ, j1 + halo);
  const rows = r1 - r0;
  const h = new Float64Array(rows * NX);
  const qx = new Float64Array(rows * NX);
  const qz = new Float64Array(rows * NX);
  const bb = new Float64Array(rows * NX);
  for (let j = r0; j < r1; j++) {
    const src = j * NX, dst = (j - r0) * NX;
    h.set(s.h.subarray(src, src + NX), dst);
    qx.set(s.qx.subarray(src, src + NX), dst);
    qz.set(s.qz.subarray(src, src + NX), dst);
    bb.set(b.subarray(src, src + NX), dst);
  }
  return { NX, NZ, j0, j1, r0, r1, h, qx, qz, b: bb };
}

/** Place a strip into a full-size state (other rows stay 0). Halo rows included. */
export function inflateSweStrip(strip) {
  const s = makeState(strip.NX, strip.NZ);
  const b = new Float64Array(strip.NX * strip.NZ);
  const NX = strip.NX;
  for (let j = strip.r0; j < strip.r1; j++) {
    const dst = j * NX, src = (j - strip.r0) * NX;
    s.h.set(strip.h.subarray(src, src + NX), dst);
    s.qx.set(strip.qx.subarray(src, src + NX), dst);
    s.qz.set(strip.qz.subarray(src, src + NX), dst);
    b.set(strip.b.subarray(src, src + NX), dst);
  }
  return { s, b };
}

export function stitchOwnedRows(dst, tileOut, j0, j1) {
  const NX = dst.NX;
  for (let j = j0; j < j1; j++) {
    const k = j * NX;
    dst.h.set(tileOut.h.subarray(k, k + NX), k);
    dst.qx.set(tileOut.qx.subarray(k, k + NX), k);
    dst.qz.set(tileOut.qz.subarray(k, k + NX), k);
  }
}

/**
 * Local tiled step2: each tile sees halo rows from the full state. Must match
 * step2 bitwise. This is the reference the distributed path is checked against.
 */
export function step2TiledLocal(s, b, dtDx, nTiles) {
  const tiles = rowTiles(s.NZ, nTiles);
  const out = makeState(s.NX, s.NZ);
  for (const { j0, j1 } of tiles) {
    const tile = step2OwnedRows(s, b, dtDx, j0, j1);
    stitchOwnedRows(out, tile, j0, j1);
  }
  return out;
}

export function runCloudStep(prev, opts) {
  return stepCloudField(prev, opts);
}

export function cloudTiledLocal(prev, opts, nTiles) {
  const N = opts.N ?? CLOUD_N;
  const tiles = rowTiles(N, nTiles);
  const out = new Float32Array(N * N * 4);
  for (const { j0, j1 } of tiles) {
    stepCloudField(prev, { ...opts, N, j0, j1, out });
  }
  return out;
}

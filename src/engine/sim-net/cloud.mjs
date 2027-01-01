/**
 * CPU stepper for the 128x128x4 cloud tensor. Mirrors the fragment shader in
 * files/avatar/index.html (`ensureHairTriggerCloudTensor`): same wind field, RK2
 * semi-Lagrangian backtrace, shear streak, vertical coupling, orographic lift.
 *
 * GPU vs this CPU path is not bitwise (UnsignedByte texture + hardware bilinear).
 * Local CPU vs remote CPU is bitwise: both run this function.
 */

export const CLOUD_N = 128;
export const CLOUD_SPAN = 9600;
export const CLOUD_ALTS = [305, 390, 475, 560];

function clamp(v, a, b) {
  return Math.max(a, Math.min(b, v));
}
function fract(x) {
  return x - Math.floor(x);
}
function mix(a, b, t) {
  return a + (b - a) * t;
}
function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function selCloudWind3(px, py, pz, w0, wz0, swirl) {
  const w0c = clamp(w0, -18, 18);
  const wz0c = clamp(wz0, -18, 18);
  const sw = clamp(swirl, -12, 12);
  const yS = clamp((py - 250) * 0.42, 0, 160);
  const xm = px * 0.0024;
  const zm = pz * 0.0024;
  const wx =
    w0c * (0.52 + 0.018 * yS) +
    sw * 3.4 * Math.sin(zm * 1.6 + 0.022 * yS) * Math.cos(xm * 1.2) +
    1.6 * sw * Math.cos(zm * 0.9 - 0.034 * yS);
  const wy = 0.48 * sw * Math.cos(xm * 1.8) * Math.sin(zm * 1.7) + 0.35 * Math.sin(xm * 2.4 - zm * 1.5);
  const wz =
    wz0c * (0.58 + 0.017 * yS) +
    sw * 3.4 * Math.cos(xm * 1.5 - 0.019 * yS) * Math.sin(zm * 1.7) -
    1.5 * sw * Math.sin(xm * 1.1 + 0.028 * yS);
  return [wx, wy, wz];
}

function ctHash(px, py) {
  let x = fract(px * 0.1031);
  let y = fract(py * 0.103);
  const d = x * (y + 33.33) + y * (x + 33.33);
  x += d;
  y += d;
  return fract((x + y) * x);
}

function ctNoise(px, py) {
  const ix = Math.floor(px), iy = Math.floor(py);
  let fx = px - ix, fy = py - iy;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  return mix(
    mix(ctHash(ix, iy), ctHash(ix + 1, iy), fx),
    mix(ctHash(ix, iy + 1), ctHash(ix + 1, iy + 1), fx),
    fy,
  );
}

function ctSeedField(xzx, xzz, altFactor, cover) {
  const px = xzx * 0.00078, pz = xzz * 0.00078;
  const f = 0.54 * ctNoise(px, pz) + 0.3 * ctNoise(px * 2.13 + 5.7, pz * 2.13 + 5.7) + 0.16 * ctNoise(px * 4.31 + 11.3, pz * 4.31 + 11.3);
  const thresh = 0.58 - 0.34 * cover + 0.11 * altFactor;
  return smoothstep(thresh, thresh + 0.24, f);
}

/** Periodic bilinear sample of RGBA Float32 field, uv in 0..1 after fract. */
function sampleBilinear(field, N, u, v) {
  u = fract(u);
  v = fract(v);
  const x = u * N - 0.5;
  const y = v * N - 0.5;
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const tx = x - x0, ty = y - y0;
  const wrap = (i) => ((i % N) + N) % N;
  const i00 = (wrap(y0) * N + wrap(x0)) * 4;
  const i10 = (wrap(y0) * N + wrap(x0 + 1)) * 4;
  const i01 = (wrap(y0 + 1) * N + wrap(x0)) * 4;
  const i11 = (wrap(y0 + 1) * N + wrap(x0 + 1)) * 4;
  const out = [0, 0, 0, 0];
  for (let c = 0; c < 4; c++) {
    out[c] = mix(mix(field[i00 + c], field[i10 + c], tx), mix(field[i01 + c], field[i11 + c], tx), ty);
  }
  return out;
}

export function seedCloudField(cover = 0.5, N = CLOUD_N) {
  const field = new Float32Array(N * N * 4);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const u = (i + 0.5) / N, v = (j + 0.5) / N;
      const xz = (u - 0.5) * CLOUD_SPAN, zz = (v - 0.5) * CLOUD_SPAN;
      const k = (j * N + i) * 4;
      field[k] = ctSeedField(xz, zz, 0, cover);
      field[k + 1] = ctSeedField(xz + 45, zz + 20, 0.25, cover);
      field[k + 2] = ctSeedField(xz + 95, zz + 45, 0.55, cover);
      field[k + 3] = ctSeedField(xz + 150, zz + 70, 0.85, cover);
    }
  }
  return field;
}

/**
 * One cloud step. `prev` and return value are Float32Array N*N*4.
 * Rows [j0, j1) may be computed alone; other rows of `out` are left untouched
 * when `out` is provided (used by tiled peers). Periodic domain: samples wrap.
 */
export function stepCloudField(prev, { dt = 0.016, time = 0, w0 = 3.5, wz0 = 2.8, swirl = 2.8, cover = 0.5, N = CLOUD_N, j0 = 0, j1 = N, out = null } = {}) {
  const dst = out ?? new Float32Array(N * N * 4);
  const dtSim = clamp(dt, 0.001, 0.06) * 6.5;
  const eps = 75;
  for (let j = j0; j < j1; j++) {
    for (let i = 0; i < N; i++) {
      const u = (i + 0.5) / N, v = (j + 0.5) / N;
      const xz = (u - 0.5) * CLOUD_SPAN, zz = (v - 0.5) * CLOUD_SPAN;
      const adv = [0, 0, 0, 0];
      const wyArr = [0, 0, 0, 0];
      const shearArr = [0, 0, 0, 0];
      const divArr = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        const yk = CLOUD_ALTS[k];
        const vC = selCloudWind3(xz, yk, zz, w0, wz0, swirl);
        const vEx = selCloudWind3(xz + eps, yk, zz, w0, wz0, swirl);
        const vEz = selCloudWind3(xz, yk, zz + eps, w0, wz0, swirl);
        const dvx_dx = (vEx[0] - vC[0]) / eps;
        const dvz_dx = (vEx[2] - vC[2]) / eps;
        const dvx_dz = (vEz[0] - vC[0]) / eps;
        const dvz_dz = (vEz[2] - vC[2]) / eps;
        const divH = dvx_dx + dvz_dz;
        const shearNorm = Math.hypot(dvx_dx - dvz_dz, dvz_dx + dvx_dz);
        const vMid = selCloudWind3(xz - 0.5 * vC[0] * dtSim, yk, zz - 0.5 * vC[2] * dtSim, w0, wz0, swirl);
        const depX = xz - vMid[0] * dtSim, depZ = zz - vMid[2] * dtSim;
        const depUvU = fract(depX / CLOUD_SPAN + 0.5), depUvV = fract(depZ / CLOUD_SPAN + 0.5);
        const sDep = sampleBilinear(prev, N, depUvU, depUvV);
        const sl = Math.hypot(vMid[0], vMid[2]) || 1e-4;
        const shearDirX = (vMid[0] + 1e-4) / sl, shearDirZ = vMid[2] / sl;
        const streak = Math.min(110, shearNorm * 26000 * dtSim);
        const stU = fract((depX - shearDirX * streak) / CLOUD_SPAN + 0.5);
        const stV = fract((depZ - shearDirZ * streak) / CLOUD_SPAN + 0.5);
        const sStreak = sampleBilinear(prev, N, stU, stV);
        const sm = clamp(shearNorm * 140, 0, 0.42);
        const sMix = [
          mix(sDep[0], Math.max(sDep[0], sStreak[0] * 0.92), sm),
          mix(sDep[1], Math.max(sDep[1], sStreak[1] * 0.92), sm),
          mix(sDep[2], Math.max(sDep[2], sStreak[2] * 0.92), sm),
          mix(sDep[3], Math.max(sDep[3], sStreak[3] * 0.92), sm),
        ];
        adv[k] = sMix[k];
        wyArr[k] = vC[1];
        shearArr[k] = shearNorm;
        divArr[k] = divH;
      }
      const islandLift =
        Math.exp(-(xz * xz + zz * zz) / (1150 * 1150)) *
        Math.max(0, ((w0 + 1e-4) / Math.hypot(w0 + 1e-4, wz0)) * (-xz / Math.hypot(xz + 1e-3, zz))) *
        0.16;
      const eqShiftX = xz - w0 * (time * 3.8), eqShiftZ = zz - wz0 * (time * 3.8);
      const dstK = (j * N + i) * 4;
      for (let k = 0; k < 4; k++) {
        const below = k === 0 ? adv[0] : adv[k - 1];
        const above = k === 3 ? 0 : adv[k + 1];
        const updraft = Math.max(0, wyArr[k]) + (k <= 1 ? islandLift : 0) + Math.max(0, -divArr[k] * 18);
        const downdraft = Math.max(0, -wyArr[k]) + Math.max(0, divArr[k] * 18);
        const eq = ctSeedField(eqShiftX + k * 52, eqShiftZ + k * 24, k * 0.28, cover);
        const val =
          adv[k] +
          dtSim * (0.022 * updraft * (below - adv[k] * 0.55) - 0.018 * downdraft * (adv[k] - above * 0.5)) +
          (eq - adv[k]) * clamp(dtSim * 0.0045, 0, 0.04);
        dst[dstK + k] = clamp(val, 0, 1);
      }
    }
  }
  return dst;
}

export function maxAbsDiffF32(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

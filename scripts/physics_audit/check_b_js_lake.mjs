import {
  sel_swe_step_h_js as stepH,
  sel_swe_step_qx_js as stepQx,
  sel_swe_step_qz_js as stepQz,
  sel_swe_wave_speed_js as waveSpeed,
  sel_terrain_seeded_js as terrainSeeded,
} from "../../files/avatar/sel_ballistics_webgl.js";

const N = 32;
const span = 3400;
const dx = span / N;
const seed = 12345, c0 = 1.15, c1 = 0.92, c2 = 12.0, sea = 2.88;
const b = new Float64Array(N * N);
const h = new Float64Array(N * N);
const qx = new Float64Array(N * N);
const qz = new Float64Array(N * N);
for (let j = 0; j < N; j++) {
  for (let i = 0; i < N; i++) {
    const k = j * N + i;
    b[k] = terrainSeeded(-span / 2 + (i + 0.5) * dx, -span / 2 + (j + 0.5) * dx, seed, c0, c1, c2);
    h[k] = Math.max(0, sea - b[k]);
  }
}
const dt = 0.2 * dx / 40.0;
const dtDx = dt / dx;
function step(h, qx, qz) {
  const hn = new Float64Array(N * N), xn = new Float64Array(N * N), zn = new Float64Array(N * N);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const k = j * N + i;
      const nb = (ii, jj, fx, fz) => {
        if (ii < 0 || ii >= N || jj < 0 || jj >= N) return [h[k], fx ? -qx[k] : qx[k], fz ? -qz[k] : qz[k], b[k]];
        const m = jj * N + ii;
        return [h[m], qx[m], qz[m], b[m]];
      };
      const w = nb(i - 1, j, true, false), e = nb(i + 1, j, true, false), s = nb(i, j - 1, false, true), n = nb(i, j + 1, false, true);
      const args = [h[k], qx[k], qz[k], b[k], ...w, ...e, ...s, ...n, dtDx];
      hn[k] = stepH(...args); xn[k] = stepQx(...args); zn[k] = stepQz(...args);
    }
  }
  return [hn, xn, zn];
}
let H = h, X = qx, Z = qz;
let maxU = 0, minH = Infinity, maxEta = 0;
const eta0 = new Float64Array(N * N);
for (let k = 0; k < N * N; k++) eta0[k] = h[k] + b[k];
const steps = 200;
for (let s = 0; s < steps; s++) {
  [H, X, Z] = step(H, X, Z);
  for (let k = 0; k < N * N; k++) {
    minH = Math.min(minH, H[k]);
    maxEta = Math.max(maxEta, Math.abs(H[k] + b[k] - eta0[k]));
    if (H[k] >= 1e-3) maxU = Math.max(maxU, Math.abs(X[k] / H[k]), Math.abs(Z[k] / H[k]));
  }
}
let vol = 0;
for (let k = 0; k < N * N; k++) vol += H[k];
process.stdout.write(JSON.stringify({
  N, steps, dt, dx, maxU, minH, maxEtaDrift: maxEta, volume: vol * dx * dx,
}));

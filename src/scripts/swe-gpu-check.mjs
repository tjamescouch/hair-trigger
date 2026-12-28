#!/usr/bin/env node
/**
 * GPU checks for the simulated ocean (shallow-water M1/M2, src/sel/SHALLOW_WATER_PLAN.md), in a real browser over the
 * Chrome DevTools protocol. It does not start anything: run a static server on files/web and a Chrome with
 * --remote-debugging-port and --mute-audio first, e.g.
 *   (cd files/web && python3 -m http.server 18731 --bind 127.0.0.1) &
 *   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --mute-audio \
 *     --remote-debugging-port=19333 --user-data-dir=/tmp/ht-swe-chrome &
 *   node src/scripts/swe-gpu-check.mjs 19333 "http://127.0.0.1:18731/index.html?g=ht&swe=1"   # or add &swe_n=512
 *   node src/scripts/swe-gpu-check.mjs 19333 "<same url>" --flow   # M2: currents, vorticity, ring wave (open, forced)
 * Speech is stubbed before the page loads. Stop the server and Chrome by PID afterwards.
 *
 * Measures, through the page's window.__htSwe test hooks: wall time of 400 substeps (synchronised by a readback),
 * the GPU second-order step vs the generated float64 JS step (same SEL code) after 1/10/30 steps, mass with closed walls over 2000
 * steps from a 4 m hump at the coast, lake at rest over 2000 steps, and a synchronous compile of a fresh step program.
 */

// Runs inside the page.
async function pageCheck() {
    const H = window.__htSwe; const st = H.state();
    const out = { N: st.N, dx: st.dx, dt: st.dt, hMax: st.hMax, floatOk: st.floatOk, compileAsyncMs: st.stats.compileMs, statsBefore: JSON.parse(JSON.stringify(st.stats)) };
    H.setPaused(true);
    // --- cost per substep: K steps then a 1-texel readback (waits for the GPU) ---
    const sync = () => { H.read(); };
    const timeSteps = (K) => { sync(); const t0 = performance.now(); H.step(K); sync(); return performance.now() - t0; };
    timeSteps(5);
    const base = []; for (let r = 0; r < 3; r++) { sync(); const t0 = performance.now(); sync(); base.push(performance.now() - t0); }
    const runs = []; for (let r = 0; r < 3; r++) runs.push(timeSteps(400));
    out.readbackMs = base; out.ms400 = runs;
    // --- GPU vs CPU (float64 JS from the same generated SEL code), closed walls, no impulses ---
    const M = await import('/sel_ballistics_webgl.js');
    H.setClosed(true);
    const N = st.N, dx = st.dx;
    const bed = H.readBed();
    const s0 = H.read();
    // Second-order step (M2) in float64 from the same generated SEL kernels: SSP-RK2 of MUSCL face fluxes, closed
    // walls with two mirrored ghost cells (as src/training/swe_checks.mjs, stage2).
    const PX = N + 4;
    const pad = { h: new Float64Array(PX*PX), x: new Float64Array(PX*PX), z: new Float64Array(PX*PX), b: new Float64Array(PX*PX) };
    const Fx = [0,1,2,3].map(() => new Float64Array((N+1)*N)), Fz = [0,1,2,3].map(() => new Float64Array(N*(N+1)));
    const fill = (h, qx, qz) => {
      for (let pj = 0; pj < PX; pj++) for (let pi = 0; pi < PX; pi++) {
        let i = pi - 2, j = pj - 2, fx = false, fz = false;
        if (i < 0) { i = -1 - i; fx = true; } else if (i >= N) { i = 2*N - 1 - i; fx = true; }
        if (j < 0) { j = -1 - j; fz = true; } else if (j >= N) { j = 2*N - 1 - j; fz = true; }
        const k = j*N + i, p = pj*PX + pi;
        pad.h[p] = h[k]; pad.x[p] = fx ? -qx[k] : qx[k]; pad.z[p] = fz ? -qz[k] : qz[k]; pad.b[p] = bed[k];
      }
    };
    const F = [M.sel_swe2_face_h_js, M.sel_swe2_face_qn_l_js, M.sel_swe2_face_qn_r_js, M.sel_swe2_face_qt_js];
    const stage = (h0, x0, z0, h, qx, qz, dtDx, w) => {
      fill(h, qx, qz);
      const H = pad.h, X = pad.x, Z = pad.z, B = pad.b;
      for (let j = 0; j < N; j++) for (let i = 0; i <= N; i++) {
        const a = (j+2)*PX + i, b1 = a+1, c = a+2, d = a+3;
        const r = [H[a],X[a],Z[a],B[a],H[b1],X[b1],Z[b1],B[b1],H[c],X[c],Z[c],B[c],H[d],X[d],Z[d],B[d]];
        for (let f = 0; f < 4; f++) Fx[f][j*(N+1)+i] = F[f](...r);
      }
      for (let j = 0; j <= N; j++) for (let i = 0; i < N; i++) {
        const a = j*PX + i + 2, b1 = a+PX, c = a+2*PX, d = a+3*PX;
        const r = [H[a],Z[a],X[a],B[a],H[b1],Z[b1],X[b1],B[b1],H[c],Z[c],X[c],B[c],H[d],Z[d],X[d],B[d]];
        for (let f = 0; f < 4; f++) Fz[f][j*N+i] = F[f](...r);
      }
      const h2 = new Float64Array(N*N), x2 = new Float64Array(N*N), z2 = new Float64Array(N*N);
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const k = j*N+i, p = (j+2)*PX+i+2, fe = j*(N+1)+i+1, fw = j*(N+1)+i, fn = (j+1)*N+i, fs = j*N+i;
        const sx = M.sel_swe2_src_js(H[p-1], B[p-1], H[p], B[p], H[p+1], B[p+1]);
        const sz = M.sel_swe2_src_js(H[p-PX], B[p-PX], H[p], B[p], H[p+PX], B[p+PX]);
        h2[k] = M.sel_swe2_stage_h_js(h0[k], h[k], Fx[0][fe], Fx[0][fw], Fz[0][fn], Fz[0][fs], dtDx, w);
        x2[k] = M.sel_swe2_stage_q_js(x0[k], qx[k], Fx[1][fe], Fx[2][fw], Fz[3][fn], Fz[3][fs], sx, dtDx, w);
        z2[k] = M.sel_swe2_stage_q_js(z0[k], qz[k], Fx[3][fe], Fx[3][fw], Fz[1][fn], Fz[2][fs], sz, dtDx, w);
      }
      return [h2, x2, z2];
    };
    const cpuStep = (h, qx, qz, dtDx) => {
      const [h1, x1, z1] = stage(h, qx, qz, h, qx, qz, dtDx, 0.0);
      return stage(h, qx, qz, h1, x1, z1, dtDx, 0.5);
    };
    let ch = new Float64Array(N*N), cx = new Float64Array(N*N), cz = new Float64Array(N*N);
    for (let k = 0; k < N*N; k++) { ch[k]=s0[4*k]; cx[k]=s0[4*k+1]; cz[k]=s0[4*k+2]; }
    const dtFix = st.dt;
    const cmp = [];
    let done = 0;
    for (const target of [1, 10, 30]) {
      while (done < target) { [ch,cx,cz] = cpuStep(ch,cx,cz,dtFix/dx); done++; }
      H.write(s0); H.step(target, dtFix);
      const g = H.read();
      let maxDh = 0, maxDq = 0, maxQ = 0, mG = 0, mC = 0;
      for (let k = 0; k < N*N; k++) {
        maxDh = Math.max(maxDh, Math.abs(g[4*k]-ch[k]));
        maxDq = Math.max(maxDq, Math.abs(g[4*k+1]-cx[k]), Math.abs(g[4*k+2]-cz[k]));
        maxQ = Math.max(maxQ, Math.abs(cx[k]), Math.abs(cz[k]));
        mG += g[4*k]; mC += ch[k];
      }
      cmp.push({ steps: target, maxAbsDh_m: maxDh, maxAbsDq: maxDq, maxAbsQ: maxQ, relMassDiff: (mG-mC)/mC });
    }
    out.gpuVsCpu = cmp;
    // --- mass: closed walls, lake at rest + 4 m Gaussian hump near the coast, 2000 steps ---
    const eta0 = st.stepUniforms.u_eta0.value;
    // pick a coastal wet cell: wet, with a dry cell within 6 cells, closest to the centre
    let best = -1, bestR = 1e9;
    for (let j = 8; j < N-8; j += 2) for (let i = 8; i < N-8; i += 2) {
      const k = j*N+i; if (bed[k] > eta0 - 3) continue;
      let nearDry = false; for (let d = -6; d <= 6 && !nearDry; d += 3) for (let e = -6; e <= 6; e += 3) if (bed[(j+d)*N+i+e] > eta0 + 0.5) { nearDry = true; break; }
      if (!nearDry) continue;
      const r = Math.hypot(i-N/2, j-N/2); if (r < bestR) { bestR = r; best = k; }
    }
    const ci = best % N, cj = Math.floor(best / N);
    const lake = new Float32Array(N*N*4);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const k = j*N+i; const r2 = ((i-ci)**2 + (j-cj)**2) / 16;
      const h = Math.max(0, eta0 - bed[k]);
      lake[4*k] = h > 0 ? h + 4*Math.exp(-r2) : 0; lake[4*k+3] = 1;
    }
    H.write(lake);
    const vol = (a) => { let m = 0; for (let k = 0; k < N*N; k++) m += a[4*k]; return m * dx * dx; };
    const minH = (a) => { let m = Infinity; for (let k = 0; k < N*N; k++) m = Math.min(m, a[4*k]); return m; };
    const cflOf = (a) => { let m = 0; for (let k = 0; k < N*N; k++) m = Math.max(m, M.sel_swe_wave_speed_js(a[4*k], a[4*k+1], a[4*k+2])); return m * st.dt / dx; };
    const a0 = H.read(); const V0 = vol(a0);
    const mass = [{ step: 0, V: V0, minH: minH(a0), cfl: cflOf(a0) }];
    let wetFlood = 0;
    for (const chk of [100, 500, 1000, 2000]) {
      H.step(chk - mass[mass.length-1].step, st.dt);
      const a = H.read();
      mass.push({ step: chk, V: vol(a), relDV: (vol(a)-V0)/V0, minH: minH(a), cfl: cflOf(a) });
    }
    out.massHump = { cell: [ci, cj], world: [(ci+0.5)*dx-1700, (cj+0.5)*dx-1700], mass };
    // --- lake at rest on the GPU, closed walls, 2000 steps ---
    const lr = new Float32Array(N*N*4);
    for (let k = 0; k < N*N; k++) { lr[4*k] = Math.max(0, eta0 - bed[k]); lr[4*k+3] = 1; }
    H.write(lr);
    const L0 = H.read(); const LV0 = vol(L0);
    H.step(2000, st.dt);
    const L1 = H.read();
    let maxU = 0, maxDeta = 0;
    for (let k = 0; k < N*N; k++) { const h = L1[4*k]; if (h < 1e-3) continue; maxU = Math.max(maxU, Math.abs(L1[4*k+1]/h), Math.abs(L1[4*k+2]/h)); maxDeta = Math.max(maxDeta, Math.abs(h + bed[k] - eta0)); }
    out.lakeAtRest = { steps: 2000, maxU, maxAbsEtaErr: maxDeta, relDV: (vol(L1)-LV0)/LV0 };
    // --- compile time probe ---
    out.compileProbeMs = [H.compileProbe(), H.compileProbe(), H.compileProbe()];
    H.setClosed(false); H.reseed(); H.setPaused(false);
    return out;
  }


// M2: what the forced, open solver does (run after pageCheck). Spins the live state up by stepping synchronously
// (simulated time runs faster than real time here), then measures currents and vorticity, overall and in straits
// (wet cells with land within 6 cells on both sides along x or along z), and a ring wave from a test htSweImpact,
// isolated as the difference between a run with the impact and the same run without it.
async function flowCheck(spinSteps, sampleSteps, every) {
  const H = window.__htSwe; const st = H.state(); const N = st.N, dx = st.dx;
  H.setPaused(true); H.setClosed(false);
  const bed = H.readBed();
  const eta0 = st.stepUniforms.u_eta0.value;
  const t0 = performance.now();
  H.step(spinSteps);
  const out = { N, dx, dt: st.dt, spinSteps, spinSimS: spinSteps * st.dt, spinWallMs: Math.round(performance.now() - t0) };
  const inner = (i, j) => Math.max(Math.abs((i + 0.5) * dx - 1700), Math.abs((j + 0.5) * dx - 1700)) < 1400;
  const dry = (k) => bed[k] > eta0;
  const strait = new Uint8Array(N * N);
  for (let j = 6; j < N - 6; j++) for (let i = 6; i < N - 6; i++) {
    const k = j * N + i; if (dry(k) || !inner(i, j)) continue;
    let w = false, e = false, s = false, n = false;
    for (let d = 1; d <= 6; d++) { w ||= dry(k - d); e ||= dry(k + d); s ||= dry(k - d * N); n ||= dry(k + d * N); }
    if ((w && e) || (s && n)) strait[k] = 1;
  }
  const samples = [];
  const pct = (a, q) => { if (!a.length) return null; const b = Float64Array.from(a).sort(); return b[Math.min(b.length - 1, Math.floor(q * b.length))]; };
  for (let n = 0; n <= sampleSteps; n += every) {
    if (n > 0) H.step(every);
    const a = H.read();
    const u = (k) => a[4 * k + 1] / a[4 * k], v = (k) => a[4 * k + 2] / a[4 * k];
    const spAll = [], spStr = [], wAll = [], wStr = [];
    let maxSp = 0, maxAt = null, maxW = 0, maxWAt = null;
    for (let j = 1; j < N - 1; j++) for (let i = 1; i < N - 1; i++) {
      const k = j * N + i; if (!inner(i, j) || a[4 * k] < 0.5) continue;
      const sp = Math.hypot(u(k), v(k)); spAll.push(sp); if (strait[k]) spStr.push(sp);
      if (sp > maxSp) { maxSp = sp; maxAt = [Math.round((i + 0.5) * dx - 1700), Math.round((j + 0.5) * dx - 1700), +a[4 * k].toFixed(2)]; }
      if (a[4 * (k - 1)] < 0.5 || a[4 * (k + 1)] < 0.5 || a[4 * (k - N)] < 0.5 || a[4 * (k + N)] < 0.5) continue;
      const w = (v(k + 1) - v(k - 1)) / (2 * dx) - (u(k + N) - u(k - N)) / (2 * dx);
      wAll.push(Math.abs(w)); if (strait[k]) wStr.push(Math.abs(w));
      if (Math.abs(w) > maxW) { maxW = Math.abs(w); maxWAt = [Math.round((i + 0.5) * dx - 1700), Math.round((j + 0.5) * dx - 1700)]; }
    }
    samples.push({ simS: +((spinSteps + n) * st.dt).toFixed(1), wetCells: spAll.length, straitCells: spStr.length,
      speed: { p50: pct(spAll, 0.5), p95: pct(spAll, 0.95), p99: pct(spAll, 0.99), max: maxSp, maxAt },
      speedStraits: { p50: pct(spStr, 0.5), p95: pct(spStr, 0.95), max: pct(spStr, 1) },
      vort: { p95: pct(wAll, 0.95), max: maxW, maxAt: maxWAt, frac_gt_0p01: wAll.filter((x) => x > 0.01).length / Math.max(1, wAll.length) },
      vortStraits: { p95: pct(wStr, 0.95), max: pct(wStr, 1) } });
  }
  out.samples = samples;
  // ring wave: a wet cell 12-25 m deep with land within 300 m on the outer coast (more than 750 m from the centre,
  // so not in one of the island's enclosed lakes), closest to the centre
  let best = -1, bestR = 1e9;
  for (let j = 30; j < N - 30; j++) for (let i = 30; i < N - 30; i++) {
    const k = j * N + i, d = eta0 - bed[k]; if (d < 12 || d > 25 || !inner(i, j)) continue;
    const rr = Math.ceil(300 / dx); let near = false;
    for (let q = -rr; q <= rr && !near; q += 2) for (let r = -rr; r <= rr; r += 2) if (q * q + r * r <= rr * rr && dry(k + q * N + r)) { near = true; break; }
    if (!near) continue;
    const R = Math.hypot(i + 0.5 - N / 2, j + 0.5 - N / 2) * dx; if (R > 750 && R < bestR) { bestR = R; best = k; }
  }
  if (best >= 0) {
    const ci = best % N, cj = Math.floor(best / N);
    const x = (ci + 0.5) * dx - 1700, z = (cj + 0.5) * dx - 1700;
    const s0 = H.read();
    const times = [2, 4, 8, 16, 32];
    const runOnce = (withImpact) => {
      H.write(s0); st.impulses.length = 0;
      const tStart = st.stepUniforms.u_time.value;
      if (withImpact) { H.setPaused(false); window.htSweImpact(x, z, "main"); H.setPaused(true); }
      const snaps = []; let done = 0;
      for (const T of times) { const n = Math.round(T / st.dt) - done; H.step(n); done += n; snaps.push(H.read()); }
      st.stepUniforms.u_time.value = tStart;
      return snaps;
    };
    const A = runOnce(true), B = runOnce(false);
    out.ring = { at: [Math.round(x), Math.round(z)], depth: +(eta0 - bed[best]).toFixed(1), byTime: times.map((T, q) => {
      let reach = 0, peakFar = 0, coastMax = 0;
      for (let k = 0; k < N * N; k++) {
        const hA = A[q][4 * k], hB = B[q][4 * k]; if (hA < 0.05 && hB < 0.05) continue;
        const d = Math.abs(hA - hB); const i = k % N, j = Math.floor(k / N);
        const r = Math.hypot(i - ci, j - cj) * dx;
        if (d > 0.05) reach = Math.max(reach, r);
        if (r > 100) peakFar = Math.max(peakFar, d);
        if (eta0 - bed[k] < 2) coastMax = Math.max(coastMax, d);
      }
      return { t: T, reach5cm_m: Math.round(reach), peakDeta_beyond100m: +peakFar.toFixed(3), maxDeta_in_cells_shallower_than_2m: +coastMax.toFixed(3) };
    }) };
    H.write(s0);
  }
  H.setPaused(false);
  return out;
}

const [port = "19333", url = "http://127.0.0.1:18731/index.html?g=ht&swe=1"] = process.argv.slice(2);
const ver = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
const ws = new WebSocket(ver.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let id = 0;
const pending = new Map();
const listeners = [];
ws.addEventListener("message", (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  else for (const l of listeners) l(m);
});
const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
  const i = ++id;
  pending.set(i, (m) => (m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result)));
  ws.send(JSON.stringify({ id: i, method, params, sessionId }));
});
const { targetId } = await send("Target.createTarget", { url: "about:blank" });
const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
const S = (m, p) => send(m, p, sessionId);
const logs = [];
listeners.push((m) => {
  if (m.sessionId !== sessionId) return;
  if (m.method === "Runtime.consoleAPICalled") logs.push(`[${m.params.type}] ` + m.params.args.map((a) => a.value ?? a.description ?? "").join(" "));
  if (m.method === "Runtime.exceptionThrown") logs.push("[exception] " + JSON.stringify(m.params.exceptionDetails).slice(0, 800));
});
await S("Runtime.enable");
await S("Page.enable");
await S("Emulation.setDeviceMetricsOverride", { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });
// Silence speech before any page script runs (the user was bothered by voices from automated sessions).
await S("Page.addScriptToEvaluateOnNewDocument", { source: `
  try {
    if (window.speechSynthesis) {
      window.speechSynthesis.speak = function () {};
      window.speechSynthesis.cancel = function () {};
    }
  } catch (e) {}
` });
const ev = async (expr, awaitPromise = true) => {
  const r = await S("Runtime.evaluate", { expression: expr, awaitPromise, returnByValue: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 1500));
  return r.result.value;
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await S("Page.navigate", { url });
try {
  for (let i = 0; i < 60; i++) {
    if (await ev("!!(window.__htSwe && window.__htSwe.state() && window.__htSwe.state().ready && window.__htSwe.state().bedReady && window.__htSwe.state().stats.steps > 20)")) break;
    await sleep(1000);
  }
  await sleep(4000);
  if (process.argv.includes("--flow")) {
    const spin = Number(process.env.SWE_SPIN || 3000), samp = Number(process.env.SWE_SAMPLE || 3000), every = Number(process.env.SWE_EVERY || 500);
    console.log(JSON.stringify(await ev(`(${flowCheck.toString()})(${spin}, ${samp}, ${every})`), null, 1));
  } else {
    console.log(JSON.stringify(await ev(`(${pageCheck.toString()})()`), null, 1));
  }
} finally {
  console.error("--- page console (last 20) ---\n" + logs.slice(-20).join("\n"));
  await send("Target.closeTarget", { targetId });
  ws.close();
}

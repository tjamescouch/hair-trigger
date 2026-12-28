#!/usr/bin/env node
/**
 * GPU checks for the simulated ocean (shallow-water M1, src/sel/SHALLOW_WATER_PLAN.md), in a real browser over the
 * Chrome DevTools protocol. It does not start anything: run a static server on files/web and a Chrome with
 * --remote-debugging-port and --mute-audio first, e.g.
 *   (cd files/web && python3 -m http.server 18731 --bind 127.0.0.1) &
 *   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --mute-audio \
 *     --remote-debugging-port=19333 --user-data-dir=/tmp/ht-swe-chrome &
 *   node src/scripts/swe-gpu-check.mjs 19333 "http://127.0.0.1:18731/index.html?g=ht&swe=1"   # or add &swe_n=512
 * Speech is stubbed before the page loads. Stop the server and Chrome by PID afterwards.
 *
 * Measures, through the page's window.__htSwe test hooks: wall time of 400 substeps (synchronised by a readback),
 * the GPU step vs the generated float64 JS step (same SEL code) after 1/10/50 steps, mass with closed walls over 2000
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
    const cpuStep = (h, qx, qz, dtDx) => {
      const h2 = new Float64Array(N*N), x2 = new Float64Array(N*N), z2 = new Float64Array(N*N);
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const k = j*N+i;
        const kw = i>0?k-1:-1, ke = i<N-1?k+1:-1, ks = j>0?k-N:-1, kn = j<N-1?k+N:-1;
        const hc=h[k], xc=qx[k], zc=qz[k], bc=bed[k];
        const hw=kw<0?hc:h[kw], xw=kw<0?-xc:qx[kw], zw=kw<0?zc:qz[kw], bw=kw<0?bc:bed[kw];
        const he=ke<0?hc:h[ke], xe=ke<0?-xc:qx[ke], ze=ke<0?zc:qz[ke], be=ke<0?bc:bed[ke];
        const hs=ks<0?hc:h[ks], xs=ks<0?xc:qx[ks], zs=ks<0?-zc:qz[ks], bs=ks<0?bc:bed[ks];
        const hn=kn<0?hc:h[kn], xn=kn<0?xc:qx[kn], zn=kn<0?-zc:qz[kn], bn=kn<0?bc:bed[kn];
        const a=[hc,xc,zc,bc,hw,xw,zw,bw,he,xe,ze,be,hs,xs,zs,bs,hn,xn,zn,bn,dtDx];
        h2[k]=M.sel_swe_step_h_js(...a); x2[k]=M.sel_swe_step_qx_js(...a); z2[k]=M.sel_swe_step_qz_js(...a);
      }
      return [h2,x2,z2];
    };
    let ch = new Float64Array(N*N), cx = new Float64Array(N*N), cz = new Float64Array(N*N);
    for (let k = 0; k < N*N; k++) { ch[k]=s0[4*k]; cx[k]=s0[4*k+1]; cz[k]=s0[4*k+2]; }
    const dtFix = st.dt;
    const cmp = [];
    let done = 0;
    for (const target of [1, 10, 50]) {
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
  console.log(JSON.stringify(await ev(`(${pageCheck.toString()})()`), null, 1));
} finally {
  console.error("--- page console (last 20) ---\n" + logs.slice(-20).join("\n"));
  await send("Target.closeTarget", { targetId });
  ws.close();
}

#!/usr/bin/env node
/**
 * Local vs 1-node vs N-node step times for aim, SWE step2, and the CPU cloud kernel.
 * Starts peers on localhost. Reports honest numbers; LAN fabric is not this machine.
 *
 *   node src/scripts/sim-net-bench.mjs
 */

import { spawn } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { SimNetSession } from "../engine/sim-net/session.mjs";
import { cloneSwe, runAim, runSweStep, runCloudStep, seedCloudField } from "../engine/sim-net/kernels.mjs";
import { createHairTriggerWorld } from "../web/browser-arena.mjs";
import { terrainLake } from "../training/swe_checks.mjs";

function median(xs) {
  const a = [...xs].sort((x, y) => x - y);
  return a[Math.floor(a.length / 2)];
}

async function timeit(fn, n = 7) {
  await fn(); // warmup
  const xs = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    await fn();
    xs.push(performance.now() - t0);
  }
  return { medianMs: median(xs), samples: xs.map((x) => Math.round(x * 100) / 100) };
}

const N_PEERS = 3;
const peerScript = join(dirname(fileURLToPath(import.meta.url)), "..", "engine", "sim-net", "peer.mjs");
const children = [];
const peers = [];
for (let i = 0; i < N_PEERS; i++) {
  const port = 42880 + i;
  const child = spawn(process.execPath, [peerScript, "--port", String(port), "--no-discovery"], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  children.push(child);
  const url = `ws://127.0.0.1:${port}`;
  const t0 = Date.now();
  let up = false;
  while (Date.now() - t0 < 8000) {
    try {
      const s = new SimNetSession();
      if (await s.attach([url], { timeoutMs: 300 })) { up = true; s.close(); break; }
    } catch {}
    await new Promise((r) => setTimeout(r, 80));
  }
  if (!up) throw new Error(`peer on ${port} did not start`);
  peers.push({ url, close: async () => {} });
}

const w = createHairTriggerWorld(51515);
const aimArgs = [
  w.lily_x, (w.lily_y ?? 0) + 0.8, w.lily_z,
  w.twin_x, w.twin_y ?? 0, w.twin_z,
  w.wind_w0, w.wind_wz0, w.wind_swirl, [],
  w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2,
];
const lake64 = terrainLake(64, 3400, { seed: w.terrain_seed, c0: w.terrain_c0, c1: w.terrain_c1, c2: w.terrain_c2, sea: w.sea_level });
const lake256 = terrainLake(256, 3400, { seed: w.terrain_seed, c0: w.terrain_c0, c1: w.terrain_c1, c2: w.terrain_c2, sea: w.sea_level });
const cloud0 = seedCloudField(0.5);
const cloudOpts = { dt: 0.016, time: 0.5, w0: w.wind_w0, wz0: w.wind_wz0, swirl: w.wind_swirl, cover: 0.5 };

const one = new SimNetSession();
await one.attach([peers[0].url]);
const many = new SimNetSession();
await many.attach(peers.map((p) => p.url));

const report = {
  machine: `${process.platform} ${process.arch} cpus=${(await import("node:os")).cpus().length}`,
  note: "Each peer is a separate Node process on this same machine, over loopback. These numbers do not measure the owner's Mac/Windows LAN.",
  aim_one_shot: {},
  aim_salvo_8: {},
  swe_64: {},
  swe_256: {},
  cloud_128: {},
};

report.aim_one_shot.local = await timeit(() => runAim(aimArgs), 5);
report.aim_one_shot.one_node = await timeit(() => one.solveAim(aimArgs), 5);
report.aim_one_shot.n_node = await timeit(() => many.solveAim(aimArgs), 5);

const salvo = Array.from({ length: 8 }, (_, i) => {
  const a = [...aimArgs];
  a[3] = aimArgs[3] + i * 4;
  return a;
});
report.aim_salvo_8.local = await timeit(() => salvo.map((a) => runAim(a)), 4);
report.aim_salvo_8.one_node = await timeit(() => one.solveAimBatch(salvo), 4);
report.aim_salvo_8.n_node = await timeit(() => many.solveAimBatch(salvo), 4);

async function sweBench(lake, label) {
  const dtDx = 0.04 / lake.dx;
  report[label].local = await timeit(() => runSweStep(lake.s, lake.b, dtDx), 6);
  report[label].one_node = await timeit(() => one.stepSwe(cloneSwe(lake.s), lake.b, dtDx, { tiles: false }), 6);
  report[label].n_node = await timeit(() => many.stepSwe(cloneSwe(lake.s), lake.b, dtDx, { tiles: true }), 6);
}
await sweBench(lake64, "swe_64");
await sweBench(lake256, "swe_256");

report.cloud_128.local = await timeit(() => runCloudStep(cloud0, cloudOpts), 5);
report.cloud_128.one_node = await timeit(() => one.stepCloud(cloud0, cloudOpts), 5);
report.cloud_128.n_node = await timeit(() => many.stepCloud(cloud0, cloudOpts), 5);

one.close();
many.close();
for (const c of children) {
  try { c.kill("SIGTERM"); } catch {}
}

function line(name, row) {
  const loc = row.local.medianMs.toFixed(2);
  const oneN = row.one_node.medianMs.toFixed(2);
  const nN = row.n_node.medianMs.toFixed(2);
  const vs1 = (row.local.medianMs / row.one_node.medianMs).toFixed(2);
  const vsN = (row.local.medianMs / row.n_node.medianMs).toFixed(2);
  console.log(`${name.padEnd(16)} local ${loc} ms   1-node ${oneN} ms (${vs1}x)   ${N_PEERS}-node ${nN} ms (${vsN}x)`);
}

console.log(`sim-net bench  ${report.machine}`);
console.log(report.note);
line("aim 1 shot", report.aim_one_shot);
line("aim salvo 8", report.aim_salvo_8);
line("swe 64² step", report.swe_64);
line("swe 256² step", report.swe_256);
line("cloud 128²", report.cloud_128);
console.log(JSON.stringify(report, null, 2));

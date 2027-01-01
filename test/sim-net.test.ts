import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("sim-net: remote kernels match local, mesh survives a drop", async () => {
  const { startPeer } = await import(join(repoRoot, "src", "engine", "sim-net", "peer.mjs"));
  const { SimNetSession } = await import(join(repoRoot, "src", "engine", "sim-net", "session.mjs"));
  const K = await import(join(repoRoot, "src", "engine", "sim-net", "kernels.mjs"));
  const { createHairTriggerWorld, solvePureSelArgminAim } = await import(join(repoRoot, "src", "web", "browser-arena.mjs"));
  const S = await import(join(repoRoot, "src", "training", "swe_checks.mjs"));
  const { seedCloudField, stepCloudField, maxAbsDiffF32 } = await import(join(repoRoot, "src", "engine", "sim-net", "cloud.mjs"));

  let peerA: any, peerB: any, peerC: any;
  const ports = { a: 42772, b: 42773, c: 42774 };

  before(async () => {
    peerA = await startPeer({ port: ports.a, discovery: false, id: "peer-a" });
    peerB = await startPeer({ port: ports.b, discovery: false, id: "peer-b" });
    peerC = await startPeer({ port: ports.c, discovery: false, id: "peer-c" });
  });
  after(async () => {
    await peerA?.close();
    await peerB?.close();
    await peerC?.close();
  });

  it("tiled local step2 matches whole-grid step2 bitwise (64², 3 tiles, 8 steps)", () => {
    const w = createHairTriggerWorld(12345);
    const { s, b, dx } = S.terrainLake(64, 3400, { seed: w.terrain_seed, c0: w.terrain_c0, c1: w.terrain_c1, c2: w.terrain_c2, sea: w.sea_level });
    let a = s, c = K.cloneSwe(s);
    for (let n = 0; n < 8; n++) {
      const dtDx = 0.05 / dx;
      a = S.step2(a, b, dtDx);
      c = K.step2TiledLocal(c, b, dtDx, 3);
    }
    assert.equal(K.sweEqual(a, c), true, `tiled vs full max abs ${K.sweMaxAbs(a, c)}`);
  });

  it("tiled local cloud step matches whole-grid cloud step bitwise (128², 4 tiles)", () => {
    const prev = seedCloudField(0.5);
    const opts = { dt: 0.016, time: 1.2, w0: 3.5, wz0: -2.5, swirl: 2.2, cover: 0.5 };
    const full = stepCloudField(prev, opts);
    const tiled = K.cloudTiledLocal(prev, opts, 4);
    assert.equal(maxAbsDiffF32(full, tiled), 0);
  });

  it("remote aim matches local solvePureSelArgminAim bitwise on 4 boards", async () => {
    const session = new SimNetSession();
    const n = await session.attach([peerA.url]);
    assert.equal(n, 1);
    const seeds = [51515, 12345, 40000, 77777];
    for (const seed of seeds) {
      const w = createHairTriggerWorld(seed);
      const args = [
        w.lily_x, (w.lily_y ?? 0) + 0.8, w.lily_z,
        w.twin_x, w.twin_y ?? 0, w.twin_z,
        w.wind_w0, w.wind_wz0, w.wind_swirl, [],
        w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2,
      ];
      const local = solvePureSelArgminAim(...args);
      const remote = await session.solveAim(args);
      assert.equal(remote.elDeg, local.elDeg);
      assert.equal(remote.azDeg, local.azDeg);
      assert.equal(remote.speed, local.speed);
      assert.equal(remote.missM, local.missM);
      assert.equal(remote.elRaw, local.elRaw);
      assert.equal(remote.azRaw, local.azRaw);
      assert.equal(remote.spdRaw, local.spdRaw);
      assert.deepEqual(remote.hit, local.hit);
    }
    session.close();
  });

  it("remote 1-node and 3-node SWE step2 match local bitwise (32², 6 steps)", async () => {
    const w = createHairTriggerWorld(12345);
    const lake = S.terrainLake(32, 3400, { seed: w.terrain_seed, c0: w.terrain_c0, c1: w.terrain_c1, c2: w.terrain_c2, sea: w.sea_level });
    const dtDx = 0.04 / lake.dx;

    const one = new SimNetSession();
    assert.equal(await one.attach([peerA.url]), 1);
    let local = lake.s, remote1 = K.cloneSwe(lake.s), remoteN = K.cloneSwe(lake.s);
    for (let i = 0; i < 6; i++) local = S.step2(local, lake.b, dtDx);
    for (let i = 0; i < 6; i++) remote1 = await one.stepSwe(remote1, lake.b, dtDx, { tiles: false });
    assert.equal(K.sweMaxAbs(local, remote1), 0, "1-node SWE must be bitwise equal");
    one.close();

    const many = new SimNetSession();
    assert.equal(await many.attach([peerA.url, peerB.url, peerC.url]), 3);
    for (let i = 0; i < 6; i++) remoteN = await many.stepSwe(remoteN, lake.b, dtDx, { tiles: true });
    assert.equal(K.sweMaxAbs(local, remoteN), 0, `3-node tiled SWE max abs ${K.sweMaxAbs(local, remoteN)}`);
    many.close();
  });

  it("remote cloud step matches local CPU stepper bitwise (1-node and 3-node)", async () => {
    const prev = seedCloudField(0.55);
    const opts = { dt: 0.02, time: 0.4, w0: 4.0, wz0: 1.5, swirl: 2.8, cover: 0.55, N: 128 };
    const local = stepCloudField(prev, opts);

    const one = new SimNetSession();
    await one.attach([peerA.url]);
    const r1 = await one.stepCloud(prev, opts);
    assert.equal(maxAbsDiffF32(local, r1), 0);
    one.close();

    const many = new SimNetSession();
    await many.attach([peerA.url, peerB.url, peerC.url]);
    const rN = await many.stepCloud(prev, opts);
    assert.equal(maxAbsDiffF32(local, rN), 0);
    many.close();
  });

  it("salvo batch of 4 aims matches local, and a dropped peer falls back without changing the answer", async () => {
    const session = new SimNetSession();
    await session.attach([peerA.url, peerB.url]);
    const w = createHairTriggerWorld(51515);
    const mk = (dx: number) => [
      w.lily_x, (w.lily_y ?? 0) + 0.8, w.lily_z,
      w.twin_x + dx, w.twin_y ?? 0, w.twin_z,
      w.wind_w0, w.wind_wz0, w.wind_swirl, [],
      w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2,
    ];
    const batch = [mk(0), mk(8), mk(-8), mk(16)];
    const local = batch.map((args) => solvePureSelArgminAim(...args));
    const remote = await session.solveAimBatch(batch);
    for (let i = 0; i < batch.length; i++) {
      assert.equal(remote[i].elRaw, local[i].elRaw);
      assert.equal(remote[i].azRaw, local[i].azRaw);
      assert.equal(remote[i].spdRaw, local[i].spdRaw);
    }
    await peerB.close();
    peerB = null;
    const afterDrop = await session.solveAim(batch[0]);
    assert.equal(afterDrop.elRaw, local[0].elRaw);
    session.close();
  });

  it("zero peers: session stays local and matches the in-thread solver", async () => {
    const session = new SimNetSession();
    const n = await session.attach(["ws://127.0.0.1:1"]);
    assert.equal(n, 0);
    assert.equal(session.ready, false);
    const w = createHairTriggerWorld(51515);
    const args = [
      w.lily_x, (w.lily_y ?? 0) + 0.8, w.lily_z,
      w.twin_x, w.twin_y ?? 0, w.twin_z,
      w.wind_w0, w.wind_wz0, w.wind_swirl, [],
      w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2,
    ];
    const local = solvePureSelArgminAim(...args);
    const got = await session.solveAim(args);
    assert.equal(got.elRaw, local.elRaw);
    session.close();
  });
});

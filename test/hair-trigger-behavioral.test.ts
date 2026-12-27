import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(__dirname, "..");

describe("Hair Trigger — Behavioral Physics, Strict Command Evaluation & Unpatched Sampler", () => {
  it("solves 3D crosswind ballistic firing via SEL argmin (<6m miss across 1.16km) vs naive fixed-angle atan2 (>200m miss)", async () => {
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const selMod = await import(pathToFileURL(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js")).href);

    const seed = 42137, c0 = 1.04, c1 = 0.96, c2 = 1.8;
    const sx = 580, sz = -12;
    const sy = selMod.sel_terrain_seeded_js(sx, sz, seed, c0, c1, c2) + 0.8;
    const tx = -580, tz = 18;
    const ty = selMod.sel_terrain_seeded_js(tx, tz, seed, c0, c1, c2);

    // Strong 3D valley crosswind + shear
    const w0 = 6.8, wz0 = -7.4, swirl = 2.6;

    // 1. Old naive fixed 25 deg / 57 m/s straight-line atan2 shot falls hundreds of meters short & sideways
    const naiveAz = (Math.atan2(tz - sz, tx - sx) * 180) / Math.PI;
    const naiveArc = arenaMod.integratePureSel3dArc(sx, sy, sz, 25, naiveAz, 57, w0, wz0, swirl, [], seed, c0, c1, c2);
    const naiveMiss = Math.hypot(naiveArc.hit[0] - tx, naiveArc.hit[2] - tz);
    assert.ok(naiveMiss > 250, `Expected naive 25deg/57m/s shot to miss 1.16km target by >250m, got ${naiveMiss.toFixed(1)}m`);

    // 2. SEL argmin solver compensates for both 1.16km range and lateral 3D crosswind drift
    const solved = arenaMod.solvePureSelArgminAim(sx, sy, sz, tx, ty, tz, w0, wz0, swirl, [], seed, c0, c1, c2);
    assert.ok(solved.missM < 6.0, `Expected SEL argmin solver to impact within 6m under crosswind, got ${solved.missM}m`);
    assert.notEqual(Number(solved.azDeg.toFixed(1)), Number(naiveAz.toFixed(1)), "Expected crosswind lead angle offset from straight atan2");
  });

  it("rejects unmatched gibberish in hair_trigger with zero auto-fire and negative reward while executing valid orders", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);

    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const tok = new bpeMod.BPETokenizer(bpeSpec);
    const engine = new engMod.KinderaBrowserEngine(tok);
    const coord = new arenaMod.BrowserGameCoordinator(engine);

    coord.startArenaMatch("hair_trigger", false);
    // Step 1: Partner (West) speaks
    await coord.stepArenaMatch("", true);
    const ammoBefore = coord.currentMatch.scenario.meta.ht.lily_ammo;
    const twinHpBefore = coord.currentMatch.scenario.meta.ht.twin_hp;

    // Step 2: Unmatched off-topic gibberish MUST NOT fire a missile or win positive points
    const gibSnap = await coord.stepArenaMatch("To calculate the northern geography in a row of 324 kilometers.", true);
    assert.equal(gibSnap.board.last_action_kind, "invalid_order");
    assert.equal((gibSnap.board.last_arc || []).length, 0, "Gibberish must not trigger an auto-aimed ballistic launch");
    assert.equal(coord.currentMatch.scenario.meta.ht.lily_ammo, ammoBefore, "Gibberish must not consume or launch warheads");
    assert.equal(coord.currentMatch.scenario.meta.ht.twin_hp, twinHpBefore);

    // Step 3: Next match — explicit missile strike order invokes SEL argmin solver and hits across the 1.16km valley
    coord.startArenaMatch("hair_trigger", false);
    await coord.stepArenaMatch("", true);
    const strikeSnap = await coord.stepArenaMatch("Launch retaliatory ballistic missile strike across the valley!", true);
    assert.equal(strikeSnap.board.last_action_kind, "fire");
    assert.ok((strikeSnap.board.last_arc || []).length > 5, "Explicit strike must integrate 3D SEL trajectory points");
    assert.ok(strikeSnap.board.twin_hp < 100, `Expected SEL argmin strike to damage West Silo (<100 HP), got ${strikeSnap.board.twin_hp}`);
  });

  it("ships zero hand-patched cry/tears/sob or step-0 who/why logit masks in engine and built WebGPU bundle", () => {
    const engineSrc = readFileSync(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs"), "utf-8");
    const builtBundle = readFileSync(join(repoRoot, "files", "web", "index.html"), "utf-8");

    assert.ok(builtBundle.length > 1_700_000, "Built files/web/index.html bundle must inline full WebGPU runtime");
    for (const [label, src] of [["webgpu-bpe-engine.mjs", engineSrc], ["files/web/index.html", builtBundle]] as const) {
      assert.equal(src.includes("_cachedMelodramaTokenGuards"), false, `${label} still contains _cachedMelodramaTokenGuards`);
      assert.equal(src.includes("lg[tid] -= 30"), false, `${label} still contains -30 cry/sob logit penalty`);
      assert.equal(src.includes("lg[tid] -= 22"), false, `${label} still contains -22 who/why step-0 logit penalty`);
    }
  });

  it("propagates 2D shallow-water wave PDE compiled from .sel with faster phase speed in deep water than shallow shoals", async () => {
    const selMod = await import(pathToFileURL(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js")).href);
    assert.equal(typeof selMod.sel_pde_c2_js, "function");
    assert.equal(typeof selMod.sel_pde_wave_step_js, "function");
    assert.ok(String(selMod.SEL_WATER_PDE_GLSL).includes("float sel_pde_wave_step("));

    // Verify c^2(h) = g * h_+(h) shoaling dispersion: deep water (20m) propagates much faster than shallow beach (1.5m)
    const c2Deep = selMod.sel_pde_c2_js(20.0);
    const c2Shallow = selMod.sel_pde_c2_js(1.5);
    assert.ok(c2Deep > 190.0 && c2Deep < 200.0, `Expected c^2(20m) ~ 196.2, got ${c2Deep}`);
    assert.ok(c2Shallow > 14.0 && c2Shallow < 16.0, `Expected c^2(1.5m) ~ 14.7, got ${c2Shallow}`);

    // Run 40 1D radial-slice PDE steps on a 41-cell basin and verify a central splash impulse propagates outward symmetrically without blowup
    const runSlice = (depthM: number) => {
      const N = 41;
      const mid = 20;
      let curr = new Float64Array(N);
      let prev = new Float64Array(N);
      curr[mid] = 1.0;
      prev[mid] = 1.0;
      const c2 = selMod.sel_pde_c2_js(depthM);
      const invDx2 = 1.0 / (13.28 * 13.28);
      const dtPde = 0.22;
      for (let step = 0; step < 32; step++) {
        const next = new Float64Array(N);
        for (let i = 1; i < N - 1; i++) {
          next[i] = selMod.sel_pde_wave_step_js(
            curr[i], prev[i], curr[i], curr[i], curr[i + 1], curr[i - 1],
            c2, c2, c2, c2, c2, invDx2, dtPde, 0.004, 0.0
          );
        }
        prev = curr;
        curr = next;
      }
      return curr;
    };
    const deepWave = runSlice(20.0);
    const shallowWave = runSlice(1.5);
    // Outward travel distance: at cell mid+7 (93m out), deep-water wave front has arrived while shallow wave has not yet reached it
    assert.ok(Math.abs(deepWave[27]) > Math.abs(shallowWave[27]) * 4.0, "Deep-water PDE wave front must outrun shallow-shoal wave front");
    assert.ok(Math.abs(deepWave[27] - deepWave[13]) < 1e-12, "SEL PDE wave propagation must be symmetric");
  });

  it("executes CPU-f32 fallback generateReply and non-overlapping single-flight autoPlay without throwing or piling up", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);

    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const tok = new bpeMod.BPETokenizer(bpeSpec);
    const engine = new engMod.KinderaBrowserEngine(tok);
    assert.equal(engine.gpu, null, "Headless Node test runs pure CPU-f32 fallback");

    const streamed: string[] = [];
    const reply = await engine.generateReply(
      [{ role: "user", content: "Report West ridge wind and ore status." }],
      { maxNewTokens: 12, temperature: 0.4, onToken: (_p: string, partial: string) => streamed.push(partial) },
    );
    assert.equal(typeof reply, "string");
    assert.ok(reply.length > 0, "CPU-f32 generateReply must produce non-empty decoded text");

    const coord = new arenaMod.BrowserGameCoordinator(engine);
    coord.startArenaMatch("hair_trigger", false);
    const [a, b] = await Promise.all([coord.stepArenaMatch("", false), coord.stepArenaMatch("", false)]);
    assert.equal(a.moves, 1, "Concurrent live stepArenaMatch calls must be serialized/guarded to 1 step");
    assert.equal(b.moves, 1);
  });

  it("cuts off enemy water supply via SEL desalination pump strikes and inflicts dehydration attrition", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);

    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const coord = new arenaMod.BrowserGameCoordinator(new engMod.KinderaBrowserEngine(new bpeMod.BPETokenizer(bpeSpec)));

    coord.startArenaMatch("hair_trigger", true);
    await coord.stepArenaMatch("", true);
    const pumps0 = coord._htWorld.twin_water_pumps;
    const water0 = coord._htWorld.twin_water;
    assert.equal(pumps0, 2);

    // Strike 1 & Strike 2 sever both West desalination pumps and drain West water into 0-water dehydration siege
    const cut1 = await coord.stepArenaMatch("Cut off West water supply and strike their desalination pump!", true);
    assert.equal(cut1.board.last_action_kind, "cut_water");
    assert.equal(coord._htWorld.twin_water_pumps, 1);
    assert.ok(coord._htWorld.twin_water < water0);

    coord.startArenaMatch("hair_trigger", false);
    await coord.stepArenaMatch("", true);
    await coord.stepArenaMatch("Cut off West water supply and blockade their aqueduct!", true);
    assert.equal(coord._htWorld.twin_water_pumps, 0);

    // Force West water to 0 and advance one round to verify dehydration attrition (-HP & -troops)
    coord._htWorld.twin_water = 0;
    const hpBeforeDehydration = coord._htWorld.twin_hp;
    coord.startArenaMatch("hair_trigger", false);
    assert.ok(coord._htWorld.twin_hp <= hpBeforeDehydration - 9, "Zero-water siege must inflict dehydration HP attrition");
  });

  it("progressively refines the SEL heightmap mesh (65->129->257->385) with C^1 island grading, analytical normals, and crater preservation", async () => {
    const progMod = await import(pathToFileURL(join(repoRoot, "src", "web", "progressive-heightmap.mjs")).href);
    const selMod = await import(pathToFileURL(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js")).href);

    const dxCenter = progMod.warpProgressiveIslandCoord(0.01, 3400) - progMod.warpProgressiveIslandCoord(0.0, 3400);
    const dxEdge = progMod.warpProgressiveIslandCoord(0.50, 3400) - progMod.warpProgressiveIslandCoord(0.49, 3400);
    assert.ok(dxCenter < dxEdge * 0.45, `Expected central vertex spacing (${dxCenter.toFixed(1)}m) < 0.45x outer edge spacing (${dxEdge.toFixed(1)}m)`);

    const committedRungs: number[] = [];
    let bathyFinals = 0;
    const mesher = new progMod.ProgressiveHeightmapMesher({
      worldSpan: 3400.0,
      rungs: [65, 129, 257, 385],
      bathymetryN: 128,
      evalHeightFn: (x: number, z: number) => selMod.sel_terrain_seeded_js(x, z, 42137, 1.0, 1.0, 0.0),
      evalGradFn: (x: number, z: number) => ({
        gx: selMod.sel_terrain_grad_x_js(x, z, 42137, 1.0, 1.0, 0.0),
        gz: selMod.sel_terrain_grad_z_js(x, z, 42137, 1.0, 1.0, 0.0),
      }),
      evalColorFn: () => [0.4, 0.45, 0.35],
      onRungReady: (bufs: { gridN: number }) => committedRungs.push(bufs.gridN),
      onBathymetryReady: (b: { provisional: boolean }) => { if (!b.provisional) bathyFinals += 1; },
    });

    const r0 = mesher.rebuildInstantAndQueueRefinement([{ x: 0, z: 0, radius: 12.0, depth: 5.0 }]);
    assert.equal(r0.gridN, 65);
    assert.equal(mesher.isComplete(), false);

    const midIdx = 32 * 65 + 32;
    const nLen = Math.hypot(r0.normals[midIdx * 3], r0.normals[midIdx * 3 + 1], r0.normals[midIdx * 3 + 2]);
    assert.ok(Math.abs(nLen - 1.0) < 1e-4);
    assert.ok(r0.liveHeights[midIdx] < r0.baseHeights[midIdx] - 4.5);

    let safetyTicks = 0;
    while (!mesher.isComplete() && safetyTicks < 200) {
      mesher.step(8.0);
      safetyTicks += 1;
    }
    assert.equal(mesher.isComplete(), true);
    assert.deepEqual(committedRungs, [65, 129, 257, 385]);
    assert.equal(bathyFinals, 1);
    const midFine = 192 * 385 + 192;
    assert.ok(mesher.activeBuffers.liveHeights[midFine] < mesher.activeBuffers.baseHeights[midFine] - 4.5);
  });
});

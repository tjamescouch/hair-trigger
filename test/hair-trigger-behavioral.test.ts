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
});

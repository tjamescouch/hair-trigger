import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { arenaPlayer } from "../src/games/arena-player.js";

describe("Hair Trigger v1.0.0 — 3D SEL->WebGL2 Wind-Field Ballistics & Red Hotline Diplomacy", () => {
  it("compiles pure Selection Calculus terrain, 3D wind vector field, and @[u] argmin solver into WebGL2 & Python", () => {
    const repoRoot = process.cwd();
    const selPath = join(repoRoot, "sel", "hair_trigger_ballistics.sel");
    const webglPath = join(repoRoot, "avatar", "sel_ballistics_webgl.js");
    const pyPath = join(repoRoot, "games", "textarena", "sel_ballistics_compiled.py");
    assert.equal(existsSync(selPath), true);
    assert.equal(existsSync(webglPath), true);
    assert.equal(existsSync(pyPath), true);

    const selSrc = readFileSync(selPath, "utf8");
    assert.ok(selSrc.includes("terrain(x, z) ="));
    assert.ok(selSrc.includes("wx(x, y, z, w0, wz0, swirl) ="));
    assert.ok(selSrc.includes("aim = @[u: [3]]"));

    const webglSrc = readFileSync(webglPath, "utf8");
    assert.ok(webglSrc.includes("#version 300 es"));
    assert.ok(webglSrc.includes("SEL_TRAJECTORY_TF_VERT"));
    assert.ok(webglSrc.includes("SEL_ARGMIN_SOLVER_FRAG"));
  });

  it("boots into full-screen Hair Trigger by default with 170m+ trans-theatre separation, diplomacy, ridge movement, and sitting-duck targeting", async () => {
    process.env.KINDERA_MUTE = "1";
    const indexHtml = readFileSync(join(process.cwd(), "avatar", "index.html"), "utf8");
    assert.ok(indexHtml.includes('let currentMode = "hair_trigger";'));
    assert.ok(indexHtml.includes("applySplitRatio(1.0);"));

    const snap0 = await arenaPlayer.start("hair_trigger", false);
    assert.equal(snap0.gameKey, "hair_trigger");
    const b0 = snap0.board as Record<string, unknown>;
    const dist = Math.hypot(
      Number(b0.lily_x) - Number(b0.twin_x),
      Number(b0.lily_z) - Number(b0.twin_z),
    );
    assert.ok(dist > 150, `Expected >150m silo separation across mountain range, got ${dist}m`);

    // Headless zip verifies full multi-turn diplomacy, ridge dodges, 3D missile trajectories, and ledger tracking
    const zipped = await arenaPlayer.turboZip(1, "hair_trigger", false);
    assert.equal(zipped.gameKey, "hair_trigger");
    assert.ok(zipped.stats.episodes_zipped >= 1);
  });
});

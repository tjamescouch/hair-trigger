import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Speed-of-Sound HRTF/Doppler Ballistic Acoustics & 4× Binocular Rangefinder", () => {
  const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
  const webHtml = readFileSync(join(repoRoot, "files", "web", "index.html"), "utf-8");

  it("ships both avatar and standalone web bundle with speed-of-sound HRTF shockwaves, radial Doppler whistle, and 4× mil-dot rangefinder", () => {
    for (const bundle of [html, webHtml]) {
      assert.ok(bundle.includes("SPEED_OF_SOUND_MPS: 343.0"), "343 m/s speed-of-sound constant present");
      assert.ok(bundle.includes("computeSoundDelaySec(worldPos)"), "speed-of-sound delay calculator present");
      assert.ok(bundle.includes("computeDopplerRatio(srcPos, srcVel, listenerPos)"), "radial Doppler frequency shift present");
      assert.ok(bundle.includes('pan.panningModel = "HRTF"'), "Web Audio HRTF spatial panner present");
      assert.ok(bundle.includes("updateInFlightDoppler(shellPos, dt)"), "per-frame in-flight missile Doppler updater wired");
      assert.ok(bundle.includes('id="ht-binocular-overlay"') && bundle.includes('id="ht-bino-readout"'), "diegetic SVG binocular reticle & telemetry HUD present");
      assert.ok(bundle.includes('id="ht-bino-btn"') && bundle.includes("function toggleHtBinoculars("), "binocular button & [B] toggle function present");
      assert.ok(bundle.includes("function updateHtBinocularsAndShockwaves()"), "analytical .sel sightline rangefinder & crosswind sampler wired");
    }
  });

  it("computes physically accurate speed-of-sound arrival lag and approaching/receding Doppler frequency shifts", () => {
    const soundDelayMatch = html.match(/computeSoundDelaySec\(worldPos\)\s*\{[\s\S]*?return\s*\{\s*distM,\s*delaySec:[^}]+\};\s*\}/);
    const dopplerMatch = html.match(/computeDopplerRatio\(srcPos,\s*srcVel,\s*listenerPos\)\s*\{[\s\S]*?return\s+c\s*\/\s*\(c\s*-\s*clampedVr\);\s*\}/);
    assert.ok(soundDelayMatch, "extracted computeSoundDelaySec");
    assert.ok(dopplerMatch, "extracted computeDopplerRatio");

    const rig = new Function(
      "camera",
      `return {
        SPEED_OF_SOUND_MPS: 343.0,
        ${soundDelayMatch[0]},
        ${dopplerMatch[0]}
      };`
    )({ position: { x: 0, y: 0, z: 0 } });

    // 1,715 m / 343 m/s = exact 5.0 s acoustic shockwave delay
    const d1 = rig.computeSoundDelaySec({ x: 1715, y: 0, z: 0 });
    assert.ok(Math.abs(d1.distM - 1715) < 1e-6);
    assert.ok(Math.abs(d1.delaySec - 5.0) < 1e-6);

    // Extreme distance clamps cleanly at 8.5 s so queued shockwaves never leak indefinitely
    const d2 = rig.computeSoundDelaySec({ x: 9000, y: 0, z: 0 });
    assert.equal(d2.delaySec, 8.5);

    const listener = { x: 0, y: 0, z: 0 };
    const src = { x: 500, y: 200, z: 0 };
    // Warhead diving toward listener -> pitch shifts UP (> 1.0)
    const approaching = rig.computeDopplerRatio(src, { x: -180, y: -70, z: 0 }, listener);
    assert.ok(approaching > 1.35, `expected approaching ratio > 1.35, got ${approaching}`);

    // Warhead flying away from listener -> pitch shifts DOWN (< 1.0)
    const receding = rig.computeDopplerRatio(src, { x: 180, y: 70, z: 0 }, listener);
    assert.ok(receding < 0.75, `expected receding ratio < 0.75, got ${receding}`);

    // Purely transverse flight -> zero radial velocity -> 1.0
    const transverse = rig.computeDopplerRatio({ x: 500, y: 0, z: 0 }, { x: 0, y: 0, z: 160 }, listener);
    assert.ok(Math.abs(transverse - 1.0) < 1e-6);
  });
});

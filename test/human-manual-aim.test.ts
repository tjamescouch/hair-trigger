import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const repo = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");

describe("Human skill-based manual straight-line barrel aiming & embodied camera lock", async () => {
  const A: any = await import("../src/web/browser-arena.mjs");
  const html = fs.readFileSync(path.join(repo, "files/avatar/index.html"), "utf8");

  it("parses explicit angle/azimuth/power on both [ACTION: fire] and [ACTION: salvo] and applies cannon spread without auto-aim", () => {
    const pFire = A.parseHairTriggerOrder("[ACTION: fire] angle=41.5 azimuth=12.0 power=145");
    assert.equal(pFire.kind, "fire");
    assert.deepEqual(pFire.explicitCoords, { el: 41.5, az: 12.0, spd: 145 });

    const pSalvo = A.parseHairTriggerOrder("[ACTION: salvo] angle=38.0 azimuth=-6.5 power=150");
    assert.equal(pSalvo.kind, "salvo");
    assert.deepEqual(pSalvo.explicitCoords, { el: 38.0, az: -6.5, spd: 150 });

    // Execute manual salvo: must NOT overwrite manual angle/azimuth with auto-aimed enemy-base solver,
    // and MUST still apply deterministic HT_ACCURACY cannon spread + multi-shot salvo dispersion!
    const w = A.createHairTriggerWorld(4242);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_ammo = 4;
    w.twin_energy = 100;
    // Aim deliberately 90 degrees sideways (+z) so an auto-aim solver (which aims +x toward East) would never hit there
    const res = A.executeHairTriggerSideAction(w, "west", "[ACTION: salvo] angle=40.0 azimuth=90.0 power=120");
    assert.equal(res.actionKind, "salvo");
    assert.ok(Array.isArray(w.last_arcs) && w.last_arcs.length >= 2, "fired multi-missile manual salvo");
    // Every warhead flew toward +z (south, z > 50), proving zero auto-aim snap to East (+x, z ~ 0),
    // and impacts differ across missiles due to fire spread!
    for (const entry of w.last_arcs) {
      assert.ok(entry.hit[2] > 50, `expected manual +z bearing impact, got z=${entry.hit[2]}`);
    }
    assert.notDeepEqual(w.last_arcs[0].hit, w.last_arcs[1].hit, "salvo missiles have fire spread");
  });

  it("UI wires straight-line barrel ray (+ spread cone), blocks god-eye RTS cameras for human commanders, and defaults remnants ON", () => {
    assert.match(html, /id="ht-aim-fire-btn"/);
    assert.match(html, /id="ht-aim-salvo-btn"/);
    assert.match(html, /function htHumanEmbodiedOnly\(\)/);
    assert.match(html, /if \(htHumanEmbodiedOnly\(\) && !\["walk", "drone", "rocket"\]\.includes\(preset\)\)/);
    assert.match(html, /localStorage\.getItem\("ht_keep_remnants"\) !== "0"/);
  });
});

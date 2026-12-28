import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger — cannon accuracy (aimed vs fired direction)", async () => {
  const A = await import("../src/web/browser-arena.mjs");

  it("deviation is deterministic, bounded by HT_ACCURACY per kind, and actually varies", () => {
    for (const kind of ["silo", "rocket"]) {
      const tol = A.HT_ACCURACY[kind];
      let maxAbs = 0, distinct = new Set<string>();
      for (let s = 10000; s < 10040; s++) for (let r = 0; r < 32; r++) for (const side of [0, 1]) for (const silo of [0, 1, 2, 3]) {
        const d = A.hairTriggerShotDeviation(s, r, side, silo, kind);
        assert.deepEqual(A.hairTriggerShotDeviation(s, r, side, silo, kind), d);
        assert.ok(Math.abs(d.dEl) <= tol && Math.abs(d.dAz) <= tol, `${kind} ${JSON.stringify(d)}`);
        maxAbs = Math.max(maxAbs, Math.abs(d.dEl), Math.abs(d.dAz));
        distinct.add(d.dEl.toFixed(4));
      }
      assert.ok(maxAbs > 0.9 * tol, `${kind}: deviations reach close to the bound (${maxAbs})`);
      assert.ok(distinct.size > 1000, "not a constant offset");
    }
    let mean = 0; const n = 20000;
    for (let i = 0; i < n; i++) mean += A.hairTriggerAccuracyUnit(i * 7 + 3);
    assert.ok(Math.abs(mean / n - 0.5) < 0.01, "roughly uniform");
  });

  it("a fired shot flies the perturbed direction; the aimed direction is kept in last_aim_ray", () => {
    const w = A.createHairTriggerWorld(12345);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_ammo = 5; w.twin_energy = 200; w.lily_abm_armed = false;
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]");
    assert.match(r.actionKind, /^fire/);
    const ray = w.last_aim_ray;
    assert.ok(ray && ray.shooter === "twin");
    assert.ok(Math.abs(ray.dEl) <= A.HT_ACCURACY.silo && Math.abs(ray.dAz) <= A.HT_ACCURACY.silo);
    assert.ok(Math.abs(ray.dEl) + Math.abs(ray.dAz) > 0);
    // launch direction of the flown arc = aimed + deviation (first integration step: no drag/wind yet on position)
    const [p0, p1] = w.last_arc;
    const azFlown = (Math.atan2(p1[2] - p0[2], p1[0] - p0[0]) * 180) / Math.PI;
    assert.ok(Math.abs(azFlown - (ray.az + ray.dAz)) < 0.2, `flown az ${azFlown} vs ${ray.az + ray.dAz}`);
  });

  it("3D view draws the aimed ray dotted and the fired direction as a distinct solid line", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes("board.last_aim_ray"));
    assert.ok(html.includes("window._htFiredRay = new THREE.Line("));
  });
});

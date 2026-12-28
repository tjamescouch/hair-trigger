import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger — regional sea level, daily tides, irregular spawns, Lily damage multiplier", async () => {
  const A = await import("../src/web/browser-arena.mjs");
  const { sel_terrain_seeded_js } = await import("../files/avatar/sel_ballistics_webgl.js");

  it("draws a seeded per-map sea level inside HT_SEA's range, reproducible and overridable", () => {
    const lo = A.HT_SEA.baseLevel + A.HT_SEA.minOffset, hi = A.HT_SEA.baseLevel + A.HT_SEA.maxOffset;
    const levels = new Set<number>();
    for (let s = 10000; s < 10060; s++) {
      const w = A.createHairTriggerWorld(s);
      assert.ok(w.sea_level >= lo && w.sea_level <= hi, `seed ${s}: ${w.sea_level}`);
      assert.equal(A.createHairTriggerWorld(s).sea_level, w.sea_level, "same seed, same sea level");
      levels.add(Math.round(w.sea_level));
    }
    assert.ok(levels.size >= 10, `sea level should vary across maps (got ${levels.size} distinct metres)`);
    assert.equal(A.createHairTriggerWorld(12345, { seaLevel: 4.25 }).sea_level, 4.25);
    assert.equal(A.hairTriggerSeaLevel({}), -8.5, "old worlds keep -8.5 m");
  });

  it("places both bases on dry land above sea level + margin on every map", () => {
    const tx = new Set<number>();
    for (let s = 10000; s < 10080; s++) {
      for (const seaLevel of [null, A.HT_SEA.baseLevel + A.HT_SEA.maxOffset]) {
        const w = A.createHairTriggerWorld(s, { seaLevel });
        const t = [w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2];
        for (const side of ["twin", "lily"]) {
          const y = sel_terrain_seeded_js(w[`${side}_x`], w[`${side}_z`], ...t);
          assert.ok(y > w.sea_level + A.HT_PLACE.seaMargin, `seed ${s} ${side} base at ${y.toFixed(1)} vs sea ${w.sea_level}`);
        }
        assert.ok(w.twin_x < 0 && w.lily_x > 0);
        tx.add(Math.round(w.twin_x / 20));
      }
    }
    assert.ok(tx.size >= 5, "base positions are not on a fixed grid");
  });

  it("placement rule uses the map's sea level (a site valid at -8.5 m is underwater when the sea is raised above it)", () => {
    const w = A.createHairTriggerWorld(12345, { seaLevel: -8.5 });
    const site = A.hairTriggerAutoSite(w, "west", "silo");
    assert.ok(site);
    const wet = { ...w, sea_level: site.y };
    const r = A.hairTriggerPlacementCheck(wet, "west", "silo", site.x, site.z);
    assert.equal(r.ok, false);
    assert.match(r.reason, /underwater/);
  });

  it("tide is small, daily, high at noon, and below the placement margin", () => {
    assert.ok(A.HT_SEA.tideAmplitude > 0 && A.HT_SEA.tideAmplitude < A.HT_PLACE.seaMargin);
    assert.ok(Math.abs(A.hairTriggerTideOffset(0.5) - A.HT_SEA.tideAmplitude) < 1e-12);
    assert.ok(Math.abs(A.hairTriggerTideOffset(0.0) + A.HT_SEA.tideAmplitude) < 1e-12);
    assert.ok(Math.abs(A.hairTriggerTideOffset(0.25)) < 1e-12);
  });

  it("3D view wires tide + regional sea level into the ocean shader and spawns units irregularly", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes(`const HT_TIDE_AMPLITUDE = ${A.HT_SEA.tideAmplitude};`), "view tide amplitude must match HT_SEA");
    assert.ok(html.includes("htApplyWaterLevel();"));
    assert.ok(html.includes("board.sea_level"));
    assert.ok(html.includes("function htPickUnitSpawn("));
    assert.ok(!html.includes("((idx % 3) - 1) * 5.2"), "old 3-column spawn grid removed");
    const web = readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8");
    assert.ok(web.includes("function htPickUnitSpawn("), "files/web/index.html must be rebuilt");
  });

  it("Lily takes lilyTakenMult x damage, West x1", () => {
    assert.equal(A.HT_DAMAGE.lilyTakenMult, 1.5);
    const w = A.createHairTriggerWorld(12345);
    w.twin_water = 0; w.lily_water = 0; w.twin_water_pumps = 0; w.lily_water_pumps = 0;
    const tw = w.twin_hp, lh = w.lily_hp;
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(tw - w.twin_hp, A.HT_DAMAGE.dehydration);
    assert.equal(lh - w.lily_hp, Math.round(A.HT_DAMAGE.dehydration * 1.5));
  });
});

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
        assert.ok(Math.hypot(w.twin_x - w.lily_x, w.twin_z - w.lily_z) >= A.HT_BASE_SPAWN.minSeparation - 1e-9, "bases far apart");
        tx.add(Math.round(w.twin_x / 20));
      }
    }
    assert.ok(tx.size >= 12, "bases spread over the whole half, not a strip");
  });

  it("low regional sea makes maps mostly land; high sea makes them much wetter", () => {
    const frac = (seaLevel: number, s: number) => {
      const w = A.createHairTriggerWorld(s, { seaLevel });
      const t = [w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2];
      let l = 0, n = 0;
      for (let x = -680; x <= 680; x += 40) for (let z = -A.HT_PLACE.maxAbsZ; z <= A.HT_PLACE.maxAbsZ; z += 40) {
        n++; if (sel_terrain_seeded_js(x, z, ...t) > w.sea_level + A.HT_PLACE.seaMargin) l++;
      }
      return l / n;
    };
    const lo = A.HT_SEA.baseLevel + A.HT_SEA.minOffset, hi = A.HT_SEA.baseLevel + A.HT_SEA.maxOffset;
    for (const s of [10000, 10050, 10100]) {
      assert.ok(frac(lo, s) >= 0.93, `seed ${s} low-sea land ${frac(lo, s)}`);
      assert.ok(frac(hi, s) <= 0.75, `seed ${s} high-sea land ${frac(hi, s)}`);
    }
  });

  it("the outer ring is sea even at the lowest sea level (island coastline; the play-area land check is the test above)", () => {
    const lo = A.HT_SEA.baseLevel + A.HT_SEA.minOffset;
    let edge = 0, nEdge = 0;
    for (let s = 10000; s < 10020; s++) {
      const w = A.createHairTriggerWorld(s, { seaLevel: lo });
      const t = [w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2];
      for (let x = -1400; x <= 1400; x += 50) for (let z = -1200; z <= 1200; z += 50) {
        if (Math.abs(x) < 1350 && Math.abs(z) < 1150) continue;
        nEdge++; if (sel_terrain_seeded_js(x, z, ...t) > lo) edge++;
      }
    }
    // measured 1% over 100 maps (was 88% before the outer-ring falloff)
    assert.ok(edge / nEdge <= 0.05, `land on the map edge at the lowest sea: ${(100 * edge / nEdge).toFixed(1)}%`);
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
    assert.ok(html.includes("radius: 45.0, maxRadius: 110.0,"), "wide unit spawn spread");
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

describe("Hair Trigger — procedural skyline and opaque horizon mountains", async () => {
  const A = await import("../src/web/browser-arena.mjs");
  const { sel_terrain_seeded_js } = await import("../files/avatar/sel_ballistics_webgl.js");

  it("generates seeded, clustered, non-overlapping tall buildings on dry land, clear of bases and pumps", () => {
    let total = 0, seen = 0;
    for (let s = 20000; s < 20040; s++) {
      for (const seaLevel of [null, A.HT_SEA.baseLevel + A.HT_SEA.maxOffset]) {
        const w = A.createHairTriggerWorld(s, { seaLevel });
        assert.deepEqual(A.createHairTriggerWorld(s, { seaLevel }).skyline, w.skyline, "deterministic per seed");
        const t = [w.terrain_seed, w.terrain_c0, w.terrain_c1, w.terrain_c2];
        const sk = w.skyline;
        seen++; total += sk.length;
        for (let i = 0; i < sk.length; i++) {
          const b = sk[i];
          assert.ok(sel_terrain_seeded_js(b.x, b.z, ...t) > w.sea_level + A.HT_PLACE.seaMargin, "on dry land above tide");
          assert.ok(b.h >= A.HT_SKYLINE.heightMin && b.h <= A.HT_SKYLINE.heightMax);
          for (const p of [{ x: w.twin_x, z: w.twin_z }, { x: w.lily_x, z: w.lily_z }, { x: -455, z: -135 }, { x: 455, z: 135 }]) {
            assert.ok(Math.hypot(b.x - p.x, b.z - p.z) >= A.HT_SKYLINE.baseClear, "clear of spawns");
          }
          for (let j = 0; j < i; j++) {
            const c = sk[j];
            assert.ok(Math.hypot(b.x - c.x, b.z - c.z) >= Math.hypot(b.w, b.d) / 2 + Math.hypot(c.w, c.d) / 2 + A.HT_SKYLINE.gap - 0.05, "no overlap");
          }
        }
        if (sk.length) {
          const b = sk[0];
          const side = b.x < 0 ? "west" : "east";
          if (Math.abs(b.x) >= A.HT_PLACE.minAbsX) {
            const r = A.hairTriggerPlacementCheck(w, side, "wind", b.x, b.z, { structures: false });
            assert.equal(r.ok, false);
          }
        }
      }
    }
    assert.ok(total / seen >= 10, `average buildings per map ${total / seen}`);
  });

  it("board prompt stays within budget with a skyline present (skyline is not printed)", () => {
    const w = A.createHairTriggerWorld(20001);
    assert.ok(!A.formatHairTriggerPrompt(w, "east").includes("skyline"));
  });

  it("horizon mountains are opaque so the sun cannot show through them; view renders board.skyline", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    const i = html.indexOf("const mtnMat = new THREE.ShaderMaterial({");
    assert.ok(i > 0);
    assert.match(html.slice(i, i + 120), /transparent: false/);
    assert.ok(!html.includes("gl_FragColor = vec4(col, clamp(wispyOpacity"));
    // cityBoard is the board itself unless a human side is under fog of war (then its fogged city list)
    assert.ok(html.includes("syncHairTriggerSkyline(cityBoard);"));
  });
});

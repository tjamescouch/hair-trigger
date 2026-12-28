import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// JS rulebook vs the SEL port (src/sel/hair_trigger_rules.sel + hair_trigger_aim.sel): the economy tick, the basic orders,
// single missiles and harden_silo (stages 0-4a). Needs the sel2metal binary (SEL2METAL=/path, ../sel2metal/build/sel2metal, or on
// PATH). Without it the tests are SKIPPED with a message, never passed: nothing was compared. A binary that divides
// wrongly (beyond float64 rounding) is an ERROR, not a skip. The missile runs are small (an aim solve per game per step is slow in SEL); the
// larger runs are in the README.
describe("Hair Trigger — SEL rules port vs the JS rulebook (economy, basic orders, missiles)", async () => {
  const diff = await import(join(repoRoot, "src", "training", "sel_rules_diff.mjs"));
  const sel2metal = diff.findSel2Metal();
  const skip = sel2metal ? false : "sel2metal binary not found (set SEL2METAL=/path/to/sel2metal): JS and SEL were NOT compared";
  const winnerAt = (r: any, step: number, b: number, B: number) => r.js[(step * B + b) * r.NX + r.OG + diff.GAME_FIELDS.indexOf("winner")];

  it("value comparison tolerates float64 rounding only, never a real difference", () => {
    assert.ok(diff.valuesMatch(42.49, 42.489999999999995));
    assert.ok(diff.valuesMatch(0, -0));
    assert.ok(!diff.valuesMatch(42.49, 42.5), "0.01 m coordinate difference is caught");
    assert.ok(!diff.valuesMatch(7, 6), "integer difference is caught");
    assert.ok(!diff.valuesMatch(100, 100.000001));
    assert.ok(!diff.valuesMatch(NaN, NaN));
  });

  it("this sel2metal build divides correctly to within float64 rounding (cpu)", { skip }, () => {
    assert.equal(diff.checkExactDivision(sel2metal), null);
  });

  it("matches the JS (to float64 rounding, VALUE_TOL) on 200 random games x 32 rounds of random basic orders (cpu, float64)", { skip }, () => {
    const r = diff.runRulesDiff({ games: 200, rounds: 32, seed: 7, backend: "cpu", sel2metal, mode: "nomissile" });
    assert.equal(r.compared, 200 * (32 * 2 + 1) * diff.X_NAMES.length);
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    assert.ok(r.windMaxAbsDiff <= diff.WIND_TOL, `hub wind speed differs by ${r.windMaxAbsDiff}`);
    // Random play must reach every outcome of every ported basic order, or the comparison says nothing about it.
    const missing = diff.BASIC_OUTCOMES.filter((k: string) => !r.coverage[k]);
    assert.deepEqual(missing, [], `outcomes never reached: ${missing.join(", ")}`);
    const winners = new Set<number>();
    for (let b = 0; b < 200; b++) winners.add(winnerAt(r, r.steps, b, 200));
    for (const code of [1, 2, 3]) assert.ok(winners.has(code), `winner code ${code} occurs`);
  });

  it("matches the JS (to float64 rounding, VALUE_TOL) with missiles: 24 random games x 4 rounds, half the orders missiles (cpu, float64)", { skip }, () => {
    const r = diff.runRulesDiff({ games: 24, rounds: 4, seed: 5, backend: "cpu", sel2metal, mode: "full" });
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    // The main missile paths must occur in this small run (full coverage is checked by the larger README runs).
    for (const k of ["fire", "fire_miss", "fire_no_ammo", "fire_abm_intercepted", "fire_laser_intercepted", "cut_water", "strike_reactor", "reactor_meltdown", "strike_silo", "harden_silo"]) {
      assert.ok(r.coverage[k], `outcome ${k} was not reached`);
    }
  });

  it("still matches the economy tick alone (stages 0-1 mode)", { skip }, () => {
    const r = diff.runRulesDiff({ games: 100, rounds: 32, seed: 3, backend: "cpu", sel2metal, mode: "economy" });
    assert.equal(r.steps, 32);
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
  });

  const plant = (from: string, to: string) => (p: string) => {
    assert.ok(p.includes(from), `mutation target missing: ${from}`);
    return p.replace(from, to);
  };

  it("goes red when a bug is planted in the SEL economy or basic orders", { skip }, () => {
    const run = (from: string, to: string) => diff.runRulesDiff({ games: 60, rounds: 16, seed: 7, sel2metal, mode: "nomissile", mutateProgram: plant(from, to) });
    assert.ok(run("P_reactorCoolingWater = 6", "P_reactorCoolingWater = 7").mismatches > 0);
    assert.ok(run("oreinc(X) = floor(0.5 + (15", "oreinc(X) = floor((15").perField.ore.mismatches > 0);
    assert.ok(run("(1 - trD(X)) * 3", "(1 - trD(X)) * 2").perField.troops.mismatches > 0);
    const ko = run("fin_pts(X1) = 24 *", "fin_pts(X1) = 23 *");
    assert.ok(ko.perField.reward.mismatches > 0);
    assert.equal(ko.perField.hp.mismatches, 0);
    const ratify = run("(bs(g_dipl(X)) = 2 - sid(X))", "(bs(g_dipl(X)) = 1 + sid(X))");
    assert.ok(ratify.perField.dipl.mismatches + ratify.perField.outcome.mismatches > 0);
  });

  it("goes red when a bug is planted in the SEL missile rules or the aim solver", { skip }, () => {
    const run = (from: string, to: string) => diff.runRulesDiff({ games: 16, rounds: 2, seed: 5, sel2metal, mode: "full", mutateProgram: plant(from, to) });
    // the fire crater radius
    assert.ok(run("select(kfire(k) > 0, 4.6,", "select(kfire(k) > 0, 4.7,").perField["crater.radius"].mismatches > 0);
    // strike_silo points for a hit that does not destroy the silo
    assert.ok(run("select(wskany(W) > 0, 16, 9)", "select(wskany(W) > 0, 16, 8)").perField.reward.mismatches > 0);
    // the pattern search's step shrink factor (all four uses): changes the search path, so the aim and the hit point.
    // (A 3% change of the loss's height weight was NOT caught on this small run: most solved shots land almost on
    // target, so the search makes the same moves and the rounded result is the same.)
    const shrink = diff.runRulesDiff({ games: 16, rounds: 2, seed: 5, sel2metal, mode: "full", mutateProgram: (p: string) => {
      assert.ok(p.includes("* 0.52"), "mutation target missing: * 0.52");
      return p.replaceAll("* 0.52", "* 0.5");
    } });
    assert.ok(shrink.perField["crater.x"].mismatches > 0);
  });

  it("shrapnel lands on the map's own sea level, not a fixed -8.5 m (high-sea worlds; planted old clamp goes red)", { skip }, () => {
    const opts = { games: 24, rounds: 4, seed: 5, sel2metal, mode: "full", seaLevel: 6 };
    const r = diff.runRulesDiff(opts);
    assert.ok(r.coverage.fire_abm_intercepted || r.coverage.cut_water_abm_intercepted || Object.keys(r.coverage).some((k) => /abm_intercepted/.test(k)), "an ABM intercept (shrapnel) occurs");
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    const old = diff.runRulesDiff({ ...opts, mutateProgram: plant("max(sea[n], terrain_seeded(", "max(0 - 8.5, terrain_seeded(") });
    assert.ok(old.mismatches > 0, "the pre-fix -8.5 m clamp is caught");
  });
  // ABM shrapnel on its own: the full-game runs reach an intercept only a few times per run. The old fixed -8.5 m
  // fragment ground changes the fallout of 3 of these 300 shots (and 0 of 639,200 values in a 200 x 8 full-game run).
  it("matches the JS missile flight and ABM shrapnel fallout on 300 random shots, per-map sea level (cpu)", { skip }, async () => {
    const { runFalloutDiff } = await import(join(repoRoot, "src", "training", "sel_fallout_diff.mjs"));
    const r = runFalloutDiff({ shots: 300, seed: 1, sel2metal });
    assert.ok(r.highSea >= 50, `too few high-sea maps (${r.highSea})`);
    assert.equal(r.hitSame, r.shots, JSON.stringify(r.examples));
    assert.equal(r.falloutSame, r.shots, JSON.stringify(r.examples));
    const old = runFalloutDiff({ shots: 300, seed: 1, sel2metal, mutateProgram: plant("max(sea[n], terrain_seeded", "max(0 - 8.5 + 0 * sea[n], terrain_seeded") });
    assert.ok(old.falloutSame < old.shots, "a fixed -8.5 m sea level for the fragments must be caught");
  });
});

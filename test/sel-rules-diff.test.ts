import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// JS rulebook vs the SEL port (src/sel/hair_trigger_rules.sel + hair_trigger_aim.sel): the economy tick, the basic orders,
// single missiles, harden_silo and salvos (stages 0-4b), the population rules and the tank losses. Needs the sel2metal binary (SEL2METAL=/path, ../sel2metal/build/sel2metal, or on
// PATH). Without it the tests are SKIPPED with a message, never passed: nothing was compared. A binary that divides
// wrongly (beyond float64 rounding) is an ERROR, not a skip. The missile runs are small (an aim solve per game per step is slow in SEL); the
// larger runs are in docs/rules-and-engine.md. Runs without salvos build the program with 1 missile row per game; a run with salvos
// needs all 24 (HT_SALVO.maxMissiles), an aim solve each per game per step, so the salvo runs are smaller still.
describe("Hair Trigger — SEL rules port vs the JS rulebook (economy, basic orders, missiles, salvos)", async () => {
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
    // seed 8: with tank losses a round-cap draw (an exact score tie) became rare (0-1 in 200 games on seeds 1-8; 0 on
    // seed 7, used before); seed 8 reaches all three results, every basic outcome, city changes and heavy tank losses.
    const r = diff.runRulesDiff({ games: 200, rounds: 32, seed: 8, backend: "cpu", sel2metal, mode: "nomissile" });
    assert.equal(r.compared, 200 * (32 * 2 + 1) * diff.X_NAMES.length);
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    assert.ok(r.windMaxAbsDiff <= diff.WIND_TOL, `hub wind speed differs by ${r.windMaxAbsDiff}`);
    // Random play must reach every outcome of every ported basic order, or the comparison says nothing about it.
    const missing = diff.BASIC_OUTCOMES.filter((k: string) => !r.coverage[k]);
    assert.deepEqual(missing, [], `outcomes never reached: ${missing.join(", ")}`);
    // the city rules (HT_POP) act in this run: defections in the tick; the cap outcomes are in BASIC_OUTCOMES above
    assert.ok(r.cityTally.ownerChanges > 0 && r.cityTally.unrestRises > 0, JSON.stringify(r.cityTally));
    // tank losses (HT_TANK_LOSS) act in this run, heavy tanks included
    assert.ok(r.tankTally.sideSteps > 0 && r.tankTally.heavy > 0, JSON.stringify(r.tankTally));
    const winners = new Set<number>();
    for (let b = 0; b < 200; b++) winners.add(winnerAt(r, r.steps, b, 200));
    for (const code of [1, 2, 3]) assert.ok(winners.has(code), `winner code ${code} occurs`);
  });

  it("matches the JS (to float64 rounding, VALUE_TOL) with missiles: 24 random games x 4 rounds, half the orders single missiles (cpu, float64)", { skip }, () => {
    const r = diff.runRulesDiff({ games: 24, rounds: 4, seed: 5, backend: "cpu", sel2metal, mode: "full", salvoShare: 0 });
    assert.equal(r.salvoRows, 1, "no salvo drawn, so one missile row per game");
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    // The main missile paths must occur in this small run (full coverage is checked by the larger runs in docs/rules-and-engine.md).
    for (const k of ["fire", "fire_miss", "fire_no_ammo", "fire_abm_intercepted", "fire_laser_intercepted", "cut_water", "strike_reactor", "reactor_meltdown", "strike_silo", "harden_silo"]) {
      assert.ok(r.coverage[k], `outcome ${k} was not reached`);
    }
    // warheads land on cities (population lost) in this run (measured: 5 losses on this seed)
    assert.ok(r.cityTally.popLost > 0, JSON.stringify(r.cityTally));
    // fire base hits within 10 m destroy tanks in this run (measured: 6 side-steps on this seed)
    assert.ok(r.tankTally.byOrder.fire > 0, JSON.stringify(r.tankTally));
  });

  it("matches the JS with salvos: 8 random games x 1 round, every missile order a salvo (cpu, float64)", { skip }, () => {
    const r = diff.runRulesDiff({ games: 8, rounds: 1, seed: 7, backend: "cpu", sel2metal, mode: "full", salvoShare: 1 });
    assert.equal(r.salvoRows, 24);
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    // Measured on this seed: 9 salvos, 43 missiles; base hits, misses, laser and ABM intercepts, decoys, silo hits and
    // kills, meltdowns, a turbine; and the no-ammo and no-silo failures.
    const t = r.salvoTally;
    assert.ok(t.salvos >= 5 && t.missiles >= 20, JSON.stringify(t));
    for (const k of ["base", "miss", "laser", "abm", "decoyed", "silo_hit", "silo_killed", "meltdown"]) assert.ok(t[k] > 0, `salvo missiles: no ${k} (${JSON.stringify(t)})`);
    for (const k of ["salvo_no_ammo", "salvo_no_silo"]) assert.ok(r.coverage[k], `outcome ${k} was not reached`);
    // salvo base hits within 10 m destroy tanks (measured: 2 side-steps on this seed)
    assert.ok(r.tankTally.byOrder.salvo > 0, JSON.stringify(r.tankTally));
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
    assert.ok(run("(1 - trP(X)) * 3", "(1 - trP(X)) * 2").perField.troops.mismatches > 0);
    const ko = run("fin_pts(X1) = 24 *", "fin_pts(X1) = 23 *");
    assert.ok(ko.perField.reward.mismatches > 0);
    assert.equal(ko.perField.hp.mismatches, 0);
    const ratify = run("(bs(g_dipl(X)) = 2 - sid(X))", "(bs(g_dipl(X)) = 1 + sid(X))");
    assert.ok(ratify.perField.dipl.mismatches + ratify.perField.outcome.mismatches > 0);
  });

  it("goes red when a bug is planted in the SEL city rules (cap, tick, defection, hits)", { skip }, () => {
    const run = (from: string, to: string) => diff.runRulesDiff({ games: 50, rounds: 8, seed: 3, sel2metal, mode: "nomissile", mutateProgram: plant(from, to) });
    assert.ok(run("(f = 2) * PO_afterDefect", "(f = 2) * (PO_afterDefect + 1)").perField["city.unrest"].mismatches > 0);
    assert.ok(run("U[b, c] >= PO_defectAt", "U[b, c] > PO_defectAt").perField["city.owner"].mismatches > 0);
    const cap = run("floor(popS(X) / PO_popPerUnit)", "floor(popS(X) / (PO_popPerUnit + 1))");
    assert.ok(cap.perField.outcome.mismatches > 0);
    assert.ok(run("floor((trN(X) * PO_troopSupply + p_tanks(X) * PO_tankSupply)", "floor((trN(X) * PO_troopSupply)").perField["city.unrest"].mismatches > 0);
    assert.ok(run("sumside(mi * (1 - sid(X))))", "sumside(mi * sid(X)))").perField["city.unrest"].mismatches > 0);
    // a single warhead's city hit costs one more population
    const hit = diff.runRulesDiff({ games: 24, rounds: 4, seed: 5, sel2metal, mode: "full", salvoShare: 0, mutateProgram: plant("max(0, Y[b, c, 1] - PO_hitPop)", "max(0, Y[b, c, 1] - PO_hitPop - 1)") });
    assert.ok(hit.perField["city.pop"].mismatches > 0);
  });

  it("goes red when a bug is planted in the SEL tank-loss rules (ground combat, heavy armour)", { skip }, () => {
    const run = (from: string, to: string) => diff.runRulesDiff({ games: 60, rounds: 16, seed: 7, sel2metal, mode: "nomissile", mutateProgram: plant(from, to) });
    // the loser's hits per margin, the winner's hits per loser power
    assert.ok(run("floor(abs(gpow(X) - sw(gpow(X))) / TL_marginPerHit)", "floor(abs(gpow(X) - sw(gpow(X))) / (TL_marginPerHit + 1))").perField.tanks.mismatches > 0);
    assert.ok(run("floor(sw(gpow(X)) / TL_winnerPowPerHit)", "floor(sw(gpow(X)) / (2 * TL_winnerPowPerHit))").perField.tanks.mismatches > 0);
    // heavy armour one hit tougher; heavy damage not carried over; heavy tanks counted as 3 tank-equivalents
    assert.ok(run("floor(tldm(T, H, Q, G, N) / max(1, A))", "floor(tldm(T, H, Q, G, N) / max(1, A + 1))").perField.heavy.mismatches > 0);
    assert.ok(run("(max(0, H) > 0) * max(0, Q) +", "(max(0, H) > 0) * 0 * max(0, Q) +").perField.hdmg.mismatches > 0);
    assert.ok(run("max(0, max(0, T) - max(0, H) * G), tlN(N))", "max(0, max(0, T) - max(0, H) * (G - 1)), tlN(N))").perField.tanks.mismatches > 0);
  });

  it("goes red when a bug is planted in the SEL missile rules or the aim solver", { skip }, () => {
    const run = (from: string, to: string) => diff.runRulesDiff({ games: 16, rounds: 2, seed: 5, sel2metal, mode: "full", salvoShare: 0, mutateProgram: plant(from, to) });
    // the fire crater radius
    assert.ok(run("select(kfire(k) > 0, 4.6,", "select(kfire(k) > 0, 4.7,").perField["crater.radius"].mismatches > 0);
    // a fire base hit never destroys tanks; the tank-kill radius 6 m wider (HT_TANK_LOSS)
    const opts5 = { games: 24, rounds: 4, seed: 5, sel2metal, mode: "full", salvoShare: 0 };
    assert.ok(diff.runRulesDiff({ ...opts5, mutateProgram: plant("wtkh(W) = wfhit(W) *", "wtkh(W) = 0 * wfhit(W) *") }).perField.tanks.mismatches > 0);
    assert.ok(diff.runRulesDiff({ ...opts5, mutateProgram: plant("(wmiss(W) < TL_baseHitRadius)", "(wmiss(W) < TL_baseHitRadius + 6)") }).perField.tanks.mismatches > 0);
    // points for a fire order that hits (strike_silo's 9 -> 8 was used before salvos joined the draw; this run no longer
    // has a strike_silo hit that does not destroy the silo)
    assert.ok(run("kfire(k) * select(wmiss(W) < 24, 15,", "kfire(k) * select(wmiss(W) < 24, 14,").perField.reward.mismatches > 0);
    // the pattern search's step shrink factor (all four uses): changes the search path, so the aim and the hit point.
    // (A 3% change of the loss's height weight was NOT caught on this small run: most solved shots land almost on
    // target, so the search makes the same moves and the rounded result is the same.)
    const shrink = diff.runRulesDiff({ games: 16, rounds: 2, seed: 5, sel2metal, mode: "full", salvoShare: 0, mutateProgram: (p: string) => {
      assert.ok(p.includes("* 0.52"), "mutation target missing: * 0.52");
      return p.replaceAll("* 0.52", "* 0.5");
    } });
    assert.ok(shrink.perField["crater.x"].mismatches > 0);
  });

  it("goes red when a bug is planted in the SEL salvo rules", { skip }, () => {
    const run = (from: string, to: string) => diff.runRulesDiff({ games: 8, rounds: 1, seed: 7, sel2metal, mode: "full", salvoShare: 1, mutateProgram: plant(from, to) });
    // points for a salvo missile that hits the base
    assert.ok(run("select(sbh(V) > 0, 15,", "select(sbh(V) > 0, 14,").perField.reward.mismatches > 0);
    // the radius of the spiral that spreads repeated shots at one target (changes where they land). Changing the spiral
    // angle 2.399963 -> 2.4 was NOT caught: it moves the aim point by about half a millimetre.
    assert.ok(run("min(14, 7 * sqrt(ktj(PG)))", "min(14, 6 * sqrt(ktj(PG)))").perField["crater.x"].mismatches > 0);
    // salvo missiles that land must hit / shake cities (planted: they never do)
    assert.ok(run("yimp(cys(Z), sumside(mi * simp(V))", "yimp(cys(Z), 0 * sumside(mi * simp(V))").perField["city.pop"].mismatches > 0);
    // salvo base hits never destroy tanks (HT_TANK_LOSS)
    assert.ok(run("stkh(V) = sbh(V) *", "stkh(V) = 0 * sbh(V) *").perField.tanks.mismatches > 0);
  });

  it("shrapnel lands on the map's own sea level, not a fixed -8.5 m (high-sea worlds; planted old clamp goes red)", { skip }, () => {
    // seed 4: the first seed (of 1-4) without salvos where an intercept lands where the old clamp changes the fallout
    const opts = { games: 24, rounds: 4, seed: 4, sel2metal, mode: "full", seaLevel: 6, salvoShare: 0 };
    const r = diff.runRulesDiff(opts);
    assert.ok(r.coverage.fire_abm_intercepted || r.coverage.cut_water_abm_intercepted || Object.keys(r.coverage).some((k) => /abm_intercepted/.test(k)), "an ABM intercept (shrapnel) occurs");
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    const old = diff.runRulesDiff({ ...opts, mutateProgram: plant("max(WS[n, 7], terrain_seeded(", "max(0 - 8.5 + 0 * WS[n, 7], terrain_seeded(") });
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
    const old = runFalloutDiff({ shots: 300, seed: 1, sel2metal, mutateProgram: plant("max(WS[n, 7], terrain_seeded", "max(0 - 8.5 + 0 * WS[n, 7], terrain_seeded") });
    assert.ok(old.falloutSame < old.shots, "a fixed -8.5 m sea level for the fragments must be caught");
  });
});

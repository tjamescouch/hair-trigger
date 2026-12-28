import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// JS rulebook vs the SEL port (src/sel/hair_trigger_rules.sel): the economy tick and the basic orders (stages 0-2).
// Needs the sel2metal binary (SEL2METAL=/path, ../sel2metal/build/sel2metal, or on PATH). Without it the tests are
// SKIPPED with a message, never passed: nothing was compared. A binary that divides inexactly is an ERROR, not a skip.
describe("Hair Trigger — SEL rules port vs the JS rulebook (economy + basic orders)", async () => {
  const diff = await import(join(repoRoot, "src", "training", "sel_rules_diff.mjs"));
  const sel2metal = diff.findSel2Metal();
  const skip = sel2metal ? false : "sel2metal binary not found (set SEL2METAL=/path/to/sel2metal): JS and SEL were NOT compared";

  it("this sel2metal build divides exactly (float64, cpu)", { skip }, () => {
    assert.equal(diff.checkExactDivision(sel2metal), null);
  });

  it("matches the JS exactly on 200 random games x 32 rounds of random basic orders (cpu, float64)", { skip }, () => {
    const r = diff.runRulesDiff({ games: 200, rounds: 32, seed: 7, backend: "cpu", sel2metal });
    const steps = 32 * 3 + 1;
    assert.equal(r.compared, 200 * steps * (2 * diff.SIDE_FIELDS.length + diff.GAME_FIELDS.length));
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    assert.equal(r.windOutMismatches, 0);
    assert.ok(r.windMaxAbsDiff <= diff.WIND_TOL, `hub wind speed differs by ${r.windMaxAbsDiff}`);
    // Random play must reach every outcome of every ported order, or the comparison says nothing about it.
    const missing = diff.PORTED_OUTCOMES.filter((k: string) => !r.coverage[k]);
    assert.deepEqual(missing, [], `outcomes never reached: ${missing.join(", ")}`);
    const winners = new Set<number>();
    const G = diff.GAME_FIELDS.length;
    for (let b = 0; b < 200; b++) winners.add(r.js.GS[((steps - 1) * 200 + b) * G + diff.GAME_FIELDS.indexOf("winner")]);
    for (const code of [1, 2, 3]) assert.ok(winners.has(code), `winner code ${code} occurs`);
  });

  it("still matches the economy tick alone (stages 0-1 mode)", { skip }, () => {
    const r = diff.runRulesDiff({ games: 100, rounds: 32, seed: 3, backend: "cpu", sel2metal, orders: false });
    assert.equal(r.steps, 32);
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
  });

  it("goes red when a bug is planted in the SEL program", { skip }, () => {
    const plant = (from: string, to: string) => (p: string) => {
      assert.ok(p.includes(from), `mutation target missing: ${from}`);
      return p.replace(from, to);
    };
    const run = (from: string, to: string) => diff.runRulesDiff({ games: 60, rounds: 16, seed: 7, sel2metal, mutateProgram: plant(from, to) });
    assert.ok(run("P_reactorCoolingWater = 6", "P_reactorCoolingWater = 7").mismatches > 0);
    const rounding = run("oreinc(S) = floor(0.5 + (15", "oreinc(S) = floor((15");
    assert.ok(rounding.perField.ore.mismatches > 0);
    const troops = run("(1 - trD(S)) * 3", "(1 - trD(S)) * 2");
    assert.ok(troops.perField.troops.mismatches > 0);
    const ko = run("fin_pts(S1) = 24 *", "fin_pts(S1) = 23 *");
    assert.ok(ko.perField.reward.mismatches > 0);
    assert.equal(ko.perField.hp.mismatches, 0);
    const ratify = run("(bs(g_dipl(G)) = 2 - sid(S))", "(bs(g_dipl(G)) = 1 + sid(S))");
    assert.ok(ratify.perField.dipl.mismatches + ratify.perField.outcome.mismatches > 0);
  });
});

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// JS rulebook vs the SEL port (src/sel/hair_trigger_rules.sel). Today this covers the round economy tick only.
// Needs the sel2metal binary (SEL2METAL=/path, ../sel2metal/build/sel2metal, or on PATH). Without it the tests are
// SKIPPED with a message, never passed: nothing was compared.
describe("Hair Trigger — SEL rules port vs the JS rulebook (economy tick)", async () => {
  const diff = await import(join(repoRoot, "src", "training", "sel_rules_diff.mjs"));
  const sel2metal = diff.findSel2Metal();
  const skip = sel2metal ? false : "sel2metal binary not found (set SEL2METAL=/path/to/sel2metal): JS and SEL were NOT compared";

  it("matches the JS economy tick exactly on 200 random states x 32 ticks (cpu, float64)", { skip }, () => {
    const r = diff.runEconomyDiff({ games: 200, rounds: 32, seed: 7, backend: "cpu", sel2metal });
    assert.equal(r.compared, 200 * 33 * 45);
    assert.equal(r.mismatches, 0, `first differences: ${JSON.stringify(r.examples.slice(0, 3))}`);
    assert.equal(r.windOutMismatches, 0);
    assert.ok(r.windMaxAbsDiff <= diff.WIND_TOL, `hub wind speed differs by ${r.windMaxAbsDiff}`);
    // The random states must actually reach the branches being compared.
    const B = 200;
    const last = (name: string, per: number) => Array.from(r.js[name].subarray(32 * B * per));
    const any = (name: string, pred: (v: number) => boolean) => r.js[name].some(pred);
    assert.ok(any("r0s", (v: number) => v === 3) && any("r0s", (v: number) => v === 2), "reactors both run and scram");
    assert.ok(any("laser_charges", (v: number) => v > 0), "lasers recharge");
    assert.ok(any("h2o", (v: number) => v === 0), "some side runs dry");
    for (const code of [0, 1, 2, 3]) assert.ok(last("winner", 1).includes(code), `winner code ${code} occurs`);
  });

  it("goes red when a bug is planted in the SEL program", { skip }, () => {
    const plant = (from: string, to: string) => (p: string) => {
      assert.ok(p.includes(from), `mutation target missing: ${from}`);
      return p.replace(from, to);
    };
    const cooling = diff.runEconomyDiff({ games: 100, rounds: 32, seed: 7, sel2metal, mutateProgram: plant("P_reactorCoolingWater = 6", "P_reactorCoolingWater = 7") });
    assert.ok(cooling.mismatches > 0);
    const rounding = diff.runEconomyDiff({ games: 100, rounds: 32, seed: 7, sel2metal, mutateProgram: plant("e0, s1, e1) = floor(0.5 + (15", "e0, s1, e1) = floor((15") });
    assert.ok(rounding.perField.ore.mismatches > 0);
    assert.equal(rounding.perField.hp.mismatches, 0);
  });
});

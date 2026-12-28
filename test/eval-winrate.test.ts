import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(__dirname, "..");
const harness = join(repoRoot, "src", "training", "eval_winrate.mjs");

describe("Win-rate harness (src/training/eval_winrate.mjs)", () => {
  it("balances every 4-match block over seats and first mover on one map, and avoids training-data map seeds", async () => {
    const H = await import(pathToFileURL(harness).href);
    const list = H.matchList("ref-random", 10);
    assert.equal(list.length, 12);
    for (let b = 0; b < 3; b++) {
      const blk = list.filter((m: any) => m.block === b);
      assert.equal(new Set(blk.map((m: any) => m.mapSeed)).size, 1);
      assert.deepEqual(blk.map((m: any) => `${m.aSeat}/${m.first}`).sort(), ["east/east", "east/west", "west/east", "west/west"]);
    }
    for (const s of H.mapSeeds(200)) {
      assert.ok(s >= 10000 && s < 99999);
      assert.notEqual((s - 1000) % 37, 0);
    }
  });

  it("Wilson interval matches known values", async () => {
    const H = await import(pathToFileURL(harness).href);
    const [lo, hi] = H.wilson(10, 20);
    assert.ok(Math.abs(lo - 0.2993) < 1e-3 && Math.abs(hi - 0.7007) < 1e-3);
    assert.deepEqual(H.wilson(0, 0), [0, 1]);
  });

  it("random player only picks orders the rules accept, and is seeded", async () => {
    const H = await import(pathToFileURL(harness).href);
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(31337);
    A.advanceHairTriggerRoundEconomy(w);
    let a = 7, b = 7;
    const rA = () => ((a = (a * 1664525 + 1013904223) >>> 0) / 4294967296);
    const rB = () => ((b = (b * 1664525 + 1013904223) >>> 0) / 4294967296);
    const x = H.randomLegalOrder(w, "west", rA), y = H.randomLegalOrder(w, "west", rB);
    assert.equal(x.text, y.text);
    assert.ok(x.nLegal > 0 && x.nLegal <= x.nOffered);
    const res = A.executeHairTriggerSideAction(structuredClone(w), "west", x.text);
    assert.ok(res.parsed.valid);
    assert.doesNotMatch(res.actionKind, /_denied$|_no_[a-z]+$|_wrong_tree$/);
  });

  it("plays full reference-vs-random matches through the rules, resumes without replaying, and summarises", () => {
    const dir = mkdtempSync(join(tmpdir(), "ht-winrate-"));
    try {
      const out = join(dir, "r.jsonl");
      const run = () => spawnSync(process.execPath, [harness, "play", "ref-random", "4", out], { encoding: "utf8" });
      const r1 = run();
      assert.equal(r1.status, 0, r1.stderr);
      const rows = readFileSync(out, "utf8").trim().split("\n").map((l) => JSON.parse(l));
      assert.equal(rows.length, 4);
      for (const r of rows) {
        assert.ok(["A", "B", "draw"].includes(r.result));
        assert.ok(r.rounds >= 1 && r.rounds <= 32);
        assert.ok(r.rules.rulesSha256 && r.mapSeed);
        assert.deepEqual(r.factions, { west: "swarm", east: "heavy" });
      }
      const r2 = run();
      assert.equal(r2.status, 0, r2.stderr);
      assert.equal(readFileSync(out, "utf8").trim().split("\n").length, 4, "resume must skip finished matches");
      const s = spawnSync(process.execPath, [harness, "summary", out], { encoding: "utf8" });
      const S = JSON.parse(s.stdout)["ref-random"];
      assert.equal(S.all.n, 4);
      assert.equal(S.all.W + S.all.L + S.all.D, 4);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

// Octopus Knight: a real unit type (stats, spawn order, 3D billboard) that maps onto tanks
// in the board prompt so the trained model does not need a new input field or a retrain.
import { before, describe, it } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
let A: any;

describe("Hair Trigger: Octopus Knight unit", () => {
  before(async () => {
    A = await import(pathToFileURL(join(root, "src/web/browser-arena.mjs")).href);
  });

  it("starts at 0, builds for 80 ore, and caps at 4", () => {
    const w = A.createHairTriggerWorld(4242);
    assert.equal(w.twin_octopus_knights, 0);
    assert.equal(w.lily_octopus_knights, 0);
    assert.equal(A.HT_OCTOPUS_KNIGHT.ore, 80);
    assert.equal(A.HT_OCTOPUS_KNIGHT.power, 36);
    assert.equal(A.HT_OCTOPUS_KNIGHT.max, 4);

    w.twin_resources = 200;
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: build_octopus_knight] Muster the knight!");
    assert.equal(r.actionKind, "build_octopus_knight");
    assert.equal(w.twin_octopus_knights, 1);
    assert.equal(w.twin_resources, 120);
    assert.equal(w.twin_tanks, 1, "knights are not tanks");
    assert.equal(w.twin_troops, 3, "knights are not troops");

    w.twin_octopus_knights = 4;
    w.twin_resources = 200;
    const denied = A.executeHairTriggerSideAction(w, "west", "[ACTION: octopus_knight]");
    assert.equal(denied.actionKind, "build_octopus_knight_denied");
    assert.equal(w.twin_octopus_knights, 4);
  });

  it("parses the structured tag and the spoken name, and stays off the model's order list", () => {
    assert.equal(A.parseHairTriggerOrder("[ACTION: build_octopus_knight]").kind, "build_octopus_knight");
    assert.equal(A.parseHairTriggerOrder("[ACTION: knight]").kind, "build_octopus_knight");
    assert.equal(A.parseHairTriggerOrder("Muster an octopus knight at the gate.").kind, "build_octopus_knight");
    const w = A.createHairTriggerWorld(7);
    const names = A.hairTriggerOrderNames(w, "east");
    assert.ok(!names.includes("build_octopus_knight"), "Lily's order list stays the trained set");
    assert.ok(!A.HAIR_TRIGGER_ACTIONS.includes("build_octopus_knight"));
  });

  it("maps each knight onto 2 tanks in the board prompt and does not add a new prompt field", () => {
    const w = A.createHairTriggerWorld(99);
    const before = A.formatHairTriggerPrompt(w, "east");
    assert.match(before, /tanks=1 troops=3/);
    assert.ok(!before.includes("octopus"));
    assert.ok(!before.includes("knight"));

    w.lily_octopus_knights = 2;
    w.twin_octopus_knights = 1;
    assert.equal(A.hairTriggerPromptTankCount(w, "lily"), 1 + 2 * A.HT_OCTOPUS_KNIGHT.tankEquiv);
    const east = A.formatHairTriggerPrompt(w, "east");
    const west = A.formatHairTriggerPrompt(w, "west");
    assert.match(east, /East\(You\):[\s\S]*tanks=5 troops=3/);
    assert.match(east, /West\(Enemy\):[\s\S]*tanks=3 troops=3/);
    assert.match(west, /West\(You\):[\s\S]*tanks=3 troops=3/);
    assert.ok(!east.includes("knights="), "prompt shape stays tanks=/troops=");
    assert.equal(
      A.formatHairTriggerPrompt(A.createHairTriggerWorld(99), "east"),
      before,
      "a default board with 0 knights keeps the trained prompt",
    );
  });

  it("adds knight supply on top of the existing troop/tank/drone count", () => {
    const w = A.createHairTriggerWorld(11, { west: "swarm", east: "swarm" });
    const base = A.hairTriggerPopulation(w, "twin");
    w.twin_octopus_knights = 1;
    const pop = A.hairTriggerPopulation(w, "twin");
    assert.equal(pop.units, base.units + A.HT_OCTOPUS_KNIGHT.supply);
  });

  it("ground offensive: the loser loses a knight; the winner loses one only if the loser had 96+ power", () => {
    const w = A.createHairTriggerWorld(12, { west: "swarm", east: "swarm" });
    Object.assign(w, {
      twin_tanks: 4, twin_troops: 6, twin_drones: 0, twin_octopus_knights: 1,
      lily_tanks: 1, lily_troops: 3, lily_drones: 0, lily_octopus_knights: 1,
    });
    // West: 4*24 + 6*6 + 36 = 168; East: 24 + 18 + 36 = 78. West wins. East power 78 < 96.
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: ground_offensive] Advance!");
    assert.equal(r.actionKind, "ground_offensive");
    assert.equal(w.lily_octopus_knights, 0, "loser loses a knight");
    assert.equal(w.twin_octopus_knights, 1, "winner keeps the knight when loser power < 96");
    assert.match(r.verdict, /Octopus Knight/);
  });

  it("concept art and billboard live in the avatar texture folder, and the 3D view draws the knight", () => {
    for (const f of ["octopus_knight_concept.jpg", "octopus_knight_billboard.png", "octopus_knight_armor.jpg"]) {
      const p = join(root, "files/avatar/textures", f);
      assert.ok(existsSync(p), p);
      assert.ok(readFileSync(p).length > 1000, `${f} is non-empty`);
    }
    const page = readFileSync(join(root, "files/avatar/index.html"), "utf8");
    assert.ok(page.includes('kind === "octopus_knight"'));
    assert.ok(page.includes("octopus_knight_billboard.png"));
    assert.ok(page.includes('id="ht-hud-knight-btn"'));
    assert.ok(page.includes("twin_octopus_knights"));
    const web = readFileSync(join(root, "files/web/index.html"), "utf8");
    assert.ok(web.includes("octopus_knight_billboard.png"), "files/web rebuilt");
    assert.ok(existsSync(join(root, "files/web/textures/octopus_knight_billboard.png")), "build-web copies the billboard");
  });
});

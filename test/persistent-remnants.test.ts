// Opt-in remnants of destroyed units (Settings → 🪦). The loss check is pure logic taken from the page and run here
// against boards from the real rulebook, so a remnant can only come from a count the rules lowered.
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const page = readFileSync(join(root, "files/avatar/index.html"), "utf8");

function extract(name: string): string {
  const m = page.match(new RegExp(`function ${name}\\([^)]*\\) \\{[\\s\\S]*?\\n\\}`));
  assert.ok(m, `${name} present`);
  return m![0];
}

const fns = new Function(
  `${["htRemnantSnapshot", "htLossCause", "htRulesUnitLosses", "htPickRemnantUnits", "htCapRemnants"].map(extract).join("\n")}
   return { htRemnantSnapshot, htLossCause, htRulesUnitLosses, htPickRemnantUnits, htCapRemnants };`,
)();

const arenaUrl = pathToFileURL(join(root, "src/web/browser-arena.mjs")).href;

describe("Hair Trigger: remnants of destroyed units (opt-in)", () => {
  it("the setting is on by default, lives in Settings and is saved like the other view settings", () => {
    assert.match(page, /let htKeepRemnants = \(\(\) => \{ try \{ return localStorage\.getItem\("ht_keep_remnants"\) !== "0"; \} catch \{ return true; \} \}\)\(\);/);
    const input = page.match(/<input id="ht-keep-remnants-chk"[^>]*>/);
    assert.ok(input, "checkbox present");
    assert.ok(/\bchecked\b/.test(input![0]), "checked by default in the markup");
    const settings = page.slice(page.indexOf("🔬 Physics, World &amp; View"), page.indexOf("ht-keep-remnants-chk") + 30);
    assert.ok(settings.length > 30 && settings.length < 20000, "inside the Physics, World & View settings block");
    assert.match(page, /localStorage\.setItem\("ht_keep_remnants", htKeepRemnants \? "1" : "0"\)/);
    // the label says where remnants are placed
    assert.match(page, /Placed where the view drew the unit; the rules track counts, not individual positions\./);
  });

  it("no loss without a lower count: equal, higher, first board and a new match all give nothing", () => {
    const { htRulesUnitLosses: f, htRemnantSnapshot: snap } = fns;
    const b = { terrain_seed: 7, round: 3, done: false, twin_troops: 6, lily_troops: 3, twin_tanks: 2, lily_tanks: 1 };
    assert.deepEqual(f(null, snap(b)), { newMatch: true, losses: [] });
    assert.deepEqual(f(snap(b), snap(b)).losses, []);
    assert.deepEqual(f(snap(b), snap({ ...b, twin_troops: 9, lily_tanks: 2 })).losses, []);
    // new match: other seed, round went back, or the previous board was final; counts reset without being losses
    for (const nb of [{ ...b, terrain_seed: 8, twin_troops: 3 }, { ...b, round: 0, twin_troops: 3 }]) {
      assert.deepEqual(f(snap(b), snap(nb)), { newMatch: true, losses: [] });
    }
    assert.deepEqual(f(snap({ ...b, done: true }), snap({ ...b, round: 3, twin_troops: 3 })), { newMatch: true, losses: [] });
    // a board mutated in place: the snapshot keeps the old counts
    const live = { ...b };
    const prev = snap(live);
    live.lily_troops = 1;
    assert.deepEqual(f(prev, snap(live)).losses.map((l: any) => [l.side, l.kind, l.n]), [["east", "troop", 2]]);
  });

  it("lower counts are losses, per side and kind, with a cause read from the orders on the board", () => {
    const { htRulesUnitLosses: f, htRemnantSnapshot: snap } = fns;
    const log = [{ s: "east", k: "ground_offensive" }, { s: "west", k: "harvest" }];
    const b = { terrain_seed: 7, round: 3, twin_troops: 6, lily_troops: 3, twin_tanks: 2, lily_tanks: 1, twin_water: 50, lily_water: 50, action_count: 2, order_log: log };
    const r = f(snap(b), snap({ ...b, lily_troops: 1, twin_tanks: 1, action_count: 3, order_log: [...log, { s: "west", k: "ground_offensive" }] }));
    assert.equal(r.newMatch, false);
    // West's own (won or repulsed) offensive can cost it tanks (HT_TANK_LOSS); East's troops fell to it
    assert.deepEqual(r.losses, [
      { side: "west", kind: "tank", n: 1, cause: "ground_offensive" },
      { side: "east", kind: "troop", n: 2, cause: "ground_offensive" },
    ]);
    // a tank count that fell with no offensive and no enemy missile order in between: cause not identified
    assert.deepEqual(f(snap(b), snap({ ...b, lily_tanks: 0, action_count: 3, order_log: [...log, { s: "east", k: "salvo" }] })).losses,
      [{ side: "east", kind: "tank", n: 1, cause: "count fell (cause not identified)" }]);
    assert.deepEqual(f(snap(b), snap({ ...b, lily_tanks: 0, action_count: 3, order_log: [...log, { s: "west", k: "salvo" }] })).losses,
      [{ side: "east", kind: "tank", n: 1, cause: "salvo" }]);
    // only orders resolved since the previous board count: East's older ground_offensive is not a cause now
    const rep = f(snap(b), snap({ ...b, twin_troops: 5, action_count: 3, order_log: [...log, { s: "west", k: "ground_offensive_repulsed" }] }));
    assert.deepEqual(rep.losses, [{ side: "west", kind: "troop", n: 1, cause: "ground_offensive_repulsed" }]);
    const dry = f(snap(b), snap({ ...b, round: 4, lily_troops: 2, lily_water: 0 }));
    assert.deepEqual(dry.losses, [{ side: "east", kind: "troop", n: 1, cause: "dehydration" }]);
    // a lower count with no order or tick to explain it is still a loss (the rules lower troops only through casualties)
    assert.deepEqual(f(snap(b), snap({ ...b, twin_troops: 5 })).losses, [{ side: "west", kind: "troop", n: 1, cause: "count fell (cause not identified)" }]);
  });

  it("real rules: ground_offensive and its repulse lower troops and tanks and are seen as losses; builds are not", async () => {
    const A = await import(arenaUrl);
    const { htRulesUnitLosses: f, htRemnantSnapshot: snap } = fns;
    const w = A.createHairTriggerWorld(4242);
    w.twin_tanks = 4; // West stronger: its offensive breaks through
    const before = snap(w);
    A.executeHairTriggerSideAction(w, "west", "[ACTION: ground_offensive] Advance!");
    assert.equal(w.last_west_action, "ground_offensive");
    const r = f(before, snap(w));
    // West 150 vs East 42 ground power: East loses 2 troops and max(1, floor(108 / 48)) = 2 tank hits (it has 1 tank);
    // West loses floor(42 / 96) = 0 tank hits (HT_TANK_LOSS)
    assert.deepEqual(r.losses.map((l: any) => [l.side, l.kind, l.n, l.cause]), [["east", "troop", 2, "ground_offensive"], ["east", "tank", 1, "ground_offensive"]]);
    // East now weaker: its offensive is repulsed and East loses a trooper
    const b2 = snap(w);
    A.executeHairTriggerSideAction(w, "east", "[ACTION: ground_offensive] Counter-attack!");
    assert.equal(w.last_east_action, "ground_offensive_repulsed");
    assert.deepEqual(f(b2, snap(w)).losses.map((l: any) => [l.side, l.kind, l.n, l.cause]), [["east", "troop", 1, "ground_offensive_repulsed"]]);
    // building raises counts: never a loss
    const w2 = A.createHairTriggerWorld(4243);
    w2.twin_resources = 999;
    const b3 = snap(w2);
    A.executeHairTriggerSideAction(w2, "west", "[ACTION: train_troops] Muster.");
    A.executeHairTriggerSideAction(w2, "west", "[ACTION: build_tank] Roll out.");
    assert.ok(w2.twin_troops > b3.twin_troops && w2.twin_tanks > b3.twin_tanks, `builds went through (${w2.last_west_action})`);
    assert.deepEqual(f(b3, snap(w2)).losses, []);
  });

  it("remnants stand in for drawn units nearest the enemy base, then for units already gone from view", () => {
    const { htPickRemnantUnits: pick } = fns;
    const u = (id: string, side: string, kind: string, x: number, alive = true, remnant = false) =>
      ({ id, side, kind, alive, remnant, group: { position: { x, z: 0 } } });
    const units = [
      u("a", "east", "troop", 300), u("b", "east", "troop", 100), u("c", "east", "troop", 200, false),
      u("d", "east", "troop", 50, false, true), u("e", "west", "troop", 0), u("f", "east", "tank", 0),
    ];
    // East's enemy base is at x = -340: drawn b (100) then a (300), then the hidden c
    assert.deepEqual(pick(units, "east", "troop", 3, -340, 0).map((x: any) => x.id), ["b", "a", "c"]);
    assert.deepEqual(pick(units, "east", "troop", 9, -340, 0).map((x: any) => x.id), ["b", "a", "c"], "never more than exist; d is already a remnant");
    assert.deepEqual(pick(units, "east", "tank", 1, -340, 0).map((x: any) => x.id), ["f"]);
    assert.deepEqual(pick(units, "east", "troop", 0, -340, 0), []);
  });

  it("caps: 200 wrecks and 400 casualties, oldest removed first", () => {
    const { htCapRemnants: cap } = fns;
    assert.match(page, /const HT_REMNANT_CAP = Object\.freeze\(\{ wreck: 200, casualty: 400 \}\);/);
    const list = Array.from({ length: 405 }, (_, i) => ({ i }));
    assert.equal(cap(list, 400), 5);
    assert.equal(list.length, 400);
    assert.equal(list[0].i, 5, "oldest dropped");
    assert.equal(cap(list, 400), 0);
  });

  it("a new match clears every remnant; spawning, governor and drawing are wired", () => {
    const sync = extract("syncHairTriggerRemnants");
    assert.match(sync, /if \(newMatch\) \{ htClearRemnants\(\); return; \}/);
    assert.match(sync, /if \(!htKeepRemnants \|\| !losses\.length/, "nothing spawned while the setting is off");
    const clear = extract("htClearRemnants");
    assert.match(clear, /htRem\.wrecks\.length = 0;/);
    assert.match(clear, /htRem\.casualties\.length = 0;/);
    // the board sync runs before units are spawned to match the counts
    const apply = page.slice(page.indexOf("function applyHairTriggerBoard("), page.indexOf("function applyHairTriggerBoard(") + 8000);
    assert.ok(apply.indexOf("syncHairTriggerRemnants(board);") > 0 && apply.indexOf("syncHairTriggerRemnants(board);") < apply.indexOf("createCnCCombatUnit(side, \"troop\""));
    const anim = extract("animateHtRemnants");
    assert.match(anim, /const show = htKeepRemnants && _htGovShedStage < 2;/);
    assert.match(anim, /if \(_htGovShedStage < 1\) \{/, "smoke shed at stage 1");
    assert.match(page, /animateHtRemnants\(t, dt\);/);
    // instanced: one InstancedMesh per part, 9 in all
    const meshes = extract("ensureHtRemnantMeshes");
    assert.equal((meshes.match(/: inst\(/g) || []).length, 9);
  });

  it("modelled remnant meshes: a small glb with the named parts, loaded lazily, boxes kept as the fallback", () => {
    const glbPath = join(root, "files/avatar/models/remnants.glb");
    const size = statSync(glbPath).size;
    assert.ok(size <= 300 * 1024, `remnants.glb is ${size} bytes (budget 300 KB)`);
    const buf = readFileSync(glbPath);
    assert.equal(buf.toString("ascii", 0, 4), "glTF");
    const jsonLen = buf.readUInt32LE(12);
    const gltf = JSON.parse(buf.toString("utf8", 20, 20 + jsonLen));
    const names = gltf.nodes.map((n: any) => n.name);
    for (const n of ["wreck_hull", "wreck_turret", "wreck_barrel", "scorch", "soldier_tint", "soldier_base"]) {
      assert.ok(names.includes(n), `node ${n}`);
      const mesh = gltf.meshes[gltf.nodes.find((x: any) => x.name === n).mesh];
      assert.ok("COLOR_0" in mesh.primitives[0].attributes, `${n} has vertex colours`);
    }
    // the box meshes are still built first (the fallback); the glb only swaps geometry on the same instanced meshes
    const ensure = extract("ensureHtRemnantMeshes");
    assert.match(ensure, /if \(htRem\.glb\) applyHtRemnantGlb\(htRem\.meshes, htRem\.glb\);\s*else loadHtRemnantGlb\(\);/);
    const load = extract("loadHtRemnantGlb");
    assert.match(load, /htRem\.glbState = "failed \(box meshes drawn\)";/);
    const apply = extract("applyHtRemnantGlb");
    assert.match(apply, /M\.tread\.count = 0;/);
    assert.match(apply, /new THREE\.InstancedMesh\(parts\.scorch, [^;]*HT_REMNANT_CAP\.wreck\)/, "scorch marks capped like the wrecks");
    const rebuild = extract("rebuildHtRemnantInstances");
    assert.match(rebuild, /M\.body\.setColorAt\(i, _htRemCol\);/, "the figure keeps the side tint");
    // the static build ships it
    assert.match(readFileSync(join(root, "src/scripts/build-web.mjs"), "utf8"), /copyFileSync\(remnantsSrc, join\(webDir, "models", "remnants\.glb"\)\)/);
  });
});

// Tank losses (HT_TANK_LOSS in src/web/browser-arena.mjs): ground combat costs tanks on both sides, heavy tanks are
// tougher (accumulated armour damage), and a missile base hit within 10 m destroys a tank. Rockets, drones and other
// orders never remove tanks.
import { before, describe, it } from "node:test";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
let A: any;
let TL: any;

const pow = (w: any, s: string) => w[`${s}_tanks`] * 24 + w[`${s}_troops`] * 6 + (w[`${s}_drones`] ?? 0) * 3;

describe("Hair Trigger: tank losses (HT_TANK_LOSS)", () => {
  before(async () => {
    A = await import(pathToFileURL(join(root, "src/web/browser-arena.mjs")).href);
    TL = A.HT_TANK_LOSS;
  });
  it("the constants are the documented ones and the heavy armour is in HT_FACTION", () => {
    assert.deepEqual({ ...TL }, { marginPerHit: 48, minLoserHits: 1, winnerPowPerHit: 96, baseHitRadius: 10, baseHitTanks: 1, minWarheadDmg: 0.5 });
    assert.equal(A.HT_FACTION.heavy.heavyTankArmor, 6);
    assert.equal(A.HT_FACTION.swarm.heavyTankArmor, undefined);
  });

  it("a won ground offensive: the loser loses tanks by the margin, the winner by the loser's strength", () => {
    const w = A.createHairTriggerWorld(4242, { west: "swarm", east: "swarm" });
    Object.assign(w, { twin_tanks: 8, twin_troops: 12, twin_drones: 0, lily_tanks: 5, lily_troops: 3, lily_drones: 0 });
    const pW = pow(w, "twin"), pE = pow(w, "lily"); // 264 vs 138
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: ground_offensive] Advance!");
    assert.equal(r.actionKind, "ground_offensive");
    assert.equal(w.lily_tanks, 5 - Math.max(1, Math.floor((pW - pE) / 48))); // 2 lost
    assert.equal(w.twin_tanks, 8 - Math.floor(pE / 96)); // 1 lost
    assert.equal(w.lily_troops, 1, "troop losses unchanged");
    assert.match(r.verdict, /2 East tanks destroyed\..*1 West tank destroyed\./);
    assert.deepEqual(w.last_tank_losses.map((l: any) => [l.side, l.tanks, l.cause]), [["west", 1, "ground_offensive"], ["east", 2, "ground_offensive"]]);
  });

  it("a repulsed offensive: the attacker loses at least one tank, the defender by the attacker's strength", () => {
    const w = A.createHairTriggerWorld(4243, { west: "swarm", east: "swarm" });
    Object.assign(w, { twin_tanks: 2, twin_troops: 3, twin_drones: 0, lily_tanks: 6, lily_troops: 9, lily_drones: 0 });
    const pW = pow(w, "twin"), pE = pow(w, "lily"); // 66 vs 198
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: ground_offensive] Charge!");
    assert.equal(r.actionKind, "ground_offensive_repulsed");
    assert.equal(w.twin_tanks, 2 - Math.min(2, Math.max(1, Math.floor((pE - pW) / 48))));
    assert.equal(w.lily_tanks, 6 - Math.floor(pW / 96)); // 0 lost
    assert.equal(w.twin_troops, 2);
    // equal power is a repulse too, and still costs the attacker a tank
    const e = A.createHairTriggerWorld(4244, { west: "swarm", east: "swarm" });
    Object.assign(e, { twin_tanks: 3, twin_troops: 3, twin_drones: 0, lily_tanks: 3, lily_troops: 3, lily_drones: 0 });
    A.executeHairTriggerSideAction(e, "west", "[ACTION: ground_offensive]");
    assert.equal(e.twin_tanks, 2);
    assert.equal(e.lily_tanks, 3);
  });

  it("heavy tanks: regular tanks die first, then 6 accumulated hits destroy a heavy tank (4 tank-equivalents)", () => {
    const w = A.createHairTriggerWorld(4245, { west: "swarm", east: "heavy" });
    // East: 1 regular + 2 heavy (= 9 tank-equivalents). West attacks with a margin of 5 hits.
    Object.assign(w, { lily_tanks: 9, lily_heavy_tanks: 2, lily_troops: 0, lily_drones: 0 });
    Object.assign(w, { twin_tanks: 0, twin_troops: 0, twin_drones: 0 });
    w.twin_troops = Math.ceil((9 * 24 + 5 * 48) / 6) + 1; // margin just over 5 x 48
    A.executeHairTriggerSideAction(w, "west", "[ACTION: ground_offensive]");
    assert.equal(w.lily_tanks, 8, "the regular tank died; 4 hits went into heavy armour");
    assert.equal(w.lily_heavy_tanks, 2);
    assert.equal(w.lily_heavy_damage, 4);
    // a second offensive with a margin of 2 hits: 4 + 2 = 6 accumulated hits
    const w2 = { ...w };
    w2.twin_troops = Math.ceil((8 * 24 + 2 * 48) / 6) + 1;
    const r = A.executeHairTriggerSideAction(w2, "west", "[ACTION: ground_offensive]");
    assert.equal(w2.lily_heavy_tanks, 1, "4 + 2 = 6 hits destroy one heavy tank");
    assert.equal(w2.lily_tanks, 4);
    assert.equal(w2.lily_heavy_damage, 0);
    assert.match(r.verdict, /1 East tank destroyed \(1 heavy\)/);
    // the last heavy tank: excess hits do nothing once no tank is left, and the damage resets
    const w3 = { ...w2, lily_heavy_damage: 5 };
    w3.twin_troops = 200;
    A.executeHairTriggerSideAction(w3, "west", "[ACTION: ground_offensive]");
    assert.equal(w3.lily_tanks, 0);
    assert.equal(w3.lily_heavy_tanks, 0);
    assert.equal(w3.lily_heavy_damage, 0);
  });

  it("losing tanks frees the unit cap (3 supply per tank)", () => {
    const w = A.createHairTriggerWorld(4246, { west: "swarm", east: "swarm" });
    Object.assign(w, { twin_tanks: 8, twin_troops: 12, twin_drones: 0, lily_tanks: 5, lily_troops: 3, lily_drones: 0 });
    const u0 = A.hairTriggerPopulation(w, "lily").units;
    A.executeHairTriggerSideAction(w, "west", "[ACTION: ground_offensive]");
    assert.equal(A.hairTriggerPopulation(w, "lily").units, u0 - 2 * 3 - 2, "2 tanks (x3) and 2 troops");
  });

  it("fire: a base hit within 10 m destroys one tank, a base hit at 10-24 m does not (over many seeds)", () => {
    let close = 0, far = 0;
    for (let seed = 1; seed <= 400 && (close < 3 || far < 3); seed++) {
      const w = A.createHairTriggerWorld(70000 + seed * 13, { west: "heavy", east: "heavy" });
      w.twin_energy = 100;
      w.lily_tanks = 5;
      const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: fire] Launch!");
      if (r.actionKind !== "fire") continue;
      const miss = Number(/impacted ([\d.]+)m off/.exec(r.verdict)![1]);
      if (miss < 10) {
        close++;
        assert.equal(w.lily_tanks, 4, `miss ${miss} m`);
        assert.match(r.verdict, /1 East tank destroyed/);
      } else {
        far++;
        assert.equal(w.lily_tanks, 5, `miss ${miss} m`);
      }
    }
    assert.ok(close >= 3 && far >= 1, `close ${close}, far ${far}`);
  });

  it("salvos: one tank per base hit within 10 m; swarm rocket barrages (0.4x) never destroy tanks", () => {
    let hits = 0;
    for (let seed = 1; seed <= 60 && hits < 3; seed++) {
      const w = A.createHairTriggerWorld(71000 + seed * 17, { west: "heavy", east: "swarm" });
      Object.assign(w, { twin_ammo: 6, twin_energy: 300, lily_tanks: 8 });
      const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: salvo]");
      if (r.actionKind !== "salvo") continue;
      const close = w.last_arcs.filter((a: any) => a.result === "base_hit" && a.miss < 10).length;
      hits += close;
      assert.equal(8 - w.lily_tanks, close);
    }
    assert.ok(hits >= 3, `close base hits ${hits}`);
    for (let seed = 1; seed <= 20; seed++) {
      const w = A.createHairTriggerWorld(72000 + seed * 19, { west: "swarm", east: "heavy" });
      Object.assign(w, { twin_resources: 600, twin_energy: 300, lily_tanks: 8 });
      A.executeHairTriggerSideAction(w, "west", "[ACTION: rocket_barrage]");
      assert.equal(w.lily_tanks, 8);
    }
  });

  it("drone strikes and the economy tick (dehydration) never remove tanks", () => {
    const w = A.createHairTriggerWorld(4247, { west: "swarm", east: "heavy" });
    Object.assign(w, { twin_drones: 48, lily_tanks: 3, lily_water: 0 });
    A.executeHairTriggerSideAction(w, "west", "[ACTION: drone_strike]");
    assert.equal(w.lily_tanks, 3);
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(w.lily_tanks, 3);
  });
});

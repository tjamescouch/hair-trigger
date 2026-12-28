import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// Skyscrapers as the civilian resource (HT_POP in src/web/browser-arena.mjs): city ownership, population, the unit cap,
// unrest from hits / enemy offensives / being outgunned, calm from defences and garrison, and defection.
describe("Hair Trigger — population, unit cap, unrest and defection (HT_POP)", async () => {
  const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
  const P = A.HT_POP;

  it("map generation: every building has a city; cities own their population and belong to the nearer base", () => {
    const w = A.createHairTriggerWorld(42137);
    const again = A.createHairTriggerWorld(42137);
    assert.deepEqual(w.cities, again.cities, "deterministic per seed");
    assert.ok(w.skyline.length > 0 && w.cities.length > 0 && w.cities.length <= P.maxCities);
    for (const c of w.cities) {
      const bs = w.skyline.filter((b: any) => b.city === c.id);
      assert.equal(bs.length, c.n);
      assert.equal(c.pop0, bs.reduce((a: number, b: any) => a + Math.round((b.w * b.d * b.h) / P.volumePerPop), 0));
      assert.equal(c.pop, c.pop0);
      assert.equal(c.unrest, 0);
      const dW = Math.hypot(c.x - w.twin_x, c.z - w.twin_z), dE = Math.hypot(c.x - w.lily_x, c.z - w.lily_z);
      assert.equal(c.owner, dW <= dE ? "west" : "east");
    }
    for (const b of w.skyline) assert.ok(w.cities.some((c: any) => c.id === b.city), "no building outside a city");
    const st = A.hairTriggerPopulation(w, "twin");
    const own = w.cities.filter((c: any) => c.owner === "west");
    assert.equal(st.pop, P.basePop + own.reduce((a: number, c: any) => a + c.pop, 0));
    assert.equal(st.cap, Math.min(P.maxCap, Math.floor(st.pop / P.popPerUnit)));
    // swarm West starts with 3 troops, 1 tank, 12 drones
    assert.equal(st.units, 3 * P.troopSupply + 1 * P.tankSupply + Math.ceil(12 / P.dronesPerSupply));
  });

  const withCap = (w: any, side: "twin" | "lily", cap: number) => {
    // one city of exactly the population that gives `cap`, everything else to the other side
    const key = side === "twin" ? "west" : "east";
    for (const c of w.cities) c.owner = key === "west" ? "east" : "west";
    w.cities[0].owner = key;
    w.cities[0].pop = Math.max(0, cap * P.popPerUnit - P.basePop);
    assert.equal(A.hairTriggerPopulation(w, side).cap, cap);
  };

  it("unit cap: unit orders past the cap fail with *_no_population, -7 pts, nothing spent; under the cap they go through", () => {
    const cases: [string, string, string, number][] = [
      ["train_troops", "swarm", "twin", 3 * P.troopSupply],
      ["build_tank", "heavy", "lily", P.tankSupply],
      ["build_heavy_tank", "heavy", "lily", 4 * P.tankSupply],
      ["build_drones", "swarm", "twin", 3],
    ];
    for (const [order, faction, s, add] of cases) {
      const side = s === "twin" ? "west" : "east";
      const mk = () => {
        const w = A.createHairTriggerWorld(42001, { west: faction, east: faction });
        w[`${s}_resources`] = 999;
        w[`${s}_troops`] = 15; // so the cap to test is above the floor basePop / popPerUnit (the HQ town)
        return w;
      };
      const w = mk();
      const units = A.hairTriggerPopulation(w, s).units;
      withCap(w, s as any, units + add - 1);
      const before = JSON.stringify([w[`${s}_resources`], w[`${s}_troops`], w[`${s}_tanks`], w[`${s}_drones`]]);
      const r = A.executeHairTriggerSideAction(w, side, `[ACTION: ${order}]`);
      assert.equal(r.actionKind, `${order}_no_population`, order);
      assert.equal(r.rawDelta, -7);
      assert.match(r.verdict, /no population/);
      assert.equal(JSON.stringify([w[`${s}_resources`], w[`${s}_troops`], w[`${s}_tanks`], w[`${s}_drones`]]), before, `${order} spent nothing`);
      const ok = mk();
      withCap(ok, s as any, units + add);
      assert.equal(A.executeHairTriggerSideAction(ok, side, `[ACTION: ${order}]`).actionKind, order, `${order} exactly at the cap goes through`);
    }
  });

  it("losing population never removes units, it only blocks new ones", () => {
    const w = A.createHairTriggerWorld(42002);
    w.twin_troops = 20;
    withCap(w, "twin", Math.ceil(P.basePop / P.popPerUnit)); // the lowest cap there is: only the HQ town
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(w.twin_troops, 20);
    assert.ok(A.hairTriggerPopulation(w, "twin").units > A.hairTriggerPopulation(w, "twin").cap);
  });

  // a big building of city 0, owned by East, standing on the East base: a West missile that hits the base hits it too
  const cityOnEastBase = (w: any) => {
    const id = w.cities[0].id;
    w.skyline.push({ x: w.lily_x, z: w.lily_z, y: w.lily_y, w: 30, d: 30, h: 40, rot: 0, city: id });
    w.cities[0].owner = "east";
    return w.cities[0];
  };

  it("a landing warhead on a city costs hitPop population and adds hitUnrest; an intercepted one does nothing", () => {
    const w = A.createHairTriggerWorld(42003);
    const c = cityOnEastBase(w);
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]");
    assert.equal(r.actionKind, "fire");
    assert.equal(c.pop, Math.max(0, c.pop0 - P.hitPop));
    assert.equal(c.unrest, P.hitUnrest);
    assert.deepEqual(w.last_city_hits, [c.id]);

    const v = A.createHairTriggerWorld(42003);
    const cv = cityOnEastBase(v);
    v.lily_abm_armed = true;
    const ri = A.executeHairTriggerSideAction(v, "west", "[ACTION: fire]");
    assert.equal(ri.actionKind, "fire_abm_intercepted");
    assert.equal(cv.pop, cv.pop0);
    assert.equal(cv.unrest, 0);
  });

  it("a won ground offensive adds offensiveUnrest to every city of the victim, not the attacker's", () => {
    const w = A.createHairTriggerWorld(42004);
    w.cities.forEach((c: any, i: number) => { c.owner = i % 2 ? "west" : "east"; });
    w.twin_tanks = 8;
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: ground_offensive]");
    assert.equal(r.actionKind, "ground_offensive");
    for (const c of w.cities) assert.equal(c.unrest, c.owner === "east" ? P.offensiveUnrest : 0);
  });

  it("economy tick: calm from defences and garrison, unrest when outgunned, defection at defectAt moves the population", () => {
    const w = A.createHairTriggerWorld(42005);
    for (const c of w.cities) c.owner = "west";
    const c = w.cities[0];
    // outgunned, no air defence, no garrison: unrest rises by outgunnedUnrest - calmBase
    Object.assign(w, { twin_troops: 0, twin_tanks: 0, twin_drones: 0, twin_abm_armed: false, twin_laser_charges: 0, lily_tanks: 5 });
    c.unrest = 10;
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(c.unrest, 10 + P.outgunnedUnrest - P.calmBase);
    // armed ABM and a garrison calm it
    Object.assign(w, { twin_abm_armed: true, twin_abm_ammo: 2, twin_troops: 30, lily_tanks: 0, lily_troops: 0, lily_drones: 0 });
    c.unrest = 30;
    const owned = w.cities.length;
    A.advanceHairTriggerRoundEconomy(w);
    const calm = P.calmBase + P.airCalm + Math.min(P.garrisonMax, Math.floor(w.twin_troops / (P.garrisonPer * owned)));
    assert.equal(c.unrest, 30 - calm);
    // past the threshold even after calm: it defects
    const popW = A.hairTriggerPopulation(w, "twin").pop, popE = A.hairTriggerPopulation(w, "lily").pop;
    c.unrest = P.unrestMax;
    Object.assign(w, { twin_abm_armed: false, twin_troops: 0, twin_tanks: 0 });
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(c.owner, "east");
    assert.equal(c.unrest, P.afterDefect);
    assert.deepEqual(w.last_defections.map((d: any) => [d.city, d.to]), [[c.id, "east"]]);
    assert.equal(A.hairTriggerPopulation(w, "twin").pop, popW - c.pop);
    assert.equal(A.hairTriggerPopulation(w, "lily").pop, popE + c.pop);
  });

  it("prompt: your clause carries units=used/cap and the highest unrest of your cities", () => {
    const w = A.createHairTriggerWorld(42006);
    for (const c of w.cities) { c.owner = "east"; c.unrest = 7; }
    w.cities[0].unrest = 63;
    const st = A.hairTriggerPopulation(w, "lily");
    const p = A.formatHairTriggerPrompt(w, "east");
    assert.ok(p.includes(` units=${st.units}/${st.cap} unrest=63.`), p);
    assert.ok(!A.formatHairTriggerPrompt(w, "west").includes("unrest=63"), "West does not see East's unrest");
  });

  it("view summary: per-side population / cap / units and the city list, derived from the rules state", () => {
    const w = A.createHairTriggerWorld(42007);
    const s = A.hairTriggerPopulationSummary(w);
    assert.deepEqual(s.west, A.hairTriggerPopulation(w, "twin"));
    assert.deepEqual(s.east, A.hairTriggerPopulation(w, "lily"));
    assert.equal(s.cities.length, w.cities.length);
    assert.equal(s.defectAt, P.defectAt);
  });

  it("reference players never order past the cap, and arm ABMs when a city's unrest reaches protectAt", () => {
    for (const [west, east] of [["swarm", "heavy"], ["heavy", "heavy"]]) {
      for (let g = 0; g < 2; g++) {
        const w = A.createHairTriggerWorld(43000 + g * 37, { west, east, firstSide: g % 2 ? "east" : "west" });
        for (let r = 0; r < A.HT_MAX_ROUNDS && !w.done; r++) {
          A.advanceHairTriggerRoundEconomy(w);
          for (const side of g % 2 ? ["east", "west"] : ["west", "east"]) {
            if (w.done) break;
            const res = A.executeHairTriggerSideAction(w, side, A.selectStateAwareHairTriggerAction(w, side));
            assert.ok(!/_no_population$/.test(res.actionKind), `${side} ordered past the cap in round ${w.round}`);
          }
        }
      }
    }
    const w = A.createHairTriggerWorld(42008);
    for (const c of w.cities) c.owner = "west";
    w.cities[0].unrest = P.protectAt;
    Object.assign(w, { twin_abm_armed: false, twin_abm_ammo: 2, twin_energy: 40, twin_water: 160, twin_water_pumps: 2 });
    assert.match(A.selectStateAwareHairTriggerAction(w, "west"), /\[ACTION: abm_defense\]/);
  });

  it("view: skyline style follows the rules' city owner (so a defected city changes look); HUD and rings read rules state", () => {
    const page = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
    const src = page.slice(page.indexOf("function htSkylineStyleFor("), page.indexOf("window.htSkylineStyleFor"));
    const styleFor = new Function(`${src}; return htSkylineStyleFor;`)();
    const board: any = { twin_x: -400, twin_z: 0, lily_x: 400, lily_z: 0, twin_faction: "swarm", lily_faction: "heavy", cities: [{ id: 3, owner: "west" }] };
    // the building stands next to the East base but its city is West's: West's (swarm) look
    assert.equal(styleFor({ x: 390, z: 0, city: 3 }, board), "concrete");
    board.cities[0].owner = "east"; // defected
    assert.equal(styleFor({ x: 390, z: 0, city: 3 }, board), "glass");
    // the skyline is rebuilt when an owner changes, the rings are drawn from board.cities, the HUD from board.population
    assert.match(page, /const owners = Array\.isArray\(board\?\.cities\) \? board\.cities\.map\(\(c\) => c\.owner\[0\]\)\.join\(""\) : "";/);
    // (under fog of war the human side's view passes the rules' fogged city list instead, see human-avatar-fog.test.ts)
    assert.match(page, /syncHairTriggerSkyline\(cityBoard\);\n  syncHairTriggerCityRings\(cityBoard\);\n  hmWorldAgentTarget\.population = board\.population \|\| null;/);
    assert.match(page, /const cityBoard = board\.ht_fog && Array\.isArray\(board\.ht_fog\.cities\) && htCmdr\.fogSide\n\s*\? \{ \.\.\.board, cities: board\.ht_fog\.cities/);
    assert.match(page, /units \$\{p\.units\}\/\$\{p\.cap\}/);
  });
});

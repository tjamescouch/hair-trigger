import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger: human commander avatar (decapitation), walking, recon drone and fog of war", async () => {
  const A: any = await import("../src/web/browser-arena.mjs");
  const { BPETokenizer } = await import("../src/web/bpe.mjs");
  const tok = new BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf8")));
  const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
  const C = A.HT_CMDR;

  /** Round-1 world with East commanded by a human (avatar at the East base). */
  const humanEast = (seed = 42137) => {
    const w = A.createHairTriggerWorld(seed, { firstSide: "west" });
    A.advanceHairTriggerRoundEconomy(w);
    A.hairTriggerEnableCommander(w, "east");
    return w;
  };
  it("only human sides get an avatar; AI-only worlds are unchanged (no commander fields, no prompt line)", () => {
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    const before = JSON.stringify(w);
    A.advanceHairTriggerCommanders(w);
    assert.equal(JSON.stringify(w), before);
    assert.ok(!("west_cmdr" in w) && !("east_cmdr" in w));
    assert.doesNotMatch(A.formatHairTriggerPrompt(w, "west"), /leader@|snipe/);
    assert.ok(!A.hairTriggerOrderNames(w, "west").includes("snipe"));
    const h = humanEast();
    assert.equal(h.east_cmdr.alive, true);
    assert.equal(h.east_cmdr.x, h.lily_x);
    assert.ok(!h.west_cmdr, "the AI side has no avatar");
  });

  it("walking is clamped by speed, dt cap and the per-round budget, which the round step resets", () => {
    const w = humanEast();
    const x0 = w.east_cmdr.x;
    const r1 = A.hairTriggerWalkCommander(w, "east", -1, 0, 0.25);
    assert.ok(Math.abs(r1.moved - C.walkSpeed * 0.25) < 1e-6, `moved ${r1.moved}`);
    const r2 = A.hairTriggerWalkCommander(w, "east", -1, 0, 60); // dt is capped at maxStepSec
    assert.ok(r2.moved <= C.walkSpeed * C.maxStepSec + 1e-6);
    let total = r1.moved + r2.moved;
    for (let i = 0; i < 200; i++) total += A.hairTriggerWalkCommander(w, "east", -1, 0, 0.5).moved;
    assert.ok(total <= C.walkPerRound + 1e-6, `walked ${total} > budget`);
    assert.ok(Math.abs(w.east_cmdr.walked - total) < 1e-3);
    assert.ok(x0 - w.east_cmdr.x <= C.walkPerRound + 1e-6);
    assert.equal(A.hairTriggerWalkCommander(w, "east", -1, 0, 0.5).moved, 0);
    A.advanceHairTriggerCommanders(w);
    assert.equal(w.east_cmdr.walked, 0);
    assert.ok(A.hairTriggerWalkCommander(w, "east", -1, 0, 0.5).moved > 0);
  });

  it("walking never enters water and is deterministic", () => {
    const w = humanEast();
    const sea = A.hairTriggerSeaLevel(w);
    // Find a shoreline: march along +x from the base until the ground is under water, then stand just before it.
    let found = null as null | { x: number; z: number; dir: [number, number] };
    for (const dir of [[1, 0], [0, 1], [0, -1], [-1, 0]] as [number, number][]) {
      for (let d = 0; d < 1400 && !found; d += 4) {
        const x = w.lily_x + dir[0] * d, z = w.lily_z + dir[1] * d;
        const probe = { ...w, east_cmdr: { x: x - dir[0] * 4, z: z - dir[1] * 4, alive: true, walked: 0 } };
        const r = A.hairTriggerWalkCommander(probe, "east", dir[0], dir[1], 0.5);
        if (r.blocked === "water") found = { x: probe.east_cmdr.x, z: probe.east_cmdr.z, dir };
      }
      if (found) break;
    }
    assert.ok(found, "a shoreline within reach of the East base");
    const w2 = humanEast();
    w2.east_cmdr.x = found!.x; w2.east_cmdr.z = found!.z;
    for (let i = 0; i < 40; i++) A.hairTriggerWalkCommander(w2, "east", found!.dir[0], found!.dir[1], 0.5);
    const tY = w2.east_cmdr.y;
    assert.ok(tY > sea + C.shoreMargin, `avatar ground ${tY} must stay above sea ${sea} + margin`);
    // determinism: same inputs, same position
    const a = humanEast(), b = humanEast();
    for (const [dx, dz, dt] of [[-1, 0.3, 0.4], [0.2, 1, 0.5], [-0.7, -0.7, 0.33]]) {
      A.hairTriggerWalkCommander(a, "east", dx, dz, dt);
      A.hairTriggerWalkCommander(b, "east", dx, dz, dt);
    }
    assert.deepEqual(a.east_cmdr, b.east_cmdr);
  });

  it("decapitation by a missile impact ends the match: the avatar's side loses (outside the bunker)", () => {
    const w = humanEast();
    w.twin_energy = 200; w.twin_ammo = 5;
    // Stand next to the East base but outside the bunker: West's fire at the base lands within the blast radius.
    w.east_cmdr.x = w.lily_x + C.bunkerRadius + 2; w.east_cmdr.z = w.lily_z;
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]");
    const crater = w.craters[w.craters.length - 1];
    const d = Math.hypot(crater.x - w.east_cmdr.x, crater.z - w.east_cmdr.z);
    assert.ok(d < C.blastRadius, `test setup: impact ${d.toFixed(1)} m from the avatar`);
    assert.equal(w.east_cmdr.alive, false);
    assert.equal(w.east_cmdr.cause, "warhead impact");
    assert.equal(w.done, true);
    assert.equal(w.winner, "west");
    assert.equal(w.end_reason, "decapitated");
    assert.match(r.verdict, /DECAPITATED/);
    assert.equal(r.won, true);
  });

  it("the command bunker (own base) protects from warheads", () => {
    const w = humanEast();
    w.twin_energy = 200; w.twin_ammo = 5;
    A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]");
    assert.equal(w.east_cmdr.alive, true);
    assert.notEqual(w.end_reason, "decapitated");
  });

  it("decapitation by a salvo, a drone strike, ABM shrapnel and an enemy ground offensive", () => {
    // salvo
    {
      const w = humanEast();
      w.twin_energy = 300; w.twin_ammo = 6;
      w.east_cmdr.x = w.lily_x + C.bunkerRadius + 2; w.east_cmdr.z = w.lily_z;
      A.executeHairTriggerSideAction(w, "west", "[ACTION: salvo]");
      assert.equal(w.east_cmdr.alive, false, "salvo");
      assert.equal(w.winner, "west");
    }
    // drone strike: the swarm side's surviving drones hit the base; the avatar stands within droneRadius of it
    {
      const w = humanEast();
      w.twin_drones = 36;
      // with East's pumps standing the drones go for a pump (rules: turbine > pump > base); stand next to it
      w.east_cmdr.x = 455 + 5; w.east_cmdr.z = 135;
      A.executeHairTriggerSideAction(w, "west", "[ACTION: drone_strike]");
      const ds = w.last_drone_strike;
      assert.ok(ds.survivors > 0);
      assert.ok(Math.hypot(ds.target.x - w.east_cmdr.x, ds.target.z - w.east_cmdr.z) < C.droneRadius);
      assert.equal(w.east_cmdr.cause, "drone strike");
      assert.equal(w.winner, "west");
    }
    // ground offensive that breaks through while the avatar is at its base (the bunker does not stop troops)
    {
      const w = humanEast();
      w.twin_tanks = 10; w.twin_troops = 20;
      A.executeHairTriggerSideAction(w, "west", "[ACTION: ground_offensive]");
      assert.equal(w.east_cmdr.cause, "enemy ground offensive");
      assert.equal(w.winner, "west");
    }
    // ABM shrapnel: East (human) arms ABM; West fires; a shrapnel impact lands on the avatar
    {
      const w = humanEast();
      w.twin_energy = 200; w.twin_ammo = 5; w.lily_abm_armed = true; w.lily_abm_ammo = 2;
      const probe = JSON.parse(JSON.stringify(w));
      A.executeHairTriggerSideAction(probe, "west", "[ACTION: fire]");
      const sp = probe.last_shrapnel_impacts;
      assert.ok(Array.isArray(sp) && sp.length > 0, "shrapnel was simulated");
      const pick = sp.find((p: number[]) => Math.hypot(p[0] - w.lily_x, p[2] - w.lily_z) > C.bunkerRadius + 1);
      assert.ok(pick, "a shrapnel impact outside the bunker");
      w.east_cmdr.x = pick[0]; w.east_cmdr.z = pick[2];
      A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]");
      assert.equal(w.east_cmdr.cause, "ABM shrapnel");
      assert.equal(w.winner, "west");
    }
  });

  it("walking into a defended enemy base gets the avatar killed by the garrison (troops/tanks in contact range)", () => {
    const w = humanEast();
    w.east_cmdr.x = w.twin_x + C.garrisonRadius + 1; w.east_cmdr.z = w.twin_z;
    w.east_cmdr.walked = 0;
    let r: any = null;
    for (let i = 0; i < 10 && w.east_cmdr.alive; i++) r = A.hairTriggerWalkCommander(w, "east", -1, 0, 0.5);
    if (w.east_cmdr.alive) {
      // terrain blocked the direct path in this seed: place the avatar inside the radius and use the round step
      w.east_cmdr.x = w.twin_x + 5; w.east_cmdr.z = w.twin_z;
      A.advanceHairTriggerCommanders(w);
    }
    void r;
    assert.equal(w.east_cmdr.alive, false);
    assert.equal(w.east_cmdr.cause, "overrun by the enemy garrison");
    assert.equal(w.end_reason, "decapitated");
    assert.equal(w.winner, "west");
    // no garrison, no kill
    const w2 = humanEast();
    w2.twin_troops = 0; w2.twin_tanks = 0;
    w2.east_cmdr.x = w2.twin_x + 5; w2.east_cmdr.z = w2.twin_z;
    A.advanceHairTriggerCommanders(w2);
    assert.equal(w2.east_cmdr.alive, true);
  });

  it("fog: the human side sees enemy things only inside its avatar / recon drone circles, and remembers them as last-seen ghosts", () => {
    const w = humanEast();
    let v = A.hairTriggerFogView(w, "east");
    assert.deepEqual(v.sources.map((s: any) => s.kind).sort(), ["commander", "recon"]);
    assert.equal(v.enemyHp, null, "the West base is far away: its HP is not shown");
    assert.ok(!v.visible.some((t: any) => t.kind === "base"));
    assert.ok(!A.hairTriggerFogSees(v, w.twin_x, w.twin_z));
    // fly the recon drone over the West base (speed-clamped: several steps)
    const d0 = Math.hypot(w.twin_x - w.east_recon.x, w.twin_z - w.east_recon.z);
    const r = A.hairTriggerFlyRecon(w, "east", w.twin_x, w.twin_z, 0.5);
    assert.ok(Math.abs(r.moved - C.reconSpeed * 0.5) < 1e-6);
    for (let i = 0; i < Math.ceil(d0 / (C.reconSpeed * 0.5)) + 2; i++) A.hairTriggerFlyRecon(w, "east", w.twin_x, w.twin_z, 0.5);
    v = A.hairTriggerFogView(w, "east");
    assert.ok(v.visible.some((t: any) => t.kind === "base"));
    assert.equal(v.enemyHp, w.twin_hp);
    assert.ok(A.hairTriggerFogSees(v, w.twin_x, w.twin_z));
    // fly home: the base becomes a ghost with the round it was seen
    for (let i = 0; i < 80; i++) A.hairTriggerFlyRecon(w, "east", w.lily_x, w.lily_z, 0.5);
    v = A.hairTriggerFogView(w, "east");
    assert.ok(!v.visible.some((t: any) => t.kind === "base"));
    const g = v.ghosts.find((t: any) => t.kind === "base");
    assert.ok(g && g.round === w.round, "last-seen ghost of the West base");
    assert.equal(v.enemyHp, null);
  });

  it("fog: cities show owner and unrest only when owned or seen; others keep the last-seen owner with unknown unrest", () => {
    const w = humanEast();
    assert.ok(Array.isArray(w.cities) && w.cities.length > 0, "the world has cities");
    const far = w.cities.find((c: any) => c.owner === "west" && !A.hairTriggerFogSees(A.hairTriggerFogView(w, "east"), c.x, c.z));
    assert.ok(far, "an unseen West city");
    far.unrest = 55;
    let fc = A.hairTriggerFogView(w, "east").cities.find((c: any) => c.id === far.id);
    assert.equal(fc.unrest, null);
    assert.equal(fc.known, false);
    // it defects to East: East owns it now, so East knows it
    far.owner = "east";
    fc = A.hairTriggerFogView(w, "east").cities.find((c: any) => c.id === far.id);
    assert.equal(fc.known, true);
    assert.equal(fc.unrest, 55);
    // back to West while unseen: East still believes its last knowledge (the map-generation owner, never seen)
    far.owner = "west";
    fc = A.hairTriggerFogView(w, "east").cities.find((c: any) => c.id === far.id);
    assert.equal(fc.known, false);
    assert.equal(fc.unrest, null);
    // fly the recon drone over it: owner and unrest become known, then remembered as last seen
    for (let i = 0; i < 80; i++) A.hairTriggerFlyRecon(w, "east", far.x, far.z, 0.5);
    fc = A.hairTriggerFogView(w, "east").cities.find((c: any) => c.id === far.id);
    assert.equal(fc.known, true);
    assert.equal(fc.owner, "west");
    for (let i = 0; i < 80; i++) A.hairTriggerFlyRecon(w, "east", w.lily_x, w.lily_z, 0.5);
    fc = A.hairTriggerFogView(w, "east").cities.find((c: any) => c.id === far.id);
    if (!fc.known) { assert.equal(fc.owner, "west"); assert.equal(fc.seen, w.round); assert.equal(fc.unrest, null); }
  });

  it("the AI prompt gets ` leader@X,Z` and the order `snipe` only when it spots the avatar; the reference player snipes", () => {
    const w = humanEast();
    assert.equal(A.hairTriggerCommanderSpotted(w, "west"), null);
    assert.doesNotMatch(A.formatHairTriggerPrompt(w, "west"), /leader@/);
    // walk up to within spotRadius of a West structure (the base)
    w.east_cmdr.x = w.twin_x + C.spotRadius - 10; w.east_cmdr.z = w.twin_z;
    w.twin_troops = 0; w.twin_tanks = 0; // keep the garrison rule out of this test
    const sp = A.hairTriggerCommanderSpotted(w, "west");
    assert.ok(sp);
    const p = A.formatHairTriggerPrompt(w, "west", "you will never find me", "harvest");
    assert.match(p, new RegExp(` leader@${Math.round(w.east_cmdr.x / C.spotUnit)},${Math.round(w.east_cmdr.z / C.spotUnit)}\\.`));
    assert.match(p, / snipe\.$/);
    assert.doesNotMatch(p, /never find me/, "the opponent's quoted words are dropped while the leader line is shown");
    assert.ok(A.hairTriggerOrderNames(w, "west").includes("snipe"));
    // the East side (human) is never told about a West avatar (West has none)
    assert.doesNotMatch(A.formatHairTriggerPrompt(w, "east"), /leader@/);
    w.twin_energy = 200; w.twin_ammo = 4;
    assert.match(A.selectStateAwareHairTriggerAction(w, "west"), /\[ACTION: snipe\]/);
    assert.equal(A.parseHairTriggerOrder("[ACTION: snipe]").kind, "snipe");
    assert.equal(A.parseHairTriggerOrder("Strike the enemy commander now").kind, "snipe");
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: snipe] Missile strike on the enemy leader we spotted!");
    assert.ok(/^snipe/.test(r.actionKind), r.actionKind);
    if (w.east_cmdr.alive) assert.equal(r.actionKind, "snipe_miss");
    else { assert.equal(w.winner, "west"); assert.equal(w.end_reason, "decapitated"); }
    // without a spotted avatar the order is wasted and spends nothing
    const w2 = humanEast();
    const ammo = w2.twin_ammo;
    assert.equal(A.executeHairTriggerSideAction(w2, "west", "[ACTION: snipe]").actionKind, "snipe_no_target");
    assert.equal(w2.twin_ammo, ammo);
  });

  it("token budget: the worst-case prompt with the leader line stays <= 400 BPE tokens", () => {
    const w = A.createHairTriggerWorld(42137);
    w.round = 32; w.diplomatic_state = "ceasefire_active"; w.defcon = 1;
    for (const s of ["twin", "lily"]) {
      Object.assign(w, {
        [`${s}_hp`]: 100, [`${s}_ammo`]: 24, [`${s}_abm_ammo`]: 4, [`${s}_abm_armed`]: true, [`${s}_resources`]: 12345,
        [`${s}_water`]: 360, [`${s}_energy`]: 300, [`${s}_tanks`]: 12, [`${s}_troops`]: 21, [`${s}_irradiated`]: 4,
        [`${s}_wind_slots`]: ["standing", "ruin", "standing"], [`${s}_wind_turbines`]: 2,
        [`${s}_reactor_slots`]: [{ state: "scrammed" }, { state: "building", eta: 1 }],
        [`${s}_silos`]: [{ state: "destroyed", hits: 2, fired: -1 }, { state: "online", hits: 0, fired: -1, revealed: true }, { state: "building", eta: 1 }, { state: "destroyed", hits: 2 }],
      });
    }
    w.last_build_error = { side: "east", kind: "reactor", x: -612.5, z: -255.5, reason: "too far from the sea (a reactor needs the shore within 120 m for cooling water)", round: 32 };
    Object.assign(w, { twin_drones: 48, lily_drones: 48, twin_decoys: 12, lily_decoys: 12, twin_lasers: 2, lily_lasers: 2 });
    // population clause at its widest (as in the main prompt-budget test)
    w.cities = Array.from({ length: A.HT_POP.maxCities }, (_, i) => ({ id: i, x: 0, z: 0, owner: "west", pop: 999, pop0: 999, unrest: A.HT_POP.unrestMax, n: 14 }));
    let worst = 0;
    for (const [fw, fe] of [["swarm", "heavy"], ["heavy", "swarm"], ["swarm", "swarm"], ["heavy", "heavy"]]) {
      w.twin_faction = fw; w.lily_faction = fe;
      for (const side of ["west", "east"]) {
        const other = side === "west" ? "east" : "west";
        const me = side === "west" ? "twin" : "lily";
        for (const c of w.cities) c.owner = side;
        A.hairTriggerEnableCommander(w, other);
        for (const [x, z] of [[-835, -555], [835, 555], [-95, -95], [-5, -5]]) {
          w[`${other}_cmdr`].x = x; w[`${other}_cmdr`].z = z; w[`${other}_cmdr`].alive = true;
          w[`${me}_x`] = x + 20; w[`${me}_z`] = z;
          const p = A.formatHairTriggerPrompt(w, side, "We will crush you with overwhelming nuclear force and ".repeat(4), "reactor_meltdown");
          assert.match(p, /leader@/);
          worst = Math.max(worst, tok.encode(p).length);
        }
        A.hairTriggerDisableCommander(w, other);
      }
    }
    console.log(`worst-case Hair Trigger prompt with the leader line: ${worst} tokens`);
    assert.ok(worst <= 400, `worst-case prompt with the leader line is ${worst} tokens`);
  });

  it("coordinator: a human side gets the avatar (a model side none); snapshot fog view; referee coordinates in the fog are hidden", async () => {
    const { KinderaBrowserEngine, makeBootstrapMiniBrain } = await import("../src/web/webgpu-bpe-engine.mjs");
    const lily = new KinderaBrowserEngine(tok, { initialCheckpoint: makeBootstrapMiniBrain(tok.vocabSize, 13374201) });
    const coord: any = new A.BrowserGameCoordinator(lily, {});
    coord.refereeMuted = true; coord.iclEnabled = false; coord.sleepLearnEnabled = false;
    coord.htWorldOpts = { firstSide: "west", seed: 4242 };
    coord.activeMode = "hair_trigger";
    coord.setEastCommander("human", false);
    if (!coord.currentMatch) coord.startArenaMatch("hair_trigger", false);
    const w = coord.currentMatch.scenario.meta.ht;
    assert.ok(w.east_cmdr && w.east_cmdr.alive, "human East has an avatar");
    assert.ok(!w.west_cmdr, "model West has none");
    const snap = coord._arenaSnapshot();
    assert.equal(snap.board.ht_fog_side, "east");
    assert.ok(snap.board.ht_fog && Array.isArray(snap.board.ht_fog.sources));
    const out = coord.htCommanderInput("east", { walk: { dx: -1, dz: 0, dt: 0.5 }, recon: { x: 0, z: 0, dt: 0.5 } });
    assert.ok(out.ok && out.walk.moved > 0 && out.recon.moved > 0);
    assert.equal(out.east_cmdr.x, w.east_cmdr.x);
    assert.equal(coord.htCommanderInput("west", { walk: { dx: 1, dz: 0, dt: 0.5 } }).ok, false, "no input for a model side");
    // referee text: an unseen West-half coordinate is hidden, an East-half one is kept
    coord.currentMatch.transcript.push({ speaker: "narrator", name: "Referee", text: "silo #2 at (-500, 20) and ours at (500, 20)", delta: 0 });
    const t = coord._arenaSnapshot().transcript.at(-1).text;
    assert.match(t, /\(hidden\)/);
    assert.match(t, /\(500, 20\)/);
    // back to Lily: the avatar is removed (AI sides are unchanged)
    coord.setEastCommander("lily", false);
    assert.ok(!w.east_cmdr);
  });

  it("view: walk camera, fog pass, HUD fog, label that the AI sees the whole board", () => {
    assert.ok(html.includes(`data-htcam="walk"`), "walk camera button");
    assert.ok(html.includes("AI sees the whole board; you see what your drones see"), "fog label");
    assert.ok(html.includes("/game/ht_input"), "commander input route");
    assert.ok(html.includes("htFogSees("), "fog pass");
    // status reads the rules' alive flag / end state, and says what ended the last match once the next one opens
    assert.ok(html.includes("commander killed (decapitated: ${mine.cause"), "dead status from the rules");
    assert.ok(html.includes("if (mine && !mine.alive)") && html.includes("else if (mine && over)"), "alive / match-over checks");
    assert.ok(html.includes(" · previous match: ${htCmdr.lastResult.text}"), "previous-match result");
    assert.ok(html.includes("the old toast must not hang over it"), "toast cleared when a new match opens");
    // embodiment: the side's VRM (female general figure) IS the human's commander: rules position, no patrol,
    // hidden in its own first-person view, never thrown by the view-only ragdoll, lies down only when the rules kill it
    assert.ok(html.includes("const lilyCmdr = hmRoomVisible ? htCmdrBody(\"east\") : null;") && html.includes("const twinCmdr = hmRoomVisible ? htCmdrBody(\"west\") : null;"), "VRM follows the commander");
    assert.ok(html.includes("const lilyPatrolX = hmRoomVisible && !lilyCmdr ?") && html.includes("const twinPatrolX = hmRoomVisible && !twinCmdr ?"), "no patrol for a commander body");
    assert.ok(html.includes("if (htCmdr.walkEnabled && htCmdr.mySide && htCmdrBody(htCmdr.mySide)) {"), "own body hidden in first person");
    assert.ok(html.includes("const cmdrBody = htCmdrBody(who === \"lily\" ? \"east\" : \"west\");"), "no ragdoll for a commander body");
    // one hook for a dedicated commander model, null today (the side's general VRM is the body), with a fallback
    assert.ok(html.includes("const HT_COMMANDER_MODEL_URL = null;") && html.includes("function htCmdrLoadModel(side)"), "commander model hook");
    // ghosts: outlined ring + post + fixed-size "last seen R#" tag
    assert.ok(html.includes("function htCmdrGhostMarker(") && html.includes("sizeAttenuation: false") && html.includes("· last seen R${g.round}"), "readable ghosts");
  });
});

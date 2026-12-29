import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger: a human can command West, East, or both (hot seat)", async () => {
  const A = await import("../src/web/browser-arena.mjs");
  const { BPETokenizer } = await import("../src/web/bpe.mjs");
  const { KinderaBrowserEngine, makeBootstrapMiniBrain } = await import("../src/web/webgpu-bpe-engine.mjs");
  const tok = new BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf8")));
  const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");

  type Ev = { text?: string; speaker?: string };
  const makeCoord = ({ west = "twin", east = "lily", firstSide = "west", seed = 4242 }: { west?: string; east?: string; firstSide?: string; seed?: number } = {}) => {
    const lily = new KinderaBrowserEngine(tok, { initialCheckpoint: makeBootstrapMiniBrain(tok.vocabSize, 13374201) });
    const nonTwin = new KinderaBrowserEngine(tok, { initialCheckpoint: makeBootstrapMiniBrain(tok.vocabSize, 91827319) });
    const speaks: Ev[] = [];
    const coord: any = new A.BrowserGameCoordinator(lily, { nonTwinEngine: nonTwin, onSpeakEvent: (e: Ev) => speaks.push(e) });
    coord.refereeMuted = true;
    coord.iclEnabled = false;
    coord.sleepLearnEnabled = false;
    coord.htWorldOpts = { firstSide, seed };
    const gameKey = west === "twin" ? "hair_trigger" : "coop_hair_trigger";
    coord.activeMode = gameKey;
    if (west !== "twin") coord.setCoopPartner(west, false);
    coord.setEastCommander(east, false); // getState() starts the first round of `activeMode`
    if (!coord.currentMatch) coord.startArenaMatch(gameKey, false);
    assert.equal(coord.currentMatch.scenario.meta.ht.round, 1);
    return { coord, speaks, gameKey };
  };
  const world = (coord: any) => coord.currentMatch.scenario.meta.ht;
  const stripCoordFields = (w: any) => {
    const { human_sides: _h, _recapsRecorded: _r, ...rest } = w;
    return JSON.stringify(rest);
  };

  it("labels every combination correctly: no Lily on a human side, YOU only for a lone human", () => {
    for (const west of ["twin", "nontwin_llm", "human"]) {
      for (const east of ["lily", "human"]) {
        const L = A.hairTriggerSideLabels(west, east);
        const hot = west === "human" && east === "human";
        assert.equal(L.hotSeat, hot);
        assert.equal(L.west.isHuman, west === "human");
        assert.equal(L.east.isHuman, east === "human");
        const eastText = [L.east.name, L.east.tag, L.east.short, L.east.ticker, L.east.bubble, L.east.soliloquy].join(" | ");
        const westText = [L.west.name, L.west.tag, L.west.short, L.west.ticker, L.west.bubble, L.west.soliloquy].join(" | ");
        if (east === "human") {
          assert.doesNotMatch(eastText, /lily/i, eastText);
          assert.match(eastText, /human/i);
        } else {
          assert.match(L.east.bubble, /EAST/);
          assert.doesNotMatch(eastText, /\bYOU\b|human|lily/i);
        }
        if (west === "human") assert.match(westText, /human/i);
        else assert.doesNotMatch(westText, /\bYOU\b|human|lily/i, westText);
        // "YOU" only on a human side, and never in hot seat (two people share the screen)
        if (hot) assert.doesNotMatch(eastText + westText, /\bYOU\b/i);
        if (west === "human" && !hot) assert.match(L.west.tag, /YOU/);
        if (east === "human" && !hot) assert.match(L.east.tag, /YOU/);
        if (west !== "human") assert.doesNotMatch(westText, /\bYOU\b/i);
        if (east !== "human") assert.doesNotMatch(eastText, /\bYOU\b/i);
      }
    }
    // Model sides are named simply West and East
    assert.equal(A.hairTriggerSideLabels("twin", "lily").west.bubble, "⌖ WEST");
    assert.equal(A.hairTriggerSideLabels("twin", "lily").east.bubble, "⌖ EAST");
    assert.equal(A.hairTriggerSideLabels("nontwin_llm", "lily").west.bubble, "🤖 WEST · NON-TWIN");
    assert.equal(A.hairTriggerSideLabels("human", "lily").west.name, "You (Human)");
  });

  it("Twin (model) West vs human East: waits for East, applies the order through the same rules, does not credit Lily", async () => {
    const { coord, speaks } = makeCoord({ west: "twin", east: "human", firstSide: "west" });
    const eloBefore = coord._eloOf("hair_trigger");
    const statsBefore = { ...coord.stats };
    let st = await coord.stepArenaMatch("");
    // West (the model side) moved on its own; now East's order is due from the human.
    assert.equal(st.awaitingHumanSide, "east");
    assert.equal(st.board.awaiting_human_side, "east");
    assert.equal(st.board.east_commander, "human");
    assert.equal(st.board.west_commander, "twin");
    assert.equal(st.board.side_labels.east.name, "You (Human)");
    assert.ok(st.transcript.some((t: any) => t.speaker === "twin"));
    // A no-order step while East is due changes nothing.
    const turnBefore = coord.currentMatch.turn;
    st = await coord.stepArenaMatch("");
    assert.equal(coord.currentMatch.turn, turnBefore);
    assert.equal(st.awaitingHumanSide, "east");

    const order = "Build harvester at East Refinery to mine crystal ore";
    const ref = structuredClone(world(coord));
    const refOut = A.executeHairTriggerSideAction(ref, "east", order);
    st = await coord.stepArenaMatch(order, false, { side: "east" });
    // The order went through the rules exactly as executeHairTriggerSideAction resolves it (same verdict below).
    const hist = [...(coord.arenaHistoryByMode.hair_trigger || []), ...coord.currentMatch.transcript];
    const humanEntry = hist.find((t: any) => t.speaker === "human_east");
    assert.equal(humanEntry.name, "You (Human)");
    assert.equal(humanEntry.human, true);
    const verdict = hist[hist.indexOf(humanEntry) + 1];
    assert.equal(verdict.speaker, "narrator");
    assert.equal(verdict.text, refOut.verdict);
    assert.equal(world(coord).human_sides.east, true);
    // After the human's East order closed the round, the next round started and the model West moved again.
    assert.equal(st.awaitingHumanSide, "east");
    assert.ok(world(coord).round >= 2);
    // Not Lily's play: no Elo, no win/loss, no points, no Lily voice.
    assert.equal(coord._eloOf("hair_trigger"), eloBefore);
    assert.equal(coord.stats.episodes_zipped, statsBefore.episodes_zipped);
    assert.equal(coord.stats.net_points, statsBefore.net_points);
    assert.ok(!speaks.some((e) => e.speaker === "lily"), JSON.stringify(speaks));
    assert.ok(!hist.some((t: any) => t.speaker === "lily"));
  });

  it("the human East order changes the board exactly as the rules resolve it", async () => {
    const { coord } = makeCoord({ west: "nontwin_llm", east: "human", firstSide: "east", seed: 777 });
    // East moves first: East's order is due before anything happens.
    let st = coord.getState();
    assert.equal(st.awaitingHumanSide, "east");
    assert.equal(st.currentSide, "east");
    const order = "[ACTION: build_tank] Deploy heavy battle tank from East War Factory";
    const ref = structuredClone(world(coord));
    A.executeHairTriggerSideAction(ref, "east", order);
    const wObj = world(coord);
    // Pause right after the East order: stop the model West from moving by checking the world inside onGameEvent.
    let snapshotAfterEast: string | null = null;
    coord.onGameEvent = () => { if (snapshotAfterEast === null && wObj.last_east_text === order) snapshotAfterEast = stripCoordFields(wObj); };
    st = await coord.stepArenaMatch(order, false, { side: "east" });
    assert.equal(snapshotAfterEast, stripCoordFields(ref));
    // Then West (Non-Twin side) answered inside the same round and the next round waits for East again.
    assert.equal(st.awaitingHumanSide, "east");
    assert.equal(wObj.first_side, "east");
  });

  it("drops an order entered for the side that is not due, and never puts a human order on a model side", async () => {
    const { coord } = makeCoord({ west: "nontwin_llm", east: "human", firstSide: "east" });
    const before = stripCoordFields(world(coord));
    const st = await coord.stepArenaMatch("Launch retaliatory ballistic salvo at East ridge!", false, { side: "west" });
    assert.equal(stripCoordFields(world(coord)), before);
    assert.equal(st.awaitingHumanSide, "east");
    assert.ok(st.transcript.some((t: any) => /not applied/.test(String(t.text))));
  });

  it("human West vs Lily (the existing mode) still works and still counts Lily's own turns", async () => {
    for (const firstSide of ["west", "east"]) {
      const { coord, speaks } = makeCoord({ west: "human", east: "lily", firstSide });
      let st: any = coord.getState();
      if (firstSide === "east") {
        // Lily (East) moves first on a plain step, then West (human) is due.
        assert.equal(st.awaitingHumanSide, null);
        st = await coord.stepArenaMatch("");
      }
      assert.equal(st.awaitingHumanSide, "west");
      assert.equal(st.awaitingHumanPartner, true);
      assert.equal(st.board.side_labels.west.name, "You (Human)");
      assert.equal(st.board.side_labels.east.name, "East");
      st = await coord.stepArenaMatch("Build harvester at West Refinery and propose ceasefire!", false, { side: "west" });
      const hist = [...(coord.arenaHistoryByMode.coop_hair_trigger || []), ...coord.currentMatch.transcript];
      const human = hist.find((t: any) => t.speaker === "sam" && t.human);
      assert.ok(human, "human West entry");
      assert.equal(human.name, "You (Human)");
      assert.ok(hist.some((t: any) => t.speaker === "lily"), "Lily played East");
      assert.ok(speaks.some((e) => e.speaker === "lily"), "Lily's East order is voiced");
      // Lily's East turns are model play and keep counting.
      assert.ok(coord.stats.episodes_zipped >= 1);
      assert.equal(st.awaitingHumanSide, "west");
      assert.equal(world(coord).human_sides.west, true);
      assert.ok(!world(coord).human_sides.east);
    }
  });

  it("hot seat: waits for each human side in the rules' order, alternating first mover is kept, nothing is credited to Lily", async () => {
    for (const firstSide of ["west", "east"]) {
      const { coord, speaks } = makeCoord({ west: "human", east: "human", firstSide, seed: 999 });
      const second = firstSide === "west" ? "east" : "west";
      const eloBefore = coord._eloOf("coop_hair_trigger");
      let st: any = coord.getState();
      assert.equal(st.board.side_labels.hotSeat, true);
      assert.equal(st.board.side_labels.west.name, "Human (West)");
      assert.equal(st.board.side_labels.east.name, "Human (East)");
      assert.equal(st.awaitingHumanSide, firstSide);
      // An order for the second mover before the first mover has ordered is refused.
      st = await coord.stepArenaMatch("Propose mutual ceasefire treaty over Red Hotline!", false, { side: second });
      assert.equal(st.awaitingHumanSide, firstSide);
      for (let round = 1; round <= 3; round++) {
        assert.equal(world(coord).round, round, "the round is open (economy tick done) before the first mover orders");
        st = await coord.stepArenaMatch(A.selectStateAwareHairTriggerAction(world(coord), firstSide), false, { side: firstSide });
        assert.equal(world(coord).round, round);
        assert.equal(st.awaitingHumanSide, second, `round ${round}: second mover due`);
        assert.equal(st.board.first_side, firstSide);
        st = await coord.stepArenaMatch(A.selectStateAwareHairTriggerAction(world(coord), second), false, { side: second });
        assert.equal(st.awaitingHumanSide, firstSide, `round ${round + 1}: first mover due again`);
      }
      const hist = [...(coord.arenaHistoryByMode.coop_hair_trigger || []), ...coord.currentMatch.transcript];
      assert.ok(!hist.some((t: any) => t.speaker === "lily" || t.speaker === "twin"), "no model turns in hot seat");
      assert.ok(hist.some((t: any) => t.name === "Human (West)"));
      assert.ok(hist.some((t: any) => t.name === "Human (East)"));
      assert.ok(!speaks.some((e) => e.speaker === "lily" || e.speaker === "twin"), "no Lily/twin voice in hot seat");
      assert.equal(coord._eloOf("coop_hair_trigger"), eloBefore);
      assert.equal(coord.stats.episodes_zipped, 0);
      // The six orders are in the rules' order log, in the rules' move order.
      const log = world(coord).order_log.map((e: any) => e.s);
      assert.deepEqual(log, [firstSide, second, firstSide, second, firstSide, second]);
    }
  });

  it("match recaps (ICL) and Sleep & Learn skip human-played sides", async () => {
    const { coord } = makeCoord({ west: "twin", east: "human", firstSide: "west", seed: 31337 });
    coord.iclEnabled = true;
    let st: any = await coord.stepArenaMatch("");
    for (let i = 0; i < 80 && !world(coord).done; i++) {
      assert.equal(st.awaitingHumanSide, "east");
      st = await coord.stepArenaMatch(A.selectStateAwareHairTriggerAction(world(coord), "east"), false, { side: "east" });
    }
    assert.ok(world(coord).done, "game finished");
    assert.equal(st.awaitingHumanSide, null);
    assert.equal(coord._htRecaps.east.length, 0, "no recap of a human's East play handed to an agent");
    assert.equal(coord._htRecaps.west.length, 1, "the model West side gets its recap");
    // Sleep & Learn: refuses when a human gave East orders in the match.
    coord.sleepLearnEnabled = true;
    coord._htExperience = [{ prompt: "p", action: "a", dHp: 0 }];
    const out = await coord._maybeSleepAndLearn(world(coord));
    assert.equal(out, null);
    assert.ok(coord.currentMatch.transcript.some((t: any) => /Sleep & Learn skipped/.test(String(t.text))));
  });

  it("a typed order put on Lily's East (no human commander) is labelled typed and kept out of Lily's stats", async () => {
    const { coord } = makeCoord({ west: "twin", east: "lily", firstSide: "west" });
    await coord.stepArenaMatch(""); // model West moves
    const eloBefore = coord._eloOf("hair_trigger");
    const zippedBefore = coord.stats.episodes_zipped;
    const st = await coord.stepArenaMatch("Build a new tracked ore harvester at the East Refinery!");
    const typed = st.transcript.find((t: any) => t.typed);
    assert.ok(typed);
    assert.equal(typed.speaker, "human_east");
    assert.match(typed.name, /not Lily/);
    assert.equal(coord._eloOf("hair_trigger"), eloBefore);
    assert.equal(coord.stats.episodes_zipped, zippedBefore);
    assert.equal(world(coord).human_sides.east, true);
  });

  it("re-sending the same partner does not restart the open round; the board prompt does not see who commands", async () => {
    const { coord } = makeCoord({ west: "human", east: "lily", firstSide: "west" });
    await coord.stepArenaMatch("Train ground infantry troops and advance across valley", false, { side: "west" });
    const tr = coord.currentMatch.transcript.length;
    const round = world(coord).round;
    coord.setCoopPartner("human", false);
    assert.equal(coord.currentMatch.transcript.length, tr);
    assert.equal(world(coord).round, round);
    const w = world(coord);
    const p1 = A.formatHairTriggerPrompt(w, "east", "x", "harvest");
    const { human_sides: _h, ...rest } = w;
    const p2 = A.formatHairTriggerPrompt(rest, "east", "x", "harvest");
    assert.equal(p1, p2);
  });

  it("the page has an East commander select, keeps the West options and stored keys, and sends `east`", () => {
    assert.ok(html.includes('id="ht-east-select"'));
    assert.ok(html.includes('<option value="lily">'));
    for (const v of ["twin", "nontwin_llm", "human"]) assert.ok(html.includes(`<option value="${v}">`), v);
    assert.ok(html.includes('localStorage.getItem("kindera_coop_partner")'));
    assert.ok(html.includes("_rawPartnerQ"));
    assert.ok(html.includes('localStorage.getItem("kindera_east_commander")'));
    assert.ok(html.includes('_bootSearch.get("east")'));
    assert.ok(html.includes("east: activeEastCommander"));
    // No hard-coded West/East commander names left in the per-frame reticles.
    assert.ok(!html.includes("`⌖ WEST · TWIN ${"));
    assert.ok(!html.includes("`⌖ EAST · LILY ${"));
    assert.ok(!html.includes("You Play West"));
  });
});

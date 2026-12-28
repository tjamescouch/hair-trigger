import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("In-context learning after each match (opt-in, no weight updates)", async () => {
  const A = await import("../src/web/browser-arena.mjs");
  const { BPETokenizer } = await import("../src/web/bpe.mjs");
  const { KinderaBrowserEngine } = await import("../src/web/webgpu-bpe-engine.mjs");
  const tok = new BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf8")));

  const playMatch = (seed: number) => {
    const w = A.createHairTriggerWorld(seed);
    for (let r = 0; r < 40 && !w.done; r++) {
      A.advanceHairTriggerRoundEconomy(w);
      if (w.done) break;
      A.executeHairTriggerSideAction(w, "west", A.selectStateAwareHairTriggerAction(w, "west"));
      if (w.done) break;
      A.executeHairTriggerSideAction(w, "east", A.selectStateAwareHairTriggerAction(w, "east"));
    }
    return w;
  };

  it("builds the recap only from rule-resolved facts and keeps it within the token cap", () => {
    for (const seed of [12345, 23456, 34567]) {
      const w = playMatch(seed);
      assert.ok(w.done);
      for (const side of ["west", "east"]) {
        const t = A.hairTriggerMatchRecap(w, side, { tokenizer: tok });
        assert.ok(tok.encode(t).length <= A.HT_ICL.maxRecapTokens, `${t} (${tok.encode(t).length} tokens)`);
        const res = w.winner === "draw" ? "drew" : (w.winner === side ? "won" : "lost");
        assert.ok(t.startsWith(`Last match: you ${res}`), t);
        const myHp = side === "west" ? w.twin_hp : w.lily_hp;
        assert.match(t, new RegExp(`HP ${myHp} vs`));
        // every order name it mentions occurred in the order log
        for (const m of t.matchAll(/([a-z_]+)x\d+/g)) assert.ok(w.order_log.some((e: any) => e.k === m[1]), `${m[1]} not in log`);
      }
    }
  });

  it("board prompt is unchanged; with recaps the formatted context never exceeds the window and the board is never cut", () => {
    const fmt = KinderaBrowserEngine.prototype._formatMessages.bind({ isBootstrap: false, spec: { L: 512 }, tokenizer: tok });
    const w0 = playMatch(12345);
    const recaps = ["west", "east"].map((s) => A.hairTriggerMatchRecap(w0, s, { tokenizer: tok }));
    let kept = 0, n = 0, worst = 0;
    for (const seed of [700001, 700002, 700003, 700004]) {
      const w = A.createHairTriggerWorld(seed);
      for (let r = 0; r < 32 && !w.done; r++) {
        A.advanceHairTriggerRoundEconomy(w);
        A.executeHairTriggerSideAction(w, "west", A.selectStateAwareHairTriggerAction(w, "west"));
        const board = A.formatHairTriggerPrompt(w, "east", w.last_west_text, w.last_west_action);
        worst = Math.max(worst, tok.encode(board).length);
        const msgs = [...recaps.map((t) => ({ role: "user", content: t })), { role: "user", content: board }];
        const reserve = 28 + A.HT_REPLY_TOKENS + 8;
        const { promptStr } = fmt(msgs, 512, reserve);
        assert.ok(promptStr.includes(board.replace(/"/g, "'").slice(0, 60)), "board prompt kept");
        assert.ok(tok.encode(promptStr).length <= 512 - reserve, "fits the window");
        n++; if (promptStr.includes("Last match:")) kept++;
        if (!w.done) A.executeHairTriggerSideAction(w, "east", A.selectStateAwareHairTriggerAction(w, "east"));
      }
    }
    assert.ok(worst <= 400, `board prompt ${worst}`);
    // informational: how often at least one recap fits next to the board (reported, not asserted)
    console.log(`ICL recap kept on ${kept}/${n} sampled boards`);
  });

  it("coordinator injects recaps only when enabled; Settings checkbox persisted and honestly labelled", () => {
    const c: any = Object.create(A.BrowserGameCoordinator.prototype);
    c.iclEnabled = false;
    c._htRecaps = { east: ["Last match: you won in 9 rounds."], west: [] };
    assert.deepEqual(c._htMessages("east", "BOARD"), [{ role: "user", content: "BOARD" }]);
    c.iclEnabled = true;
    assert.deepEqual(c._htMessages("east", "BOARD").map((m: any) => m.content), ["Last match: you won in 9 rounds.", "BOARD"]);
    c.engine = { tokenizer: tok };
    c._htRecaps = undefined;
    c._recordMatchRecaps(playMatch(23456));
    assert.equal(c._htRecaps.east.length, 1);
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes('id="ht-icl-chk"') && html.includes('"ht_icl_after_match"'));
    assert.match(html, /No weights change - that is Sleep &amp; Learn/);
    assert.match(html, /not trained with recaps; effect unmeasured/);
    assert.ok(readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8").includes('id="ht-icl-chk"'), "files/web rebuilt");
  });
});

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Vox Dei — talk to the model instances at role user/system", async () => {
  const V = await import("../src/web/voxdei.mjs");
  const { BPETokenizer } = await import("../src/web/bpe.mjs");
  const { KinderaBrowserEngine } = await import("../src/web/webgpu-bpe-engine.mjs");
  const tok = new BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf8")));
  const mkEngine = (reply: string, bootstrap = false) => {
    const calls: any[] = [];
    return {
      calls, isBootstrap: bootstrap, spec: { L: 512 }, tokenizer: tok,
      _formatMessages: KinderaBrowserEngine.prototype._formatMessages,
      async generateReply(messages: any[]) { calls.push(messages); return reply; },
    };
  };

  it("lists only instances that exist; the twin is the same engine as Lily", () => {
    const lily = mkEngine("a"), nt = mkEngine("b", true);
    const t = V.voxDeiTargets({ engine: lily, nonTwinEngine: nt });
    assert.deepEqual(t.map((x: any) => x.id), ["lily", "twin", "nontwin"]);
    assert.equal(t[0].engine, t[1].engine);
    assert.match(t[2].note, /bootstrap/);
    assert.deepEqual(V.voxDeiTargets({ engine: lily }).map((x: any) => x.id), ["lily", "twin"]);
    assert.deepEqual(V.voxDeiTargets({}), []);
  });

  it("maps user and system onto the engine's real prose format", () => {
    const e = mkEngine("x");
    const u = V.voxDeiPromptPreview(e, V.buildVoxDeiMessages([], "where is the enemy?", "user"));
    assert.match(u.promptStr, /"where is the enemy\?" asked James\./);
    const s = V.voxDeiPromptPreview(e, V.buildVoxDeiMessages([], "Be brief.", "system"));
    assert.match(s.promptStr, /"Be brief\." said James\.\n"Okay, I understand\." said Lily\./);
    assert.throws(() => V.buildVoxDeiMessages([], "hi", "assistant"));
    assert.throws(() => V.buildVoxDeiMessages([], "   ", "user"));
  });

  it("caps an utterance and stays inside the context window", () => {
    const e = mkEngine("x");
    const long = "attack ".repeat(400);
    const m = V.buildVoxDeiMessages([], long, "user");
    assert.ok(m[m.length - 1].content.length <= V.VOXDEI_MAX_TEXT_CHARS);
    const p = V.voxDeiPromptPreview(e, m);
    assert.ok(p.tokens <= p.contextLimit - V.VOXDEI_MAX_NEW_TOKENS, `prompt ${p.tokens} tokens`);
  });

  it("sends to each selected target, returns the raw replies unchanged, keeps per-target history", async () => {
    const lily = mkEngine("zx%% qq lorem"), nt = mkEngine("partner says hi");
    const targets = V.voxDeiTargets({ engine: lily, nonTwinEngine: nt });
    const histories = new Map();
    const res = await V.voxDeiSend({ text: "status report", role: "system", targetIds: ["lily", "nontwin", "ghost"], targets, histories });
    assert.equal(res[0].reply, "zx%% qq lorem", "gibberish is shown as gibberish");
    assert.equal(res[0].role, "system");
    assert.equal(res[1].reply, "partner says hi");
    assert.match(res[2].error, /no such model/);
    assert.deepEqual(lily.calls[0], [{ role: "system", content: "status report" }]);
    await V.voxDeiSend({ text: "again", role: "user", targetIds: ["lily"], targets, histories });
    assert.deepEqual(lily.calls[1].map((m: any) => m.role), ["system", "assistant", "user"]);
    assert.equal(histories.get("twin"), undefined, "twin history is separate");
  });

  it("is wired into the runtime routes and the page (honest labels, no hidden canned replies)", () => {
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf8");
    assert.ok(host.includes('route === "/voxdei" && method === "POST"'));
    assert.ok(host.includes('route === "/voxdei/targets"'));
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes('id="ht-voxdei-panel"'));
    assert.ok(html.includes("Web Speech API"));
    assert.ok(html.includes("not trained to treat"));
    assert.ok(readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8").includes('id="ht-voxdei-panel"'), "files/web rebuilt");
  });
});

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const webUrl = (f: string) => pathToFileURL(join(repoRoot, "src", "web", f)).href;

/** A real (bootstrap) browser engine, so the coordinator sees the same object it gets in the page. */
async function bootstrapEngine(): Promise<any> {
  const { BPETokenizer } = await import(webUrl("bpe.mjs"));
  const { KinderaBrowserEngine } = await import(webUrl("webgpu-bpe-engine.mjs"));
  const spec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
  return new KinderaBrowserEngine(new BPETokenizer(spec));
}

describe("boot model: the Hair Trigger Lily 85M is the default, and placeholder play is labelled", () => {
  it("planDefaultModelBoot: no ?model= loads the 85M on Pages and on localhost; explicit choices are respected", async () => {
    const { planDefaultModelBoot: plan } = await import(webUrl("inbrowser-host.mjs"));
    assert.equal(plan({}).kind, "ht", "hosted (GitHub Pages), no params");
    assert.equal(plan({ isLocalHost: true }).kind, "local-then-ht", "localhost: cached / default.npz first, then the 85M");
    assert.equal(plan({ isXrHeadset: true }).kind, "cache-only", "headset: no 338 MB download unless asked");
    assert.equal(plan({ isXrHeadset: true, modelParam: "ht" }).kind, "ht");
    for (const p of ["tiny", "bootstrap", "mini", "0"]) assert.equal(plan({ modelParam: p }).kind, "tiny", p);
    for (const p of ["ht", "hair-trigger", "hair-trigger-lily-85m", "hf", "1"]) assert.equal(plan({ modelParam: p, isLocalHost: true }).kind, "ht", p);
    for (const p of ["84m", "85m", "gen2", "sawtooth"]) assert.equal(plan({ modelParam: p }).kind, "84m", p);
    assert.equal(plan({ modelParam: "gen1" }).kind, "gen1");
    assert.equal(plan({ modelParam: "1.6b" }).kind, "1.6b");
    assert.equal(plan({ npzParam: "https://example.org/x.npz", modelParam: "ht" }).kind, "npz");
    assert.equal(plan({}).label, "Hair Trigger Lily 85M");
  });

  it("the boot load does not wait for a start-card click (the default game boot hides that card by itself)", () => {
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf-8");
    const boot = host.slice(host.indexOf("// 5. Load the boot model"));
    assert.ok(boot.includes("coordinator.setModelLoading("), "turns are gated while the boot model loads");
    assert.ok(!/Ready: pick Gen-2 85\.2M/.test(boot), "no early return that waits for Enter");
    assert.ok(boot.includes("releaseBootGate?.()"), "the gate is released whether the load succeeds or fails");
  });

  it("Hair Trigger turns wait while a model loads, then the loaded model plays (no scripted / placeholder turn)", async () => {
    const A = await import(webUrl("browser-arena.mjs"));
    let generated = 0;
    const engine = await bootstrapEngine();
    assert.equal(engine.isBootstrap, true);
    // Stand-in for the loaded 85M (the real one is 338 MB): only its text generation is replaced.
    engine.generateThoughtAndReply = async () => { generated += 1; return { thought: "they are low on ore", reply: "[ACTION: harvest] Harvest ore." }; };
    engine.generateReply = async () => { generated += 1; return "[ACTION: harvest] Harvest ore."; };
    engine._workerHasGpu = true;
    const coord = new A.BrowserGameCoordinator(engine);
    coord.refereeMuted = true;
    coord.startArenaMatch("hair_trigger", false);
    let finishLoad: () => void = () => {};
    coord.setModelLoading(new Promise<void>((r) => { finishLoad = r; }), "Hair Trigger Lily 85M");
    assert.equal(coord._arenaSnapshot().modelLoading, "Hair Trigger Lily 85M");
    let stepped = false;
    const step = coord.stepArenaMatch().then(() => { stepped = true; });
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(stepped, false, "no turn is played while the model is loading");
    const names = () => coord.currentMatch.transcript.map((t: any) => t.name);
    assert.ok(coord.currentMatch.transcript.some((t: any) => /Loading Hair Trigger Lily 85M/.test(t.text)), "the wait is announced");
    engine.isBootstrap = false;
    finishLoad();
    await step;
    assert.ok(generated >= 1, "the loaded model generated the turn");
    assert.ok(!names().some((n: string) => /scripted reference player|placeholder/.test(n)), names().join(" | "));
    assert.equal(coord._arenaSnapshot().modelLoading, null);
  });

  it("with no model (bootstrap), East's canned-line pick is labelled as placeholder, like West's scripted player", async () => {
    const A = await import(webUrl("browser-arena.mjs"));
    const engine = await bootstrapEngine();
    const coord = new A.BrowserGameCoordinator(engine);
    coord.refereeMuted = true;
    coord.startArenaMatch("hair_trigger", false);
    for (let i = 0; i < 2; i++) await coord.stepArenaMatch();
    const tr = coord.currentMatch.transcript;
    const east = tr.filter((t: any) => t.speaker === "lily");
    const west = tr.filter((t: any) => t.speaker === "twin" || t.speaker === "sam");
    assert.ok(east.length >= 1 && west.length >= 1, JSON.stringify(tr.map((t: any) => t.name)));
    for (const e of east) {
      assert.equal(e.placeholder, true);
      assert.ok(e.name.includes(A.HT_EAST_PLACEHOLDER_TAG), e.name);
    }
    for (const w of west) {
      assert.equal(w.scripted, true);
      assert.ok(w.name.includes(A.HT_WEST_SCRIPTED_TAG), w.name);
    }
  });
});

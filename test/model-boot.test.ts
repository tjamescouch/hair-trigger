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

describe("boot model: SmolVLM 256M Instruct is the default, and placeholder play is labelled", () => {
  it("planDefaultModelBoot: no ?model= loads SmolVLM 256M on Pages and localhost; explicit choices (?model=ht, 84m, etc.) are respected", async () => {
    const { planDefaultModelBoot: plan } = await import(webUrl("inbrowser-host.mjs"));
    assert.equal(plan({}).kind, "smolvlm", "hosted (GitHub Pages), no params -> SmolVLM 256M Instruct");
    assert.equal(plan({ isLocalHost: true }).kind, "local-then-smolvlm", "localhost: cached / default.npz first, then SmolVLM 256M");
    assert.equal(plan({ isXrHeadset: true }).kind, "cache-only", "headset: no ~500 MB download unless asked");
    assert.equal(plan({ isXrHeadset: true, modelParam: "smolvlm" }).kind, "smolvlm");
    assert.equal(plan({ isXrHeadset: true, modelParam: "ht" }).kind, "ht");
    for (const p of ["tiny", "bootstrap", "mini", "0"]) assert.equal(plan({ modelParam: p }).kind, "tiny", p);
    for (const p of ["smolvlm", "smolvlm-256m", "smolvlm-256m-instruct", "vlm", "hf2sel", "hf", "1"]) {
      assert.equal(plan({ modelParam: p, isLocalHost: true }).kind, "smolvlm", p);
    }
    for (const p of ["ht", "hair-trigger", "hair-trigger-lily-85m", "lily-ht"]) {
      assert.equal(plan({ modelParam: p, isLocalHost: true }).kind, "ht", p);
    }
    for (const p of ["84m", "85m", "gen2", "sawtooth"]) assert.equal(plan({ modelParam: p }).kind, "84m", p);
    assert.equal(plan({ modelParam: "gen1" }).kind, "gen1");
    assert.equal(plan({ modelParam: "1.6b" }).kind, "1.6b");
    assert.equal(plan({ npzParam: "https://example.org/x.npz", modelParam: "ht" }).kind, "npz");
    assert.equal(plan({}).label, "SmolVLM 256M Instruct");
  });

  it("injects universal HT_COMMANDER_SYSTEM_PROMPT automatically for hf2sel/VLM engines while keeping raw board default for Lily 85M", async () => {
    const A = await import(webUrl("browser-arena.mjs"));
    const lilyEng = await bootstrapEngine();
    lilyEng.isBootstrap = false;
    const coord = new A.BrowserGameCoordinator(lilyEng);
    const lilyMsgs = coord._htMessages("east", "Board state...", lilyEng);
    assert.equal(lilyMsgs.some((m: any) => m.role === "system"), false, "Lily 85M raw-board SFT has no default system prompt");

    // Simulate an hf2sel engine (e.g. SmolVLM-256M-Instruct)
    const hfEng = { ...lilyEng, spec: { ...lilyEng.spec, isHfArch: true }, hfSpec: { arch: "smolvlm" } };
    const hfMsgs = coord._htMessages("east", "Board state...", hfEng);
    assert.equal(hfMsgs[0]?.role, "system", "HF/VLM engine automatically receives system prompt");
    assert.equal(hfMsgs[0]?.content, A.HT_COMMANDER_SYSTEM_PROMPT);
    assert.ok(Array.isArray(A.HT_SYSTEM_PROMPT_PRESETS) && A.HT_SYSTEM_PROMPT_PRESETS.length >= 3);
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

  it("a quick game starts at once while the model is still loading, and says that no model plays", async () => {
    const A = await import(webUrl("browser-arena.mjs"));
    const coord = new A.BrowserGameCoordinator(await bootstrapEngine());
    coord.refereeMuted = true;
    coord.startArenaMatch("hair_trigger", false);
    let release: () => void = () => {};
    coord.setModelLoading(new Promise<void>((r) => { release = r; }), "SmolVLM 256M Instruct");
    const step = coord.stepArenaMatch();
    coord.skipModelLoading();
    release();
    await step;
    const tr = coord.currentMatch.transcript;
    assert.ok(tr.some((t: any) => /Quick game, no AI model/.test(t.text)), JSON.stringify(tr.map((t: any) => t.text)));
    assert.ok(!tr.some((t: any) => /did not load/.test(t.text)), "a choice is not reported as a failure");
    assert.ok(tr.some((t: any) => t.scripted || t.placeholder), "a turn was played, labelled as not the model's");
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

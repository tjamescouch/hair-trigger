import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const webUrl = (f: string) => pathToFileURL(join(repoRoot, "src", "web", f)).href;

describe("LLM worker queue, GPU wait, and stall recovery", () => {
  it("serializes overlapping generate and ingestRetina on the worker dispatcher", async () => {
    const workerMod = await import(webUrl("llm-worker.mjs"));
    const events: Array<Record<string, unknown>> = [];
    const dispatch = workerMod.createLlmWorkerDispatcher((payload: Record<string, unknown>) => events.push(payload));
    await dispatch({ type: "init", reqId: 1 });

    const pGen1 = dispatch({
      type: "generateReply",
      reqId: 10,
      messages: [{ role: "user", content: "West ridge report one." }],
      opts: { maxNewTokens: 10, temperature: 0.2 },
    });
    const pGen2 = dispatch({
      type: "generateReply",
      reqId: 11,
      messages: [{ role: "user", content: "West ridge report two." }],
      opts: { maxNewTokens: 10, temperature: 0.2 },
    });
    const pEye = dispatch({
      type: "ingestRetina",
      reqId: 12,
      rgba: new Uint8Array(96 * 96 * 4),
      source: "eye_viewfinder",
    });
    await Promise.all([pGen1, pGen2, pEye]);

    const idx = (reqId: number, type: string) => events.findIndex((e) => e.reqId === reqId && e.type === type);
    const done10 = idx(10, "done");
    const stream11 = idx(11, "stream");
    const done11 = idx(11, "done");
    const done12 = idx(12, "done");
    assert.ok(done10 >= 0 && done11 >= 0 && done12 >= 0, "all three requests finish");
    assert.ok(stream11 > done10, "second generate must not stream before the first generate finishes");
    assert.ok(done12 > done10, "eye ingest must not complete in the middle of a generate");
    assert.ok(done11 > done10, "second generate finishes after the first");
  });

  it("waitForGpuOrLost rejects when the device is lost instead of hanging", async () => {
    const eng = await import(webUrl("webgpu-bpe-engine.mjs"));
    let lose: (info: { reason: string; message: string }) => void = () => {};
    const device = {
      lost: new Promise<{ reason: string; message: string }>((resolve) => { lose = resolve; }),
    };
    const hung = new Promise(() => {});
    const raced = eng.waitForGpuOrLost(device, hung, "mapAsync");
    lose({ reason: "destroyed", message: "GPU process gone" });
    await assert.rejects(raced, /WebGPU device lost: destroyed/);
  });

  it("a stalled model call surfaces an error and does not invent an order", async () => {
    const { BPETokenizer } = await import(webUrl("bpe.mjs"));
    const { KinderaBrowserEngine } = await import(webUrl("webgpu-bpe-engine.mjs"));
    const arena = await import(webUrl("browser-arena.mjs"));
    const spec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const engine = new KinderaBrowserEngine(new BPETokenizer(spec));
    engine.isBootstrap = false;
    engine.generateThoughtAndReply = async () => {
      throw new Error("LLM worker stalled: no progress for 120000 ms during generateThoughtAndReply");
    };
    engine.generateReply = engine.generateThoughtAndReply;
    const coord = new arena.BrowserGameCoordinator(engine);
    coord.setRealtimeMode(false, { emit: false });
    coord.startArenaMatch("hair_trigger", false);
    const snap = await coord.stepArenaMatch();
    const texts = (snap.transcript || []).map((t: { text?: string }) => String(t.text || "")).join("\n");
    assert.match(texts, /model call failed/);
    assert.match(texts, /No order was invented/);
    const fake = (snap.transcript || []).some((t: { text?: string; speaker?: string }) =>
      t.speaker === "lily" && /\[ACTION:/.test(String(t.text || "")),
    );
    assert.equal(fake, false, "a failed East call must not be replaced with a canned order");
  });

  it("built worker bundle still queues messages (files/web rebuilt)", () => {
    const html = readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8");
    assert.ok(html.includes("Queue every message") || html.includes("let queue = Promise.resolve()"), "worker queue landed in the served bundle");
    assert.ok(html.includes("waitForGpuOrLost") || html.includes("WebGPU device lost"), "GPU lost race landed in the served bundle");
  });
});

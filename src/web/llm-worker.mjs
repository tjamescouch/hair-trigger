/**
 * Dedicated Off-Thread LLM Inference & Checkpoint Unpack Web Worker (`src/web/llm-worker.mjs`).
 *
 * Runs `KinderaBrowserEngine` (both WebGPU `sel2metal-wgsl` / `webgpu-fp16` AND `cpu-typedarray-f32`
 * fallback, plus 132M-element `woFlatByLayer` transposes and multi-GB `GPUBuffer` weight uploads)
 * on a separate OS worker thread so the main UI / Three.js `requestAnimationFrame` render loop
 * stays locked at 60-120 FPS with zero frame stalls.
 */

import { BPETokenizer } from "./bpe.mjs";
import defaultBpeSpec from "./default-bpe.json" with { type: "json" };
import { convertHfWeightsToEngine, HfJsonTokenizer, parseSafetensorsBuffer } from "./hf2sel-loader.mjs";
import { KinderaBrowserEngine } from "./webgpu-bpe-engine.mjs";

export function createLlmWorkerDispatcher(postFn) {
  let workerEngine = null;
  // One engine, one GPUDevice, one mapped readback buffer. The browser delivers the next
  // worker message while an async handler is still awaiting mapAsync / generate. Overlapping
  // generate or ingest on that shared GPU state can lose the device; Safari then leaves
  // mapAsync pending forever and the page freezes. Queue every message.
  let queue = Promise.resolve();

  const handleWorkerMessage = async function onWorkerMessage(evOrData) {
    const msg = evOrData && typeof evOrData === "object" && "data" in evOrData ? evOrData.data : evOrData;
    if (!msg || typeof msg !== "object") return;
    const { type, reqId } = msg;

    try {
      if (type === "init") {
        if (Number.isFinite(Number(msg.sliceBudgetMs)) && Number(msg.sliceBudgetMs) > 0) {
          globalThis.__HT_SLICE_BUDGET_MS__ = Number(msg.sliceBudgetMs);
        }
        const spec = (msg.bpeSpec && Array.isArray(msg.bpeSpec.merges)) ? msg.bpeSpec : defaultBpeSpec;
        const tok = new BPETokenizer(spec);
        workerEngine = new KinderaBrowserEngine(tok, { forceCpu: Boolean(msg.forceCpu) });
        workerEngine._isInsideWorker = true;
        await workerEngine.initWebGpu();
        postFn({
          type: "done",
          reqId,
          result: {
            backendLabel: workerEngine.backendLabel,
            hasGpu: Boolean(workerEngine.gpu),
            maxBufferSize: workerEngine.gpu?.device?.limits?.maxBufferSize || 0,
          },
        });
        return;
      }

      if (!workerEngine) {
        const tok = new BPETokenizer(defaultBpeSpec);
        workerEngine = new KinderaBrowserEngine(tok);
        workerEngine._isInsideWorker = true;
        await workerEngine.initWebGpu();
      }

      if (type === "syncState") {
        if (typeof msg.cotEnabled === "boolean") workerEngine.cotEnabled = msg.cotEnabled;
        if ("temperatureOverride" in msg) workerEngine.temperatureOverride = msg.temperatureOverride;
        if (typeof msg.systemPrompt === "string") workerEngine.systemPrompt = msg.systemPrompt;
        if (typeof msg.forceCpu === "boolean" && msg.forceCpu !== workerEngine.forceCpu) {
          await workerEngine.setForceCpu(msg.forceCpu);
        }
        postFn({
          type: "done",
          reqId,
          result: { backendLabel: workerEngine.backendLabel, hasGpu: Boolean(workerEngine.gpu) },
        });
        return;
      }

      if (type === "hotSwapSafetensors") {
        const shards = Array.isArray(msg.shardBuffers) ? msg.shardBuffers : [];
        const mergedWeights = new Map();
        for (let i = 0; i < shards.length; i++) {
          const item = shards[i];
          const label = item?.label || `shard ${i + 1}`;
          postFn({ type: "progress", reqId, text: `🧬 Unpacking ${label} (${i + 1}/${shards.length})…` });
          const partMap = parseSafetensorsBuffer(item.buffer);
          for (const [k, v] of partMap.entries()) mergedWeights.set(k, v);
        }
        postFn({ type: "progress", reqId, text: "🧬 Mapping Hugging Face weights -> Selection Calculus (.sel)…" });
        const converted = convertHfWeightsToEngine(msg.cfg, mergedWeights, { maxContextLen: msg.maxContextLen || 1024 });
        mergedWeights.clear();
        const customTok = msg.hfTokenizerJson ? new HfJsonTokenizer(msg.hfTokenizerJson) : null;
        await workerEngine.hotSwapTensors(
          converted.tensors,
          converted.shapes,
          msg.checkpointName || "model.sel.npz",
          {
            isBootstrap: false,
            hfSpec: converted.hfSpec,
            customTokenizer: customTok,
            selSource: converted.selSource,
            onProgress: (text) => postFn({ type: "progress", reqId, text }),
          },
        );
        postFn({
          type: "done",
          reqId,
          result: {
            backendLabel: workerEngine.backendLabel,
            hasGpu: Boolean(workerEngine.gpu),
            paramCount: workerEngine.paramCount,
            lastMech: workerEngine.lastMech,
            family: converted.family,
            hfSpec: converted.hfSpec,
            selSource: converted.selSource,
            shapes: converted.shapes,
            spec: workerEngine.spec,
          },
        });
        return;
      }

      if (type === "hotSwapTensors") {
        const customTok = msg.hfTokenizerJson
          ? new HfJsonTokenizer(msg.hfTokenizerJson)
          : (msg.hfSpec ? null : new BPETokenizer(defaultBpeSpec));
        await workerEngine.hotSwapTensors(
          msg.tensors,
          msg.shapes,
          msg.checkpointName || "custom_lily.npz",
          {
            isBootstrap: Boolean(msg.isBootstrap),
            hfSpec: msg.hfSpec || null,
            customTokenizer: customTok,
            selSource: msg.selSource || "",
            onProgress: (text) => postFn({ type: "progress", reqId, text }),
          },
        );
        postFn({
          type: "done",
          reqId,
          result: {
            backendLabel: workerEngine.backendLabel,
            hasGpu: Boolean(workerEngine.gpu),
            paramCount: workerEngine.paramCount,
            lastMech: workerEngine.lastMech,
          },
        });
        return;
      }

      if (type === "ingestRetina") {
        const r = msg.rgba ? workerEngine.ingestRetinalRgba96(msg.rgba, msg.source || "eye_viewfinder") : null;
        postFn({ type: "done", reqId, result: r });
        return;
      }
      if (type === "setVisionMode") {
        postFn({ type: "done", reqId, result: { mode: workerEngine.setVisionMode(msg.mode) } });
        return;
      }
      if (type === "setVisionScale") {
        postFn({ type: "done", reqId, result: { scale: workerEngine.setVisionScale(msg.scale) } });
        return;
      }

      if (type === "generateReply") {
        if (typeof msg.cotEnabled === "boolean") workerEngine.cotEnabled = msg.cotEnabled;
        if ("temperatureOverride" in msg) workerEngine.temperatureOverride = msg.temperatureOverride;
        if (typeof msg.systemPrompt === "string") workerEngine.systemPrompt = msg.systemPrompt;
        const cleanOpts = { ...(msg.opts || {}) };
        delete cleanOpts.onToken;
        const reply = await workerEngine.generateReply(msg.messages || [], {
          ...cleanOpts,
          onToken: (piece, partial, step) => {
            postFn({ type: "stream", reqId, kind: "token", piece, partial, step });
          },
        });
        postFn({
          type: "done",
          reqId,
          result: {
            reply,
            lastMech: workerEngine.lastMech,
            lastGenIds: workerEngine.lastGenIds,
            lastMotorReadout: workerEngine.lastMotorReadout,
            backendLabel: workerEngine.backendLabel,
          },
        });
        return;
      }

      if (type === "generateThoughtAndReply") {
        if (typeof msg.cotEnabled === "boolean") workerEngine.cotEnabled = msg.cotEnabled;
        if ("temperatureOverride" in msg) workerEngine.temperatureOverride = msg.temperatureOverride;
        if (typeof msg.systemPrompt === "string") workerEngine.systemPrompt = msg.systemPrompt;
        const cleanOpts = { ...(msg.opts || {}) };
        delete cleanOpts.onStream;
        const out = await workerEngine.generateThoughtAndReply(msg.messages || [], {
          ...cleanOpts,
          onStream: (ev) => {
            postFn({ type: "stream", reqId, kind: "cot", ...ev });
          },
        });
        postFn({
          type: "done",
          reqId,
          result: {
            thought: out.thought,
            reply: out.reply,
            lastMech: workerEngine.lastMech,
            lastGenIds: workerEngine.lastGenIds,
            lastMotorReadout: workerEngine.lastMotorReadout,
            backendLabel: workerEngine.backendLabel,
          },
        });
        return;
      }

      if (type === "learnFromExperiences") {
        const out = await workerEngine.learnFromExperiences(msg.exps || [], {
          ...(msg.opts || {}),
          onProgress: (ev) => postFn({ type: "stream", reqId, ...ev }),
        });
        postFn({ type: "done", reqId, result: { ...out, lastMech: workerEngine.lastMech } });
        return;
      }

      if (type === "scoreCandidateOptions") {
        const result = workerEngine.scoreCandidateOptions(
          msg.promptText || "",
          msg.candidates || [],
          typeof msg.temperature === "number" ? msg.temperature : 0.35,
        );
        postFn({ type: "done", reqId, result });
        return;
      }

      postFn({ type: "error", reqId, error: `Unknown worker message type: ${type}` });
    } catch (err) {
      postFn({ type: "error", reqId, error: String(err?.message || err) });
    }
  };

  return function onWorkerMessage(evOrData) {
    const run = queue.then(() => handleWorkerMessage(evOrData));
    queue = run.then(() => {}, () => {});
    return run;
  };
}

if (typeof self !== "undefined" && typeof window === "undefined" && typeof self.postMessage === "function") {
  self.onmessage = createLlmWorkerDispatcher((payload) => self.postMessage(payload));
}

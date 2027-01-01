/**
 * Pure-Browser In-Page Host Interceptor & Checkpoint Loader Bar (`web/inbrowser-host.mjs`).
 *
 * Replaces Node (`src/body-http.ts`) + Python (`kindera_server.py` & `arena_daemon.py`) completely
 * inside the browser tab so `web/index.html` runs 100% client-side on static
 * hosting (GitHub Pages, `python3 -m http.server`, or local preview):
 *   - Intercepts local API `fetch(...)` routes (`/config`, `/game/action`, `/weights/*`, `/mech/*`,
 *     `/sleep`, `/context/*`, `/train-all`, `/system-prompt`, `/temperature`, `/tts`, etc.) while
 *     passing static asset fetches (`./models/kaldera.vrm`, `./default-bpe.json`, `./checkpoints/...`,
 *     Three.js CDN imports) straight through to native `fetch`.
 *   - Replaces `window.EventSource("/stream")` with an in-memory `BroadcastChannel`-synced stream
 *     so pages on the same origin (Hair Trigger ships only `index.html`; the weights viewer is in Kindera) share
 *     one live WebGPU brain!
 *   - Auto-restores any cached checkpoint from IndexedDB, auto-fetches `./checkpoints/default.npz`
 *     (or `?npz=<url>`) when present, AND renders a top-bar `.npz` Drag-and-Drop / Picker / Export pill!
 */

import { BPETokenizer } from "./bpe.mjs";
import defaultBpeSpec from "./default-bpe.json" with { type: "json" };
import { convertHfWeightsToEngine, HfJsonTokenizer, parseSafetensorsBuffer } from "./hf2sel-loader.mjs";
import { loadNpzTensors, loadNpzTensorsOffThread, exportNpzBytes } from "./npz.mjs";
import { idbGet, idbSet, loadCheckpointFromIdb, saveCheckpointToIdb, savePlasticityTensorsToIdb } from "./idb-store.mjs";
import { KinderaBrowserEngine, makeBootstrapMiniBrain } from "./webgpu-bpe-engine.mjs";
import { BrowserGameCoordinator, HT_COMMANDER_SYSTEM_PROMPT, HT_SYSTEM_PROMPT_PRESETS, selectStateAwareHairTriggerAction, setHairTriggerAimSolver } from "./browser-arena.mjs";
import { BrowserDiLoCoSwarmClient } from "./diloco-swarm.mjs";
import { voxDeiTargets, voxDeiSend, VOXDEI_ROLES } from "./voxdei.mjs";
import { connectBrowserSimNet } from "./sim-net-browser.mjs";

const nativeFetch = (typeof window !== "undefined" && window.fetch)
  ? window.fetch.bind(window)
  : (typeof globalThis.fetch === "function" ? globalThis.fetch.bind(globalThis) : null);

class InBrowserEventSource extends EventTarget {
  constructor(url) {
    super();
    this.url = url;
    this.readyState = 1; // OPEN
    this.onmessage = null;
    this.onerror = null;
    this.onopen = null;
    InBrowserEventSource.instances.add(this);
    queueMicrotask(() => {
      this.onopen?.(new Event("open"));
      this._emitNamed("boot", { bootId: "kindera-webgpu-v1" });
    });
  }

  _emitDefault(payload) {
    if (this.readyState === 2) return;
    const ev = new MessageEvent("message", { data: JSON.stringify(payload) });
    this.onmessage?.(ev);
    this.dispatchEvent(ev);
  }

  _emitNamed(eventName, payload) {
    if (this.readyState === 2) return;
    let data;
    try {
      data = JSON.stringify(payload);
    } catch (err) {
      data = JSON.stringify({ ok: false, error: `game event was not serializable: ${String(err?.message || err)}` });
    }
    const ev = new MessageEvent(eventName, { data });
    this.dispatchEvent(ev);
  }

  close() {
    this.readyState = 2;
    InBrowserEventSource.instances.delete(this);
  }
}
InBrowserEventSource.instances = new Set();

function broadcastSseDefault(payload) {
  for (const es of InBrowserEventSource.instances) es._emitDefault(payload);
}

function broadcastSseNamed(name, payload) {
  for (const es of InBrowserEventSource.instances) es._emitNamed(name, payload);
}

// Browser Web Speech API synthesizer for zero-server Lily / Sam / Twin / Referee voice + mouth lip-sync!
function speakInBrowser(text, speaker = "lily") {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  // a hidden page says nothing (the page template also cancels speech when hidden or closed)
  if (typeof document !== "undefined" && document.hidden) return;
  const effVol = typeof window.__HT_EFFECTIVE_VOICE_VOLUME__ === "number"
    ? Math.max(0, Math.min(1, window.__HT_EFFECTIVE_VOICE_VOLUME__))
    : (typeof window.__HT_MASTER_VOLUME__ === "number" ? Math.max(0, Math.min(1, window.__HT_MASTER_VOLUME__)) : 0.45);
  if (effVol <= 0.005) return;
  const clean = String(text || "").replace(/\\e\[[^\]]*\]/g, "").trim();
  if (!clean) return;
  try {
    const utt = new SpeechSynthesisUtterance(clean);
    utt.volume = Math.pow(effVol, 1.5);
    const voices = window.speechSynthesis.getVoices() || [];
    if (speaker === "sam") {
      utt.pitch = 0.92;
      utt.rate = 1.02;
      const mv = voices.find((v) => /reed|daniel|alex|fred|male|english/i.test(v.name) && /^en/i.test(v.lang));
      if (mv) utt.voice = mv;
    } else if (speaker === "narrator") {
      utt.pitch = 0.85;
      utt.rate = 1.05;
    } else {
      utt.pitch = speaker === "twin" ? 1.18 : 1.12;
      utt.rate = 1.0;
      const fv = voices.find((v) => /ava|samantha|victoria|karen|moira|tessa|female/i.test(v.name) && /^en/i.test(v.lang));
      if (fv) utt.voice = fv;
    }
    window.speechSynthesis.speak(utt);
  } catch { /* ignore autoplay restrictions before user click */ }
}

function jsonResponse(obj, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "Content-Type": "application/json", ...extraHeaders },
  });
}

async function parseBodyJson(init) {
  if (!init || !init.body) return {};
  if (typeof init.body === "string") {
    return init.body.trim() ? JSON.parse(init.body) : {};
  }
  return {};
}

/**
 * Procedurally inspect browser & hardware memory capacity and flag `< 8 GB` devices loudly
 * while keeping `>= 8 GB` devices calm and non-alarming.
 */
/**
 * Parse any user-supplied Hugging Face repository identifier or checkpoint URL:
 *   - `owner/repo` or `owner/repo@revision`
 *   - `owner/repo:subpath/weights.npz` or `owner/repo/weights.npz`
 *   - `https://huggingface.co/owner/repo` (or `hf.co/owner/repo`)
 *   - `https://huggingface.co/owner/repo/tree/revision(/subpath)?`
 *   - `https://huggingface.co/owner/repo/(blob|resolve|raw)/revision/path/to/file.npz`
 *   - Any direct `https://.../checkpoint.npz` URL
 */
export function parseCustomHfInput(rawInput) {
  const trimmed = String(rawInput || "").trim();
  if (!trimmed) return null;

  const encodePathSegments = (p) => String(p || "")
    .split("/")
    .filter(Boolean)
    .map((seg) => encodeURIComponent(decodeURIComponent(seg)))
    .join("/");

  if (/^https?:\/\//i.test(trimmed) || /^(?:www\.)?(?:huggingface\.co|hf\.co)\//i.test(trimmed)) {
    const withProto = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
    let u;
    try {
      u = new URL(withProto);
    } catch {
      return null;
    }
    const host = u.hostname.replace(/^www\./i, "").toLowerCase();
    if (host === "huggingface.co" || host === "hf.co") {
      const segs = u.pathname.split("/").filter(Boolean);
      if (segs[0] === "models" && segs.length >= 3) segs.shift();
      if (segs.length >= 2) {
        const owner = decodeURIComponent(segs[0]);
        const repo = decodeURIComponent(segs[1]).replace(/\.git$/i, "");
        const repoId = `${owner}/${repo}`;
        const mode = (segs[2] || "").toLowerCase();
        if ((mode === "resolve" || mode === "blob" || mode === "raw") && segs.length >= 5) {
          const revision = decodeURIComponent(segs[3]);
          const rfilename = segs.slice(4).map((s) => decodeURIComponent(s)).join("/");
          if (/\.npz$/i.test(rfilename)) {
            const url = `https://huggingface.co/${owner}/${repo}/resolve/${encodeURIComponent(revision)}/${encodePathSegments(rfilename)}`;
            return {
              kind: "direct_url",
              url,
              filename: rfilename.split("/").pop() || "hf_custom.npz",
              repoId,
              revision,
              rfilename,
            };
          }
          return { kind: "hf_repo", repoId, revision, fileHint: rfilename };
        }
        if (mode === "tree" && segs.length >= 4) {
          const revision = decodeURIComponent(segs[3]);
          const fileHint = segs.slice(4).map((s) => decodeURIComponent(s)).join("/");
          return { kind: "hf_repo", repoId, revision, fileHint };
        }
        if (segs.length >= 3 && /\.npz$/i.test(segs[segs.length - 1])) {
          const fileHint = segs.slice(2).map((s) => decodeURIComponent(s)).join("/");
          return { kind: "hf_repo", repoId, revision: "main", fileHint };
        }
        const revParam = u.searchParams.get("revision") || u.searchParams.get("branch") || "main";
        return { kind: "hf_repo", repoId, revision: revParam, fileHint: "" };
      }
    }
    const fname = decodeURIComponent(u.pathname.split("/").filter(Boolean).pop() || "hf_custom.npz");
    return { kind: "direct_url", url: u.href, filename: fname };
  }

  // Handle `owner/repo@rev`, `owner/repo:file.npz`, or `owner/repo/path/file.npz`
  let work = trimmed.replace(/^\/+|\/+$/g, "");
  let fileHint = "";
  const colonIdx = work.indexOf(":");
  if (colonIdx > 0) {
    fileHint = work.slice(colonIdx + 1).trim();
    work = work.slice(0, colonIdx).trim();
  }
  const atIdx = work.indexOf("@");
  let revision = "main";
  if (atIdx > 0) {
    revision = work.slice(atIdx + 1).trim() || "main";
    work = work.slice(0, atIdx).trim();
  }
  const parts = work.split("/").filter(Boolean);
  if (parts.length < 2) return null;
  const repoId = `${parts[0]}/${parts[1].replace(/\.git$/i, "")}`;
  if (parts.length > 2 && !fileHint) {
    fileHint = parts.slice(2).join("/");
  }
  return { kind: "hf_repo", repoId, revision, fileHint };
}

/**
 * Query Hugging Face Model & Tree APIs to discover `.npz` checkpoints (with byte sizes when available).
 */
export async function resolveHuggingFaceRepoNpzFiles(repoId, revision = "main", { fetchFn = nativeFetch, hfToken = "" } = {}) {
  if (!fetchFn) throw new Error("fetch unavailable");
  const cleanRepo = String(repoId || "").trim().replace(/^\/+|\/+$/g, "");
  const cleanRev = String(revision || "main").trim() || "main";
  const headers = hfToken ? { Authorization: `Bearer ${hfToken.trim()}` } : undefined;
  const fetchOpts = { mode: "cors", credentials: "omit", ...(headers ? { headers } : {}) };
  const encodePathSegments = (p) => String(p || "")
    .split("/")
    .filter(Boolean)
    .map((seg) => encodeURIComponent(seg))
    .join("/");

  const found = new Map();
  const repoFiles = new Map();
  const addEntry = (rfilename, sizeBytes = 0) => {
    const rf = String(rfilename || "").trim();
    if (!rf) return;
    const sz = Number(sizeBytes || 0);
    const url = `https://huggingface.co/${cleanRepo}/resolve/${encodeURIComponent(cleanRev)}/${encodePathSegments(rf)}`;
    repoFiles.set(rf, { rfilename: rf, filename: rf.split("/").pop() || rf, sizeBytes: sz, url });
    if (!/\.npz$/i.test(rf)) return;
    const prev = found.get(rf);
    if (!prev || (sz > 0 && !prev.sizeBytes)) {
      found.set(rf, {
        rfilename: rf,
        filename: rf.split("/").pop() || rf,
        sizeBytes: sz > 0 ? sz : (prev?.sizeBytes || 0),
        url,
      });
    }
  };

  let lastStatus = 0;
  const revUrl = `https://huggingface.co/api/models/${cleanRepo}/revision/${encodeURIComponent(cleanRev)}?blobs=true`;
  try {
    const r = await fetchFn(revUrl, fetchOpts);
    lastStatus = r.status;
    if (r.ok) {
      const meta = await r.json();
      for (const s of (meta?.siblings || [])) {
        addEntry(s?.rfilename, s?.size || s?.lfs?.size || 0);
      }
    }
  } catch {}

  if (found.size === 0) {
    const treeUrl = `https://huggingface.co/api/models/${cleanRepo}/tree/${encodeURIComponent(cleanRev)}?recursive=true`;
    try {
      const rTree = await fetchFn(treeUrl, fetchOpts);
      if (!lastStatus) lastStatus = rTree.status;
      if (rTree.ok) {
        const items = await rTree.json();
        if (Array.isArray(items)) {
          for (const it of items) {
            addEntry(it?.path || it?.rfilename, it?.size || it?.lfs?.size || 0);
          }
        }
      }
    } catch {}
  }

  if (found.size === 0 && cleanRev === "main") {
    try {
      const rBase = await fetchFn(`https://huggingface.co/api/models/${cleanRepo}?blobs=true`, fetchOpts);
      if (!lastStatus) lastStatus = rBase.status;
      if (rBase.ok) {
        const meta = await rBase.json();
        for (const s of (meta?.siblings || [])) {
          addEntry(s?.rfilename, s?.size || s?.lfs?.size || 0);
        }
      }
    } catch {}
  }

  const files = Array.from(found.values());
  if (files.length === 0) {
    // Check if this is a standard Hugging Face `config.json` + `*.safetensors` repo for on-the-fly `hf2sel` ingestion!
    const safetensorsList = Array.from(repoFiles.values()).filter(
      (f) => /\.safetensors$/i.test(f.rfilename) && !/consolidated/i.test(f.rfilename),
    );
    if (repoFiles.has("config.json") && safetensorsList.length > 0) {
      const totalBytes = safetensorsList.reduce((acc, f) => acc + (f.sizeBytes || 0), 0);
      return [
        {
          kind: "hf2sel_safetensors",
          rfilename: safetensorsList.length === 1 ? safetensorsList[0].rfilename : `hf2sel (${safetensorsList.length} safetensors shards)`,
          filename: `${cleanRepo.split("/").pop() || "model"}.sel.npz`,
          sizeBytes: totalBytes,
          configUrl: repoFiles.get("config.json").url,
          tokenizerUrl: repoFiles.get("tokenizer.json")?.url || "",
          indexUrl: repoFiles.get("model.safetensors.index.json")?.url || "",
          shards: safetensorsList,
        },
      ];
    }
    if (lastStatus === 401 || lastStatus === 403) {
      throw new Error(`Private or gated repo ${cleanRepo}@${cleanRev} (HTTP ${lastStatus} — add an HF read token below)`);
    }
    if (lastStatus === 404) {
      throw new Error(`Hugging Face repo or branch not found: ${cleanRepo}@${cleanRev}`);
    }
    throw new Error(`No .npz or .safetensors checkpoint found in ${cleanRepo}@${cleanRev}`);
  }
  return files;
}

export function assessBrowserMemory(env = {}) {
  const nav = env.nav || (typeof navigator !== "undefined" ? navigator : {});
  const perf = env.perf || (typeof performance !== "undefined" ? performance : {});
  const gpuMaxBuf = Number(env.gpuMaxBufferSize || 0);
  const nativeBytes = Number(
    env.nativePhysicalMemoryBytes
    ?? (typeof window !== "undefined"
      ? (window.__HT_ANDROID_APP__?.physicalMemoryBytes || window.__HT_IOS_APP__?.physicalMemoryBytes)
      : 0)
    ?? 0,
  );
  const nativeRamGb = nativeBytes > 0 ? nativeBytes / (1024 ** 3) : null;

  const deviceRamGb = nativeRamGb !== null
    ? nativeRamGb
    : (typeof nav.deviceMemory === "number" && Number.isFinite(nav.deviceMemory)
      ? nav.deviceMemory
      : null);
  const mem = perf && perf.memory ? perf.memory : null;
  const heapLimitGb = mem && typeof mem.jsHeapSizeLimit === "number"
    ? mem.jsHeapSizeLimit / (1024 ** 3)
    : null;
  const heapUsedGb = mem && typeof mem.usedJSHeapSize === "number"
    ? mem.usedJSHeapSize / (1024 ** 3)
    : null;
  const heapFreeGb = (heapLimitGb !== null && heapUsedGb !== null)
    ? Math.max(0, heapLimitGb - heapUsedGb)
    : null;
  const uaStr = String(nav.userAgent || "");
  const isXrHeadsetUa = /OculusBrowser|Quest|MetaQuest|Pacific|\bVR\b|Vive|Pico/i.test(uaStr);
  const isMobileUa = /iPhone|iPod|Android/i.test(uaStr) || isXrHeadsetUa;

  // Note: Chromium clamps `navigator.deviceMemory` at 8 for `>= 8 GB` machines, so `< 8` (0.25..4)
  // strictly identifies `< 8 GB` physical RAM; V8 also sets `jsHeapSizeLimit < 2.0 GB` on `< 8 GB` hosts.
  const under8GbByDevice = deviceRamGb !== null && deviceRamGb < 8;
  const under8GbByHeap = heapLimitGb !== null && heapLimitGb < 2.0;
  const lowFreeHeap = heapFreeGb !== null && heapFreeGb < 0.85;
  const lowGpuBuf = gpuMaxBuf > 0 && gpuMaxBuf < 256 * 1024 * 1024;
  // Safari on iPhone does not expose navigator.deviceMemory. The native shell reports
  // ProcessInfo.physicalMemory so an 8 GB iPhone 16 Pro Max is not treated as < 8 GB.
  const mobileFallbackLow = nativeRamGb === null && deviceRamGb === null && heapLimitGb === null && isMobileUa;

  const lowMemory = Boolean(under8GbByDevice || under8GbByHeap || lowFreeHeap || lowGpuBuf || mobileFallbackLow);

  const parts = [];
  if (deviceRamGb !== null) {
    if (nativeRamGb !== null) {
      parts.push(`${deviceRamGb.toFixed(1)} GB RAM (native)`);
    } else {
      parts.push(deviceRamGb >= 8 ? "≥ 8 GB RAM" : `${deviceRamGb} GB RAM (< 8 GB)`);
    }
  }
  if (heapFreeGb !== null && heapLimitGb !== null) {
    parts.push(`${heapFreeGb.toFixed(1)} / ${heapLimitGb.toFixed(1)} GB JS heap free`);
  }
  if (gpuMaxBuf > 0) {
    parts.push(`${(gpuMaxBuf / (1024 ** 3)).toFixed(2)} GB WebGPU max buffer`);
  }
  const summary = parts.length ? parts.join(" · ") : (isMobileUa ? "Mobile browser (< 8 GB likely)" : "Desktop browser (≥ 8 GB assumed)");

  return {
    lowMemory,
    thresholdGb: 8,
    deviceRamGb,
    heapLimitGb,
    heapFreeGb,
    summary,
  };
}

/**
 * Which model the page loads at boot, from the URL and host only (pure; see test/model-boot.test.ts).
 *   ?npz=<url>                      -> "npz"     (that file)
 *   ?model=tiny|bootstrap|mini|...  -> "tiny"    (stay on the bootstrap Mini-Lily, on purpose)
 *   XR headset with no ?model=      -> "cache-only": a checkpoint cached in IndexedDB or ./checkpoints/default.npz,
 *                                      else the bootstrap Mini-Lily (no ~500 MB download on a headset)
 *   ?model=gen1 / 1.6b / 84m|gen2   -> that model
 *   ?model=ht (or hair-trigger...)  -> "ht"      (Hair Trigger Lily 85M SFT)
 *   ?model=smolvlm (or vlm, ...)    -> "smolvlm" (SmolVLM-256M-Instruct via hf2sel)
 *   no ?model=, hosted (Pages)      -> "smolvlm": SmolVLM 256M Instruct, the default (instructed via HT_COMMANDER_SYSTEM_PROMPT)
 *   no ?model=, localhost / file:   -> "local-then-smolvlm": the last checkpoint cached in IndexedDB, else
 *                                      ./checkpoints/default.npz, else SmolVLM 256M Instruct
 * A low-memory device still blocks the Hugging Face download itself (see the boot code), not the plan.
 */
export function planDefaultModelBoot({ modelParam = "", npzParam = "", isLocalHost = false, isXrHeadset = false } = {}) {
  const raw = String(modelParam || "").trim();
  if (String(npzParam || "").trim()) return { kind: "npz", label: "the requested .npz" };
  if (/^(tiny|bootstrap|mini|scratch|0|false)$/i.test(raw)) return { kind: "tiny", label: "" };
  if (!raw && isXrHeadset) return { kind: "cache-only", label: "a cached checkpoint" };
  if (/^(gen1|v1|v1\.0-gen1|84m-gen1)$/i.test(raw)) return { kind: "gen1", label: "the 84.3M Gen-1 model" };
  if (/^(1\.6b|1\.61b|16b|1610m|biggest|top|kindera-biggest-lily-1\.6b)$/i.test(raw)) return { kind: "1.6b", label: "the 1.61B Biggest-Lily model" };
  if (/^(84m|85m|gen2|golden|sawtooth)$/i.test(raw)) return { kind: "84m", label: "the 85.2M Gen-2 model" };
  if (/^(ht|hair-trigger|hair-trigger-lily-85m|lily-ht|kindera-lily-84m)$/i.test(raw)) return { kind: "ht", label: "Hair Trigger Lily 85M" };
  if (/^(smolvlm|smolvlm-256m|smolvlm-256m-instruct|vlm|hf2sel|hf|1|true)$/i.test(raw)) return { kind: "smolvlm", label: "SmolVLM 256M Instruct" };
  if (raw) return { kind: "smolvlm", label: "SmolVLM 256M Instruct" };
  return isLocalHost
    ? { kind: "local-then-smolvlm", label: "SmolVLM 256M Instruct" }
    : { kind: "smolvlm", label: "SmolVLM 256M Instruct" };
}

// Share one runtime across same-origin frames (an embedding page and its iframes).
export function bootKinderaInBrowser() {
  if (window.__KINDERA_WEB_RUNTIME__) return Promise.resolve(window.__KINDERA_WEB_RUNTIME__);
  if (window.__KINDERA_BOOT_PROMISE__) return window.__KINDERA_BOOT_PROMISE__;
  const p = _bootKinderaInBrowserImpl();
  window.__KINDERA_BOOT_PROMISE__ = p;
  return p;
}

async function _bootKinderaInBrowserImpl() {
  if (window.__KINDERA_WEB_RUNTIME__) return window.__KINDERA_WEB_RUNTIME__;
  try {
    if (window.parent && window.parent !== window) {
      const parentRuntime = window.parent.__KINDERA_WEB_RUNTIME__ ||
        (window.parent.__KINDERA_BOOT_PROMISE__ ? await window.parent.__KINDERA_BOOT_PROMISE__ : null);
      if (parentRuntime) {
        window.__KINDERA_WEB_RUNTIME__ = parentRuntime;
        window.EventSource = parentRuntime.EventSource || InBrowserEventSource;
        window.fetch = parentRuntime.interceptFetch;
        return parentRuntime;
      }
    }
  } catch {
    // Cross-origin or `file://` null-origin iframe: boot local frame runtime cleanly
  }

  window.EventSource = InBrowserEventSource;

  // `?slice=off` restores one GPU submission per token (for A/B frame-gap comparisons); `?slice=<ms>` sets the budget.
  try {
    const sliceParam = new URLSearchParams(window.location.search).get("slice");
    if (sliceParam === "off") globalThis.__HT_SLICE_BUDGET_MS__ = 1e9;
    else if (sliceParam && Number(sliceParam) > 0) globalThis.__HT_SLICE_BUDGET_MS__ = Number(sliceParam);
  } catch {}

  // 1. Load bundled 4,096-vocab BPE merges (statically imported so even `file://` gets all 4,096 tokens!)
  let bpeSpec = (defaultBpeSpec && Array.isArray(defaultBpeSpec.merges))
    ? defaultBpeSpec
    : { version: 1, vocab_size: 256, merges: [] };
  if (!bpeSpec.merges.length && window.location.protocol !== "file:") {
    try {
      const rBpe = await nativeFetch(new URL("./default-bpe.json", window.location.href));
      if (rBpe.ok) bpeSpec = await rBpe.json();
    } catch { /* fallback 256-byte BPE */ }
  }
  const tokenizer = new BPETokenizer(bpeSpec);

  // 2. Initialize Selection Calculus Engine on a Dedicated Web Worker thread (fallbacks cleanly if Workers unavailable)
  const engine = new KinderaBrowserEngine(tokenizer, {
    onCheckpointConsolidated: (plastic) => savePlasticityTensorsToIdb(plastic),
  });
  const workerOk = await engine.enableOffThreadWorker({ bpeSpec });
  if (!workerOk) {
    await engine.initWebGpu();
  }
  engine.recordBootContextProbe();

  const nonTwinEngine = new KinderaBrowserEngine(tokenizer, {
    bootstrapSeed: 91827319,
    checkpointLabel: "nontwin-partner-1.9m.npz",
  });
  const westWorkerOk = await nonTwinEngine.enableOffThreadWorker({ bpeSpec }).catch(() => false);
  if (!westWorkerOk) {
    await nonTwinEngine.initWebGpu().catch(() => {});
  }
  nonTwinEngine.recordBootContextProbe();

  // 2b. Off-thread SEL argmin aim solver so missile launches never stall the WebGL2 render loop.
  try {
    const aimSrc = typeof globalThis !== "undefined" ? globalThis.__HT_AIM_WORKER_CODE__ : "";
    const aimWorker = aimSrc
      ? new Worker(URL.createObjectURL(new Blob([aimSrc], { type: "text/javascript" })), { type: "module" })
      : new Worker(new URL("./aim-worker.mjs", import.meta.url), { type: "module" });
    let aimReqSeq = 0;
    const aimPending = new Map();
    aimWorker.onmessage = (ev) => {
      const { reqId, ok, aim, error } = ev.data || {};
      const p = aimPending.get(reqId);
      if (!p) return;
      aimPending.delete(reqId);
      if (ok) p.resolve(aim);
      else p.reject(new Error(error || "aim worker error"));
    };
    aimWorker.onerror = () => {
      for (const p of aimPending.values()) p.reject(new Error("aim worker crashed"));
      aimPending.clear();
      setHairTriggerAimSolver(null);
    };
    const localAim = (args) => new Promise((resolve, reject) => {
      const reqId = ++aimReqSeq;
      const timer = setTimeout(() => {
        if (!aimPending.has(reqId)) return;
        aimPending.delete(reqId);
        reject(new Error("aim worker stalled"));
      }, 15_000);
      aimPending.set(reqId, {
        resolve: (v) => { clearTimeout(timer); resolve(v); },
        reject: (e) => { clearTimeout(timer); reject(e); },
      });
      aimWorker.postMessage({ reqId, args });
    });
    setHairTriggerAimSolver(localAim);
    // Sim-net: if a local peer answers, offload aim (and expose fluid stepping). Zero setup: a missed
    // connect leaves the local worker in place. Eval / self-play never load this host path.
    connectBrowserSimNet().then((sim) => {
      if (!sim) return;
      window.__HT_SIMNET__ = sim;
      setHairTriggerAimSolver(async (args) => {
        if (sim.ready) {
          try { return await sim.solveAim(args); } catch { sim.ready = false; }
        }
        return localAim(args);
      });
    }).catch(() => {});
  } catch {
    setHairTriggerAimSolver(null); // falls back to the in-thread solver
  }

  const voxDeiHistories = new Map();
  const coordinator = new BrowserGameCoordinator(engine, {
    nonTwinEngine,
    onBodyEvent: (b) => broadcastSseDefault(b),
    onSpeakEvent: (sp) => broadcastSseNamed("speak", sp),
    onThoughtEvent: (th) => broadcastSseNamed("thought", th),
    onGameEvent: (g) => broadcastSseNamed("game", g),
    onMechEvent: (m) => broadcastSseNamed("mech", m),
  });
  // Default browser play to Continuous Real-Time RTS ("Go Ham") unless explicitly disabled in Settings (`ht_realtime_rts_v2 === "0"`).
  if (!/weights\.html/i.test(String(window.location?.pathname || ""))) {
    let wantRealtimeDefault = true;
    try { wantRealtimeDefault = window.localStorage?.getItem("ht_realtime_rts_v2") !== "0"; } catch {}
    if (wantRealtimeDefault) {
      coordinator.setRealtimeMode(true, { emit: false });
      coordinator.setAutoPlay(true);
    }
  }

  let topProgressHideTimer = null;
  function ensureTopLoadProgressBanner() {
    if (typeof document === "undefined" || !document.body) return null;
    let ban = document.getElementById("kw-top-progress-banner");
    if (ban) return ban;
    ban = document.createElement("div");
    ban.id = "kw-top-progress-banner";
    ban.style.cssText = [
      "position:fixed", "top:52px", "left:50%", "transform:translateX(-50%)",
      "width:min(560px, calc(100vw - 24px))", "z-index:2147483000",
      "padding:12px 15px", "border-radius:12px",
      "background:rgba(7,15,24,0.96)", "border:1.5px solid rgba(45,212,191,0.68)",
      "box-shadow:0 16px 42px rgba(0,0,0,0.82), 0 0 28px rgba(20,184,166,0.28)",
      "backdrop-filter:blur(12px)", "color:#f1f5f9",
      "font:600 12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace",
      "display:none", "transition:opacity 0.22s ease",
    ].join(";");
    ban.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:7px">
        <div id="kw-tpb-title" style="font-weight:800;font-size:12.5px;color:#ecfeff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">Loading Model…</div>
        <div style="display:flex;align-items:center;gap:8px;flex-shrink:0">
          <span id="kw-tpb-pct" style="font-weight:800;font-size:13px;color:#5eead4">0%</span>
          <button id="kw-tpb-cancel" type="button" title="Cancel download" style="padding:2px 7px;border-radius:6px;border:1px solid rgba(248,113,113,0.45);background:rgba(127,29,29,0.45);color:#fecaca;font:700 10.5px ui-monospace,Menlo,monospace;cursor:pointer">✕</button>
        </div>
      </div>
      <div style="width:100%;height:12px;border-radius:999px;background:rgba(15,23,42,0.92);border:1px solid rgba(94,234,212,0.28);overflow:hidden;box-shadow:inset 0 1px 4px rgba(0,0,0,0.6)">
        <div id="kw-tpb-fill" style="width:0%;height:100%;border-radius:999px;background:linear-gradient(90deg,#14b8a6 0%,#38bdf8 55%,#fbbf24 100%);transition:width 0.12s linear;box-shadow:0 0 12px rgba(45,212,191,0.55)"></div>
      </div>
      <div id="kw-tpb-detail" style="margin-top:6px;font-size:10.8px;color:#94a3b8;display:flex;justify-content:space-between;gap:8px">
        <span id="kw-tpb-sub">Preparing WebGPU tensors…</span>
        <span id="kw-tpb-eta" style="color:#fde68a;font-weight:700"></span>
      </div>
    `;
    document.body.appendChild(ban);
    document.getElementById("kw-tpb-cancel")?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (activeHfAbort) {
        try { activeHfAbort.abort(); } catch {}
      }
      ban.style.display = "none";
    });
    return ban;
  }

  function showTopLoadProgress({ title = "Loading Model…", pct = null, sub = "", eta = "", done = false, error = false } = {}) {
    const ban = ensureTopLoadProgressBanner();
    if (!ban) return;
    if (topProgressHideTimer) {
      clearTimeout(topProgressHideTimer);
      topProgressHideTimer = null;
    }
    ban.style.display = "block";
    ban.style.opacity = "1";
    ban.style.borderColor = error ? "rgba(248,113,113,0.75)" : (done ? "rgba(52,211,153,0.82)" : "rgba(45,212,191,0.68)");
    const tEl = document.getElementById("kw-tpb-title");
    const pEl = document.getElementById("kw-tpb-pct");
    const fEl = document.getElementById("kw-tpb-fill");
    const sEl = document.getElementById("kw-tpb-sub");
    const eEl = document.getElementById("kw-tpb-eta");
    const cBtn = document.getElementById("kw-tpb-cancel");
    if (tEl) tEl.textContent = title;
    if (pEl) pEl.textContent = pct !== null ? `${Math.max(0, Math.min(100, Math.round(pct)))}%` : (done ? "✓" : "…");
    if (fEl) {
      fEl.style.width = `${pct !== null ? Math.max(2, Math.min(100, pct)) : 100}%`;
      fEl.style.background = error
        ? "linear-gradient(90deg,#ef4444,#f87171)"
        : (done ? "linear-gradient(90deg,#10b981,#34d399)" : "linear-gradient(90deg,#14b8a6 0%,#38bdf8 55%,#fbbf24 100%)");
    }
    if (sEl) sEl.textContent = sub;
    if (eEl) eEl.textContent = eta;
    if (cBtn) cBtn.style.display = (done || error) ? "none" : "inline-block";
    if (done || error) {
      topProgressHideTimer = setTimeout(() => {
        ban.style.opacity = "0";
        setTimeout(() => { ban.style.display = "none"; }, 240);
      }, error ? 4200 : 2000);
    }
  }

  const updateHudPill = (statusMsg = null) => {
    const el = document.getElementById("kw-ckpt-label");
    const bootEl = document.getElementById("kw-84m-boot-status");
    const menuSum = document.getElementById("kw-menu-summary");
    if (statusMsg) {
      if (el) {
        el.textContent = statusMsg;
        el.style.color = "#fde68a";
      }
      if (bootEl) bootEl.textContent = statusMsg;
      if (menuSum) menuSum.textContent = "File · Loading…";
      return;
    }
    if (!el && !bootEl && !menuSum) return;
    const h = engine.health();
    const fmtParams = h.parameters >= 1e9 ? `${(h.parameters / 1e9).toFixed(2)}B` : `${(h.parameters / 1e6).toFixed(2)}M`;
    if (menuSum) menuSum.textContent = `File · ${fmtParams}`;
    const gpuTag = h.backend.startsWith("sel2metal") ? "⚡sel2metal-WebGPU" : (h.backend.startsWith("webgpu") ? "⚡WebGPU" : "CPU-f32");
    if (h.is_bootstrap) {
      if (el) {
        el.textContent = `${h.persona} · ${fmtParams} · ${gpuTag}`;
        el.style.color = "#ccfbf1";
      }
    } else {
      const shortFile = String(h.checkpoint_path || "loaded.npz").split("/").pop();
      const activeText = `✓ ${shortFile} · ${fmtParams} (${h.layers}L×${h.d_model}d) · ${gpuTag}`;
      if (el) {
        el.textContent = activeText;
        el.style.color = "#6ee7b7";
      }
      if (bootEl) {
        bootEl.textContent = activeText;
        bootEl.style.color = "#6ee7b7";
      }
    }
  };

  const swarmClient = new BrowserDiLoCoSwarmClient(engine, {
    syncEveryUpdates: 4,
    onStatus: (st) => {
      const btn = document.getElementById("kw-diloco-swarm");
      if (btn) {
        if (st.connected) {
          btn.textContent = `Swarm R${st.round} (${st.peersOnline}p) — Disconnect`;
        } else {
          btn.textContent = "Connect DiLoCo Swarm…";
        }
      }
      broadcastSseNamed("mech", engine.getMechInterp());
    },
  });
  try {
    const savedSys = window.localStorage?.getItem("kindera_browser_system_prompt");
    if (savedSys !== null && savedSys !== undefined && savedSys !== "You are Lily, you like to play.") {
      coordinator.systemPrompt = savedSys;
    }
    const savedBlank = window.localStorage?.getItem("kindera_browser_sys_force_blank");
    if (savedBlank === "1" && !coordinator.systemPrompt) {
      coordinator.systemPromptForceBlank = true;
    }
  } catch {}
  engine.activeSystemPrompt = coordinator.systemPrompt;
  engine.contextHistory = [];
  engine.recordBootContextProbe(coordinator.systemPrompt);

  async function loadNpzBlobIntoRuntime(fileOrBlob, filename = "lily_checkpoint.npz", persistIdb = true, { skipMemoryConfirm = false } = {}) {
    const memCheck = assessBrowserMemory({ gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0 });
    const sizeBytes = Number(fileOrBlob?.size || fileOrBlob?.byteLength || 0);
    const isFp16Large = sizeBytes >= 900 * 1024 * 1024;
    const neededVramGb = (sizeBytes * (isFp16Large ? 1.08 : 2.1)) / (1024 ** 3);
    const gpuMaxGb = (engine.gpu?.device?.limits?.maxBufferSize || 0) / (1024 ** 3);
    if (!skipMemoryConfirm && typeof window !== "undefined" && typeof window.confirm === "function") {
      if (memCheck.lowMemory) {
        const proceed = window.confirm(
          `LOW MEMORY WARNING: ${memCheck.summary}.\n\n` +
          `Loading ${filename} (${(sizeBytes / (1024 ** 2)).toFixed(0)} MB) uses ~${neededVramGb.toFixed(2)} GB of WebGPU memory${gpuMaxGb > 0 ? ` (adapter max buffer ${gpuMaxGb.toFixed(2)} GB)` : ""}.\n\nProceed anyway?`
        );
        if (!proceed) {
          updateHudPill();
          return null;
        }
      }
    }
    updateHudPill(`⏳ Loading ${filename}…`);
    const { tensors, shapes } = await loadNpzTensorsOffThread(fileOrBlob, ({ loaded, total }) => {
      if (loaded % 4 === 0 || loaded === total) {
        updateHudPill(`⏳ Unpacking ${loaded}/${total} tensors…`);
      }
    });
    const info = await engine.hotSwapTensors(tensors, shapes, filename, {
      onProgress: (msg) => updateHudPill(msg),
      customTokenizer: tokenizer,
    });
    updateHudPill();
    coordinator.clearKvOnSwap = engine.clearKvCache("checkpoint_hot_swap");
    broadcastSseNamed("mech", engine.getMechInterp());
    broadcastSseNamed("game", coordinator.getState());
    try {
      const ctIframe = document.getElementById("ct-frame") || document.getElementById("ct-iframe");
      ctIframe?.contentWindow?.postMessage({ type: "kindera-checkpoint-swapped", checkpointName: filename, parameters: info.parameters }, "*");
      window.dispatchEvent(new CustomEvent("kindera-checkpoint-swapped", { detail: info }));
    } catch {}
    const nativeApp = (typeof window !== "undefined" && (window.__HT_ANDROID_APP__ || window.__HT_IOS_APP__)) || null;
    // Persist asynchronously in background (only auto-cache <= 180M checkpoints to avoid 1.5 GB IndexedDB IPC thrashing)
    // The native shells already keep the .npz in app storage, so a second IndexedDB copy is wasted RAM and disk.
    if (persistIdb && !nativeApp && info.parameters <= 180_000_000) {
      void saveCheckpointToIdb({ checkpointName: filename, parameters: info.parameters }, tensors, shapes).catch(() => {});
    }
    if (nativeApp && typeof engine.releaseMainThreadWeightCopies === "function") {
      engine._reloadCheckpointForWorker = async () => {
        const url = nativeApp.checkpointUrl || "./checkpoints/hair_trigger_lily_85m.npz";
        const resp = await nativeFetch(url);
        if (!resp.ok) throw new Error(`checkpoint reload failed: HTTP ${resp.status}`);
        const blob = await resp.blob();
        const unpacked = await loadNpzTensorsOffThread(blob);
        await engine.hotSwapTensors(unpacked.tensors, unpacked.shapes, filename, { customTokenizer: tokenizer });
        engine.releaseMainThreadWeightCopies();
      };
      engine.releaseMainThreadWeightCopies();
    }
    return info;
  }

  // Probe `./models/kaldera.vrm`, `../avatar/models/kaldera.vrm`, `/models/kaldera.vrm`, and fall back to GitHub Raw CORS URL
  // so her 3D VRM body ALWAYS loads (never stuck on the fallback blob) across GitHub Pages, `:5174/web/`, unbuilt checkouts, and `file://`!
  const REMOTE_VRM_FALLBACK = "https://raw.githubusercontent.com/tjamescouch/hair-trigger/main/files/avatar/models/kaldera.vrm";
  let lastVisionIngestMs = 0;
  let lastWestVisionIngestMs = 0;
  let resolvedVrmUrl = REMOTE_VRM_FALLBACK;
  if (window.location.protocol !== "file:") {
    for (const cand of ["./models/kaldera.vrm", "../avatar/models/kaldera.vrm", "../../files/avatar/models/kaldera.vrm", "/models/kaldera.vrm"]) {
      try {
        const u = new URL(cand, window.location.href);
        const r = await nativeFetch(u, { method: "HEAD" });
        if (r.ok && (r.headers.get("content-type") || "").indexOf("text/html") === -1) {
          resolvedVrmUrl = u.href;
          break;
        }
      } catch { /* try next */ }
    }
  }

  // 3. Intercept all Kindera API endpoints in-memory
  const interceptFetch = async (input, init = {}) => {
    const rawUrl = typeof input === "string" ? input : (input instanceof URL ? input.href : input.url);
    const parsed = new URL(rawUrl, window.location.href);
    const sameOrigin = parsed.origin === window.location.origin;
    if (!sameOrigin) return nativeFetch(input, init);

    // Normalize pathname relative to `web/` base so both `/config` and `/kindera/web/config` match!
    const baseDir = window.location.pathname.replace(/\/[^/]*$/, "");
    let route = parsed.pathname;
    if (baseDir && route.startsWith(baseDir)) {
      route = route.slice(baseDir.length) || "/";
    }
    const method = String(init?.method || (input instanceof Request ? input.method : "GET")).toUpperCase();

    if (route === "/music/tracks" || route === "/music/tracks.json") {
      try {
        const r = await nativeFetch(new URL("./music/tracks.json", window.location.href));
        if (r.ok) return r;
      } catch {}
      return jsonResponse({ ok: true, tracks: [] });
    }
    if (route === "/world/state" || route === "/world/step") {
      return jsonResponse({ ok: true, source: "inbrowser-eye" });
    }
    if (route === "/vision/mode") {
      if (method === "POST") {
        const body = (await parseBodyJson(init)) || {};
        engine.setVisionMode(body.mode);
      }
      return jsonResponse({ ok: true, mode: engine.visionMode || "live", frames: engine._visionFrames || 0, untrained: true });
    }
    if (route === "/vision/scale") {
      if (method === "POST") {
        const body = (await parseBodyJson(init)) || {};
        engine.setVisionScale(body.scale);
      }
      return jsonResponse({ ok: true, scale: engine.visionScale ?? 0.1, mode: engine.visionMode || "live", untrained: true });
    }
    if (route === "/vision/frame" && method === "POST") {
      try {
        const body = await parseBodyJson(init);
        const isWestEye = body && body.side === "west";
        const nowVisMs = typeof performance !== "undefined" ? performance.now() : Date.now();
        if (isWestEye) {
          if (nowVisMs - lastWestVisionIngestMs < 1500) {
            return jsonResponse({ ok: true, mode: "inbrowser-retinal-eye", side: "west", throttled: true });
          }
          lastWestVisionIngestMs = nowVisMs;
        } else {
          if (nowVisMs - lastVisionIngestMs < 1500) {
            return jsonResponse({ ok: true, mode: "inbrowser-retinal-eye", side: "east", throttled: true });
          }
          lastVisionIngestMs = nowVisMs;
        }
        const targetEng = isWestEye ? nonTwinEngine : engine;
        if (body && typeof body.image === "string" && body.image.startsWith("data:image/") && typeof Image !== "undefined") {
          void (async () => {
            const img = new Image();
            img.onload = () => {
              try {
                const cv = document.createElement("canvas");
                cv.width = 96; cv.height = 96;
                const ctx = cv.getContext("2d");
                ctx.drawImage(img, 0, 0, 96, 96);
                const px = ctx.getImageData(0, 0, 96, 96).data;
                if (typeof targetEng.ingestRetinalRgba96 === "function") {
                  targetEng.ingestRetinalRgba96(px, body.source || (isWestEye ? "west_eye_viewfinder" : "eye_viewfinder"));
                  const rightHidden = typeof document !== "undefined" && Boolean(document.body?.classList?.contains("right-collapsed"));
                  if (!isWestEye && !rightHidden) {
                    broadcastSseNamed("mech", engine.getMechInterp());
                  }
                }
              } catch {}
            };
            img.src = body.image;
          })();
        }
      } catch {}
      return jsonResponse({ ok: true, mode: "inbrowser-retinal-eye" });
    }

    if (route === "/config") {
      return jsonResponse({
        bootId: "kindera-webgpu-v1",
        browserOnly: true,
        avatarModel: resolvedVrmUrl,
        localTtsAvailable: false, // instructs index.html to use browser Web Speech + rhythmic syllable lip-sync!
        voiceName: "WebSpeech",
        refereeMuted: coordinator.refereeMuted,
        autoFlushKvOnSleep: coordinator.autoFlushKvOnSleep,
        activeGameMode: coordinator.activeMode,
        forceCpu: Boolean(engine.forceCpu),
        computeBackend: engine.backendLabel,
        westModel: {
          checkpointName: nonTwinEngine.checkpointName,
          parameters: nonTwinEngine.paramCount,
          backend: nonTwinEngine.backendLabel,
          isBootstrap: Boolean(nonTwinEngine.isBootstrap),
          isHfArch: Boolean(nonTwinEngine.spec?.isHfArch),
        },
        trainAll: coordinator.trainAll,
        game: coordinator.getState(),
        mech: engine.getMechInterp(),
      });
    }

    if (route === "/mech/state") return jsonResponse(engine.getMechInterp());
    if (route === "/mech/reset" && method === "POST") {
      let m = engine.applyRewardWeightUpdate({ resetWeights: true });
      // The live weights of a loaded checkpoint sit in the LLM worker (Sleep & Learn edits those): reset them too.
      if (engine._worker && !engine.isBootstrap && typeof engine.learnFromExperiences === "function") {
        const r = await engine.learnFromExperiences([], { reset: true }).catch(() => null);
        if (r?.lastMech) m = r.lastMech;
      }
      broadcastSseNamed("mech", m);
      return jsonResponse(m);
    }
    if (route === "/mech/impact-tracking" && method === "POST") {
      const body = await parseBodyJson(init);
      const m = engine.setImpactTracking(
        typeof body.enabled === "boolean" ? body.enabled : null,
        Boolean(body.reset_counters),
      );
      broadcastSseNamed("mech", m);
      return jsonResponse(m);
    }

    if (route === "/weights/catalog") return jsonResponse(engine.getWeightsCatalog());
    if (route === "/weights/sparse_network") {
      const name = parsed.searchParams.get("name") || "";
      const r = Number(parsed.searchParams.get("r") ?? 0);
      const c = Number(parsed.searchParams.get("c") ?? 0);
      const minSigma = Number(parsed.searchParams.get("sigma") ?? 2.0);
      return jsonResponse(engine.extractSparseSubnetwork({ name, r, c, minSigma }));
    }
    if (route === "/weights/concept_probe") {
      if (hfDownloadPromise) await hfDownloadPromise.catch(() => null);
      const body = method === "POST" ? await parseBodyJson(init) : {};
      const res = engine.probeConceptActivations({
        prompt: body.prompt ?? parsed.searchParams.get("prompt") ?? "The golden dragon guarded a glowing lantern by the sea.",
        baselinePrompt: body.baseline_prompt ?? body.baselinePrompt ?? parsed.searchParams.get("baseline") ?? "The thing was there today.",
        thresholdSigma: Number(body.threshold_sigma ?? body.thresholdSigma ?? parsed.searchParams.get("sigma") ?? 2.5),
        contrastive: (body.contrastive ?? parsed.searchParams.get("contrastive")) !== false && parsed.searchParams.get("contrastive") !== "0",
        maxPerLayer: Number(body.max_per_layer ?? body.maxPerLayer ?? 24),
        basis: String(body.basis ?? parsed.searchParams.get("basis") ?? "ffn"),
      });
      delete res._internalTrace;
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res);
    }
    if (route === "/weights/concept_steer" && method === "POST") {
      if (hfDownloadPromise) await hfDownloadPromise.catch(() => null);
      const body = await parseBodyJson(init);
      const res = engine.steerConceptCircuit({
        prompt: body.prompt || "The golden dragon guarded a glowing lantern by the sea.",
        baselinePrompt: body.baseline_prompt ?? body.baselinePrompt ?? "The thing was there today.",
        thresholdSigma: Number(body.threshold_sigma ?? body.thresholdSigma ?? 2.5),
        gain: Number(body.gain ?? 0.65),
        contrastive: body.contrastive !== false,
        maxNeuronsPerLayer: Number(body.max_neurons_per_layer ?? body.maxNeuronsPerLayer ?? 32),
        basis: String(body.basis || "ffn"),
      });
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res);
    }
    if (route === "/weights/slice") {
      try {
        const name = parsed.searchParams.get("name") || "embed0.Em";
        const head = Number(parsed.searchParams.get("head") ?? -1);
        const stride = Number(parsed.searchParams.get("stride") ?? 1);
        const mode = parsed.searchParams.get("mode") || "w";
        const plane = parsed.searchParams.get("plane") || "axial";
        const coord = Number(parsed.searchParams.get("coord") ?? -1);
        const { bytes, meta } = engine.getWeightSliceBytes({ name, head, stride, mode, plane, coord });
        return new Response(bytes.slice(), {
          status: 200,
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Tensor-Meta": JSON.stringify(meta),
          },
        });
      } catch (err) {
        return jsonResponse({ ok: false, error: String(err?.message || err) }, 400);
      }
    }
    if (route === "/weights/paint" && method === "POST") {
      const body = await parseBodyJson(init);
      const res = engine.paintWeightStrokes({
        name: body.name,
        head: Number(body.head ?? -1),
        polarity: Number(body.polarity ?? 1),
        radiusR: Number(body.radius_r ?? body.radius ?? 12),
        radiusC: Number(body.radius_c ?? body.radius ?? 12),
        delta: Number(body.delta ?? 0.005),
        falloff: body.falloff || "smooth",
        points: body.points || [],
      });
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res, res.ok ? 200 : 400);
    }
    if (route === "/weights/filter" && method === "POST") {
      const body = await parseBodyJson(init);
      const res = engine.applyWeightFilter({
        name: body.name || "",
        filter: body.filter || "contrast",
        strength: Number(body.strength ?? 0.45),
        radius: Number(body.radius ?? 2),
        scope: body.scope || "tensor",
        preserveNorm: body.preserve_norm !== false && body.preserveNorm !== false,
      });
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res, res.ok ? 200 : 400);
    }
    if (route === "/weights/revert" && method === "POST") {
      const body = await parseBodyJson(init);
      const res = engine.revertEditedWeights({ name: body.name || "", all: Boolean(body.all) });
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse(res);
    }
    if (route === "/diloco/swarm") {
      if (method === "POST") {
        const body = await parseBodyJson(init);
        if (body.disconnect) swarmClient.disconnect();
        else if (body.url) swarmClient.connect(body.url);
        else if (body.push) swarmClient.maybePushOuterDelta(true);
      }
      return jsonResponse({ ok: true, ...swarmClient.getState() });
    }

    if (route === "/diagnostics/state" && method === "GET") {
      return jsonResponse({
        ok: true,
        mode: "inbrowser-webgpu",
        timestamp: Date.now(),
        cotEnabled: Boolean(engine.cotEnabled),
        activeGameMode: coordinator.activeMode,
        model: {
          checkpointName: engine.checkpointName,
          params: engine.paramCount,
          spec: engine.spec,
          backend: engine.backendLabel,
          isBootstrap: engine.isBootstrap,
          sleepCount: engine.autoSleepCount,
        },
        diloco: null,
        publicSwarm: swarmClient.getState(),
        mech: engine.getMechInterp(),
        game: coordinator.getState(),
      });
    }

    if (route === "/motor/pose" && method === "POST") {
      const body = await parseBodyJson(init);
      const gesture = String(body.gesture || "wave_right_hand").trim();
      const cue = String(body.cue || gesture.replace(/_/g, " ")).trim();
      const tr = engine.trainMotorHead(gesture, Number(body.reward ?? 3.0), cue);
      if (gesture && gesture !== "hold_still") {
        coordinator._emitGestureBody(gesture, { joy: 0.72, curiosity: 0.55 }, "joy");
      }
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse({ ok: true, gesture, trained: tr, motor_readout: engine.lastMotorReadout });
    }

    if (route === "/voice/volume") {
      const body = method === "POST" ? await parseBodyJson(init) : {};
      if (typeof body.volume === "number" && typeof window !== "undefined") {
        window.__HT_MASTER_VOLUME__ = Math.max(0, Math.min(1, body.volume));
      }
      return jsonResponse({ ok: true, volume: typeof window !== "undefined" ? (window.__HT_MASTER_VOLUME__ ?? 0.45) : 0.45 });
    }
    if (route === "/game/state") return jsonResponse(coordinator.getState());
    // Human commander avatar / recon drone input (Hair Trigger, rules-resolved: see HT_CMDR in browser-arena.mjs).
    if (route === "/game/ht_input" && method === "POST") {
      const body = await parseBodyJson(init);
      return jsonResponse(coordinator.htCommanderInput(body.side, { walk: body.walk || null, recon: body.recon || null }));
    }
    if (route === "/game/action" && method === "POST") {
      const body = await parseBodyJson(init);
      const { action, hint, mode, episodes, durationSec, reward, includeCode, partner, east, side, realtime, cooldownMs, economyTickMs, activeHumanSide } = body;
      if (partner === "human" || partner === "nontwin_llm") {
        coordinator.setCoopPartner(partner, false);
      }
      if (east === "human" || east === "lily") coordinator.setEastCommander(east, false);
      if (typeof realtime === "boolean" && action !== "set_realtime") {
        coordinator.setRealtimeMode(realtime, { cooldownMs, economyTickMs, activeHumanSide, emit: false });
      }
      if (mode && mode !== coordinator.activeMode) {
        coordinator.setAutoPlay(false);
        coordinator.activeMode = mode;
      }
      const m = coordinator.activeMode;
      let st;
      if (m === "chat") {
        if ((action === "send" || (action === "step" && hint)) && hfDownloadPromise) {
          try { await hfDownloadPromise; } catch {}
        }
        if (action === "send" || (action === "step" && hint)) st = await coordinator.sendChat(hint);
        else if (action === "reset" || action === "clear") st = coordinator.clearChat();
        else if (action === "feedback") st = coordinator.applyChatFeedback(reward);
        else { st = coordinator.getChatState(); broadcastSseNamed("game", st); }
      } else if (m === "zork") {
        if (action === "reset" || action === "start") { coordinator.zorkState = coordinator._freshZorkState(); st = coordinator.zorkState; broadcastSseNamed("game", st); }
        else if (action === "step") st = await coordinator.stepZork(hint);
        else if (action === "turbo") st = await coordinator.turboZipZork(episodes);
        else if (action === "auto") st = coordinator.setAutoPlay(true);
        else if (action === "pause") st = coordinator.setAutoPlay(false);
        else { st = coordinator.zorkState; broadcastSseNamed("game", st); }
      } else if (m.startsWith("corpus_")) {
        if (action === "step") st = await coordinator.stepCorpusPassage(m);
        else if (action === "turbo" || action === "train_time") st = await coordinator.trainCorpusForDuration(durationSec ?? episodes ?? 5, m);
        else if (action === "pause" || action === "stop") { coordinator.corpusState.training = false; st = coordinator.corpusState; }
        else if (action === "toggle_code") { engine.includeCode = typeof includeCode === "boolean" ? includeCode : !engine.includeCode; coordinator.corpusState.includeCode = engine.includeCode; st = coordinator.corpusState; }
        else { coordinator.corpusState = coordinator._freshCorpusState(m); st = coordinator.corpusState; broadcastSseNamed("game", st); }
      } else {
        if (action === "set_partner") st = coordinator.setCoopPartner(partner || "nontwin_llm", true);
        else if (action === "set_east") st = coordinator.setEastCommander(east || "lily", true);
        else if (action === "set_realtime") st = coordinator.setRealtimeMode(Boolean(realtime), { cooldownMs, economyTickMs, activeHumanSide, emit: true });
        else if (action === "start" || action === "reset") st = coordinator.startArenaMatch(m, true);
        else if (action === "switch") st = coordinator.startArenaMatch(m, false);
        else if (action === "step") st = await coordinator.stepArenaMatch(hint || "", false, { side: side === "west" || side === "east" ? side : null });
        else if (action === "ref_step" && coordinator.arenaWorld) {
          const refSide = side === "west" ? "west" : "east";
          const refOrder = selectStateAwareHairTriggerAction(coordinator.arenaWorld, refSide);
          st = await coordinator.stepArenaMatch(refOrder, false, { side: refSide });
        }
        else if (action === "turbo") st = await coordinator.turboZipArena(episodes ?? 100, m);
        else if (action === "auto") st = coordinator.setAutoPlay(true);
        else if (action === "pause") st = coordinator.setAutoPlay(false);
        else st = coordinator.getState();
      }
      return jsonResponse(st);
    }

    if (route === "/train-all") {
      if (method === "GET") return jsonResponse({ ok: true, ...coordinator.trainAll });
      const body = await parseBodyJson(init);
      if (body.action === "stop" || (body.action !== "start" && coordinator.trainAll.running)) {
        coordinator.trainAll.stopRequested = true;
        return jsonResponse({ ok: true, ...coordinator.trainAll, running: false });
      }
      void coordinator.runTrainAll(Number(body.episodesPerGame || 40), Number(body.corpusSec ?? 3));
      return jsonResponse({ ok: true, ...coordinator.trainAll, running: true });
    }

    if (route === "/sleep/settings") {
      if (method === "POST") {
        const body = await parseBodyJson(init);
        coordinator.autoFlushKvOnSleep = Boolean(body.autoFlushKvOnSleep);
      }
      return jsonResponse({ ok: true, autoFlushKvOnSleep: coordinator.autoFlushKvOnSleep });
    }

    if (route === "/sleep") {
      if (method === "GET") return jsonResponse({ ok: true, sleeping: engine.sleeping, autoFlushKvOnSleep: coordinator.autoFlushKvOnSleep });
      const body = await parseBodyJson(init);
      const wantSleep = typeof body.sleep === "boolean" ? body.sleep : !engine.sleeping;
      const wantFlush = typeof body.flushKv === "boolean" ? body.flushKv : coordinator.autoFlushKvOnSleep;
      broadcastSseDefault({
        v: 1,
        t: new Date().toISOString(),
        idle: wantSleep,
        sleeping: wantSleep,
        dominant: wantSleep ? "calm" : "curiosity",
        gaze: wantSleep ? "inward" : "you",
        affect: wantSleep ? { calm: 0.96 } : { curiosity: 0.62, calm: 0.48 },
        head: wantSleep ? { tilt: "bowed", degrees: 11 } : { tilt: "level", degrees: 3 },
        breath: { periodMs: wantSleep ? 6000 : 3600 },
      });
      const consolidation = await engine.forceSleepConsolidate({
        sleep: wantSleep,
        evictedText: wantSleep ? coordinator.exportWorkingContext() : "",
        reason: "browser_force_sleep",
        flushKv: wantSleep && wantFlush,
      });
      if (wantSleep && wantFlush) coordinator.flushWorkingContextPreserveHistory("auto_sleep");
      if (wantSleep) {
        setTimeout(() => {
          engine.sleeping = false;
          broadcastSseDefault({
            v: 1,
            t: new Date().toISOString(),
            idle: false,
            sleeping: false,
            dominant: "calm",
            gaze: "you",
            affect: { calm: 0.72, curiosity: 0.45 },
            head: { tilt: "level", degrees: 3 },
            breath: { periodMs: 3700 },
          });
        }, 6000);
      }
      broadcastSseNamed("mech", engine.getMechInterp());
      return jsonResponse({ ok: true, sleeping: wantSleep, contextFlushed: wantSleep && wantFlush, consolidation });
    }

    if (route === "/context/flush" && method === "POST") {
      coordinator.flushWorkingContextPreserveHistory("manual_flush_kv");
      const out = engine.clearKvCache("manual_flush_kv");
      return jsonResponse({ ok: true, contextFlushed: true, backendFlush: out });
    }

    if (route === "/context/state") {
      return jsonResponse({
        ok: true,
        browserOnly: true,
        activeGameMode: coordinator.activeMode,
        session: coordinator.getState(),
        chatState: coordinator.getChatState(),
        modelContext: engine.getContextInspector(),
      });
    }

    if (route === "/system-prompt") {
      if (method === "POST") {
        const body = await parseBodyJson(init);
        if (body.reset) {
          coordinator.systemPrompt = "";
          coordinator.systemPromptForceBlank = Boolean(body.forceBlank);
        } else {
          coordinator.systemPrompt = String(body.systemPrompt ?? "").replace(/\s+/g, " ").trim().slice(0, 800);
          coordinator.systemPromptForceBlank = !coordinator.systemPrompt && Boolean(body.forceBlank);
        }
        const autoHfSys = (!coordinator.systemPrompt && !coordinator.systemPromptForceBlank && engine.spec?.isHfArch)
          ? HT_COMMANDER_SYSTEM_PROMPT
          : "";
        engine.activeSystemPrompt = coordinator.systemPrompt || autoHfSys;
        const westAutoHfSys = (!coordinator.systemPrompt && !coordinator.systemPromptForceBlank && nonTwinEngine.spec?.isHfArch)
          ? HT_COMMANDER_SYSTEM_PROMPT
          : "";
        nonTwinEngine.activeSystemPrompt = coordinator.systemPrompt || westAutoHfSys;
        if (engine.contextHistory.length <= 1 && (!engine.contextHistory[0] || engine.contextHistory[0].kind === "boot_probe")) {
          engine.contextHistory = [];
          engine.recordBootContextProbe(engine.activeSystemPrompt);
        }
        try {
          window.localStorage?.setItem("kindera_browser_system_prompt", coordinator.systemPrompt);
          window.localStorage?.setItem("kindera_browser_sys_force_blank", coordinator.systemPromptForceBlank ? "1" : "0");
        } catch {}
        broadcastSseNamed("game", coordinator.getState());
      }
      const autoHfDefault = engine.spec?.isHfArch ? HT_COMMANDER_SYSTEM_PROMPT : "";
      const effectiveSystemPrompt = coordinator.systemPrompt
        ? coordinator.systemPrompt
        : (!coordinator.systemPromptForceBlank ? autoHfDefault : "");
      return jsonResponse({
        ok: true,
        systemPrompt: coordinator.systemPrompt,
        effectiveSystemPrompt,
        defaultSystemPrompt: autoHfDefault,
        isHfArch: Boolean(engine.spec?.isHfArch),
        presets: HT_SYSTEM_PROMPT_PRESETS,
      });
    }

    if (route === "/temperature" && method === "POST") {
      const body = await parseBodyJson(init);
      if ("temperature" in body) {
        const nextT = body.temperature === null ? null : Math.max(0.0, Math.min(1.5, Number(body.temperature)));
        engine.temperatureOverride = nextT;
        nonTwinEngine.temperatureOverride = nextT;
      }
      if ("include_code" in body) engine.includeCode = Boolean(body.include_code);
      if ("cot_enabled" in body) {
        engine.cotEnabled = Boolean(body.cot_enabled);
        nonTwinEngine.cotEnabled = Boolean(body.cot_enabled);
      }
      if ("force_cpu" in body) {
        const wantCpu = Boolean(body.force_cpu);
        await Promise.all([
          engine.setForceCpu(wantCpu),
          nonTwinEngine.setForceCpu(wantCpu).catch(() => {}),
        ]);
        broadcastSseNamed("mech", engine.getMechInterp());
      }
      return jsonResponse({
        ok: true,
        temperature: engine.temperatureOverride ?? 0.42,
        include_code: engine.includeCode,
        cot_enabled: engine.cotEnabled,
        force_cpu: Boolean(engine.forceCpu),
        compute_backend: engine.backendLabel,
        west_compute_backend: nonTwinEngine.backendLabel,
      });
    }

    if (route === "/model/west") {
      if (method === "POST") {
        const body = await parseBodyJson(init);
        if (body.customRepo) {
          await loadWestModelByKey("custom", { customRepo: String(body.customRepo).trim(), hfToken: String(body.hfToken || "") });
        } else if (body.key) {
          await loadWestModelByKey(String(body.key).trim());
        }
      }
      return jsonResponse({
        ok: true,
        checkpointName: nonTwinEngine.checkpointName,
        parameters: nonTwinEngine.paramCount,
        backend: nonTwinEngine.backendLabel,
        isBootstrap: Boolean(nonTwinEngine.isBootstrap),
        isHfArch: Boolean(nonTwinEngine.spec?.isHfArch),
      });
    }

    // Vox Dei (src/web/voxdei.mjs): user speech/text -> selected model instances at role "user" or "system".
    // Replies are the engines' real samples; nothing is substituted.
    if (route === "/voxdei/targets") {
      return jsonResponse({ ok: true, roles: VOXDEI_ROLES, targets: voxDeiTargets({ engine, nonTwinEngine }).map(({ id, label, note }) => ({ id, label, note })) });
    }
    if (route === "/voxdei" && method === "POST") {
      const body = (await parseBodyJson(init)) || {};
      const results = await voxDeiSend({
        text: body.text, role: body.role === "system" ? "system" : "user",
        targetIds: Array.isArray(body.targets) ? body.targets.map(String) : [],
        targets: voxDeiTargets({ engine, nonTwinEngine }), histories: voxDeiHistories,
      });
      if (body.speak !== false) for (const r of results) if (r.reply) broadcastSseNamed("speak", { text: r.reply, speaker: r.speaker || "lily" });
      return jsonResponse({ ok: true, results });
    }
    if (route === "/voice/claimed") return jsonResponse({ ok: true, claimed: true });
    if (route === "/voice/referee" && method === "POST") {
      const body = await parseBodyJson(init);
      coordinator.refereeMuted = Boolean(body.muted);
      return jsonResponse({ ok: true, refereeMuted: coordinator.refereeMuted });
    }
    if (route === "/tts") {
      // Return 503 so `index.html` routes speech cleanly through Kokoro / Web Speech + `sharedVoiceMasterGain` + 3D VRM lip-sync!
      return new Response("browser speechSynthesis active", { status: 503 });
    }
    if (route === "/vision/frame") return jsonResponse({ ok: true, id: "browser-eye-frame" });

    return nativeFetch(input, init);
  };

  window.fetch = interceptFetch;

  const origApplyReward = engine.applyRewardWeightUpdate.bind(engine);
  engine.applyRewardWeightUpdate = (opts) => {
    const out = origApplyReward(opts);
    swarmClient.maybePushOuterDelta(false);
    return out;
  };

  const runtime = { engine, nonTwinEngine, coordinator, tokenizer, swarmClient, interceptFetch, EventSource: InBrowserEventSource, loadNpzBlobIntoRuntime };
  window.__KINDERA_WEB_RUNTIME__ = runtime;

  const isScannerIframe = window.parent !== window || /weights\.html/i.test(window.location.pathname);

  const HF_SMOLVLM_REPO = "HuggingFaceTB/SmolVLM-256M-Instruct";
  const HF_SMOLVLM_BASE = `https://huggingface.co/${HF_SMOLVLM_REPO}/resolve/main`;
  const HF_SMOLVLM_ENTRY = {
    kind: "hf2sel_safetensors",
    rfilename: "model.safetensors",
    filename: "SmolVLM-256M-Instruct.sel.npz",
    sizeBytes: 513_162_208,
    configUrl: `${HF_SMOLVLM_BASE}/config.json`,
    tokenizerUrl: `${HF_SMOLVLM_BASE}/tokenizer.json`,
    indexUrl: "",
    shards: [
      {
        rfilename: "model.safetensors",
        filename: "model.safetensors",
        sizeBytes: 513_162_208,
        url: `${HF_SMOLVLM_BASE}/model.safetensors`,
      },
    ],
  };
  const HF_GOLDEN_84M_URL = "https://huggingface.co/tjamescouch/kindera-lily-84m/resolve/main/golden_lily_84m_v1.npz";
  const HF_GOLDEN_84M_BYTES = 340971760;
  const HF_GEN1_84M_URL = "https://huggingface.co/tjamescouch/kindera-lily-84m/resolve/v1.0-gen1/golden_lily_84m_v1.npz";
  const HF_GEN1_84M_BYTES = 337178138;
  // The Hair Trigger fine-tune (plays the game: board -> reason + [ACTION: ...] order), pinned to v4 sft_85m_a.
  const HF_HT_REV = "b54091a6f4725bee4a8a9fb111c88f5ba36a9f14";
  const HF_HT_URL = `https://huggingface.co/tjamescouch/hair-trigger-lily-85m/resolve/${HF_HT_REV}/hair_trigger_lily_85m.npz`;
  const HF_HT_BYTES = 338357786;
  const HF_BIGGEST_16B_URL = "https://huggingface.co/tjamescouch/kindera-biggest-lily-1.6b/resolve/main/biggest_lily_1.61b_fp16.npz";
  const HF_BIGGEST_16B_BYTES = 3224818816;
  const searchParams = new URLSearchParams(window.location.search);
  const rawModelParam = (searchParams.get("model") || searchParams.get("hf") || "").trim();
  const isXrHeadsetBrowser = /OculusBrowser|Quest|MetaQuest|Pacific|\bVR\b|Vive|Pico/i.test(String(navigator?.userAgent || ""));
  const isLocalHost = /^(localhost|127\.0\.0\.1)$/i.test(window.location.hostname || "") || window.location.protocol === "file:";
  const bootPlan = planDefaultModelBoot({
    modelParam: rawModelParam,
    npzParam: searchParams.get("npz") || "",
    isLocalHost,
    isXrHeadset: isXrHeadsetBrowser,
  });
  const wantGen1DeepLink = bootPlan.kind === "gen1";
  const want16bDeepLink = bootPlan.kind === "1.6b";
  const wantSmolVlmDeepLink = bootPlan.kind === "smolvlm" || bootPlan.kind === "local-then-smolvlm";
  const explicitHtParam = bootPlan.kind === "ht";
  // Auto-streamed default tier (SmolVLM 256M Instruct, or explicit ?model=ht / ?model=84m).
  const want84mDeepLink = wantSmolVlmDeepLink || bootPlan.kind === "ht" || bootPlan.kind === "84m" || bootPlan.kind === "local-then-ht";
  const explicitGen2Param = bootPlan.kind === "84m";
  let activeHfTierKey = want16bDeepLink
    ? "1.6b"
    : (wantGen1DeepLink
        ? "gen1"
        : (wantSmolVlmDeepLink ? "smolvlm" : (explicitHtParam ? "ht" : (explicitGen2Param ? "84m" : "tiny"))));
  const dynamicHfModels = new Map();

  function syncLiveHfSelectUi(key = activeHfTierKey) {
    activeHfTierKey = key;
    const liveSel = document.getElementById("kw-live-hf-select");
    if (liveSel && Array.from(liveSel.options).some((o) => o.value === key)) liveSel.value = key;
    const cardSel = document.getElementById("kw-model-tier-select");
    if (cardSel && Array.from(cardSel.options).some((o) => o.value === key)) cardSel.value = key;
  }
  let hfDownloading = false;
  let hfDownloadPromise = null;

  function syncMenuTriggerBadge(customShort = null) {
    const trigLbl = document.getElementById("kw-menu-summary");
    if (!trigLbl) return;
    if (customShort) {
      trigLbl.textContent = customShort;
      const st = document.getElementById("kw-ckpt-label");
      if (st) { st.textContent = String(customShort).replace(/^File · /, "Loading · "); st.style.color = "#fde68a"; }
      return;
    }
    const h = engine.health();
    const fmt = h.parameters >= 1e9 ? `${(h.parameters / 1e9).toFixed(2)}B` : `${(h.parameters / 1e6).toFixed(2)}M`;
    trigLbl.textContent = `File · ${fmt}`;
  }

  let activeHfAbort = null;
  let hfLoadSeq = 0; // a quick game (playWithoutModel) raises this: a load begun before it gives up instead of swapping weights
  const HF_NPZ_CACHE_NAME = "kindera-hf-npz-cache-v1";
  const HF_NPZ_CACHE_TTL_MS = 30 * 24 * 60 * 60 * 1000;
  const HF_SHARD_BYTES = 24 * 1024 * 1024;

  function hfManifestKey(url) { return `hf_manifest_v2::${url}`; }
  function hfShardCacheUrl(url, idx) { return `${url}${url.includes("?") ? "&" : "?"}__kindera_shard_v2=${idx}`; }
  function hfShardIdbKey(url, idx) { return `hf_blob_shard_v2::${url}::${idx}`; }

  async function readHfShard(cache, url, idx) {
    if (cache) {
      try {
        const hit = await cache.match(hfShardCacheUrl(url, idx));
        if (hit) {
          const b = await hit.blob();
          if (b && b.size > 0) return b;
        }
      } catch {}
    }
    try {
      const idbBlob = await idbGet("checkpoints", hfShardIdbKey(url, idx));
      if (idbBlob && idbBlob.size > 0) return idbBlob instanceof Blob ? idbBlob : new Blob([idbBlob]);
    } catch {}
    return null;
  }

  async function writeHfShard(cache, url, idx, shardBlob) {
    let wroteCache = false;
    if (cache) {
      try {
        await cache.put(
          hfShardCacheUrl(url, idx),
          new Response(shardBlob, {
            status: 200,
            headers: { "Content-Type": "application/octet-stream", "Content-Length": String(shardBlob.size) },
          }),
        );
        wroteCache = true;
      } catch {}
    }
    if (!wroteCache) {
      try { await idbSet("checkpoints", hfShardIdbKey(url, idx), shardBlob); } catch {}
    }
  }

  async function readHfManifest(url) {
    try {
      const m = await idbGet("metadata", hfManifestKey(url));
      if (m && typeof m === "object") return m;
    } catch {}
    return null;
  }

  async function writeHfManifest(url, meta) {
    try { await idbSet("metadata", hfManifestKey(url), meta); } catch {}
  }

  async function readCachedHfBlob(url, minExpectedBytes = 1024 * 1024) {
    const cache = (typeof caches !== "undefined" && typeof caches.open === "function")
      ? await caches.open(HF_NPZ_CACHE_NAME).catch(() => null)
      : null;
    try {
      const man = await readHfManifest(url);
      if (man && man.complete && Number(man.shardCount) > 0) {
        if (man.cachedAt > 0 && Date.now() - man.cachedAt <= HF_NPZ_CACHE_TTL_MS) {
          const shards = [];
          let total = 0;
          let ok = true;
          for (let i = 0; i < man.shardCount; i++) {
            const sb = await readHfShard(cache, url, i);
            if (!sb) { ok = false; break; }
            shards.push(sb);
            total += sb.size;
          }
          const expectedMin = Number(man.totalBytes) > 0 ? Number(man.totalBytes) * 0.98 : Math.max(1024, minExpectedBytes * 0.85);
          if (ok && total >= expectedMin) {
            return new Blob(shards, { type: "application/octet-stream" });
          }
        }
      }
      if (cache) {
        const hit = await cache.match(url);
        if (hit) {
          const cachedAt = Number(hit.headers.get("x-kindera-cached-at") || 0);
          if (!(cachedAt > 0 && Date.now() - cachedAt > HF_NPZ_CACHE_TTL_MS)) {
            const blob = await hit.blob();
            if (blob && blob.size >= minExpectedBytes * 0.85) return blob;
          }
          await cache.delete(url).catch(() => {});
        }
      }
    } catch {}
    return null;
  }

  async function writeCachedHfBlob(url, blob) {
    if (!blob || !blob.size) return;
    try { navigator.storage?.persist?.().catch(() => {}); } catch {}
    const cache = (typeof caches !== "undefined" && typeof caches.open === "function")
      ? await caches.open(HF_NPZ_CACHE_NAME).catch(() => null)
      : null;
    const shardCount = Math.ceil(blob.size / HF_SHARD_BYTES);
    for (let i = 0; i < shardCount; i++) {
      const slice = blob.slice(i * HF_SHARD_BYTES, Math.min(blob.size, (i + 1) * HF_SHARD_BYTES));
      await writeHfShard(cache, url, i, slice);
    }
    await writeHfManifest(url, { url, totalBytes: blob.size, shardCount, savedShards: shardCount, complete: true, cachedAt: Date.now() });
  }

  async function streamBlobChunked(url, fallbackBytes, onPct, { label = "Checkpoint", forceRedownload = false, hfToken = "" } = {}) {
    const seq = hfLoadSeq;
    const stopIfSuperseded = () => { if (seq !== hfLoadSeq) throw new Error("stopped: a quick game was chosen"); };
    if (!forceRedownload) {
      const minCacheCheck = fallbackBytes > 0 ? Math.min(fallbackBytes, 50_000_000) : 1024;
      const cachedBlob = await readCachedHfBlob(url, minCacheCheck);
      if (cachedBlob) {
        const sizeLabel = cachedBlob.size >= 1e9
          ? `${(cachedBlob.size / (1024 ** 3)).toFixed(2)} GB`
          : `${(cachedBlob.size / (1024 ** 2)).toFixed(0)} MB`;
        showTopLoadProgress({
          title: `⚡ Restoring ${label} from Local Disk Cache`,
          pct: 90,
          sub: `Cached locally (${sizeLabel} · 0 MB network download)`,
          eta: "Cached ✓",
        });
        onPct?.(100, cachedBlob.size, cachedBlob.size, { cached: true });
        return cachedBlob;
      }
    }
    if (activeHfAbort) {
      try { activeHfAbort.abort(); } catch {}
    }
    try { navigator.storage?.persist?.().catch(() => {}); } catch {}
    const cache = (typeof caches !== "undefined" && typeof caches.open === "function")
      ? await caches.open(HF_NPZ_CACHE_NAME).catch(() => null)
      : null;

    const subBlobs = [];
    let resumeBytes = 0;
    let nextShardIdx = 0;
    if (!forceRedownload) {
      const partialMan = await readHfManifest(url);
      if (partialMan && !partialMan.complete && Number(partialMan.savedShards) > 0) {
        for (let i = 0; i < partialMan.savedShards; i++) {
          const sb = await readHfShard(cache, url, i);
          if (!sb) break;
          subBlobs.push(sb);
          resumeBytes += sb.size;
          nextShardIdx = i + 1;
        }
      }
    }

    stopIfSuperseded(); // chosen while the cache was being read, before there was a request to abort
    const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    activeHfAbort = ctrl;
    showTopLoadProgress({
      title: resumeBytes > 0 ? `🤗 Resuming ${label} from ${(resumeBytes / (1024 * 1024)).toFixed(0)} MB…` : `🤗 Connecting to Hugging Face (${label})…`,
      pct: 1,
      sub: "Opening CDN stream…",
    });
    const tStart = performance.now();
    const reqHeaders = {};
    if (resumeBytes > 0) reqHeaders.Range = `bytes=${resumeBytes}-`;
    if (hfToken && /^https:\/\/(?:[^/]+\.)?(?:huggingface\.co|hf\.co)\//i.test(url)) {
      reqHeaders.Authorization = `Bearer ${hfToken.trim()}`;
    }
    const fetchHeaders = Object.keys(reqHeaders).length > 0 ? reqHeaders : undefined;
    const resp = await nativeFetch(url, { mode: "cors", credentials: "omit", headers: fetchHeaders, signal: ctrl?.signal });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching Hugging Face checkpoint`);
    if (resumeBytes > 0 && resp.status !== 206) {
      subBlobs.length = 0;
      resumeBytes = 0;
      nextShardIdx = 0;
    }
    const contentLen = Number(resp.headers.get("content-length") || 0);
    const totalBytes = contentLen > 0 ? (resumeBytes + contentLen) : fallbackBytes;
    if (!resp.body || typeof resp.body.getReader !== "function") {
      const fullBlob = await resp.blob();
      await writeCachedHfBlob(url, fullBlob);
      return fullBlob;
    }
    const reader = resp.body.getReader();
    let chunks = [];
    let chunkBytes = 0;
    let received = resumeBytes;
    let netReceived = 0;
    let lastUiMs = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      chunkBytes += value.byteLength;
      received += value.byteLength;
      netReceived += value.byteLength;
      if (chunkBytes >= HF_SHARD_BYTES) {
        const shardBlob = new Blob(chunks, { type: "application/octet-stream" });
        subBlobs.push(shardBlob);
        chunks = [];
        chunkBytes = 0;
        const sIdx = nextShardIdx++;
        await writeHfShard(cache, url, sIdx, shardBlob);
        void writeHfManifest(url, { url, totalBytes, savedShards: nextShardIdx, complete: false, cachedAt: Date.now() });
      }
      const now = performance.now();
      if (now - lastUiMs > 90) {
        lastUiMs = now;
        const pct = totalBytes > 0 ? Math.min(100, Math.round((received / totalBytes) * 100)) : 0;
        const elapsedSec = Math.max(0.1, (now - tStart) / 1000);
        const mbPerSec = (netReceived / (1024 * 1024)) / elapsedSec;
        const remSec = totalBytes > received && mbPerSec > 0.1
          ? Math.ceil(((totalBytes - received) / (1024 * 1024)) / mbPerSec)
          : 0;
        const sizeStr = totalBytes >= 1e9
          ? `${(received / (1024 ** 3)).toFixed(2)} / ${(totalBytes / (1024 ** 3)).toFixed(2)} GB`
          : `${(received / (1024 ** 2)).toFixed(0)} / ${(totalBytes / (1024 ** 2)).toFixed(0)} MB`;
        showTopLoadProgress({
          title: `⬇️ Downloading ${label}`,
          pct,
          sub: `${sizeStr} · ${mbPerSec.toFixed(1)} MB/s (saving 24 MB local disk shards)`,
          eta: remSec > 0 ? `~${remSec}s left` : "",
        });
        onPct?.(pct, received, totalBytes, { cached: false });
      }
    }
    if (chunks.length) {
      const shardBlob = new Blob(chunks, { type: "application/octet-stream" });
      subBlobs.push(shardBlob);
      chunks = [];
      const sIdx = nextShardIdx++;
      await writeHfShard(cache, url, sIdx, shardBlob);
    }
    await writeHfManifest(url, { url, totalBytes: received, shardCount: nextShardIdx, savedShards: nextShardIdx, complete: true, cachedAt: Date.now() });
    onPct?.(100, received, totalBytes, { cached: false });
    return new Blob(subBlobs, { type: "application/octet-stream" });
  }

  async function activateMiniLily187M() {
    if (hfDownloading && activeHfAbort) {
      try { activeHfAbort.abort(); } catch {}
      hfDownloading = false;
      hfDownloadPromise = null;
    }
    showTopLoadProgress({ title: "🪶 Switching to Mini-Lily 1.87M…", pct: 65, sub: "Building 4-layer 128d Selection Calculus weights…", eta: "0 MB" });
    const boot = makeBootstrapMiniBrain(tokenizer.vocabSize, 20261226);
    const info = await engine.hotSwapTensors(boot.tensors, boot.shapes, "bootstrap-mini-lily-1.87m.npz", {
      isBootstrap: true,
      onProgress: (msg) => updateHudPill(msg),
    });
    syncLiveHfSelectUi("tiny");
    updateHudPill();
    syncMenuTriggerBadge();
    coordinator.clearKvOnSwap = engine.clearKvCache("mini_lily_swap");
    broadcastSseNamed("mech", engine.getMechInterp());
    broadcastSseNamed("game", coordinator.getState());
    try {
      const ctIframe = document.getElementById("ct-frame") || document.getElementById("ct-iframe");
      ctIframe?.contentWindow?.postMessage({ type: "kindera-checkpoint-swapped", checkpointName: "bootstrap-mini-lily-1.87m.npz", parameters: info.parameters }, "*");
      window.dispatchEvent(new CustomEvent("kindera-checkpoint-swapped", { detail: info }));
    } catch {}
    showTopLoadProgress({ title: "✓ Mini-Lily 1.87M Active", pct: 100, sub: "4L × 128d · Instant zero-download model ready", eta: "Ready", done: true });
    return info;
  }

  async function streamHuggingFace16B({ skipConfirm = false } = {}) {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    const hf16Btn = document.getElementById("kw-load-hf-16b");
    if (!engine.isBootstrap && engine.paramCount >= 1_200_000_000) {
      if (hf16Btn) hf16Btn.textContent = "✓ 1.61B Biggest-Lily Active";
      updateHudPill();
      syncMenuTriggerBadge();
      return { parameters: engine.paramCount, cached: true };
    }
    const memCheck = assessBrowserMemory({
      gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0,
    });
    if (!skipConfirm && typeof window !== "undefined" && typeof window.confirm === "function") {
      const proceed = window.confirm(
        `👑 Load Top-of-the-Line Biggest-Lily 1.61B from Hugging Face?\n\n` +
        `• Checkpoint: tjamescouch/kindera-biggest-lily-1.6b (3.22 GB fp16, 14L×3072d, 512 ctx)\n` +
        `• Runs 100% locally in WebGPU packed fp16 (~3.3 GB VRAM; 16 GB+ system RAM recommended)\n` +
        `• Detected device: ${memCheck.summary}\n\n` +
        `Start 3.22 GB stream now?`
      );
      if (!proceed) return null;
    }
    hfDownloading = true;
    const origTxt = "👑 Load 1.61B Biggest-Lily (HF · 3.22 GB)";
    if (hf16Btn) {
      hf16Btn.disabled = true;
      hf16Btn.style.opacity = "0.78";
    }
    const startBtn = document.getElementById("kw-start-84m-btn") || document.getElementById("kw-start-btn");
    hfDownloadPromise = (async () => {
      try {
        updateHudPill("Connecting to Hugging Face (1.61B fp16)…");
        syncMenuTriggerBadge("File · 0%");
        if (hf16Btn) hf16Btn.textContent = "Streaming 1.61B (0%)…";
        const blob = await streamBlobChunked(HF_BIGGEST_16B_URL, HF_BIGGEST_16B_BYTES, (pct, rec, tot) => {
          const gb = (rec / (1024 ** 3)).toFixed(2);
          const totGb = (tot / (1024 ** 3)).toFixed(2);
          updateHudPill(`Streaming 1.61B: ${pct}% (${gb}/${totGb} GB)…`);
          syncMenuTriggerBadge(`File · ${pct}%`);
          if (hf16Btn) hf16Btn.textContent = `Streaming 1.61B (${pct}%)…`;
          if (startBtn) startBtn.textContent = `▶ Enter Hair Trigger (Streaming 1.61B · ${pct}%)`;
        });
        if (hf16Btn) hf16Btn.textContent = "Staging 1.61B fp16 to WebGPU…";
        syncMenuTriggerBadge("File · Staging 1.61B");
        const loaded = await loadNpzBlobIntoRuntime(blob, "biggest_lily_1.61b_fp16.npz", false, { skipMemoryConfirm: true });
        syncMenuTriggerBadge();
        if (loaded) syncLiveHfSelectUi("1.6b");
        if (hf16Btn) hf16Btn.textContent = loaded ? "✓ 1.61B Biggest-Lily Active" : origTxt;
        const hf84Btn = document.getElementById("kw-load-hf-84m");
        if (hf84Btn && loaded) hf84Btn.textContent = "Load 85.2M Gen-2 (Hugging Face)";
        if (startBtn && loaded) startBtn.textContent = "▶ Enter Hair Trigger (1.61B Ready)";
        return loaded;
      } catch (err) {
        console.error("HF 1.61B download failed:", err);
        updateHudPill(`HF 1.61B load failed: ${err?.message || err}`);
        syncMenuTriggerBadge();
        if (hf16Btn) hf16Btn.textContent = origTxt;
        return null;
      } finally {
        hfDownloading = false;
        hfDownloadPromise = null;
        if (hf16Btn) {
          hf16Btn.disabled = false;
          hf16Btn.style.opacity = "1";
        }
      }
    })();
    return hfDownloadPromise;
  }

  async function streamHuggingFaceGen1() {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    if (!engine.isBootstrap && engine.checkpointName === "gen1_baseline_84m.npz") {
      syncLiveHfSelectUi("gen1");
      updateHudPill();
      syncMenuTriggerBadge();
      return { parameters: engine.paramCount, cached: true };
    }
    hfDownloading = true;
    const hfGen1Btn = document.getElementById("kw-load-hf-gen1");
    const origTxt = "🕰️ Load 84.3M Gen-1 Baseline (v1.0-gen1)";
    if (hfGen1Btn) hfGen1Btn.disabled = true;
    hfDownloadPromise = (async () => {
      try {
        updateHudPill("Connecting to Hugging Face (84.3M Gen-1 v1.0-gen1)…");
        syncMenuTriggerBadge("File · 0%");
        const blob = await streamBlobChunked(HF_GEN1_84M_URL, HF_GEN1_84M_BYTES, (pct, rec, tot) => {
          const mb = (rec / (1024 * 1024)).toFixed(0);
          const totMb = (tot / (1024 * 1024)).toFixed(0);
          updateHudPill(`Streaming Gen-1 84M: ${pct}% (${mb}/${totMb} MB)…`);
          syncMenuTriggerBadge(`File · ${pct}%`);
          if (hfGen1Btn) hfGen1Btn.textContent = `Streaming Gen-1 (${pct}%)…`;
        });
        const loaded = await loadNpzBlobIntoRuntime(blob, "gen1_baseline_84m.npz", false, { skipMemoryConfirm: true });
        syncMenuTriggerBadge();
        if (loaded) syncLiveHfSelectUi("gen1");
        if (hfGen1Btn) hfGen1Btn.textContent = loaded ? "✓ 84.3M Gen-1 Baseline Active" : origTxt;
        return loaded;
      } catch (err) {
        console.error("HF Gen-1 download failed:", err);
        updateHudPill(`HF Gen-1 load failed: ${err?.message || err}`);
        syncMenuTriggerBadge();
        if (hfGen1Btn) hfGen1Btn.textContent = origTxt;
        return null;
      } finally {
        hfDownloading = false;
        hfDownloadPromise = null;
        if (hfGen1Btn) hfGen1Btn.disabled = false;
      }
    })();
    return hfDownloadPromise;
  }

  function registerCustomHfSelectOption(tierKey, displayLabel) {
    for (const selId of ["kw-live-hf-select", "kw-model-tier-select"]) {
      const sel = document.getElementById(selId);
      if (!sel) continue;
      let opt = Array.from(sel.options).find((o) => o.value === tierKey);
      if (!opt) {
        opt = document.createElement("option");
        opt.value = tierKey;
        const customOpt = Array.from(sel.options).find((o) => o.value === "custom");
        if (customOpt) sel.insertBefore(opt, customOpt);
        else sel.appendChild(opt);
      }
      opt.textContent = displayLabel;
    }
  }

  async function streamHuggingFaceUrl(url, filename = "hf_checkpoint.npz", tierKey = "custom", { expectedBytes = 0, hfToken = "", displayLabel = "" } = {}) {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    hfDownloading = true;
    hfDownloadPromise = (async () => {
      try {
        updateHudPill(`Connecting to Hugging Face (${filename})…`);
        syncMenuTriggerBadge("File · 0%");
        const blob = await streamBlobChunked(url, expectedBytes, (pct, rec, tot) => {
          const mb = (rec / (1024 * 1024)).toFixed(1);
          const totMb = tot > 0 ? `${(tot / (1024 * 1024)).toFixed(1)} MB` : "stream";
          updateHudPill(`Streaming ${filename}: ${pct}% (${mb} / ${totMb})…`);
          syncMenuTriggerBadge(tot > 0 ? `File · ${pct}%` : `File · ${mb}MB`);
        }, { label: displayLabel || filename, hfToken });
        showTopLoadProgress({
          title: `🧠 Unpacking ${displayLabel || filename}…`,
          pct: 98,
          sub: engine.gpu ? "Uploading tensors to WebGPU…" : "Preparing CPU-f32 tensors…",
        });
        const loaded = await loadNpzBlobIntoRuntime(blob, filename, true, { skipMemoryConfirm: false });
        syncMenuTriggerBadge();
        if (loaded) {
          if (tierKey && tierKey !== "custom") {
            registerCustomHfSelectOption(tierKey, displayLabel || `🤗 ${filename}`);
            syncLiveHfSelectUi(tierKey);
          }
          showTopLoadProgress({
            title: `✓ ${displayLabel || filename} Active`,
            pct: 100,
            sub: `${(loaded.parameters >= 1e9 ? `${(loaded.parameters / 1e9).toFixed(2)}B` : `${(loaded.parameters / 1e6).toFixed(2)}M`)} params · ${engine.gpu ? "WebGPU" : "CPU-f32"}`,
            done: true,
          });
        }
        return loaded;
      } catch (err) {
        console.error("Custom HF load failed:", err);
        const msg = String(err?.message || err);
        updateHudPill(`HF load failed: ${msg}`);
        showTopLoadProgress({
          title: `⚠️ Hugging Face Load Failed`,
          pct: 100,
          sub: msg,
          error: true,
        });
        syncMenuTriggerBadge();
        return null;
      } finally {
        hfDownloading = false;
        hfDownloadPromise = null;
      }
    })();
    return hfDownloadPromise;
  }

  async function streamHuggingFaceSafetensorsEntry(entry, repoId, revision, tierKey, { hfToken = "", displayLabel = "" } = {}) {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    hfDownloading = true;
    const seq = hfLoadSeq;
    const superseded = () => seq !== hfLoadSeq;
    hfDownloadPromise = (async () => {
      try {
        const headers = hfToken ? { Authorization: `Bearer ${hfToken.trim()}` } : undefined;
        const fOpts = { mode: "cors", credentials: "omit", ...(headers ? { headers } : {}) };
        updateHudPill(`hf2sel: fetching ${repoId} config.json…`);
        const cfgRes = await nativeFetch(entry.configUrl, fOpts);
        if (!cfgRes.ok) throw new Error(`Failed to fetch config.json (HTTP ${cfgRes.status})`);
        const cfg = await cfgRes.json();

        let hfTokJson = null;
        let customTok = null;
        if (entry.tokenizerUrl) {
          try {
            const tr = await nativeFetch(entry.tokenizerUrl, fOpts);
            if (tr.ok) {
              hfTokJson = await tr.json();
              customTok = new HfJsonTokenizer(hfTokJson);
            }
          } catch {}
        }

        let shardsToFetch = entry.shards;
        if (entry.indexUrl && entry.shards.length > 1) {
          try {
            const ir = await nativeFetch(entry.indexUrl, fOpts);
            if (ir.ok) {
              const idxJson = await ir.json();
              const wanted = new Set(Object.values(idxJson?.weight_map || {}));
              const filtered = entry.shards.filter((s) => wanted.has(s.rfilename) || wanted.has(s.filename));
              if (filtered.length > 0) shardsToFetch = filtered;
            }
          } catch {}
        }

        const shardBuffers = [];
        for (let i = 0; i < shardsToFetch.length; i++) {
          if (superseded()) return null;
          const sh = shardsToFetch[i];
          const shardLabel = shardsToFetch.length > 1 ? `${sh.filename} (${i + 1}/${shardsToFetch.length})` : sh.filename;
          const blob = await streamBlobChunked(sh.url, sh.sizeBytes || 0, (pct, rec, tot) => {
            const mb = (rec / (1024 * 1024)).toFixed(1);
            const totMb = tot > 0 ? `${(tot / (1024 * 1024)).toFixed(1)} MB` : "stream";
            updateHudPill(`hf2sel streaming ${shardLabel}: ${pct}% (${mb}/${totMb})…`);
            syncMenuTriggerBadge(tot > 0 ? `HF · ${pct}%` : `HF · ${mb}MB`);
          }, { label: `${displayLabel} · ${shardLabel}`, hfToken });
          showTopLoadProgress({
            title: `🧬 hf2sel lowering ${shardLabel} -> .sel tensors…`,
            pct: 96,
            sub: "Converting safetensors (BF16/F16/F32) off-thread into Selection Calculus layout…",
          });
          const ab = await blob.arrayBuffer();
          shardBuffers.push({ label: shardLabel, buffer: ab });
        }
        if (superseded()) return null;

        const onSwapProgress = (msg) => {
          updateHudPill(msg);
          showTopLoadProgress({
            title: `🧬 hf2sel lowering ${displayLabel} -> WebGPU…`,
            pct: 98,
            sub: String(msg || "Uploading .sel tensors to WebGPU…"),
          });
        };

        let info = null;
        let activeFamily = "smolvlm";
        if (engine._worker && !engine._isInsideWorker && typeof engine.hotSwapSafetensorsOffThread === "function") {
          const workerOut = await engine.hotSwapSafetensorsOffThread({
            cfg,
            shardBuffers,
            checkpointName: entry.filename,
            hfTokenizerJson: hfTokJson,
            customTokenizer: customTok,
            maxContextLen: 1024,
            onProgress: onSwapProgress,
          });
          info = workerOut;
          activeFamily = workerOut?.family || "smolvlm";
        } else {
          const mergedWeights = new Map();
          for (const item of shardBuffers) {
            const partMap = parseSafetensorsBuffer(item.buffer);
            for (const [k, v] of partMap.entries()) mergedWeights.set(k, v);
          }
          const converted = convertHfWeightsToEngine(cfg, mergedWeights, { maxContextLen: 1024 });
          activeFamily = converted.family;
          info = await engine.hotSwapTensors(
            converted.tensors,
            converted.shapes,
            entry.filename,
            {
              hfSpec: converted.hfSpec,
              customTokenizer: customTok,
              hfTokenizerJson: hfTokJson,
              selSource: converted.selSource,
              onProgress: onSwapProgress,
            },
          );
        }
        if (!coordinator.systemPrompt && !coordinator.systemPromptForceBlank) {
          engine.activeSystemPrompt = HT_COMMANDER_SYSTEM_PROMPT;
        }
        updateHudPill();
        syncMenuTriggerBadge();
        coordinator.clearKvOnSwap = engine.clearKvCache("hf2sel_hot_swap");
        broadcastSseNamed("mech", engine.getMechInterp());
        broadcastSseNamed("game", coordinator.getState());
        try {
          window.dispatchEvent(new CustomEvent("kindera-checkpoint-swapped", { detail: { ...info, isHfArch: true } }));
        } catch {}
        if (tierKey) {
          registerCustomHfSelectOption(tierKey, displayLabel);
          syncLiveHfSelectUi(tierKey);
        }
        showTopLoadProgress({
          title: `✓ ${displayLabel} Active (${activeFamily}.sel)`,
          pct: 100,
          sub: `${(info.parameters >= 1e9 ? `${(info.parameters / 1e9).toFixed(2)}B` : `${(info.parameters / 1e6).toFixed(1)}M`)} params · ${engine.backendLabel}`,
          done: true,
        });
        return info;
      } catch (err) {
        if (superseded()) return null;
        const msg = String(err?.message || err);
        updateHudPill(`hf2sel load failed: ${msg}`);
        showTopLoadProgress({ title: "⚠️ hf2sel Load Failed", pct: 100, sub: msg, error: true });
        syncMenuTriggerBadge();
        return null;
      } finally {
        if (!superseded()) {
          hfDownloading = false;
          hfDownloadPromise = null;
        }
      }
    })();
    return hfDownloadPromise;
  }

  let sessionHfToken = "";
  async function loadCustomHfSpec(rawInput, { hfToken = sessionHfToken, selectedRfilename = "" } = {}) {
    const parsed = parseCustomHfInput(rawInput);
    if (!parsed) {
      throw new Error("Enter owner/repo (e.g. HuggingFaceTB/SmolLM2-135M-Instruct or tjamescouch/kindera-lily-84m), a Hugging Face URL, or a direct .npz URL.");
    }
    if (hfToken) sessionHfToken = hfToken.trim();
    try { window.localStorage?.setItem("kindera_last_custom_hf", String(rawInput).trim()); } catch {}

    if (parsed.kind === "direct_url") {
      const key = `hf::url::${parsed.url}`;
      const shortLabel = parsed.repoId
        ? `🤗 ${parsed.repoId.split("/").pop()} (${parsed.filename})`
        : `🔗 ${parsed.filename}`;
      dynamicHfModels.set(key, { repoId: parsed.repoId || parsed.filename, url: parsed.url, filename: parsed.filename, label: shortLabel });
      return await streamHuggingFaceUrl(parsed.url, parsed.filename, key, { hfToken: sessionHfToken, displayLabel: shortLabel });
    }

    const files = await resolveHuggingFaceRepoNpzFiles(parsed.repoId, parsed.revision, {
      fetchFn: nativeFetch,
      hfToken: sessionHfToken,
    });
    if (files.length === 1 && files[0].kind === "hf2sel_safetensors") {
      const entry = files[0];
      const revSuffix = parsed.revision && parsed.revision !== "main" ? `@${parsed.revision}` : "";
      const key = `hf2sel::${parsed.repoId}@${parsed.revision}`;
      const shortLabel = `🧬 ${parsed.repoId.split("/").pop()}${revSuffix} (hf2sel)`;
      dynamicHfModels.set(key, {
        repoId: parsed.repoId,
        hf2selEntry: entry,
        revision: parsed.revision,
        sizeBytes: entry.sizeBytes || 0,
        label: shortLabel,
      });
      return await streamHuggingFaceSafetensorsEntry(entry, parsed.repoId, parsed.revision, key, {
        hfToken: sessionHfToken,
        displayLabel: shortLabel,
      });
    }
    const hint = (selectedRfilename || parsed.fileHint || "").trim();
    let chosen = null;
    if (hint) {
      chosen = files.find((f) => f.rfilename === hint || f.filename === hint || f.rfilename.toLowerCase().endsWith(hint.toLowerCase())) || null;
    }
    if (!chosen) {
      if (files.length === 1) {
        chosen = files[0];
      } else {
        // If multiple `.npz` exist and user didn't pick one yet, return file choices to the modal!
        return { needsFileChoice: true, repoId: parsed.repoId, revision: parsed.revision, files };
      }
    }
    const key = `hf::${parsed.repoId}@${parsed.revision}::${chosen.rfilename}`;
    const revSuffix = parsed.revision && parsed.revision !== "main" ? `@${parsed.revision}` : "";
    const shortLabel = `🤗 ${parsed.repoId.split("/").pop()}${revSuffix} (${chosen.filename})`;
    dynamicHfModels.set(key, {
      repoId: parsed.repoId,
      url: chosen.url,
      filename: chosen.filename,
      sizeBytes: chosen.sizeBytes || 0,
      label: shortLabel,
    });
    return await streamHuggingFaceUrl(chosen.url, chosen.filename, key, {
      expectedBytes: chosen.sizeBytes || 0,
      hfToken: sessionHfToken,
      displayLabel: shortLabel,
    });
  }

  function openCustomHfModal() {
    if (typeof document === "undefined" || !document.body) return Promise.resolve(null);
    return new Promise((resolve) => {
      document.getElementById("kw-custom-hf-modal")?.remove();
      let lastInput = "tjamescouch/kindera-lily-84m";
      try {
        const saved = window.localStorage?.getItem("kindera_last_custom_hf");
        if (saved && saved.trim()) lastInput = saved.trim();
      } catch {}

      const backdrop = document.createElement("div");
      backdrop.id = "kw-custom-hf-modal";
      backdrop.setAttribute("role", "dialog");
      backdrop.setAttribute("aria-modal", "true");
      backdrop.setAttribute("aria-label", "Load Custom Hugging Face Repository or .npz URL");
      backdrop.style.cssText = [
        "position:fixed", "inset:0", "z-index:2147483350",
        "display:flex", "align-items:center", "justify-content:center", "padding:16px",
        "background:rgba(3,7,14,0.72)", "backdrop-filter:blur(8px)",
        "font:500 12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace", "color:#e2e8f0",
      ].join(";");

      const presetRepos = [
        { label: "lily-84m (Gen-2)", val: "tjamescouch/kindera-lily-84m" },
        { label: "biggest-lily-1.6b", val: "tjamescouch/kindera-biggest-lily-1.6b" },
        { label: "SmolVLM-256M (hf2sel)", val: "HuggingFaceTB/SmolVLM-256M-Instruct" },
        { label: "SmolLM2-135M (hf2sel)", val: "HuggingFaceTB/SmolLM2-135M-Instruct" },
        { label: "Qwen2.5-0.5B (hf2sel)", val: "Qwen/Qwen2.5-0.5B-Instruct" },
      ];
      for (const [, m] of dynamicHfModels) {
        if (m.repoId && m.repoId.includes("/") && !presetRepos.some((p) => p.val === m.repoId)) {
          presetRepos.push({ label: m.repoId.split("/").pop(), val: m.repoId });
        }
      }

      backdrop.innerHTML = `
        <div id="kw-custom-hf-card" style="width:min(470px, calc(100vw - 24px));padding:16px 18px;border-radius:13px;background:rgba(9,15,24,0.98);border:1.5px solid rgba(45,212,191,0.58);box-shadow:0 22px 54px rgba(0,0,0,0.88)">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px">
            <div style="font-size:13px;font-weight:800;color:#ecfeff">🤗 Load Hugging Face Repo or .npz URL</div>
            <button id="kw-chf-close" type="button" aria-label="Close" style="background:transparent;border:0;color:#94a3b8;font-size:14px;cursor:pointer;padding:2px 6px">✕</button>
          </div>
          <div style="font-size:11px;color:#94a3b8;margin-bottom:8px">
            Paste any <b>owner/repo</b> (<b>.npz</b> or standard Hugging Face <b>safetensors</b> via <b>hf2sel</b>), <b>owner/repo@branch</b>, or direct URL:
          </div>
          <div style="display:flex;gap:6px;margin-bottom:8px">
            <input id="kw-chf-input" type="text" spellcheck="false" autocomplete="off" value="${lastInput.replace(/"/g, "&quot;")}" placeholder="owner/repo@branch or https://huggingface.co/..." style="flex:1;min-width:0;padding:8px 10px;border-radius:8px;background:rgba(15,23,36,0.96);border:1px solid rgba(94,234,212,0.45);color:#f8fafc;font:600 11.5px ui-monospace,Menlo,monospace;outline:none" />
            <button id="kw-chf-browse" type="button" title="Inspect .npz files in this Hugging Face repository" style="padding:8px 10px;border-radius:8px;background:rgba(30,41,59,0.92);border:1px solid rgba(148,163,184,0.38);color:#e2e8f0;font:700 11px ui-monospace,Menlo,monospace;cursor:pointer;flex-shrink:0">🔍 Files</button>
          </div>
          <div id="kw-chf-presets" style="display:flex;flex-wrap:wrap;gap:5px;margin-bottom:9px">
            ${presetRepos.slice(0, 5).map((p) => `<button type="button" data-hf-preset="${p.val.replace(/"/g, "&quot;")}" style="padding:3px 7px;border-radius:6px;background:rgba(15,118,110,0.22);border:1px solid rgba(45,212,191,0.32);color:#99f6e4;font:600 10px ui-monospace,Menlo,monospace;cursor:pointer">${p.label}</button>`).join("")}
          </div>
          <div id="kw-chf-file-row" style="display:none;margin-bottom:9px">
            <label for="kw-chf-file-select" style="display:block;font-size:10.5px;color:#5eead4;font-weight:700;margin-bottom:4px">Select .npz checkpoint in repo:</label>
            <select id="kw-chf-file-select" style="width:100%;padding:6px 8px;border-radius:7px;background:rgba(15,23,36,0.96);border:1px solid rgba(94,234,212,0.42);color:#f1f5f9;font:600 11px ui-monospace,Menlo,monospace;cursor:pointer"></select>
          </div>
          <details style="margin-bottom:10px;font-size:10.5px;color:#94a3b8">
            <summary style="cursor:pointer;user-select:none">🔑 Optional HF Read Token (only for private/gated repos)</summary>
            <input id="kw-chf-token" type="password" autocomplete="off" value="${sessionHfToken.replace(/"/g, "&quot;")}" placeholder="hf_..." style="margin-top:6px;width:100%;box-sizing:border-box;padding:6px 9px;border-radius:7px;background:rgba(15,23,36,0.95);border:1px solid rgba(148,163,184,0.32);color:#f1f5f9;font:600 11px ui-monospace,Menlo,monospace" />
          </details>
          <div id="kw-chf-status" style="display:none;margin-bottom:10px;padding:7px 9px;border-radius:7px;font-size:11px;word-break:break-word"></div>
          <div style="display:flex;justify-content:flex-end;gap:8px">
            <button id="kw-chf-cancel" type="button" style="padding:7px 12px;border-radius:8px;background:transparent;border:1px solid rgba(148,163,184,0.35);color:#cbd5e1;font:600 11.5px ui-monospace,Menlo,monospace;cursor:pointer">Cancel</button>
            <button id="kw-chf-load" type="button" style="padding:7px 14px;border-radius:8px;background:linear-gradient(180deg,rgba(13,148,136,0.85),rgba(15,118,110,0.85));border:1px solid rgba(94,234,212,0.72);color:#ecfeff;font:700 11.5px ui-monospace,Menlo,monospace;cursor:pointer">⬇ Stream &amp; Load</button>
          </div>
        </div>
      `;

      for (const evtName of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart", "keydown"]) {
        backdrop.addEventListener(evtName, (ev) => ev.stopPropagation());
      }
      document.body.appendChild(backdrop);

      const inpEl = document.getElementById("kw-chf-input");
      const tokEl = document.getElementById("kw-chf-token");
      const fileRow = document.getElementById("kw-chf-file-row");
      const fileSel = document.getElementById("kw-chf-file-select");
      const stEl = document.getElementById("kw-chf-status");
      const loadBtn = document.getElementById("kw-chf-load");
      const browseBtn = document.getElementById("kw-chf-browse");

      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        backdrop.remove();
        syncLiveHfSelectUi(activeHfTierKey);
        resolve(val);
      };

      const setStatus = (msg, kind = "info") => {
        if (!stEl) return;
        stEl.style.display = msg ? "block" : "none";
        stEl.textContent = msg;
        stEl.style.background = kind === "error" ? "rgba(127,29,29,0.48)" : "rgba(15,118,110,0.28)";
        stEl.style.border = kind === "error" ? "1px solid rgba(248,113,113,0.55)" : "1px solid rgba(45,212,191,0.42)";
        stEl.style.color = kind === "error" ? "#fecaca" : "#ccfbf1";
      };

      const populateFiles = async () => {
        const raw = inpEl?.value || "";
        const parsed = parseCustomHfInput(raw);
        if (!parsed) {
          setStatus("Enter owner/repo (e.g. tjamescouch/kindera-lily-84m) or a direct .npz URL.", "error");
          return null;
        }
        if (parsed.kind === "direct_url") {
          if (fileRow) fileRow.style.display = "none";
          setStatus(`Direct checkpoint URL ready: ${parsed.filename}`, "info");
          return [];
        }
        setStatus(`Inspecting ${parsed.repoId}@${parsed.revision} on Hugging Face…`, "info");
        try {
          const files = await resolveHuggingFaceRepoNpzFiles(parsed.repoId, parsed.revision, {
            fetchFn: nativeFetch,
            hfToken: tokEl?.value || sessionHfToken,
          });
          if (fileSel && fileRow) {
            fileSel.innerHTML = files.map((f) => {
              const sz = f.sizeBytes >= 1e9
                ? ` · ${(f.sizeBytes / (1024 ** 3)).toFixed(2)} GB`
                : (f.sizeBytes > 0 ? ` · ${(f.sizeBytes / (1024 ** 2)).toFixed(1)} MB` : "");
              return `<option value="${f.rfilename.replace(/"/g, "&quot;")}">${f.rfilename}${sz}</option>`;
            }).join("");
            fileRow.style.display = "block";
          }
          setStatus(`Found ${files.length} .npz checkpoint${files.length === 1 ? "" : "s"} in ${parsed.repoId}@${parsed.revision}.`, "info");
          return files;
        } catch (err) {
          setStatus(String(err?.message || err), "error");
          return null;
        }
      };

      let inspectedRepoKey = "";
      inpEl?.addEventListener("input", () => {
        if (fileRow && inspectedRepoKey) {
          fileRow.style.display = "none";
          if (fileSel) fileSel.innerHTML = "";
          inspectedRepoKey = "";
        }
      });

      backdrop.querySelectorAll("[data-hf-preset]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (inpEl) inpEl.value = btn.getAttribute("data-hf-preset") || "";
          if (fileRow) fileRow.style.display = "none";
          if (fileSel) fileSel.innerHTML = "";
          inspectedRepoKey = "";
          void populateFiles().then((files) => {
            if (files) inspectedRepoKey = inpEl?.value || "";
          });
        });
      });

      browseBtn?.addEventListener("click", () => {
        void populateFiles().then((files) => {
          if (files) inspectedRepoKey = inpEl?.value || "";
        });
      });

      const triggerLoad = async () => {
        const raw = (inpEl?.value || "").trim();
        if (!raw) {
          setStatus("Please enter a Hugging Face repo or .npz URL.", "error");
          return;
        }
        const chosenFile = (fileRow && fileRow.style.display !== "none" && fileSel?.value) ? fileSel.value : "";
        if (loadBtn) {
          loadBtn.disabled = true;
          loadBtn.textContent = "⏳ Connecting…";
        }
        setStatus(`Resolving ${raw}…`, "info");
        try {
          const res = await loadCustomHfSpec(raw, {
            hfToken: tokEl?.value || sessionHfToken,
            selectedRfilename: chosenFile,
          });
          if (res && res.needsFileChoice) {
            if (fileSel && fileRow) {
              fileSel.innerHTML = res.files.map((f) => {
                const sz = f.sizeBytes >= 1e9
                  ? ` · ${(f.sizeBytes / (1024 ** 3)).toFixed(2)} GB`
                  : (f.sizeBytes > 0 ? ` · ${(f.sizeBytes / (1024 ** 2)).toFixed(1)} MB` : "");
                return `<option value="${f.rfilename.replace(/"/g, "&quot;")}">${f.rfilename}${sz}</option>`;
              }).join("");
              fileRow.style.display = "block";
              inspectedRepoKey = raw;
            }
            setStatus(`Multiple .npz files found in ${res.repoId} — pick one above and click Stream & Load.`, "info");
            if (loadBtn) {
              loadBtn.disabled = false;
              loadBtn.textContent = "⬇ Stream & Load";
            }
            return;
          }
          // Dismiss Start Card if still visible so user watches the live top progress bar in the app!
          const playOv = document.getElementById("yt-play-overlay");
          if (playOv && !playOv.classList.contains("hidden")) {
            playOv.classList.add("hidden", "dismissed");
            playOv.style.display = "none";
            try { document.getElementById("yt-play-btn")?.click(); } catch {}
          }
          finish(res);
        } catch (err) {
          setStatus(String(err?.message || err), "error");
          if (loadBtn) {
            loadBtn.disabled = false;
            loadBtn.textContent = "⬇ Stream & Load";
          }
        }
      };

      loadBtn?.addEventListener("click", () => { void triggerLoad(); });
      inpEl?.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          void triggerLoad();
        } else if (ev.key === "Escape") {
          ev.preventDefault();
          finish(null);
        }
      });
      document.getElementById("kw-chf-close")?.addEventListener("click", () => finish(null));
      document.getElementById("kw-chf-cancel")?.addEventListener("click", () => finish(null));
      backdrop.addEventListener("click", (ev) => {
        if (ev.target === backdrop) finish(null);
      });
      setTimeout(() => {
        inpEl?.focus();
        inpEl?.select();
      }, 20);
    });
  }

  async function promptAndStreamCustomHf(directSpec = "") {
    if (directSpec && String(directSpec).trim()) {
      return await loadCustomHfSpec(String(directSpec).trim());
    }
    syncLiveHfSelectUi(activeHfTierKey);
    return await openCustomHfModal();
  }

  async function discoverAuthorHuggingFaceModels(author = "tjamescouch") {
    try {
      const r = await nativeFetch(`https://huggingface.co/api/models?author=${encodeURIComponent(author)}&limit=40&full=true`, { mode: "cors", credentials: "omit" });
      if (!r.ok) return;
      const list = await r.json();
      if (!Array.isArray(list)) return;
      const knownRepos = new Set(["tjamescouch/kindera-lily-84m", "tjamescouch/kindera-biggest-lily-1.6b"]);
      for (const item of list) {
        const repoId = String(item?.id || item?.modelId || "");
        if (!repoId || knownRepos.has(repoId)) continue;
        const npzSib = (item?.siblings || []).find((s) => String(s?.rfilename || "").endsWith(".npz"));
        if (!npzSib) continue;
        const key = `hf::${repoId}`;
        const url = `https://huggingface.co/${repoId}/resolve/main/${npzSib.rfilename}`;
        const shortName = repoId.split("/").pop();
        dynamicHfModels.set(key, { repoId, url, filename: npzSib.rfilename.split("/").pop(), label: `🤗 ${shortName}` });
        for (const selId of ["kw-live-hf-select", "kw-model-tier-select"]) {
          const sel = document.getElementById(selId);
          if (sel && !Array.from(sel.options).some((o) => o.value === key)) {
            const opt = document.createElement("option");
            opt.value = key;
            opt.textContent = `🤗 ${shortName}`;
            const customOpt = Array.from(sel.options).find((o) => o.value === "custom");
            if (customOpt) sel.insertBefore(opt, customOpt);
            else sel.appendChild(opt);
          }
        }
      }
    } catch {}
  }

  async function streamSmolVlm256M() {
    if (!engine.isBootstrap && engine.checkpointName === HF_SMOLVLM_ENTRY.filename) {
      syncLiveHfSelectUi("smolvlm");
      updateHudPill();
      syncMenuTriggerBadge();
      return { parameters: engine.paramCount, cached: true };
    }
    return await streamHuggingFaceSafetensorsEntry(HF_SMOLVLM_ENTRY, HF_SMOLVLM_REPO, "main", "smolvlm", {
      displayLabel: "🧬 SmolVLM 256M Instruct (Apache-2.0 · hf2sel Default)",
    });
  }
  runtime.streamSmolVlm256M = streamSmolVlm256M;

  async function streamHairTriggerLily() {
    return await streamHuggingFaceUrl(HF_HT_URL, "hair_trigger_lily_85m.npz", "ht", {
      expectedBytes: HF_HT_BYTES,
      displayLabel: "🎯 Hair Trigger Lily 85M",
    });
  }
  runtime.streamHairTriggerLily = streamHairTriggerLily;

  function nativeShellApp() {
    if (typeof window === "undefined") return null;
    return window.__HT_ANDROID_APP__ || window.__HT_IOS_APP__ || null;
  }

  function iosNativeApp() {
    return nativeShellApp();
  }

  function nativeEventName(app) {
    return app?.platform === "android" ? "ht-android-native" : "ht-ios-native";
  }

  async function ensureNativeCheckpointDownloaded() {
    const app = nativeShellApp();
    if (!app) throw new Error("native app bridge is missing");
    if (app.checkpointReady && app.checkpointUrl) return app.checkpointUrl;
    const eventName = nativeEventName(app);
    return await new Promise((resolve, reject) => {
      const onNative = (ev) => {
        const d = ev?.detail || {};
        if (d.type === "checkpointProgress") {
          const rec = Number(d.receivedBytes || 0);
          const tot = Number(d.totalBytes || HF_HT_BYTES);
          const pct = tot > 0 ? Math.min(100, Math.round((100 * rec) / tot)) : 0;
          showTopLoadProgress({
            title: d.resumed ? "Resuming Hair Trigger Lily 85M…" : "Downloading Hair Trigger Lily 85M…",
            pct,
            sub: `${(rec / (1024 ** 2)).toFixed(0)} / ${(tot / (1024 ** 2)).toFixed(0)} MB`,
          });
          updateHudPill(`⏳ HT checkpoint ${pct}%`);
        } else if (d.type === "checkpointReady") {
          window.removeEventListener(eventName, onNative);
          resolve(d.checkpointUrl || app.checkpointUrl);
        } else if (d.type === "checkpointError") {
          window.removeEventListener(eventName, onNative);
          reject(new Error(d.error || "checkpoint download failed"));
        }
      };
      window.addEventListener(eventName, onNative);
      try {
        if (app.platform === "android") {
          if (!window.HairTriggerNative || typeof window.HairTriggerNative.ensureCheckpoint !== "function") {
            throw new Error("Android checkpoint bridge is missing");
          }
          window.HairTriggerNative.ensureCheckpoint();
        } else {
          window.webkit.messageHandlers.hairTriggerNative.postMessage({ type: "ensureCheckpoint" });
        }
      } catch (err) {
        window.removeEventListener(eventName, onNative);
        reject(err);
      }
    });
  }

  async function loadHairTriggerLilyFromNativeApp() {
    // Let the 3D view paint before the 338 MB read and unpack.
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const url = await ensureNativeCheckpointDownloaded();
    showTopLoadProgress({
      title: "Loading Hair Trigger Lily 85M from app storage…",
      pct: 99,
      sub: "Unpacking the checkpoint already downloaded into app storage.",
    });
    const resp = await nativeFetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} reading the app checkpoint`);
    const blob = await resp.blob();
    if (blob.size < Math.floor(HF_HT_BYTES * 0.99)) {
      throw new Error(`checkpoint is ${blob.size} bytes, expected ${HF_HT_BYTES}`);
    }
    const loaded = await loadNpzBlobIntoRuntime(blob, "hair_trigger_lily_85m.npz", false, { skipMemoryConfirm: true });
    if (!loaded) throw new Error("checkpoint unpack/load returned no model");
    return loaded;
  }

  const loadHairTriggerLilyFromIosApp = loadHairTriggerLilyFromNativeApp;

  if (typeof window !== "undefined") {
    const onNativeMemoryWarning = () => {
      try { engine.releaseMainThreadWeightCopies?.(); } catch {}
      try {
        if (Array.isArray(engine.contextHistory) && engine.contextHistory.length > 4) {
          engine.contextHistory = engine.contextHistory.slice(-4);
        }
      } catch {}
      updateHudPill("Memory warning: freed the duplicate unpack copy. Live worker weights stay loaded.");
    };
    window.addEventListener("ht-ios-memory-warning", onNativeMemoryWarning);
    window.addEventListener("ht-android-memory-warning", onNativeMemoryWarning);
  }

  // Independent West Commander LLM loader (`nonTwinEngine` in its own Web Worker -> concurrent LLM-vs-LLM battles!)
  let westModelLoading = false;
  const notifyWestModelUpdated = (statusOverride = "") => {
    const h = nonTwinEngine.health();
    const fmtP = h.parameters >= 1e9 ? `${(h.parameters / 1e9).toFixed(2)}B` : `${(h.parameters / 1e6).toFixed(1)}M`;
    const gpuTag = h.backend.startsWith("webgpu") || h.backend.startsWith("sel2metal") ? "⚡WebGPU" : "CPU-f32";
    const summary = statusOverride || (h.is_bootstrap
      ? `Scripted baseline (${fmtP} scratch — pick a West LLM above)`
      : `✓ West: ${String(h.checkpoint_path || "west.npz").split("/").pop()} · ${fmtP} (${h.layers}L×${h.d_model}d) · ${gpuTag}`);
    const stEl = typeof document !== "undefined" ? document.getElementById("ht-west-model-status") : null;
    if (stEl) {
      stEl.textContent = summary;
      stEl.style.color = statusOverride ? "#fde68a" : (h.is_bootstrap ? "#94a3b8" : "#fdba74");
    }
    try {
      window.dispatchEvent(new CustomEvent("ht-west-model-swapped", {
        detail: { checkpointName: nonTwinEngine.checkpointName, parameters: nonTwinEngine.paramCount, backend: nonTwinEngine.backendLabel, isBootstrap: nonTwinEngine.isBootstrap },
      }));
    } catch {}
  };

  async function activateWestNonTwinMode() {
    coordinator.setCoopPartner("nontwin_llm", false);
    if (!String(coordinator.activeMode || "").startsWith("coop_") && coordinator.activeMode === "hair_trigger") {
      coordinator.activeMode = "coop_hair_trigger";
      coordinator.startArenaMatch("coop_hair_trigger", false);
    } else if (coordinator.currentMatch) {
      coordinator.setCoopPartner("nontwin_llm", true);
    }
    try {
      window.localStorage?.setItem("kindera_coop_partner", "nontwin_llm");
      const oppSel = document.getElementById("ht-opponent-select");
      if (oppSel) oppSel.value = "nontwin_llm";
    } catch {}
  }

  async function loadWestSafetensorsRepo(repoId, revision = "main", { hfToken = sessionHfToken, displayLabel = repoId } = {}) {
    const files = await resolveHuggingFaceRepoNpzFiles(repoId, revision, { fetchFn: nativeFetch, hfToken });
    if (files.length === 1 && files[0].kind === "hf2sel_safetensors") {
      const entry = files[0];
      const headers = hfToken ? { Authorization: `Bearer ${hfToken.trim()}` } : undefined;
      const fOpts = { mode: "cors", credentials: "omit", ...(headers ? { headers } : {}) };
      notifyWestModelUpdated(`⏳ West hf2sel: fetching ${repoId} config…`);
      const cfgRes = await nativeFetch(entry.configUrl, fOpts);
      if (!cfgRes.ok) throw new Error(`Failed to fetch West config.json (HTTP ${cfgRes.status})`);
      const cfg = await cfgRes.json();
      let hfTokJson = null;
      let customTok = null;
      if (entry.tokenizerUrl) {
        try {
          const tr = await nativeFetch(entry.tokenizerUrl, fOpts);
          if (tr.ok) { hfTokJson = await tr.json(); customTok = new HfJsonTokenizer(hfTokJson); }
        } catch {}
      }
      let shardsToFetch = entry.shards;
      if (entry.indexUrl && entry.shards.length > 1) {
        try {
          const ir = await nativeFetch(entry.indexUrl, fOpts);
          if (ir.ok) {
            const idxJson = await ir.json();
            const wanted = new Set(Object.values(idxJson?.weight_map || {}));
            const filtered = entry.shards.filter((s) => wanted.has(s.rfilename) || wanted.has(s.filename));
            if (filtered.length > 0) shardsToFetch = filtered;
          }
        } catch {}
      }
      const shardBuffers = [];
      for (let i = 0; i < shardsToFetch.length; i++) {
        const sh = shardsToFetch[i];
        const shardLabel = shardsToFetch.length > 1 ? `${sh.filename} (${i + 1}/${shardsToFetch.length})` : sh.filename;
        const blob = await streamBlobChunked(sh.url, sh.sizeBytes || 0, (pct) => {
          notifyWestModelUpdated(`⏳ Streaming West ${displayLabel}: ${pct}%…`);
        }, { label: `West · ${displayLabel} · ${shardLabel}`, hfToken });
        notifyWestModelUpdated(`🧬 Lowering West ${shardLabel} off-thread…`);
        shardBuffers.push({ label: shardLabel, buffer: await blob.arrayBuffer() });
      }
      let info = null;
      if (nonTwinEngine._worker && !nonTwinEngine._isInsideWorker && typeof nonTwinEngine.hotSwapSafetensorsOffThread === "function") {
        info = await nonTwinEngine.hotSwapSafetensorsOffThread({
          cfg,
          shardBuffers,
          checkpointName: entry.filename,
          hfTokenizerJson: hfTokJson,
          customTokenizer: customTok,
          maxContextLen: 1024,
          onProgress: (msg) => notifyWestModelUpdated(`🧬 West: ${msg}`),
        });
      } else {
        const mergedWeights = new Map();
        for (const item of shardBuffers) {
          for (const [k, v] of parseSafetensorsBuffer(item.buffer).entries()) mergedWeights.set(k, v);
        }
        const converted = convertHfWeightsToEngine(cfg, mergedWeights, { maxContextLen: 1024 });
        info = await nonTwinEngine.hotSwapTensors(converted.tensors, converted.shapes, entry.filename, {
          hfSpec: converted.hfSpec,
          customTokenizer: customTok,
          hfTokenizerJson: hfTokJson,
          selSource: converted.selSource,
        });
      }
      nonTwinEngine.activeSystemPrompt = coordinator.systemPrompt || (!coordinator.systemPromptForceBlank ? HT_COMMANDER_SYSTEM_PROMPT : "");
      nonTwinEngine.clearKvCache("west_hf2sel_swap");
      showTopLoadProgress({
        title: `✓ West Model Active: ${displayLabel}`,
        pct: 100,
        sub: `${(info.parameters / 1e6).toFixed(1)}M params · ${nonTwinEngine.backendLabel}`,
        done: true,
      });
      return info;
    }
    const chosen = files[0];
    if (!chosen) throw new Error(`No weights found in ${repoId}`);
    const blob = await streamBlobChunked(chosen.url, chosen.sizeBytes || 0, (pct) => {
      notifyWestModelUpdated(`⏳ Streaming West ${chosen.filename}: ${pct}%…`);
    }, { label: `West · ${chosen.filename}`, hfToken });
    return await loadWestLocalNpz(blob, chosen.filename);
  }

  async function loadWestLocalNpz(fileOrBlob, filename = "west_model.npz") {
    notifyWestModelUpdated(`⏳ Unpacking West ${filename}…`);
    const { tensors, shapes } = await loadNpzTensorsOffThread(fileOrBlob, ({ loaded, total }) => {
      if (loaded % 6 === 0 || loaded === total) notifyWestModelUpdated(`⏳ Unpacking West (${loaded}/${total})…`);
    });
    const info = await nonTwinEngine.hotSwapTensors(tensors, shapes, filename, { customTokenizer: tokenizer });
    nonTwinEngine.activeSystemPrompt = coordinator.systemPrompt || "";
    nonTwinEngine.clearKvCache("west_npz_swap");
    await activateWestNonTwinMode();
    notifyWestModelUpdated();
    broadcastSseNamed("game", coordinator.getState());
    showTopLoadProgress({
      title: `✓ West Model Active: ${filename}`,
      pct: 100,
      sub: `${(info.parameters / 1e6).toFixed(1)}M params · ${nonTwinEngine.backendLabel}`,
      done: true,
    });
    return info;
  }

  async function loadWestModelByKey(key, { customRepo = "", hfToken = sessionHfToken } = {}) {
    if (westModelLoading) return null;
    westModelLoading = true;
    try {
      let info = null;
      if (key === "tiny" || key === "scripted") {
        const boot = makeBootstrapMiniBrain(tokenizer.vocabSize, 91827319);
        info = await nonTwinEngine.hotSwapTensors(boot.tensors, boot.shapes, "nontwin-partner-1.9m.npz", { isBootstrap: true });
      } else if (key === "smolvlm") {
        info = await loadWestSafetensorsRepo(HF_SMOLVLM_REPO, "main", { hfToken, displayLabel: "SmolVLM 256M Instruct" });
      } else if (key === "smollm2_135m") {
        info = await loadWestSafetensorsRepo("HuggingFaceTB/SmolLM2-135M-Instruct", "main", { hfToken, displayLabel: "SmolLM2 135M Instruct" });
      } else if (key === "qwen25_05b") {
        info = await loadWestSafetensorsRepo("Qwen/Qwen2.5-0.5B-Instruct", "main", { hfToken, displayLabel: "Qwen2.5 0.5B Instruct" });
      } else if (key === "ht") {
        const blob = await streamBlobChunked(HF_HT_URL, HF_HT_BYTES, (pct) => {
          notifyWestModelUpdated(`⏳ Streaming West Hair Trigger Lily 85M: ${pct}%…`);
        }, { label: "West · Hair Trigger Lily 85M" });
        info = await loadWestLocalNpz(blob, "west_hair_trigger_lily_85m.npz");
      } else if (key === "84m") {
        const blob = await streamBlobChunked(HF_GOLDEN_84M_URL, HF_GOLDEN_84M_BYTES, (pct) => {
          notifyWestModelUpdated(`⏳ Streaming West Gen-2 85.2M: ${pct}%…`);
        }, { label: "West · Gen-2 Sawtooth 85.2M" });
        info = await loadWestLocalNpz(blob, "west_golden_lily_84m.npz");
      } else if (key === "custom") {
        const repoSpec = customRepo || (typeof window !== "undefined" && typeof window.prompt === "function"
          ? window.prompt("Load Hugging Face repo or .npz URL onto WEST Commander (runs independently against East!):", "HuggingFaceTB/SmolLM2-135M-Instruct")
          : "");
        if (!repoSpec || !repoSpec.trim()) return null;
        const parsed = parseCustomHfInput(repoSpec.trim());
        if (!parsed) throw new Error("Enter owner/repo (e.g. HuggingFaceTB/SmolLM2-135M-Instruct) or a direct .npz URL.");
        if (parsed.kind === "direct_url") {
          const blob = await streamBlobChunked(parsed.url, 0, (pct) => {
            notifyWestModelUpdated(`⏳ Streaming West ${parsed.filename}: ${pct}%…`);
          }, { label: `West · ${parsed.filename}`, hfToken });
          info = await loadWestLocalNpz(blob, parsed.filename);
        } else {
          info = await loadWestSafetensorsRepo(parsed.repoId, parsed.revision, { hfToken, displayLabel: parsed.repoId.split("/").pop() });
        }
      }
      if (info && key !== "tiny" && key !== "scripted") {
        await activateWestNonTwinMode();
      }
      notifyWestModelUpdated();
      broadcastSseNamed("game", coordinator.getState());
      return info;
    } catch (err) {
      const msg = String(err?.message || err);
      notifyWestModelUpdated(`⚠️ West load failed: ${msg}`);
      showTopLoadProgress({ title: "⚠️ West Model Load Failed", pct: 100, sub: msg, error: true });
      return null;
    } finally {
      westModelLoading = false;
    }
  }
  runtime.loadWestModelByKey = loadWestModelByKey;
  runtime.loadWestLocalNpz = loadWestLocalNpz;
  if (typeof window !== "undefined") {
    window.htLoadWestModel = loadWestModelByKey;
    window.htLoadWestLocalNpz = loadWestLocalNpz;
  }

  // A model picked on the start card or in Settings: Hair Trigger turns wait for it like for the boot model.
  async function selectHuggingFaceModelByKey(key, opts = {}) {
    const load = selectHuggingFaceModelByKeyNow(key, opts);
    if (key !== "tiny" && key !== "custom" && typeof coordinator.setModelLoading === "function") {
      const label = key === "smolvlm"
        ? "SmolVLM 256M Instruct"
        : (key === "ht" ? "Hair Trigger Lily 85M" : "the selected model");
      coordinator.setModelLoading(load, label);
    }
    return await load;
  }

  async function selectHuggingFaceModelByKeyNow(key, { skipConfirm16b = false } = {}) {
    if (hfDownloading && activeHfAbort) {
      try { activeHfAbort.abort(); } catch {}
      hfDownloading = false;
      hfDownloadPromise = null;
    }
    if (key === "smolvlm") return await streamSmolVlm256M();
    if (key === "ht") return await streamHairTriggerLily();
    if (key === "1.6b") return await streamHuggingFace16B({ skipConfirm: skipConfirm16b });
    if (key === "gen1") return await streamHuggingFaceGen1();
    if (key === "84m") return await streamHuggingFace84M({ forceRedownload: engine.checkpointName === "gen1_baseline_84m.npz" });
    if (key === "custom") return await promptAndStreamCustomHf();
    if (dynamicHfModels.has(key)) {
      const m = dynamicHfModels.get(key);
      return await streamHuggingFaceUrl(m.url, m.filename, key);
    }
    if (key === "tiny") {
      return await activateMiniLily187M();
    }
    return null;
  }

  async function streamHuggingFace84M({ forceRedownload = false } = {}) {
    if (hfDownloading && hfDownloadPromise) return hfDownloadPromise;
    const hfBtn = document.getElementById("kw-load-hf-84m");
    if (!forceRedownload && !engine.isBootstrap && engine.checkpointName !== "gen1_baseline_84m.npz" && engine.paramCount >= 80_000_000 && engine.paramCount <= 90_000_000 && engine.spec?.L >= 512) {
      if (hfBtn) hfBtn.textContent = "✓ 85.2M Gen-2 Sawtooth Active";
      syncLiveHfSelectUi("84m");
      updateHudPill();
      syncMenuTriggerBadge();
      return { parameters: engine.paramCount, cached: true };
    }

    // 1. Pre-Download Procedural Memory Guard BEFORE fetching a single byte from Hugging Face!
    const memCheck = assessBrowserMemory({
      gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0,
    });
    const neededGb = (HF_GOLDEN_84M_BYTES * 2.4) / (1024 ** 3);
    if (typeof window !== "undefined" && typeof window.confirm === "function") {
      if (memCheck.lowMemory || (memCheck.heapFreeGb !== null && neededGb > memCheck.heapFreeGb)) {
        const proceed = window.confirm(
          `⚠️ PRE-DOWNLOAD MEMORY GUARD: ${memCheck.summary}.\n\n` +
          `Downloading and unpacking Golden Lily 84.29M (337 MB) requires ~${neededGb.toFixed(2)} GB of working browser RAM (8 GB+ device memory recommended). ` +
          `Cancel now to download 0 MB and stay safely on the 1.87M scratch model.\n\n` +
          `Download 337 MB anyway?`,
        );
        if (!proceed) {
          updateHudPill();
          syncMenuTriggerBadge();
          return null;
        }
      }
    }

    hfDownloading = true;
    const origTxt = "Load 84.29M (Hugging Face)";
    if (hfBtn) {
      hfBtn.disabled = true;
      hfBtn.style.opacity = "0.78";
    }
    const startBtn84 = document.getElementById("kw-start-84m-btn");
    hfDownloadPromise = (async () => {
      try {
        // 2. Check local IndexedDB cache first so repeat visits activate 84.29M in ~1s with 0 MB re-downloaded!
        if (!forceRedownload) {
          const cached = await loadCheckpointFromIdb(({ loaded, total }) => {
            if (loaded % 12 === 0 || loaded === total) {
              updateHudPill(`Restoring cached 84M (${loaded}/${total})…`);
              syncMenuTriggerBadge(`File · ${Math.round((100 * loaded) / Math.max(1, total))}%`);
            }
          }).catch(() => null);
          if (
            cached?.tensors?.["embed0.Em"] &&
            Number(cached?.shapes?.["posenc0.P"]?.[0] || 0) >= 512 &&
            (cached.meta?.checkpointName === "golden_lily_84m_v1.npz" || cached.meta?.checkpointName === "gen2_sawtooth_85m.npz")
          ) {
            const info = await engine.hotSwapTensors(
              cached.tensors,
              cached.shapes,
              cached.meta?.checkpointName || "golden_lily_84m_v1.npz",
            );
            updateHudPill();
            syncMenuTriggerBadge();
            broadcastSseNamed("mech", engine.getMechInterp());
            broadcastSseNamed("game", coordinator.getState());
            try {
              const ctIframe = document.getElementById("ct-frame") || document.getElementById("ct-iframe");
              ctIframe?.contentWindow?.postMessage({ type: "kindera-checkpoint-swapped", checkpointName: "golden_lily_84m_v1.npz", parameters: info.parameters }, "*");
              window.dispatchEvent(new CustomEvent("kindera-checkpoint-swapped", { detail: info }));
            } catch {}
            if (hfBtn) hfBtn.textContent = "✓ 85.2M Gen-2 Sawtooth Active";
            syncLiveHfSelectUi("84m");
            if (startBtn84) startBtn84.textContent = "▶ Enter Hair Trigger (85.2M Ready)";
            return info;
          }
        }

        // 3. Stream from Hugging Face CDN via 24 MB local disk shard cache + prominent top progress bar!
        updateHudPill("Connecting to Hugging Face (85.2M)…");
        syncMenuTriggerBadge("File · 0%");
        if (hfBtn) hfBtn.textContent = "Streaming 85.2M (0%)…";
        const blob = await streamBlobChunked(
          HF_GOLDEN_84M_URL,
          HF_GOLDEN_84M_BYTES,
          (pct, received, totalBytes) => {
            const mb = (received / (1024 * 1024)).toFixed(0);
            const totMb = (totalBytes / (1024 * 1024)).toFixed(0);
            updateHudPill(`Streaming 85.2M: ${pct}% (${mb}/${totMb} MB)…`);
            syncMenuTriggerBadge(`File · ${pct}%`);
            if (hfBtn) hfBtn.textContent = `Streaming 85.2M (${pct}%)…`;
            if (startBtn84) startBtn84.textContent = `⬇ Streaming 85.2M (${pct}%)…`;
          },
          { label: "Gen-2 Sawtooth 85.2M", forceRedownload },
        );
        if (hfBtn) hfBtn.textContent = "Unpacking 85.2M tensors…";
        syncMenuTriggerBadge("File · Unpacking");
        showTopLoadProgress({
          title: "🧠 Unpacking Gen-2 Sawtooth 85.2M Tensors…",
          pct: 98,
          sub: engine.gpu ? "Uploading tensors to WebGPU…" : "Preparing CPU-f32 tensors…",
        });
        const loaded = await loadNpzBlobIntoRuntime(blob, "gen2_sawtooth_85m.npz", true, { skipMemoryConfirm: true });
        showTopLoadProgress({
          title: "✓ Gen-2 Sawtooth 85.2M Active",
          pct: 100,
          sub: loaded ? `${(loaded.parameters / 1e6).toFixed(2)}M params · ${engine.gpu ? "WebGPU" : "CPU-f32"}` : "Ready",
          done: true,
        });
        syncMenuTriggerBadge();
        if (loaded) syncLiveHfSelectUi("84m");
        if (hfBtn) hfBtn.textContent = loaded ? "✓ 85.2M Gen-2 Sawtooth Active" : origTxt;
        if (startBtn84 && loaded) startBtn84.textContent = "▶ Enter Hair Trigger (85.2M Ready)";
        return loaded;
      } catch (err) {
        console.error("HF 84M download failed:", err);
        updateHudPill(`HF load failed: ${err?.message || err}`);
        syncMenuTriggerBadge();
        if (hfBtn) hfBtn.textContent = origTxt;
        return null;
      } finally {
        hfDownloading = false;
        hfDownloadPromise = null;
        if (hfBtn) {
          hfBtn.disabled = false;
          hfBtn.style.opacity = "1";
        }
      }
    })();
    return hfDownloadPromise;
  }

  runtime.streamHuggingFace84M = streamHuggingFace84M;
  runtime.streamHuggingFaceGen1 = streamHuggingFaceGen1;
  runtime.streamHuggingFace16B = streamHuggingFace16B;
  runtime.selectHuggingFaceModelByKey = selectHuggingFaceModelByKey;

  // 4. Mount top-bar Pure-Browser Checkpoint Pill + Procedural Memory-Aware Start Card (top-level page only)!
  // The default boot downloads ~513 MB and no turn is played until it is in, so a first visitor saw a still board.
  // This button plays at once with what is already on the page: the scripted reference player and the bootstrap
  // Mini-Lily, each labelled as such in the game. The model can still be loaded later from Settings.
  let releaseBootGate = null;
  let quickGameChosen = false;
  const quickGameBtns = [];
  const makeQuickGameBtn = (id, css) => {
    const b = document.createElement("button");
    b.id = id;
    b.type = "button";
    b.innerHTML = `▶ Quick game, no download<span style="display:block;margin-top:3px;font-size:11px;font-weight:500;opacity:0.88">Simple scripted players, no AI model</span>`;
    b.style.cssText = [
      "cursor:pointer", "padding:12px 20px", "border-radius:10px", "border:1px solid #5eead4",
      "background:#0f766e", "color:#f0fdfa", "font:800 14px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace", css,
    ].join(";");
    quickGameBtns.push(b);
    return b;
  };
  const removeQuickGameBtns = () => { for (const b of quickGameBtns.splice(0)) b.remove(); };
  const playWithoutModel = () => {
    quickGameChosen = true;
    hfLoadSeq++;
    coordinator.skipModelLoading?.();
    try { activeHfAbort?.abort(); } catch {}
    hfDownloading = false;
    hfDownloadPromise = null;
    releaseBootGate?.();
    removeQuickGameBtns();
    const ban = document.getElementById("kw-top-progress-banner");
    if (ban) ban.style.display = "none";
    syncLiveHfSelectUi("tiny");
    updateHudPill();
    syncMenuTriggerBadge();
  };

  const mountCheckpointToolbar = () => {
    if (isScannerIframe || document.getElementById("kw-ckpt-bar") || !document.body) return;

    const memStatus = assessBrowserMemory({
      gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0,
    });

    const playOverlay = document.getElementById("yt-play-overlay");
    if (playOverlay && !document.getElementById("kw-compute-card")) {
      // Always unhide `#yt-play-overlay` in the browser WebGPU build so the `< 8 GB` memory check runs even when booting directly into `?g=ht` or any `?g=<mode>`!
      playOverlay.classList.remove("hidden");
      const oldBtn = document.getElementById("yt-play-btn");
      if (oldBtn) oldBtn.style.display = "none";
      const card = document.createElement("div");
      card.id = "kw-compute-card";

      // The engine's GPU lives in the LLM worker, so `engine.gpu` on this (main-thread) copy is always null: asking only it
      // made every browser look GPU-less, which silently picked the 1.87M Mini-Lily as the start-card default.
      const hasWebGpu = Boolean(engine.gpu || engine._workerHasGpu || (typeof navigator !== "undefined" && navigator.gpu));
      const dismissStartOverlay = () => {
        playOverlay.classList.add("hidden", "dismissed");
        playOverlay.style.display = "none";
        if (oldBtn) {
          try { oldBtn.click(); } catch {}
        }
        // Fallback if 3D WebGL module could not mount its click listener in a GPU-less headless browser:
        setTimeout(() => {
          if (window.__HT_HEADLESS_NO_WEBGL__ && !coordinator._autoPlayEnabled && coordinator.activeMode !== "chat") {
            coordinator.setAutoPlay(true);
          }
        }, 60);
      };

      if (memStatus.lowMemory) {
        // LOUD warning ONLY when procedural check detects < 8 GB RAM or constrained browser heap!
        card.style.cssText = [
          "display:flex", "flex-direction:column", "align-items:center", "gap:12px",
          "max-width:460px", "margin:16px", "padding:22px 24px", "border-radius:14px",
          "background:rgba(24,10,12,0.95)", "border:2px solid #f59e0b",
          "box-shadow:0 12px 36px rgba(0,0,0,0.78), 0 0 28px rgba(245,158,11,0.28)",
          "backdrop-filter:blur(10px)", "text-align:center",
          "font:500 12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace", "color:#fef3c7",
        ].join(";");
        card.innerHTML = `
          <div style="font-size:12px;font-weight:800;letter-spacing:0.06em;text-transform:uppercase;color:#fbbf24">
            ⚠️ Low Memory Detected (&lt; 8 GB Recommended)
          </div>
          <div style="font-size:12px;color:#fde68a;background:rgba(120,53,15,0.45);border:1px solid rgba(251,191,36,0.45);padding:8px 12px;border-radius:8px;width:100%">
            <b>Detected:</b> ${memStatus.summary}<br/>
            ${want84mDeepLink
              ? "Auto-downloading the <b>337 MB (84.29M)</b> Hugging Face checkpoint was <b>blocked</b> to prevent running out of memory on this device. Do not use this if you do not have sufficient memory (8 GB+ RAM recommended)."
              : "Do not use this if you do not have sufficient memory (8 GB+ RAM recommended)."}
          </div>
          <button id="kw-start-btn" type="button" style="cursor:pointer;width:100%;padding:11px 18px;border-radius:10px;border:1px solid rgba(251,191,36,0.65);background:rgba(146,64,14,0.65);color:#fef3c7;font:700 12.5px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace">
            ▶ Continue Safely with 1.87M Lightweight Model (0 MB)
          </button>
          ${(isXrHeadsetBrowser || (typeof navigator !== "undefined" && "xr" in navigator)) ? `
          <button id="kw-start-vr-btn" type="button" style="cursor:pointer;width:100%;padding:12px 18px;border-radius:10px;border:1.5px solid rgba(216,180,254,0.92);background:linear-gradient(135deg,rgba(88,28,135,0.92),rgba(30,58,138,0.92));color:#faf5ff;font:700 13px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace">
            🥽 Enter Full 360° Meta Quest VR (0 MB Fast Mode)
          </button>` : ""}
          ${want84mDeepLink ? `
          <button id="kw-start-84m-override" type="button" style="cursor:pointer;width:100%;padding:7px 14px;border-radius:8px;border:1px solid rgba(248,113,113,0.45);background:rgba(69,10,10,0.55);color:#fecaca;font:600 11px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace">
            Attempt 84.29M Download Anyway (337 MB · May Crash Low-RAM Tab)
          </button>` : ""}
        `;
      } else {
        // Calm, native dark-teal Kindera card when >= 8 GB memory is available!
        card.style.cssText = [
          "display:flex", "flex-direction:column", "align-items:center", "gap:11px",
          "max-width:445px", "margin:16px", "padding:20px 24px", "border-radius:14px",
          "background:rgba(7,16,24,0.90)", "border:1px solid rgba(45,212,191,0.38)",
          "box-shadow:0 14px 36px rgba(0,0,0,0.65)",
          "backdrop-filter:blur(10px)", "text-align:center",
          "font:500 12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace", "color:#cbd5e1",
        ].join(";");
        const logoSrc = new URL("./logo.png", window.location.href).href;
        const brandHeaderHtml = `
          <div style="display:flex;align-items:center;gap:11px;margin-bottom:3px">
            <img src="${logoSrc}" width="40" height="40" alt="Hair Trigger" style="border-radius:9px;flex-shrink:0;box-shadow:0 2px 10px rgba(0,0,0,0.5)" />
            <div style="text-align:left">
              <div style="font-size:17px;font-weight:800;letter-spacing:0.16em;color:#ecfeff;line-height:1.1">HAIR TRIGGER</div>
              <div style="font-size:9.5px;font-weight:600;letter-spacing:0.08em;color:#5eead4;margin-top:2px">3D SEL BALLISTICS · RED HOTLINE · WEBGPU AI</div>
            </div>
          </div>
        `;
        const explicitUrlModel = Boolean(rawModelParam);
        const explicitGen2 = /^(gen2|sawtooth)$/i.test(rawModelParam);
        const defaultTier = want16bDeepLink
          ? "1.6b"
          : (explicitGen2
              ? "84m"
              : (wantGen1DeepLink
                  ? "gen1"
                  : (explicitHtParam
                      ? "ht"
                      : ((wantSmolVlmDeepLink && (hasWebGpu || explicitUrlModel)) ? "smolvlm" : "tiny"))));
        const tierButtonLabel = (tier) => {
          if (tier === "1.6b") return "⬇ Download & Enter Hair Trigger (1.61B · 3.22 GB)";
          if (tier === "smolvlm") return "⬇ Download & Enter Hair Trigger (SmolVLM 256M · hf2sel)";
          if (tier === "ht") return "⬇ Download & Enter Hair Trigger (Lily 85M · 338 MB)";
          if (tier === "gen1") return "⬇ Download & Enter Hair Trigger (84.3M Gen-1)";
          if (tier === "84m") {
            const ready = !engine.isBootstrap && engine.paramCount >= 80_000_000 && engine.paramCount <= 90_000_000;
            return ready ? "▶ Enter Hair Trigger (85.2M Ready)" : "⬇ Download & Enter Hair Trigger (85.2M · 338 MB)";
          }
          if (tier === "custom") return "▶ Enter Hair Trigger & Pick Hugging Face Repo…";
          return "▶ Enter Hair Trigger (1.87M Instant · 0 MB)";
        };
        const noWebGpuNoticeHtml = !hasWebGpu ? `
          <div style="font-size:11px;color:#fde68a;background:rgba(120,53,15,0.42);border:1px solid rgba(251,191,36,0.48);padding:7px 10px;border-radius:8px;width:100%;text-align:left">
            <b>⚠️ No WebGPU detected (CPU-f32 mode):</b> Defaulted to the <b>1.87M Instant Model</b> so CPU tabs stay fast. You can still select <b>SmolVLM 256M</b> or <b>Lily 85M</b> below.
          </div>
        ` : "";
        const modelSelectorHtml = `
          <details ${!hasWebGpu ? "open" : ""} style="width:100%;text-align:left;background:rgba(15,23,42,0.72);border:1px solid rgba(94,234,212,0.24);padding:7px 10px;border-radius:9px">
            <summary style="cursor:pointer;font-size:10.5px;font-weight:700;letter-spacing:0.05em;color:#5eead4;user-select:none">
              ⚙️ Model Selection (also inside ⚙️ Settings)
            </summary>
            <div style="margin-top:6px">
              <select id="kw-model-tier-select" style="width:100%;padding:6px 8px;border-radius:6px;background:rgba(7,13,20,0.95);border:1px solid rgba(148,163,184,0.35);color:#f1f5f9;font:600 11.2px ui-monospace,SFMono-Regular,Menlo,monospace;cursor:pointer">
                <option value="smolvlm" ${defaultTier === "smolvlm" ? "selected" : ""}>🧬 SmolVLM 256M Instruct (Apache-2.0 · hf2sel Default · Universal System Prompt)</option>
                <option value="ht" ${defaultTier === "ht" ? "selected" : ""}>🎯 Hair Trigger Lily 85M (SFT v4 · 338 MB · raw board fine-tune)</option>
                <option value="gen1" ${defaultTier === "gen1" ? "selected" : ""}>🕰️ 84.3M Gen-1 Baseline (Fluent English)</option>
                <option value="84m" ${defaultTier === "84m" ? "selected" : ""}>⚡ 85.2M Gen-2 Sawtooth (338 MB · 512 ctx · Experimental)</option>
                <option value="1.6b" ${defaultTier === "1.6b" ? "selected" : ""}>👑 1.61B Biggest-Lily Top-of-the-Line (3.22 GB fp16)</option>
                <option value="tiny" ${defaultTier === "tiny" ? "selected" : ""}>🪶 1.87M Instant Scratch Model (0 MB · Fast CPU/Offline)</option>
                <option value="custom">🔗 Custom Hugging Face Repo / .npz URL…</option>
              </select>
            </div>
          </details>
        `;
        card.innerHTML = (want84mDeepLink || want16bDeepLink || wantGen1DeepLink) ? `
          ${brandHeaderHtml}
          ${noWebGpuNoticeHtml}
          ${modelSelectorHtml}
          <div id="kw-84m-boot-status" style="font-size:11.5px;font-weight:700;color:#fde68a;background:rgba(15,23,42,0.75);border:1px solid rgba(251,191,36,0.45);padding:8px 12px;border-radius:8px;width:100%">
            ${defaultTier === "tiny"
              ? "🪶 1.87M Instant Model ready (0 MB · recommended for CPU-only browsers)"
              : (want16bDeepLink
                ? "👑 One click enters & streams 1.61B Biggest-Lily (3.22 GB fp16)"
                : (defaultTier === "smolvlm"
                  ? "🧬 SmolVLM 256M Instruct streams via hf2sel (~513 MB BF16, cached locally) with the universal gameplay system prompt"
                  : (defaultTier === "ht"
                    ? "🎯 Hair Trigger Lily 85M (338 MB) loads now; turns wait until it is ready"
                    : "⚡ One click enters immediately & streams 85.2M Gen-2 (338 MB)")))}
          </div>
          <button id="kw-start-84m-btn" type="button" style="cursor:pointer;width:100%;padding:12px 18px;border-radius:10px;border:1px solid rgba(251,191,36,0.78);background:linear-gradient(180deg,rgba(180,83,9,0.52) 0%,rgba(15,118,110,0.42) 100%);color:#fef3c7;font:700 13px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:0.01em">
            ${tierButtonLabel(defaultTier)}
          </button>
          ${(isXrHeadsetBrowser || (typeof navigator !== "undefined" && "xr" in navigator)) ? `
          <button id="kw-start-vr-btn" type="button" style="cursor:pointer;width:100%;padding:11px 18px;border-radius:10px;border:1.5px solid rgba(216,180,254,0.92);background:linear-gradient(135deg,rgba(88,28,135,0.88),rgba(30,58,138,0.88));color:#faf5ff;font:700 12.5px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace">
            🥽 Enter Full 360° Meta Quest VR (0 MB Fast Mode)
          </button>` : ""}
          <div style="font-size:10.5px;color:#5eead4;opacity:0.9">
            Memory check passed (${memStatus.summary} · ${hasWebGpu ? "WebGPU ✓" : "CPU-f32"})
          </div>
        ` : `
          ${brandHeaderHtml}
          ${noWebGpuNoticeHtml}
          ${modelSelectorHtml}
          <button id="kw-start-btn" type="button" style="cursor:pointer;width:100%;padding:12px 18px;border-radius:10px;border:1px solid rgba(45,212,191,0.62);background:linear-gradient(180deg,rgba(13,148,136,0.42) 0%,rgba(15,118,110,0.32) 100%);color:#ecfeff;font:700 13.5px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:0.02em">
            ${tierButtonLabel(defaultTier)}
          </button>
          ${(isXrHeadsetBrowser || (typeof navigator !== "undefined" && "xr" in navigator)) ? `
          <button id="kw-start-vr-btn" type="button" style="cursor:pointer;width:100%;padding:12px 18px;border-radius:10px;border:1.5px solid rgba(216,180,254,0.92);background:linear-gradient(135deg,rgba(88,28,135,0.88),rgba(30,58,138,0.88));color:#faf5ff;font:700 13.5px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:0.02em">
            🥽 Enter Full 360° Meta Quest VR (0 MB Fast Mode)
          </button>` : ""}
          <div style="font-size:11px;color:#94a3b8">
            Choose <b>85.2M Gen-2</b> (338 MB) or optional <b>1.61B Biggest-Lily</b> (3.22 GB fp16) above, or switch anytime in <b>⚙️ Settings</b>.
          </div>
          <div style="font-size:10.2px;color:#5eead4;opacity:0.85">
            Memory check: ${memStatus.summary} · ${hasWebGpu ? "WebGPU ✓" : "CPU-f32"}
          </div>
        `;
      }

      playOverlay.appendChild(card);
      if (bootPlan.kind !== "tiny" && !memStatus.lowMemory) {
        // Two copies: first on the start card, and on the board once the card is gone (the game boot hides the card by itself).
        const onCard = makeQuickGameBtn("kw-quick-game", "width:100%");
        const onBoard = makeQuickGameBtn("kw-quick-game-board", "position:fixed;top:140px;left:50%;transform:translateX(-50%);width:max-content;max-width:calc(100vw - 24px);z-index:2147483000;box-shadow:0 14px 36px rgba(0,0,0,0.7)");
        const firstChoice = card.querySelector("details") || card.querySelector("button");
        card.insertBefore(onCard, firstChoice);
        document.body.appendChild(onBoard);
        const showOne = () => { onBoard.style.display = playOverlay.classList.contains("hidden") ? "block" : "none"; };
        showOne();
        new MutationObserver(showOne).observe(playOverlay, { attributes: true, attributeFilter: ["class"] });
        for (const b of [onCard, onBoard]) {
          b.addEventListener("click", (ev) => {
            ev.stopPropagation();
            playWithoutModel();
            dismissStartOverlay();
          });
        }
      }
      // CRITICAL: Never let clicks, pointerdowns, or keystrokes on `<select id="kw-model-tier-select">` or inside `#kw-compute-card`
      // bubble up to `#yt-play-overlay` (`handleYoutubePlayStart`), which would prematurely hide the card and steal focus to `#zork-hint`!
      for (const evtName of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart", "keydown"]) {
        card.addEventListener(evtName, (ev) => ev.stopPropagation());
      }
      // Prevent clicking the backdrop around the card on `?model=84m` from bypassing the selected model tier!
      const launchSelectedTier = () => {
        const tier = document.getElementById("kw-model-tier-select")?.value || activeHfTierKey;
        void selectHuggingFaceModelByKey(tier, { skipConfirm16b: true });
      };
      document.getElementById("kw-model-tier-select")?.addEventListener("change", (ev) => {
        const tier = ev.target.value;
        if (tier === "custom") {
          syncLiveHfSelectUi(activeHfTierKey);
          void openCustomHfModal();
          return;
        }
        syncLiveHfSelectUi(tier);
        const st = document.getElementById("kw-84m-boot-status");
        const sb = document.getElementById("kw-start-84m-btn") || document.getElementById("kw-start-btn");
        if (tier === "1.6b") {
          if (st) st.textContent = "👑 Optional 1.61B Biggest-Lily selected (3.22 GB fp16 · enters & streams on click)";
          if (sb) sb.textContent = "⬇ Download & Enter Hair Trigger (1.61B · 3.22 GB)";
        } else if (tier === "smolvlm") {
          if (st) st.textContent = "🧬 SmolVLM 256M Instruct selected (Apache-2.0 · streamed via hf2sel into fused WebGPU with the universal Hair Trigger Commander system prompt)";
          if (sb) sb.textContent = "⬇ Download & Enter Hair Trigger (SmolVLM 256M · hf2sel)";
        } else if (tier === "ht") {
          if (st) st.textContent = "🎯 Hair Trigger Lily 85M selected (fine-tuned to play: reads the board, writes a reason and an order). Trained BEFORE the population rules (cities, unit cap, unrest) and the tank-loss rules (tanks destroyed in ground combat and by close missile hits): it has never seen the units= / unrest= fields, and its training games never lost a tank.";
          if (sb) sb.textContent = "⬇ Download & Enter Hair Trigger (Lily 85M · 338 MB)";
        } else if (tier === "gen1") {
          if (st) st.textContent = "🕰️ 84.3M Gen-1 Baseline (v1.0-gen1 · 128 ctx) selected";
          if (sb) sb.textContent = "⬇ Download & Enter Hair Trigger (84.3M Gen-1)";
        } else if (tier === "84m") {
          if (st) st.textContent = hasWebGpu ? "⚡ 85.2M Gen-2 Sawtooth selected (338 MB · 512 ctx)" : "⚠️ 85.2M Gen-2 on CPU-f32 (~2–3s/turn without WebGPU)";
          if (sb) sb.textContent = "⬇ Download & Enter Hair Trigger (85.2M · 338 MB)";
        } else if (tier === "custom") {
          if (st) st.textContent = "🔗 Custom Hugging Face repo or .npz URL (prompts on click)";
          if (sb) sb.textContent = "▶ Enter Hair Trigger & Pick Hugging Face Repo…";
        } else {
          if (st) st.textContent = "🪶 1.87M Instant Scratch Model selected (0 MB · fast on CPU & GPU)";
          if (sb) sb.textContent = "▶ Enter Hair Trigger (1.87M Instant · 0 MB)";
        }
      });
      if ((want84mDeepLink || want16bDeepLink) && !memStatus.lowMemory) {
        playOverlay.addEventListener("click", (ev) => {
          if (ev.target === playOverlay) {
            ev.stopPropagation();
            dismissStartOverlay();
            launchSelectedTier();
          }
        }, { capture: true });
      }
      document.getElementById("kw-start-btn")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        dismissStartOverlay();
        launchSelectedTier();
      });
      document.getElementById("kw-start-vr-btn")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        dismissStartOverlay();
        launchSelectedTier();
        if (typeof window.toggleMetaQuestVR === "function") {
          window.toggleMetaQuestVR().catch((e) => console.warn("[quest-xr]", e));
        }
      });
      document.getElementById("kw-start-84m-btn")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        dismissStartOverlay();
        launchSelectedTier();
      });
      document.getElementById("kw-start-84m-override")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        dismissStartOverlay();
        void streamHuggingFace84M();
      });
    }

    // Tucked-away compact top-left File Menu (`File ▾`) — calm monochrome slate, zero cross-pane overflow
    // Docked inside `⚙️ Settings` (`#ht-settings-model-slot`) so the top bar & 3D viewport stay completely uncluttered!
    const bar = document.createElement("div");
    bar.id = "kw-ckpt-bar";
    bar.style.cssText = [
      "position:relative", "width:100%", "z-index:125",
      "font:600 11px ui-monospace,SFMono-Regular,Menlo,monospace",
      "color:#cbd5e1", "user-select:none",
    ].join(";");
    const pillLogoSrc = new URL("./logo.png", window.location.href).href;
    const itemCss = [
      "display:flex", "align-items:center", "justify-content:space-between", "width:100%",
      "padding:6px 10px", "border:0", "border-radius:6px", "background:transparent",
      "color:#dbe4ee", "font:600 11px ui-monospace,SFMono-Regular,Menlo,monospace",
      "text-align:left", "cursor:pointer",
    ].join(";");
    try {
      const savedRefMute = window.localStorage?.getItem("kindera_mute_referee");
      if (savedRefMute !== null) coordinator.refereeMuted = savedRefMute === "1";
    } catch {}
    const refMuteLabel = () => (coordinator.refereeMuted ? "🔇 Referee Voice: OFF" : "🔊 Referee Voice: ON");
    bar.innerHTML = `
      <div style="display:flex;align-items:center;gap:6px;width:100%">
        <select id="kw-live-hf-select" aria-label="Select Hugging Face Model" title="Hot-swap live between SmolVLM-256M-Instruct (hf2sel default), Hair Trigger Lily 85M, Gen-2 85.2M, Biggest-Lily 1.61B, or any custom HF repo" style="flex:1;min-width:0;padding:5px 8px;border-radius:7px;background:rgba(15,23,36,0.95);border:1px solid rgba(94,234,212,0.42);color:#e2e8f0;font:600 11px ui-monospace,SFMono-Regular,Menlo,monospace;cursor:pointer">
          <option value="smolvlm" ${activeHfTierKey === "smolvlm" ? "selected" : ""}>🧬 SmolVLM 256M Instruct (Apache-2.0 · hf2sel Default)</option>
          <option value="ht" ${activeHfTierKey === "ht" ? "selected" : ""}>🎯 Hair Trigger Lily 85M (SFT v4 · raw board fine-tune)</option>
          <option value="84m" ${activeHfTierKey === "84m" ? "selected" : ""}>🤗 Gen-2 Sawtooth 85.2M</option>
          <option value="gen1" ${activeHfTierKey === "gen1" ? "selected" : ""}>🕰️ Gen-1 Baseline 84.3M</option>
          <option value="1.6b" ${activeHfTierKey === "1.6b" ? "selected" : ""}>👑 Biggest-Lily 1.61B</option>
          <option value="tiny" ${activeHfTierKey === "tiny" ? "selected" : ""}>🪶 Mini-Lily 1.87M</option>
          <option value="custom">🔗 Custom HF Repo…</option>
          <optgroup label="Files & tools">
            <option value="__local">📂 Load a .npz file from this computer…</option>
            <option value="__save">💾 Save current weights as .npz</option>
            <option value="__swarm">🌐 Connect DiLoCo swarm…</option>
          </optgroup>
        </select>
        <button id="kw-file-trigger" type="button" aria-hidden="true" tabindex="-1" aria-haspopup="menu" aria-expanded="false" title="Load / Save local .npz checkpoint or connect DiLoCo Swarm" style="display:none !important;align-items:center;gap:5px;padding:5px 8px;border-radius:7px;background:rgba(15,23,36,0.95);border:1px solid ${memStatus.lowMemory ? "rgba(217,119,6,0.65)" : "rgba(148,163,184,0.32)"};color:#e2e8f0;font:600 10.5px ui-monospace,SFMono-Regular,Menlo,monospace;cursor:pointer;flex-shrink:0">
          <img src="${pillLogoSrc}" width="14" height="14" alt="" style="border-radius:3px;flex-shrink:0" />
          <span id="kw-menu-summary">File</span>
          <span style="opacity:0.6;font-size:9px">▾</span>
        </button>
      </div>
      <div id="kw-file-menu" role="menu" style="display:none;position:fixed;top:64px;left:14px;width:316px;max-width:calc(100vw - 20px);max-height:calc(100vh - 24px);overflow-y:auto;padding:6px;border-radius:10px;background:rgba(8,13,20,0.98);border:1.5px solid rgba(94,234,212,0.52);box-shadow:0 18px 44px rgba(0,0,0,0.90);backdrop-filter:blur(14px);z-index:2147483200;font:600 11px ui-monospace,SFMono-Regular,Menlo,monospace;color:#cbd5e1;user-select:none">
        <div id="kw-ckpt-label" style="padding:5px 8px 7px;margin-bottom:4px;border-bottom:1px solid rgba(148,163,184,0.16);font-size:10.5px;line-height:1.38;color:#94a3b8;word-break:break-word">Initializing…</div>
        ${memStatus.lowMemory ? `<div style="padding:4px 8px 6px;margin-bottom:4px;border-radius:5px;background:rgba(120,53,15,0.35);color:#fcd34d;font-size:10px">Low RAM detected (&lt;8 GB: ${memStatus.summary})</div>` : ""}
        <button id="kw-load-hf-84m" type="button" role="menuitem" style="${itemCss}" title="Stream Gen-2 Sawtooth 85.2M (main, 338 MB float32 .npz, 512 ctx) from Hugging Face">⚡ Load 85.2M Gen-2 (Hugging Face)</button>
        <button id="kw-load-hf-gen1" type="button" role="menuitem" style="${itemCss}" title="Stream Gen-1 Baseline 84.3M (v1.0-gen1 tag, 337 MB float32 .npz, 128 ctx) from Hugging Face for A/B progress comparison">🕰️ Load 84.3M Gen-1 Baseline (v1.0-gen1)</button>
        <button id="kw-load-hf-16b" type="button" role="menuitem" style="${itemCss};color:#fde68a" title="Optional top-of-the-line 1.61B Biggest-Lily (3.22 GB fp16 .npz, 14L×3072d, 512 ctx) streamed from Hugging Face directly into WebGPU fp16">👑 Load 1.61B Biggest-Lily (HF · 3.22 GB)</button>
        <button id="kw-load-mini-187m" type="button" role="menuitem" style="${itemCss};color:#a7f3d0" title="Switch immediately to Mini-Lily 1.87M (4L×128d Selection Calculus weights, 0 MB download)">🪶 Load 1.87M Mini-Lily (Instant · 0 MB)</button>
        <button id="kw-load-hf-custom" type="button" role="menuitem" style="${itemCss}" title="Stream any Hugging Face owner/repo or direct .npz URL">🔗 Load Custom Hugging Face Repo…</button>
        <label role="menuitem" style="${itemCss}" title="Load or drag-and-drop any local .npz checkpoint into WebGPU + IndexedDB">
          <span>📂 Load Local .npz…</span>
          <input id="kw-ckpt-input" type="file" accept=".npz" style="display:none" />
        </label>
        <button id="kw-ckpt-export" type="button" role="menuitem" style="${itemCss}" title="Download current weights (including live ΔW &amp; Sleep Consolidations) as a .npz checkpoint">💾 Save Checkpoint (.npz)</button>
        <div style="height:1px;margin:4px 2px;background:rgba(148,163,184,0.16)"></div>
        <button id="kw-diloco-swarm" type="button" role="menuitem" style="${itemCss}" title="Connect to a private or known DiLoCo WebSocket hub (no default public address)">🌐 Connect DiLoCo Swarm…</button>
      </div>
    `;
    document.body.appendChild(bar);
    // One control: the model dropdown. Its status line (what is loaded / loading) is the old menu label, moved here.
    {
      const lbl = document.getElementById("kw-ckpt-label");
      if (lbl) {
        lbl.style.cssText = "padding:4px 2px 0;margin:0;border:0;font-size:10.5px;line-height:1.38;color:#94a3b8;word-break:break-word";
        bar.appendChild(lbl);
      }
    }
    const fileMenu = document.getElementById("kw-file-menu");
    // Portal `#kw-file-menu` directly onto `document.body` so `#ht-settings-popup`'s `overflow-y:auto` and `backdrop-filter` NEVER clip or obscure it!
    if (fileMenu && fileMenu.parentElement !== document.body) {
      document.body.appendChild(fileMenu);
    }
    const syncCkptBarDocking = () => {
      const settingsSlot = document.getElementById("ht-settings-model-slot");
      const localModelWrap = document.getElementById("ht-local-model-wrap");
      if (localModelWrap) localModelWrap.style.display = "none";
      if (settingsSlot) {
        if (bar.parentElement !== settingsSlot) {
          settingsSlot.appendChild(bar);
        }
      } else if (bar.parentElement !== document.body) {
        bar.style.display = "none";
        document.body.appendChild(bar);
      }
    };
    syncCkptBarDocking();
    setTimeout(syncCkptBarDocking, 60);
    updateHudPill();
    syncMenuTriggerBadge();

    const fileTrig = document.getElementById("kw-file-trigger");
    const positionFloatingFileMenu = () => {
      if (!fileMenu || !fileTrig) return;
      const anchorRect = (bar.getBoundingClientRect().width > 40 ? bar : fileTrig).getBoundingClientRect();
      const trigRect = fileTrig.getBoundingClientRect();
      const vw = window.innerWidth || 1024;
      const vh = window.innerHeight || 768;
      const menuW = Math.min(316, vw - 20);
      fileMenu.style.width = `${menuW}px`;
      const leftPx = Math.max(10, Math.min(vw - menuW - 10, anchorRect.left));
      fileMenu.style.left = `${Math.round(leftPx)}px`;
      fileMenu.style.right = "auto";
      const spaceBelow = vh - trigRect.bottom - 12;
      const spaceAbove = trigRect.top - 12;
      if (spaceBelow >= 250 || spaceBelow >= spaceAbove) {
        fileMenu.style.top = `${Math.max(10, Math.round(trigRect.bottom + 6))}px`;
        fileMenu.style.bottom = "auto";
        fileMenu.style.maxHeight = `${Math.max(150, Math.round(spaceBelow))}px`;
      } else {
        fileMenu.style.bottom = `${Math.max(10, Math.round(vh - trigRect.top + 6))}px`;
        fileMenu.style.top = "auto";
        fileMenu.style.maxHeight = `${Math.max(150, Math.round(spaceAbove))}px`;
      }
    };
    const closeFileMenu = () => {
      if (fileMenu) fileMenu.style.display = "none";
      fileTrig?.setAttribute("aria-expanded", "false");
    };
    window.__closeKinderaFileMenu = closeFileMenu;
    for (const evtName of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart"]) {
      fileMenu?.addEventListener(evtName, (ev) => ev.stopPropagation());
    }
    fileTrig?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const open = fileMenu && fileMenu.style.display !== "block";
      if (fileMenu) {
        if (open) positionFloatingFileMenu();
        fileMenu.style.display = open ? "block" : "none";
      }
      fileTrig.setAttribute("aria-expanded", open ? "true" : "false");
    });
    fileMenu?.querySelectorAll("button, label").forEach((el) => {
      el.addEventListener("mouseenter", () => { el.style.background = "rgba(148,163,184,0.12)"; });
      el.addEventListener("mouseleave", () => { el.style.background = "transparent"; });
    });
    window.addEventListener("resize", () => {
      if (fileMenu && fileMenu.style.display === "block") positionFloatingFileMenu();
    });
    window.addEventListener("pointerdown", (ev) => {
      if (bar && !bar.contains(ev.target) && (!fileMenu || !fileMenu.contains(ev.target))) {
        closeFileMenu();
      }
    }, true);
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeFileMenu();
    });

    document.getElementById("kw-referee-voice-toggle")?.addEventListener("click", () => {
      const nextMuted = !coordinator.refereeMuted;
      coordinator.refereeMuted = nextMuted;
      try { window.localStorage?.setItem("kindera_mute_referee", nextMuted ? "1" : "0"); } catch {}
      if (typeof window.toggleRefereeVoice === "function") {
        window.toggleRefereeVoice(nextMuted);
      }
      const btn = document.getElementById("kw-referee-voice-toggle");
      if (btn) btn.textContent = refMuteLabel();
      closeFileMenu();
    });

    document.getElementById("kw-diloco-swarm")?.addEventListener("click", () => {
      closeFileMenu();
      if (swarmClient.connected) {
        if (window.confirm(`Connected to DiLoCo Swarm (${swarmClient.url}) on Round ${swarmClient.round} (${swarmClient.peersOnline} peers, ${swarmClient.rejectedPoisonCount} poisoned submissions blocked).\n\nDisconnect from swarm?`)) {
          swarmClient.disconnect();
        }
        return;
      }
      // Intentionally leave address completely blank — never expose or prefill any public hub address!
      const targetUrl = window.prompt(
        "Enter DiLoCo WebSocket Hub address (leave blank to cancel):",
        "",
      );
      if (targetUrl && targetUrl.trim()) {
        swarmClient.connect(targetUrl.trim());
      }
    });

    const hfBtn = document.getElementById("kw-load-hf-84m");
    hfBtn?.addEventListener("click", (ev) => {
      closeFileMenu();
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        document.getElementById("yt-play-btn")?.click();
      }
      void streamHuggingFace84M({ forceRedownload: Boolean(ev.shiftKey) });
    });

    const hf16Btn = document.getElementById("kw-load-hf-16b");
    hf16Btn?.addEventListener("click", () => {
      closeFileMenu();
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        document.getElementById("yt-play-btn")?.click();
      }
      void streamHuggingFace16B({ skipConfirm: false });
    });

    document.getElementById("kw-load-hf-gen1")?.addEventListener("click", () => {
      closeFileMenu();
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        document.getElementById("yt-play-btn")?.click();
      }
      void streamHuggingFaceGen1();
    });

    document.getElementById("kw-load-mini-187m")?.addEventListener("click", () => {
      closeFileMenu();
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        document.getElementById("yt-play-btn")?.click();
      }
      void activateMiniLily187M();
    });

    document.getElementById("kw-load-hf-custom")?.addEventListener("click", () => {
      closeFileMenu();
      void openCustomHfModal();
    });

    const voiceMutePill = document.getElementById("kw-voice-mute-pill");
    voiceMutePill?.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (typeof window.toggleLilyVoiceMute === "function") {
        window.toggleLilyVoiceMute();
      } else {
        const cur = window.__HT_EFFECTIVE_VOICE_VOLUME__ ?? 0.45;
        const nextMuted = cur > 0.03;
        window.__HT_EFFECTIVE_VOICE_VOLUME__ = nextMuted ? 0 : 0.45;
        if (nextMuted && window.speechSynthesis) {
          try { window.speechSynthesis.cancel(); } catch {}
        }
        voiceMutePill.textContent = nextMuted ? "🔇 Voice OFF" : "🔊 Voice ON";
        voiceMutePill.style.color = nextMuted ? "#fca5a5" : "#6ee7b7";
      }
    });

    const liveHfSel = document.getElementById("kw-live-hf-select");
    for (const evtName of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart", "keydown"]) {
      liveHfSel?.addEventListener(evtName, (ev) => ev.stopPropagation());
    }
    liveHfSel?.addEventListener("change", (ev) => {
      const nextKey = ev.target.value;
      if (nextKey === "__local" || nextKey === "__save" || nextKey === "__swarm") {
        syncLiveHfSelectUi(activeHfTierKey);
        const targetId = nextKey === "__local" ? "kw-ckpt-input" : (nextKey === "__save" ? "kw-ckpt-export" : "kw-diloco-swarm");
        document.getElementById(targetId)?.click();
        return;
      }
      if (nextKey === "__local_current") return;
      if (nextKey === "custom") {
        syncLiveHfSelectUi(activeHfTierKey);
        void openCustomHfModal();
        return;
      }
      const playOv = document.getElementById("yt-play-overlay");
      if (playOv && !playOv.classList.contains("hidden")) {
        syncLiveHfSelectUi(nextKey);
        const cardSel = document.getElementById("kw-model-tier-select");
        cardSel?.dispatchEvent(new Event("change"));
        return;
      }
      void selectHuggingFaceModelByKey(nextKey, { skipConfirm16b: false });
    });

    void discoverAuthorHuggingFaceModels("tjamescouch");

    const showLocalCheckpointOption = (name, info) => {
      const sel = document.getElementById("kw-live-hf-select");
      if (!sel || !info) return;
      let opt = Array.from(sel.options).find((o) => o.value === "__local_current");
      if (!opt) {
        opt = document.createElement("option");
        opt.value = "__local_current";
        sel.insertBefore(opt, sel.firstChild);
      }
      const mp = Number(info.parameters || 0);
      opt.textContent = `📂 ${name} · ${mp >= 1e9 ? (mp / 1e9).toFixed(2) + "B" : (mp / 1e6).toFixed(1) + "M"} (from this computer)`;
      sel.value = "__local_current";
    };
    const inp = document.getElementById("kw-ckpt-input");
    inp?.addEventListener("change", async (e) => {
      closeFileMenu();
      const f = e.target.files?.[0];
      if (f) {
        const info = await loadNpzBlobIntoRuntime(f, f.name, true);
        if (info) showLocalCheckpointOption(f.name, info);
      }
      if (inp) inp.value = "";
      syncMenuTriggerBadge();
    });

    document.getElementById("kw-ckpt-export")?.addEventListener("click", () => {
      closeFileMenu();
      const bytes = exportNpzBytes(engine.tensors, engine.shapes, { prefixP: true });
      const blob = new Blob([bytes], { type: "application/octet-stream" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = engine.checkpointName.replace(/\.npz$/i, "") + "_consolidated.npz";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    });

    // Full-window `.npz` drag-and-drop anywhere on the page!
    window.addEventListener("dragover", (e) => {
      if (Array.from(e.dataTransfer?.items || []).some((it) => it.kind === "file")) e.preventDefault();
    });
    window.addEventListener("drop", async (e) => {
      const f = Array.from(e.dataTransfer?.files || []).find((fl) => fl.name.toLowerCase().endsWith(".npz"));
      if (f) {
        e.preventDefault();
        const info = await loadNpzBlobIntoRuntime(f, f.name, true);
        if (info) showLocalCheckpointOption(f.name, info);
      }
    });
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountCheckpointToolbar);
  } else {
    mountCheckpointToolbar();
  }

  // 5. Load the boot model (see planDefaultModelBoot). While it loads, Hair Trigger turns wait (coordinator.setModelLoading),
  // so nothing is played by the scripted reference player / bootstrap Mini-Lily in the meantime. The start card does not
  // gate this: the default game boot hides it on its own, so waiting for an Enter click left the page on the bootstrap.
  if (bootPlan.kind !== "tiny" && typeof coordinator.setModelLoading === "function") {
    coordinator.setModelLoading(new Promise((resolve) => { releaseBootGate = resolve; }), bootPlan.label || "the model");
    if (quickGameChosen) playWithoutModel();
  }
  void (async () => {
    try {
      if (nativeShellApp()) {
        coordinator.setAutoPlay(false);
        await loadHairTriggerLilyFromNativeApp();
        if (!engine.isBootstrap) coordinator.setAutoPlay(true);
        return;
      }
      if (bootPlan.kind === "npz") {
        const urlParam = searchParams.get("npz");
        updateHudPill(`⏳ Fetching ${urlParam.split("/").pop()}…`);
        const r = await nativeFetch(urlParam);
        if (r.ok) {
          const blob = await r.blob();
          await loadNpzBlobIntoRuntime(blob, urlParam.split("/").pop() || "remote_lily.npz", true);
          return;
        }
      }
      if (wantGen1DeepLink) {
        await new Promise((r) => setTimeout(r, 800));
        const bootMem = assessBrowserMemory({ gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0 });
        if (!bootMem.lowMemory) {
          await streamHuggingFaceGen1();
          return;
        }
        updateHudPill("⚠️ Gen-1 auto-download paused (<8 GB RAM)");
        return;
      }
      if (want16bDeepLink) {
        await new Promise((r) => setTimeout(r, 450));
        const bootMem = assessBrowserMemory({ gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0 });
        if (!bootMem.lowMemory) {
          await streamHuggingFace16B({ skipConfirm: true });
          return;
        }
        updateHudPill("⚠️ 1.61B auto-download paused (<8 GB RAM)");
        return;
      }
      if (bootPlan.kind === "local-then-ht" || bootPlan.kind === "cache-only") {
        // Explicit local-NPZ / headset cache-only boot: IndexedDB or ./checkpoints/default.npz wins over the download.
        const cached = await loadCheckpointFromIdb(({ loaded, total }) => {
          if (loaded % 10 === 0 || loaded === total) updateHudPill(`⏳ Restoring IndexedDB (${loaded}/${total})…`);
        });
        if (cached && cached.tensors && cached.tensors["embed0.Em"]) {
          await engine.hotSwapTensors(cached.tensors, cached.shapes, cached.meta.checkpointName || "cached_lily.npz");
          updateHudPill();
          broadcastSseNamed("mech", engine.getMechInterp());
          broadcastSseNamed("game", coordinator.getState());
          return;
        }
      }
      if (bootPlan.kind === "local-then-smolvlm" || bootPlan.kind === "local-then-ht" || bootPlan.kind === "cache-only") {
        try {
          const defResp = await nativeFetch(new URL("./checkpoints/default.npz", window.location.href), { method: "GET" });
          if (defResp.ok && (defResp.headers.get("content-type") || "").indexOf("text/html") === -1) {
            const blob = await defResp.blob();
            if (blob.size > 1024) {
              await loadNpzBlobIntoRuntime(blob, "default.npz", true);
              return;
            }
          }
        } catch { /* no local ./checkpoints/default.npz: fall through to SmolVLM 256M Instruct (cached in 24 MB HF disk shards!) */ }
      }
      if (want84mDeepLink) {
        // Yield 800ms so the 3D terrain, ocean, skybox and start card get their first frames before the download starts.
        await new Promise((r) => setTimeout(r, 800));
        if (quickGameChosen) return;
        const bootMem = assessBrowserMemory({ gpuMaxBufferSize: engine.gpu?.device?.limits?.maxBufferSize || 0 });
        if (!bootMem.lowMemory) {
          const selTier = document.getElementById("kw-model-tier-select")?.value;
          if (explicitGen2Param || selTier === "84m") {
            await streamHuggingFace84M();
            return;
          }
          if (selTier === "gen1") {
            await streamHuggingFaceGen1();
            return;
          }
          if (explicitHtParam || selTier === "ht") {
            await streamHairTriggerLily();
            return;
          }
          await streamSmolVlm256M();
          return;
        }
        // On < 8 GB / mobile devices, halt auto-download before 1 byte is fetched so the tab never OOMs.
        updateHudPill("⚠️ Auto-download paused (<8 GB RAM): placeholder play, pick a model in ⚙️ Settings");
        return;
      }
    } catch (err) {
      if (nativeShellApp()) {
        const msg = String(err?.message || err);
        updateHudPill(`Hair Trigger Lily 85M did not load: ${msg}. No turns are played.`);
        showTopLoadProgress({
          title: "Hair Trigger Lily 85M did not load",
          pct: 100,
          sub: `${msg}. No placeholder orders are played.`,
          error: true,
        });
      }
      /* browser: stay on the bootstrap Mini-Lily until the user loads a model; its play is labelled as placeholder */
    } finally {
      // Native shells: if the real checkpoint is not loaded, keep the turn gate closed. Do not start scripted or bootstrap play.
      if (!(nativeShellApp() && engine.isBootstrap && !quickGameChosen)) releaseBootGate?.();
      removeQuickGameBtns();
    }
    updateHudPill();
    const westModelParam = (searchParams.get("west_model") || "").trim();
    if (westModelParam) {
      const normWest = /^(smollm|smollm2|135m)$/i.test(westModelParam)
        ? "smollm2_135m"
        : (/^(qwen|qwen2\.5|0\.5b)$/i.test(westModelParam)
            ? "qwen25_05b"
            : (/^(ht|lily-ht)$/i.test(westModelParam)
                ? "ht"
                : (/^(smolvlm|vlm)$/i.test(westModelParam) ? "smolvlm" : null)));
      if (normWest) void loadWestModelByKey(normWest);
      else if (westModelParam.includes("/")) void loadWestModelByKey("custom", { customRepo: westModelParam });
    }
  })();

  return runtime;
}

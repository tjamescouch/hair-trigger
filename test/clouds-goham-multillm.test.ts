import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const arenaUrl = pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href;

function makeTimedMockEngine(name: string, latencyMs: number, orderText: string) {
  let calls = 0;
  return {
    isBootstrap: false,
    checkpointName: name,
    paramCount: 135_000_000,
    backendLabel: "webgpu-f32",
    gpu: {},
    _workerHasGpu: true,
    spec: { NL: 30, DM: 576, L: 1024, isHfArch: true },
    get callCount() {
      return calls;
    },
    personaTitle() {
      return name;
    },
    scoreCandidateOptions(_p: string, cands: string[]) {
      return { bestOption: cands[0] || "[ACTION: harvest] Mining." };
    },
    async generateThoughtAndReply() {
      calls += 1;
      await new Promise((r) => setTimeout(r, latencyMs));
      return { thought: `${name} tactical eval`, reply: orderText };
    },
    async generateReply() {
      calls += 1;
      await new Promise((r) => setTimeout(r, latencyMs));
      return orderText;
    },
    applyRewardWeightUpdate() {
      return {};
    },
    recordRlLedgerStep() {},
    getMechInterp() {
      return {};
    },
    clearKvCache() {
      return true;
    },
  };
}

describe("Volumetric 3D Clouds, Go-Ham Default, WebGPU Default, Aim Clarity & LLM-vs-LLM Face-Offs", () => {
  it("ships 3D volumetric cloud deck, cloud terrain shadows, 0.90 viscosity default, Go-Ham default, and fixed WebGPU/CPU Settings toggle", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf-8");

    // 1. True 3D raymarched volumetric clouds driven by a 4-layer GPU Cloud Tensor Field advected & sheared by the 3D SEL wind field!
    assert.ok(html.includes("function buildVolumetricCloudDeckGroup("), "3D volumetric cloud deck builder present");
    assert.ok(html.includes("new THREE.BoxGeometry(spanXZ, boxH, spanXZ") && html.includes("clVolumetricDensity(") && html.includes("clIntersectBox("), "true 3D AABB raymarched cumulus cloud volume");
    assert.ok(html.includes("window.stepHairTriggerCloudTensor =") && html.includes("selCloudWind3(") && html.includes("uCloudTensorTex"), "4-layer semi-Lagrangian GPU cloud tensor field advected and sheared by 3D SEL wind vector field");
    assert.ok(html.includes('id="ht-tensor-clouds-chk"') && html.includes("3D Tensor Clouds") && html.includes("window.htSetTensorClouds ="), "Settings toggle explicitly labelled 3D Tensor Clouds");
    assert.ok(html.includes("function updateDynamicCameraRigSpeeds("), "adaptive open-sea and collapsed-pivot camera speed compensation");
    assert.ok(html.includes("ht-shader-sky-v2"), "upgraded billowy cumulus sky shader present");
    assert.ok(html.includes("uHtCloudCover") && html.includes("uHtCloudWind") && html.includes("uHtCloudTensorTex"), "sheared cloud tensor shadow uniforms wired into terrain");

    // 2. Camera viscosity defaults to 0.90
    assert.ok(html.includes("const HT_DEFAULT_CAM_VISCOSITY = 0.90;"));
    assert.ok(html.includes('id="ht-cam-viscosity" type="range" min="0" max="1" step="0.05" value="0.90"'));

    // 3. Go-Ham Real-Time RTS defaults to enabled in browser UI & host boot
    assert.match(html, /id="ht-realtime-rts-chk"\s+type="checkbox"\s+checked/);
    assert.ok(html.includes('localStorage.getItem("ht_realtime_rts_v2") !== "0"'));
    assert.ok(host.includes('window.localStorage?.getItem("ht_realtime_rts_v2") !== "0"'));

    // 4. Transformer defaults to WebGPU (`forceCpuMode = false` unless `ht_force_cpu_v2 === "1"`) and Settings dropdown directly applies CPU/GPU override
    assert.ok(html.includes('localStorage.getItem("ht_force_cpu_v2") === "1"'));
    assert.ok(html.includes("async function applyComputeDeviceChoice(nextCpu)"));
    assert.ok(host.includes("nonTwinEngine.setForceCpu(wantCpu)"));

    // 5. Independent West LLM selector & `/model/west` loader + aim attribution pill
    assert.ok(html.includes('id="ht-west-model-select"'));
    assert.ok(html.includes('id="ht-aim-source-pill"'));
    assert.ok(host.includes('route === "/model/west"'));
    assert.ok(host.includes("async function loadWestModelByKey("));
  });

  it("unmistakably distinguishes Default SEL Ballistic Solver auto-aim from explicit Direct Barrel Aim in board.last_aim and referee verdicts", async () => {
    const A: any = await import(arenaUrl);
    const w = A.createHairTriggerWorld();

    // Case 1: LLM emits `[ACTION: FIRE]` without angle/power -> Default SEL solver aims barrel
    w._next_commander_source = "llm";
    const solverShot = A.executeHairTriggerSideAction(w, "east", "[ACTION: fire] Launch warhead at West silo!");
    assert.equal(w.last_aim?.aimSource, "sel_argmin_solver");
    assert.equal(w.last_aim?.commanderSource, "llm");
    assert.match(solverShot.verdict, /Auto-Aim: default SEL solver aimed barrel/);

    // Case 2: LLM or human supplies explicit `angle=... az=... power=...` -> Direct Aim (no solver)
    const w2 = A.createHairTriggerWorld();
    w2._next_commander_source = "llm";
    const directShot = A.executeHairTriggerSideAction(
      w2,
      "east",
      "[ACTION: fire] angle=44.5 az=180.0 power=215 Manual ballistic elevation and muzzle speed.",
    );
    assert.equal(w2.last_aim?.aimSource, "explicit_angles");
    assert.equal(w2.last_aim?.el, 44.5);
    assert.equal(w2.last_aim?.speed, 215);
    assert.match(directShot.verdict, /Direct Aim: explicit angle\/power — no solver/);
  });

  it("races two different LLMs concurrently in Go-Ham mode so the faster LLM thinks and fires more often than the slower LLM", async () => {
    const A: any = await import(arenaUrl);
    const fastWestLlm = makeTimedMockEngine("SmolLM2-135M-Instruct.sel.npz", 12, "[ACTION: harvest] Fast West harvest.");
    const slowEastLlm = makeTimedMockEngine("Slow-CPU-Model-500M.sel.npz", 150, "[ACTION: harvest] Slow East harvest.");

    const coord = new A.BrowserGameCoordinator(slowEastLlm, { nonTwinEngine: fastWestLlm });
    coord.refereeMuted = true;
    coord.setCoopPartner("nontwin_llm", false);
    coord.startArenaMatch("coop_hair_trigger", false);
    coord.setRealtimeMode(true, { cooldownMs: 25, economyTickMs: 10_000, emit: false });
    // Stop internal background timer so test drives ticks deterministically without timer leaks
    coord._stopRealtimeLoop();

    // Kick off first tick: BOTH West (12ms) and East (150ms) start thinking simultaneously!
    const bothTick = coord._stepRealtimeAiTick();

    // After 45ms, Fast West has ALREADY finished its 1st turn AND cleared its 25ms cooldown,
    // while Slow East (150ms) is STILL mid-inference!
    await new Promise((r) => setTimeout(r, 48));
    assert.equal(fastWestLlm.callCount, 1, "Fast West finished turn #1");
    assert.equal(coord._rtSideInFlight.east, true, "Slow East is still thinking on turn #1");
    assert.equal(coord._rtSideInFlight.west, false, "Fast West worker is already free");

    // Fast West immediately thinks and executes turn #2 (and turn #3) BEFORE Slow East finishes turn #1!
    await coord._stepRealtimeAiTick();
    await new Promise((r) => setTimeout(r, 32));
    await coord._stepRealtimeAiTick();

    await bothTick;
    coord._stopRealtimeLoop();

    const snap = coord._arenaSnapshot();
    assert.equal(snap.board.west_model_label, "SmolLM2-135M-Instruct");
    assert.equal(snap.board.east_model_label, "Slow-CPU-Model-500M");
    assert.ok(
      fastWestLlm.callCount >= 3 && slowEastLlm.callCount === 1,
      `Expected fast West LLM (>=3 orders) to out-shoot slow East LLM (1 order), got West=${fastWestLlm.callCount} vs East=${slowEastLlm.callCount}`,
    );
  });
});

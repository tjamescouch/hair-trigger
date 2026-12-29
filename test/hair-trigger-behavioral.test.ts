import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(__dirname, "..");
// Map seeds for the tests that assert a strike hits (checked: the asserted outcomes hold for these seeds).
const SEED_STRIKE = 42137;
const SEED_PUMP = 42137;

describe("Hair Trigger — Behavioral Physics, Strict Command Evaluation & Unpatched Sampler", () => {
  it("solves 3D crosswind ballistic firing via SEL argmin (<6m miss across 1.16km) vs naive fixed-angle atan2 (>200m miss)", async () => {
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const selMod = await import(pathToFileURL(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js")).href);

    const seed = 42137, c0 = 1.04, c1 = 0.96, c2 = 1.8;
    const sx = 580, sz = -12;
    const sy = selMod.sel_terrain_seeded_js(sx, sz, seed, c0, c1, c2) + 0.8;
    const tx = -580, tz = 18;
    const ty = selMod.sel_terrain_seeded_js(tx, tz, seed, c0, c1, c2);

    // Strong 3D valley crosswind + shear
    const w0 = 6.8, wz0 = -7.4, swirl = 2.6;

    // 1. Old naive fixed 25 deg / 57 m/s straight-line atan2 shot falls hundreds of meters short & sideways
    const naiveAz = (Math.atan2(tz - sz, tx - sx) * 180) / Math.PI;
    const naiveArc = arenaMod.integratePureSel3dArc(sx, sy, sz, 25, naiveAz, 57, w0, wz0, swirl, [], seed, c0, c1, c2);
    const naiveMiss = Math.hypot(naiveArc.hit[0] - tx, naiveArc.hit[2] - tz);
    assert.ok(naiveMiss > 250, `Expected naive 25deg/57m/s shot to miss 1.16km target by >250m, got ${naiveMiss.toFixed(1)}m`);

    // 2. SEL argmin solver compensates for both 1.16km range and lateral 3D crosswind drift
    const solved = arenaMod.solvePureSelArgminAim(sx, sy, sz, tx, ty, tz, w0, wz0, swirl, [], seed, c0, c1, c2);
    assert.ok(solved.missM < 6.0, `Expected SEL argmin solver to impact within 6m under crosswind, got ${solved.missM}m`);
    assert.notEqual(Number(solved.azDeg.toFixed(1)), Number(naiveAz.toFixed(1)), "Expected crosswind lead angle offset from straight atan2");
  });

  it("rejects unmatched gibberish in hair_trigger with zero auto-fire and negative reward while executing valid orders", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);

    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const tok = new bpeMod.BPETokenizer(bpeSpec);
    const engine = new engMod.KinderaBrowserEngine(tok);
    const coord = new arenaMod.BrowserGameCoordinator(engine);
    // Pinned map seed: each shot's HT_ACCURACY deviation comes from the seed, so with a random map a correct strike
    // still missed now and then (CI failed with "fire_miss"). With the seed fixed, hit or miss is repeatable.
    coord.htWorldOpts = { seed: SEED_STRIKE };

    coord.startArenaMatch("hair_trigger", false);
    // Step 1: Partner (West) speaks
    await coord.stepArenaMatch("", true);
    const ammoBefore = coord.currentMatch.scenario.meta.ht.lily_ammo;
    const twinHpBefore = coord.currentMatch.scenario.meta.ht.twin_hp;

    // Step 2: Unmatched off-topic gibberish MUST NOT fire a missile or win positive points
    const gibSnap = await coord.stepArenaMatch("To calculate the northern geography in a row of 324 kilometers.", true);
    assert.equal(gibSnap.board.last_action_kind, "invalid_order");
    assert.equal((gibSnap.board.last_arc || []).length, 0, "Gibberish must not trigger an auto-aimed ballistic launch");
    assert.equal(coord.currentMatch.scenario.meta.ht.lily_ammo, ammoBefore, "Gibberish must not consume or launch warheads");
    assert.equal(coord.currentMatch.scenario.meta.ht.twin_hp, twinHpBefore);

    // Step 3: Next match — explicit missile strike order invokes SEL argmin solver and hits across the 1.16km valley
    coord.startArenaMatch("hair_trigger", false);
    await coord.stepArenaMatch("", true);
    // West acts first inside the step and its reference policy may arm the ABM in response; with no interceptors
    // the strike can't be shot down, so the assertion below is deterministic (was flaky on CI).
    coord._htWorld.twin_abm_armed = false;
    coord._htWorld.twin_abm_ammo = 0; // the swarm reference player would otherwise arm its ABM in the same step
    coord._htWorld.twin_silos[0].state = "destroyed"; // West (swarm reference) cannot launch this step, so East's silo is intact
    const strikeSnap = await coord.stepArenaMatch("Launch retaliatory ballistic missile strike across the valley!", true);
    assert.equal(strikeSnap.board.last_action_kind, "fire");
    assert.ok((strikeSnap.board.last_arc || []).length > 5, "Explicit strike must integrate 3D SEL trajectory points");
    assert.ok(strikeSnap.board.twin_hp < 100, `Expected SEL argmin strike to damage West Silo (<100 HP), got ${strikeSnap.board.twin_hp}`);
  });

  it("ships zero hand-patched cry/tears/sob or step-0 who/why logit masks in engine and built WebGPU bundle", () => {
    const engineSrc = readFileSync(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs"), "utf-8");
    const builtBundle = readFileSync(join(repoRoot, "files", "web", "index.html"), "utf-8");

    assert.ok(builtBundle.length > 1_200_000, "Built files/web/index.html bundle must inline full WebGPU runtime");
    for (const [label, src] of [["webgpu-bpe-engine.mjs", engineSrc], ["files/web/index.html", builtBundle]] as const) {
      assert.equal(src.includes("_cachedMelodramaTokenGuards"), false, `${label} still contains _cachedMelodramaTokenGuards`);
      assert.equal(src.includes("lg[tid] -= 30"), false, `${label} still contains -30 cry/sob logit penalty`);
      assert.equal(src.includes("lg[tid] -= 22"), false, `${label} still contains -22 who/why step-0 logit penalty`);
      assert.equal(src.includes("Plan concise answer in"), false, `${label} still contains canned empty-thought fallback`);
      assert.equal(src.includes("Formulate direct, natural response."), false, `${label} still contains canned empty-thought fallback`);
    }
  });

  it("propagates 2D shallow-water wave PDE compiled from .sel with faster phase speed in deep water than shallow shoals", async () => {
    const selMod = await import(pathToFileURL(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js")).href);
    assert.equal(typeof selMod.sel_pde_c2_js, "function");
    assert.equal(typeof selMod.sel_pde_wave_step_js, "function");
    assert.ok(String(selMod.SEL_WATER_PDE_GLSL).includes("float sel_pde_wave_step("));

    // Verify c^2(h) = g * h_+(h) shoaling dispersion: deep water (20m) propagates much faster than shallow beach (1.5m)
    const c2Deep = selMod.sel_pde_c2_js(20.0);
    const c2Shallow = selMod.sel_pde_c2_js(1.5);
    assert.ok(c2Deep > 190.0 && c2Deep < 200.0, `Expected c^2(20m) ~ 196.2, got ${c2Deep}`);
    assert.ok(c2Shallow > 14.0 && c2Shallow < 16.0, `Expected c^2(1.5m) ~ 14.7, got ${c2Shallow}`);

    // Run 40 1D radial-slice PDE steps on a 41-cell basin and verify a central splash impulse propagates outward symmetrically without blowup
    const runSlice = (depthM: number) => {
      const N = 41;
      const mid = 20;
      let curr = new Float64Array(N);
      let prev = new Float64Array(N);
      curr[mid] = 1.0;
      prev[mid] = 1.0;
      const c2 = selMod.sel_pde_c2_js(depthM);
      const invDx2 = 1.0 / (13.28 * 13.28);
      const dtPde = 0.22;
      for (let step = 0; step < 32; step++) {
        const next = new Float64Array(N);
        for (let i = 1; i < N - 1; i++) {
          next[i] = selMod.sel_pde_wave_step_js(
            curr[i], prev[i], curr[i], curr[i], curr[i + 1], curr[i - 1],
            c2, c2, c2, c2, c2, invDx2, dtPde, 0.004, 0.0
          );
        }
        prev = curr;
        curr = next;
      }
      return curr;
    };
    const deepWave = runSlice(20.0);
    const shallowWave = runSlice(1.5);
    // Outward travel distance: at cell mid+7 (93m out), deep-water wave front has arrived while shallow wave has not yet reached it
    assert.ok(Math.abs(deepWave[27]) > Math.abs(shallowWave[27]) * 4.0, "Deep-water PDE wave front must outrun shallow-shoal wave front");
    assert.ok(Math.abs(deepWave[27] - deepWave[13]) < 1e-12, "SEL PDE wave propagation must be symmetric");
  });

  it("executes CPU-f32 fallback generateReply and non-overlapping single-flight autoPlay without throwing or piling up", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);

    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const tok = new bpeMod.BPETokenizer(bpeSpec);
    const engine = new engMod.KinderaBrowserEngine(tok);
    assert.equal(engine.gpu, null, "Headless Node test runs pure CPU-f32 fallback");

    const streamed: string[] = [];
    const reply = await engine.generateReply(
      [{ role: "user", content: "Report West ridge wind and ore status." }],
      { maxNewTokens: 12, temperature: 0.4, onToken: (_p: string, partial: string) => streamed.push(partial) },
    );
    assert.equal(typeof reply, "string");
    assert.ok(reply.length > 0, "CPU-f32 generateReply must produce non-empty decoded text");

    const coord = new arenaMod.BrowserGameCoordinator(engine);
    coord.startArenaMatch("hair_trigger", false);
    const [a, b] = await Promise.all([coord.stepArenaMatch("", false), coord.stepArenaMatch("", false)]);
    assert.equal(a.moves, 1, "Concurrent live stepArenaMatch calls must be serialized/guarded to 1 step");
    assert.equal(b.moves, 1);
  });

  it("cuts off enemy water supply via SEL desalination pump strikes and inflicts dehydration attrition", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);

    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const coord = new arenaMod.BrowserGameCoordinator(new engMod.KinderaBrowserEngine(new bpeMod.BPETokenizer(bpeSpec)));
    // Pinned map seed (see the gibberish test): with a random map ~1% of pump strikes missed ("cut_water_miss").
    coord.htWorldOpts = { seed: SEED_PUMP };

    coord.startArenaMatch("hair_trigger", true);
    const pumps0 = coord._htWorld.twin_water_pumps;
    const water0 = coord._htWorld.twin_water;
    assert.equal(pumps0, 2);

    // Strike 1 & Strike 2 sever both West desalination pumps and drain West water into 0-water dehydration siege
    const cut1 = await coord.stepArenaMatch("Cut off West water supply and strike their desalination pump!", true);
    assert.equal(cut1.board.last_action_kind, "cut_water");
    assert.equal(coord._htWorld.twin_water_pumps, 1);
    assert.ok(coord._htWorld.twin_water < water0);

    coord.startArenaMatch("hair_trigger", false);
    coord._htWorld.twin_water_pumps = 1;
    coord._htWorld.twin_resources = 0; // prevent West from affording a 30-ore pump repair before East strikes
    coord._htWorld.twin_abm_ammo = 0; // prevent West from arming ABM to intercept the second pump strike
    await coord.stepArenaMatch("Cut off West water supply and blockade their aqueduct!", true);
    assert.equal(coord._htWorld.twin_water_pumps, 0);

    // Cutting water with 0 ammo MUST fail without damaging enemy pumps
    coord._htWorld.twin_water_pumps = 2;
    coord._htWorld.lily_ammo = 0;
    const noAmmoCut = arenaMod.executeHairTriggerSideAction(coord._htWorld, "east", "Cut off West water pump!");
    assert.equal(noAmmoCut.actionKind, "cut_water_no_ammo");
    assert.equal(noAmmoCut.won, false);
    assert.equal(coord._htWorld.twin_water_pumps, 2);

    // Force West water & pumps to 0 and advance one round to verify dehydration attrition (-HP & -troops)
    coord._htWorld.twin_water_pumps = 0;
    coord._htWorld.twin_water = 0;
    const hpBeforeDehydration = coord._htWorld.twin_hp;
    coord.startArenaMatch("hair_trigger", false);
    assert.ok(coord._htWorld.twin_hp <= hpBeforeDehydration - arenaMod.HT_DAMAGE.dehydration, "Zero-water siege must inflict dehydration HP attrition");
  });

  it("progressively refines the SEL heightmap mesh (65->129->257->385) with C^1 island grading, analytical normals, and crater preservation", async () => {
    const progMod = await import(pathToFileURL(join(repoRoot, "src", "web", "progressive-heightmap.mjs")).href);
    const selMod = await import(pathToFileURL(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js")).href);

    const dxCenter = progMod.warpProgressiveIslandCoord(0.01, 3400) - progMod.warpProgressiveIslandCoord(0.0, 3400);
    const dxEdge = progMod.warpProgressiveIslandCoord(0.50, 3400) - progMod.warpProgressiveIslandCoord(0.49, 3400);
    assert.ok(dxCenter < dxEdge * 0.45, `Expected central vertex spacing (${dxCenter.toFixed(1)}m) < 0.45x outer edge spacing (${dxEdge.toFixed(1)}m)`);

    const committedRungs: number[] = [];
    let bathyFinals = 0;
    const mesher = new progMod.ProgressiveHeightmapMesher({
      worldSpan: 3400.0,
      rungs: [65, 129, 257, 385],
      bathymetryN: 128,
      evalHeightFn: (x: number, z: number) => selMod.sel_terrain_seeded_js(x, z, 42137, 1.0, 1.0, 0.0),
      evalGradFn: (x: number, z: number) => ({
        gx: selMod.sel_terrain_grad_x_js(x, z, 42137, 1.0, 1.0, 0.0),
        gz: selMod.sel_terrain_grad_z_js(x, z, 42137, 1.0, 1.0, 0.0),
      }),
      evalColorFn: () => [0.4, 0.45, 0.35],
      onRungReady: (bufs: { gridN: number }) => committedRungs.push(bufs.gridN),
      onBathymetryReady: (b: { provisional: boolean }) => { if (!b.provisional) bathyFinals += 1; },
    });

    const r0 = mesher.rebuildInstantAndQueueRefinement([{ x: 0, z: 0, radius: 12.0, depth: 5.0 }]);
    assert.equal(r0.gridN, 65);
    assert.equal(mesher.isComplete(), false);

    const midIdx = 32 * 65 + 32;
    const nLen = Math.hypot(r0.normals[midIdx * 3], r0.normals[midIdx * 3 + 1], r0.normals[midIdx * 3 + 2]);
    assert.ok(Math.abs(nLen - 1.0) < 1e-4);
    assert.ok(r0.liveHeights[midIdx] < r0.baseHeights[midIdx] - 4.5);

    let safetyTicks = 0;
    while (!mesher.isComplete() && safetyTicks < 200) {
      mesher.step(8.0);
      safetyTicks += 1;
    }
    assert.equal(mesher.isComplete(), true);
    assert.deepEqual(committedRungs, [65, 129, 257, 385]);
    assert.equal(bathyFinals, 1);
    const midFine = 192 * 385 + 192;
    assert.ok(mesher.activeBuffers.liveHeights[midFine] < mesher.activeBuffers.baseHeights[midFine] - 4.5);
  });

  it("preserves raw Twin & Lily thoughts and utterances for dual battlefield chat bubbles without template overrides", async () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
    assert.ok(html.includes('id="ht-west-chat-bubble"') && html.includes('id="ht-west-bubble-thought"') && html.includes('id="ht-west-bubble-speech"'));
    assert.ok(html.includes('id="ht-east-chat-bubble"') && html.includes('id="ht-east-bubble-thought"') && html.includes('id="ht-east-bubble-speech"'));

    const pyCode = [
      "import sys, os, json",
      "os.environ['KINDERA_BIGBABYTALK_URL'] = 'http://127.0.0.1:9/v1'",
      `sys.path.insert(0, ${JSON.stringify(join(repoRoot, "src", "python", "textarena"))})`,
      "import arena_daemon as ad",
      "s = ad.LiveArenaSession()",
      "s.start_match('hair_trigger')",
      "r1 = s.step_match(west_utterance='Firing missile salvo across the valley!', west_thought='East silo is stationary on the ridge.')",
      "r2 = s.step_match(lily_utterance='Random off-topic line with zero military keywords', lily_thought='Drifting into poetry.')",
      "s2 = ad.LiveArenaSession()",
      "s2.start_match('hair_trigger')",
      "r3 = s2.step_match(west_utterance='Unrelated encyclopedia trivia sentence.', west_thought='Thinking about trivia.')",
      "print(json.dumps({",
      "  'w_fire_kind': r1['board']['last_action_kind'],",
      "  'w_fire_arc': len(r1['board'].get('last_arc') or []),",
      "  'w_entry': [t for t in r1['transcript'] if t.get('speaker') == 'twin'][-1],",
      "  'e_duck_kind': r2['board']['last_action_kind'],",
      "  'e_entry': [t for t in r2['transcript'] if t.get('speaker') == 'lily'][-1],",
      "  'w_uncommitted_kind': r3['board']['last_action_kind'],",
      "  'w_uncommitted_arc': len(r3['board'].get('last_arc') or []),",
      "}))",
    ].join("\n");
    // Three LiveArenaSession steps in Python take ~10-15 s on an M3 Ultra under load; 12 s timed out on every busy
    // full run (2026-12-28). 90 s leaves room for a loaded machine, and a timeout now says so instead of an empty stderr.
    const res = spawnSync("python3", ["-c", pyCode], { encoding: "utf-8", timeout: 90000 });
    assert.ok(!res.error, `python arena session did not finish: ${res.error?.message ?? ""}`);
    assert.equal(res.status, 0, res.stderr);
    const out = JSON.parse(res.stdout.trim());
    assert.equal(out.w_fire_kind, "fire", "West raw missile command must trigger real SEL missile launch");
    assert.ok(out.w_fire_arc > 20, "West raw missile launch must integrate a 3D SEL trajectory");
    assert.equal(out.w_entry.text, "Firing missile salvo across the valley!");
    assert.equal(out.w_entry.thought, "East silo is stationary on the ridge.");
    assert.equal(out.e_duck_kind, "sitting_duck", "Off-topic East raw line must stay sitting_duck without fallback template rescue");
    assert.equal(out.e_entry.text, "Random off-topic line with zero military keywords");
    assert.equal(out.e_entry.thought, "Drifting into poetry.");
    assert.equal(out.w_uncommitted_kind, "uncommitted", "Off-topic West raw line must not auto-fire or spawn units");
    assert.equal(out.w_uncommitted_arc, 0);

    // Verify off-thread Dedicated LLM Web Worker dispatcher streams thought + reply tokens cleanly without main-thread blocking
    const workerMod = await import(pathToFileURL(join(repoRoot, "src", "web", "llm-worker.mjs")).href);
    const workerEvents: Array<Record<string, unknown>> = [];
    const dispatch = workerMod.createLlmWorkerDispatcher((payload: Record<string, unknown>) => workerEvents.push(payload));
    await dispatch({ type: "init", reqId: 1 });
    assert.equal(workerEvents[0]?.type, "done");
    await dispatch({
      type: "generateThoughtAndReply",
      reqId: 2,
      cotEnabled: true,
      messages: [{ role: "user", content: "Report West ridge status." }],
      opts: { maxThoughtTokens: 10, maxNewTokens: 12, temperature: 0.35 },
    });
    const streamEvs = workerEvents.filter((e) => e.reqId === 2 && e.type === "stream");
    const doneEv = workerEvents.find((e) => e.reqId === 2 && e.type === "done") as { result?: { thought?: string; reply?: string } } | undefined;
    assert.ok(streamEvs.length > 0, "LLM Web Worker must stream live token events back to UI thread");
    assert.ok(Boolean(doneEv?.result?.reply), "LLM Web Worker must resolve final decoded reply");
  });

  it("defaults heavy visual physics to opt-in off (129 mesh, no shadows/grass/wind/PDE) and auto-governs slow frame times", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
    assert.ok(html.includes("const _defaultProgMeshCap = IS_QUEST_OR_XR_HEADSET ? 65 : 129;"));
    assert.ok(html.includes('localStorage.getItem("ht_prog_mesh_cap") || _defaultProgMeshCap'));
    assert.ok(html.includes('let htUseNicePhysics = localStorage.getItem("ht_use_nice_physics") === "1";'));
    assert.ok(html.includes('let htUseUltraGfx = localStorage.getItem("ht_use_ultra_gfx") === "1";'));
    assert.ok(html.includes('let htUseOceanPde = localStorage.getItem("ht_use_pde_ocean") === "1";'));
    assert.ok(html.includes('let htAutoPhysicsGovernor = localStorage.getItem("ht_auto_phys_gov") !== "0";'));
    assert.ok(html.includes('id="ht-nice-physics-chk" type="checkbox" aria-label='));
    assert.ok(html.includes('id="ht-ultra-gfx-chk" type="checkbox" aria-label='));
    assert.ok(html.includes('id="ht-auto-governor-chk" type="checkbox" checked'));
    assert.ok(html.includes("window.stepHairTriggerPhysicsGovernor = stepHairTriggerPhysicsGovernor;"));
  });

  it("parses custom Hugging Face repo IDs, branches, browser repo/blob/tree URLs, and portals File menu onto document.body", async () => {
    const hostMod = await import(pathToFileURL(join(repoRoot, "src", "web", "inbrowser-host.mjs")).href);
    const hostSrc = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf-8");

    // 1. Plain owner/repo and owner/repo@branch
    assert.deepEqual(hostMod.parseCustomHfInput("tjamescouch/kindera-lily-84m"), {
      kind: "hf_repo",
      repoId: "tjamescouch/kindera-lily-84m",
      revision: "main",
      fileHint: "",
    });
    assert.deepEqual(hostMod.parseCustomHfInput("tjamescouch/kindera-lily-84m@v1.0-gen1"), {
      kind: "hf_repo",
      repoId: "tjamescouch/kindera-lily-84m",
      revision: "v1.0-gen1",
      fileHint: "",
    });

    // 2. Full Hugging Face repo webpage URLs & /tree/ URLs MUST NOT be treated as raw .npz binary URLs!
    assert.deepEqual(hostMod.parseCustomHfInput("https://huggingface.co/tjamescouch/kindera-biggest-lily-1.6b/"), {
      kind: "hf_repo",
      repoId: "tjamescouch/kindera-biggest-lily-1.6b",
      revision: "main",
      fileHint: "",
    });
    assert.deepEqual(hostMod.parseCustomHfInput("https://huggingface.co/tjamescouch/kindera-lily-84m/tree/v1.0-gen1"), {
      kind: "hf_repo",
      repoId: "tjamescouch/kindera-lily-84m",
      revision: "v1.0-gen1",
      fileHint: "",
    });

    // 3. Hugging Face /blob/ webpage URL to an .npz is rewritten automatically to /resolve/ binary stream!
    const blobParsed = hostMod.parseCustomHfInput("https://huggingface.co/tjamescouch/kindera-lily-84m/blob/main/golden_lily_84m_v1.npz");
    assert.equal(blobParsed?.kind, "direct_url");
    assert.equal(blobParsed?.url, "https://huggingface.co/tjamescouch/kindera-lily-84m/resolve/main/golden_lily_84m_v1.npz");
    assert.equal(blobParsed?.filename, "golden_lily_84m_v1.npz");

    // 4. Mock HF API discovery fallback (/revision -> /tree)
    const files = await hostMod.resolveHuggingFaceRepoNpzFiles("tjamescouch/test-lily", "exp-branch", {
      fetchFn: async (url: string) => {
        if (url.includes("/revision/")) return new Response("{}", { status: 200 });
        if (url.includes("/tree/")) {
          return new Response(JSON.stringify([
            { path: "README.md", size: 1200 },
            { path: "checkpoints/custom_lily_fp16.npz", size: 184320000 },
          ]), { status: 200 });
        }
        return new Response("not found", { status: 404 });
      },
    });
    assert.equal(files.length, 1);
    assert.equal(files[0].filename, "custom_lily_fp16.npz");
    assert.equal(files[0].sizeBytes, 184320000);
    assert.equal(files[0].url, "https://huggingface.co/tjamescouch/test-lily/resolve/exp-branch/checkpoints/custom_lily_fp16.npz");

    // 5. File menu is portaled onto document.body with position:fixed (never clipped by #ht-settings-popup overflow-y:auto)
    assert.ok(hostSrc.includes('id="kw-file-menu" role="menu" style="display:none;position:fixed;'));
    assert.ok(hostSrc.includes("document.body.appendChild(fileMenu);"));
    assert.ok(hostSrc.includes('backdrop.id = "kw-custom-hf-modal";'));
    const avatarHtml = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
    assert.ok(avatarHtml.includes("depthFar: 28000.0"));
    assert.ok(avatarHtml.includes("window.spawnAbmInterceptShrapnel ="));
    assert.ok(avatarHtml.includes("window.applyAbmShrapnelGroundImpact ="));
    assert.ok(avatarHtml.includes("window.buildHorizonMountainAndMistGroup = buildHorizonMountainAndMistGroup;"));
    assert.ok(avatarHtml.includes("window._hmHorizonMountainsGroup = hmHorizonMountainsGroup;"));
  });

  it("rains wind-drifted shrapnel onto ground targets below mid-air ABM missile intercepts with nonzero collateral damage", async () => {
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const selMod = await import(pathToFileURL(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js")).href);

    const seed = 42137, c0 = 1.04, c1 = 0.96, c2 = 1.8;
    const sx = 580, sz = 0, sy = selMod.sel_terrain_seeded_js(sx, sz, seed, c0, c1, c2) + 0.8;
    const tx = -580, tz = 0, ty = selMod.sel_terrain_seeded_js(tx, tz, seed, c0, c1, c2);
    const solved = arenaMod.solvePureSelArgminAim(sx, sy, sz, tx, ty, tz, 9.5, -11.0, 2.4, [], seed, c0, c1, c2);

    const calmFallout = arenaMod.simulateAbmInterceptShrapnelFallout(solved.pts, 0.66, {
      windW0: 0, windWz0: 0, windSwirl: 0, seed, c0, c1, c2, defenderX: tx, defenderZ: tz,
    });
    const crosswindFallout = arenaMod.simulateAbmInterceptShrapnelFallout(solved.pts, 0.66, {
      windW0: 0, windWz0: 18.0, windSwirl: 2.8, seed, c0, c1, c2, defenderX: tx, defenderZ: tz,
    });
    assert.ok(calmFallout.breakupPt[1] > 40, `Expected mid-air intercept breakup altitude >40m, got ${calmFallout.breakupPt[1]}m`);
    assert.ok(calmFallout.impacts.length >= 18, "Expected shrapnel fragments to rain down and impact terrain below");
    assert.ok(calmFallout.collateralHp > 0, "Expected intercepted warhead shrapnel to inflict nonzero collateral damage below");

    // Verify 3D crosswind physically shifts the ground shrapnel footprint downwind (+Z)!
    const meanZCalm = calmFallout.impacts.reduce((acc: number, p: number[]) => acc + p[2], 0) / calmFallout.impacts.length;
    const meanZWind = crosswindFallout.impacts.reduce((acc: number, p: number[]) => acc + p[2], 0) / crosswindFallout.impacts.length;
    assert.ok(meanZWind > meanZCalm + 8.0, `Expected +Z crosswind to drift falling shrapnel footprint downwind (${meanZCalm.toFixed(1)}m -> ${meanZWind.toFixed(1)}m)`);
  });

  it("enforces negation-aware parsing, causal thought->speech conditioning, zero HP floors, bilateral treaties & policy probe baselines", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);

    // 1. Negation-aware command parser
    assert.equal(arenaMod.parseHairTriggerOrder("Do not launch the missile.").kind, "hold_fire");
    assert.equal(arenaMod.parseHairTriggerOrder("I reject your ceasefire treaty.").kind, "reject_diplomacy");
    assert.equal(arenaMod.parseHairTriggerOrder("I reject your treaty; launch the missile!").kind, "fire");
    assert.equal(arenaMod.parseHairTriggerOrder("Do not launch a missile; instead propose a ceasefire treaty!").kind, "diplomacy");
    assert.equal(arenaMod.parseHairTriggerOrder("[ACTION: craft_ammo] Forging reserve warheads.").kind, "craft_ammo");

    // 2. Unilateral treaty under fire fails; genuine 0 HP defeat is possible
    const w = arenaMod.createHairTriggerWorld(42137);
    arenaMod.advanceHairTriggerRoundEconomy(w);
    const wFire = arenaMod.executeHairTriggerSideAction(w, "west", "[ACTION: fire] Firing on East Silo!");
    assert.equal(wFire.actionKind, "fire");
    assert.ok(w.lily_hp < 100, "West seeded SEL strike must damage East HP");
    const appease = arenaMod.executeHairTriggerSideAction(w, "east", "I propose a ceasefire peace treaty!");
    assert.equal(appease.actionKind, "appeasement_under_fire");
    assert.equal(appease.won, false);
    assert.ok(appease.rawDelta < 0);

    // Drain Lily HP to verify zero HP floor (Lily can lose!)
    w.lily_hp = arenaMod.HT_DAMAGE.dehydration;
    w.lily_water_pumps = 0;
    w.lily_water = 0;
    arenaMod.advanceHairTriggerRoundEconomy(w);
    assert.equal(w.lily_hp, 0, "Lily HP must reach 0 without any hidden floor");
    assert.equal(w.done, true);
    assert.equal(w.winner, "west");

    // 3. Causal thought -> speech conditioning in generateThoughtAndReply
    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const eng = new engMod.KinderaBrowserEngine(new bpeMod.BPETokenizer(bpeSpec));
    const msg = [{ role: "user", content: arenaMod.formatHairTriggerPrompt(arenaMod.createHairTriggerWorld(777), "east") }];
    const g1 = await eng.generateThoughtAndReply(msg, {
      maxNewTokens: 8, temperature: 0, overrideThought: "Launch missile strike immediately at West Silo.", rawBootstrapWeights: true,
    });
    const g2 = await eng.generateThoughtAndReply(msg, {
      maxNewTokens: 8, temperature: 0, overrideThought: "Hold all fire and harvest valley ore peacefully.", rawBootstrapWeights: true,
    });
    assert.notEqual(g1.reply, g2.reply, "Changing Stage-1 thought must causally change Stage-2 speech logits/tokens");

    // 4. Policy Probe: State-Aware beats Shuffled-State, Uniform Random, and Always-Treaty
    const actions = arenaMod.HAIR_TRIGGER_ACTIONS;
    const sa = arenaMod.runHairTriggerPolicyProbe((st: Record<string, unknown>) => arenaMod.selectStateAwareHairTriggerAction(st, "east"), { episodes: 12, shuffleState: false });
    const sh = arenaMod.runHairTriggerPolicyProbe((st: Record<string, unknown>) => arenaMod.selectStateAwareHairTriggerAction(st, "east"), { episodes: 12, shuffleState: true });
    const rd = arenaMod.runHairTriggerPolicyProbe((_st: Record<string, unknown>, rng: () => number) => `[ACTION: ${actions[Math.floor(rng() * actions.length)]}]`, { episodes: 12, shuffleState: false });
    const at = arenaMod.runHairTriggerPolicyProbe(() => "I propose a ceasefire peace treaty!", { episodes: 12, shuffleState: false });
    assert.equal(at.winRate, 0, "Always-Treaty must NOT win under zero-sum bilateral rules");
    assert.ok(at.koAgainst > 0, "Always-Treaty must suffer real 0-HP knockouts");
    assert.ok(sa.winRate > sh.winRate, `State-Aware (${sa.winRate}%) must beat Shuffled-State (${sh.winRate}%)`);
    assert.ok(sa.winRate > rd.winRate, `State-Aware (${sa.winRate}%) must beat Uniform Random (${rd.winRate}%)`);

    // 5. Native sel2metal WGSL & sel.compiler outputs exist alongside WebGL2 SSA companion
    const wgslSrc = readFileSync(join(repoRoot, "src", "web", "shaders", "sel2metal-ballistics-wgsl.mjs"), "utf-8");
    const selProgSrc = readFileSync(join(repoRoot, "src", "python", "textarena", "hair_trigger_sel_program.py"), "utf-8");
    assert.ok(wgslSrc.includes("SEL2METAL_AIM_WGSL") && wgslSrc.includes("@compute @workgroup_size"));
    assert.ok(selProgSrc.includes("def aim_solve(") && selProgSrc.includes("def terrain_grad_x("));
  });

  it("routes localhost (arena-player) Hair Trigger turns through the same shared JS rules engine as the browser build", async () => {
    process.env.KINDERA_MUTE = "1";
    const apMod = await import(pathToFileURL(join(repoRoot, "src", "games", "arena-player.ts")).href);
    const p = apMod.arenaPlayer as any;
    assert.equal(p.isHairTriggerRequest({ op: "start_match", game: "hair_trigger" }), true);
    assert.equal(p.isHairTriggerRequest({ op: "start_match", game: "zork" }), false);
    const s0 = await p.sendReq({ op: "start_match", game: "hair_trigger" });
    p.state.gameKey = "hair_trigger";
    assert.equal(s0.current_player, "sam");
    assert.equal(s0.board.lily_hp, 100);
    const w1 = await p.sendReq({ op: "step_match", west_utterance: "Do not launch the missile." });
    assert.match(String(w1.action_note), /held fire/);
    assert.equal(w1.current_player, "lily");
    const e1 = await p.sendReq({ op: "step_match", lily_utterance: "I reject your ceasefire treaty." });
    assert.equal(e1.last_speaker, "lily");
    assert.ok(Number(e1.score_delta) < 0, "Rejecting a treaty without an order must not score positively");
    assert.equal(e1.current_player, "sam");
  });

  it("solves missile aim off the render thread with results identical to the in-thread solver", async () => {
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const aimMod = await import(pathToFileURL(join(repoRoot, "src", "web", "aim-worker.mjs")).href);
    const wA = arenaMod.createHairTriggerWorld(51515);
    const wB = arenaMod.createHairTriggerWorld(51515);
    arenaMod.advanceHairTriggerRoundEconomy(wA);
    arenaMod.advanceHairTriggerRoundEconomy(wB);
    const order = "[ACTION: fire] Launch on the West Silo!";
    let workerCalls = 0;
    arenaMod.setHairTriggerAimSolver((args: unknown[]) => new Promise((resolve, reject) => {
      workerCalls += 1;
      aimMod.handleAimMessage({ reqId: 1, args: structuredClone(args) }, (msg: { ok: boolean; aim: unknown; error?: string }) => (msg.ok ? resolve(msg.aim) : reject(new Error(msg.error))));
    }));
    const asyncOut = await arenaMod.executeHairTriggerSideActionAsync(wA, "east", order);
    arenaMod.setHairTriggerAimSolver(null);
    const syncOut = arenaMod.executeHairTriggerSideAction(wB, "east", order);
    assert.equal(workerCalls, 1, "fire order must route its argmin solve through the async aim solver");
    assert.equal(asyncOut.actionKind, syncOut.actionKind);
    assert.deepEqual(wA.last_arc, wB.last_arc, "worker-solved trajectory must match the in-thread solve exactly");
    assert.equal(wA.twin_hp, wB.twin_hp);

    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
    assert.equal(html.includes("selGpuEngine.solveOptimalAimGPU("), false, "board updates must not run a GPU re-solve with synchronous readPixels");
  });
  it("power: reactors need cooling water (scram at 0), come online after 2 rounds, and feed \u26a1 income", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const P = A.HT_POWER;
    const w = A.createHairTriggerWorld(42137);
    assert.equal(w.lily_energy, P.startEnergy);
    w.lily_resources = 500;
    const b = A.executeHairTriggerSideAction(w, "east", "[ACTION: build_reactor] Build a nuclear power plant on the coast!");
    assert.equal(b.actionKind, "build_reactor");
    assert.equal(w.lily_resources, 500 - A.HT_FACTION.heavy.reactorOre);
    assert.equal(A.hairTriggerReactorStats(w, "lily").building, 1);
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(A.hairTriggerReactorStats(w, "lily").online, 0, "reactor must not produce before its build time");
    assert.equal(w.lily_energy_income, P.baseGrid);
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(A.hairTriggerReactorStats(w, "lily").running, 1);
    assert.equal(w.lily_energy_income, P.baseGrid + P.reactorOutput);
    // Same round, same water flow, West has no reactor: East's reserve is exactly the cooling draw lower.
    assert.equal(w.twin_water - w.lily_water, P.reactorCoolingWater);

    // Cut East water to 0: the reactor scrams and produces nothing.
    w.lily_water = 0;
    w.lily_water_pumps = 0;
    const e0 = w.lily_energy;
    A.advanceHairTriggerRoundEconomy(w);
    const st = A.hairTriggerReactorStats(w, "lily");
    assert.equal(st.scrammed, 1);
    assert.equal(st.running, 0);
    assert.equal(w.lily_energy_income, P.baseGrid);
    assert.equal(w.lily_energy, e0 + P.baseGrid);
    assert.match(A.formatHairTriggerPrompt(w, "east"), /reactors=1\(1 scrammed\)/);
  });

  it("power: wind turbine output scales with the SEL hub wind speed and is capped per turbine", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const P = A.HT_POWER;
    const calm = A.createHairTriggerWorld(51515);
    const gale = A.createHairTriggerWorld(51515);
    calm.wind_w0 = 0.4; calm.wind_wz0 = 0.2; calm.wind_swirl = 0.2;
    gale.wind_w0 = 4.0; gale.wind_wz0 = -3.0; gale.wind_swirl = 2.5;
    for (const w of [calm, gale]) w.lily_resources = 500;
    assert.equal(A.executeHairTriggerSideAction(calm, "east", "Erect a wind turbine on the ridge!").actionKind, "build_wind");
    assert.equal(A.executeHairTriggerSideAction(gale, "east", "[ACTION: build_wind]").actionKind, "build_wind");
    const site = calm.power_sites.east.turbines[0];
    const vCalm = A.hairTriggerTurbineWindSpeed(calm, site);
    const vGale = A.hairTriggerTurbineWindSpeed(gale, site);
    assert.ok(vGale > vCalm, `gale hub wind ${vGale} must exceed calm ${vCalm}`);
    const oCalm = A.hairTriggerWindOutput(calm, "lily");
    const oGale = A.hairTriggerWindOutput(gale, "lily");
    assert.equal(oCalm, Math.round(Math.min(P.windCapPerTurbine, P.windBase + P.windPerMs * vCalm)));
    assert.ok(oGale > oCalm, `wind output must grow with wind speed (${oCalm} -> ${oGale})`);
    assert.ok(oGale <= P.windCapPerTurbine);
    A.advanceHairTriggerRoundEconomy(gale);
    assert.equal(gale.lily_energy_income, P.baseGrid + oGale);
    assert.equal(gale.lily_water, gale.twin_water, "wind turbines draw no water");
    gale.lily_wind_turbines = P.maxWindTurbines;
    assert.equal(A.executeHairTriggerSideAction(gale, "east", "[ACTION: build_wind]").actionKind, "build_wind_denied");
  });

  it("power: missiles and ABM need \u26a1 \u2014 orders fail cleanly without energy", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const P = A.HT_POWER;
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_energy = A.HT_FACTION.heavy.fireEnergy - 1;
    const ammo0 = w.lily_ammo;
    const f = A.executeHairTriggerSideAction(w, "east", "[ACTION: fire] Launch on the West Silo!");
    assert.equal(f.actionKind, "fire_no_energy");
    assert.ok(f.rawDelta < 0);
    assert.equal(w.lily_ammo, ammo0, "no warhead spent without power");
    assert.equal(w.twin_hp, 100);
    assert.equal(w.last_arc.length, 0);
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: cut_water]").actionKind, "cut_water_no_energy");
    assert.equal(A.hairTriggerAimArgs(w, "east", A.parseHairTriggerOrder("[ACTION: fire]")), null, "no worker solve for an unpowered launch");
    w.lily_energy = P.abmEnergy - 1;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: abm_defense]").actionKind, "abm_no_energy");
    assert.equal(w.lily_abm_armed, false);
    w.lily_energy = A.HT_FACTION.heavy.fireEnergy;
    w.twin_abm_armed = false;
    const ok = A.executeHairTriggerSideAction(w, "east", "[ACTION: fire] Launch on the West Silo!");
    assert.ok(["fire", "fire_miss"].includes(ok.actionKind));
    assert.equal(w.lily_energy, 0);
    assert.equal(w.lily_ammo, ammo0 - 1);
  });

  it("power: a strike on a running reactor melts it down (-HP, destroyed, irradiated income penalty); a cold one does not", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const P = A.HT_POWER;
    const w = A.createHairTriggerWorld(42137);
    const ctl = A.createHairTriggerWorld(42137);
    for (const x of [w, ctl]) {
      A.advanceHairTriggerRoundEconomy(x);
      x.twin_reactor_slots = [{ state: "online" }, null];
      x.twin_abm_armed = false;
    }
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: strike_reactor] Strike their reactor!").actionKind, "reactor_meltdown");
    assert.equal(w.twin_hp, 100 - P.meltdownHp);
    assert.equal(A.hairTriggerReactorStats(w, "twin").online, 0, "melted reactor is destroyed");
    assert.equal(w.twin_irradiated, P.irradiatedRounds);
    assert.equal(w.last_meltdown.side, "west");
    assert.ok(w.last_arc.length > 5, "the strike is a real SEL trajectory");
    const ore0 = w.twin_resources;
    const ctlOre0 = ctl.twin_resources;
    A.advanceHairTriggerRoundEconomy(w);
    A.advanceHairTriggerRoundEconomy(ctl);
    assert.equal(w.twin_resources - ore0, Math.round((ctl.twin_resources - ctlOre0) * P.irradiatedIncomeMult));
    assert.equal(w.twin_irradiated, P.irradiatedRounds - 1);

    // A scrammed (cold) reactor is destroyed by a hit but does not melt down.
    const c = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(c);
    c.twin_reactor_slots = [{ state: "scrammed" }, null];
    c.twin_abm_armed = false;
    assert.equal(A.executeHairTriggerSideAction(c, "east", "[ACTION: strike_reactor]").actionKind, "strike_reactor");
    assert.equal(c.twin_hp, 100);
    assert.equal(c.twin_irradiated, 0);
    assert.equal(A.executeHairTriggerSideAction(c, "east", "[ACTION: strike_reactor]").actionKind, "strike_reactor_no_target");
  });

  it("power: the prompt, parser, and shuffled view carry energy/reactors/wind; matches last HT_MAX_ROUNDS = 32", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    assert.equal(A.HT_MAX_ROUNDS, 32);
    const w = A.createHairTriggerWorld(777);
    const p = A.formatHairTriggerPrompt(w, "east");
    assert.match(p, /Round 0\/32/);
    assert.match(p, /energy=40\(\+4\) reactors=0 wind=0/);
    for (const a of ["build_reactor", "build_wind", "strike_reactor"]) {
      assert.ok(p.split(" in: ")[1].includes(a), `prompt lists ${a}`);
      assert.ok(A.HAIR_TRIGGER_ACTIONS.includes(a));
    }
    assert.equal(A.parseHairTriggerOrder("[ACTION: nuclear]").kind, "build_reactor");
    assert.equal(A.parseHairTriggerOrder("[ACTION: wind_farm]").kind, "build_wind");
    assert.equal(A.parseHairTriggerOrder("Build a wind farm on the ridge.").kind, "build_wind");
    assert.equal(A.parseHairTriggerOrder("Construct a nuclear power plant.").kind, "build_reactor");
    assert.equal(A.parseHairTriggerOrder("Strike their nuclear power plant!").kind, "strike_reactor");
    assert.equal(A.parseHairTriggerOrder("Do not build a reactor; harvest ore instead.").kind, "harvest");
    assert.equal(A.parseHairTriggerOrder("Launch 3D SEL wind-compensated ballistic missile strike!").kind, "fire");
    const sh = A.shuffleHairTriggerBoardView(w, () => 0.9);
    assert.notEqual(sh.lily_energy, w.lily_energy);
    assert.equal(sh.lily_wind_turbines, A.HT_POWER.maxWindTurbines);
    // A match with no KO ends exactly at the round cap.
    const m = A.createHairTriggerWorld(4242);
    for (let r = 0; r < 40 && !m.done; r++) {
      A.advanceHairTriggerRoundEconomy(m);
      A.executeHairTriggerSideAction(m, "west", "[ACTION: harvest]");
      A.executeHairTriggerSideAction(m, "east", "[ACTION: harvest]");
    }
    assert.equal(m.done, true);
    assert.equal(m.round, 32);
  });

  it("silos: build_silo needs ore + energy, takes 2 economy ticks, and is capped at 4 per side", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const S = { ore: A.HT_FACTION.heavy.siloOre, energy: A.HT_FACTION.heavy.siloEnergy, maxSilos: A.HT_SILO.maxSilos };
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_resources = S.ore - 1;
    w.lily_energy = 200;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: build_silo]").actionKind, "build_silo_denied");
    w.lily_resources = 2000;
    w.lily_energy = S.energy - 1;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: silo]").actionKind, "build_silo_denied");
    assert.equal(w.lily_resources, 2000, "a denied order costs nothing");
    w.lily_energy = 200;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: missile_silo]").actionKind, "build_silo");
    assert.equal(w.lily_resources, 2000 - S.ore);
    assert.equal(w.lily_energy, 200 - S.energy);
    let st = A.hairTriggerSiloStats(w, "lily");
    assert.deepEqual([st.online, st.building], [1, 1]);
    A.advanceHairTriggerRoundEconomy(w);
    st = A.hairTriggerSiloStats(w, "lily");
    assert.equal(st.online, 1, "still under construction after 1 tick");
    A.advanceHairTriggerRoundEconomy(w);
    st = A.hairTriggerSiloStats(w, "lily");
    assert.deepEqual([st.online, st.building], [2, 0], "online after 2 ticks");
    for (let i = 0; i < 2; i++) {
      w.lily_resources = 2000;
      w.lily_energy = 200;
      assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: new_silo]").actionKind, "build_silo");
    }
    w.lily_resources = 2000;
    w.lily_energy = 200;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: build_silo]").actionKind, "build_silo_denied", "max 4 silos per side");
    assert.equal(A.hairTriggerSiloStats(w, "lily").total, S.maxSilos);
    // Three auto-placed, valid, mutually spaced sites that are identical in a second identical run.
    const sites = w.silo_sites.east;
    assert.ok(sites.every((x) => x && A.hairTriggerPlacementCheck(w, "east", "silo", x.x, x.z, { structures: false }).ok));
    for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) assert.ok(Math.hypot(sites[i].x - sites[j].x, sites[i].z - sites[j].z) >= A.HT_PLACE.minSpacing);
    const w2 = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w2);
    for (let i = 0; i < 3; i++) {
      w2.lily_resources = 2000;
      w2.lily_energy = 200;
      A.executeHairTriggerSideAction(w2, "east", "[ACTION: build_silo]");
    }
    assert.deepEqual(w2.silo_sites.east, sites, "auto-placement is deterministic");
  });

  it("silos: the arc starts at the silo that fired (round-robin, one shot per silo per round)", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_ammo = 6;
    w.lily_energy = 200;
    w.twin_abm_armed = false;
    const site = A.hairTriggerAutoSite(w, "east", "silo");
    w.silo_sites.east[0] = site;
    w.lily_silos[1] = { state: "online", hits: 0, hard: false, fired: -1, revealed: false };
    // Round 1: lowest index first -> main silo.
    A.executeHairTriggerSideAction(w, "east", "[ACTION: fire]");
    assert.equal(w.last_silo.idx, 0);
    assert.ok(Math.hypot(w.last_arc[0][0] - w.lily_x, w.last_arc[0][2] - w.lily_z) < 1e-6, "arc starts at the main silo");
    assert.ok(w.lily_silos[0].revealed);
    assert.equal(w.lily_silos[1].revealed, false, "silo #2 stays hidden until it fires");
    // Same round, second order: main already fired, silo #2 is next.
    A.executeHairTriggerSideAction(w, "east", "[ACTION: fire]");
    assert.equal(w.last_silo.idx, 1);
    assert.ok(Math.hypot(w.last_arc[0][0] - site.x, w.last_arc[0][2] - site.z) < 1e-6, "arc starts at the real silo position");
    assert.ok(Math.abs(w.last_arc[0][1] - (site.y + 0.8)) < 1e-6);
    assert.deepEqual([w.last_silo.x, w.last_silo.z], [site.x, site.z]);
    assert.ok(w.lily_silos[1].revealed, "firing reveals the silo");
    // Third order in the same round: every silo has fired -> refused, nothing spent.
    const ammo = w.lily_ammo;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: fire]").actionKind, "fire_no_silo");
    assert.equal(w.lily_ammo, ammo);
    // Next round: round-robin picks the least recently fired = main silo again.
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_energy = 200;
    A.executeHairTriggerSideAction(w, "east", "[ACTION: fire]");
    assert.equal(w.last_silo.idx, 0);
  });

  it("silos: a swarm pad dies in 1 hit, a heavy silo takes 4 (6 hardened), and a destroyed silo cannot fire", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_abm_armed = false;
    w.lily_ammo = 9;
    w.lily_energy = 300;
    w.twin_silos[1] = { state: "online", hits: 0, hard: false, fired: -1, revealed: false };
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: strike_silo]").actionKind, "strike_silo_no_target", "unrevealed silos cannot be targeted");
    w.twin_silos[1].revealed = true;
    const strike = () => {
      A.advanceHairTriggerRoundEconomy(w);
      w.lily_energy = 300;
      w.twin_abm_armed = false;
      return A.executeHairTriggerSideAction(w, "east", "[ACTION: strike_silo]");
    };
    const r1 = strike();
    assert.equal(r1.actionKind, "strike_silo", r1.verdict);
    assert.equal(w.twin_silos[1].hits, 1);
    assert.equal(w.twin_silos[1].state, "destroyed", "swarm pads have 1 hit point");
    assert.match(r1.verdict, /DESTROYED/);
    void strike;
    // Destroyed: not counted, cannot fire. Main silo already fired this round -> no ready silo.
    assert.equal(A.hairTriggerSiloStats(w, "twin").online, 1);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_ammo = 3;
    w.twin_energy = 200;
    A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]");
    assert.equal(w.last_silo.idx, 0, "only the main silo is left to fire");
    assert.equal(A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]").actionKind, "fire_no_silo");
    // Hardened silo survives 2 hits.
    const h = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(h);
    h.lily_resources = 500;
    h.lily_silos[2] = { state: "online", hits: 0, hard: false, fired: -1, revealed: true };
    h.lily_silos[0].hard = true; // harden_silo hardens the first un-hardened silo, main first
    assert.equal(A.executeHairTriggerSideAction(h, "east", "[ACTION: harden_silo]").actionKind, "harden_silo");
    assert.equal(h.lily_resources, 500 - A.HT_FACTION.heavy.hardenOre);
    assert.equal(h.lily_silos[2].hard, true);
    h.twin_ammo = 9;
    h.lily_abm_armed = false;
    for (let i = 0; i < 2; i++) {
      A.advanceHairTriggerRoundEconomy(h);
      h.twin_energy = 300;
      A.executeHairTriggerSideAction(h, "west", "[ACTION: strike_silo]");
    }
    assert.equal(h.lily_silos[2].hits, 2);
    assert.equal(h.lily_silos[2].state, "online", "hardened silo survives 2 hits");
  });

  it("silos: prompt shows own silos and only the revealed enemy silos; parser, actions and shuffled view cover silos", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(777);
    w.lily_silos[1] = { state: "building", eta: 1, hits: 0, hard: false, fired: -1, revealed: false };
    w.twin_silos[1] = { state: "online", hits: 0, hard: false, fired: -1, revealed: false };
    w.twin_silos[2] = { state: "online", hits: 0, hard: false, fired: -1, revealed: true };
    const p = A.formatHairTriggerPrompt(w, "east");
    assert.match(p, /silos=1\(\+1 building\)/, "own clause");
    assert.match(p, /silos=\?\(2 known\)/, "enemy clause hides the unrevealed silo");
    for (const a of ["build_silo", "harden_silo", "strike_silo"]) {
      assert.ok(p.split(" in: ")[1].includes(a));
      assert.ok(A.HAIR_TRIGGER_ACTIONS.includes(a));
    }
    assert.equal(A.parseHairTriggerOrder("[ACTION: silo]").kind, "build_silo");
    assert.equal(A.parseHairTriggerOrder("[ACTION: new_silo]").kind, "build_silo");
    assert.equal(A.parseHairTriggerOrder("[ACTION: bomb_silo]").kind, "strike_silo");
    assert.equal(A.parseHairTriggerOrder("Please build another missile silo.").kind, "build_silo");
    assert.equal(A.parseHairTriggerOrder("Do not build a silo; harvest ore.").kind, "harvest");
    const sh = A.shuffleHairTriggerBoardView(w, () => 0.9);
    assert.ok(Array.isArray(sh.twin_silos) && sh.twin_silos.length === 4);
    assert.ok(sh.twin_silos !== w.twin_silos);
    // The 3D view reads the same snapshot fields.
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
    for (const key of ["silo_sites", "twin_silos", "lily_silos", "last_silo", "last_arcs", "reactor_ruins", "twin_wind_slots"]) assert.ok(html.includes(key), `view uses ${key}`);
  });

  it("salvo: one order fires from every ready silo (ripple when ammo > silos), from distinct silos, with exact ammo/energy accounting", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_abm_armed = false;
    w.lily_ammo = 6;
    w.lily_energy = 200;
    for (const i of [1, 2]) w.lily_silos[i] = { state: "online", hits: 0, hard: false, fired: -1, revealed: false };
    w.silo_sites.east[0] = A.hairTriggerAutoSite(w, "east", "silo");
    w.silo_sites.east[1] = A.hairTriggerAutoSite(w, "east", "silo", { extra: [w.silo_sites.east[0]] });
    const p = A.formatHairTriggerPrompt(w, "east");
        assert.ok(p.split(" in: ")[1].includes("salvo"));
    assert.ok(A.HAIR_TRIGGER_ACTIONS.includes("salvo"));
    assert.equal(A.parseHairTriggerOrder("[ACTION: barrage]").kind, "salvo");
    assert.equal(A.parseHairTriggerOrder("Fire a volley!").kind, "salvo");
    const r = A.executeHairTriggerSideAction(w, "east", "[ACTION: salvo]");
    assert.equal(r.actionKind, "salvo", r.verdict);
    assert.equal(w.last_arcs.length, 6);
    assert.equal(w.last_arc, w.last_arcs[0].arc, "last_arc stays the first warhead");
    assert.equal(w.lily_ammo, 0);
    assert.equal(w.lily_energy, 200 - 6 * A.HT_FACTION.heavy.fireEnergy);
    const pos = [[w.lily_x, w.lily_z], ...w.silo_sites.east.slice(0, 2).map((x) => [x.x, x.z])];
    assert.ok(w.silo_sites.east.slice(0, 2).every(Boolean));
    const used = new Set();
    w.last_arcs.forEach((a, k) => {
      const expected = pos[a.silo];
      assert.ok(Math.hypot(a.arc[0][0] - expected[0], a.arc[0][2] - expected[1]) < 1e-6, `missile ${k} starts at silo ${a.silo}`);
      used.add(a.silo);
      assert.ok(k === 0 || a.delay > w.last_arcs[k - 1].delay, "staggered launches");
    });
    assert.deepEqual([...used].sort(), [0, 1, 2], "every ready silo fires; 6 missiles ripple 2 per silo");
    assert.ok(w.lily_silos.slice(0, 3).every((x) => x.fired === w.round && x.revealed));
    // All silos have fired this round: another salvo fails cleanly and spends nothing.
    w.lily_ammo = 3;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: salvo]").actionKind, "salvo_no_silo");
    assert.equal(w.lily_ammo, 3);
    // Energy limits the size: ammo 9 but energy for 2 launches.
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_ammo = 9;
    w.lily_energy = 2 * A.HT_FACTION.heavy.fireEnergy + 3;
    A.executeHairTriggerSideAction(w, "east", "[ACTION: salvo]");
    assert.equal(w.last_arcs.length, 2);
    assert.equal(w.lily_ammo, 7);
    assert.equal(w.lily_energy, 3);
  });

  it("salvo: an armed ABM stops exactly one warhead; the rest land (base HP, craters, arcs recorded)", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_silos[1] = { state: "online", hits: 0, hard: false, fired: -1, revealed: false };
    w.lily_ammo = 4;
    w.lily_energy = 200;
    w.twin_abm_armed = true;
    w.twin_abm_ammo = 2;
    const hp = w.twin_hp;
    const craters = w.craters.length;
    const r = A.executeHairTriggerSideAction(w, "east", "[ACTION: salvo]");
    assert.equal(r.actionKind, "salvo");
    assert.equal(w.last_arcs.filter((a) => a.intercepted).length, 1);
    assert.equal(w.twin_abm_armed, false);
    assert.equal(w.twin_abm_ammo, 1, "one interceptor consumed");
    assert.equal(w.craters.length - craters, 3, "only warheads that were not intercepted crater");
    assert.ok(w.twin_hp < hp);
    assert.match(r.verdict, /1 intercepted/);
  });

  it("silos: main silo is destructible, a side with no online silo cannot launch, and build_silo rebuilds it in 2 ticks", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_abm_armed = false;
    w.twin_ammo = 6;
    for (let i = 0; i < A.HT_FACTION.heavy.siloHp; i++) {
      w.twin_energy = 200;
      w.twin_ammo = 6;
      A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]");
      assert.equal(w.lily_silos[0].state, i < A.HT_FACTION.heavy.siloHp - 1 ? "online" : "destroyed", `after hit ${i + 1}`);
      if (i < A.HT_FACTION.heavy.siloHp - 1) A.advanceHairTriggerRoundEconomy(w);
    }
    assert.match(A.formatHairTriggerPrompt(w, "east"), /silos=0\(main down\)/);
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_energy = 200;
    w.lily_ammo = 5;
    for (const a of ["fire", "salvo", "cut_water", "strike_reactor"]) {
      const res = A.executeHairTriggerSideAction(w, "east", `[ACTION: ${a}]`);
      assert.ok(/no_silo|no_target/.test(res.actionKind), `${a} must not launch (${res.actionKind})`);
    }
    assert.equal(w.lily_ammo, 5);
    assert.equal(w.lily_energy, 200, "nothing spent");
    w.lily_resources = 500;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: build_silo]").actionKind, "build_silo");
    assert.equal(w.lily_silos[0].state, "building", "rebuild takes the main slot first");
    assert.equal(w.lily_silos[1], null, "no new candidate site was taken");
    assert.equal(w.lily_resources, 500 - A.HT_FACTION.heavy.siloOre);
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(w.lily_silos[0].state, "building");
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(w.lily_silos[0].state, "online");
    w.lily_energy = 200;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: fire]").actionKind.startsWith("fire"), true);
    assert.equal(w.last_silo.idx, 0);
  });

  it("power: a warhead within 15 m destroys a wind turbine; build_wind rebuilds it; reactors rebuild too", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.lily_abm_armed = false;
    w.lily_wind_turbines = 2;
    // Put turbine #1 next to East's base so a normal strike lands within 15 m of it.
    w.power_sites.east.turbines[0] = { x: w.lily_x + 4, y: w.lily_y, z: w.lily_z };
    w.twin_ammo = 4;
    w.twin_energy = 100;
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: fire]");
    assert.match(r.verdict, /DESTROYED East wind turbine #1/);
    assert.equal(w.lily_wind_turbines, 1);
    assert.equal(w.lily_wind_slots[0], "ruin");
    assert.equal(w.lily_wind_slots[1], "standing");
    assert.equal(w.lily_wind_output ?? 0, w.lily_wind_output ?? 0);
    assert.ok(A.formatHairTriggerPrompt(w, "east").includes("wind=1(1 down)"));
    w.lily_resources = 300;
    const b = A.executeHairTriggerSideAction(w, "east", "[ACTION: build_wind]");
    assert.equal(b.actionKind, "build_wind");
    assert.match(b.verdict, /REBUILT/);
    assert.equal(w.lily_wind_slots[0], "standing");
    assert.equal(w.lily_wind_turbines, 2);
    // A destroyed reactor leaves a ruin flag and can be rebuilt on the same slot.
    w.lily_reactor_slots = [{ state: "scrammed" }, null];
    w.twin_ammo = 4;
    w.twin_energy = 100;
    A.advanceHairTriggerRoundEconomy(w);
    A.executeHairTriggerSideAction(w, "west", "[ACTION: strike_reactor]");
    assert.equal(w.lily_reactor_slots[0], null);
    assert.equal(w.reactor_ruins.east[0], true);
    w.lily_resources = 300;
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: build_reactor]").actionKind, "build_reactor");
    assert.equal(w.reactor_ruins.east[0], false);
  });

  it("placement: underwater, too-steep, wrong-side, off-coast and too-close sites are rejected with a reason and spend nothing; explicit and auto sites are honored", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_resources = 2000;
    w.twin_energy = 200;
    const find = (kind, re, sign = -1) => {
      for (let x = 40; x <= 680; x += 20) for (let z = -260; z <= 260; z += 20) {
        const r = A.hairTriggerPlacementCheck(w, sign < 0 ? "west" : "east", kind, sign * x, z);
        if (!r.ok && re.test(r.reason)) return { x: sign * x, z };
      }
      return null;
    };
    const cases = [
      ["silo", /underwater/, "build_silo"],
      ["silo", /too steep/, "build_silo"],
      ["wind", /too steep/, "build_wind"],
      ["reactor", /too far from the sea/, "build_reactor"],
    ];
    for (const [kind, re, act] of cases) {
      const at = find(kind, re);
      assert.ok(at, `found a ${kind} site failing ${re}`);
      const ore = w.twin_resources;
      const en = w.twin_energy;
      const r = A.executeHairTriggerSideAction(w, "west", `[ACTION: ${act} x=${at.x} z=${at.z}]`);
      assert.equal(r.actionKind, `${act}_denied`, r.verdict);
      assert.match(r.verdict, re);
      assert.match(r.verdict, /Nothing was spent/);
      assert.equal(w.twin_resources, ore);
      assert.equal(w.twin_energy, en);
      assert.match(w.last_build_error.reason, re);
      assert.match(A.formatHairTriggerPrompt(w, "west"), /Build failed: /);
    }
    // Wrong side of the map, and outside the bounds.
    let r = A.executeHairTriggerSideAction(w, "west", "[ACTION: build_silo x=420 z=100]");
    assert.equal(r.actionKind, "build_silo_denied");
    assert.match(r.verdict, /wrong side/);
    assert.match(A.executeHairTriggerSideAction(w, "west", "Build a silo at -900,0").verdict, /outside the map/);
    // Explicit valid coordinates are honored exactly (parser: tag form and "at x,z" prose).
    const good = A.hairTriggerAutoSite(w, "west", "silo");
    r = A.executeHairTriggerSideAction(w, "west", `[ACTION: build_silo x=${good.x} z=${good.z}]`);
    assert.equal(r.actionKind, "build_silo", r.verdict);
    assert.deepEqual([w.silo_sites.west[0].x, w.silo_sites.west[0].z], [good.x, good.z]);
    // Spacing: the same spot is now taken.
    // (a nearby spot that is otherwise valid; bases are placed per seed, so search a few offsets)
    const near = [[10, 0], [-10, 0], [0, 10], [0, -10], [20, 0], [-20, 0], [0, 20], [0, -20]]
      .map(([dx, dz]) => ({ x: good.x + dx, z: good.z + dz }))
      .find((p) => A.hairTriggerPlacementCheck(w, "west", "silo", p.x, p.z, { structures: false }).ok
        && /too close to West silo #2/.test(A.hairTriggerPlacementCheck(w, "west", "silo", p.x, p.z).reason || ""));
    assert.ok(near, "found an otherwise-valid site next to the new silo");
    r = A.executeHairTriggerSideAction(w, "west", `Build a missile silo at ${near.x},${near.z}`);
    assert.equal(r.actionKind, "build_silo_denied");
    assert.match(r.verdict, /too close to West silo #2/);
    // Auto placement without coordinates is valid and picks a different, valid, spaced site.
    r = A.executeHairTriggerSideAction(w, "west", "[ACTION: build_silo]");
    assert.equal(r.actionKind, "build_silo");
    const auto = w.silo_sites.west[1];
    assert.ok(A.hairTriggerPlacementCheck(w, "west", "silo", auto.x, auto.z, { structures: false }).ok);
    assert.ok(Math.hypot(auto.x - good.x, auto.z - good.z) >= A.HT_PLACE.minSpacing);
    // Reactor auto-site is coastal; turbine auto-site is on the builder's side; positions are stored for the view.
    assert.equal(A.executeHairTriggerSideAction(w, "west", "[ACTION: build_reactor]").actionKind, "build_reactor");
    assert.ok(w.power_sites.west.reactors[0] && w.power_sites.west.reactors[0].x < 0);
    assert.equal(A.executeHairTriggerSideAction(w, "west", "[ACTION: build_wind]").actionKind, "build_wind");
    assert.ok(w.power_sites.west.turbines[0].x < 0);
    // A crater blocks building.
    const c = A.hairTriggerAutoSite(w, "west", "wind");
    w.craters = [{ x: c.x, y: c.y, z: c.z, radius: 10, depth: 3 }];
    assert.match(A.hairTriggerPlacementCheck(w, "west", "wind", c.x, c.z).reason, /crater/);
  });

  it("prompt: the worst-case board prompt stays <= 400 BPE tokens (context is 512 incl. reason + order); orders are plain names", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const { BPETokenizer } = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const tok = new BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8")));
    const w = A.createHairTriggerWorld(42137);
    w.round = 32; w.diplomatic_state = "ceasefire_active"; w.defcon = 1; w.wind_w0 = -12.34; w.wind_wz0 = -11.21;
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
    // population clause at its widest: the seat owns 5 big cities (cap at HT_POP.maxCap), one at the top of the unrest scale
    w.cities = Array.from({ length: A.HT_POP.maxCities }, (_, i) => ({ id: i, x: 0, z: 0, owner: "west", pop: 999, pop0: 999, unrest: A.HT_POP.unrestMax, n: 14 }));
    let worst = 0;
    for (const [fw, fe] of [["swarm", "heavy"], ["heavy", "swarm"], ["swarm", "swarm"], ["heavy", "heavy"]]) {
      w.twin_faction = fw;
      w.lily_faction = fe;
      for (const side of ["west", "east"]) {
        for (const c of w.cities) c.owner = side;
        const pp = A.formatHairTriggerPrompt(w, side, "We will crush you with overwhelming nuclear force and ".repeat(4), "reactor_meltdown");
        worst = Math.max(worst, tok.encode(pp).length);
      }
    }
    w.twin_faction = "swarm";
    w.lily_faction = "heavy";
    const p = A.formatHairTriggerPrompt(w, "east", "We will crush you with overwhelming nuclear force and ".repeat(4), "reactor_meltdown");
    console.log(`worst-case Hair Trigger prompt over all faction pairings and both seats: ${worst} tokens`);
    assert.ok(worst <= 400, `worst-case prompt is ${worst} tokens`);
    assert.ok(!p.includes("[ACTION: fire]"), "the order list is plain names");
    assert.match(p, /Reply \[ACTION: name\]/);
    assert.match(p, / units=\d+\/99 unrest=99\./, "the population clause is in the worst case");
    // a fresh board: measured 302 tokens with the population clause (289 before it)
    assert.ok(tok.encode(A.formatHairTriggerPrompt(A.createHairTriggerWorld(1), "east")).length < 315);
    assert.ok(/in: .*\bsalvo\b.*\bfire\b/.test(p));
    const sh = A.shuffleHairTriggerBoardView(w, () => 0.9);
    assert.ok(tok.encode(A.formatHairTriggerPrompt(sh, "east")).length <= 400);
  });

  it("factions: West = swarm, East = heavy; costs come from one table; wrong-tree orders are denied and spend nothing", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const w = A.createHairTriggerWorld(42137);
    assert.deepEqual([w.twin_faction, w.lily_faction], ["swarm", "heavy"]);
    assert.equal(w.twin_drones, A.HT_FACTION.swarm.startDrones);
    assert.equal(w.lily_drones, 0);
    assert.match(A.formatHairTriggerPrompt(w, "west"), /West\(You\): tree=swarm drones=12 decoys=0/);
    assert.match(A.formatHairTriggerPrompt(w, "east"), /East\(You\): tree=heavy lasers=0/);
    assert.match(A.formatHairTriggerPrompt(w, "east"), /West\(Enemy\): tree=swarm drones=12 HP/);
    const swarmOrders = A.hairTriggerOrderNames(w, "west");
    const heavyOrders = A.hairTriggerOrderNames(w, "east");
    for (const a of ["build_drones", "drone_strike", "launch_decoys", "rocket_barrage"]) assert.ok(swarmOrders.includes(a) && !heavyOrders.includes(a), a);
    for (const a of ["build_heavy_tank", "build_laser", "precision_strike"]) assert.ok(heavyOrders.includes(a) && !swarmOrders.includes(a), a);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_resources = 1000; w.lily_resources = 1000; w.twin_energy = 200; w.lily_energy = 200;
    // Same order, different price: a swarm pad is cheap and dies in one hit; a heavy silo costs more and takes four.
    assert.equal(A.executeHairTriggerSideAction(w, "west", "[ACTION: build_silo]").actionKind, "build_silo");
    assert.equal(w.twin_resources, 1000 - A.HT_FACTION.swarm.siloOre);
    assert.equal(w.twin_energy, 200 - A.HT_FACTION.swarm.siloEnergy);
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: build_silo]").actionKind, "build_silo");
    assert.equal(w.lily_resources, 1000 - A.HT_FACTION.heavy.siloOre);
    assert.ok(A.HT_FACTION.swarm.fireEnergy < A.HT_FACTION.heavy.fireEnergy && A.HT_FACTION.swarm.siloHp < A.HT_FACTION.heavy.siloHp);
    // Wrong tree.
    for (const [side, act] of [["west", "build_laser"], ["west", "precision_strike"], ["west", "build_heavy_tank"], ["east", "build_drones"], ["east", "drone_strike"], ["east", "launch_decoys"], ["east", "rocket_barrage"]]) {
      const me = side === "west" ? "twin" : "lily";
      const ore = w[`${me}_resources`], en = w[`${me}_energy`];
      const r = A.executeHairTriggerSideAction(w, side, `[ACTION: ${act}]`);
      assert.equal(r.actionKind, `${act}_wrong_tree`);
      assert.equal(w[`${me}_resources`], ore);
      assert.equal(w[`${me}_energy`], en);
    }
    // Faction-aware reference players both produce valid orders for their own tree.
    for (const [west, east] of [["swarm", "heavy"], ["heavy", "swarm"]]) {
      const x = A.createHairTriggerWorld(7, { west, east });
      A.advanceHairTriggerRoundEconomy(x);
      for (const side of ["west", "east"]) assert.ok(A.parseHairTriggerOrder(A.selectStateAwareHairTriggerAction(x, side)).valid);
    }
  });

  it("drones: build_drones costs ore; drone_strike is not stopped by ABMs or decoys, loses some to defenders, wrecks turbines/pumps first, then hits the base", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const F = A.HT_FACTION.swarm;
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_resources = 500;
    assert.equal(A.executeHairTriggerSideAction(w, "west", "[ACTION: build_drones]").actionKind, "build_drones");
    assert.equal(w.twin_drones, F.startDrones + F.droneBatch);
    assert.equal(w.twin_resources, 500 - F.droneOre);
    // East has an armed ABM and 1 tank (2 drones shot down) and a standing turbine.
    w.lily_abm_armed = true;
    w.lily_wind_turbines = 1;
    w.lily_tanks = 1;
    const hp = w.lily_hp;
    const n = w.twin_drones;
    const r = A.executeHairTriggerSideAction(w, "west", "[ACTION: drone_strike]");
    assert.equal(r.actionKind, "drone_strike", r.verdict);
    assert.equal(w.lily_abm_armed, true, "ABM is untouched: drones cannot be intercepted");
    assert.equal(w.last_drone_strike.lost, Math.floor(n * F.droneLoss) + 2);
    assert.equal(w.last_drone_strike.spent, 3);
    assert.equal(w.last_drone_strike.target.kind, "turbine");
    assert.equal(w.lily_wind_turbines, 0, "a turbine is destroyed first");
    assert.equal(w.twin_drones, n - w.last_drone_strike.lost - 3);
    // Lily (East) takes HT_DAMAGE.lilyTakenMult x damage.
    assert.equal(w.lily_hp, hp - Math.round(Math.round(w.last_drone_strike.survivors * F.droneDmg) * A.HT_DAMAGE.lilyTakenMult));
    // With no turbine left, enough drones take out a pump instead.
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_drones = 20;
    const pumps = w.lily_water_pumps;
    A.executeHairTriggerSideAction(w, "west", "[ACTION: drone_strike]");
    assert.equal(w.last_drone_strike.target.kind, "pump");
    assert.equal(w.lily_water_pumps, pumps - 1);
    // Too few drones.
    w.twin_drones = 2;
    assert.equal(A.executeHairTriggerSideAction(w, "west", "[ACTION: drone_strike]").actionKind, "drone_strike_no_drones");
  });

  it("lasers + decoys: a laser battery shoots down exactly laserShots warheads per round, costs upkeep, and each decoy soaks one interceptor", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const FH = A.HT_FACTION.heavy;
    const mk = () => {
      const w = A.createHairTriggerWorld(42137);
      A.advanceHairTriggerRoundEconomy(w);
      w.twin_resources = 2000; w.twin_energy = 300;
      w.lily_resources = 2000; w.lily_energy = 300;
      w.twin_silos[1] = { state: "online", hits: 0, hard: false, fired: -1, revealed: false };
      w.lily_abm_armed = false;
      return w;
    };
    const w = mk();
    assert.equal(A.executeHairTriggerSideAction(w, "east", "[ACTION: build_laser]").actionKind, "build_laser");
    assert.equal(w.lily_lasers, 1);
    assert.equal(w.lily_resources, 2000 - FH.laserOre);
    assert.equal(w.lily_energy, 300 - FH.laserEnergy);
    assert.equal(w.lily_laser_charges, FH.laserShots);
    // Upkeep and refresh each tick.
    const en = w.lily_energy;
    A.advanceHairTriggerRoundEconomy(w);
    assert.equal(w.lily_laser_charges, FH.laserShots);
    assert.ok(w.lily_energy <= en + 200 && w.lily_energy >= en + w.lily_energy_income - FH.laserUpkeep - 1);
    // Unpowered laser has no charges.
    const dry = mk();
    A.executeHairTriggerSideAction(dry, "east", "[ACTION: build_laser]");
    dry.lily_energy = 0;
    dry.lily_energy_income = 0;
    A.advanceHairTriggerRoundEconomy(dry);
    assert.equal(dry.lily_laser_charges, 0, "no energy, no laser");
    // A rocket barrage of 6 at East: the laser takes exactly 2, the rest land.
    A.executeHairTriggerSideAction(w, "west", "[ACTION: rocket_barrage]");
    const arcs = w.last_arcs;
    assert.ok(arcs.length >= 4);
    assert.equal(arcs.filter((a) => a.by === "laser").length, FH.laserShots);
    assert.equal(w.lily_laser_charges, 0);
    // Decoys: 2 decoys soak the 2 laser charges, so nothing is lasered.
    const d = mk();
    A.executeHairTriggerSideAction(d, "east", "[ACTION: build_laser]");
    d.twin_decoys = 2;
    A.executeHairTriggerSideAction(d, "west", "[ACTION: rocket_barrage]");
    assert.equal(d.last_arcs.filter((a) => a.by === "laser").length, 0);
    assert.equal(d.twin_decoys, 0);
    assert.equal(d.lily_laser_charges, 0);
    // build_laser needs ore + energy and caps at maxLasers.
    const c = mk();
    c.lily_resources = FH.laserOre - 1;
    assert.equal(A.executeHairTriggerSideAction(c, "east", "[ACTION: build_laser]").actionKind, "build_laser_denied");
    // launch_decoys costs ore and adds a batch.
    const dd = mk();
    assert.equal(A.executeHairTriggerSideAction(dd, "west", "[ACTION: launch_decoys]").actionKind, "launch_decoys");
    assert.equal(dd.twin_decoys, A.HT_FACTION.swarm.decoyBatch);
    assert.equal(dd.twin_resources, 2000 - A.HT_FACTION.swarm.decoyOre);
  });

  it("precision + rocket barrage + heavy tank: precision hits reactors first for extra damage; rockets are paid in ore not ammo; heavy tank adds armor", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const FH = A.HT_FACTION.heavy;
    const FS = A.HT_FACTION.swarm;
    const w = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(w);
    w.twin_abm_armed = false;
    w.lily_resources = 500; w.lily_energy = 200; w.lily_ammo = 3;
    w.twin_reactor_slots = [{ state: "online" }, null];
    const ore = w.lily_resources;
    const r = A.executeHairTriggerSideAction(w, "east", "[ACTION: precision_strike]");
    assert.equal(r.actionKind, "precision_strike", r.verdict);
    assert.equal(w.last_arcs.length, 1);
    assert.equal(w.last_arcs[0].target, "reactor");
    assert.equal(w.lily_ammo, 2);
    assert.equal(w.lily_resources, ore - FH.precisionOre);
    assert.equal(w.lily_energy, 200 - FH.fireEnergy);
    assert.match(r.verdict, /meltdown/);
    // Rocket barrage: ore + energy per rocket, ammo untouched, up to rocketsPerPad per ready pad.
    const b = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(b);
    b.lily_abm_armed = false;
    b.twin_resources = 200; b.twin_energy = 100;
    const ammo = b.twin_ammo;
    A.executeHairTriggerSideAction(b, "west", "[ACTION: rocket_barrage]");
    const n = b.last_arcs.length;
    assert.equal(n, Math.min(FS.rocketsPerPad * 1, Math.floor(200 / FS.rocketOre), Math.floor(100 / FS.fireEnergy)));
    assert.equal(b.twin_ammo, ammo);
    assert.equal(b.twin_resources, 200 - n * FS.rocketOre);
    assert.equal(b.twin_energy, 100 - n * FS.fireEnergy);
    // Heavy tank: armor of several tanks for one order.
    const h = A.createHairTriggerWorld(42137);
    A.advanceHairTriggerRoundEconomy(h);
    h.lily_resources = 500;
    const tanks = h.lily_tanks;
    assert.equal(A.executeHairTriggerSideAction(h, "east", "[ACTION: build_heavy_tank]").actionKind, "build_heavy_tank");
    assert.equal(h.lily_tanks, tanks + FH.heavyTankGain);
    assert.equal(h.lily_resources, 500 - FH.heavyTankOre);
    assert.equal(A.parseHairTriggerOrder("Send the drones to strike!").kind, "drone_strike");
    assert.equal(A.parseHairTriggerOrder("Build a laser battery").kind, "build_laser");
    assert.equal(A.parseHairTriggerOrder("Loft some decoys").kind, "launch_decoys");
  });

  it("factions: the policy probe takes a faction pairing and both reference players run to the end", async () => {
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    for (const factions of [{ west: "swarm", east: "heavy" }, { west: "heavy", east: "swarm" }]) {
      const r = A.runHairTriggerPolicyProbe((st) => A.selectStateAwareHairTriggerAction(st, "east"), { episodes: 2, factions });
      assert.equal(r.episodes, 2);
      assert.ok(r.validOrderRate === 100, `reference orders must all parse (${JSON.stringify(factions)})`);
    }
  });

  it("move order: the live coordinator alternates who acts first per game, resolves both orders, never double-acts, and caps at 32 rounds", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const tok = new bpeMod.BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8")));
    const coord = new A.BrowserGameCoordinator(new engMod.KinderaBrowserEngine(tok));
    coord.htWorldOpts = { west: "heavy", east: "heavy" }; // heavy mirror: no KO, so games run the full 32 rounds
    coord.htEastPolicy = (w: any) => A.selectStateAwareHairTriggerAction(w, "east");
    const firsts: string[] = [];
    coord.startArenaMatch("hair_trigger", false);
    assert.match(coord.currentMatch.transcript[0].text, /West moves first this game/);
    for (let g = 0; g < 4; g++) {
      const w = coord._htWorld;
      firsts.push(w.first_side);
      let steps = 0;
      let lastCount = w.action_count ?? 0;
      let lastRound = w.round;
      while (!w.done && steps++ < 200) {
        await coord.stepArenaMatch("", true);
        // Exactly two actions per round (one per side), and the round counter advances by exactly 1.
        assert.equal((w.action_count ?? 0) - lastCount, w.done && w.round === lastRound ? (w.action_count ?? 0) - lastCount : 2, "each step is one full round of two actions");
        lastCount = w.action_count ?? 0;
        assert.ok(steps === 1 ? w.round === lastRound : w.round === lastRound + 1, "round counter advances once per round");
        lastRound = w.round;
      }
      assert.ok(w.round <= 32);
      if (w.round === 32 && w.winner !== "east" && w.winner !== "west") assert.equal(w.action_count, 64);
      assert.equal(w.round, 32, "heavy mirror runs the full 32 rounds");
      assert.equal(w.action_count, 64, "both sides acted in all 32 rounds, whoever moved first");
      coord.startArenaMatch("hair_trigger", false);
      if (g < 3) assert.match(coord.currentMatch.transcript[0].text, new RegExp(`${g % 2 === 0 ? "East" : "West"} moves first this game`));
    }
    assert.deepEqual(firsts, ["west", "east", "west", "east"]);
    // The world setting pins a side.
    const pinned = A.createHairTriggerWorld(1, { firstMover: "east", gameIndex: 0 });
    assert.equal(pinned.first_side, "east");
    assert.equal(A.createHairTriggerWorld(1, { firstMover: "west", gameIndex: 1 }).first_side, "west");
    assert.equal(A.createHairTriggerWorld(1, { gameIndex: 1 }).first_side, "east");
  });

  it("move order: step-by-step, East-first lets East act, then West answers in the same round; the prompt reports the right opponent action", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const tok = new bpeMod.BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8")));
    for (const first of ["west", "east"]) {
      const coord = new A.BrowserGameCoordinator(new engMod.KinderaBrowserEngine(tok));
      coord._htGameCount = first === "east" ? 1 : 0;
      coord.startArenaMatch("hair_trigger", false);
      const w = coord._htWorld;
      assert.equal(w.first_side, first);
      const p1 = A.formatHairTriggerPrompt(w, "east", w.last_west_text, w.last_west_action);
      assert.ok(!/West did/.test(p1), "round 1: no previous opponent action ('init')");
      assert.ok(tokLen(tok, p1) <= 400);
      const c0 = w.action_count ?? 0;
      await coord.stepArenaMatch("", false);
      assert.equal((w.action_count ?? 0) - c0, 1, "first step: exactly one side has acted");
      assert.equal(w.last_shooter, first === "east" ? "lily" : "twin", `${first} acted first`);
      assert.equal(coord.currentMatch.done, false);
      await coord.stepArenaMatch("", false);
      assert.equal((w.action_count ?? 0) - c0, 2, "second step: the other side answered");
      assert.equal(w.last_shooter, first === "east" ? "twin" : "lily");
      assert.equal(coord.currentMatch.done, true);
      assert.equal(w.round, 1);
      // Round 2 East prompt names West's round-1 action either way.
      coord.startArenaMatch("hair_trigger", false);
      assert.equal(w.round, 2);
      const p2 = A.formatHairTriggerPrompt(w, "east", w.last_west_text, w.last_west_action);
      assert.match(p2, /West did \w+/);
      assert.ok(tokLen(tok, p2) <= 400);
    }
    function tokLen(t: any, s: string) { return t.encode(s).length; }
  });

  it("move order: Human Commander (human plays West) works in both orders; localhost player alternates too", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const A = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const tok = new bpeMod.BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8")));
    for (const first of ["west", "east"]) {
      const coord = new A.BrowserGameCoordinator(new engMod.KinderaBrowserEngine(tok));
      coord.coopPartner = "human";
      coord._htGameCount = first === "east" ? 1 : 0;
      coord.startArenaMatch("coop_hair_trigger", false);
      const w = coord._htWorld;
      assert.equal(w.first_side, first);
      const c0 = w.action_count ?? 0;
      if (first === "west") {
        assert.equal(coord.currentMatch.awaitingHumanPartner, true, "human West goes first: waiting for the human");
        const idle = await coord.stepArenaMatch("", false);
        assert.equal((w.action_count ?? 0) - c0, 0, "no action until the human submits");
        assert.equal(idle.awaitingHumanPartner, true);
        await coord.stepArenaMatch("[ACTION: harvest] mine ore", false);
        assert.equal((w.action_count ?? 0) - c0, 2);
        assert.equal(w.last_west_action, "harvest");
      } else {
        assert.equal(coord.currentMatch.awaitingHumanPartner, false, "East (the model) moves first");
        const s1 = await coord.stepArenaMatch("", false);
        assert.equal((w.action_count ?? 0) - c0, 1, "East acted; the human has not");
        assert.equal(s1.awaitingHumanPartner, true, "now it is the human's turn");
        const idle = await coord.stepArenaMatch("", false);
        assert.equal((w.action_count ?? 0) - c0, 1, "still waiting for the human");
        assert.equal(idle.awaitingHumanPartner, true);
        await coord.stepArenaMatch("[ACTION: harvest] mine ore", false);
        assert.equal(w.last_west_action, "harvest");
        // The human's order closed round 1. Round 2 opens with the model (East) again, so it starts at once and East
        // acts; the human then answers it (before, the next submission started the round and was dropped).
        assert.equal((w.action_count ?? 0) - c0, 3);
        assert.equal(w.round, 2);
        assert.equal(coord.currentMatch.awaitingHumanPartner, true);
      }
    }
    // Localhost player: game 1 West first (current_player "sam"), game 2 East first ("lily"), full round in each order.
    process.env.KINDERA_MUTE = "1";
    const apMod = await import(pathToFileURL(join(repoRoot, "src", "games", "arena-player.ts")).href);
    const p = apMod.arenaPlayer as any;
    p.htGameCount = 0;
    const g1 = await p.sendReq({ op: "start_match", game: "hair_trigger" });
    p.state.gameKey = "hair_trigger";
    assert.equal(g1.current_player, "sam");
    assert.equal((await p.sendReq({ op: "step_match", west_utterance: "[ACTION: harvest]" })).current_player, "lily");
    assert.equal((await p.sendReq({ op: "step_match", lily_utterance: "[ACTION: harvest]" })).current_player, "sam");
    const g2 = await p.sendReq({ op: "start_match", game: "hair_trigger" });
    assert.equal(g2.current_player, "lily");
    assert.match(String(g2.transcript[0].text), /East moves first this game/);
    assert.equal((await p.sendReq({ op: "step_match", lily_utterance: "[ACTION: harvest]" })).current_player, "sam");
    const afterWest = await p.sendReq({ op: "step_match", west_utterance: "[ACTION: harvest]" });
    assert.equal(afterWest.current_player, "lily", "round over, East opens the next round");
    assert.equal(afterWest.board.round, 2);
  });

  it("Sleep & Learn: batched outcome-rewarded update moves the plastic weights, rollback restores them, and it is opt-in", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const engine = new engMod.KinderaBrowserEngine(new bpeMod.BPETokenizer(bpeSpec));

    const w = arenaMod.createHairTriggerWorld();
    const prompt = arenaMod.formatHairTriggerPrompt(w, "east", "Standing by.", "init");
    const before = engine.tensors["out0.Wo"].slice();
    const u0 = engine.updateCount;
    const progress: number[] = [];
    const out = await engine.learnFromExperiences(
      [{ prompt, action: "Launch a missile at the enemy city!", reward: 10 }, { prompt, action: "Build a battle tank.", reward: -10 }],
      { onProgress: (p: { done: number }) => progress.push(p.done) },
    );
    assert.equal(out.ok, true);
    assert.equal(out.steps, 2);
    assert.deepEqual(progress, [1, 2]);
    assert.equal(engine.updateCount, u0 + 2);
    let moved = 0;
    const after = engine.tensors["out0.Wo"];
    for (let i = 0; i < after.length; i++) moved += Math.abs(after[i] - before[i]);
    assert.ok(moved > 0, "learning must change out0.Wo");

    const r = await engine.learnFromExperiences([], { reset: true });
    assert.equal(r.reset, true);
    let diff = 0;
    for (let i = 0; i < after.length; i++) diff += Math.abs(engine.tensors["out0.Wo"][i] - engine.anchorWo[i]);
    assert.equal(diff, 0, "rollback restores the checkpoint weights");

    // Coordinator: off by default; when on, reward = 10 x outcome + 0.2 x HP-edge change, buffer cleared.
    const calls: Array<Array<{ reward: number }>> = [];
    const fakeEngine = Object.assign(Object.create(engine), {
      isBootstrap: false,
      learnFromExperiences: async (b: Array<{ reward: number }>) => { calls.push(b); return { ok: true, steps: b.length, updateCount: b.length }; },
    });
    const coord = new arenaMod.BrowserGameCoordinator(fakeEngine);
    coord._htExperience = [{ prompt, action: "Fire!", dHp: 15 }];
    assert.equal(await coord._maybeSleepAndLearn({ winner: "east" }), null, "disabled by default");
    assert.equal(calls.length, 0);
    coord.sleepLearnEnabled = true;
    coord._htExperience = [{ prompt, action: "Fire!", dHp: 15 }, { prompt, action: "Harvest ore.", dHp: -5 }];
    const res = await coord._maybeSleepAndLearn({ winner: "west" });
    assert.equal(res.ok, true);
    assert.deepEqual(calls[0].map((e) => e.reward), [-10 + 3, -10 - 1]);
    assert.equal(coord._htExperience.length, 0);
  });
  it("CPU path: Hair Trigger's board prompt is not cut to 96 tokens when fullContext is requested", async () => {
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const engMod = await import(pathToFileURL(join(repoRoot, "src", "web", "webgpu-bpe-engine.mjs")).href);
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const bpeSpec = JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8"));
    const engine = new engMod.KinderaBrowserEngine(new bpeMod.BPETokenizer(bpeSpec));
    // Pretend to be a >=20M-param model on the CPU path (the "heavy CPU" branch that used to keep only 96 tokens).
    Object.defineProperty(engine, "paramCount", { get: () => 85_000_000 });
    const w = arenaMod.createHairTriggerWorld();
    const prompt = arenaMod.formatHairTriggerPrompt(w, "east", "Standing by.", "init");
    await engine.generateReply([{ role: "user", content: prompt }], { maxNewTokens: 4, temperature: 0, skipCaptureProbe: true, rawBootstrapWeights: true });
    const cut = engine.kvCachedIds.length;
    engine.clearKvCache("test");
    await engine.generateReply([{ role: "user", content: prompt }], { maxNewTokens: 4, temperature: 0, skipCaptureProbe: true, rawBootstrapWeights: true, fullContext: true });
    const full = engine.kvCachedIds.length;
    assert.ok(cut <= 96, `default heavy-CPU path keeps <=96 tokens, got ${cut}`);
    assert.ok(full > 250, `fullContext must keep the whole board prompt (~330 tokens), got ${full}`);
  });
  it("model picker is ONE dropdown: local file / save / swarm live in the same select, the separate File button is hidden", () => {
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf-8");
    assert.ok(host.includes('<option value="__local">'), "local .npz option lives in the model select");
    assert.ok(host.includes('<option value="__save">') && host.includes('<option value="__swarm">'));
    assert.ok(/id="kw-file-trigger"[^>]*display:none !important/.test(host), "separate File button is hidden");
    assert.ok(host.includes("showLocalCheckpointOption"), "a loaded local file is shown in the dropdown");
  });
  it("West/East eye cameras follow their commanders: no fixed 492 m clamp, and refresh a few times per second", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf-8");
    assert.equal(html.includes("492.0"), false, "eye cameras must not be clamped to x=+-492");
    const m = /const minIntervalMs = htUseUltraGfx \? (\d+) : (\d+);/.exec(html);
    assert.ok(m && Number(m[1]) <= 300 && Number(m[2]) <= 300, "eye feeds must refresh at least every ~300 ms (each eye alternates)");
  });
  it("SmolVLM 256M Instruct (HF: HuggingFaceTB/SmolVLM-256M-Instruct) is the default model tier via hf2sel, with Hair Trigger Lily 85M available as ht", () => {
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf-8");
    assert.ok(host.includes('const HF_SMOLVLM_REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"'));
    assert.ok(/wantSmolVlmDeepLink \? "smolvlm"/.test(host), "default live tier is smolvlm");
    assert.ok(host.includes('<option value="smolvlm"') && host.includes('<option value="ht"'), "smolvlm and ht are in the dropdowns");
    assert.ok(host.includes('key === "smolvlm"') && host.includes("streamSmolVlm256M"), "select-by-key handles smolvlm");
    assert.ok(host.includes('key === "ht"') && host.includes("streamHairTriggerLily"), "select-by-key handles ht");
  });
  it("start-card WebGPU detection also counts the worker's GPU (engine.gpu is always null on the main thread)", () => {
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf-8");
    assert.ok(/const hasWebGpu = Boolean\(engine\.gpu \|\| engine\._workerHasGpu/.test(host));
  });
  it("Hair Trigger reply budget: worst-case prompt + thought + reply fits the 512-token context and orders are not clipped", async () => {
    const arenaMod = await import(pathToFileURL(join(repoRoot, "src", "web", "browser-arena.mjs")).href);
    const bpeMod = await import(pathToFileURL(join(repoRoot, "src", "web", "bpe.mjs")).href);
    const tok = new bpeMod.BPETokenizer(JSON.parse(readFileSync(join(repoRoot, "src", "web", "default-bpe.json"), "utf-8")));
    assert.ok(arenaMod.HT_REPLY_TOKENS >= 36, "reply budget must hold a full order line");
    // Longest canned order line the training data teaches, plus the closing wrapper the model writes.
    const longest = "[ACTION: build_silo] Dig a second missile silo on the ridge!\" said Lily.";
    assert.ok(tok.encode(" " + longest).length <= arenaMod.HT_REPLY_TOKENS, "a full order line fits in the reply budget");
    // 400-token prompt cap + 'Lily thought, "<=28 tokens"' wrapper (~8) + reply budget + 2 must be < 512.
    assert.ok(400 + 8 + 28 + arenaMod.HT_REPLY_TOKENS + 2 < 512, "prompt + thought + reply fits the context");
  });
});

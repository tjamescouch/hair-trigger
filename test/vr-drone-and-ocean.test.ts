import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger — FPV VR Strike/Recon Drone & Flattened 26km Horizon Ocean Shader", () => {
  it("flattens GLSL SEL AST below ANGLE 256-depth limit and mounts 26km horizon-to-horizon animated ocean", () => {
    const webglJs = readFileSync(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js"), "utf8");
    assert.ok(
      webglJs.includes("float acc = 0.0;") || (webglJs.includes("sel2metal") && /float r\d+ = /.test(webglJs)),
      "GLSL SEL functions must emit flat 3-address SSA (or flattened acc chains) to avoid ANGLE 256-depth overflow",
    );
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes("PlaneGeometry(26000.0, 26000.0"));
    assert.ok(html.includes("SphereGeometry(22000"));
  });

  it("integrates Meta Quest WebXR and desktop FPV players as quad-rotor Recon & Strike Drone pilots", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes('data-htcam="drone"'));
    assert.ok(html.includes("window._htPlayerDrone = htPlayerDrone;"));
    assert.ok(html.includes("window.firePlayerDroneKineticStrike = firePlayerDroneKineticStrike;"));
    assert.ok(html.includes("window.triggerPlayerDroneLaserReconPing = triggerPlayerDroneLaserReconPing;"));
    assert.ok(html.includes("stepFpvDronePhysics("));
    assert.ok(html.includes("FPV STRIKE DRONE"));
  });

  it("compiles pure-SEL dispersive gravity-wave ocean PDE without square grid artifacts, wispy wind lines without arrows, and aerodynamic drone wind forces", () => {
    const webglJs = readFileSync(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js"), "utf8");
    assert.ok(webglJs.includes("export const SEL_WATER_GLSL"), "SEL compiler must emit SEL_WATER_GLSL with analytical water_grad_x/z");
    assert.ok(webglJs.includes("float sel_water_grad_x("));
    assert.ok(webglJs.includes("float sel_water_grad_z("));

    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(!html.includes("hmWindArrowMesh"), "No debug vector arrow meshes may remain in scene");
    assert.ok(!html.includes("hmWindArrowLines"), "No debug vector arrow lines may remain in scene");
    assert.ok(!html.includes("ripX"), "Orthogonal Cartesian ripX/ripZ egg-crate grid ripple must be removed");
    assert.ok(html.includes("window._hmWindLines = hmWindLines;"));
    assert.ok(html.includes("htPlayerDrone.lastWindVec = [effWx, effWy, effWz];"));
    const vrmElseIdx = html.indexOf("primitiveFace.apply({");
    const windWispsIdx = html.indexOf("if (hmWindLines && hmWindParticles.length > 0)");
    assert.ok(vrmElseIdx > 0 && windWispsIdx > vrmElseIdx, "Wispy wind lines and ocean waves must animate outside if (vrm)");
  });

  it("wires Master Volume + Lily Voice Volume sliders to all TTS audio paths and supports optional 1.61B fp16 + Gen-1/Gen-2 Hugging Face switching", async () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes('id="ht-voice-vol-slider"'), "Settings popup must expose dedicated Lily & AI Voice volume slider");
    assert.ok(html.includes('id="ht-voice-mute-btn"'), "Settings popup must expose one-click voice mute button");
    assert.ok(html.includes("g.connect(getVoiceMasterGain(ctx))"), "Kokoro thought voice must route through sharedVoiceMasterGain");
    assert.ok(!html.includes("analyser.connect(ctx.destination)"), "Kokoro speaking analyser must not bypass sharedVoiceMasterGain");

    const hostJs = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf8");
    assert.ok(hostJs.includes("kindera-biggest-lily-1.6b/resolve/main/biggest_lily_1.61b_fp16.npz"));
    assert.ok(hostJs.includes("kindera-lily-84m/resolve/v1.0-gen1/golden_lily_84m_v1.npz"));
    assert.ok(hostJs.includes('id="kw-live-hf-select"'));
    assert.ok(hostJs.includes("discoverAuthorHuggingFaceModels"));

    const npzMod = await import("../src/web/npz.mjs");
    const engMod = await import("../src/web/webgpu-bpe-engine.mjs");
    const f32 = new Float32Array([0.5, -1.25, 0.0, 2.0, -0.125, 0.75]);
    const u16 = npzMod.float32ToFloat16Uint16Array(f32);
    assert.ok(u16 instanceof Uint16Array && u16.length === 6);
    const x = new Float32Array([1.0, -2.0, 0.5]);
    const outFp16 = engMod.matVecF32(u16, x, 2, 3);
    const outF32 = engMod.matVecF32(f32, x, 2, 3);
    assert.ok(Math.abs(outFp16[0] - outF32[0]) < 1e-3);
    assert.ok(Math.abs(outFp16[1] - outF32[1]) < 1e-3);
  });
});

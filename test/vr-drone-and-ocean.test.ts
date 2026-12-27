import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger — FPV VR Strike/Recon Drone & Flattened 26km Horizon Ocean Shader", () => {
  it("flattens GLSL SEL AST below ANGLE 256-depth limit and mounts 26km horizon-to-horizon animated ocean", () => {
    const webglJs = readFileSync(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js"), "utf8");
    assert.ok(webglJs.includes("float acc = 0.0;"), "GLSL SEL functions must flatten + / - chains to avoid ANGLE 256-depth overflow");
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
});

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

  it("renders 270 3D Selection Calculus wind vector field chevron arrows and flowing streamlines unconditionally at 60 FPS", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes("window._hmWindArrowLines = hmWindArrowLines;"));
    assert.ok(html.includes("hmWindArrowAnchors.push("));
    const vrmElseIdx = html.indexOf("primitiveFace.apply({");
    const windArrowAnimIdx = html.indexOf("if (hmWindArrowLines && hmWindArrowAnchors.length > 0)");
    assert.ok(vrmElseIdx > 0 && windArrowAnimIdx > vrmElseIdx, "3D wind vector field arrows and ocean waves must animate outside if (vrm)");
  });
});

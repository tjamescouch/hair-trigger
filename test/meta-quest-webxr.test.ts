import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger — Meta Quest / Horizon OS WebXR Immersive VR Mode", () => {
  it("enables Three.js WebXR stereo loop, Meta Quest Touch locomotion, 4 VR vantages, and 3D world-space HUD", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes("renderer.xr.enabled = true;"));
    assert.ok(html.includes('renderer.xr.setReferenceSpaceType("local-floor");'));
    assert.ok(html.includes("renderer.setAnimationLoop(frame);"));
    assert.ok(!html.includes("requestAnimationFrame(frame);"));
    assert.ok(html.includes('id="ht-vr-btn"'));
    assert.ok(html.includes('pill.id = "ht-quest-vr-pill";'));
    assert.ok(html.includes("window.toggleMetaQuestVR = toggleMetaQuestVR;"));
    assert.ok(html.includes("XR_VANTAGE_PRESETS"));
    assert.ok(html.includes("xrWorldHudSprite"));
    assert.ok(html.includes('isSessionSupported("immersive-vr")'));
    assert.ok(html.includes("function readXrHandTrackingInputs(session, xrFrame, refSpace)"), "controller-free WebXR hand-tracking gesture support");
    assert.ok(html.includes("out.wingPlaneActive = true;") && html.includes("bankAngle") && html.includes("yawAngle"), "two-hand wing-plane attitude flight controls");
    assert.ok(html.includes('"index-finger-tip"') && html.includes('"thumb-tip"'), "pinch gesture detection");
    assert.ok(html.includes("XR_HUD_CLOSE_BTN") && html.includes("✕ CLOSE"), "interactive 3D VR HUD close button");
    assert.ok(html.includes("XR_HUD_EXIT_BTN") && html.includes("⎋ EXIT VR"), "interactive 3D VR HUD exit VR button");
    assert.ok(html.includes("function hitTestXrWorldHudRay(orig, dir)") && html.includes("window.dismissXrWorldHud = dismissXrWorldHud;"), "bare-hand & controller ray-pinch HUD button dismissal");
    assert.ok(html.includes('id="ht-cam-viscosity"') && html.includes('value="0.90"') && html.includes("const HT_DEFAULT_CAM_VISCOSITY = 0.90;") && html.includes("window.applyHairTriggerCameraViscosity = applyHairTriggerCameraViscosity;"), "camera viscosity slider in Settings defaults to 0.90");
  });
});

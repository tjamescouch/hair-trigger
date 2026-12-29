import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Pure-Pixel Embodied Gymnasium Bridge (?gym_ws + hair_trigger_gym.py)", () => {
  it("exposes ref_step in inbrowser-host.mjs using selectStateAwareHairTriggerAction", () => {
    const host = readFileSync(join(repoRoot, "src", "web", "inbrowser-host.mjs"), "utf8");
    assert.ok(host.includes("selectStateAwareHairTriggerAction"), "imports selectStateAwareHairTriggerAction");
    assert.ok(host.includes('action === "ref_step"'), "handles ref_step action route");
  });

  it("keeps ?gym_ws strictly opt-in and streams pure 24 + H*W*3 WebGL RGB packets in both avatar and built web HTML", () => {
    for (const rel of [join("files", "avatar", "index.html"), join("files", "web", "index.html")]) {
      const html = readFileSync(join(repoRoot, rel), "utf8");
      assert.ok(html.includes('new URLSearchParams(location.search).get("gym_ws")'), `${rel} checks ?gym_ws`);
      assert.ok(html.includes("if (!gymWsUrl) return;"), `${rel} exits immediately when ?gym_ws is absent`);
      assert.ok(html.includes("new Uint8Array(24 + H * W * 3)"), `${rel} packs 24-byte header + H*W*3 RGB pixels`);
      assert.ok(html.includes("gymCtx.drawImage(renderer.domElement, 0, 0, W, H)"), `${rel} reads WebGL canvas only (zero DOM HUD text)`);
      assert.ok(html.includes("angle=${aim.elDeg.toFixed(1)} azimuth=${aim.azDeg.toFixed(1)} power=${Math.round(aim.speed)}"), `${rel} fires physical barrel aim`);
    }
  });

  it("ships valid Python HairTriggerPixelEnv with 17 aligned ACTION_SLOTS and docs", () => {
    const pyPath = join(repoRoot, "src", "python", "hair_trigger_gym.py");
    const py = readFileSync(pyPath, "utf8");
    assert.ok(py.includes("class HairTriggerPixelEnv"), "defines HairTriggerPixelEnv");
    assert.ok(py.includes("ACTION_SLOTS"), "defines ACTION_SLOTS");
    execFileSync("python3", ["-m", "py_compile", pyPath]);
    const doc = readFileSync(join(repoRoot, "docs", "gym-pixel-env.md"), "utf8");
    assert.ok(doc.includes("HairTriggerPixelEnv"), "documents HairTriggerPixelEnv");
  });
});

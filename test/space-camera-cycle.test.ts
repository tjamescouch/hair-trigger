import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");

describe("Hair Trigger — Spacebar cycles the 3D camera modes", () => {
  it("cycles through the camera buttons in order and wraps around", () => {
    const m = html.match(/function htNextCameraPreset\(current, cycle = htCameraPresetCycle\(\)\) \{[\s\S]*?\n\}/);
    assert.ok(m, "htNextCameraPreset present");
    const next = new Function(`${m[0].replace("cycle = htCameraPresetCycle()", "cycle")}; return htNextCameraPreset;`)();
    const modes = [...html.matchAll(/class="ht-cam-btn" data-htcam="([a-z]+)"/g)].map((x) => x[1]);
    // "walk" (👣, the human commander's first-person view) is hidden, and so out of the cycle, unless a human commands a side
    assert.deepEqual(modes, ["auto", "wide", "drone", "walk", "rocket", "west", "east"]);
    let cur = "auto";
    const seen = [];
    for (let i = 0; i < modes.length; i++) { cur = next(cur, modes); seen.push(cur); }
    assert.deepEqual(seen, ["wide", "drone", "walk", "rocket", "west", "east", "auto"]);
    assert.match(html, /filter\(\(b\) => b\.style\.display !== "none"\)/);
    assert.equal(next("unknown", modes), "auto");
  });

  it("ignores typing fields, prevents page scroll, only acts in the 3D world, shows a label", () => {
    const i = html.indexOf('if (ev.code !== "Space"');
    assert.ok(i > 0);
    const h = html.slice(i, i + 900);
    assert.match(h, /"INPUT"/);
    assert.match(h, /"TEXTAREA"/);
    assert.match(h, /isContentEditable/);
    assert.match(h, /if \(!hmRoomVisible\) return;/);
    assert.match(h, /ev\.preventDefault\(\)/);
    assert.match(h, /htShowCameraModeLabel\(next\)/);
    assert.ok(readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8").includes("htShowCameraModeLabel"), "files/web rebuilt");
  });
});

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");

function extract(name: string): string {
  const m = html.match(new RegExp(`function ${name}\\([^)]*\\) \\{[\\s\\S]*?\\n\\}`));
  assert.ok(m, `${name} present`);
  return m![0];
}

describe("Hair Trigger: drone camera mouse-look (desktop)", () => {
  const MAX = 85 * Math.PI / 180;
  const fns = new Function(
    `const HT_DRONE_LOOK_MAX_PITCH = ${MAX}; const HT_DRONE_LOOK_SENS = 0.0025;\n${extract("htDroneLookApply")}\n${extract("htDroneLookDir")}\nreturn { htDroneLookApply, htDroneLookDir };`,
  )();

  it("mouse right turns right, mouse up looks up, pitch clamps at +-85 deg, yaw wraps", () => {
    const look = { yaw: 0, pitch: 0 };
    fns.htDroneLookApply(look, 100, 0);
    assert.ok(look.yaw < 0, "drone yaw grows to the left, so mouse right lowers the look yaw");
    fns.htDroneLookApply(look, 0, -100);
    assert.ok(look.pitch > 0, "mouse up looks up");
    fns.htDroneLookApply(look, 0, -1e6);
    assert.ok(Math.abs(look.pitch - MAX) < 1e-12);
    fns.htDroneLookApply(look, 0, 1e6);
    assert.ok(Math.abs(look.pitch + MAX) < 1e-12);
    for (let i = 0; i < 50; i++) {
      fns.htDroneLookApply(look, 997, 0);
      assert.ok(look.yaw > -Math.PI - 1e-9 && look.yaw <= Math.PI + 1e-9, `yaw wrapped (${look.yaw})`);
    }
  });

  it("zero look offset reproduces the drone's forward line of sight; total pitch is clamped", () => {
    const yaw = 0.7, base = -0.12;
    const d = fns.htDroneLookDir(yaw, base, { yaw: 0, pitch: 0 });
    const want = [-Math.sin(yaw) * Math.cos(base), Math.sin(base), -Math.cos(yaw) * Math.cos(base)];
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(d[i] - want[i]) < 1e-12);
    assert.ok(Math.abs(Math.hypot(d[0], d[1], d[2]) - 1) < 1e-12);
    const up = fns.htDroneLookDir(yaw, base, { yaw: 0, pitch: MAX });
    assert.ok(Math.abs(Math.asin(up[1]) - (base + MAX)) < 1e-12);
    const down = fns.htDroneLookDir(yaw, -0.5, { yaw: 0, pitch: -MAX });
    assert.ok(Math.abs(Math.asin(down[1]) + MAX) < 1e-12, "never past -85 deg");
    const left = fns.htDroneLookDir(0, 0, { yaw: Math.PI / 2, pitch: 0 });
    assert.ok(Math.abs(left[0] + 1) < 1e-12, "look yaw +90 deg points to the drone's left (-X when facing -Z)");
  });

  it("is wired: off in VR, orbit controls disabled while active, recenter on C and on leaving the drone", () => {
    assert.match(extract("htDroneLookActive"), /htDroneFpvEnabled && hmRoomVisible && !renderer\.xr\?\.isPresenting/);
    assert.match(html, /orbitControls\.enabled = !htDroneLookOn;/);
    assert.match(html, /if \(htDroneLookOn\) camera\.lookAt\(orbitControls\.target\);\n\s*else orbitControls\.update\(\);/);
    assert.match(html, /requestPointerLock\(\)/);
    assert.match(html, /if \(k === "c" && htDroneFpvEnabled\) htDroneLookRecenter\(\);/);
    const leave = html.indexOf("  htDroneFpvEnabled = false;\n  htDroneLookRecenter();");
    assert.ok(leave > 0, "leaving the drone recenters the look");
    assert.match(html.slice(leave, leave + 300), /exitPointerLock/);
    assert.match(html, /\[Esc\] Release mouse/);
    assert.match(html, /data-htcam="drone" title="[^"]*Mouse Look · C Recenter\)"/);
    assert.ok(readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8").includes("htDroneLookApply"), "files/web rebuilt");
  });
});

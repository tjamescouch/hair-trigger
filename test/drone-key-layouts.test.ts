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
const layoutsSrc = html.match(/const HT_DRONE_KEY_LAYOUTS = \{[\s\S]*?\n\};/)?.[0];
assert.ok(layoutsSrc, "HT_DRONE_KEY_LAYOUTS present");

const { HT_DRONE_KEY_LAYOUTS, htDroneStickInputs, htDroneKeysTitle } = new Function(
  `${layoutsSrc}\n${extract("htDroneStickInputs")}\n${extract("htDroneKeysTitle")}\nreturn { HT_DRONE_KEY_LAYOUTS, htDroneStickInputs, htDroneKeysTitle };`,
)();

// The real flight model, run with flat terrain at 0 m, zero ambient wind, no units, and the drone being piloted.
class V3 {
  x = 0; y = 0; z = 0;
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
  length() { return Math.hypot(this.x, this.y, this.z); }
  addScaledVector(v: V3, s: number) { this.x += v.x * s; this.y += v.y * s; this.z += v.z * s; return this; }
}
const step = new Function(
  "htPlayerDrone",
  `const window = {}; const renderer = { xr: { isPresenting: false } }; const htDroneFpvEnabled = true; const hmRoomVisible = true;
   const hmWindParams = [0, 0, 0];
   const clamp = (v, a, b) => Math.max(a, Math.min(b, v)); const lerp = (a, b, t) => a + (b - a) * t;
   const evalSelWindFieldJS = () => [0, 0, 0]; const evalHairTriggerGradient = () => ({ gx: 0, gz: 0 });
   const evalHairTriggerMeters = () => 0; const getActiveBiomeSeaLevel = () => 0;
   ${extract("stepFpvDronePhysics")}
   return stepFpvDronePhysics;`,
);

function fly(stick: { pitch: number; roll: number; yaw: number; throttle: number }, seconds = 1.5) {
  const rot = { set() {} };
  const drone: any = {
    rotors: [], strikeCooldown: 0, strikeBeamTimer: 0, reconPingTimer: 0, strikeLine: {}, laserRing: {},
    root: { position: new V3(0, 200, 0), rotation: rot }, airframe: { rotation: rot },
    vel: new V3(), yaw: 0, pitchTilt: 0, rollTilt: 0,
  };
  const stepFn = step(drone);
  for (let i = 0; i < Math.round(seconds * 60); i++) stepFn(1 / 60, stick.pitch, stick.roll, stick.yaw, stick.throttle);
  const p = drone.root.position;
  // Starting yaw is 0, so the nose points to -Z and the drone's right is +X (forward (-sin ψ, 0, -cos ψ)).
  return { forward: -p.z, right: p.x, climb: p.y - 200, yaw: drone.yaw, pitchTilt: drone.pitchTilt, rollTilt: drone.rollTilt };
}

// What each pilot intention must do, and the keys for it per layout.
const INTENT = {
  forward: (r: ReturnType<typeof fly>) => r.forward > 5 && Math.abs(r.right) < 3 && Math.abs(r.climb) < 3,
  back: (r: ReturnType<typeof fly>) => r.forward < -5 && Math.abs(r.right) < 3,
  rollRight: (r: ReturnType<typeof fly>) => r.right > 5 && Math.abs(r.forward) < 3,
  rollLeft: (r: ReturnType<typeof fly>) => r.right < -5 && Math.abs(r.forward) < 3,
  yawLeft: (r: ReturnType<typeof fly>) => r.yaw > 0.5 && Math.abs(r.forward) < 3 && Math.abs(r.climb) < 3,
  yawRight: (r: ReturnType<typeof fly>) => r.yaw < -0.5,
  climb: (r: ReturnType<typeof fly>) => r.climb > 5 && Math.abs(r.forward) < 3 && Math.abs(r.yaw) < 0.05,
  descend: (r: ReturnType<typeof fly>) => r.climb < -5 && Math.abs(r.forward) < 3,
};
const TABLE: Record<string, Record<keyof typeof INTENT, string>> = {
  mode2: { forward: "arrowup", back: "arrowdown", rollRight: "arrowright", rollLeft: "arrowleft", yawLeft: "a", yawRight: "d", climb: "w", descend: "s" },
  mode1: { forward: "w", back: "s", rollRight: "arrowright", rollLeft: "arrowleft", yawLeft: "a", yawRight: "d", climb: "arrowup", descend: "arrowdown" },
  classic: { forward: "w", back: "s", rollRight: "d", rollLeft: "a", yawLeft: "arrowleft", yawRight: "arrowright", climb: "e", descend: "q" },
};

describe("Hair Trigger: drone keyboard layouts (Mode 2 / Mode 1 / Classic)", () => {
  for (const [layout, keys] of Object.entries(TABLE)) {
    it(`${layout}: every key moves the drone the way a pilot expects, through the real stepFpvDronePhysics`, () => {
      for (const [intent, key] of Object.entries(keys)) {
        const stick = htDroneStickInputs(new Set([key]), layout);
        const nonZero = Object.values(stick).filter((v) => v !== 0);
        assert.equal(nonZero.length, 1, `${layout} ${key} drives exactly one axis (${JSON.stringify(stick)})`);
        const r = fly(stick);
        assert.ok(INTENT[intent as keyof typeof INTENT](r), `${layout} [${key}] should ${intent}: ${JSON.stringify(r)}`);
      }
      assert.deepEqual(htDroneStickInputs(new Set(), layout), { pitch: 0, roll: 0, yaw: 0, throttle: 0 });
    });
  }

  it("Mode 2 stick signs: up arrow is nose down (pitch -1) and tilts the airframe nose-down; W is throttle up", () => {
    assert.deepEqual(htDroneStickInputs(new Set(["arrowup"]), "mode2"), { pitch: -1, roll: 0, yaw: 0, throttle: 0 });
    assert.deepEqual(htDroneStickInputs(new Set(["w"]), "mode2"), { pitch: 0, roll: 0, yaw: 0, throttle: 1 });
    assert.deepEqual(htDroneStickInputs(new Set(["a"]), "mode2"), { pitch: 0, roll: 0, yaw: 1, throttle: 0 });
    assert.deepEqual(htDroneStickInputs(new Set(["arrowright"]), "mode2"), { pitch: 0, roll: 1, yaw: 0, throttle: 0 });
    // Opposite keys cancel; Q/E do nothing in Mode 2.
    assert.deepEqual(htDroneStickInputs(new Set(["w", "s", "q", "e"]), "mode2"), { pitch: 0, roll: 0, yaw: 0, throttle: 0 });
    // Airframe tilt: Three.js rotation.x < 0 tips the nose (-Z) down; rotation.z < 0 banks right.
    const fwd = fly(htDroneStickInputs(new Set(["arrowup"]), "mode2"));
    assert.ok(fwd.pitchTilt < -0.2, `nose down while flying forward (${fwd.pitchTilt})`);
    const right = fly(htDroneStickInputs(new Set(["arrowright"]), "mode2"));
    assert.ok(right.rollTilt < -0.2, `banked right while rolling right (${right.rollTilt})`);
  });

  it("Classic matches the old hard-coded mapping on every single key", () => {
    const old = (k: Set<string>) => ({
      pitch: (k.has("s") ? 1 : 0) - (k.has("w") || k.has("arrowup") ? 1 : 0),
      roll: (k.has("d") ? 1 : 0) - (k.has("a") ? 1 : 0),
      yaw: (k.has("arrowleft") ? 1 : 0) - (k.has("arrowright") ? 1 : 0),
      throttle: (k.has("e") ? 1 : 0) - (k.has("q") || k.has("arrowdown") ? 1 : 0),
    });
    for (const k of ["w", "a", "s", "d", "q", "e", "arrowup", "arrowdown", "arrowleft", "arrowright"]) {
      assert.deepEqual(htDroneStickInputs(new Set([k]), "classic"), old(new Set([k])), k);
    }
  });

  it("is wired: default Mode 2, unknown layout falls back to Mode 2, saved in localStorage, shown in Settings, OSD and the 🚁 title", () => {
    assert.deepEqual(Object.keys(HT_DRONE_KEY_LAYOUTS), ["mode2", "mode1", "classic"]);
    assert.deepEqual(htDroneStickInputs(new Set(["w"]), "nonsense"), htDroneStickInputs(new Set(["w"]), "mode2"));
    assert.match(html, /let htDroneKeyLayout = "mode2";/);
    assert.match(html, /localStorage\.getItem\("ht_drone_keys"\)/);
    assert.match(html, /localStorage\.setItem\("ht_drone_keys", htDroneKeyLayout\)/);
    assert.match(html, /const stick = htDroneStickInputs\(htKeysDown, htDroneKeyLayout\);/);
    const pop = html.slice(html.indexOf('id="ht-settings-popup"'));
    assert.ok(pop.includes('id="ht-drone-keys-select"'), "the layout picker lives in the Settings popup");
    for (const v of ["mode2", "mode1", "classic"]) assert.ok(pop.includes(`<option value="${v}"`), v);
    assert.match(html, /\$\{\(HT_DRONE_KEY_LAYOUTS\[htDroneKeyLayout\] \|\| HT_DRONE_KEY_LAYOUTS\.mode2\)\.hint\}/);
    assert.ok(!html.includes("[WASD] Pitch/Roll · [←/→] Yaw · [Q/E] Alt"), "old fixed OSD hint gone");
    const staticTitle = html.match(/data-htcam="drone" title="([^"]*)"/)![1].replace(/&amp;/g, "&");
    assert.equal(staticTitle, htDroneKeysTitle("mode2"), "static button title = Mode 2 title");
    assert.match(htDroneKeysTitle("mode1"), /W\/S Pitch · A\/D Yaw · ↑\/↓ Throttle · ←\/→ Roll/);
    assert.ok(readFileSync(join(repoRoot, "files", "web", "index.html"), "utf8").includes("htDroneStickInputs"), "files/web rebuilt");
  });
});

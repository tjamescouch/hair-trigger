import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");

// Follow-up to #91: the simulated ocean's look must stay bounded however long the game runs.
describe("Shallow-water ocean — bounded look (visual only)", () => {
  it("foam relaxes toward a capped target (convex update, cannot saturate)", () => {
    assert.match(html, /f = f \* a \+ target \* \(1\.0 - a\);/);
    assert.match(html, /target = min\(target, 0\.55\)/);
    assert.doesNotMatch(html, /f = clamp\(f \+ u_dtF \* src, 0\.0, 1\.0\);/);
    // The same update in float64 over 15 minutes at 60 fps, worst case target every frame: stays <= the cap.
    let f = 0;
    const a = Math.exp(-(1 / 60) / 5.0);
    for (let k = 0; k < 15 * 60 * 60; k++) f = f * a + 0.55 * (1 - a);
    assert.ok(f <= 0.55 + 1e-12, `foam ${f}`);
  });
  it("no foam sources in the sponge / blend band at the box edge", () => {
    assert.match(html, /\* \(1\.0 - smoothstep\(1100\.0, 1300\.0, max\(abs\(wp\.x\), abs\(wp\.y\)\)\)\)/);
  });
  it("foam texture is not sampled in a frame rotated by the flow direction (marbling)", () => {
    assert.doesNotMatch(html, /dot\(p1, fd\)/);
    assert.doesNotMatch(html, /dot\(p2, fd\)/);
  });
  it("health check re-seeds, then turns the solver off; no half-float solver", () => {
    assert.match(html, /const HT_SWE_HEALTH = \{ everyMs: 10000, maxSpeed: 15\.0/);
    assert.match(html, /htSweGiveUp\(`unstable/);
    assert.match(html, /if \(!htSweFloatOk\(\)\) \{ htSweGiveUp\(/);
  });
  it("ocean colour reads a metre-accurate, low-passed bed", () => {
    assert.match(html, /uniform sampler2D u_bedTex;/);
    assert.match(html, /landHSmooth = mix\(max\(bs, -64\.0\)/);
  });
  it("open-boundary seed matches far-field surface and updates forcing before seeding (no startup dam-break ring)", () => {
    assert.match(html, /etaInit = mix\(u_eta0, boundaryEta\(wp\), taper\)/);
    assert.match(html, /htSweSetForcing\(st, w0, wz0\);\s*htSweSeed\(st\);/);
  });
});

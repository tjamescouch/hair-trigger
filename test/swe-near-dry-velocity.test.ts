import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// Audited near-dry cell from scripts/physics_audit/evidence/gpu_swe_diag.json:
// hc = 0.00194297, qzc = 1.98738, so the old q/h formula gave ≈ 1022.85 m/s.
const H = 0.0019429749534465373;
const QX = -0.28695691376924515;
const QZ = 1.9873801385983825;

describe("Shallow-water near-dry velocity desingularization", async () => {
  const js = await import(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js"));

  it("keeps the audited near-dry cell well below the old 1022 m/s q/h speed", () => {
    const speed = js.sel_swe_wave_speed_js(H, QX, QZ);
    const old = Math.max(Math.abs(QX / H), Math.abs(QZ / H)) + Math.sqrt(9.81 * H);
    assert.ok(old > 1000, `old formula wave speed ${old}`);
    assert.ok(speed < 80, `desingularized wave speed ${speed} m/s (old ${old})`);
  });

  it("leaves a wet-cell velocity equal to q/h", () => {
    const h = 4, qx = 1.2, qz = -0.3;
    const speed = js.sel_swe_wave_speed_js(h, qx, qz);
    const expect = Math.max(Math.abs(qx / h), Math.abs(qz / h)) + Math.sqrt(9.81 * h);
    assert.ok(Math.abs(speed - expect) < 1e-12, `wet wave speed ${speed} vs ${expect}`);
    // The generated kernels must keep the original wet-cell quotient, not a rounded sqrt(2) rewrite.
    assert.equal(speed, expect);
  });
});

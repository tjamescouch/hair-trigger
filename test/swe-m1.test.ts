import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// M1 of src/sel/SHALLOW_WATER_PLAN.md: the SEL shallow-water step (SEL_SWE_GLSL) runs on the GPU in the page and
// drives the sea surface. The GPU measurements (cost, GPU vs JS, mass, lake at rest) need a browser and are made by
// src/scripts/swe-gpu-check.mjs; these tests pin the wiring, the labels and the rules isolation.
describe("Shallow-water ocean M1 — in-page GPU solver wiring (visual only)", () => {
  const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");

  it("steps the generated SEL kernels, not a hand-written copy", () => {
    assert.ok(/import \{[^}]*\bSEL_SWE_GLSL\b[^}]*\} from "\/sel_ballistics_webgl\.js"/.test(html));
    // M2 replaced the first-order swe_step_* by the second-order swe2_* kernels (see swe-m2.test.ts).
    for (const f of ["float hN = sel_swe2_stage_h(", "float qxN = sel_swe2_stage_q(", "float qzN = sel_swe2_stage_q("]) assert.ok(html.includes(f), f);
    assert.ok(!/float sel_swe2?_step_h\(|float sel_swe2_stage_h\(/.test(html), "the kernel must come from the generated export");
  });

  it("is opt-in, from one ocean selector in Settings labelled visual only (no second ocean toggle)", () => {
    assert.ok(html.includes('localStorage.getItem("ht_use_swe_ocean") === "1"'));
    assert.ok(html.includes('id="ht-ocean-mode-select"'));
    assert.ok(html.includes("🌊 Ocean (visual only):"));
    assert.ok(html.includes('<option value="analytic" selected>Analytic waves (default)</option>'));
    assert.ok(html.includes('<option value="swe">Shallow-water sim 256² (opt-in)</option>'));
    assert.ok(!html.includes('id="ht-pde-ocean-chk"') && !html.includes('id="ht-swe-ocean-chk"'));
    // the auto-governor sheds it like the other heavy options
    assert.ok(/hadOptInHeavy = [^;]*htUseOceanSwe/.test(html));
  });


  it("rules isolation: the rulebook never reads the simulated ocean", () => {
    const arena = readFileSync(join(repoRoot, "src", "web", "browser-arena.mjs"), "utf8");
    assert.ok(!/htSwe|hmOceanSwe|SEL_SWE|sel_swe|swe_step/.test(arena));
  });
});

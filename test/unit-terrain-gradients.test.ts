import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger — Pure-SEL Analytical Terrain Gradients & Per-Unit Max Slope Physics", () => {
  it("compiles '[x] and '[z] terrain gradients and enforces Tank < Harvester < Infantry max climbable slopes", async () => {
    const selSrc = readFileSync(join(repoRoot, "src", "sel", "hair_trigger_ballistics.sel"), "utf8");
    assert.ok(selSrc.includes("terrain_grad_x(x, z, seed, c0, c1, c2) = '[x] terrain_seeded(x, z, seed, c0, c1, c2)"));
    assert.ok(selSrc.includes("terrain_grad_z(x, z, seed, c0, c1, c2) = '[z] terrain_seeded(x, z, seed, c0, c1, c2)"));

    const webglMod = await import(join(repoRoot, "files", "avatar", "sel_ballistics_webgl.js"));
    assert.ok(webglMod.SEL_MAX_GRAD_TANK < webglMod.SEL_MAX_GRAD_HARVESTER);
    assert.ok(webglMod.SEL_MAX_GRAD_HARVESTER < webglMod.SEL_MAX_GRAD_TROOP);

    // Verify analytical '[x] and '[z] derivatives match finite differences across seeded terrain!
    const eps = 1e-5;
    const x0 = -240.0, z0 = 310.0, seed = 17.3, c0 = 1.15, c1 = 0.94, c2 = 8.0;
    const fdX = (
      webglMod.sel_terrain_seeded_js(x0 + eps, z0, seed, c0, c1, c2)
      - webglMod.sel_terrain_seeded_js(x0 - eps, z0, seed, c0, c1, c2)
    ) / (2 * eps);
    const fdZ = (
      webglMod.sel_terrain_seeded_js(x0, z0 + eps, seed, c0, c1, c2)
      - webglMod.sel_terrain_seeded_js(x0, z0 - eps, seed, c0, c1, c2)
    ) / (2 * eps);
    const selGx = webglMod.sel_terrain_grad_x_js(x0, z0, seed, c0, c1, c2);
    const selGz = webglMod.sel_terrain_grad_z_js(x0, z0, seed, c0, c1, c2);
    assert.ok(Math.abs(fdX - selGx) < 1e-4, `gx mismatch: fd=${fdX} vs sel=${selGx}`);
    assert.ok(Math.abs(fdZ - selGz) < 1e-4, `gz mismatch: fd=${fdZ} vs sel=${selGz}`);

    // Verify Python compiled module also exposes exact analytical gradients
    const pyDir = join(repoRoot, "src", "python", "textarena");
    const pyOut = execFileSync(
      "python3",
      [
        "-c",
        [
          "import json, sys",
          `sys.path.insert(0, ${JSON.stringify(pyDir)})`,
          "from sel_ballistics_compiled import sel_terrain_grad_x, sel_terrain_grad_z",
          `print(json.dumps([sel_terrain_grad_x(${x0}, ${z0}, ${seed}, ${c0}, ${c1}, ${c2}), sel_terrain_grad_z(${x0}, ${z0}, ${seed}, ${c0}, ${c1}, ${c2})]))`,
        ].join("; "),
      ],
      { encoding: "utf8", timeout: 8000 },
    );
    const [pyGx, pyGz] = JSON.parse(pyOut.trim()) as [number, number];
    assert.ok(Math.abs(pyGx - selGx) < 1e-6 && Math.abs(pyGz - selGz) < 1e-6);

    // Verify index.html enforces stepUnitWithTerrainGradient on Harvesters, Battle Tanks, and Troopers
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    assert.ok(html.includes("function stepUnitWithTerrainGradient("));
    assert.ok(html.includes("UNIT_MAX_GRADIENT"));
  });
});

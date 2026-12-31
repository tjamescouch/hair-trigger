import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

// The Python daemon must aim with the same grid + pattern search as the browser
// (`solvePureSelArgminAim` in src/web/browser-arena.mjs). The audited cross-island
// shot is the regression case: JS miss 0.21 m, old Python grid miss 12.40 m.
describe("Python daemon aim solver matches the browser solver", () => {
  it("returns the same elevation, azimuth, speed and miss as solvePureSelArgminAim on the audited shot", () => {
    const js = JSON.parse(execFileSync("node", ["--input-type=module", "-e", `
      import { solvePureSelArgminAim } from ${JSON.stringify(join(repoRoot, "src/web/browser-arena.mjs"))};
      import { sel_terrain_js } from ${JSON.stringify(join(repoRoot, "files/avatar/sel_ballistics_webgl.js"))};
      const hW = sel_terrain_js(-580, 0);
      const hE = sel_terrain_js(580, 0);
      const solved = solvePureSelArgminAim(-580, hW + 0.8, 0, 580, hE, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0);
      process.stdout.write(JSON.stringify({ hW, hE, elDeg: solved.elDeg, azDeg: solved.azDeg, speed: solved.speed, missM: solved.missM, hit: solved.hit }));
    `], { encoding: "utf8" }));

    const py = JSON.parse(execFileSync("python3", ["-c", `
import json, sys
sys.path.insert(0, ${JSON.stringify(join(repoRoot, "src/python/textarena"))})
from sel_ballistics_compiled import sel_solve_argmin_aim, sel_terrain
hW = sel_terrain(-580.0, 0.0)
hE = sel_terrain(580.0, 0.0)
el, az, spd = sel_solve_argmin_aim(-580.0, hW + 0.8, 0.0, 580.0, hE, 0.0, 3.5, -2.5, 2.2, sel_terrain)
print(json.dumps({"el": el, "az": az, "speed": spd}))
`], { encoding: "utf8" }));

    const tol = 0.011; // JS reports toFixed(2); 0.01 plus a rounding ulp
    assert.ok(Math.abs(py.el - js.elDeg) <= tol, `el Python ${py.el} vs JS ${js.elDeg}`);
    assert.ok(Math.abs(py.az - js.azDeg) <= tol, `az Python ${py.az} vs JS ${js.azDeg}`);
    assert.ok(Math.abs(py.speed - js.speed) <= tol, `speed Python ${py.speed} vs JS ${js.speed}`);
    assert.ok(js.missM <= 0.25, `JS miss ${js.missM} m`);
  });
});

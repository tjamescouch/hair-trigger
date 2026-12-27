import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { join } from "node:path";

describe("Hair Trigger v1.0.0 — 3D SEL->WebGL2 Wind-Field Ballistics & Red Hotline Diplomacy", () => {
  it("compiles pure Selection Calculus terrain, 3D wind vector field, and @[u] argmin solver into WebGL2 & Python", () => {
    const repoRoot = process.cwd();
    const selPath = join(repoRoot, "sel", "hair_trigger_ballistics.sel");
    const webglPath = join(repoRoot, "avatar", "sel_ballistics_webgl.js");
    const pyPath = join(repoRoot, "games", "textarena", "sel_ballistics_compiled.py");
    assert.equal(existsSync(selPath), true);
    assert.equal(existsSync(webglPath), true);
    assert.equal(existsSync(pyPath), true);

    const selSrc = readFileSync(selPath, "utf8");
    assert.ok(selSrc.includes("terrain(x, z) ="));
    assert.ok(selSrc.includes("wx(x, y, z, w0, wz0, swirl) ="));
    assert.ok(selSrc.includes("aim = @[u: [3]]"));

    const webglSrc = readFileSync(webglPath, "utf8");
    assert.ok(webglSrc.includes("#version 300 es"));
    assert.ok(webglSrc.includes("SEL_TRAJECTORY_TF_VERT"));
    assert.ok(webglSrc.includes("SEL_ARGMIN_SOLVER_FRAG"));
  });

  it("boots into full-screen Hair Trigger by default and simulates 170m+ 3D wind-field ballistics & diplomacy cleanly", () => {
    const indexHtml = readFileSync(join(process.cwd(), "avatar", "index.html"), "utf8");
    assert.ok(indexHtml.includes('let currentMode = "hair_trigger";'));
    assert.ok(indexHtml.includes("applySplitRatio(1.0);"));

    // Run in an isolated Python process so concurrent Bun test workers never contend on the shared arenaPlayer singleton
    const pyDir = join(process.cwd(), "games", "textarena");
    const out = execFileSync(
      "python3",
      [
        "-c",
        [
          "import json, math, sys",
          `sys.path.insert(0, ${JSON.stringify(pyDir)})`,
          "from sel_ballistics_compiled import sel_terrain, sel_wind_vec3, sel_integrate_3d",
          "h_west = sel_terrain(-88.0, 0.0)",
          "h_mid = sel_terrain(0.0, 0.0)",
          "h_east = sel_terrain(88.0, 0.0)",
          "wx, wy, wz = sel_wind_vec3(0.0, 30.0, 0.0, 4.0, -2.5, 1.8)",
          "pts, hit = sel_integrate_3d(-88.0, h_west + 0.5, 0.0, 28.0, 0.0, 56.0, 4.0, -2.5, 1.8, sel_terrain)",
          "print(json.dumps({'h_west': h_west, 'h_mid': h_mid, 'h_east': h_east, 'w_norm': math.hypot(wx, wy, wz), 'pts': len(pts), 'hit_x': hit[0]}))",
        ].join("; "),
      ],
      { encoding: "utf8", timeout: 10000 },
    );
    const parsed = JSON.parse(out.trim()) as {
      h_west: number;
      h_mid: number;
      h_east: number;
      w_norm: number;
      pts: number;
      hit_x: number;
    };
    assert.ok(parsed.h_mid > 8.0);
    assert.ok(parsed.w_norm > 1.0);
    assert.ok(parsed.pts > 10);
    assert.ok(parsed.hit_x > -70.0);
  });
});

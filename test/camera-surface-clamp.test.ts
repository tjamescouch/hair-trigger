import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

describe("Hair Trigger — Camera terrain and ocean floor constraints", () => {
  it("computes combined drawn-mesh, rules-terrain, and live ocean wave floor with a near-plane ring and clamps after orbitControls.update()", () => {
    for (const rel of [join("files", "avatar", "index.html"), join("files", "web", "index.html")]) {
      const html = readFileSync(join(repoRoot, rel), "utf8");
      assert.ok(html.includes("function htWaterSurfaceYAt("), `${rel} defines htWaterSurfaceYAt`);
      assert.ok(html.includes("function htMinSurfaceYAt("), `${rel} defines htMinSurfaceYAt`);
      assert.ok(html.includes("function htMinCameraYAt("), `${rel} defines htMinCameraYAt`);
      assert.ok(html.includes("function clampHairTriggerCameraAboveSurface("), `${rel} defines clampHairTriggerCameraAboveSurface`);

      // Verify clampHairTriggerCameraAboveSurface runs AFTER orbitControls.update() inside the render loop!
      const loopIdx = html.indexOf("if (htDroneLookOn) camera.lookAt(orbitControls.target);");
      assert.ok(loopIdx > 0, `${rel} has htDroneLookOn render-loop branch`);
      const loopChunk = html.slice(loopIdx, loopIdx + 360);
      const updIdx = loopChunk.indexOf("else orbitControls.update();");
      const clampIdx = loopChunk.indexOf("clampHairTriggerCameraAboveSurface(t);");
      assert.ok(updIdx > 0 && clampIdx > updIdx, `${rel} clamps camera above terrain & water AFTER orbitControls.update()`);
    }
  });

  it("enforces water floor when terrain is underwater, drawn-mesh ridge floor when higher than analytical terrain, and target floor lift", () => {
    const html = readFileSync(join(repoRoot, "files", "avatar", "index.html"), "utf8");
    const mWater = html.match(/function htWaterSurfaceYAt\([\s\S]*?\n\}/);
    const mSurf = html.match(/function htMinSurfaceYAt\([\s\S]*?\n\}/);
    const mCam = html.match(/function htMinCameraYAt\([\s\S]*?\n\}/);
    const mClamp = html.match(/function clampHairTriggerCameraAboveSurface\([\s\S]*?\n\}/);
    assert.ok(mWater && mSurf && mCam && mClamp, "all 4 floor functions extractable");

    const makeSandbox = (opts: {
      hasWater?: boolean;
      waterOffset?: number;
      waveY?: number;
      rulesFn: (x: number, z: number) => number;
      drawnFn: (x: number, z: number) => number;
    }) => {
      const camera = { position: { x: 0, y: 0, z: 0 } };
      const orbitControls = { target: { x: 0, y: 0, z: 0 } };
      const ctx = {
        HT_BIOME_STYLES: { volcanic: { hasWater: opts.hasWater !== false } },
        htTerrainParams: { biome: "volcanic" },
        clock: { getElapsedTime: () => 0 },
        htWaterOffsetTotal: () => opts.waterOffset ?? 0,
        htEvalOceanCurrentAndWaveAt: () => ({ vx: 0, vz: 0, waveY: opts.waveY ?? (-8.5 + (opts.waterOffset ?? 0)) }),
        evalHairTriggerMeters: opts.rulesFn,
        htDrawnGroundY: opts.drawnFn,
        hmRoomVisible: true,
        renderer: { xr: { isPresenting: false } },
        htDroneFpvEnabled: false,
        htCmdr: { walkEnabled: false },
        htRocketPovEnabled: false,
        clamp: (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v)),
        camera,
        orbitControls,
      };
      const fn = new Function(
        "ctx",
        `const { HT_BIOME_STYLES, htTerrainParams, clock, htWaterOffsetTotal, htEvalOceanCurrentAndWaveAt, evalHairTriggerMeters, htDrawnGroundY, hmRoomVisible, renderer, htDroneFpvEnabled, htCmdr, htRocketPovEnabled, clamp, camera, orbitControls } = ctx;
         ${mWater[0]}
         ${mSurf[0]}
         ${mCam[0]}
         ${mClamp[0]}
         return { htWaterSurfaceYAt, htMinSurfaceYAt, htMinCameraYAt, clampHairTriggerCameraAboveSurface, camera, orbitControls };`,
      );
      return fn(ctx);
    };

    // 1. Over deep ocean (seabed -32m, live wave crest at -7.1m): camera tried to dip to -15m -> lifted above waveY + 1.55m!
    const sbOcean = makeSandbox({
      waveY: -7.1,
      rulesFn: () => -32.0,
      drawnFn: () => -32.0,
    });
    sbOcean.camera.position = { x: 200, y: -15.0, z: 300 };
    sbOcean.orbitControls.target = { x: 200, y: -25.0, z: 260 };
    sbOcean.clampHairTriggerCameraAboveSurface(0);
    assert.ok(sbOcean.camera.position.y >= -7.1 + 1.55 - 1e-6, `camera lifted out of ocean: got ${sbOcean.camera.position.y}`);
    assert.ok(sbOcean.orbitControls.target.y >= -7.1 - 0.15 - 1e-6, `orbit target lifted out of seabed: got ${sbOcean.orbitControls.target.y}`);

    // 2. Over steep mountain ridge where drawn mesh / NURBS triangle (44.0m) sits higher than analytical rules height (40.5m):
    const sbRidge = makeSandbox({
      waveY: -8.5,
      rulesFn: () => 40.5,
      drawnFn: (x) => (x > 10.3 ? 44.0 : 41.0), // steep slope 0.65m to the east!
    });
    sbRidge.camera.position = { x: 10.0, y: 42.0, z: 0 };
    sbRidge.orbitControls.target = { x: 10.0, y: 45.0, z: -20.0 };
    sbRidge.clampHairTriggerCameraAboveSurface(0);
    assert.ok(sbRidge.camera.position.y >= 44.0 + 1.55 - 1e-6, `camera clears adjacent 44m mesh slope: got ${sbRidge.camera.position.y}`);

    // 3. Dry Martian biome (hasWater: false): allows flying down into a -22m canyon floor (+1.55m clearance) without phantom sea level!
    const sbMars = makeSandbox({
      hasWater: false,
      rulesFn: () => -22.0,
      drawnFn: () => -22.0,
    });
    sbMars.camera.position = { x: 0, y: -19.5, z: 0 };
    sbMars.orbitControls.target = { x: 0, y: -21.0, z: -15 };
    sbMars.clampHairTriggerCameraAboveSurface(0);
    assert.ok(Math.abs(sbMars.camera.position.y - (-19.5)) < 1e-6, "dry canyon at -19.5m above -22m floor is untouched");
    sbMars.camera.position.y = -25.0;
    sbMars.clampHairTriggerCameraAboveSurface(0);
    assert.ok(Math.abs(sbMars.camera.position.y - (-22.0 + 1.55)) < 1e-6, "clamped above -22m canyon floor");
  });
});

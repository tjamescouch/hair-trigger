import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const repo = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");

describe("Opt-in Bicubic NURBS Terrain Surface (C² B-spline over heightmap control net)", async () => {
  const M: any = await import("../src/web/progressive-heightmap.mjs");
  const A: any = await import("../src/web/browser-arena.mjs");
  const html = fs.readFileSync(path.join(repo, "files/avatar/index.html"), "utf8");

  it("partition of unity & C² smoothness: constant height plane reproduces exact height and zero gradient everywhere", () => {
    const cN = 33;
    const coords = new Float32Array(cN);
    const heights = new Float32Array(cN * cN);
    for (let i = 0; i < cN; i++) coords[i] = (i / (cN - 1) - 0.5) * 3400;
    heights.fill(42.5);
    const weights = M.computeNurbsControlWeights(heights, cN);
    for (const [u, v] of [[0.0, 0.0], [0.23, 0.67], [0.5, 0.5], [0.999, 0.12]]) {
      const r = M.evalBicubicNurbsHeightAndGrad(u, v, coords, heights, weights, cN);
      assert.ok(Math.abs(r.h - 42.5) < 1e-5, `expected 42.5, got ${r.h}`);
      assert.ok(Math.abs(r.gx) < 1e-6 && Math.abs(r.gz) < 1e-6, `expected zero grad, got ${r.gx}, ${r.gz}`);
    }
  });

  it("analytic rational quotient-rule gradient matches finite differences on a curved rational mountain + crater net", () => {
    const cN = 65;
    const coords = new Float32Array(cN);
    const heights = new Float32Array(cN * cN);
    for (let i = 0; i < cN; i++) coords[i] = M.warpProgressiveIslandCoord(i / (cN - 1) - 0.5, 3400);
    for (let iz = 0; iz < cN; iz++) {
      for (let ix = 0; ix < cN; ix++) {
        const x = coords[ix], z = coords[iz];
        heights[iz * cN + ix] = 85 * Math.exp(-(x * x + z * z) / (320 * 320)) + 14 * Math.sin(x * 0.012) * Math.cos(z * 0.015);
      }
    }
    const weights = M.computeNurbsControlWeights(heights, cN, 0.06); // non-uniform rational weights w_ij in [1, 3.5]
    assert.ok(Math.max(...weights) > 1.05, "rational weights respond to ridge curvature");

    const worldToUv = (xm: number) => M.unwarpProgressiveIslandUv(xm, 3400);
    const epsM = 0.05; // 5 cm world finite difference
    for (const [xm, zm] of [[-420, 95], [0, 0], [310, -180], [-125, -240]]) {
      const nb = M.evalBicubicNurbsHeightAndGrad(worldToUv(xm), worldToUv(zm), coords, heights, weights, cN);
      const hXp = M.evalBicubicNurbsHeightAndGrad(worldToUv(xm + epsM), worldToUv(zm), coords, heights, weights, cN).h;
      const hXm = M.evalBicubicNurbsHeightAndGrad(worldToUv(xm - epsM), worldToUv(zm), coords, heights, weights, cN).h;
      const hZp = M.evalBicubicNurbsHeightAndGrad(worldToUv(xm), worldToUv(zm + epsM), coords, heights, weights, cN).h;
      const hZm = M.evalBicubicNurbsHeightAndGrad(worldToUv(xm), worldToUv(zm - epsM), coords, heights, weights, cN).h;
      const fdGx = (hXp - hXm) / (2 * epsM);
      const fdGz = (hZp - hZm) / (2 * epsM);
      assert.ok(Math.abs(nb.gx - fdGx) < 5e-3, `gx mismatch at (${xm},${zm}): analytic=${nb.gx} vs fd=${fdGx}`);
      assert.ok(Math.abs(nb.gz - fdGz) < 5e-3, `gz mismatch at (${xm},${zm}): analytic=${nb.gz} vs fd=${fdGz}`);
    }
  });

  it("ProgressiveHeightmapMesher defaults NURBS off (zero cost) and toggles smoothly on demand", () => {
    const w = A.createHairTriggerWorld(4242);
    const mesher = new M.ProgressiveHeightmapMesher({
      worldSpan: 3400,
      rungs: [65, 129],
      nurbsDenseRungs: [129, 257],
      evalHeightFn: (x: number, z: number) => A._htEvalTerrainForTest ? A._htEvalTerrainForTest(x, z) : 20 * Math.exp(-(x * x + z * z) / 250000),
      evalGradFn: () => ({ gx: 0, gz: 0 }),
      evalColorFn: () => [0.5, 0.5, 0.5],
    });
    assert.equal(mesher.nurbsEnabled, false, "opt-in: off by default");
    mesher.rebuildInstantAndQueueRefinement([]);
    assert.equal(mesher._nurbsCtrl, null, "zero control net allocated when off");

    mesher.setNurbsEnabled(true, [{ x: 0, z: 0, radius: 18, depth: 6 }]);
    assert.equal(mesher.nurbsEnabled, true);
    assert.ok(mesher._nurbsCtrl && mesher._nurbsCtrl.cN === 129, "129x129 rational NURBS control net built when enabled");
    const pt = mesher.evalNurbsAtWorld(0, 0);
    assert.ok(pt && Number.isFinite(pt.h), "evaluates continuous C² world elevation for first-person walk eye height");

    assert.match(html, /id="ht-nurbs-terrain-chk"/);
    assert.match(html, /window\.htSetNurbsTerrain =/);
  });
});

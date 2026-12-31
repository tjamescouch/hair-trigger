import { integratePureSel3dArc, solvePureSelArgminAim } from "../../src/web/browser-arena.mjs";
import { sel_terrain_js, sel_terrain_grad_x_js, sel_terrain_grad_z_js } from "../../files/avatar/sel_ballistics_webgl.js";

function finiteAim(a) {
  return [a.elDeg, a.azDeg, a.speed, a.missM, a.elRaw, a.azRaw, a.spdRaw].every(Number.isFinite);
}

const cases = [];

function run(name, args) {
  let result, err = null;
  try {
    result = solvePureSelArgminAim(...args);
  } catch (e) {
    err = String(e);
  }
  cases.push({
    name,
    err,
    finite: result ? finiteAim(result) : false,
    result: result ? { elDeg: result.elDeg, azDeg: result.azDeg, speed: result.speed, missM: result.missM, hit: result.hit } : null,
  });
}

const hW = sel_terrain_js(-580, 0);
const hE = sel_terrain_js(580, 0);

run("nominal_cross_island", [-580, hW + 0.8, 0, 580, hE, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0]);
run("coincident_xy", [-580, hW + 0.8, 0, -580, hW + 0.8, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0]);
run("zero_horizontal_range_up", [0, 20, 0, 0, 40, 0, 0, 0, 0, [], 0, 1, 1, 0]);
run("nan_target", [-580, hW + 0.8, 0, NaN, hE, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0]);
run("inf_target", [-580, hW + 0.8, 0, Infinity, hE, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0]);
run("nan_wind", [-580, hW + 0.8, 0, 580, hE, 0, NaN, -2.5, 2.2, [], 0, 1, 1, 0]);
run("very_short_range", [-580, hW + 0.8, 0, -579, hW, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0]);
run("negative_speed_inputs_not_applicable", [-580, hW + 0.8, 0, 580, hE, 0, 0, 0, 0, [], 0, 1, 1, 0]);

// integrate degenerate
const integ = [];
function runInt(name, args) {
  let result, err = null;
  try { result = integratePureSel3dArc(...args); } catch (e) { err = String(e); }
  integ.push({
    name, err,
    finite: result ? result.hit.every(Number.isFinite) : false,
    hit: result ? result.hit : null,
  });
}
runInt("zero_speed", [-580, hW + 0.8, 0, 34, 0, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0]);
runInt("nan_elev", [-580, hW + 0.8, 0, NaN, 0, 126, 3.5, -2.5, 2.2, [], 0, 1, 1, 0]);
runInt("neg_speed", [-580, hW + 0.8, 0, 34, 0, -10, 3.5, -2.5, 2.2, [], 0, 1, 1, 0]);

// max_grad boundary sampling: find points where |grad| is near tank/harvester/troop limits
const limits = { tank: 0.44, harvester: 0.60, troop: 1.15 };
const near = { tank: [], harvester: [], troop: [] };
for (let x = -800; x <= 800; x += 20) {
  for (let z = -600; z <= 600; z += 20) {
    const gx = sel_terrain_grad_x_js(x, z, 0, 1, 1, 0);
    const gz = sel_terrain_grad_z_js(x, z, 0, 1, 1, 0);
    const mag = Math.hypot(gx, gz);
    for (const [k, lim] of Object.entries(limits)) {
      if (Math.abs(mag - lim) < 0.01) near[k].push({ x, z, mag, gx, gz });
    }
  }
}

// JS vs a second call: determinism / ties
const a1 = solvePureSelArgminAim(-580, hW + 0.8, 0, 580, hE, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0);
const a2 = solvePureSelArgminAim(-580, hW + 0.8, 0, 580, hE, 0, 3.5, -2.5, 2.2, [], 0, 1, 1, 0);

const out = {
  aim_cases: cases,
  integrate_cases: integ,
  max_grad_near_counts: { tank: near.tank.length, harvester: near.harvester.length, troop: near.troop.length },
  max_grad_near_samples: {
    tank: near.tank.slice(0, 5),
    harvester: near.harvester.slice(0, 5),
    troop: near.troop.slice(0, 5),
  },
  determinism: { a1: { el: a1.elRaw, az: a1.azRaw, spd: a1.spdRaw, miss: a1.missM }, equal: a1.elRaw === a2.elRaw && a1.azRaw === a2.azRaw && a1.spdRaw === a2.spdRaw },
  note: "max_grad is not an input of solvePureSelArgminAim; sampled separately",
};
process.stdout.write(JSON.stringify(out, null, 2));

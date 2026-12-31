import { integratePureSel3dArc } from "../../src/web/browser-arena.mjs";
import { sel_wx_js, sel_wy_js, sel_wz_js } from "../../files/avatar/sel_ballistics_webgl.js";

const H = 440, dt = 0.058, drag = 0.036, g = 9.81;

function integrateFree(sx, sy, sz, elDeg, azDeg, speed, w0, wz0, swirl) {
  const el = (elDeg * Math.PI) / 180;
  const az = (azDeg * Math.PI) / 180;
  let px = sx, py = sy, pz = sz;
  let vx = speed * Math.cos(el) * Math.cos(az);
  let vy = speed * Math.sin(el);
  let vz = speed * Math.cos(el) * Math.sin(az);
  const traj = [[px, py, pz, vx, vy, vz]];
  for (let t = 1; t <= H; t++) {
    const wx = sel_wx_js(px, py, pz, w0, wz0, swirl);
    const wy = sel_wy_js(px, py, pz, w0, wz0, swirl);
    const wz = sel_wz_js(px, py, pz, w0, wz0, swirl);
    px += vx * dt; py += vy * dt; pz += vz * dt;
    vx += drag * (wx - vx) * dt;
    vy += (-g + drag * (wy - vy)) * dt;
    vz += drag * (wz - vz) * dt;
    traj.push([px, py, pz, vx, vy, vz]);
  }
  return traj;
}

const cases = [
  ["flat_shot", -580, 40, 0, 34, 0, 126, 3.5, -2.5, 2.2],
  ["high_arc", -580, 40, 0, 55, 8, 160, 3.5, -2.5, 2.2],
  ["near_zero_speed", 0, 80, 0, 90, 0, 0.05, 3.5, -2.5, 2.2],
];

const out = { free: {}, with_terrain_collision: {} };
for (const c of cases) {
  const [name, ...args] = c;
  const traj = integrateFree(...args);
  out.free[name] = { end: traj[traj.length - 1], n: traj.length };
}
// terrain collision path used by the game
const hAt = () => {};
const arc = integratePureSel3dArc(-580, 40, 0, 34, 0, 126, 3.5, -2.5, 2.2, [], 0, 1, 1, 0);
out.with_terrain_collision.flat_shot = { hit: arc.hit, npts: arc.pts.length };

process.stdout.write(JSON.stringify(out, null, 2));

#!/usr/bin/env python3
"""Compare the Python daemon aim solver with the browser solvePureSelArgminAim.

The audited cross-island shot is the same one as scripts/physics_audit/check_aim_backends.py.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "python" / "textarena"))
from sel_ballistics_compiled import sel_integrate_3d, sel_solve_argmin_aim, sel_terrain  # noqa: E402

HERE = Path(__file__).resolve().parent
js = json.loads(subprocess.check_output(
    ["node", "--input-type=module", "-e", r"""
import { solvePureSelArgminAim, integratePureSel3dArc } from '../../src/web/browser-arena.mjs';
import { sel_terrain_js } from '../../files/avatar/sel_ballistics_webgl.js';
const hW = sel_terrain_js(-580, 0);
const hE = sel_terrain_js(580, 0);
const shot = { sx:-580, sy:hW+0.8, sz:0, tx:580, ty:hE, tz:0, w0:3.5, wz0:-2.5, swirl:2.2 };
const solved = solvePureSelArgminAim(shot.sx, shot.sy, shot.sz, shot.tx, shot.ty, shot.tz, shot.w0, shot.wz0, shot.swirl, [], 0, 1, 1, 0);
const arc = integratePureSel3dArc(shot.sx, shot.sy, shot.sz, solved.elDeg, solved.azDeg, solved.speed, shot.w0, shot.wz0, shot.swirl, [], 0, 1, 1, 0);
process.stdout.write(JSON.stringify({
  shot, hW, hE,
  solved: { elDeg: solved.elDeg, azDeg: solved.azDeg, speed: solved.speed, missM: solved.missM, hit: solved.hit },
  arcHit: arc.hit,
}));
"""],
    text=True,
    cwd=str(HERE),
))

hW, hE = js["hW"], js["hE"]
py = sel_solve_argmin_aim(-580.0, hW + 0.8, 0.0, 580.0, hE, 0.0, 3.5, -2.5, 2.2, sel_terrain)
_, py_hit = sel_integrate_3d(-580.0, hW + 0.8, 0.0, py[0], py[1], py[2], 3.5, -2.5, 2.2, sel_terrain)
js_on_py = json.loads(subprocess.check_output(
    ["node", "--input-type=module", "-e", f"""
import {{ integratePureSel3dArc }} from '../../src/web/browser-arena.mjs';
const arc = integratePureSel3dArc(-580, {hW + 0.8}, 0, {py[0]}, {py[1]}, {py[2]}, 3.5, -2.5, 2.2, [], 0, 1, 1, 0);
process.stdout.write(JSON.stringify({{ hit: arc.hit, missM: Math.hypot(arc.hit[0] - 580, arc.hit[2] - 0) }}));
"""],
    text=True,
    cwd=str(HERE),
))

out = {
    "js": js,
    "python_solution": {
        "el": py[0],
        "az": py[1],
        "power": py[2],
        "python_integrator_hit": py_hit,
        "python_integrator_miss_horiz_m": math.hypot(py_hit[0] - 580.0, py_hit[2] - 0.0),
        "js_integrator_hit": js_on_py["hit"],
        "js_integrator_miss_m": js_on_py["missM"],
    },
    "delta_el_deg": py[0] - js["solved"]["elDeg"],
    "delta_az_deg": py[1] - js["solved"]["azDeg"],
    "delta_speed": py[2] - js["solved"]["speed"],
    "tolerance": {"el_az_speed": 0.011, "js_miss_m": 0.25},
}
print(json.dumps(out, indent=2))

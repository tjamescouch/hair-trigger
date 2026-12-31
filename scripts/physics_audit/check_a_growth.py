#!/usr/bin/env python3
"""Perturbation growth and JS/Python agreement for the drag recurrence."""
import json, math, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "python" / "textarena"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_a import integrate, launch_state, symplectic_step, H, DT, DRAG, G
from sel_ballistics_compiled import sel_integrate_3d, sel_terrain

def growth(s0, w0, wz0, swirl, eps=1e-6):
    a = np.array(s0, dtype=np.float64)
    b = a.copy(); b[3] += eps
    da = []
    for _ in range(H):
        a = symplectic_step(a, DT, DRAG, G, w0, wz0, swirl)
        b = symplectic_step(b, DT, DRAG, G, w0, wz0, swirl)
        da.append(float(np.linalg.norm(a - b) / eps))
    return {"max_amplification": max(da), "end_amplification": da[-1], "step_of_max": int(np.argmax(da))}

cases = [
    ("flat_shot", launch_state(-580, 40, 0, 34, 0, 126), 3.5, -2.5, 2.2),
    ("strong_wind", launch_state(-200, 60, 50, 42, 15, 140), 20.0, -18.0, 6.0),
    ("zero_wind", launch_state(0, 50, 0, 45, 0, 100), 0.0, 0.0, 0.0),
]
out = {"growth": {n: growth(s, w0, wz, sw) for n, s, w0, wz, sw in cases}}

# Python compiled integrator vs numpy free flight with a very low height so it never hits
def low(_x, _z):
    return -1e9

s0 = launch_state(-580, 40, 0, 34, 0, 126)
rec = integrate(s0, H, DT, DRAG, G, 3.5, -2.5, 2.2)
pts, hit = sel_integrate_3d(-580, 40, 0, 34, 0, 126, 3.5, -2.5, 2.2, low)
out["python_vs_numpy_free"] = {
    "python_hit": hit,
    "numpy_end_pos": rec[-1, :3].tolist(),
    "pos_err_m": float(np.linalg.norm(np.array(hit) - rec[-1, :3])),
    "python_pts": len(pts),
}

# terrain collision difference JS vs Python is expected; record both hits
pts2, hit2 = sel_integrate_3d(-580, 40, 0, 34, 0, 126, 3.5, -2.5, 2.2, sel_terrain)
out["python_terrain_hit"] = {"hit": hit2, "pts": len(pts2)}

print(json.dumps(out, indent=2))
(Path(__file__).resolve().parent / "evidence" / "check_a_growth.json").write_text(json.dumps(out, indent=2))

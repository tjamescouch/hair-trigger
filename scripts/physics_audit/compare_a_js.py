#!/usr/bin/env python3
import json, math, subprocess, sys
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_a import integrate, launch_state, H, DT, DRAG, G

js = json.loads(subprocess.check_output(["node", str(HERE / "check_a_js.mjs")], text=True))
cases = {
    "flat_shot": (launch_state(-580, 40, 0, 34, 0, 126), 3.5, -2.5, 2.2),
    "high_arc": (launch_state(-580, 40, 0, 55, 8, 160), 3.5, -2.5, 2.2),
    "near_zero_speed": (launch_state(0, 80, 0, 90, 0, 0.05), 3.5, -2.5, 2.2),
}
out = {}
for name, (s0, w0, wz0, swirl) in cases.items():
    rec = integrate(s0, H, DT, DRAG, G, w0, wz0, swirl)
    end_np = rec[-1]
    end_js = np.array(js["free"][name]["end"], dtype=float)
    out[name] = {
        "max_abs_end_state": float(np.max(np.abs(end_np - end_js))),
        "pos_err": float(np.linalg.norm(end_np[:3] - end_js[:3])),
        "numpy_end": end_np.tolist(),
        "js_end": end_js.tolist(),
    }
print(json.dumps(out, indent=2))

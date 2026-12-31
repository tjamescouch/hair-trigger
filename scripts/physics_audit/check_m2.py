#!/usr/bin/env python3
"""Independent MUSCL/Audusse face check vs generated JS swe2 kernels."""
import json, math, subprocess
from pathlib import Path
import numpy as np

G = 9.81
DRY = 0.001
THETA = 1.3
WET2 = 0.01

KP = 0.01

def swe_vel(h, q):
    if h < DRY:
        return 0.0
    if h >= KP:
        return q / max(h, KP)
    return 2.0 * h * q / (h * h + KP * KP)

def hs_l(hL, bL, hR, bR):
    return max(0.0, hL + bL - max(bL, bR))

def hs_r(hL, bL, hR, bR):
    return max(0.0, hR + bR - max(bL, bR))

def face_a(hL, qnL, bL, hR, qnR, bR):
    return max(abs(swe_vel(hL, qnL)) + math.sqrt(G * hs_l(hL, bL, hR, bR)),
               abs(swe_vel(hR, qnR)) + math.sqrt(G * hs_r(hL, bL, hR, bR)))

def flux_h(hL, qnL, bL, hR, qnR, bR):
    hl, hr = hs_l(hL, bL, hR, bR), hs_r(hL, bL, hR, bR)
    ul, ur = swe_vel(hL, qnL), swe_vel(hR, qnR)
    a = face_a(hL, qnL, bL, hR, qnR, bR)
    return 0.5 * (hl * ul + hr * ur) - 0.5 * a * (hr - hl)

def on(hm, hc, hp):
    return 0.0 if (hm < WET2 or hc < WET2 or hp < WET2) else 1.0

def lim(dm, dp):
    # SEL: select(dm*dp < 0, 0, select(dm+dp < 0, -1, 1) * (0 - max(max(0-theta*|dm|, 0-theta*|dp|), 0-0.5*|dm+dp|)))
    if dm * dp < 0.0:
        return 0.0
    sgn = -1.0 if (dm + dp) < 0.0 else 1.0
    inner = max(max(0.0 - THETA * abs(dm), 0.0 - THETA * abs(dp)), 0.0 - 0.5 * abs(dm + dp))
    return sgn * (0.0 - inner)

def rec_h(hm, hc, hp, s):
    return hc + s * 0.5 * on(hm, hc, hp) * lim(hc - hm, hp - hc)

def rec_b(hm, bm, hc, bc, hp, bp, s):
    return hc + bc + s * 0.5 * on(hm, hc, hp) * lim(hc + bc - hm - bm, hp + bp - hc - bc) - rec_h(hm, hc, hp, s)

def rec_q(hm, qm, hc, qc, hp, qp, s):
    return rec_h(hm, hc, hp, s) * (swe_vel(hc, qc) + s * 0.5 * on(hm, hc, hp) * lim(swe_vel(hc, qc) - swe_vel(hm, qm), swe_vel(hp, qp) - swe_vel(hc, qc)))

def face2_h(hLL, qnLL, qtLL, bLL, hL, qnL, qtL, bL, hR, qnR, qtR, bR, hRR, qnRR, qtRR, bRR):
    return flux_h(rec_h(hLL, hL, hR, 1.0), rec_q(hLL, qnLL, hL, qnL, hR, qnR, 1.0), rec_b(hLL, bLL, hL, bL, hR, bR, 1.0),
                  rec_h(hL, hR, hRR, -1.0), rec_q(hL, qnL, hR, qnR, hRR, qnRR, -1.0), rec_b(hL, bL, hR, bR, hRR, bRR, -1.0))

rng = np.random.default_rng(7)
rows = []
for _ in range(200):
    r = []
    for _c in range(4):
        h = float(rng.uniform(0, 8) if rng.random() > 0.2 else rng.uniform(0, 0.02))
        r.extend([h, float(rng.normal(0, 1.5)), float(rng.normal(0, 1.5)), float(rng.uniform(-4, 12))])
    rows.append(r)

HERE = Path(__file__).resolve().parent
rows_path = HERE / "evidence" / "m2_rows.json"
rows_path.write_text(json.dumps(rows))
js_mod = (HERE.parents[1] / "files" / "avatar" / "sel_ballistics_webgl.js").as_uri()
js = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", f"""
import {{ readFileSync }} from 'node:fs';
import {{ sel_swe2_face_h_js as F }} from {js_mod!r};
const rows = JSON.parse(readFileSync({str(rows_path)!r}, 'utf8'));
process.stdout.write(JSON.stringify(rows.map(r => F(...r))));
"""], text=True))

max_abs = 0.0
n_gt = 0
for r, j in zip(rows, js):
    d = abs(face2_h(*r) - j)
    max_abs = max(max_abs, d)
    if d > 1e-6:
        n_gt += 1
out = {"n": len(rows), "max_abs_numpy_vs_js": max_abs, "n_gt_1e-6": n_gt}
print(json.dumps(out, indent=2))
(HERE / "evidence" / "check_m2.json").write_text(json.dumps(out, indent=2))

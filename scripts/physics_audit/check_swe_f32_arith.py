#!/usr/bin/env python3
"""Float32 arithmetic evaluation of the independent SWE step on the worst GPU row."""
import json
import numpy as np
import sys

G = np.float32(9.81)
DRY = np.float32(0.001)

KP = np.float32(0.01)

def swe_vel(h, q):
    h = np.float32(h); q = np.float32(q)
    if h < DRY:
        return np.float32(0.0)
    if h >= KP:
        return q / max(h, KP)
    return np.float32(2.0) * h * q / (h * h + KP * KP)

def hs_l(hL, bL, hR, bR):
    return np.maximum(np.float32(0.0), np.float32(hL) + np.float32(bL) - np.maximum(np.float32(bL), np.float32(bR)))

def hs_r(hL, bL, hR, bR):
    return np.maximum(np.float32(0.0), np.float32(hR) + np.float32(bR) - np.maximum(np.float32(bL), np.float32(bR)))

def face_a(hL, qnL, bL, hR, qnR, bR):
    hl = hs_l(hL, bL, hR, bR); hr = hs_r(hL, bL, hR, bR)
    return np.maximum(np.abs(swe_vel(hL, qnL)) + np.sqrt(G * hl), np.abs(swe_vel(hR, qnR)) + np.sqrt(G * hr))

def flux_h(hL, qnL, bL, hR, qnR, bR):
    hl = hs_l(hL, bL, hR, bR); hr = hs_r(hL, bL, hR, bR)
    ul = swe_vel(hL, qnL); ur = swe_vel(hR, qnR)
    a = face_a(hL, qnL, bL, hR, qnR, bR)
    return np.float32(0.5) * (hl * ul + hr * ur) - np.float32(0.5) * a * (hr - hl)

def flux_qn(hL, qnL, bL, hR, qnR, bR):
    hl = hs_l(hL, bL, hR, bR); hr = hs_r(hL, bL, hR, bR)
    ul = swe_vel(hL, qnL); ur = swe_vel(hR, qnR)
    a = face_a(hL, qnL, bL, hR, qnR, bR)
    return np.float32(0.5) * (hl * ul * ul + np.float32(0.5) * G * hl * hl + hr * ur * ur + np.float32(0.5) * G * hr * hr) - np.float32(0.5) * a * (hr * ur - hl * ul)

def flux_qn_l(hL, qnL, bL, hR, qnR, bR):
    hl = hs_l(hL, bL, hR, bR)
    return flux_qn(hL, qnL, bL, hR, qnR, bR) + np.float32(0.5) * G * (np.float32(hL) * np.float32(hL) - hl * hl)

def flux_qn_r(hL, qnL, bL, hR, qnR, bR):
    hr = hs_r(hL, bL, hR, bR)
    return flux_qn(hL, qnL, bL, hR, qnR, bR) + np.float32(0.5) * G * (np.float32(hR) * np.float32(hR) - hr * hr)

def flux_qt(hL, qnL, qtL, bL, hR, qnR, qtR, bR):
    hl = hs_l(hL, bL, hR, bR); hr = hs_r(hL, bL, hR, bR)
    ul = swe_vel(hL, qnL); ur = swe_vel(hR, qnR)
    vl = swe_vel(hL, qtL); vr = swe_vel(hR, qtR)
    a = face_a(hL, qnL, bL, hR, qnR, bR)
    return np.float32(0.5) * (hl * ul * vl + hr * ur * vr) - np.float32(0.5) * a * (hr * vr - hl * vl)

def step(hc, qxc, qzc, bc, hw, qxw, qzw, bw, he, qxe, qze, be, hs, qxs, qzs, bs, hn, qxn, qzn, bn, dt_dx):
    dt_dx = np.float32(dt_dx)
    h = np.float32(hc) - dt_dx * (
        flux_h(hc, qxc, bc, he, qxe, be) - flux_h(hw, qxw, bw, hc, qxc, bc)
        + flux_h(hc, qzc, bc, hn, qzn, bn) - flux_h(hs, qzs, bs, hc, qzc, bc)
    )
    qx = np.float32(qxc) - dt_dx * (
        flux_qn_l(hc, qxc, bc, he, qxe, be) - flux_qn_r(hw, qxw, bw, hc, qxc, bc)
        + flux_qt(hc, qzc, qxc, bc, hn, qzn, qxn, bn) - flux_qt(hs, qzs, qxs, bs, hc, qzc, qxc, bc)
    )
    qz = np.float32(qzc) - dt_dx * (
        flux_qt(hc, qxc, qzc, bc, he, qxe, qze, be) - flux_qt(hw, qxw, qzw, bw, hc, qxc, qzc, bc)
        + flux_qn_l(hc, qzc, bc, hn, qzn, bn) - flux_qn_r(hs, qzs, bs, hc, qzc, bc)
    )
    return float(h), float(qx), float(qz)

row = [
        0.0019429749534465373, -0.28695691376924515, 1.9873801385983825, 8.347361819818616,
        8.62316976301372, -0.39581594336777925, -0.5888623613864183, 8.11092581693083,
        6.674982903059572, 1.3109579849988222, -0.7157479440793395, 6.98826614394784,
        7.86529281642288, 1.5543744089081883, 0.0072597935795784, 9.260899695567787,
        9.004135320428759, -1.7180334366858006, -0.6619275407865644, -5.977779323235154,
        0.012593351461924612
]
f32 = step(*row)
# After the near-dry desingularization these GPU/JS values are remeasured; the
# pre-fix audit constants were [63.3760986328125, 15.8660888671875, -26.41417694091797]
# and [63.3761026937977, 15.866831007652728, -26.419313968817104].
gpu = [4.615555286407471, 1.8074570894241333, 3.6685590744018555]
js = [4.615556494756531, 1.8074607032732306, 3.668531942972569]
print(json.dumps({
    "f32": f32,
    "gpu": gpu,
    "js": js,
    "max_abs_f32_vs_gpu": max(abs(a-b) for a,b in zip(f32, gpu)),
    "max_abs_f32_vs_js": max(abs(a-b) for a,b in zip(f32, js)),
}, indent=2))

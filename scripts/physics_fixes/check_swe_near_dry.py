#!/usr/bin/env python3
"""Measure near-dry SWE velocity, f32 vs f64, lake-at-rest and mass on the generated kernels."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "python" / "textarena"))
from sel_ballistics_compiled import (  # noqa: E402
    sel_swe_step_h,
    sel_swe_step_qx,
    sel_swe_step_qz,
    sel_swe_wave_speed,
    sel_terrain_seeded,
)

# Audited worst GPU row (gpu_swe_diag.json, i = 21).
ROW = [
    0.0019429749534465373, -0.28695691376924515, 1.9873801385983825, 8.347361819818616,
    8.62316976301372, -0.39581594336777925, -0.5888623613864183, 8.11092581693083,
    6.674982903059572, 1.3109579849988222, -0.7157479440793395, 6.98826614394784,
    7.86529281642288, 1.5543744089081883, 0.0072597935795784, 9.260899695567787,
    9.004135320428759, -1.7180334366858006, -0.6619275407865644, -5.977779323235154,
    0.012593351461924612,
]
H, QX, QZ = ROW[0], ROW[1], ROW[2]


def lake_and_mass(n=32, steps=200, seed=12345):
    span = 3400.0
    dx = span / n
    sea = 2.88  # seed 12345 sea level used by the M0 tests; only the sign of (sea - b) matters here
    b = np.zeros((n, n))
    h = np.zeros((n, n))
    qx = np.zeros((n, n))
    qz = np.zeros((n, n))
    for j in range(n):
        for i in range(n):
            x = -span / 2 + (i + 0.5) * dx
            z = -span / 2 + (j + 0.5) * dx
            b[j, i] = sel_terrain_seeded(x, z, float(seed), 1.0, 1.0, 0.0)
            h[j, i] = max(0.0, sea - b[j, i])
    vol0 = float(h.sum())
    # lake at rest
    h0, qx0, qz0 = h.copy(), qx.copy(), qz.copy()
    max_u = 0.0
    dt_dx = 0.25 / max(1.0, max(sel_swe_wave_speed(h0[j, i], 0.0, 0.0) for j in range(n) for i in range(n)))
    for _ in range(steps):
        hn = np.zeros_like(h0)
        qxn = np.zeros_like(qx0)
        qzn = np.zeros_like(qz0)
        for j in range(n):
            for i in range(n):
                def nb(ii, jj, flipx, flipz):
                    if ii < 0 or ii >= n or jj < 0 or jj >= n:
                        return h0[j, i], (-qx0[j, i] if flipx else qx0[j, i]), (-qz0[j, i] if flipz else qz0[j, i]), b[j, i]
                    return h0[jj, ii], qx0[jj, ii], qz0[jj, ii], b[jj, ii]
                args = [h0[j, i], qx0[j, i], qz0[j, i], b[j, i], *nb(i - 1, j, True, False), *nb(i + 1, j, True, False),
                        *nb(i, j - 1, False, True), *nb(i, j + 1, False, True), dt_dx]
                hn[j, i] = sel_swe_step_h(*args)
                qxn[j, i] = sel_swe_step_qx(*args)
                qzn[j, i] = sel_swe_step_qz(*args)
                if hn[j, i] >= 1e-3:
                    max_u = max(max_u, abs(qxn[j, i] / hn[j, i]), abs(qzn[j, i] / hn[j, i]))
        h0, qx0, qz0 = hn, qxn, qzn
    lake_vol = float(h0.sum())

    # mass: 4 m hump
    h1, qx1, qz1 = h.copy(), qx.copy(), qz.copy()
    for j in range(n):
        for i in range(n):
            x = -span / 2 + (i + 0.5) * dx
            z = -span / 2 + (j + 0.5) * dx
            h1[j, i] += 4 * math.exp(-((x + 1000) ** 2 + (z - 600) ** 2) / 250 ** 2)
    vol_h = float(h1.sum())
    worst = 0.0
    min_h = float(h1.min())
    for _ in range(80):
        sp = max(sel_swe_wave_speed(h1[j, i], qx1[j, i], qz1[j, i]) for j in range(n) for i in range(n))
        dtdx = 0.25 / max(sp, 1e-12)
        hn = np.zeros_like(h1)
        qxn = np.zeros_like(qx1)
        qzn = np.zeros_like(qz1)
        for j in range(n):
            for i in range(n):
                def nb(ii, jj, flipx, flipz, hh=h1, xx=qx1, zz=qz1):
                    if ii < 0 or ii >= n or jj < 0 or jj >= n:
                        return hh[j, i], (-xx[j, i] if flipx else xx[j, i]), (-zz[j, i] if flipz else zz[j, i]), b[j, i]
                    return hh[jj, ii], xx[jj, ii], zz[jj, ii], b[jj, ii]
                args = [h1[j, i], qx1[j, i], qz1[j, i], b[j, i], *nb(i - 1, j, True, False), *nb(i + 1, j, True, False),
                        *nb(i, j - 1, False, True), *nb(i, j + 1, False, True), dtdx]
                hn[j, i] = sel_swe_step_h(*args)
                qxn[j, i] = sel_swe_step_qx(*args)
                qzn[j, i] = sel_swe_step_qz(*args)
        h1, qx1, qz1 = hn, qxn, qzn
        min_h = min(min_h, float(h1.min()))
        worst = max(worst, abs(float(h1.sum()) - vol_h) / vol_h)
    return {
        "lake_max_u": max_u,
        "lake_rel_vol": abs(lake_vol - vol0) / vol0,
        "hump_rel_vol": worst,
        "hump_min_h": min_h,
    }


def f32_step(row):
    G = np.float32(9.81)
    DRY = np.float32(0.001)
    EPS = np.float32(0.01)

    def swe_vel(h, q):
        h = np.float32(h)
        q = np.float32(q)
        if h < DRY:
            return np.float32(0.0)
        if h >= EPS:
            return q / max(h, EPS)
        return np.float32(2.0) * h * q / (h * h + EPS * EPS)

    def hs_l(hL, bL, hR, bR):
        return np.maximum(np.float32(0.0), np.float32(hL) + np.float32(bL) - np.maximum(np.float32(bL), np.float32(bR)))

    def hs_r(hL, bL, hR, bR):
        return np.maximum(np.float32(0.0), np.float32(hR) + np.float32(bR) - np.maximum(np.float32(bL), np.float32(bR)))

    def face_a(hL, qnL, bL, hR, qnR, bR):
        hl = hs_l(hL, bL, hR, bR)
        hr = hs_r(hL, bL, hR, bR)
        return np.maximum(np.abs(swe_vel(hL, qnL)) + np.sqrt(G * hl), np.abs(swe_vel(hR, qnR)) + np.sqrt(G * hr))

    def flux_h(hL, qnL, bL, hR, qnR, bR):
        hl = hs_l(hL, bL, hR, bR)
        hr = hs_r(hL, bL, hR, bR)
        ul = swe_vel(hL, qnL)
        ur = swe_vel(hR, qnR)
        a = face_a(hL, qnL, bL, hR, qnR, bR)
        return np.float32(0.5) * (hl * ul + hr * ur) - np.float32(0.5) * a * (hr - hl)

    def flux_qn(hL, qnL, bL, hR, qnR, bR):
        hl = hs_l(hL, bL, hR, bR)
        hr = hs_r(hL, bL, hR, bR)
        ul = swe_vel(hL, qnL)
        ur = swe_vel(hR, qnR)
        a = face_a(hL, qnL, bL, hR, qnR, bR)
        return np.float32(0.5) * (hl * ul * ul + np.float32(0.5) * G * hl * hl + hr * ur * ur + np.float32(0.5) * G * hr * hr) - np.float32(0.5) * a * (hr * ur - hl * ul)

    def flux_qn_l(hL, qnL, bL, hR, qnR, bR):
        hl = hs_l(hL, bL, hR, bR)
        return flux_qn(hL, qnL, bL, hR, qnR, bR) + np.float32(0.5) * G * (np.float32(hL) * np.float32(hL) - hl * hl)

    def flux_qn_r(hL, qnL, bL, hR, qnR, bR):
        hr = hs_r(hL, bL, hR, bR)
        return flux_qn(hL, qnL, bL, hR, qnR, bR) + np.float32(0.5) * G * (np.float32(hR) * np.float32(hR) - hr * hr)

    def flux_qt(hL, qnL, qtL, bL, hR, qnR, qtR, bR):
        hl = hs_l(hL, bL, hR, bR)
        hr = hs_r(hL, bL, hR, bR)
        ul = swe_vel(hL, qnL)
        ur = swe_vel(hR, qnR)
        vl = swe_vel(hL, qtL)
        vr = swe_vel(hR, qtR)
        a = face_a(hL, qnL, bL, hR, qnR, bR)
        return np.float32(0.5) * (hl * ul * vl + hr * ur * vr) - np.float32(0.5) * a * (hr * vr - hl * vl)

    hc, qxc, qzc, bc, hw, qxw, qzw, bw, he, qxe, qze, be, hs, qxs, qzs, bs, hn, qxn, qzn, bn, dt_dx = row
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


py64 = [
    sel_swe_step_h(*ROW),
    sel_swe_step_qx(*ROW),
    sel_swe_step_qz(*ROW),
]
wave = sel_swe_wave_speed(H, QX, QZ)
old_u = QZ / H
out = {
    "h": H,
    "qx": QX,
    "qz": QZ,
    "old_qz_over_h": old_u,
    "wave_speed": wave,
    "python_f64_step": py64,
    "python_f32_step": f32_step(ROW),
    "max_abs_f32_vs_f64": max(abs(a - b) for a, b in zip(f32_step(ROW), py64)),
    "lake_and_mass": lake_and_mass(),
}
print(json.dumps(out, indent=2))

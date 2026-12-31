#!/usr/bin/env python3
"""Check B: independent Audusse 2004 + Rusanov vs repo SWE kernels."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src" / "python" / "textarena"))
from sel_ballistics_compiled import (  # noqa: E402
    sel_swe_step_h,
    sel_swe_step_qx,
    sel_swe_step_qz,
    sel_swe_wave_speed,
    sel_terrain_seeded,
)

G = 9.81
DRY = 0.001


KP = 0.01


def swe_vel(h, q, dry=DRY):
    if h < dry:
        return 0.0
    if h >= KP:
        return q / max(h, KP)
    return 2.0 * h * q / (h * h + KP * KP)


def hs_l(hL, bL, hR, bR):
    return max(0.0, hL + bL - max(bL, bR))


def hs_r(hL, bL, hR, bR):
    return max(0.0, hR + bR - max(bL, bR))


def face_a(hL, qnL, bL, hR, qnR, bR):
    hl = hs_l(hL, bL, hR, bR)
    hr = hs_r(hL, bL, hR, bR)
    return max(abs(swe_vel(hL, qnL)) + math.sqrt(G * hl), abs(swe_vel(hR, qnR)) + math.sqrt(G * hr))


def flux_h(hL, qnL, bL, hR, qnR, bR):
    hl = hs_l(hL, bL, hR, bR)
    hr = hs_r(hL, bL, hR, bR)
    ul = swe_vel(hL, qnL)
    ur = swe_vel(hR, qnR)
    a = face_a(hL, qnL, bL, hR, qnR, bR)
    return 0.5 * (hl * ul + hr * ur) - 0.5 * a * (hr - hl)


def flux_qn(hL, qnL, bL, hR, qnR, bR):
    hl = hs_l(hL, bL, hR, bR)
    hr = hs_r(hL, bL, hR, bR)
    ul = swe_vel(hL, qnL)
    ur = swe_vel(hR, qnR)
    a = face_a(hL, qnL, bL, hR, qnR, bR)
    return 0.5 * (hl * ul * ul + 0.5 * G * hl * hl + hr * ur * ur + 0.5 * G * hr * hr) - 0.5 * a * (
        hr * ur - hl * ul
    )


def flux_qn_l(hL, qnL, bL, hR, qnR, bR):
    hl = hs_l(hL, bL, hR, bR)
    return flux_qn(hL, qnL, bL, hR, qnR, bR) + 0.5 * G * (hL * hL - hl * hl)


def flux_qn_r(hL, qnL, bL, hR, qnR, bR):
    hr = hs_r(hL, bL, hR, bR)
    return flux_qn(hL, qnL, bL, hR, qnR, bR) + 0.5 * G * (hR * hR - hr * hr)


def flux_qt(hL, qnL, qtL, bL, hR, qnR, qtR, bR):
    hl = hs_l(hL, bL, hR, bR)
    hr = hs_r(hL, bL, hR, bR)
    ul = swe_vel(hL, qnL)
    ur = swe_vel(hR, qnR)
    vl = swe_vel(hL, qtL)
    vr = swe_vel(hR, qtR)
    a = face_a(hL, qnL, bL, hR, qnR, bR)
    return 0.5 * (hl * ul * vl + hr * ur * vr) - 0.5 * a * (hr * vr - hl * vl)


def step_cell(hc, qxc, qzc, bc, hw, qxw, qzw, bw, he, qxe, qze, be, hs, qxs, qzs, bs, hn, qxn, qzn, bn, dt_dx):
    h = hc - dt_dx * (
        flux_h(hc, qxc, bc, he, qxe, be)
        - flux_h(hw, qxw, bw, hc, qxc, bc)
        + flux_h(hc, qzc, bc, hn, qzn, bn)
        - flux_h(hs, qzs, bs, hc, qzc, bc)
    )
    qx = qxc - dt_dx * (
        flux_qn_l(hc, qxc, bc, he, qxe, be)
        - flux_qn_r(hw, qxw, bw, hc, qxc, bc)
        + flux_qt(hc, qzc, qxc, bc, hn, qzn, qxn, bn)
        - flux_qt(hs, qzs, qxs, bs, hc, qzc, qxc, bc)
    )
    qz = qzc - dt_dx * (
        flux_qt(hc, qxc, qzc, bc, he, qxe, qze, be)
        - flux_qt(hw, qxw, qzw, bw, hc, qxc, qzc, bc)
        + flux_qn_l(hc, qzc, bc, hn, qzn, bn)
        - flux_qn_r(hs, qzs, bs, hc, qzc, bc)
    )
    return h, qx, qz


def paper_audusse_rusanov_flux(hL, uL, vL, bL, hR, uR, vR, bR):
    """Audusse et al. 2004 hydrostatic reconstruction + Rusanov, dry vel already given."""
    zf = max(bL, bR)
    hl = max(0.0, hL + bL - zf)
    hr = max(0.0, hR + bR - zf)
    # physical fluxes on reconstructed states
    FhL, FhR = hl * uL, hr * uR
    FqnL = hl * uL * uL + 0.5 * G * hl * hl
    FqnR = hr * uR * uR + 0.5 * G * hr * hr
    FqtL, FqtR = hl * uL * vL, hr * uR * vR
    a = max(abs(uL) + math.sqrt(G * hl), abs(uR) + math.sqrt(G * hr))
    Fh = 0.5 * (FhL + FhR) - 0.5 * a * (hr - hl)
    Fqn = 0.5 * (FqnL + FqnR) - 0.5 * a * (hr * uR - hl * uL)
    Fqt = 0.5 * (FqtL + FqtR) - 0.5 * a * (hr * vR - hl * vL)
    Fqn_leftcell = Fqn + 0.5 * G * (hL * hL - hl * hl)
    Fqn_rightcell = Fqn + 0.5 * G * (hR * hR - hr * hr)
    return Fh, Fqn, Fqt, Fqn_leftcell, Fqn_rightcell, hl, hr, a


def rel_abs(a, b):
    d = abs(a - b)
    scale = max(abs(a), abs(b), 1e-30)
    return d, d / scale


def js_eval_rows(rows):
    rows_path = HERE / "evidence" / "swe_rows.json"
    rows_path.write_text(json.dumps(rows))
    js_mod = (REPO / "files" / "avatar" / "sel_ballistics_webgl.js").as_uri()
    script = f"""
import {{ readFileSync }} from 'node:fs';
import {{ sel_swe_step_h_js as H, sel_swe_step_qx_js as X, sel_swe_step_qz_js as Z, sel_swe_wave_speed_js as W }} from {js_mod!r};
const rows = JSON.parse(readFileSync({str(rows_path)!r}, 'utf8'));
const out = rows.map(r => [H(...r), X(...r), Z(...r), W(r[0], r[1], r[2])]);
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def max_pair(diffs):
    if not diffs:
        return 0.0, 0.0
    return max(d[0] for d in diffs), max(d[1] for d in diffs)


def random_rows(n, rng):
    rows = []
    for _ in range(n):
        hs = rng.uniform(0.0, 12.0, size=5)
        bs = rng.uniform(-8.0, 20.0, size=5)
        qs = rng.normal(0.0, 2.0, size=(5, 2))
        # mix dry cells
        for i in range(5):
            if rng.random() < 0.2:
                hs[i] = rng.uniform(0.0, 0.002)
                qs[i] *= 0.0
        dt_dx = float(rng.uniform(0.001, 0.02))
        row = [
            hs[0], qs[0, 0], qs[0, 1], bs[0],
            hs[1], qs[1, 0], qs[1, 1], bs[1],
            hs[2], qs[2, 0], qs[2, 1], bs[2],
            hs[3], qs[3, 0], qs[3, 1], bs[3],
            hs[4], qs[4, 0], qs[4, 1], bs[4],
            dt_dx,
        ]
        rows.append([float(x) for x in row])
    return rows


def lake_state(N, span, seed, c0, c1, c2, sea):
    dx = span / N
    b = np.zeros((N, N))
    h = np.zeros((N, N))
    qx = np.zeros((N, N))
    qz = np.zeros((N, N))
    for j in range(N):
        for i in range(N):
            x = -span / 2 + (i + 0.5) * dx
            z = -span / 2 + (j + 0.5) * dx
            b[j, i] = sel_terrain_seeded(x, z, seed, c0, c1, c2)
            h[j, i] = max(0.0, sea - b[j, i])
    return h, qx, qz, b, dx


def neighbors(h, qx, qz, b, i, j):
    N = h.shape[1]
    M = h.shape[0]
    def nb(ii, jj, flipx, flipz):
        if ii < 0 or ii >= N or jj < 0 or jj >= M:
            return h[j, i], (-qx[j, i] if flipx else qx[j, i]), (-qz[j, i] if flipz else qz[j, i]), b[j, i]
        return h[jj, ii], qx[jj, ii], qz[jj, ii], b[jj, ii]
    w = nb(i - 1, j, True, False)
    e = nb(i + 1, j, True, False)
    s = nb(i, j - 1, False, True)
    n = nb(i, j + 1, False, True)
    return w, e, s, n


def step_grid(h, qx, qz, b, dt_dx, stepper):
    M, N = h.shape
    hn = np.zeros_like(h)
    qxn = np.zeros_like(qx)
    qzn = np.zeros_like(qz)
    for j in range(M):
        for i in range(N):
            w, e, s, n = neighbors(h, qx, qz, b, i, j)
            args = (
                h[j, i], qx[j, i], qz[j, i], b[j, i],
                *w, *e, *s, *n, dt_dx,
            )
            hh, xx, zz = stepper(*args)
            hn[j, i], qxn[j, i], qzn[j, i] = hh, xx, zz
    return hn, qxn, qzn


def repo_step(*args):
    return (
        sel_swe_step_h(*args),
        sel_swe_step_qx(*args),
        sel_swe_step_qz(*args),
    )


def max_speed(h, qx, qz, wet=1e-3):
    m = 0.0
    for j in range(h.shape[0]):
        for i in range(h.shape[1]):
            if h[j, i] < wet:
                continue
            m = max(m, abs(qx[j, i] / h[j, i]), abs(qz[j, i] / h[j, i]))
    return m


def main():
    rng = np.random.default_rng(20261231)
    out = {}

    # Face-flux identity vs paper formula, using SEL dry-velocity convention
    face_abs = []
    face_rel = []
    n_face = 4000
    for _ in range(n_face):
        hL, hR = rng.uniform(0, 10, size=2)
        bL, bR = rng.uniform(-6, 18, size=2)
        qnL, qnR = rng.normal(0, 2, size=2)
        qtL, qtR = rng.normal(0, 2, size=2)
        if rng.random() < 0.15:
            hL = rng.uniform(0, 0.002)
            qnL = qtL = 0.0
        uL, vL = swe_vel(hL, qnL), swe_vel(hL, qtL)
        uR, vR = swe_vel(hR, qnR), swe_vel(hR, qtR)
        Fh, Fqn, Fqt, Fql, Fqr, *_ = paper_audusse_rusanov_flux(hL, uL, vL, bL, hR, uR, vR, bR)
        pairs = [
            (Fh, flux_h(hL, qnL, bL, hR, qnR, bR)),
            (Fqn, flux_qn(hL, qnL, bL, hR, qnR, bR)),
            (Fqt, flux_qt(hL, qnL, qtL, bL, hR, qnR, qtR, bR)),
            (Fql, flux_qn_l(hL, qnL, bL, hR, qnR, bR)),
            (Fqr, flux_qn_r(hL, qnL, bL, hR, qnR, bR)),
        ]
        for a, b in pairs:
            face_abs.append(abs(a - b))
            face_rel.append(abs(a - b) / max(abs(a), abs(b), 1e-30))
    out["face_flux_numpy_vs_paper"] = {
        "n_faces": n_face,
        "max_abs": float(max(face_abs)),
        "max_rel": float(max(face_rel)),
        "n_abs_gt_1e-6": int(sum(d > 1e-6 for d in face_abs)),
    }

    # Kernel rows: independent numpy vs Python compiled vs JS
    rows = random_rows(800, rng)
    # include structured lake-at-rest faces and wet/dry
    rows.append([2.0, 0, 0, 1.0, 1.5, 0, 0, 1.5, 2.5, 0, 0, 0.5, 2.0, 0, 0, 1.0, 2.0, 0, 0, 1.0, 0.01])
    rows.append([0.0, 0, 0, 5.0, 0.0, 0, 0, 4.0, 3.0, 0.4, 0.1, 0.2, 0.0, 0, 0, 6.0, 1.0, 0, 0, 1.0, 0.01])
    rows.append([1e-4, 1e-6, -1e-6, 0.0, 0.0, 0, 0, 0.1, 0.002, 0.001, 0.0, -0.2, 0.0, 0, 0, 0.3, 0.5, 0, 0, 0.0, 0.02])

    py_abs = []
    py_rel = []
    np_abs = []
    np_rel = []
    js_out = js_eval_rows(rows)
    js_abs = []
    js_rel = []
    js_vs_py_abs = []
    for r, js in zip(rows, js_out):
        ind = step_cell(*r)
        py = repo_step(*r)
        for a, b in zip(ind, py):
            d, rel = rel_abs(a, b)
            np_abs.append(d)
            np_rel.append(rel)
        for a, b in zip(py, js[:3]):
            d, rel = rel_abs(a, b)
            js_vs_py_abs.append(d)
        for a, b in zip(ind, js[:3]):
            d, rel = rel_abs(a, b)
            js_abs.append(d)
            js_rel.append(rel)
        # wave speed
        ws_ind = max(abs(swe_vel(r[0], r[1])), abs(swe_vel(r[0], r[2]))) + math.sqrt(G * max(r[0], 0.0))
        ws_py = sel_swe_wave_speed(r[0], r[1], r[2])
        d, rel = rel_abs(ws_ind, ws_py)
        py_abs.append(d)
        py_rel.append(rel)
        d, rel = rel_abs(ws_ind, js[3])
        js_abs.append(d)
        js_rel.append(rel)

    out["kernel_rows"] = {
        "n": len(rows),
        "numpy_vs_python_max_abs": float(max(np_abs)),
        "numpy_vs_python_max_rel": float(max(np_rel)),
        "numpy_vs_js_max_abs": float(max(js_abs)),
        "numpy_vs_js_max_rel": float(max(js_rel)),
        "python_vs_js_max_abs": float(max(js_vs_py_abs)),
        "n_numpy_vs_python_abs_gt_1e-6": int(sum(d > 1e-6 for d in np_abs)),
        "n_numpy_vs_js_abs_gt_1e-6": int(sum(d > 1e-6 for d in js_abs)),
    }

    # float32 independent vs float64 independent on same rows
    f32_abs = []
    for r in rows:
        a = step_cell(*r)
        rf = [float(np.float32(x)) for x in r]
        b = step_cell(*rf)
        for x, y in zip(a, b):
            f32_abs.append(abs(x - y))
    out["kernel_float32_roundtrip_inputs"] = {
        "max_abs": float(max(f32_abs)),
        "note": "independent formula evaluated after casting inputs to float32, compared with float64; not a GPU run",
    }

    # Lake at rest over non-flat bathymetry
    h, qx, qz, b, dx = lake_state(32, 3400, 12345.0, 1.15, 0.92, 12.0, 2.88)
    dt = 0.2 * dx / 40.0
    dt_dx = dt / dx
    h0 = h.copy()
    eta0 = h + b
    max_u_np = 0.0
    max_u_py = 0.0
    max_dh = 0.0
    max_deta = 0.0
    h_np, qx_np, qz_np = h.copy(), qx.copy(), qz.copy()
    h_py, qx_py, qz_py = h.copy(), qx.copy(), qz.copy()
    steps = 200
    for _ in range(steps):
        h_np, qx_np, qz_np = step_grid(h_np, qx_np, qz_np, b, dt_dx, step_cell)
        h_py, qx_py, qz_py = step_grid(h_py, qx_py, qz_py, b, dt_dx, repo_step)
        max_u_np = max(max_u_np, max_speed(h_np, qx_np, qz_np))
        max_u_py = max(max_u_py, max_speed(h_py, qx_py, qz_py))
        max_dh = max(max_dh, float(np.max(np.abs(h_np - h_py))), float(np.max(np.abs(qx_np - qx_py))), float(np.max(np.abs(qz_np - qz_py))))
        max_deta = max(max_deta, float(np.max(np.abs((h_np + b) - eta0))))
    out["lake_at_rest"] = {
        "N": 32,
        "steps": steps,
        "dt": dt,
        "dx": dx,
        "numpy_max_u": max_u_np,
        "python_max_u": max_u_py,
        "max_abs_state_diff_numpy_vs_python": max_dh,
        "numpy_max_abs_eta_drift": max_deta,
        "numpy_min_h": float(np.min(h_np)),
        "python_min_h": float(np.min(h_py)),
        "volume0": float(np.sum(h0) * dx * dx),
        "volume_numpy": float(np.sum(h_np) * dx * dx),
        "volume_python": float(np.sum(h_py) * dx * dx),
    }

    # Wet/dry: lake with a dry island already in bathymetry; add a receding film
    h2, qx2, qz2, b2, dx2 = lake_state(32, 3400, 12345.0, 1.15, 0.92, 12.0, -5.0)
    # dam-like: raise water on west half
    h2[:, :16] += 3.0
    dt2 = 0.15 * dx2 / 50.0
    dt_dx2 = dt2 / dx2
    max_diff = 0.0
    min_h_np = 1e9
    min_h_py = 1e9
    hn, xn, zn = h2.copy(), qx2.copy(), qz2.copy()
    hp, xp, zp = h2.copy(), qx2.copy(), qz2.copy()
    wetdry_steps = 80
    for _ in range(wetdry_steps):
        hn, xn, zn = step_grid(hn, xn, zn, b2, dt_dx2, step_cell)
        hp, xp, zp = step_grid(hp, xp, zp, b2, dt_dx2, repo_step)
        max_diff = max(
            max_diff,
            float(np.max(np.abs(hn - hp))),
            float(np.max(np.abs(xn - xp))),
            float(np.max(np.abs(zn - zp))),
        )
        min_h_np = min(min_h_np, float(np.min(hn)))
        min_h_py = min(min_h_py, float(np.min(hp)))
    out["wet_dry_front"] = {
        "N": 32,
        "steps": wetdry_steps,
        "max_abs_state_diff_numpy_vs_python": max_diff,
        "numpy_min_h": min_h_np,
        "python_min_h": min_h_py,
        "numpy_max_u": max_speed(hn, xn, zn),
        "python_max_u": max_speed(hp, xp, zp),
    }

    # 1D dam break on dry bed
    NX = 200
    L = 1000.0
    dxd = L / NX
    hd = np.zeros((1, NX))
    qxd = np.zeros((1, NX))
    qzd = np.zeros((1, NX))
    bd = np.zeros((1, NX))
    for i in range(NX):
        hd[0, i] = 10.0 if (i + 0.5) * dxd < 500.0 else 0.0
    t = 0.0
    t_end = 8.0
    max_diff_d = 0.0
    steps_d = 0
    hdn, xdn, zdn = hd.copy(), qxd.copy(), qzd.copy()
    hdp, xdp, zdp = hd.copy(), qxd.copy(), qzd.copy()
    while t < t_end - 1e-12:
        sp = 0.0
        for i in range(NX):
            sp = max(sp, sel_swe_wave_speed(hdn[0, i], xdn[0, i], zdn[0, i]))
        dtt = min(0.25 * dxd / max(sp, 1e-12), t_end - t)
        dtdx = dtt / dxd
        hdn, xdn, zdn = step_grid(hdn, xdn, zdn, bd, dtdx, step_cell)
        hdp, xdp, zdp = step_grid(hdp, xdp, zdp, bd, dtdx, repo_step)
        max_diff_d = max(
            max_diff_d,
            float(np.max(np.abs(hdn - hdp))),
            float(np.max(np.abs(xdn - xdp))),
            float(np.max(np.abs(zdn - zdp))),
        )
        t += dtt
        steps_d += 1
    # Ritter L1 for numpy
    c0 = math.sqrt(G * 10.0)
    def ritter(x):
        xi = (x - 500.0) / t
        if xi <= -c0:
            return 10.0
        if xi >= 2 * c0:
            return 0.0
        return ((2 * c0 - xi) ** 2) / (9 * G)
    l1 = 0.0
    l1ref = 0.0
    for i in range(NX):
        x = (i + 0.5) * dxd
        l1 += abs(hdn[0, i] - ritter(x)) * dxd
        l1ref += ritter(x) * dxd
    out["dam_break"] = {
        "NX": NX,
        "t": t,
        "steps": steps_d,
        "max_abs_state_diff_numpy_vs_python": max_diff_d,
        "numpy_rel_L1_vs_ritter": l1 / l1ref,
        "numpy_min_h": float(np.min(hdn)),
        "python_min_h": float(np.min(hdp)),
        "volume_numpy": float(np.sum(hdn) * dxd),
        "volume_python": float(np.sum(hdp) * dxd),
        "volume0": 5000.0,
    }

    # JS grid lake one step vs numpy, using generated JS via node for a few cells already covered;
    # full JS lake: call node driver
    js_lake = subprocess.run(
        ["node", str(HERE / "check_b_js_lake.mjs")],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(HERE),
    )
    out["js_lake"] = json.loads(js_lake.stdout)

    (HERE / "evidence" / "check_b.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

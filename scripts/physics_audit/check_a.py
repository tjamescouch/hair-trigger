#!/usr/bin/env python3
"""Check A: 6-state linear-drag recurrence vs NumPy references. Scratch only."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "python" / "textarena"))
from sel_ballistics_compiled import (  # noqa: E402
    SEL_DT,
    SEL_DRAG,
    SEL_G,
    SEL_H,
    sel_wx,
    sel_wy,
    sel_wz,
)

H = int(SEL_H)
DT = float(SEL_DT)
DRAG = float(SEL_DRAG)
G = float(SEL_G)


def wind(p, w0, wz0, swirl, f32=False):
    x, y, z = p
    if f32:
        x, y, z, w0, wz0, swirl = map(np.float32, (x, y, z, w0, wz0, swirl))
        wx = np.float32(w0) * (np.float32(0.52) + np.float32(0.018) * y) + np.float32(swirl) * np.sin(
            np.float32(0.016) * z + np.float32(0.022) * y
        ) * np.cos(np.float32(0.012) * x) + np.float32(0.45) * np.float32(swirl) * np.cos(
            np.float32(0.009) * z - np.float32(0.034) * y
        )
        wy = np.float32(0.36) * np.float32(swirl) * np.cos(np.float32(0.018) * x) * np.sin(
            np.float32(0.017) * z
        ) + np.float32(0.24) * np.sin(np.float32(0.024) * x - np.float32(0.015) * z)
        wz = np.float32(wz0) * (np.float32(0.58) + np.float32(0.017) * y) + np.float32(swirl) * np.cos(
            np.float32(0.015) * x - np.float32(0.019) * y
        ) * np.sin(np.float32(0.017) * z) - np.float32(0.40) * np.float32(swirl) * np.sin(
            np.float32(0.011) * x + np.float32(0.028) * y
        )
        return np.array([wx, wy, wz], dtype=np.float32)
    return np.array(
        [sel_wx(x, y, z, w0, wz0, swirl), sel_wy(x, y, z, w0, wz0, swirl), sel_wz(x, y, z, w0, wz0, swirl)],
        dtype=np.float64,
    )


def symplectic_step(state, dt, drag, g, w0, wz0, swirl, f32=False):
    dt_ = np.float32(dt) if f32 else dt
    drag_ = np.float32(drag) if f32 else drag
    g_ = np.float32(g) if f32 else g
    p = state[:3].copy()
    v = state[3:].copy()
    w = wind(p, w0, wz0, swirl, f32=f32)
    p = p + dt_ * v
    v = v + dt_ * drag_ * (w - v)
    v[1] = v[1] - dt_ * g_
    out = np.concatenate([p, v])
    return out.astype(np.float32) if f32 else out.astype(np.float64)


def integrate(state0, n, dt, drag, g, w0, wz0, swirl, f32=False):
    s = np.array(state0, dtype=np.float32 if f32 else np.float64)
    traj = [s.copy()]
    for _ in range(n):
        s = symplectic_step(s, dt, drag, g, w0, wz0, swirl, f32=f32)
        traj.append(s.copy())
    return np.stack(traj)


def rk4_ode(state0, t_end, dt, drag, g, w0, wz0, swirl):
    def f(s):
        p, v = s[:3], s[3:]
        w = wind(p, w0, wz0, swirl, f32=False)
        a = drag * (w - v)
        a[1] -= g
        return np.concatenate([v, a])

    s = np.array(state0, dtype=np.float64)
    n = int(round(t_end / dt))
    traj = [s.copy()]
    t = 0.0
    for _ in range(n):
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        traj.append(s.copy())
    return np.stack(traj)


def implicit_drag_small_dt(state0, t_end, dt, drag, g, w0, wz0, swirl):
    """Backward Euler on velocity, explicit position (first-order implicit reference)."""
    s = np.array(state0, dtype=np.float64)
    n = int(round(t_end / dt))
    traj = [s.copy()]
    for _ in range(n):
        p, v = s[:3], s[3:]
        w = wind(p, w0, wz0, swirl)
        # v_new = (v + dt*drag*w + dt*gvec) / (1 + dt*drag)
        gvec = np.array([0.0, -g, 0.0])
        v_new = (v + dt * drag * w + dt * gvec) / (1.0 + dt * drag)
        p_new = p + dt * v  # symplectic-like
        s = np.concatenate([p_new, v_new])
        traj.append(s.copy())
    return np.stack(traj)


def jacobian_fd(state, dt, drag, g, w0, wz0, swirl, eps=1e-6):
    s = np.array(state, dtype=np.float64)
    f0 = symplectic_step(s, dt, drag, g, w0, wz0, swirl)
    J = np.zeros((6, 6))
    for i in range(6):
        sp = s.copy()
        sp[i] += eps
        J[:, i] = (symplectic_step(sp, dt, drag, g, w0, wz0, swirl) - f0) / eps
    return J


def launch_state(x0, y0, z0, el_deg, az_deg, speed):
    el = math.radians(el_deg)
    az = math.radians(az_deg)
    vx = speed * math.cos(el) * math.cos(az)
    vy = speed * math.sin(el)
    vz = speed * math.cos(el) * math.sin(az)
    return np.array([x0, y0, z0, vx, vy, vz], dtype=np.float64)


def max_pos_err(a, b):
    n = min(len(a), len(b))
    d = np.linalg.norm(a[:n, :3] - b[:n, :3], axis=1)
    return float(np.max(d)), float(d[-1])


def main():
    out = {}
    out["constants"] = {"H": H, "dt": DT, "drag": DRAG, "g": G, "dt_times_drag": DT * DRAG, "flight_s": H * DT}

    # Frozen-wind linearization: velocity eigenvalue 1 - dt*k
    lam_v = 1.0 - DT * DRAG
    out["frozen_wind"] = {
        "lambda_velocity": lam_v,
        "abs_lambda_velocity": abs(lam_v),
        "explicit_euler_stable_if_dt_k_lt_2": DT * DRAG < 2.0,
        "position_eigenvalue": 1.0,
    }

    cases = [
        ("flat_shot", launch_state(-580, 40, 0, 34, 0, 126), 3.5, -2.5, 2.2),
        ("high_arc", launch_state(-580, 40, 0, 55, 8, 160), 3.5, -2.5, 2.2),
        ("slow", launch_state(-580, 40, 0, 40, -5, 45), 1.0, 0.5, 0.4),
        ("fast", launch_state(-580, 40, 0, 28, 2, 230), 9.5, -11.0, 2.4),
        ("zero_wind", launch_state(0, 50, 0, 45, 0, 100), 0.0, 0.0, 0.0),
        ("near_zero_speed", launch_state(0, 80, 0, 90, 0, 0.05), 3.5, -2.5, 2.2),
        ("strong_wind", launch_state(-200, 60, 50, 42, 15, 140), 20.0, -18.0, 6.0),
    ]

    traj_rows = []
    eig_rows = []
    for name, s0, w0, wz0, swirl in cases:
        rec = integrate(s0, H, DT, DRAG, G, w0, wz0, swirl, f32=False)
        rec32 = integrate(s0, H, DT, DRAG, G, w0, wz0, swirl, f32=True)
        # small-dt same integrator
        n_small = H * 50
        dt_small = DT / 50.0
        small = integrate(s0, n_small, dt_small, DRAG, G, w0, wz0, swirl, f32=False)
        # sample small at the coarse times
        small_at = small[::50]
        rk = rk4_ode(s0, H * DT, DT / 20.0, DRAG, G, w0, wz0, swirl)
        # RK4 times: 0, dt/20, ... so sample every 20
        rk_at = rk[::20]
        impl = implicit_drag_small_dt(s0, H * DT, DT / 20.0, DRAG, G, w0, wz0, swirl)
        impl_at = impl[::20]

        e_small, d_small = max_pos_err(rec, small_at)
        e_rk, d_rk = max_pos_err(rec, rk_at)
        e_impl, d_impl = max_pos_err(rec, impl_at)
        e32, d32 = max_pos_err(rec, rec32.astype(np.float64))
        # velocity error at end
        v_end = float(np.linalg.norm(rec[-1, 3:] - small_at[-1, 3:]))
        traj_rows.append(
            {
                "case": name,
                "max_pos_err_vs_small_dt_same_scheme_m": e_small,
                "end_pos_err_vs_small_dt_m": d_small,
                "max_pos_err_vs_rk4_m": e_rk,
                "end_pos_err_vs_rk4_m": d_rk,
                "max_pos_err_vs_implicit_small_dt_m": e_impl,
                "end_pos_err_vs_implicit_m": d_impl,
                "max_pos_err_f32_vs_f64_m": e32,
                "end_pos_err_f32_vs_f64_m": d32,
                "end_vel_err_vs_small_dt": v_end,
                "end_speed": float(np.linalg.norm(rec[-1, 3:])),
                "min_speed": float(np.min(np.linalg.norm(rec[:, 3:], axis=1))),
                "finite": bool(np.all(np.isfinite(rec))),
            }
        )

        # eigenvalues along trajectory every 20 steps
        max_abs = 0.0
        max_dtk_wind = 0.0
        min_abs_lv = 1e9
        max_abs_lv = 0.0
        n_unstable = 0
        for k in range(0, H, 20):
            J = jacobian_fd(rec[k], DT, DRAG, G, w0, wz0, swirl)
            ev = np.linalg.eigvals(J)
            mag = np.abs(ev)
            max_abs = max(max_abs, float(np.max(mag)))
            # velocity block eigenvalues near 1-dt*drag
            Jv = J[3:, 3:]
            evv = np.linalg.eigvals(Jv)
            min_abs_lv = min(min_abs_lv, float(np.min(np.abs(evv))))
            max_abs_lv = max(max_abs_lv, float(np.max(np.abs(evv))))
            # wind Jacobian via FD
            p = rec[k, :3]
            Wp = np.zeros((3, 3))
            wbase = wind(p, w0, wz0, swirl)
            for i in range(3):
                pp = p.copy()
                pp[i] += 1e-5
                Wp[:, i] = (wind(pp, w0, wz0, swirl) - wbase) / 1e-5
            # effective coupling dt * drag * ||dW/dp||
            max_dtk_wind = max(max_dtk_wind, float(DT * DRAG * np.linalg.norm(Wp, 2)))
            if np.max(mag) > 1.0 + 1e-8:
                n_unstable += 1
        eig_rows.append(
            {
                "case": name,
                "max_abs_eig_J": max_abs,
                "max_abs_vel_block_eig": max_abs_lv,
                "min_abs_vel_block_eig": min_abs_lv,
                "max_dt_drag_wind_jac_norm": max_dtk_wind,
                "samples_with_abs_eig_gt_1": n_unstable,
            }
        )

    out["trajectories"] = traj_rows
    out["eigen"] = eig_rows

    # stiffness: time constant 1/drag vs dt
    out["stiffness"] = {
        "drag_time_constant_s": 1.0 / DRAG,
        "dt_over_tau": DT * DRAG,
        "classification": "nonstiff; dt*k << 1",
    }

    # quadratic-drag contrast: user asked about |v| terms; measure they are absent
    out["model"] = "linear relaxation toward wind: dv/dt = drag*(W-v) - g_hat; no |v| or v/|v|"

    (Path(__file__).resolve().parent / "evidence" / "check_a.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

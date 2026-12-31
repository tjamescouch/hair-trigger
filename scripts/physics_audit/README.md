# Physics audit harnesses

Read-only numerical checks for `audit.md`. Run from the repository root unless noted.

| Script | Command |
|---|---|
| Check A drag recurrence | `python3 scripts/physics_audit/check_a.py` |
| Check A JS free flight | `node scripts/physics_audit/check_a_js.mjs` |
| Check A JS vs NumPy | `python3 scripts/physics_audit/compare_a_js.py` |
| Check A perturbation growth | `python3 scripts/physics_audit/check_a_growth.py` |
| Check B Audusse/Rusanov | `python3 scripts/physics_audit/check_b.py` |
| Check B JS lake | `node scripts/physics_audit/check_b_js_lake.mjs` |
| Check B M2 face flux | `python3 scripts/physics_audit/check_m2.py` |
| Check B float32 arithmetic | `python3 scripts/physics_audit/check_swe_f32_arith.py` |
| Check B float32 input cast | `python3 scripts/physics_audit/check_swe_f32_worst.py` |
| Check C argmin / max_grad | `node scripts/physics_audit/check_c.mjs` |
| Python vs JS aim solvers | `python3 scripts/physics_audit/check_aim_backends.py` |
| WebGL2 SWE + trajectory | serve the repo root, then open `scripts/physics_audit/gpu_swe_diag.html` and `scripts/physics_audit/gpu_traj.html` |
| WGSL compile probe | serve the repo root, then open `scripts/physics_audit/wgsl_probe.html` |

JSON written by the Python checks lands in `scripts/physics_audit/evidence/`.

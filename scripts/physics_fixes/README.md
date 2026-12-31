# Physics-audit fixes

Evidence for the two fixes requested from `audit.md`. Run from the repository root.

## Issue 1 — daemon aim solver

```
python3 scripts/physics_fixes/check_aim_parity.py
cd src && npx tsx --test ../test/aim-solver-parity.test.ts
```

Base (unfixed) outputs: `evidence/aim_parity_base.stdout.txt`, `evidence/check_aim_parity_base.stdout.json`, `evidence/check_aim_backends_base.stdout.json`.
After the fix: `evidence/aim_parity_after.stdout.txt`, `evidence/check_aim_parity_after.stdout.json`, `evidence/check_aim_backends_after.stdout.json`, `evidence/aim_parity_extra_shots.stdout.json`.

Tolerance: elevation, azimuth and speed agree with `solvePureSelArgminAim` within 0.011 (the JS values are already `toFixed(2)`).

## Issue 2 — near-dry SWE velocity

```
python3 scripts/physics_fixes/check_swe_near_dry.py
python3 scripts/physics_audit/check_b.py
python3 scripts/physics_audit/check_m2.py
node scripts/physics_audit/check_b_js_lake.mjs
cd src && npx tsx --test ../test/swe-near-dry-velocity.test.ts ../test/swe-m0.test.ts ../test/swe-m2.test.ts
```

WebGL2: serve the repo root and open `scripts/physics_audit/gpu_swe_diag.html`.
WGSL/WebGPU SWE kernels are not in the generated WGSL (aim graph only): **UNVERIFIED**.

Base outputs: `evidence/swe_near_dry_base.stdout.txt`, `evidence/swe_near_dry_base.wave.json`, `evidence/check_swe_f32_arith_base.stdout.json`.
After: `evidence/swe_near_dry_after.stdout.txt`, `evidence/check_swe_near_dry_after.stdout.json`, `evidence/check_b_after.stdout.json`, `evidence/check_m2_after.stdout.json`, `evidence/check_b_js_lake_after.stdout.json`, `evidence/gpu_swe_diag_after.json`.

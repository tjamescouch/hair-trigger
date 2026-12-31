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

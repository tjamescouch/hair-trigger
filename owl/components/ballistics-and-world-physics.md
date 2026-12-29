# ballistics-and-world-physics

selection calculus physical fields, analytical derivatives, crosswind trajectory solver, shrapnel fallout integrator, progressive heightmap/nurbs mesher, and visual ocean and cloud tensor solvers.

## state

- seeded `2,800` m x `2,400` m two-island terrain parameters (`seed`, `c0`, `c1`, `c2`), per-map sea level, and active Gaussian impact craters (`x`, `z`, `radius`, `depth`)
- match-constant 3D wind parameters (`w0`, `wz0`, `swirl`) defining altitude-sheared, swirling valley crosswinds and convective vertical velocity `(wx, wy, wz)`
- progressive island-graded terrain mesh rungs (`65 -> 129` default, `257` balanced, `385` ultra) and opt-in `129 x 129` rational bicubic `C^2` NURBS control net with curvature weights in `[1, 3.5]`
- visual-only GPU ping-pong simulation buffers: `256 x 256` 2D depth-varying wave PDE state, 2D shallow-water Navier-Stokes (`h`, `qx`, `qz`, bed `b`, foam) state, and `128 x 128 x 4` four-altitude (`305` m, `390` m, `475` m, `560` m across `9.6` km x `9.6` km) Eulerian cloud density tensor state

## capabilities

- evaluate continuous island terrain height and analytical partial derivatives (`'[x]`, `'[z]`) enforcing per-unit maximum climb grades (`0.44` heavy tank, `0.60` tracked harvester, `1.15` infantry trooper)
- evaluate opt-in rational bicubic `C^2` NURBS elevation and exact quotient-rule gradients (`< 5e-3` vs `5` cm finite differences) with zero control-net allocation when disabled
- integrate `440`-step (`dt = 0.058` s, `g = 9.81`, `drag = 0.036`) 3D wind-sheared ballistic trajectories over cratered terrain (`integratePureSel3dArc`)
- solve crosswind-compensated launch `[elevation, azimuth, muzzle_speed]` off the render thread (`aim-worker.mjs`, `solvePureSelArgminAim`) minimizing terminal squared miss plus `0.00045 * speed^2` (`~1.2` m miss over `1.16` km vs `99.1` m uncompensated wind drift)
- solve `aim` at runtime via the L-BFGS strategy declared in `hair_trigger_ballistics.sel` [partial: runtime uses a 100-point coarse grid plus 16-iteration coordinate pattern search mirroring the SEL objective step-for-step across JS and hair_trigger_aim.sel rather than L-BFGS]
- advect post-intercept ABM warhead breakup fragments (`24` in rulebook/SEL port, up to `32` configurable) through the 3D wind field down to per-map sea level or terrain to compute downwind collateral HP, city, and troop damage (`simulateAbmInterceptShrapnelFallout`)
- evaluate `26` km `7`-mode golden-angle dispersive deep-water ocean elevation and analytical wave slopes (`omega(k) = sqrt(g|k|) + k . U_wind`)
- step opt-in visual 2D shallow-water Navier-Stokes currents (well-balanced Audusse hydrostatic reconstruction, MUSCL generalised-minmod `theta = 1.3` with `1` cm wet-cell limiter, SSP-RK2 Heun stepping, implicit quadratic bottom drag, bounded convex foam relaxation `<= 0.55`, and automatic `10` s health check disabling the solver if speed exceeds `15` m/s or float FBOs are unsupported)
- step the 4-layer 3D wind-sheared Eulerian cloud tensor field via RK2 midpoint semi-Lagrangian advection, 2x2 horizontal velocity-gradient divergence and shear-strain filamentation, vertical convective updraft/downdraft coupling, and orographic central-massif lift

## interfaces

exposes:
- `sel_terrain_seeded_js`, `sel_terrain_grad_x_js`, `sel_terrain_grad_z_js`, `sel_water_js`, `sel_water_grad_x_js`, `sel_water_grad_z_js`, `sel_wx_js`, `sel_wy_js`, `sel_wz_js` - compiled selection calculus scalar field functions and flat 3-address SSA WebGL2/WGSL shader modules
- `integratePureSel3dArc`, `solvePureSelArgminAim`, `simulateAbmInterceptShrapnelFallout` - deterministic trajectory, solver, and shrapnel physics
- `ProgressiveHeightmapMesher`, `computeNurbsControlWeights`, `evalBicubicNurbsHeightAndGrad` - progressive `C^1` and opt-in `C^2` NURBS terrain evaluators
- `stepHairTriggerCloudTensor` and shallow-water GPU steppers - visual-only atmospheric and ocean tensor updaters

depends on:
- compiled `.sel` artifacts from `hair_trigger_ballistics.sel` and `hair_trigger_aim.sel`

## invariants

- visual-only solvers (shallow-water Navier-Stokes currents, 2D wave PDE, 4-layer 3D cloud tensor field, and `C^2` NURBS surface refinement) never mutate or feed into [arena-rulebook](arena-rulebook.md) state transitions
- well-balanced shallow-water hydrostatic reconstruction preserves lake-at-rest equilibrium and non-negative water depth `h >= 0` under CFL time stepping
- flattened GLSL shader emission stays strictly below ANGLE's `256`-node AST expression depth limit

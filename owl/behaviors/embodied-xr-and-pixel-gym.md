# embodied-xr-and-pixel-gym

embodied human play across desktop and hand-tracked meta quest webxr, alongside pure-pixel external rl stepping over localhost websocket.

## flow

1. when a seat is assigned to a human (`?east=human` or West human co-op) or controlled via `?gym_ws=ws://127.0.0.1:PORT`, [arena-rulebook](../components/arena-rulebook.md) spawns that seat's commander avatar (`w.<side>_cmdr`) at its base and locks [embodied-viewport-and-xr](../components/embodied-viewport-and-xr.md) to embodied cameras (`1.6` m first-person walk, quad-rotor FPV recon drone, or rocket nose-cone).
2. walking inputs (WASD, Quest Touch thumbsticks, or `HairTriggerPixelEnv` action dimensions `0..3`) step `hairTriggerWalkCommander` in `2` m sub-steps up to `7` m/s respecting `0.9` maximum terrain slope and map bounds; entering deep water with swimming enabled slows movement to `swimSpeed`, drifts the commander with live ocean currents, and widens enemy spotting range by `1.5x`.
3. switching to the FPV drone camera (`drone` preset, VR vantage, or `view_select > 0.33`) flies the quad-rotor through `stepFpvDronePhysics` coupled to local 3D SEL wind forces `(wx, wy, wz)`—controlled on Meta Quest either by Touch controllers or controller-free WebXR hand-tracking (two-hand wing-plane bank/yaw attitude and index-thumb pinch gestures)—while `hairTriggerFlyRecon` integrates deterministic enemy AA attrition (`140` m base AA, `320` m armed ABM, `260` m lasers, `110` m garrison, plus `20` s/round loiter fire).
4. manual barrel slewing (UI sliders or `HairTriggerPixelEnv` dimensions `5..7`) updates the visible 3D straight-line launcher ray and cannon spread cone; triggering manual fire or salvo (`action_slot` `1` or `2`) submits `[ACTION: fire|salvo] angle=<el> azimuth=<az> power=<spd>` to [arena-rulebook](../components/arena-rulebook.md) for direct-aim resolution without solver assistance.
5. on every desktop render frame after `orbitControls.update()`, [embodied-viewport-and-xr](../components/embodied-viewport-and-xr.md) runs `clampHairTriggerCameraAboveSurface` so no camera clips through drawn mesh ridges, analytical terrain, or live ocean wave crests; when `?gym_ws` is active, it blits `renderer.domElement` (excluding all DOM HUD text) into a `24 + H * W * 3` byte RGB packet and sends it to `HairTriggerPixelEnv`.

## failure modes

- commander walks within `150` m of an enemy structure (or `225` m+ while swimming, or `200` m of an enemy drone-strike target): `hairTriggerCommanderSpotted` reveals `leader@X,Z` in the AI opponent's board prompt and unlocks `[ACTION: snipe]`.
- commander is outside its `10` m base bunker radius when hit by a warhead crater (`< 24` m, or `< 12` m rocket), ABM shrapnel (`< 6` m), enemy drone strike (`< 40` m), enemy ground offensive near own base (`< 80` m), or enemy base garrison (`< 80` m): [arena-rulebook](../components/arena-rulebook.md) records decapitation (`end_reason: "decapitated"`) and awards immediate victory to the opposing side.
- recon drone integrity drops to `0` under enemy air defenses: the drone crashes and burns at its current position without ending the match, and a free replacement spawns at base `2` round ticks later.
- shallow-water GPU ocean velocity exceeds `15` m/s during the `10` s health check or float FBO support is missing: [embodied-viewport-and-xr](../components/embodied-viewport-and-xr.md) re-seeds once and then disables the shallow-water solver cleanly, falling back to the `7`-mode analytical `.sel` dispersive ocean.

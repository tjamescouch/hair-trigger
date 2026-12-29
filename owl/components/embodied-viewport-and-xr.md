# embodied-viewport-and-xr

3d island battlefield renderer, camera surface constraint system, procedural architectural texture baker, embodied human and fpv drone rig, local voice audio router, and meta quest webxr interface.

## state

- 3D scene graph mirroring [arena-rulebook](arena-rulebook.md) state: terrain mesh, `26` km ocean plane, `22` km sky dome, `3`D volumetric AABB raymarched cloud deck + sheared terrain cloud shadow uniforms, pooled missiles (`24` salvo slots), dotted aim rays, interceptors, shrapnel, laser beams, decoys (`12` pooled), drones (`24` pooled per side), silos, turbines, hyperboloid reactors, pumps, owner-styled skyscrapers with city rings and unrest arcs, VRM commander avatars, and optional persistent unit/tank wrecks
- camera rig state: orbit/pan/zoom camera with `0.90` default viscosity, dynamic open-sea speed compensation, embodied first-person walk camera (`1.6` m eye height), aerodynamic wind-coupled quad-rotor FPV recon/strike drone camera, warhead nose-cone camera, and `immersive-vr` stereo rig (`depthFar: 28000`)
- dual `96 x 96` off-screen WebGL retinal eye canvases (`west-retina-img`, `lily-retina-img`)
- `< 38` FPS dynamic frame-time governor stage counter (`_htGovShedStage`) and opt-in heavy visual toggles (shallow-water ocean, `C^2` NURBS mesh, `3`D tensor clouds, `7,200` grass tufts, `1,100` wispy wind streamlines, blast boulders, StrataWeave building textures, `~6`-minute day/night cycle)
- shared Web Audio master gain and dedicated AI voice gain routing all TTS speech and procedural sound effects

## capabilities

- render every rule-resolved structure, salvo missile, crater (held back per missile until impact), wind-tracking turbine rotor, running reactor steam plume, scrammed red warning lamp, `24` m meltdown zone, city defection ring thickness pulse, and commander casualty posture
- bake five seamless `2 * pi`-periodic architectural building materials (`concrete`, `block`, `corrugated`, `plate`, `glass`) on the GPU from analytical `.sel` height derivatives (`normalize(vec3(-du, -dv, 16.0))`), styling skyscrapers dynamically by nearer/owning faction (`glass` for Heavy, `concrete` for Swarm)
- clamp desktop cameras above terrain and live waves every frame after `orbitControls.update()` (`clampHairTriggerCameraAboveSurface`), enforcing `camera.y >= max(rulesTerrainY, drawnMeshNearPlaneRingY, liveOceanWaveY) + 1.55` m and `target.y >= surfaceY - 0.15` m while allowing sub-sea-level canyon flight on dry biomes (`hasWater: false`)
- lock human-commanded sides exclusively to embodied cameras (`walk`, `drone`, `rocket`), blocking god-eye RTS presets and projecting a physical straight-line launcher barrel ray and cannon spread cone for skill-based manual aiming (`angle`, `azimuth`, `power`)
- animate VRM commander bodies from three explicit sources combined: `14`-gesture `motor0.Wm` neural readout, text keyword triggers, and procedural blink/breathing/gaze/lip-sync
- run full `360`-degree Meta Quest / Horizon OS `immersive-vr` sessions (`local-floor`, `renderer.setAnimationLoop`) with Quest Touch locomotion, `4` VR vantages, controller-free WebXR hand-tracking index-thumb pinch detection, two-hand wing-plane bank/yaw attitude flight for the FPV drone, and ray-pinch interactive `3`D world-space HUD buttons (`CLOSE`, `EXIT VR`)
- shed heavy visual effects automatically in stages when frame rate drops below `38` FPS (including skipping StrataWeave building texture reads via a shared uniform in stage 2 without shader recompilation)
- route all avatar speech synthesis off the render thread through shared master and voice volume controls (`ht-master-vol-slider`, `ht-voice-vol-slider`, `ht-voice-mute-btn`) and halt speech cleanly on page unload
- synthesize spatialized 3D acoustic propagation and speed-of-sound (`343` m/s) shockwave arrival delay via Web Audio HRTF so embodied human/VR commanders hear distant silo ignition seconds after seeing the flash, whistle incoming warheads overhead by Doppler pitch, and triangulate enemy batteries through cloud cover or night darkness [not-implemented: speed-of-sound Doppler & HRTF ballistic audio]
- provide a tactile in-world diegetic artillery rangefinder & wind-drift ballistic scope (`[B]` binocular / periscope overlay with elevation mil-dots and live wind-streamer flags) so a human player aiming manually (`angle`, `azimuth`, `power`) can visibly read valley crosswind shear and walk shots onto target by skill rather than guessing numbers [not-implemented: diegetic binocular rangefinder & wind-flag scope]
- render live split-screen "AI Eye vs AI Eye" spectator television mode showing both VLMs' raw `96 x 96` / `128 x 128` pure-pixel retinal feeds, active attention/saliency gaze crosshairs, and wall-clock inference countdown bars side-by-side above the 3D island arena [not-implemented: dual-retina spectator broadcast HUD]

## interfaces

exposes:
- interactive `3`D WebGL2/WebXR application (`files/avatar/index.html` built into standalone static bundle `files/web/index.html`)
- `clampHairTriggerCameraAboveSurface`, `htMinCameraYAt`, `htWaterSurfaceYAt` - post-controls camera surface floor enforcement
- `toggleMetaQuestVR`, `readXrHandTrackingInputs`, `hitTestXrWorldHudRay` - WebXR stereo and hand-tracking controls
- `htAimSourcePill` and raw thought/speech transcript HUD - live attribution of solver auto-aim vs direct barrel aim and model vs scripted/placeholder identity

depends on:
- [arena-rulebook](arena-rulebook.md)
- [ballistics-and-world-physics](ballistics-and-world-physics.md)
- [browser-vlm-engine](browser-vlm-engine.md)
- generated StrataWeave surface module (`strataweave_buildings.js`)

## invariants

- zero visual-only combat outcomes: the `3`D scene never invents intercepts, hits, misses, craters, or casualties that [arena-rulebook](arena-rulebook.md) did not resolve
- no debug wind arrow meshes or orthogonal Cartesian egg-crate wave grid artifacts appear in the scene; wind lines and ocean waves animate continuously even when no VRM mesh is loaded
- camera surface clamping always executes after `orbitControls.update()` in the render loop so orbit damping cannot push the camera underground or underwater
- headless stub renderers skip GPU surface baking cleanly without throwing

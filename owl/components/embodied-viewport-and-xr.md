# embodied-viewport-and-xr

3d island battlefield renderer, speed-of-sound hrtf/doppler ballistic audio engine, 3.6x binocular rangefinder, camera surface clamp, procedural architectural texture baker, embodied human and fpv drone rig, and meta quest webxr interface.

## state

- `3`D scene graph mirroring [arena-rulebook](arena-rulebook.md) state: terrain mesh, `26` km ocean plane, `22` km sky dome, `3`D AABB-raymarched volumetric cumulus cloud deck with wind-sheared terrain cloud shadows, pooled missiles (`24` salvo slots), dotted aim rays, interceptors, shrapnel, laser beams, decoys (`12` pooled), drones (`24` pooled per side), silos, wind turbines, hyperboloid reactors, coastal pumps, faction-styled skyscrapers with city rings and unrest arcs, VRM commander avatars, and optional persistent unit wrecks
- camera rig state: orbit/pan/zoom camera (`0.90` default viscosity with adaptive open-sea speed compensation), embodied first-person walk camera (`1.6` m eye height), aerodynamic wind-coupled quad-rotor FPV recon/strike drone camera, warhead nose-cone camera, `3.6x` optical binocular zoom state, and `immersive-vr` stereo rig (`depthFar: 28000`)
- dual `96 x 96` off-screen WebGL first-person retinal eye buffers for West and East AI seats
- staged `< 38` FPS frame-time governor state and opt-in heavy visual toggles (shallow-water ocean, `C^2` NURBS mesh, `3`D tensor clouds, `7,200` grass tufts, `1,100` wind streamlines, blast boulders, StrataWeave building textures, `~6`-minute day/night cycle)
- spatial acoustic shockwave arrival queue (`c = 343.0` m/s), in-flight warhead radial Doppler pitch state, and shared Web Audio master and dedicated AI voice gain buses

## capabilities

- render every rule-resolved structure, salvo missile, crater (held back per missile until impact), wind-tracking turbine rotor, running reactor steam plume, scrammed warning lamp, `24` m meltdown zone, city defection ring pulse, and commander casualty posture
- bake five seamless `2 * pi`-periodic architectural building materials (`concrete`, `block`, `corrugated`, `plate`, `glass`) on the GPU from analytical `.sel` height derivatives, styling skyscrapers dynamically by nearer or owning faction (`glass` for Heavy, `concrete` for Swarm)
- clamp desktop cameras above terrain and live waves every frame after orbit-control updates, keeping eye height at least `1.55` m above the maximum of analytical rules terrain, near-plane drawn mesh triangles, and live ocean wave crests (while allowing sub-sea-level canyon flight on dry biomes)
- lock human-commanded sides exclusively to embodied cameras (`walk`, `drone`, `rocket`), blocking god-eye RTS presets and projecting a physical straight-line launcher barrel ray and cannon spread cone for skill-based manual aiming (`angle`, `azimuth`, `power`)
- propagate `3`D spatialized ballistic audio over Web Audio `HRTF` panners at the physical speed of sound (`343.0` m/s, clamped at `8.5` s maximum queue horizon) with arrival shockwave announcements and continuous radial Doppler frequency shifting (`c / (c - v_r)`) on incoming and receding warheads
- toggle a diegetic `3.6x` artillery binocular rangefinder (`[B]` shortcut or HUD button, narrowing field of view to `max(11.5 deg, 0.28 * fov)`) with an SVG mil-dot reticle and `72`-step analytical `.sel` sightline raymarch reporting live range (`m`), azimuth (`deg`), midpoint crosswind shear (`m/s`), and acoustic arrival lag (`s`)
- animate VRM commander bodies from three combined sources: `14`-gesture neural motor readout, text keyword triggers, and procedural blink, breathing, gaze, and lip-sync
- run full `360`-degree Meta Quest / Horizon OS `immersive-vr` sessions (`local-floor`) with Quest Touch locomotion, `4` VR vantages, controller-free WebXR hand-tracking index-thumb pinch detection, two-hand wing-plane bank/yaw attitude flight for the FPV drone, and ray-pinch interactive `3`D world-space HUD buttons (`CLOSE`, `EXIT VR`)
- shed heavy visual effects automatically in stages when frame rate drops below `38` FPS (including skipping architectural surface texture reads via a shared shader uniform without recompilation)
- route all avatar speech synthesis off the render thread through independent master volume, AI voice volume, and voice mute controls, halting speech cleanly on page unload
- broadcast a live split-screen "AI-Eye-vs-AI-Eye" spectator HUD pairing West and East raw pure-pixel retinal feeds, saliency crosshairs, inference countdown bars, and instant warhead nose-cone kill-cam replays above the `3`D arena [not-implemented: split-screen AI-Eye-vs-AI-Eye broadcast and warhead nose-cone kill-cam replay]

## interfaces

exposes:
- standalone client-side `3`D WebGL2/WebXR battlefield application (`files/avatar/index.html` compiled into `files/web/index.html`)
- post-controls camera surface floor clamp and water-elevation query helpers
- speed-of-sound `HRTF` shockwave scheduler, radial Doppler pitch updater, and `3.6x` binocular rangefinder controller
- Meta Quest WebXR stereo session launcher, controller-free hand-tracking reader, and `3`D HUD ray-pinch hit-tester
- live aim-attribution badge and raw thought/speech transcript HUD

depends on:
- [arena-rulebook](arena-rulebook.md)
- [ballistics-and-world-physics](ballistics-and-world-physics.md)
- [browser-vlm-engine](browser-vlm-engine.md)
- generated StrataWeave surface module (`strataweave_buildings.js`)

## invariants

- zero visual-only combat outcomes: the `3`D scene never invents intercepts, hits, misses, craters, or casualties that [arena-rulebook](arena-rulebook.md) did not resolve
- acoustic arrival delay equals Euclidean source-to-listener distance divided by `343.0` m/s (up to `8.5` s), approaching warheads shift pitch upward (`ratio > 1`), receding warheads shift pitch downward (`ratio < 1`), and purely transverse flight yields `ratio = 1`
- no debug wind arrow meshes or Cartesian egg-crate wave artifacts appear in the scene; wind streamlines, clouds, and ocean waves animate continuously even when no VRM mesh is loaded
- camera surface clamping always executes after orbit-control updates so damping cannot push the camera underground or underwater
- headless stub renderers skip GPU surface baking cleanly without throwing

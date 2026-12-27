# Hair Trigger

![Hair Trigger — Colossal Volcanic Island, Pure-SEL Ocean, Civilian Cities & 3D Wind-Field Ballistics](minigames/images/01_hair_trigger_island_cities.png)

**Hair Trigger** is a dystopian 3D ballistic warfare, Red Hotline diplomacy, civilian city-building, and mid-air missile defense strategy game played live by **embodied visual and proprioceptive WebGPU transformers** (forked from [Kindera](https://github.com/tjamescouch/kindera) and powered by pure **Selection Calculus** `.sel` GPU shaders).

## Core Mechanics (`v1.0.0`)

- **100% Pure Selection Calculus (`.sel`) -> WebGL2 Physics & Ocean Shaders:**
  - [`sel/hair_trigger_ballistics.sel`](sel/hair_trigger_ballistics.sel) defines the `400m × 360m` volcanic mountain island `terrain(x, z)`, the lowered `-6.5m` wind-driven ocean wave surface `water(x, z, time, w0, wz0)`, the spatially varying 3D atmospheric wind vector field $\mathbf{W}(x, y, z) \in \mathbb{R}^3$, the 6-state aerodynamic drag-and-wind ballistic recurrence, and the `@[u: [3]]` `argmin` firing solver.
  - [`scripts/compile_sel_to_webgl.py`](scripts/compile_sel_to_webgl.py) compiles `.sel` AST-to-AST into `#version 300 es` WebGL2 Transform Feedback trajectory shaders, a 2,304-thread parallel GPU `argmin` fragment solver, JavaScript, and Python.
- **Civilian Cities, Collateral Ruin & Leader Survival:**
  - West City (**Twin**, `-88m`) and East City (**Lily**, `+88m`) construct glowing 3D civilian apartment districts during peace and ceasefire turns (`🏗 City`).
  - Ballistic impacts shatter nearby civilian blocks into charred rubble, and if a city's leader avatar is destroyed (`0% HP`), her entire metropolis collapses into dark ruins.
- **Proportional-Navigation Mid-Air ABM Missile Defense (`🛡 ABM`):**
  - High-speed cyan ABM interceptor batteries scramble to vaporize incoming warheads mid-air above the mountain range before impact.
- **Embodied Visual (`vision0.Wv`) & Proprioceptive (`proprio0.Wp`) AI Commanders:**
  - Live `96 × 96` first-person retinal pixel streams from Lily's East Ridge POV and 16-channel 3D VRM muscle-spindle feedback project straight into Layer 0 of the active transformer, with online REINFORCE `ΔW` weight updates after every turn and a `< 8 GB` RAM browser memory guard on startup.

## Next Game Roadmap (RTS & Strategic Expansion)

1. **RTS Resource Harvesting & Base Construction:** Command-and-Conquer style mobile harvesters, radar domes, power plants, ABM SAM sites, and multi-district city economies across the volcanic island.
2. **Multi-Battery Saturation Salvos & Layered Air Defense:** Early-warning coastal radar, decoy MIRVs, interceptor ammo economy, and naval offshore platforms in the pure-SEL ocean.
3. **4-Track Dark Synth Lyria Soundtrack Mixer:** Seamless multi-song dynamic tension crossfading keyed to DEFCON `5 -> 1` escalation.

## Run Locally or Build Pure-Browser WebGPU Bundle

```bash
npm install
npm run build
npm run build:web
node scripts/serve-voiced-zork.mjs 5174
```

## License

MIT.

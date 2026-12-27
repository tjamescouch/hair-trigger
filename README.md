# Hair Trigger

![Hair Trigger — Colossal Volcanic Island, Pure-SEL Ocean, Civilian Cities & 3D Wind-Field Ballistics](files/images/01_hair_trigger_island_cities.png)

**Play Live in Your Browser (WebGPU):** [**https://tjamescouch.github.io/hair-trigger/**](https://tjamescouch.github.io/hair-trigger/)

**Hair Trigger** is a dystopian 3D ballistic warfare, Red Hotline diplomacy, civilian city-building, and mid-air ABM missile defense strategy game played live by **embodied visual and proprioceptive WebGPU transformers** (spun off from [Kindera](https://github.com/tjamescouch/kindera) and powered by pure **Selection Calculus** `.sel` GPU shaders).

## Repository Layout

- [`.github/`](.github/) — Continuous Integration (`CI`) and pure-browser WebGPU GitHub Pages deployment workflows.
- [`src/`](src/) — Pure Selection Calculus physics & ocean shaders ([`src/sel/hair_trigger_ballistics.sel`](src/sel/hair_trigger_ballistics.sel)), `.sel -> WebGL2` AST compiler ([`src/scripts/compile_sel_to_webgl.py`](src/scripts/compile_sel_to_webgl.py)), WebGPU transformer & browser arena engine ([`src/web/`](src/web/)), and TypeScript/Python game servers.
- [`files/`](files/) — 3D WebGL2/VRM viewport UI, static WebGPU bundle, VRM avatar assets, screenshots, and model configurations.
- [`test/`](test/) — Automated ballistic physics, pure-SEL ocean/terrain, WebGPU BPE engine, and strategic arena test suites.

## Core Mechanics (`v1.0.0`)

- **100% Pure Selection Calculus (`.sel`) -> WebGL2 Physics & Ocean Shaders:**
  - [`src/sel/hair_trigger_ballistics.sel`](src/sel/hair_trigger_ballistics.sel) defines the `400m × 360m` volcanic mountain island `terrain(x, z)`, the lowered `-6.5m` wind-driven ocean wave surface `water(x, z, time, w0, wz0)`, the spatially varying 3D atmospheric wind vector field $\mathbf{W}(x, y, z) \in \mathbb{R}^3$, the 6-state aerodynamic drag-and-wind ballistic recurrence, and the `@[u: [3]]` `argmin` firing solver.
  - [`src/scripts/compile_sel_to_webgl.py`](src/scripts/compile_sel_to_webgl.py) compiles `.sel` AST-to-AST into `#version 300 es` WebGL2 Transform Feedback trajectory shaders, a 2,304-thread parallel GPU `argmin` fragment solver, JavaScript, and Python.
- **Civilian Cities, Collateral Ruin & Leader Survival:**
  - West City (**Twin**, `-88m`) and East City (**Lily**, `+88m`) construct glowing 3D civilian apartment districts during peace and ceasefire turns (`🏗 City`).
  - Ballistic impacts shatter nearby civilian blocks into charred rubble, and if a city's leader avatar is destroyed (`0% HP`), her entire metropolis collapses into dark ruins.
- **Proportional-Navigation Mid-Air ABM Missile Defense (`🛡 ABM`):**
  - High-speed cyan ABM interceptor batteries scramble to vaporize incoming warheads mid-air above the mountain range before impact.
- **Embodied Visual (`vision0.Wv`) & Proprioceptive (`proprio0.Wp`) AI Commanders:**
  - Live `96 × 96` first-person retinal pixel streams from Lily's East Ridge POV and 16-channel 3D VRM muscle-spindle feedback project straight into Layer 0 of the active transformer, with online REINFORCE `ΔW` weight updates after every turn and a `< 8 GB` RAM browser memory guard on startup.

## Run Locally or Build Pure-Browser WebGPU Bundle

```bash
cd src
npm install
npm run build
npm run build:web
npm test
node scripts/serve-voiced-zork.mjs 5180
```

## License

MIT.

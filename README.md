# Hair Trigger

![Hair Trigger — 2.8km Tropical Archipelago, 26km Dispersive Gravity-Wave Ocean, Ballistic Warhead Arc & Dual 3D Agent Eyes](files/images/01_hair_trigger_island_cities.png)

**Play Live in Your Browser or Meta Quest VR (Zero-Install WebGPU):** [**https://tjamescouch.github.io/hair-trigger/**](https://tjamescouch.github.io/hair-trigger/)

**Hair Trigger** is a real-time & turn-driven 3D combined-arms strategy, ballistic warfare, Red Hotline diplomacy, FPV Recon/Strike Drone, and resource-harvesting game played live in the browser by **embodied visual and proprioceptive WebGPU transformers** (powered by pure **Selection Calculus** `.sel` GPU shaders, 100% MIT procedural biome/skybox/grass synthesis, and the **BabyTalk / Lily** model lineage).

| West Fortress RTS, 7,200 3D Grass Tufts & C&C Harvesters | Red-Rock Badlands, Human Commander Mode & System Settings |
| :---: | :---: |
| ![West Fortress, 7,200 Wind-Swaying 3D Grass Tufts, Refinery, Harvesters & City Spires](files/images/02_hair_trigger_west_fortress_rts.png) | ![Red-Rock Badlands Biome, Human Commander Mode & System Settings](files/images/03_hair_trigger_coop_and_settings.png) |

## Repository Layout

- [`.github/`](.github/) — Continuous Integration (`CI`) and pure-browser WebGPU GitHub Pages deployment workflows.
- [`src/`](src/) — Pure Selection Calculus 2.8km terrain, ocean & 3D wind-ballistics shaders ([`src/sel/hair_trigger_ballistics.sel`](src/sel/hair_trigger_ballistics.sel)), `.sel -> WebGL2` AST compiler ([`src/scripts/compile_sel_to_webgl.py`](src/scripts/compile_sel_to_webgl.py)), zero-downtime Blue-Green hot-swap & live browser hot-reload server ([`src/scripts/blue-green-serve.mjs`](src/scripts/blue-green-serve.mjs)), WebGPU transformer & browser arena engine ([`src/web/`](src/web/)), and TypeScript/Python game servers.
- [`files/`](files/) — Full-screen 3D WebGL2/VRM viewport UI, 100% MIT procedural biome/skybox/grass generators, static WebGPU bundle, VRM avatar assets, Hugging Face soundtrack manifest, screenshots, and model configurations.
- [`test/`](test/) — Automated ballistic physics, pure-SEL seeded terrain/ocean, WebGPU BPE engine, Twin vs. Non-Twin Co-op modes, and strategic arena test suites.

## Core Mechanics

- **2.8 km Procedural Sub-Continent, 6 MIT Biomes, Procedural Skyboxes & 7,200 Wind-Swaying 3D Grass Tufts (`🎲 Biome`):**
  - Synthesizes **6 distinct procedural biomes** (`🌴 Emerald Rainforest`, `🏝️ Tropical Archipelago`, `🏜️ Red-Rock Badlands`, `🌋 Obsidian Caldera`, `❄️ Glacial Fjord`, and `🪐 Martian Canyon`) with zero external texture downloads (100% MIT procedural).
  - Generates seamless tileable **diffuse + bump micro-detail terrain texture maps**, equirectangular **volumetric FBM cloud / starfield / aurora skyboxes**, **7,200 GPU-instanced 3D grass & flora tufts** swaying dynamically in the live Selection Calculus wind field in a single WebGL draw call, **84 randomized architectural city spires** (hexagonal towers, octagonal domes, tapered ziggurats, high-rises), and **8 multi-geometry crystal mining basins**.
- **Dual First-Person 3D Agent Eyes & Dual Thought Soliloquies:**
  - Instead of an artificial 2D fog-of-war mask, both West and East commanders perceive the battlefield through live **side-by-side 62° 3D perspective eye cameras** (`⌖ WEST` and `⌖ EAST · LILY` in the draggable **Dual Eyes** HUD), seeing only what is physically in ground-level line of sight across the 1.16 km valley (`96 × 96` pixels projected into Layer 0 `vision0.Wv`).
  - Both AI commanders surface live inner **Thought Soliloquy** clouds (`#west-thought-cloud` and `#lily-thought-cloud`) as they plan economy, ground offensives, and Red Hotline diplomacy.
- **Combined-Arms Command & Conquer RTS, Per-Unit Slope Gradients & High-Stakes Leader Survival:**
  - **Analytical Terrain Slope Caps (`'[x]`, `'[z]`):** Symbolic Selection Calculus partial derivatives enforce realistic unit climb limits — Heavy Battle Tanks (`0.44` grade) contour around valley passes rather than climbing sheer peaks, Tracked Ore Harvesters (`0.60`) skirt cliffs, and Infantry Squads (`1.15`) scale mountain ridges.
  - **Tracked Ore Harvesters (`🚜+Harv`), Infantry (`🪖+Troop`) & Battle Tanks (`🛡️+Tank`):** Mine crystal basins at Refineries to fund War Factory armor and ballistic munitions while mid-air **ABM interceptors (`🛡 ABM`)** scramble against incoming warheads. **If either embodied commander dies (`0% HP`), they immediately lose the war.**
- **26 km Dispersive Gravity-Wave PDE Ocean, Wispy 3D Wind Field & Pilotable VR / Desktop FPV Strike Drones (`🚁 Drone` / `🥽 Drone VR`):**
  - **Dispersive Ocean PDE:** Radially graded 26 km ocean mesh evaluated per pixel from 7 golden-angle Stokes-steepened gravity-wave modes and analytical partial derivatives (`water_grad_x`, `water_grad_z`) compiled directly from `hair_trigger_ballistics.sel`.
  - **Quad-Rotor FPV Recon & Strike Drone Pilots:** Enter immersive stereo WebXR on Meta Quest / Horizon OS (`🥽 Drone VR`) or desktop `🚁 Drone` mode to fly a physical quad-rotor buffered by live 3D valley crosswinds and mountain ridge updrafts, designate laser recon rally targets (`G` / Left Trigger), and fire kinetic micro-strikes (`F` / Right Trigger).
  - **Hardware & WebGPU Memory Guard (`< 8 GB` Safety Check):** Automatically probes `navigator.deviceMemory`, JS heap headroom, and WebGPU `maxBufferSize` on boot so `< 8 GB` devices and standalone VR headsets run safely on the lightweight `1.87M` model while `8 GB+` hosts can stream the full `84.29M` Hugging Face checkpoint.
- **Twin Brain vs. Co-op & Non-Twin Modes (`WEST BRAIN` Selector):**
  - **👯 Twin Brain vs. Lily:** Shared-weight self-play across the Red Hotline and 3D battlefield.
  - **🤖 Non-Twin LLM vs. Lily:** Pits an independent non-twin transformer checkpoint (`85M` or independent WebGPU brain) against Lily with a live **Twin vs. Non-Twin Elo differential readout**.
  - **👤 Human Commander vs. Lily:** Command West Fortress directly (`🚀 Salvo`, `🚜 +Harv`, `🪖 +Troops`, `🛡️ +Tank`, `🕊️ Treaty`, or custom Red Hotline messages) against Lily.

## Run Locally with Zero-Downtime Blue-Green Hot-Swap & Live Hot-Reload

```bash
cd src
npm install
npm run build
npm run build:web
npm test

# Launch on http://localhost:5174 with automatic file-hash Blue-Green hot-swap & browser hot-reload:
node scripts/blue-green-serve.mjs 5174
```

## License

MIT.

# Hair Trigger gallery

Screenshots of the in-browser game (`files/web/index.html`) with the
[`hair-trigger-lily-85m`](https://huggingface.co/tjamescouch/hair-trigger-lily-85m) model playing both sides
(West, "Lily's twin", is the same weights as East, Lily). Every map is a new random seed and biome.

**What is and isn't model output.** Text after `THINKING:` and `SAYING:` is the model's raw generation, quoted here
exactly as it appeared on screen, including lines that were cut off or ungrammatical. Two bubble texts are **not** the model:
`"Standing by on West/East Ridge."` and `(no separate scratchpad emitted on last turn)` are fixed placeholder text the page
shows when that side has no current line. Scores (`+15 PTS! WIN`), HP, arcs and impacts are what the rules resolved
(`src/web/browser-arena.mjs`); nothing in the 3D view is a visual-only outcome.

These pictures show what the game looks like. They are not evidence of how well the model plays: no win rate has been
measured (see the [README](../README.md#status-what-is-and-isnt-true-today)).

## The game

| | |
|---|---|
| [![Sand map, East fires](files/01_sand_missile_strike.jpg)](files/01_sand_missile_strike.jpg) | [![Snow archipelago](files/02_snow_archipelago.jpg)](files/02_snow_archipelago.jpg) |
| **Sand map, a missile strike scores.** East thinks *"I have 3 missiles and they have 100 HP, so I fire."* and orders `[ACTION: fire]`; the rules resolve it and show +15 points. West's line: *"Energy is 70, so I build a wind turbine"*. | **Snow archipelago at the start of a match.** Both bases, their silos, cities and harvesters, before either side has spoken (both bubbles show the placeholder). |
| [![Mars biome](files/03_mars_biome.jpg)](files/03_mars_biome.jpg) | [![Red sky, East builds a laser](files/04_red_sky_laser_order.jpg)](files/04_red_sky_laser_order.jpg) |
| **Mars biome.** The same rules on another seed and biome, mid-match. | **East answers a strike with a laser.** East thinks *"I have 521 ore and 75 energy, so I build a laser."* and orders `[ACTION: build_laser]`, while a missile arc is in flight. West's order was cut off at `"[ACTION: build_drones] Build"`. |

## Cameras

| | |
|---|---|
| [![Warhead nose-cone view](files/05_warhead_nose_cone.jpg)](files/05_warhead_nose_cone.jpg) | [![West commander at the silo](files/06_west_commander.jpg)](files/06_west_commander.jpg) |
| **🚀 Warhead nose-cone view** over the snow map, during East's `[ACTION: fire]` (*"I have 3 missiles and they have 100 HP, so I fire."*). West's line here is garbled: *"Dig a second missile silo is 181 with"*. | **W: inspect West's commander and silo.** West: *"They have 2 missiles, so I launch decoys to so"* (cut off). |
| [![East commander at night](files/07_east_commander_night.jpg)](files/07_east_commander_night.jpg) | [![FPV drone at night](files/08_fpv_drone_night.jpg)](files/08_fpv_drone_night.jpg) |
| **E: inspect East's commander, at night.** East thinks *"I am out of missiles and have 572 ore, so I make more."* and orders `[ACTION: craft_ammo]` (+12 points). West: *"My main silo is down, so I rebuilt it."* | **🚁 FPV recon and strike drone**, flown from the keyboard (Mode 2 stick layout by default; Settings → Drone keys), at night. |

## Panels

| | |
|---|---|
| [![Settings](files/09_settings.jpg)](files/09_settings.jpg) | [![Vox Dei](files/10_vox_dei.jpg)](files/10_vox_dei.jpg) |
| **Settings.** Vision input is labelled *untrained* and set to its default scale of 0.10; model `Hair Trigger Lily 85M`; West commander "Twin Brain vs Lily (Same Weights)"; Sleep & Learn and in-context learning off (both opt-in and unmeasured). | **Vox Dei: talk to the models.** The panel says what it is: raw model replies with no edits and no fallback text, and models that were not trained to take chat roles. |
| [![Weights inspector](files/11_weights_inspector.jpg)](files/11_weights_inspector.jpg) | |
| **Weights inspector (`files/web/weights.html`).** It loads its own checkpoint, here the 1.97M Mini-Lily, not the 85M game model; shown is one attention matrix and the probe, filter and pruning tools. | |

## How these were taken

- Build: `main` at `739fd90` plus the `files/web` rebuild from #78 (`npm run build:web`), served as static files and
  opened as `files/web/index.html?model=ht` (the Hair Trigger Lily 85M model, downloaded from Hugging Face).
- Browser: headless Google Chrome 159 on an Apple M3 Ultra (WebGPU), 1600 × 757 viewport, driven over the DevTools
  protocol. Camera buttons were clicked as a viewer would; nothing in the game state was edited.
- Shots 01, 02, 03, 05 and 06 set the day/night cycle to midday with the page's own `htSetDayPhase(0.5)`, because the cycle
  otherwise leaves many shots dark; 04, 07 and 08 are as the cycle left them. Six maps were played; the shots above were
  picked by eye from about 50.
- Known rendering bug, left out of the gallery: on maps whose sea is very low, the ocean beyond the map edge turns into a
  white checkerboard of shore foam (the ocean shader assumes a fixed seabed at −34 m outside the map). It predates the
  coastline change in #74.

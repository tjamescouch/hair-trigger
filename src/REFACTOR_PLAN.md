# Plan: make Hair Trigger's big files readable (refactor brief, folded into the SEL port)

This plan only describes work; no code changes in this PR. Read `AGENTS.md` and `src/sel/SEL_PORT_PLAN.md` first.
The SEL port is going on in parallel, and this plan is arranged to fit into it rather than compete with it.

## Ground truth (checked 2026-12-28 at origin/main 185df03; re-check before relying on it)

| file | lines | what it is |
|---|---|---|
| `files/avatar/index.html` | 15,585 | Hand-written source of the browser app. CSS (lines 1-1067), import map (1068-1074), HTML (1075-1768), and ONE `<script type="module">` (1769-15583, about 13.8k lines, 199 top-level functions). |
| `files/web/index.html`, `files/web/weights.html` | — | **Generated** by `cd src && npm run build:web` (`src/scripts/build-web.mjs`) from `files/avatar/` and `src/web/`. |
| `src/web/browser-arena.mjs` | 4,631 | The single JS rulebook (the reference). Also holds the prompt formatter, the reference policy, the probe, the 35-game metadata helpers and `BrowserGameCoordinator` (2989-end, about 1,640 lines). |
| `files/avatar/sel_ballistics_webgl.js` (+ copy in `files/web/`) | — | **Generated** from `src/sel/hair_trigger_ballistics.sel` by `src/scripts/compile_sel_to_webgl.py`; `build-web.mjs` copies it into `files/web/`. |
| `src/python/textarena/sel_ballistics_compiled.py`, `hair_trigger_sel_program.py` | — | **Generated** by the same script. Under the owner's no-Python-edits rule these change only through the compiler. |

The SEL port (`SEL_PORT_PLAN.md`) has ported the economy tick, the basic orders, single missiles and `harden_silo`
to `src/sel/hair_trigger_rules.sel`. `src/training/sel_rules_diff.mjs` checks them against the JS.

## Principles

1. **Move code, don't rewrite it.** Each step relocates whole functions and leaves their bodies unchanged, so a
   reviewer can verify the step with `git diff --color-moved`. Behaviour changes go in separate PRs.
2. **One concern per module, at most about 800 lines.** Names match what the code does today.
3. **The rulebook stays a single reference.** Splitting `browser-arena.mjs` into files under `src/web/rules/` is
   allowed, but there must still be exactly one implementation of each rule. `browser-arena.mjs` stays as a
   re-export barrel, so every import (`aim-worker.mjs`, training scripts, tests, `sel_rules_diff.mjs`) keeps working
   unchanged.
4. **Fold into the SEL port.** Each rules module is labelled with its port status:
   * **port**: becomes SEL and the JS module becomes a thin reference, still diff-tested;
   * **reference**: stays JS for now (not yet ported);
   * **glue**: stays JS for good (text parsing, prompt, UI).

   The other agent's next ports should land in modules that already exist, not in the 4.6k-line file.
5. **Small steps that minimise conflicts.** One module per PR. Pull just before you start and just before you push.
   Do not refactor a region the SEL agent has an open PR on. Check `gh pr list` first.

## `src/web/browser-arena.mjs` → `src/web/rules/*` (barrel stays)

| new module | functions / constants (current lines) | port status |
|---|---|---|
| `rules/ballistics.mjs` | `integratePureSel3dArc` (15), `simulateAbmInterceptShrapnelFallout` (63), `solvePureSelArgminAim` (139), accuracy helpers (`HT_ACCURACY`, `hairTriggerShotDeviation`, once merged) | port (`hair_trigger_aim.sel` already mirrors aim, arc and fallout) |
| `rules/constants.mjs` | `HT_MAX_ROUNDS`, `HT_REPLY_TOKENS`, `HT_POWER`, `HT_FACTION`, `HT_TREE_FIELD`, `HT_DAMAGE`, `HT_SILO`, `HT_SALVO*`, `HT_FIRST_MOVER` | source of the SEL header constants (`sel_rules_diff.mjs header()`) |
| `rules/map.mjs` | `HT_PLACE`, `HT_SEA`, `hairTriggerSeaLevel`, `hairTriggerTideOffset`, `_htMulberry32`, `HT_BASE_SPAWN`, `_htPickBase`, `_htTerrainY`, `_htTP`, `_htSlopeAt`, `_htIsCoastal`, `HT_SKYLINE`, `hairTriggerGenerateSkyline` | reference (map generation is not in SEL; terrain itself is generated from SEL) |
| `rules/placement.mjs` | `_htStructurePoints`, `hairTriggerPlacementCheck`, `hairTriggerAutoSite`, `_htResolveBuildSite` | reference (stage "building + placement" in `SEL_PORT_PLAN.md`) |
| `rules/power.mjs` | `_htPowerSites`, `_htGetSite`, `_htSideKey`, `_htSetReactorRuin`, `_htReactorSlots`, `hairTriggerReactorStats`, `hairTriggerTurbineWindSpeed`, turbine slot helpers, `hairTriggerWindOutput`, `hairTriggerEnergyForecast`, `_htAdvancePower`, reactor impact helpers (`_htReactorTargetIndex`, `_htResolveReactorImpact`, `_htResolveReactorOnly`) | port (economy part done) |
| `rules/silos.mjs` | `_htNewSilo` … `_htResolveSiloImpact` (874-960), `hairTriggerSalvoPlan` | port (single missiles done; salvos next) |
| `rules/factions.mjs` | `_htFactionOf`, `_htF`, `_htFE`, `hairTriggerOrderNames`, lasers/decoys (`_htLaserOrDecoy`, `_htSetLaserArc`, `_htAdvanceLasers`), `_htHurt` | port (faction specials are a later stage) |
| `rules/orders-parse.mjs` | `HAIR_TRIGGER_ACTIONS`, `_htExtractCoords`, `HT_COORD_KINDS`, `HT_NEGATION_RE`, `_htClauseNegatedBefore`, `parseHairTriggerOrder` | glue (text → order code; SEL receives codes) |
| `rules/world.mjs` | `createHairTriggerWorld`, `advanceHairTriggerRoundEconomy`, `hairTriggerAimArgs`, `setHairTriggerAimSolver` | port (economy tick done) |
| `rules/execute.mjs` | `executeHairTriggerSideAction(+MaybeAsync)` (1690-2529, about 840 lines) | port. Split further by order family (missiles / build / ground / diplomacy) into `execute/*.mjs` as the SEL stages land. |
| `rules/prompt.mjs` | `shuffleHairTriggerBoardView`, `formatHairTriggerPrompt` | glue (the 400-token prompt test applies) |
| `rules/policy.mjs` | `selectStateAwareHairTriggerAction`, `runHairTriggerPolicyProbe` | reference (labels/baseline; could go to SEL later for GPU self-play) |
| `games/body-and-scoring.mjs` | `BODY_ACTIONS`, `inferBodyGestureFromUtterance`, `CONCISE_WORD_BUDGETS`, `unwrapCoopMode`, `computeExtraWordPenalty`, `computeConsolationBonus`, `skillElo*` | glue (not Hair Trigger rules) |
| `games/coordinator.mjs` | `class BrowserGameCoordinator` (2989-end) | glue. Split by game family afterwards if it grows. |

## `files/avatar/index.html` → `files/avatar/app/*.mjs` (+ CSS file)

The page keeps the import map and HTML. The module script becomes `<script type="module" src="app/main.mjs">`.
CSS moves to `files/avatar/app/style.css`. The mapping below uses current line numbers on main.

| new module | functions (current line) |
|---|---|
| `app/renderer.mjs` | `isHairTriggerMode` 1806, `applySplitRatio` 1826, `avatarViewportWidth`, `syncRendererViewport`, `createResilientWebGLRenderer` 1867, `buildStudioEnvironment` 2010, perf governor `applyHairTriggerPerfProfile` 3056, `recordHairTriggerFrameGap`, `stepHairTriggerPhysicsGovernor` |
| `app/avatar-vrm.mjs` | `getMicroDetailNormalMap` 2041 … `mountLoadedMainVrm` 2946, `loadGltfPromise` 8139, `ensureMainVrmLoaded`, gestures/gaze/blink 8237-8431 |
| `app/daynight.mjs` | `htDn*` 3396-3640, `htSetDayPhase` |
| `app/ocean-tides.mjs` | `htTideOffset` 3366, `htWaterOffsetTotal`, `htApplyWaterLevel`, `getActiveBiomeSeaLevel` 4542, the ocean mesh/PDE setup inside `ensureHeightMap3DRoomMounted` (extract as `mountOcean()`) |
| `app/terrain.mjs` | noise helpers `htHash2D` 3640 … `htTileFbm2D`, `synthesizeProceduralTerrainMaps` 3690, `evalHairTriggerMeters` 4550, `evalHairTriggerGradient`, `rebuildSeededHairTriggerTerrain` 4933, `deformHairTriggerMeshWithCraters` 6394, `htGrimStrataColor`, `uploadCurrentHeightsToSelWebGL` |
| `app/sky-horizon.mjs` | `synthesizeProceduralSkyboxTexture` 3760, `buildHorizonMountainAndMistGroup` 4654, `applyActiveBiomeAtmosphere` 4860 |
| `app/vegetation.mjs` | `createProceduralGrassInstancedMesh` 3836, `populateBiomeProceduralGrass`, `htGetBiomeTreePalette`, `populateBiomeScenicTrees`, `createHarvestableTreeMesh` |
| `app/skyline.mjs` | `syncHairTriggerSkyline` 4208 (+ the decorative `makeCitySlots` block in `ensureHeightMap3DRoomMounted`) |
| `app/units-spawn.mjs` | `htPickUnitSpawn` 4238, `createCnCCombatUnit` 4265, war factory / refinery / harvester meshes 4161-4418, `stepUnitWithTerrainGradient` 4565 |
| `app/structures.mjs` | water pump 4117, turbines/reactors 6417-6602, silos 6976-7023, flags 6956 |
| `app/combat-fx.mjs` | salvo pool/animation 6653-6885, `htApplyImpactCollateral`, factions/lasers 7094-7213, the arc and aim-ray drawing inside `applyHairTriggerBoard` (extract as `drawShot(board)`) |
| `app/board-sync.mjs` | `applyHairTriggerBoard` 7309 (made thin, calling the modules above), `syncHairTriggerEconomyHud` 4065, `refreshHeightMapWorldHUD` 7806 |
| `app/lily-vision.mjs` | `blitRetinaBufferToCanvas` 7575, `captureLilyFirstPersonRetina` 7606, eye viewfinder 9273-9340 |
| `app/voice-audio.mjs` | voice volume / TTS / Kokoro / WebSpeech 5144-5147, 8539-9197 |
| `app/ui-panels.mjs` | context inspector, diagnostics, settings, sleep/train UI 9685-10498, tabs 10929-10983 |
| `app/game-picker-cycle.mjs` | cycle mode + game picker 11184-11579 |
| `app/game-renderers.mjs` | `renderCorpusState` 12429 … `renderGameState` 13025, chess/RL/mech-interp panels 11686-12286, log helpers |
| `app/xr-drone.mjs` | `applyXrVantagePreset` 13669 … `toggleMetaQuestVR` 14034 |
| `app/main.mjs` | top-level state, `ensureHeightMap3DRoomMounted` 5322 (reduced to calls), `frame` 14098 render loop, event wiring |

**Shared state.** The script currently relies on module-level `let`s (`hmRoomGroup`, `htTerrainParams`,
`hmOceanUniforms`, …) and a lot of `window._ht*`. Step 1 gathers them in `app/state.mjs`, which exports one mutable
`S` object, and switches every reference to `S.x`. That is mechanical and big, but it is a single move. Keep the
`window._ht*` names the tests read until the tests are updated.

## Build and load order

* **Development** (`files/avatar/`): native ES modules through the existing import map. `app/main.mjs` imports the
  modules in dependency order: state → renderer → terrain/ocean/sky → structures/units → combat → board-sync → UI →
  main loop. There are no circular imports: modules call each other through `S` or through explicit parameters.
* **Published build** (`files/web/`): `build-web.mjs` must keep producing a page that works under `file://`. Add an
  esbuild bundle step (`app/main.mjs` → `files/web/app.bundle.js`) **or** inline the modules in import order. Either
  way, add a test that the built page contains no unresolved `./app/` import.
* **Tests** currently grep `files/avatar/index.html` for strings (e.g. `vr-drone-and-ocean.test.ts`). In the same
  PR that moves a string, change the test to read the module that now holds it. Better still, have tests import and
  call the functions.

## Generated files: mark them and stop duplicates

* Every generated file starts with `// GENERATED by <script> from <source>. Do not edit; edit <source> and run <cmd>.`
  `sel_ballistics_webgl.js` already has such a line; add one to `files/web/index.html` and `weights.html` in
  `build-web.mjs`.
* Add `.gitattributes` entries `files/web/** linguist-generated=true` (and the generated `.py`/`.js`) so diffs and
  reviews collapse them.
* Add a CI-style test: re-run `build:web` into a temp dir and fail if `files/web/` differs from the result (catches
  hand edits). The SEL compiler outputs get the same check where the toolchain is available, and are skipped with a
  message otherwise (never passed silently).
* **Duplicates:**
  * `files/web/sel_ballistics_webgl.js` and `progressive_heightmap.js` are copies made by the build. Keep them
    generated, or have `files/web` load them from `../avatar/` if hosting allows.
  * `src/web/default-bpe.json` is copied to `files/web/` in the same way.
  * The 0.6 tide amplitude is declared twice (`HT_SEA.tideAmplitude` in the rules, `HT_TIDE_AMPLITUDE` in the
    view). The view should import it from `rules/map.mjs` once the view uses modules.
  * The −8.5 m datum appears in the SEL `water`, the view's shaders and `HT_SEA.baseLevel`. Document it as one
    constant and generate the GLSL value from it.

## Sequence (each step is one small PR; pull before you start and before you push)

1. Generated-file headers, `.gitattributes` and the build-drift test (no source moves).
2. `browser-arena.mjs`: extract `rules/constants.mjs` and `rules/ballistics.mjs`, keeping the barrel re-exports.
   Coordinate with the SEL agent, since these are the modules the port reads.
3. Extract `rules/map.mjs`, `rules/placement.mjs`, then `power`, `silos`, `factions`, one per PR.
4. Extract `orders-parse`, `prompt` and `policy` (the glue), then `games/*` and the coordinator.
5. Split `rules/execute.mjs` by order family, timed with the SEL stages (the SEL agent's stage PR adds the SEL
   side; the refactor PR before it only moves JS).
6. `index.html`: CSS out; `app/state.mjs`; then one module per PR in the table order (terrain/ocean/sky first,
   UI last). Add the build bundling in the first of these PRs.
7. Make `applyHairTriggerBoard` and `ensureHeightMap3DRoomMounted` thin. Delete the dead code found along the way;
   this is a separate PR from the moves.

## Verification for every step

* `cd src && npm test`: full suite, including the prompt-budget test and `sel-rules-diff.test.ts` (0 differences
  to float64 rounding, PR #54).
* `git diff --color-moved=dimmed-zebra` shows only moved blocks plus import and export lines.
* `npm run build:web`, then open `files/web/index.html` over `file://` and over HTTP. Visual check: terrain, ocean
  and tides, skyline, a missile shot with aim and fired rays, the day/night cycle, the VRM avatar, the settings
  popup and the game picker. Record anything that differs.
* Time the page load and the frame time before and after (AGENTS.md: about 100 ms hitches are fine, multi-second
  freezes are not).
* No rule changes, so no retrain is needed. If a step does change behaviour, it is not a refactor step and must be
  split out.

## Risks

* **Merge conflicts with the SEL port**, which touches `browser-arena.mjs` regions. Mitigate by moving one module
  per PR, pulling often, and agreeing an order with the SEL agent (constants and ballistics first, since the port
  reads them).
* **Hidden coupling** through module-level `let`s and `window._ht*` in the view: mitigated by `app/state.mjs`
  first.
* **`file://` loading** breaks with native modules (CORS): mitigated by bundling in `build:web` from the first view
  step.
* **Tests that grep HTML strings** break when code moves: update them in the same PR.

# Hair Trigger

![Hair Trigger: two island bases, 3D wind streamlines, simulated shallow-water ocean and a ballistic missile arc](files/images/01_hair_trigger_island_cities.png)

**Play in the browser (WebGPU & Meta Quest WebXR, zero Python or PyTorch): [tjamescouch.github.io/hair-trigger](https://tjamescouch.github.io/hair-trigger/)**

Hair Trigger is a two-island ballistic missile and resource strategy game commanded by small vision-language models running 100% client-side in WebGPU. Terrain, 3D wind fields, shallow-water ocean currents, and crosswind `argmin` missile aiming are written in [Selection Calculus](src/sel/hair_trigger_ballistics.sel) (`.sel`) and compiled to WebGPU WGSL, WebGL2, and JavaScript.

| Fortress close-up (NURBS terrain, grass & coastline) | SmolVLM `hf2sel` WebGPU & opt-in physics settings |
| :---: | :---: |
| ![Fortress base with turbines, city skyline, craters and coastline waves](files/images/02_hair_trigger_west_fortress_rts.png) | ![Settings panel showing SmolVLM-256M-Instruct via hf2sel and full physics toggles](files/images/03_hair_trigger_coop_and_settings.png) |

## Highlights

- **Zero-PyTorch Browser VLM (`hf2sel`):** Defaults to Apache-2.0 [`HuggingFaceTB/SmolVLM-256M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), streaming `safetensors` directly into fused WebGPU (`12`-layer SigLIP vision tower + `4×4` pixel-shuffle connector + `30`-layer RoPE/GQA/SwiGLU decoder) with a universal gameplay system prompt. Switch to the raw-board SFT fine-tune [`hair-trigger-lily-85m`](https://huggingface.co/tjamescouch/hair-trigger-lily-85m) (`?model=ht`) or any supported Hugging Face `owner/repo` live in **Settings**.
- **Compiled `.sel` Physics:** Wind-sheared 3D ballistic trajectories, mid-air ABM shrapnel advection, `512²` shallow-water simulated ocean currents, bicubic `C²` NURBS terrain, and destructible nuclear reactors, wind turbines, silos, desalination pumps, and civilian cities.
- **Embodied Play & Hand-Tracked VR:** Command West, East, or hot-seat on foot (`1.6 m` eye height, swimming in ocean currents, decapitation risk) and fly FPV recon drones—including controller-free **Meta Quest WebXR hand-tracking pinch & flight gestures**.
- **No Fakes:** Thought and speech bubbles display raw model tokens with zero canned fallbacks or hand-patched logit masks, and the 3D world renders only rule-resolved outcomes.

## Quick Start

```bash
cd src
npm install
npm run build && npm run build:web
npm test

# Serve locally on http://localhost:5174:
node scripts/blue-green-serve.mjs 5174
```

## Simulation network (sim-net)

The engine module [`src/engine/sim-net/`](src/engine/sim-net/) shares missile-aim solves and fluid steps across machines on the home LAN. It is a peer mesh: no coordinator, no ocompute job queue, no secrets. Each machine runs one peer. The game keeps working with zero setup when no peer is running.

**Start a peer** (same command on macOS and Windows, Node 21+):

```bash
node src/engine/sim-net/peer.mjs
```

From `src/`: `npm run sim-peer`. Optional flags: `--port 41772`, `--no-discovery`.

**Game client.** Serve the game over HTTP (localhost). The browser tries `ws://127.0.0.1:41772`, then `?simnet=ws://host:port`, then the URL in Settings. HTTPS pages (GitHub Pages) cannot open `ws://` LAN sockets. When a peer answers, missile aim solves go to the mesh and fall back to the local aim worker if the peer drops. Settings → **Offload fluid steps to sim-net** sends the CPU SEL `step2` ocean to the mesh and uploads the result. That CPU step is closed-wall MUSCL without the GPU sponge, tide, and wind-stress forcing, so the look can differ from the default GPU ocean. Live 3D clouds stay on the GPU; the mesh can step the matching CPU cloud kernel.

Eval and self-play still call the sync local solver. They do not open a session.

**Equivalence** (`test/sim-net.test.ts`, this commit): remote aim matched local `solvePureSelArgminAim` bitwise on 4 boards; 1-node and 3-node SWE `step2` matched local bitwise on 32² for 6 steps; 1-node and 3-node CPU cloud steps matched local bitwise; a dropped peer fell back without changing the aim; zero peers stayed local.

**Measured step times** (`node src/scripts/sim-net-bench.mjs`, 2026-12-31, Linux x64, 4 CPUs, 3 peer processes on the same machine over loopback, median after one warmup). These are **not** measurements of the Mac Studio / MacBook / Alienware LAN.

| Kernel | Local | 1-node | 3-node |
| :--- | ---: | ---: | ---: |
| Aim, 1 shot | 45.6 ms | 45.6 ms (1.00x) | 65.9 ms (0.69x) |
| Aim, salvo of 8 | 581 ms | 354 ms (1.64x) | 179 ms (3.24x) |
| SWE `step2` 64² | 20.1 ms | 21.5 ms (0.94x) | 21.8 ms (0.92x) |
| SWE `step2` 256² | 259 ms | 681 ms (0.38x) | 288 ms (0.90x) |
| Cloud CPU 128² | 60.9 ms | 64.4 ms (0.95x) | 72.5 ms (0.84x) |

On this machine, networking did **not** beat local for a single aim shot, for SWE `step2`, or for the CPU cloud step. The salvo of 8 did beat local once the shots were spread across peer processes (the local salvo median was slower than 8× one shot on this run; treat the 3.24x as one measurement, not a LAN claim). One-node 256² SWE is slower because the full grid is copied to the peer and back. The default GPU ocean in the browser is a different path (about 0.25 ms per substep on an M3 Ultra in earlier GPU checks) and is not what this table times.

## Native iOS app (iPhone 16 Pro Max)

The iOS shell is a small SwiftUI + WKWebView app in [`ios/`](ios/). It bundles the built web game, not the model. On first launch it downloads the Hair Trigger Lily 85M checkpoint (338,357,786 bytes) into app storage, with progress and resume. Turns stay blocked until that checkpoint is loaded. If the download or unpack fails, the app shows the error and does not play scripted or bootstrap orders.

WebGPU in WKWebView needs **iOS 26 or later**. iPhone 16 Pro Max is the baseline device (8 GB RAM). The native shell reports that RAM figure so the page does not treat the phone as a low-memory browser and skip the download.

### Build an unsigned simulator app (Mac)

```bash
cd src && npm install && npm run build:web && cd ..
chmod +x ios/scripts/copy-web.sh
xcodebuild \
  -project ios/HairTrigger.xcodeproj \
  -scheme HairTrigger \
  -configuration Debug \
  -sdk iphonesimulator \
  -destination "generic/platform=iOS Simulator" \
  CODE_SIGNING_ALLOWED=NO \
  build
```

GitHub Actions runs the same unsigned simulator build on `macos-26` with Xcode 26.

### Sign and install on the iPhone

You need a Mac with Xcode, an Apple ID, and the phone connected (or on the same network with Developer Mode on).

1. Build the web game: `cd src && npm install && npm run build:web`
2. Open `ios/HairTrigger.xcodeproj` in Xcode.
3. Select the **HairTrigger** target → **Signing & Capabilities**.
4. Check **Automatically manage signing** and pick your Team. A free Apple ID works for a personal device; a paid Apple Developer Program membership is required for TestFlight or the App Store.
5. Change `PRODUCT_BUNDLE_IDENTIFIER` if `com.tjamescouch.hairtrigger` is already taken on your team.
6. Plug in the iPhone 16 Pro Max, unlock it, and trust the computer. On the phone: **Settings → Privacy & Security → Developer Mode**.
7. Choose the phone as the run destination and press Run.
8. On first launch the app downloads the checkpoint from Hugging Face. Keep the phone on Wi-Fi. If the download is interrupted, the next launch resumes from the partial file.

The simulator can install the unsigned CI build, but the iPhone itself will not run an unsigned app. This repo does not contain signing certificates or provisioning profiles.

## Native Android app

The Android shell is a small Kotlin + WebView app in [`android/`](android/). It bundles the built web game, not the model. On first launch it downloads the Hair Trigger Lily 85M checkpoint (338,357,786 bytes) into app storage, with progress and resume. Turns stay blocked until that checkpoint is loaded. If the download or unpack fails, the app shows the error and does not play scripted or bootstrap orders.

WebGPU in Android WebView needs **Android System WebView 121 or later**, Android 12 or later, and a Qualcomm or ARM GPU. The shell reports the phone's RAM so an 8 GB device is not treated as a low-memory browser and skipped.

### Build a debug APK

```bash
cd src && npm install && npm run build:web && cd ..
cd android
./gradlew assembleDebug
```

The APK is `android/app/build/outputs/apk/debug/app-debug.apk`. GitHub Actions builds the same debug APK on Ubuntu and uploads it as the `hair-trigger-debug-apk` artifact. The debug build is signed with the Android debug key so a phone can install it. It is not a Play Store release.

### Sideload the debug APK

1. On the phone, open **Settings → Apps → Special app access → Install unknown apps** and allow the browser or Files app you will use. On older Android the switch is **Install unknown apps** or **Unknown sources**.
2. Update **Android System WebView** and Chrome from the Play Store. Confirm the WebView version is 121 or later under **Settings → Apps → Android System WebView**.
3. Download the CI artifact `hair-trigger-debug-apk`, or copy `app-debug.apk` to the phone.
4. Open the APK and install it. Or, with USB debugging on: `adb install -r app-debug.apk`.
5. Open Hair Trigger. On first launch the app downloads the checkpoint from Hugging Face. Keep the phone on Wi-Fi. If the download is interrupted, the next launch resumes from the partial file.

If WebView is older than 121, the app shows that version and the page cannot run the model. It does not invent orders.

## Documentation & Examples



| Guide | Contents |
| :--- | :--- |
| [`examples/`](examples/README.md) | Gameplay gallery with verbatim model outputs and camera presets |
| [`docs/rules-and-engine.md`](docs/rules-and-engine.md) | Full rulebook (power, silos/salvos, tech trees, cities, tank losses), win-rate benchmarks, and known limits |
| [`docs/hf2sel-models.md`](docs/hf2sel-models.md) | Loading custom Hugging Face `safetensors` models on-the-fly in WebGPU or offline via `hf2sel` |
| [`docs/gym-pixel-env.md`](docs/gym-pixel-env.md) | Pure-pixel `gymnasium.Env` WebSocket bridge (`src/python/hair_trigger_gym.py`, zero text scaffolding) |
| [`src/sel/SEL_PORT_PLAN.md`](src/sel/SEL_PORT_PLAN.md) | Differential port of the JS rulebook into `.sel` for batched GPU self-play |
| [`src/training/README.md`](src/training/README.md) | Rollout generation and `sel2metal` training pipeline |
| [`src/engine/sim-net/`](src/engine/sim-net/) | Decentralized LAN mesh for aim and fluid kernels (engine layer) |
| [`owl/product.md`](owl/product.md) | Product specification, component contracts, and behavior specs (part of [omnicompile](https://github.com/tjamescouch/omnicompile)) |
| [`AGENTS.md`](AGENTS.md) | Scientific honesty rules and verified engineering notes |

## License

MIT.

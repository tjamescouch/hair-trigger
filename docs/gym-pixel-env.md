# Pure-Pixel Embodied `gymnasium.Env` (`hair_trigger_gym.py`)

External vision / VLA / RL researchers can plug any PyTorch, JAX, MLX, or `.sel` policy straight into Hair Trigger with **zero text prompts, zero `[ACTION: ...]` string scaffolding, and zero coordinate leaks**.

The authoritative JS rulebook (`src/web/browser-arena.mjs`) and 3D WebGL2/WebGPU renderer (`files/web/index.html`) run unchanged as the simulation server over a binary localhost WebSocket (`?gym_ws=ws://127.0.0.1:PORT`).

## Quickstart

```python
import numpy as np
from hair_trigger_gym import HairTriggerPixelEnv

# Spawns headless Chrome against files/web/ with pure 128x128x3 first-person RGB observations
env = HairTriggerPixelEnv(obs_size=(128, 128), side="west", opponent="reference", headless=True)
obs, info = env.reset()
print(obs.shape, obs.dtype)  # (128, 128, 3) uint8 — pure 3D WebGL pixels, zero HUD text

for t in range(32):
    # 9-D embodied motor vector:
    # [move_fwd, move_strafe, look_dyaw, look_dpitch, view_sel, aim_daz, aim_del, aim_dpower, action_slot]
    action = np.array([0.5, 0.0, 0.1, 0.0, 0.0, -0.05, 0.05, 0.1, 1 if t == 15 else 0], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
```

## Observation & Action Contract

- **Observation (`uint8 [H, W, 3]`):** Direct RGB pixels captured from `renderer.domElement` at the commander's `1.6 m` eye height (or live FPV recon drone camera), including the physical straight-line barrel ray and spread cone (`_htManualAim`) so policies aim visually against wind streamlines. All HTML DOM overlays are excluded by construction, and `info` contains only `{"round": int}`.
- **Action (`float32[9]`):**
  - `0..1`: `move_fwd`, `move_strafe` in `[-1, 1]` (on-foot walking/ocean-current swimming or FPV drone flight).
  - `2..3`: `look_dyaw` (`±25°`), `look_dpitch` (`±18°`) in `[-1, 1]`.
  - `4`: `view_select` (`< -0.33` → `1.6 m` walk view, `> +0.33` → FPV recon drone view if alive).
  - `5..7`: `aim_daz` (`±18°`), `aim_del` (`±10°`), `aim_dpower` (`±18 m/s`) — slews the visible 3D launcher barrel ray.
  - `8`: `action_slot` (`0` = hold/aim/move, `1` = `fire` at current visual `angle/azimuth/power`, `2` = `salvo` at current visual `angle/azimuth/power`, `3..16` = discrete build/defense/recon buttons matching the human UI).
- **Opponents:** `opponent="reference"` steps the opposing side instantaneously via `selectStateAwareHairTriggerAction` (`?model=tiny`, zero HF download); `opponent="model"` runs against the live in-browser `SmolVLM-256M-Instruct` WebGPU commander.

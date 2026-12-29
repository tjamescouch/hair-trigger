#!/usr/bin/env bash
# One-command Google Colab convenience runner for Hair Trigger Zigzag training
# (85M -> 382M -> 1.61B -> 382M -> 85M) through the pure-SEL + sel2metal CUDA toolchain.
#
# In a Colab GPU notebook cell (A100 or H100 recommended for the 1.61B rung), paste:
#
#   # Optional: mount Google Drive first so checkpoints survive Colab disconnects & resume automatically!
#   # from google.colab import drive; drive.mount('/content/drive')
#
#   !git clone https://github.com/tjamescouch/hair-trigger.git /content/hair-trigger
#   !bash /content/hair-trigger/src/training/colab_zigzag.sh
#
# Or pass any `zigzag.sh` flags right through (e.g. `--steps 1500 --from sft_382m_a` or `--dry-run`):
#   !bash /content/hair-trigger/src/training/colab_zigzag.sh --steps 1500
#
# What this script sets up automatically on a fresh Ubuntu Colab VM:
#   1. Verifies NVIDIA CUDA GPU (`nvidia-smi`), installs `libopenblas-dev liblapack-dev zlib1g-dev` and Node >= 20
#      (Colab's default Node can be old; `browser-arena.mjs` and `eval_winrate.mjs` use modern ESM + `structuredClone`).
#   2. Installs minimal Python deps (`numpy`, `scikit-learn`, `huggingface_hub`) without bloating Colab.
#   3. Clones & builds `tjamescouch/sel2metal` with `make CUDA=1 -j` (`build-cuda/sel2metal`).
#   4. Clones `tjamescouch/emergent-inference` (`EI_PURE_SEL`) for `Sel2MetalBpeRunner` + `emergent_game_bpe.sel`.
#   5. Downloads the starting 85M checkpoint (`tjamescouch/hair-trigger-lily-85m/hair_trigger_lily_85m.npz` by default,
#      or `$BASE_NPZ` if you point it at a Drive `.npz`).
#   6. Stores work/checkpoints in Google Drive (`/content/drive/MyDrive/hair_trigger_zigzag`) whenever `/content/drive`
#      is mounted so interrupted runs resume cleanly from `.done` stage markers, otherwise `/content/zigzag_run`.
#   7. Runs `zigzag.sh --backend cuda-f32 --vision-scale-max off`, prints the per-stage held-out agreement table,
#      and optionally runs a balanced `eval_winrate.mjs` check (`RUN_WINRATE_EVAL=1`, default 12 matches vs reference & random).
#
# Reminder (AGENTS.md): disconnect / terminate your Colab GPU runtime as soon as training finishes!
set -euo pipefail

HT_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT_DIR="${COLAB_ROOT:-/content}"
mkdir -p "$ROOT_DIR"

DRY_ONLY=0
for arg in "$@"; do
  [[ "$arg" == "--dry-run" ]] && DRY_ONLY=1
done

log() { echo "[colab-zigzag $(date +%H:%M:%S)] $*" >&2; }
die() { echo "[colab-zigzag] ERROR: $*" >&2; exit 1; }

# 1. Workspace & Drive auto-detection (resumable checkpoints)
if [[ -z "${WORK_DIR:-}" ]]; then
  if [[ -d "/content/drive/MyDrive" ]]; then
    WORK_DIR="/content/drive/MyDrive/hair_trigger_zigzag"
  else
    WORK_DIR="$ROOT_DIR/zigzag_run"
  fi
fi
mkdir -p "$WORK_DIR"
log "Hair Trigger repo : $HT_REPO"
log "Zigzag work dir   : $WORK_DIR (resumable .done markers live in $WORK_DIR/ckpt/)"

# 2. Check NVIDIA GPU (unless --dry-run on a CPU/Mac machine)
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
  log "Detected CUDA GPU : $GPU_INFO"
elif [[ $DRY_ONLY -eq 0 ]]; then
  die "nvidia-smi not found! In Colab: Runtime -> Change runtime type -> Hardware accelerator -> A100 / H100 / L4 GPU."
else
  log "No nvidia-smi detected (ok for --dry-run)"
fi

# 3. System packages (OpenBLAS + LAPACK + zlib for sel2metal CUDA portable build, plus Node >= 20 for JS rulebook)
if [[ $DRY_ONLY -eq 0 && "$(uname -s)" == "Linux" ]]; then
  NEED_APT=0
  dpkg -s libopenblas-dev liblapack-dev zlib1g-dev >/dev/null 2>&1 || NEED_APT=1
  if [[ $NEED_APT -eq 1 ]]; then
    log "Installing libopenblas-dev, liblapack-dev, zlib1g-dev..."
    sudo apt-get update -qq
    sudo apt-get install -y -qq build-essential libopenblas-dev liblapack-dev zlib1g-dev curl git ca-certificates
  fi

  NODE_MAJOR=0
  if command -v node >/dev/null 2>&1; then
    NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
  fi
  if (( NODE_MAJOR < 20 )); then
    log "Node.js is v${NODE_MAJOR} (< 20); installing Node.js 20 LTS..."
    curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
    sudo apt-get install -y -qq nodejs
  fi
  log "Node.js version   : $(node -v)"

  python3 -c "import numpy, sklearn, huggingface_hub" >/dev/null 2>&1 || {
    log "Installing minimal Python packages (numpy, scikit-learn, huggingface_hub)..."
    python3 -m pip install -q numpy scikit-learn huggingface_hub
  }
fi

# 4. Always pull & rebuild latest sel2metal (`origin/$S2M_BRANCH`) with CUDA=1 so recent compiler/runtime fixes apply!
S2M_DIR="${SEL2METAL_DIR:-$ROOT_DIR/sel2metal}"
S2M_REPO="${SEL2METAL_REPO:-https://github.com/tjamescouch/sel2metal.git}"
S2M_BRANCH="${SEL2METAL_BRANCH:-main}"
if [[ -z "${SEL2METAL:-}" ]]; then
  if [[ $DRY_ONLY -eq 1 ]]; then
    export SEL2METAL="$S2M_DIR/build-cuda/sel2metal"
  else
    if [[ ! -d "$S2M_DIR/.git" ]]; then
      log "Cloning latest sel2metal ($S2M_BRANCH) -> $S2M_DIR..."
      git clone --branch "$S2M_BRANCH" "$S2M_REPO" "$S2M_DIR"
    else
      log "Pulling latest sel2metal ($S2M_BRANCH) in $S2M_DIR..."
      git -C "$S2M_DIR" fetch origin "$S2M_BRANCH"
      git -C "$S2M_DIR" checkout "$S2M_BRANCH"
      git -C "$S2M_DIR" reset --hard "origin/$S2M_BRANCH"
    fi
    log "sel2metal HEAD    : $(git -C "$S2M_DIR" rev-parse --short HEAD) ($(git -C "$S2M_DIR" log -1 --format=%s))"
    log "Building sel2metal with CUDA=1..."
    make -C "$S2M_DIR" CUDA=1 -j"$(nproc 2>/dev/null || echo 4)" build-cuda/sel2metal
    export SEL2METAL="$S2M_DIR/build-cuda/sel2metal"
  fi
fi
log "SEL2METAL binary  : $SEL2METAL"

# 5. Clone / update latest emergent-inference (provides Sel2MetalBpeRunner + src/models/emergent_game_bpe.sel)
EI_DIR="${EI_PURE_SEL:-$ROOT_DIR/emergent-inference}"
EI_REPO="${EI_REPO_URL:-https://github.com/tjamescouch/emergent-inference.git}"
EI_BRANCH="${EI_BRANCH:-main}"
if [[ $DRY_ONLY -eq 0 ]]; then
  if [[ ! -d "$EI_DIR/.git" ]]; then
    log "Cloning emergent-inference ($EI_BRANCH) -> $EI_DIR..."
    git clone --branch "$EI_BRANCH" "$EI_REPO" "$EI_DIR"
  else
    git -C "$EI_DIR" fetch origin "$EI_BRANCH"
    git -C "$EI_DIR" reset --hard "origin/$EI_BRANCH"
  fi
fi
if [[ -d "$EI_DIR/src/emergent_inference" ]]; then
  export EI_PURE_SEL="$EI_DIR/src"
else
  export EI_PURE_SEL="$EI_DIR"
fi
log "EI_PURE_SEL path  : $EI_PURE_SEL"

# 6. Fetch base 85M checkpoint from Hugging Face if BASE_NPZ is not already supplied
HF_BASE_REPO="${HF_BASE_REPO:-tjamescouch/hair-trigger-lily-85m}"
HF_BASE_FILE="${HF_BASE_FILE:-hair_trigger_lily_85m.npz}"
BASE_NPZ="${BASE_NPZ:-$WORK_DIR/base_${HF_BASE_FILE}}"
if [[ $DRY_ONLY -eq 0 && ! -s "$BASE_NPZ" ]]; then
  log "Downloading starting 85M checkpoint ($HF_BASE_REPO :: $HF_BASE_FILE) -> $BASE_NPZ..."
  python3 - "$HF_BASE_REPO" "$HF_BASE_FILE" "$BASE_NPZ" <<'PY'
import shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, filename, dst = sys.argv[1], sys.argv[2], Path(sys.argv[3])
dst.parent.mkdir(parents=True, exist_ok=True)
cached = hf_hub_download(repo_id=repo_id, filename=filename)
shutil.copyfile(cached, dst)
print(f"[colab-zigzag] downloaded {dst} ({dst.stat().st_size / (1024*1024):.1f} MB)")
PY
fi
log "Base checkpoint   : $BASE_NPZ"

# 7. Run the 9-stage Zigzag pipeline (85M -> 382M -> 1.61B -> 382M -> 85M)
# Defaults to `--backend cuda-tc` (NVIDIA Tensor Core FP16 WMMA -> FP32 accumulate, FP32 master weights) and
# `--chunk-steps 500` + GPU batched eval (`eval_states_sel_gpu.py`) + `/dev/shm` RAM disk handoff!
log "Launching zigzag.sh..."
bash "$HT_REPO/src/training/zigzag.sh" \
  --work "$WORK_DIR" \
  --base "$BASE_NPZ" \
  --backend "${BACKEND:-cuda-tc}" \
  --chunk-steps "${CHUNK_STEPS:-500}" \
  --vision-scale-max off \
  "$@"

if [[ $DRY_ONLY -eq 1 ]]; then
  exit 0
fi

# 8. Summarize per-stage held-out board agreement (144 held-out boards per SFT stage)
log "Summarizing per-stage held-out board evaluation..."
python3 - "$WORK_DIR/logs" <<'PY'
import glob, json, os, sys

log_dir = sys.argv[1]
stages = ["sft_85m_a", "sft_382m_a", "sft_1610m", "sft_382m_b", "sft_85m_b"]
print("\n=== Zigzag Held-Out Board Summary ===")
print(f"{'Stage':<12} {'Boards':>6} {'Valid %':>9} {'Ref Agree %':>13} {'Shuf Change %':>15}")
print("-" * 60)
for st in stages:
    files = sorted(glob.glob(os.path.join(log_dir, f"{st}_ev_*.json")))
    rows = []
    for f in files:
        try:
            rows.extend(json.load(open(f)).get("rows", []))
        except Exception:
            pass
    if not rows:
        continue
    n = len(rows)
    valid = sum(1 for r in rows if r["kind"] != "invalid")
    agree = sum(1 for r in rows if r["kind"] == r["label"])
    shuf = sum(1 for r in rows if r["kind"] != r["shufKind"])
    print(f"{st:<12} {n:>6} {100*valid/n:>8.1f}% {100*agree/n:>12.1f}% {100*shuf/n:>14.1f}%")
print()
PY

# 9. Optional balanced CPU win-rate check (`RUN_WINRATE_EVAL=0` by default on Colab since Node eval runs on CPU;
# set `RUN_WINRATE_EVAL=1` to run `WINRATE_MATCHES` full matches).
FINAL_NPZ="$WORK_DIR/ckpt/ckpt_85m_final.npz"
if [[ "${RUN_WINRATE_EVAL:-0}" == "1" && -s "$FINAL_NPZ" ]]; then
  WIN_N="${WINRATE_MATCHES:-12}"
  log "Running balanced full-context win-rate eval ($WIN_N matches vs reference & random) on $FINAL_NPZ..."
  FULLCTX=1 node --max-old-space-size=6144 --expose-gc "$HT_REPO/src/training/eval_winrate.mjs" \
    play model-ref "$WIN_N" "$WORK_DIR/logs/winrate_model_ref.jsonl" "$FINAL_NPZ"
  FULLCTX=1 node --max-old-space-size=6144 --expose-gc "$HT_REPO/src/training/eval_winrate.mjs" \
    play model-random "$WIN_N" "$WORK_DIR/logs/winrate_model_random.jsonl" "$FINAL_NPZ"
  node "$HT_REPO/src/training/eval_winrate.mjs" \
    summary "$WORK_DIR/logs/winrate_model_ref.jsonl" "$WORK_DIR/logs/winrate_model_random.jsonl" --md \
    | tee "$WORK_DIR/logs/winrate_summary.md"
fi

log "All done! Final 85M checkpoint : $FINAL_NPZ"
log "Final 382M checkpoint          : $WORK_DIR/ckpt/ckpt_382m_b.npz"
log "Peak 1.61B checkpoint          : $WORK_DIR/ckpt/ckpt_1610m.npz"
log "REMINDER: Disconnect & delete your Colab GPU runtime now (Runtime -> Disconnect and delete runtime) so credits stop ticking!"

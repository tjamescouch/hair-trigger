#!/usr/bin/env bash
# Zigzag training runner: 85M -> 382M -> 1.61B -> 382M -> 85M, fine-tuning on Hair Trigger SFT data at every size.
#
# What this script does itself: data regeneration (gen_ht_sft.mjs + tok_ht_sft.mjs), per-stage SFT through the SEL
# toolchain (train_ht_sft_sel.py -> emergent_game_bpe.sel -> sel2metal), per-stage held-out eval (eval_states.mjs),
# resume/skip of completed stages, dry-run, logs, Metal/CUDA backend choice, optional GPU acquisition.
# What it does NOT contain: the HyperClone up/down weight surgery. No HyperClone script exists in this repo (searched
# 2026-12-28); point HYPERCLONE_CMD at yours. Without it the clone stages FAIL LOUDLY (nothing is faked).
#
# Usage: src/training/zigzag.sh [options]
#   --work DIR               output dir (default ./zigzag_run); checkpoints, data, logs, .done markers live here
#   --base NPZ               starting 85M checkpoint (required unless --dry-run)
#   --backend B              metal-f32 | cuda-f32 (default metal-f32; cuda-f32 when a GPU was acquired)
#   --steps N                SFT steps per stage (default 1500)
#   --lr X                   learning rate (default 3e-5)
#   --matches N              matches per data shard (default 40; 16 shards)
#   --skip-data              reuse WORK/data/ht_sft_tok.jsonl (default: regenerate - rules changed since #50/#53)
#   --eval-states N          held-out boards per stage (default 144 = 12 shards x 12; 0 = no eval)
#   --only STAGE             run one stage by name (see list below)
#   --from STAGE             start at this stage (earlier stages must be done or will be skipped if marked)
#   --acquire-gpu            request a cloud GPU, trying H100, A100, L4, T4 in order (needs ZZ_GPU_REQUEST_CMD)
#   --text-attenuation M     off | dropout | field-dropout | gate (modality attenuation plan; only "off" works today)
#   --attn-schedule S        e.g. "0.5,0.8,1.0" (rung probabilities per stage) or "start:end"
#   --dry-run                print every step (incl. GPU acquisition sequence) without running anything
#   --force                  re-run stages even if their .done marker exists
#
# Environment:
#   HYPERCLONE_CMD   command template for clone stages; {in} {out} {target} {direction} are substituted, e.g.
#                    HYPERCLONE_CMD='python3 ~/x/hyperclone.py --in {in} --out {out} --target {target} --dir {direction}'
#   EI_PURE_SEL, SEL2METAL   as in src/training/README.md (passed through to train_ht_sft_sel.py)
#   ZZ_GPU_REQUEST_CMD       template to request a GPU, {gpu} substituted (e.g. your `colab` CLI create command);
#                            must exit 0 on success. The colab CLI is not installed on the machine this was written
#                            on, so no default is guessed.
#   ZZ_GPU_RELEASE_CMD       command that stops the session (run on exit/failure); ZZ_GPU_STATUS_CMD (default
#                            "colab sessions") is run afterwards to verify, per AGENTS.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="./zigzag_run"; BASE=""; BACKEND="metal-f32"; STEPS=1500; LR="3e-5"; MATCHES=40; SKIP_DATA=0
EVAL_STATES=144; ONLY=""; FROM=""; ACQUIRE=0; ATTN="off"; ATTN_SCHED=""; DRY=0; FORCE=0; BACKEND_SET=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work) WORK="$2"; shift 2;;
    --base) BASE="$2"; shift 2;;
    --backend) BACKEND="$2"; BACKEND_SET=1; shift 2;;
    --steps) STEPS="$2"; shift 2;;
    --lr) LR="$2"; shift 2;;
    --matches) MATCHES="$2"; shift 2;;
    --skip-data) SKIP_DATA=1; shift;;
    --eval-states) EVAL_STATES="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    --from) FROM="$2"; shift 2;;
    --acquire-gpu) ACQUIRE=1; shift;;
    --text-attenuation) ATTN="$2"; shift 2;;
    --attn-schedule) ATTN_SCHED="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --force) FORCE=1; shift;;
    -h|--help) sed -n '2,40p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

# Stage list: name | kind (sft|clone) | input | output | target size | direction
STAGES=(
  "sft_85m_a|sft|BASE|ckpt_85m_a.npz|85m|-"
  "up_382m|clone|ckpt_85m_a.npz|ckpt_382m_init.npz|382m|up"
  "sft_382m_a|sft|ckpt_382m_init.npz|ckpt_382m_a.npz|382m|-"
  "up_1610m|clone|ckpt_382m_a.npz|ckpt_1610m_init.npz|1610m|up"
  "sft_1610m|sft|ckpt_1610m_init.npz|ckpt_1610m.npz|1610m|-"
  "down_382m|clone|ckpt_1610m.npz|ckpt_382m_down.npz|382m|down"
  "sft_382m_b|sft|ckpt_382m_down.npz|ckpt_382m_b.npz|382m|-"
  "down_85m|clone|ckpt_382m_b.npz|ckpt_85m_down.npz|85m|down"
  "sft_85m_b|sft|ckpt_85m_down.npz|ckpt_85m_final.npz|85m|-"
)

LOGDIR="$WORK/logs"; DATADIR="$WORK/data"; CKPT="$WORK/ckpt"
log() { echo "[zigzag $(date +%H:%M:%S)] $*" | tee -a "$LOGDIR/zigzag.log" >&2; }
run() {  # run "<description>" cmd...
  local desc="$1"; shift
  if [[ $DRY -eq 1 ]]; then printf '[dry-run] %s:\n           %q' "$desc" "$1" >&2; shift; for a in "$@"; do printf ' %q' "$a" >&2; done; echo >&2; return 0; fi
  log "$desc"; "$@"
}
die() { echo "[zigzag] ERROR: $*" >&2; exit 1; }

mkdir -p "$LOGDIR" "$DATADIR" "$CKPT"

# ---- text-modality attenuation (MODALITY_ATTENUATION_PLAN.md): refuse rather than silently no-op ----------------
case "$ATTN" in
  off) ;;
  dropout|field-dropout|gate)
    die "--text-attenuation $ATTN cannot take effect yet: the training network (emergent_game_bpe.sel) has no vision
  input and the checkpoints have no vision0.* tensors, so removing text would only train a blind model.
  Needed first (src/training/MODALITY_ATTENUATION_PLAN.md): (1) image tokens / patch embedding in the SEL training
  network, (2) rendered frames paired with gen_ht_sft states, (3) the attenuation applied in gen/tok
  (${ATTN}, schedule '${ATTN_SCHED:-0.5,0.8,1.0}') with blank-image and counterfactual gates.";;
  *) die "--text-attenuation must be off|dropout|field-dropout|gate";;
esac

# ---- GPU acquisition (H100 -> A100 -> L4 -> T4) -----------------------------------------------------------------
GPU="local"
release_gpu() {
  if [[ "$GPU" != "local" && $DRY -eq 0 ]]; then
    log "releasing GPU session ($GPU)"
    if [[ -n "${ZZ_GPU_RELEASE_CMD:-}" ]]; then bash -c "$ZZ_GPU_RELEASE_CMD" || log "WARNING: release command failed - stop the session by hand"; fi
    bash -c "${ZZ_GPU_STATUS_CMD:-colab sessions}" || log "WARNING: could not verify sessions - check by hand (AGENTS.md: stop Colab when done)"
  fi
}
trap release_gpu EXIT
if [[ $ACQUIRE -eq 1 ]]; then
  for g in H100 A100 L4 T4; do
    cmd="${ZZ_GPU_REQUEST_CMD:-}"
    if [[ $DRY -eq 1 ]]; then echo "[dry-run] request GPU $g: ${cmd:-<ZZ_GPU_REQUEST_CMD unset>} (gpu=$g); on failure try next" >&2; continue; fi
    [[ -n "$cmd" ]] || die "--acquire-gpu needs ZZ_GPU_REQUEST_CMD (template with {gpu})"
    if bash -c "${cmd//\{gpu\}/$g}" >>"$LOGDIR/gpu.log" 2>&1; then GPU="$g"; break; fi
    log "GPU $g not available, trying next"
  done
  [[ $DRY -eq 1 || "$GPU" != "local" ]] || die "no GPU obtained (tried H100, A100, L4, T4)"
  [[ $BACKEND_SET -eq 1 ]] || BACKEND="cuda-f32"
  log "GPU: $GPU, backend $BACKEND"
fi

# batch size by GPU memory and model size (local Metal: the trainer default 16 for 85M)
batch_for() {
  local size="$1" b
  case "$GPU" in H100) b=16;; A100) b=12;; L4) b=6;; T4) b=4;; *) b=16;; esac
  case "$size" in 382m) b=$(( b / 2 ));; 1610m) b=$(( b / 8 ));; esac
  (( b < 1 )) && b=1
  echo "$b"
}

# ---- data regeneration (rules changed since #50/#53/#56; old data does not match the game) ---------------------
TOK="$DATADIR/ht_sft_tok.jsonl"
if [[ $SKIP_DATA -eq 0 ]]; then
  for i in $(seq 0 15); do
    run "data shard $i" node "$REPO/src/training/gen_ht_sft.mjs" "$DATADIR/part_$i.jsonl" "$MATCHES" "$((i + 21))" "$((i * MATCHES))"
  done
  if [[ $DRY -eq 1 ]]; then echo "[dry-run] cat $DATADIR/part_*.jsonl > $DATADIR/ht_sft.jsonl" >&2; else cat "$DATADIR"/part_*.jsonl > "$DATADIR/ht_sft.jsonl"; fi
  run "tokenize" node "$REPO/src/training/tok_ht_sft.mjs" "$DATADIR/ht_sft.jsonl" "$TOK"
else
  [[ $DRY -eq 1 || -s "$TOK" ]] || die "--skip-data but $TOK missing"
  log "reusing $TOK"
fi

# ---- stages ----------------------------------------------------------------------------------------------------
started=0; [[ -z "$FROM" ]] && started=1
for st in "${STAGES[@]}"; do
  IFS='|' read -r name kind in out size dir <<<"$st"
  [[ "$name" == "$FROM" ]] && started=1
  [[ $started -eq 1 ]] || continue
  [[ -z "$ONLY" || "$ONLY" == "$name" ]] || continue
  inp="$CKPT/$in"; [[ "$in" == "BASE" ]] && inp="$BASE"
  outp="$CKPT/$out"; done_mark="$CKPT/$name.done"
  if [[ -f "$done_mark" && -s "$outp" && $FORCE -eq 0 ]]; then log "skip $name (done: $outp)"; continue; fi
  [[ $DRY -eq 1 || -s "$inp" ]] || die "$name: input checkpoint missing: ${inp:-<--base not set>}"
  slog="$LOGDIR/$name.log"
  if [[ "$kind" == "clone" ]]; then
    if [[ -z "${HYPERCLONE_CMD:-}" ]]; then
      [[ $DRY -eq 1 ]] && { echo "[dry-run] $name: HYPERCLONE_CMD unset -> a real run would STOP here ($dir to $size)" >&2; continue; }
      die "$name needs HYPERCLONE_CMD ({in} {out} {target} {direction}); no HyperClone implementation is bundled"
    fi
    c="${HYPERCLONE_CMD//\{in\}/$inp}"; c="${c//\{out\}/$outp}"; c="${c//\{target\}/$size}"; c="${c//\{direction\}/$dir}"
    run "$name ($dir -> $size)" bash -c "$c >>'$slog' 2>&1"
  else
    run "$name (SFT $size, batch $(batch_for "$size"), $BACKEND)" bash -c "python3 '$REPO/src/training/train_ht_sft_sel.py' --base '$inp' --data '$TOK' --out '$outp' --steps $STEPS --chunk-steps 50 --batch $(batch_for "$size") --lr $LR --backend $BACKEND >>'$slog' 2>&1"
    if [[ "$EVAL_STATES" -gt 0 ]]; then
      per=$(( (EVAL_STATES + 11) / 12 ))
      run "$name eval ($EVAL_STATES held-out boards)" bash -c "for i in \$(seq 0 11); do node '$REPO/src/training/eval_states.mjs' '$outp' \$i 12 $per > '$LOGDIR/${name}_ev_'\$i'.json' & done; wait"
    fi
  fi
  [[ $DRY -eq 1 ]] || { touch "$done_mark"; log "done $name -> $outp"; }
done
log "finished (dry-run=$DRY). Final checkpoint: $CKPT/ckpt_85m_final.npz"

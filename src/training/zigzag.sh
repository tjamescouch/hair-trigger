#!/usr/bin/env bash
# Zigzag training runner: 85M -> 382M -> 1.61B -> 382M -> 85M, fine-tuning on Hair Trigger SFT data at every size.
#
# What this script does itself: data regeneration (gen_ht_sft.mjs + tok_ht_sft.mjs), HyperClone up/down weight surgery
# (hyperclone.py --dir up|down, overridable via HYPERCLONE_CMD), per-stage SFT through the SEL toolchain
# (train_ht_sft_sel.py -> emergent_game_bpe.sel -> sel2metal), per-stage held-out eval (eval_states.mjs),
# resume/skip of completed stages, dry-run, logs, Metal/CUDA backend choice, optional GPU acquisition.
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
#   --attn-schedule S        text-removal probability per SFT stage, 5 comma values (default "0,0,0.5,0.8,1.0" =
#                            arena_daemon rungs 0-4) or "start:end" (linear over the global SFT steps)
#   --vision-scale-max X     ramp the vision input scale from 0 to X (default 0.1; "off" or 0 disables). Only works
#                            once the training network has a vision input - until then a real run fails loudly
#                            unless you pass --vision-scale-max off; dry-run prints the schedule
#   --vision-ramp R          linear | cosine | rungs (default linear). linear/cosine: over --vision-ramp-steps global
#                            SFT steps; rungs: per SFT stage, fractions 0, 0.25, 0.5, 1, 1 of X
#   --vision-ramp-steps N    global SFT steps to reach X (default: 2 stages' worth = 2 x --steps)
#   --dry-run                print every step (incl. GPU acquisition sequence) without running anything
#   --force                  re-run stages even if their .done marker exists
#
# Environment:
#   HYPERCLONE_CMD   command template for clone stages; {in} {out} {target} {direction} are substituted. Defaults to:
#                    python3 "$REPO/src/training/hyperclone.py" --in '{in}' --out '{out}' --target '{target}' --dir '{direction}'
#   EI_PURE_SEL, SEL2METAL   as in src/training/README.md (passed through to train_ht_sft_sel.py)
#   ZZ_GPU_REQUEST_CMD       template to request a GPU, {gpu} substituted (e.g. your `colab` CLI create command);
#                            must exit 0 on success. The colab CLI is not installed on the machine this was written
#                            on, so no default is guessed.
#   ZZ_GPU_RELEASE_CMD       command that stops the session (run on exit/failure); ZZ_GPU_STATUS_CMD (default
#                            "colab sessions") is run afterwards to verify, per AGENTS.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="./zigzag_run"; BASE=""; BACKEND="metal-f32"; STEPS=1500; CHUNK_STEPS=500; LR="3e-5"; MATCHES=40; SKIP_DATA=0
EVAL_STATES=144; EVAL_MODE="auto"; ONLY=""; FROM=""; ACQUIRE=0; ATTN="off"; ATTN_SCHED=""; DRY=0; FORCE=0; BACKEND_SET=0
VIS_MAX="0.1"; VIS_RAMP="linear"; VIS_STEPS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work) WORK="$2"; shift 2;;
    --base) BASE="$2"; shift 2;;
    --backend) BACKEND="$2"; BACKEND_SET=1; shift 2;;
    --steps) STEPS="$2"; shift 2;;
    --chunk-steps) CHUNK_STEPS="$2"; shift 2;;
    --lr) LR="$2"; shift 2;;
    --matches) MATCHES="$2"; shift 2;;
    --skip-data) SKIP_DATA=1; shift;;
    --eval-states) EVAL_STATES="$2"; shift 2;;
    --eval-mode) EVAL_MODE="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    --from) FROM="$2"; shift 2;;
    --acquire-gpu) ACQUIRE=1; shift;;
    --text-attenuation) ATTN="$2"; shift 2;;
    --attn-schedule) ATTN_SCHED="$2"; shift 2;;
    --vision-scale-max) VIS_MAX="$2"; [[ "$VIS_MAX" == off || "$VIS_MAX" == 0 ]] && VIS_MAX=""; shift 2;;
    --vision-ramp) VIS_RAMP="$2"; shift 2;;
    --vision-ramp-steps) VIS_STEPS="$2"; shift 2;;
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
# ---- vision ramp + text attenuation schedules (MODALITY_ATTENUATION_PLAN.md) ------------------------------------
# Both are pure functions of the GLOBAL SFT step g = (SFT-stage index) x STEPS + step-within-stage, so a resumed run
# continues the schedule exactly where it stopped. SFT stage indices: sft_85m_a=0 sft_382m_a=1 sft_1610m=2
# sft_382m_b=3 sft_85m_b=4.
NSFT=5
[[ -n "$VIS_STEPS" ]] || VIS_STEPS=$(( 2 * STEPS ))
case "$VIS_RAMP" in linear|cosine|rungs) ;; *) die "--vision-ramp must be linear|cosine|rungs";; esac
vision_scale() {  # vision_scale <global step> <sft stage index>
  [[ -n "$VIS_MAX" ]] || { echo 0; return; }
  awk -v g="$1" -v k="$2" -v X="$VIS_MAX" -v N="$VIS_STEPS" -v R="$VIS_RAMP" 'BEGIN{
    if (R=="rungs") { split("0 0.25 0.5 1 1", f, " "); printf "%.4f", X*f[k+1]; exit }
    t = g / N; if (t > 1) t = 1; if (t < 0) t = 0;
    if (R=="cosine") t = 0.5 - 0.5*cos(3.141592653589793*t);
    printf "%.4f", X*t }'
}
text_prob() {  # text_prob <global step> <sft stage index>
  [[ "$ATTN" != "off" ]] || { echo 0; return; }
  local sch="${ATTN_SCHED:-0,0,0.5,0.8,1.0}"
  awk -v g="$1" -v k="$2" -v S="$sch" -v T="$(( NSFT * STEPS ))" 'BEGIN{
    if (index(S, ":")) { split(S, a, ":"); t = g / T; if (t > 1) t = 1; printf "%.4f", a[1] + (a[2]-a[1])*t; exit }
    n = split(S, v, ","); i = k + 1; if (i > n) i = n; printf "%.4f", v[i] }'
}
if [[ -n "$VIS_MAX" || "$ATTN" != "off" ]]; then
  echo "[zigzag] modality schedule (vision scale 0 -> ${VIS_MAX:-off} via $VIS_RAMP over ${VIS_STEPS} steps; text removal ${ATTN} ${ATTN_SCHED:-0,0,0.5,0.8,1.0}):" >&2
  printf '  %-11s %-15s %-22s %-20s\n' stage "global steps" "vision scale (start→end)" "text removal p" >&2
  warn_order=0; k=0
  for nm in sft_85m_a sft_382m_a sft_1610m sft_382m_b sft_85m_b; do
    g0=$(( k * STEPS )); g1=$(( (k + 1) * STEPS ))
    v0=$(vision_scale $g0 $k); v1=$(vision_scale $g1 $k); p0=$(text_prob $g0 $k); p1=$(text_prob $g1 $k)
    printf '  %-11s %-15s %-22s %-20s\n' "$nm" "$g0-$g1" "$v0 → $v1" "$p0 → $p1" >&2
    # suggested ordering: vision reaches X before text removal exceeds 0.5
    if [[ -n "$VIS_MAX" ]] && awk -v p="$p1" -v v="$v0" -v X="$VIS_MAX" 'BEGIN{exit !(p > 0.5 && v < X)}'; then warn_order=1; fi
    k=$(( k + 1 ))
  done
  [[ $warn_order -eq 0 ]] || echo "[zigzag] WARNING: text removal exceeds 0.5 before vision reaches its full scale (suggested: vision at X first)" >&2
fi
NEEDS='  Needed first (src/training/MODALITY_ATTENUATION_PLAN.md): (1) a vision input and a vision0.Wv parameter in the
  SEL training network (emergent_game_bpe.sel has none; the checkpoints have no vision0.* tensors), (2) a scale scalar
  (and text-removal probability) plumbed per step into the training loop (train_ht_sft_sel.py / the SEL program),
  (3) rendered frames paired with gen_ht_sft board states, with blank-image and counterfactual gates.'
for flag in vision text; do
  active=0
  [[ $flag == vision && -n "$VIS_MAX" ]] && active=1
  [[ $flag == text && "$ATTN" != "off" ]] && active=1
  [[ $active -eq 1 ]] || continue
  case "$ATTN" in off|dropout|field-dropout|gate) ;; *) die "--text-attenuation must be off|dropout|field-dropout|gate";; esac
  msg="--$([[ $flag == vision ]] && echo vision-scale-max || echo text-attenuation) cannot take effect yet: removing text or scaling vision would only train a blind model.
$NEEDS"
  if [[ $DRY -eq 1 ]]; then echo "[dry-run] a real run would STOP here: $msg" >&2; else die "$msg"; fi
done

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
  [[ $BACKEND_SET -eq 1 ]] || BACKEND="cuda-tc"
  log "GPU: $GPU, backend $BACKEND"
fi

# batch size by GPU memory and model size (local Metal: the trainer default 16 for 85M; ZZ_GPU overrides auto-detect)
if [[ "$GPU" == "local" && "$BACKEND" == cuda* ]] && command -v nvidia-smi >/dev/null 2>&1; then
  gname="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)"
  case "$gname" in
    *H100*|*H200*) GPU="H100";;
    *A100*)        GPU="A100";;
    *L4*|*L40*)    GPU="L4";;
    *T4*)          GPU="T4";;
  esac
  [[ "$GPU" != "local" ]] && log "detected NVIDIA GPU '$gname' -> batch tier $GPU"
fi
[[ -n "${ZZ_GPU:-}" ]] && GPU="$ZZ_GPU"
batch_for() {
  local size="$1" b
  case "$GPU" in H100) b=16;; A100) b=12;; L4) b=6;; T4) b=4;; *) b=16;; esac
  case "$size" in 382m) b=$(( b / 2 ));; 1610m) b=$(( b / 8 ));; esac
  (( b < 1 )) && b=1
  echo "$b"
}
eval_batch_for() {
  local size="$1"
  case "$size" in 85m) echo 36;; 382m) echo 18;; 1610m) echo 6;; *) echo 16;; esac
}

# ---- data regeneration (16 shards in parallel across CPU cores; rules changed since #50/#53/#56/#92/#105) -------
TOK="$DATADIR/ht_sft_tok.jsonl"
if [[ $SKIP_DATA -eq 0 ]]; then
  if [[ $DRY -eq 1 ]]; then
    for i in $(seq 0 15); do
      echo "[dry-run] data shard $i (parallel): node '$REPO/src/training/gen_ht_sft.mjs' '$DATADIR/part_$i.jsonl' $MATCHES $((i + 21)) $((i * MATCHES)) &" >&2
    done
    echo "[dry-run] wait && cat $DATADIR/part_*.jsonl > $DATADIR/ht_sft.jsonl" >&2
  else
    log "generating 16 SFT data shards ($MATCHES matches each) in parallel..."
    pids=()
    for i in $(seq 0 15); do
      node "$REPO/src/training/gen_ht_sft.mjs" "$DATADIR/part_$i.jsonl" "$MATCHES" "$((i + 21))" "$((i * MATCHES))" >"$LOGDIR/gen_part_$i.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    cat "$DATADIR"/part_*.jsonl > "$DATADIR/ht_sft.jsonl"
  fi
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
    hc_tpl="${HYPERCLONE_CMD:-python3 '$REPO/src/training/hyperclone.py' --in '{in}' --out '{out}' --target '{target}' --dir '{direction}'}"
    c="${hc_tpl//\{in\}/$inp}"; c="${c//\{out\}/$outp}"; c="${c//\{target\}/$size}"; c="${c//\{direction\}/$dir}"
    run "$name ($dir -> $size)" bash -c "$c >>'$slog' 2>&1"
  else
    run "$name (SFT $size, batch $(batch_for "$size"), chunk $CHUNK_STEPS, $BACKEND)" bash -c "python3 '$REPO/src/training/train_ht_sft_sel.py' --base '$inp' --data '$TOK' --out '$outp' --steps $STEPS --chunk-steps $CHUNK_STEPS --batch $(batch_for "$size") --lr $LR --backend $BACKEND >>'$slog' 2>&1"
    if [[ "$EVAL_STATES" -gt 0 ]]; then
      per=$(( (EVAL_STATES + 11) / 12 ))
      use_gpu_eval=0
      if [[ "$EVAL_MODE" == "gpu" ]]; then use_gpu_eval=1
      elif [[ "$EVAL_MODE" == "auto" && ( "$BACKEND" == cuda* || "$BACKEND" == metal* ) ]]; then use_gpu_eval=1
      fi
      if [[ $use_gpu_eval -eq 1 ]]; then
        run "$name GPU eval ($EVAL_STATES held-out boards via $BACKEND)" bash -c "python3 '$REPO/src/training/eval_states_sel_gpu.py' --npz '$outp' --n-shards 12 --per-shard $per --batch $(eval_batch_for "$size") --backend $BACKEND --out-prefix '$LOGDIR/${name}_ev_' >>'$slog' 2>&1"
      else
        run "$name CPU eval ($EVAL_STATES held-out boards)" bash -c "for i in \$(seq 0 11); do FULLCTX=1 node '$REPO/src/training/eval_states.mjs' '$outp' \$i 12 $per > '$LOGDIR/${name}_ev_'\$i'.json' & done; wait"
      fi
    fi
  fi
  [[ $DRY -eq 1 ]] || { touch "$done_mark"; log "done $name -> $outp"; }
done
log "finished (dry-run=$DRY). Final checkpoint: $CKPT/ckpt_85m_final.npz"

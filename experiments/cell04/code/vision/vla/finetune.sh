#!/usr/bin/env bash
# Runs ON the Brev instance: GR00T fine-tune on the train split, checkpoints to $VLA_ROOT/ckpt/<line> (default /home/shadeform/vla/ckpt/n1.6), log to $VLA_ROOT/logs.
#   [GR00T_LINE=n1.6|n1.5|n1.7] bash finetune.sh [--detach] [--dry-run] [--max-steps 2000] [--batch 32] [--save-steps 500] [--keep 3] [--lr 1e-4] [--grad-accum 1] [--out DIR]
# L40S-safe settings: the default mode of every line keeps the VLM backbone and the vision tower FROZEN and tunes the projector + diffusion action head (n1.5 also
# offers LoRA: --lora-rank 64 --lora-alpha 128, not used by default). N1.6/N1.7 have NO LoRA option. NVIDIA states peak VRAM under ~35 GB at global batch 32 for
# N1.7's frozen mode and recommends an L40 node for N1.5 and N1.6 (no figure for them: not measured here). NEVER add --tune-llm / --tune-visual (80 GB+ stated for N1.7).
# If you see a CUDA OOM: --batch 16 --grad-accum 2 (n1.6/n1.7) and report it. Steps for a small dataset: 2000 steps x 32 = 64k samples, ~6 epochs of ~10k frames.
# Time (estimate): 25-45 min on one L40S. A flat loss near zero early = it memorised: evaluate an earlier checkpoint.
. "$(dirname "${BASH_SOURCE[0]}")/_vla_env.sh"
STEPS=2000; BATCH=32; SAVE=500; KEEP=3; LR=1e-4; GA=1; DETACH=0; OUT="$CKPT_DIR"
while [ $# -gt 0 ]; do case "$1" in
  --dry-run) DRY=1 ;; --detach) DETACH=1 ;; --max-steps) STEPS="$2"; shift ;; --batch) BATCH="$2"; shift ;; --save-steps) SAVE="$2"; shift ;;
  --keep) KEEP="$2"; shift ;; --lr) LR="$2"; shift ;; --out) OUT="$2"; shift ;; --grad-accum) GA="$2"; shift ;;
  *) die "unknown option $1" ;; esac; shift; done
[ -d "$REPO/.git" ] || die "no $REPO: run setup_brev.sh first (GR00T_LINE=$GR00T_LINE)"
DATA="$(find_data)" || die "no dataset (train/ heldout/ split.json) under $VLA_ROOT/data: brev copy local-only/datasets/gr00t-c02 <instance>:$VLA_ROOT/data"
mkdir -p "$LOG_DIR" "$OUT"
TS="$(date +%Y%m%d-%H%M%S)"; LOG="$LOG_DIR/finetune-$GR00T_LINE-$TS.log"
if [ "$DETACH" = 1 ] && [ "$DRY" = 0 ]; then
  command -v tmux >/dev/null || die "tmux missing"
  tmux new-session -d -s vla-finetune "GR00T_LINE=$GR00T_LINE VLA_ROOT='$VLA_ROOT' bash '$PKG/finetune.sh' --max-steps $STEPS --batch $BATCH --save-steps $SAVE --keep $KEEP --lr $LR --grad-accum $GA --out '$OUT' > '$LOG_DIR/finetune-$GR00T_LINE-$TS.console' 2>&1"
  say "started in tmux session vla-finetune; its log is $LOG_DIR/finetune-$GR00T_LINE-*.log ; done marker 'DONE-vla-finetune rc=' ; follow: tail -F $LOG_DIR/finetune-$GR00T_LINE-*.log"
  exit 0
fi
{
  say "line $GR00T_LINE ($GR00T_TAG), dataset $DATA; split: $(tr -d '\n ' < "$DATA/split.json" | cut -c1-300)"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  make_stats "$DATA/train"
  make_stats "$DATA/heldout"            # the evaluation loader asserts stats.json for the held-out folder too
  cd "$REPO"
  export CUDA_VISIBLE_DEVICES=0
  [ -d /usr/local/cuda ] && export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  if [ "$GR00T_LINE" = n1.5 ]; then
    # scripts/gr00t_finetune.py of n1.5-release: --batch-size is PER GPU, --report_to tensorboard (the default is wandb), no --save-total-limit flag (code keeps 5)
    run gpy scripts/gr00t_finetune.py --dataset-path "$DATA/train" --output-dir "$OUT" --data-config "$DATA_CONFIG_N15" --embodiment-tag new_embodiment \
      --base-model-path "$BASE_MODEL" --num-gpus 1 --batch-size "$BATCH" --gradient-accumulation-steps "$GA" --max-steps "$STEPS" --save-steps "$SAVE" \
      --learning-rate "$LR" --report_to tensorboard --video-backend torchcodec
  else
    # launch_finetune.py of the tag (n1.6.1 and n1.7 share these flags)
    run gpy gr00t/experiment/launch_finetune.py \
      --base-model-path "$BASE_MODEL" --dataset-path "$DATA/train" --embodiment-tag "$EMBODIMENT" --modality-config-path "$CONFIG_PY" \
      --num-gpus 1 --output-dir "$OUT" --max-steps "$STEPS" --global-batch-size "$BATCH" --gradient-accumulation-steps "$GA" \
      --save-steps "$SAVE" --save-total-limit "$KEEP" --learning-rate "$LR" --dataloader-num-workers 4 \
      --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08
  fi
  RC=$?
  echo "DONE-vla-finetune rc=$RC"
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"

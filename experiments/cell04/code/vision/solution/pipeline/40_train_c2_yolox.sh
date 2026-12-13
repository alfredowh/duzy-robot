#!/usr/bin/env bash
# Stage 40: train the C2 YOLOX detector on Brev (folder 40_train_c2_yolox/), bring c2.onnx + c2.json back.
#   ./40_train_c2_yolox.sh --instance NAME [--dry-run] [--synth DIR]... [--hand JSON]... [--model s|nano] [--epochs 100] [--detach] [--fetch-only]
# Input: the COCO output of stage 30 (local-only/synth/*/coco, default: every such folder) and optional hand labels (README.md of the folder).
# GPU: L40S (the same instance as stage 30); a T4/L4 also trains yolox-s. Time (estimate): 30-60 min for 100 epochs on ~3000 images.
# Output: local-only/models/c2/c2.onnx, c2.json. Licence gate and what is verified: 40_train_c2_yolox/README.md.
STAGE=40_train_c2_yolox
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
D="$PIPE_DIR/40_train_c2_yolox"; MODEL=s; EPOCHS=100; DETACH=0; FETCH_ONLY=0; SYNTHS=(); HANDS=()
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do case "$1" in --synth) SYNTHS+=("$2"); shift ;; --hand) HANDS+=("$2"); shift ;; --model) MODEL="$2"; shift ;; --epochs) EPOCHS="$2"; shift ;; --detach) DETACH=1 ;; --fetch-only) FETCH_ONLY=1 ;; esac; shift; done
need_brev; need_instance
if [ "${#SYNTHS[@]}" -eq 0 ]; then
  shopt -s nullglob; for d in "$LOCAL_ONLY"/synth/*/coco; do SYNTHS+=("$d"); done; shopt -u nullglob
fi
if [ "${#SYNTHS[@]}" -eq 0 ] && [ "${#HANDS[@]}" -eq 0 ]; then
  miss "COCO training data (no $LOCAL_ONLY/synth/*/coco, no --hand)" "run ./30_synth_on_brev.sh --instance NAME first, or label real frames and pass --hand labels.json"
fi
ARGS=(); for s in "${SYNTHS[@]+"${SYNTHS[@]}"}"; do ARGS+=(--synth "$s"); done; for h in "${HANDS[@]+"${HANDS[@]}"}"; do ARGS+=(--hand "$h"); done
DATA="$LOCAL_ONLY/c2_data"
if [ "$FETCH_ONLY" = 0 ]; then
  run python3 "$D/merge_coco.py" "${ARGS[@]+"${ARGS[@]}"}" --out "$DATA" --copy
  run "$BREV" copy "$DATA" "$INSTANCE:$REMOTE_ROOT/"
  run "$BREV" copy "$D" "$INSTANCE:$REMOTE_ROOT/"
  brev_exec "cd $REMOTE_ROOT && C2_EPOCHS=$EPOCHS C2_DATA=$REMOTE_ROOT/c2_data bash 40_train_c2_yolox/train.sh $MODEL"
fi
[ "$DETACH" = 1 ] && finish
run mkdir -p "$MODELS_DIR/c2"
run "$BREV" copy "$INSTANCE:$REMOTE_ROOT/yolox_work/out/" "$MODELS_DIR/c2/"
[ "$DRY" = 1 ] || [ -f "$MODELS_DIR/c2/c2.onnx" ] || say "WARNING: $MODELS_DIR/c2/c2.onnx not found; brev copy may nest the folder, check with: ls -R $MODELS_DIR/c2"
say "next: 50_build_engines_jetson.sh"
finish

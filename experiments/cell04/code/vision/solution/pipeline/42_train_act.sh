#!/usr/bin/env bash
# Stage 42: train ACT on Brev (wraps code/vision/act/train_act.py) and export act.onnx.
#   ./42_train_act.sh --instance NAME [--dry-run] [--detach] [--fetch-only]
# Needs local-only/datasets/lerobot-c02 (stage 20). GPU: L40S is enough (ResNet-18 ACT, batch 16). Time (estimate): 1-2 h for 30k steps; watch the
# loss and stop early. H100 only if GR00T is run later (not part of this script). Output: local-only/models/act/act.onnx.
STAGE=42_train_act
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
DETACH=0; FETCH_ONLY=0
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do case "$1" in --detach) DETACH=1 ;; --fetch-only) FETCH_ONLY=1 ;; esac; shift; done
need_brev; need_instance
DS="$DATASETS_DIR/lerobot-c02"
[ -d "$DS" ] || miss "the LeRobot dataset $DS" "run ./20_to_lerobot.sh (needs the episodes of stage 10)"
if [ "$FETCH_ONLY" = 0 ]; then
  run "$BREV" copy "$DS" "$INSTANCE:$REMOTE_ROOT/"
  run "$BREV" copy "$VISION/act" "$INSTANCE:$REMOTE_ROOT/"
  brev_exec "cd $REMOTE_ROOT && python3 -m pip install -q 'lerobot[dataset]' onnx onnxruntime pyyaml && python3 act/train_act.py train --config act/act_config.yaml && python3 act/train_act.py export --checkpoint outputs/act-c02-v1/checkpoints/last/pretrained_model --dataset-root $REMOTE_ROOT/lerobot-c02 --out act.onnx"
fi
[ "$DETACH" = 1 ] && finish
run mkdir -p "$MODELS_DIR/act"
run "$BREV" copy "$INSTANCE:$REMOTE_ROOT/act.onnx" "$MODELS_DIR/act/"
finish

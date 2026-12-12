#!/usr/bin/env bash
# Stage 41: train the C1 offset regressor on Brev (wraps code/vision/c1/train_c1.py), bring c1.onnx + c1.json back.
#   ./41_train_c1.sh --instance NAME [--dry-run] [--epochs 40] [--detach] [--fetch-only]
# Needs the datasets of collect_c1.py (local-only/datasets/c1-*): they come from a LIVE run at the arm (code/vision/c1/README.md section 1).
# GPU: any (L4 / T4 is enough; the L40S of the other stages is fine). Time (estimate): 10-20 min for ~300 samples. Output: local-only/models/c1/.
STAGE=41_train_c1
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
EPOCHS=40; DETACH=0; FETCH_ONLY=0
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do case "$1" in --epochs) EPOCHS="$2"; shift ;; --detach) DETACH=1 ;; --fetch-only) FETCH_ONLY=1 ;; esac; shift; done
need_brev; need_instance
shopt -s nullglob; SETS=("$DATASETS_DIR"/c1-*/); shopt -u nullglob
if [ "${#SETS[@]}" -eq 0 ]; then miss "C1 datasets $DATASETS_DIR/c1-*" "collect them at the arm: $(venv_py cell) $VISION/c1/collect_c1.py --live --samples 150 (needs CELL_TOKEN and someone at the E-stop; the runtime session does it)"; fi
TGZ="$DATASETS_DIR/c1.tgz"
if [ "$FETCH_ONLY" = 0 ]; then
  run tar czf "$TGZ" -C "$DATASETS_DIR" $(for s in "${SETS[@]}"; do basename "$s"; done)
  run "$BREV" copy "$TGZ" "$INSTANCE:$REMOTE_ROOT/c1/"
  run "$BREV" copy "$VISION/c1" "$INSTANCE:$REMOTE_ROOT/c1/code"
  brev_exec "cd $REMOTE_ROOT/c1 && tar xzf c1.tgz && python3 -m pip install -q -r code/c1/requirements-brev.txt && python3 code/c1/train_c1.py --data c1-* --out out/c1-v1 --epochs $EPOCHS"
fi
[ "$DETACH" = 1 ] && finish
run mkdir -p "$MODELS_DIR/c1"
run "$BREV" copy "$INSTANCE:$REMOTE_ROOT/c1/out/c1-v1/" "$MODELS_DIR/c1/"
[ "$DRY" = 1 ] || [ -f "$MODELS_DIR/c1/c1.onnx" ] || say "WARNING: $MODELS_DIR/c1/c1.onnx not found; brev copy may nest the folder, check with: ls -R $MODELS_DIR/c1"
say "check metrics.json: the model must beat 'predict zero' on the held-out part before it is deployed (c1/README.md)"
finish

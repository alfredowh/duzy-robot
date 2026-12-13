#!/usr/bin/env bash
# [GR00T_LINE=n1.6|n1.5|n1.7] Open-loop evaluation of a fine-tuned checkpoint on the HELD-OUT episodes: MSE / RMSE per joint, plots, report.json (eval_open_loop.py).
# ON the instance:      bash eval_open_loop.sh [--checkpoint DIR] [--dry-run]            (default: the newest $VLA_ROOT/ckpt/checkpoint-*)
# FROM the laptop:      eval_open_loop.sh --instance vision-servo-l40s [--checkpoint NAME]  runs it with `brev exec`, then copies the results to local-only/vla/eval/
# Time (estimate): 3-10 min (load the model, ~1 inference per 16 steps per episode). Results: <eval dir>/report.json, traj_<id>.png, traj_<id>.npz, eval.log.
. "$(dirname "${BASH_SOURCE[0]}")/_vla_env.sh"
INSTANCE=""; CK=""; REMOTE_PKG="${REMOTE_PKG:-~/vla}"; BREV="${BREV_BIN:-brev}"
while [ $# -gt 0 ]; do case "$1" in
  --dry-run) DRY=1 ;; --instance) INSTANCE="$2"; shift ;; --checkpoint) CK="$2"; shift ;; --remote-pkg) REMOTE_PKG="$2"; shift ;;
  *) die "unknown option $1" ;; esac; shift; done
if [ -n "$INSTANCE" ]; then          # laptop side
  TASK_DIR="$(cd "$PKG/../../.." && pwd)"
  _common="$(git -C "$PKG" rev-parse --path-format=absolute --git-common-dir 2>/dev/null | sed 's#/\.git$##')"
  LOCAL_ONLY="${FORGIS_LOCAL_ONLY:-${_common:+$_common/TASK-realization/local-only}}"; LOCAL_ONLY="${LOCAL_ONLY:-$TASK_DIR/local-only}"
  run "$BREV" exec "$INSTANCE" "GR00T_LINE=$GR00T_LINE bash $REMOTE_PKG/eval_open_loop.sh ${CK:+--checkpoint $CK}"
  run mkdir -p "$LOCAL_ONLY/vla/eval"
  run "$BREV" copy "$INSTANCE:~/vla/eval" "$LOCAL_ONLY/vla/"
  say "results under $LOCAL_ONLY/vla/eval (report.json is the input of policy_client.py --open-loop-report)"
  exit 0
fi
[ -d "$REPO/.git" ] || die "no $REPO: run setup_brev.sh first"
DATA="$(find_data)" || die "no dataset under $VLA_ROOT/data"
[ -n "$CK" ] || CK="$(latest_ckpt)"
[ -d "$CK" ] || { [ -d "$CKPT_DIR/$CK" ] && CK="$CKPT_DIR/$CK"; }
{ [ -d "$CK" ] || [ "$DRY" = 1 ]; } || die "no checkpoint (looked in $CKPT_DIR): run finetune.sh"
CID="$(python3 "$PKG/ckpt_id.py" "$CK" 2>/dev/null || echo "$(basename "$CK")-unknown")"
OUT="$EVAL_DIR/$CID"; mkdir -p "$OUT"
say "checkpoint $CK ($CID) on $DATA/heldout"
cd "$REPO" && export CUDA_VISIBLE_DEVICES=0
{
  run gpy "$PKG/eval_open_loop.py" --line "$GR00T_LINE" --model-path "$CK" --dataset-path "$DATA/heldout" --split-json "$DATA/split.json" --out-dir "$OUT" --action-horizon 16
  echo "DONE-vla-eval rc=$?"
} 2>&1 | tee "$OUT/eval.log"
exit "${PIPESTATUS[0]}"

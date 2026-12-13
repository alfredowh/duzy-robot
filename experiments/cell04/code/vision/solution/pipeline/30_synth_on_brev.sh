#!/usr/bin/env bash
# Stage 30: synthetic data. Copy code/vision/synth to the Brev instance, run the Isaac Sim container headless, copy the data back.
#   ./30_synth_on_brev.sh --instance NAME [--dry-run] [--entry gen.py] [--frames N] [--to-coco to_coco.py] [--detach] [--fetch-only]
# synth is written by another agent (code/vision/synth/): entry replicator_cell04.py --config scene_config.yaml --frames N --out DIR [--seed --resume]
# (read from its docstring; its README.md was not there yet). to_coco.py is called as `to_coco.py --in DIR --out DIR/coco`: that call line is an
# ASSUMPTION to check against the README (override with TO_COCO_ARGS='...'; SYNTH_ARGS adds flags to the generator, e.g. --seed 2).
# GPU: Isaac Sim needs RT cores: L40S, RTX 6000 Ada or A6000 (A100 / H100 cannot render). Image: nvcr.io/nvidia/isaac-sim:$ISAAC_TAG (default
# 5.1.0); pulling it needs `docker login nvcr.io` with an NGC API key ON THE INSTANCE (a person action) unless the Isaac launchable has it.
# Time (estimate): image pull 10-20 min once, 2000 frames 15-40 min on an L40S. Output: local-only/synth/<run>/ (images + COCO json).
STAGE=30_synth_on_brev
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
ENTRY="replicator_cell04.py"; COCO="to_coco.py"; CONFIG="scene_config.yaml"; FRAMES=2000; DETACH=0; FETCH_ONLY=0; RUN="$(date +%Y%m%d)"
ISAAC_IMAGE="${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:${ISAAC_TAG:-5.1.0}}"
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do case "$1" in --entry) ENTRY="$2"; shift ;; --to-coco) COCO="$2"; shift ;; --config) CONFIG="$2"; shift ;; --frames) FRAMES="$2"; shift ;; --run) RUN="$2"; shift ;; --detach) DETACH=1 ;; --fetch-only) FETCH_ONLY=1 ;; esac; shift; done
SYNTH="$VISION/synth"
need_brev; need_instance
if [ ! -d "$SYNTH" ]; then miss "$SYNTH (the synth generator, written by another agent)" "wait for / merge its commit, then read $SYNTH/README.md"; fi
if [ -d "$SYNTH" ] && [ ! -f "$SYNTH/$ENTRY" ]; then miss "synth entry script $SYNTH/$ENTRY" "read $SYNTH/README.md and pass --entry <file>"; fi
if [ -d "$SYNTH" ] && [ ! -f "$SYNTH/$COCO" ]; then miss "synth converter $SYNTH/$COCO (still being written)" "wait for the synth commit, then read $SYNTH/README.md and pass --to-coco <file>"; fi
OUTDIR="$LOCAL_ONLY/synth/$RUN"
if [ "$FETCH_ONLY" = 0 ]; then
  run "$BREV" copy "$SYNTH" "$INSTANCE:$REMOTE_ROOT/"
  # --gpus all, ACCEPT_EULA, headless; the synth folder is mounted at /work, the output goes to ~/c02/synth_out/$RUN
  brev_exec "mkdir -p $REMOTE_ROOT/synth_out/$RUN && docker run --rm --gpus all -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -v $REMOTE_ROOT/synth:/work -v $REMOTE_ROOT/synth_out/$RUN:/out $ISAAC_IMAGE /isaac-sim/python.sh /work/$ENTRY --config /work/$CONFIG --out /out --frames $FRAMES --resume ${SYNTH_ARGS:-} && python3 $REMOTE_ROOT/synth/$COCO ${TO_COCO_ARGS:---in $REMOTE_ROOT/synth_out/$RUN --out $REMOTE_ROOT/synth_out/$RUN/coco}"
fi
[ "$DETACH" = 1 ] && finish
run mkdir -p "$LOCAL_ONLY/synth"
run "$BREV" copy "$INSTANCE:$REMOTE_ROOT/synth_out/$RUN" "$LOCAL_ONLY/synth/"
[ "$DRY" = 1 ] || [ -d "$OUTDIR/coco" ] || say "WARNING: $OUTDIR/coco not found; brev copy may nest the folder, check with: ls $LOCAL_ONLY/synth/$RUN"
say "synthetic data in $OUTDIR (COCO json under coco/): input of 40_train_c2_yolox/"
finish

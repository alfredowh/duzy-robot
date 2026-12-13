#!/usr/bin/env bash
# Runs ON the Brev instance (vision-servo-l40s): clone Isaac-GR00T at the pinned tag of the chosen line, install its environment, download the base model.
#   [GR00T_LINE=n1.6|n1.5|n1.7] bash setup_brev.sh [--dry-run]            default line: n1.6 (NO Hugging Face token needed)
# n1.6 / n1.5: no token: the Eagle backbone is vendored in the repo and the base checkpoint is not gated (HF_TOKEN, if set, is only used for rate limits).
# n1.7: HF_TOKEN from the ENVIRONMENT (account that accepted the licence of the gated nvidia/Cosmos-Reason2-2B) is required; it is never put in argv or a log.
# Time (estimate): 10-25 min (torch / flash-attn wheels, 6 GB of weights); network bound. Idempotent.
. "$(dirname "${BASH_SOURCE[0]}")/_vla_env.sh"
[ "${1:-}" = "--dry-run" ] && DRY=1
mkdir -p "$LOG_DIR" "$CKPT_DIR" "$EVAL_DIR" "$VLA_ROOT/data"
say "line $GR00T_LINE, tag $GR00T_TAG, base model $BASE_MODEL, needs HF token: $NEEDS_HF_TOKEN"

# 1. preconditions (read only)
command -v git >/dev/null || die "git missing: sudo apt-get install -y git"
command -v nvidia-smi >/dev/null || die "no nvidia-smi: this is not a GPU instance (or the driver is being changed)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
FF="$(ffmpeg -version 2>/dev/null | sed -n '1s/.*version \([0-9]*\).*/\1/p')"
[ -n "$FF" ] || die "ffmpeg missing (torchcodec needs FFmpeg 4-7): sudo apt-get install -y ffmpeg"
{ [ "$FF" -ge 4 ] && [ "$FF" -le 7 ]; } || die "ffmpeg major $FF; torchcodec supports FFmpeg 4-7 only"
say "ffmpeg $FF ok"
if [ "$NEEDS_HF_TOKEN" = 1 ] && [ "$DRY" = 0 ] && [ -z "${HF_TOKEN:-}" ]; then die "GR00T_LINE=n1.7 needs HF_TOKEN in the environment (and access to nvidia/Cosmos-Reason2-2B); the no-token lines are n1.6 and n1.5"; fi
if ! command -v uv >/dev/null; then run bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'; fi

# 2. repo at the pinned tag (LFS smudge off: demo parquet files are not needed)
if [ ! -d "$REPO/.git" ]; then
  run env GIT_LFS_SKIP_SMUDGE=1 git clone --branch "$GR00T_TAG" --depth 1 --recurse-submodules --shallow-submodules https://github.com/NVIDIA/Isaac-GR00T "$REPO"
fi
[ "$DRY" = 1 ] || { git -C "$REPO" describe --tags --exact-match 2>/dev/null | grep -qx "$GR00T_TAG" || die "$REPO is not at tag $GR00T_TAG"; git -C "$REPO" rev-parse HEAD > "$VLA_ROOT/gr00t-$GR00T_LINE.commit"; say "Isaac-GR00T $GR00T_TAG at $(cat "$VLA_ROOT/gr00t-$GR00T_LINE.commit")"; }

# 3. environment
[ -d /usr/local/cuda ] && export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ "$GR00T_LINE" = n1.5 ]; then
  # README of the tag: Python 3.10, pip install -e .[base], then flash-attn 2.7.1.post4 without build isolation
  ( cd "$REPO" && run uv venv --python 3.10 .venv && run uv pip install --python .venv/bin/python --upgrade setuptools wheel \
      && run uv pip install --python .venv/bin/python -e ".[base]" && run uv pip install --python .venv/bin/python --no-build-isolation flash-attn==2.7.1.post4 ) 2>&1 | tee "$LOG_DIR/env-$GR00T_LINE.log"
else
  ( cd "$REPO" && run uv sync --python "$PYVER" ) 2>&1 | tee "$LOG_DIR/env-$GR00T_LINE.log"      # flash-attn, TensorRT included
fi
( cd "$REPO" && run gpy -c "import gr00t, torch; print('gr00t ok, torch', torch.__version__, 'cuda', torch.cuda.is_available())" )

# 4. Hugging Face
set +x
if [ "$NEEDS_HF_TOKEN" = 1 ]; then
  if [ "$DRY" = 1 ]; then echo "+ (python) huggingface_hub.login(token=\$HF_TOKEN); check access to nvidia/Cosmos-Reason2-2B"; else
  ( cd "$REPO" && gpy - <<'PY'
import os, sys
from huggingface_hub import login, hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
try:
    hf_hub_download("nvidia/Cosmos-Reason2-2B", "config.json")
except (GatedRepoError, HfHubHTTPError) as e:
    sys.exit("MISSING: no access to the gated model nvidia/Cosmos-Reason2-2B (%s) - a person must accept its licence at https://huggingface.co/nvidia/Cosmos-Reason2-2B with the account of HF_TOKEN" % type(e).__name__)
print("hugging face login ok, Cosmos-Reason2-2B reachable")
PY
  ) || exit $?
  fi
fi

# 5. base model (about 6 GB); n1.7 also needs the gated backbone it loads on first use
if [ "$GR00T_LINE" = n1.5 ]; then
  ( cd "$REPO" && run "$REPO/.venv/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$BASE_MODEL'))" ) 2>&1 | tail -2
else
  ( cd "$REPO" && run uv run hf download "$BASE_MODEL" ) 2>&1 | tail -3
  [ "$NEEDS_HF_TOKEN" = 1 ] && ( cd "$REPO" && run uv run hf download nvidia/Cosmos-Reason2-2B ) 2>&1 | tail -3
fi
say "done. Next: copy the dataset to $VLA_ROOT/data and run finetune.sh (GR00T_LINE=$GR00T_LINE)"

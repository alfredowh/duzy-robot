#!/usr/bin/env bash
# Stage 10: the organisers' episodes -> local-only/episodes/UFactory_850_3 (read only, wraps code/vision/act/fetch_episodes.sh).
#   ./10_fetch_episodes.sh [--dry-run] [--dest DIR]
# Needs: the team read key (~/.config/forgis/team_key.json or GOOGLE_APPLICATION_CREDENTIALS) and gcloud or python google-cloud-storage.
# Idempotent: gcloud storage rsync / size check fetches only what is new. Time (estimate): minutes per GB of episodes over venue Wi-Fi.
STAGE=10_fetch_episodes
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
DEST="$EPISODES_DIR"
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do case "$1" in --dest) DEST="$2"; shift ;; esac; shift; done

need_team_key
if ! command -v gcloud >/dev/null 2>&1 && ! python3 -I -c "import google.cloud.storage" >/dev/null 2>&1; then
  miss "gcloud or python google-cloud-storage" "install the Google Cloud CLI (https://cloud.google.com/sdk/docs/install) or: pip install --user google-cloud-storage"
fi
say "bucket gs://hackathon-nvidia/UFactory_850_3 -> $DEST (read only, key stays outside the repo)"
export GOOGLE_APPLICATION_CREDENTIALS="$TEAM_KEY"
run mkdir -p "$DEST"
run "$VISION/act/fetch_episodes.sh" "$DEST"
finish

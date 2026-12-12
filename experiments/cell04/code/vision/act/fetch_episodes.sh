#!/usr/bin/env bash
# Download the cell's recorded episodes from the organisers' bucket (read only): gs://hackathon-nvidia/UFactory_850_3/   (KIT-ADR-010, C3 / ACT)
#
#   export GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/team_key.json     # the team's READ key; NEVER commit it (not in this repo)
#   ./fetch_episodes.sh [DEST]                                                # default DEST: local-only/episodes/UFactory_850_3 of the main checkout
#
# STATUS: THE TEAM'S READ KEY IS STILL MISSING (the organisers hand out team_key.json). Without the variable this script only says so and exits 2.
# Uses the Google Cloud CLI in a configuration of its own (CLOUDSDK_CONFIG=~/.gcloud-team) so a personal login stays untouched; without gcloud it
# falls back to python `google-cloud-storage`. It only reads: rsync into DEST, run again for the new episodes. `.store_check/` is skipped.
# A complete episode has uploaded.json (written last); incomplete folders are reported afterwards and ignored by episodes_to_lerobot.py.
set -euo pipefail
BUCKET_PATH="hackathon-nvidia/UFactory_850_3"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${GOOGLE_APPLICATION_CREDENTIALS:-}" ] || [ ! -f "${GOOGLE_APPLICATION_CREDENTIALS}" ]; then
  echo "KEY MISSING: set GOOGLE_APPLICATION_CREDENTIALS to the team's read-only key file (team_key.json from the organisers)." >&2
  echo "Nothing was downloaded. The key must stay outside the repo." >&2
  exit 2
fi
MAIN="$(cd "$HERE" && git rev-parse --path-format=absolute --git-common-dir | sed 's#/\.git$##')/TASK-realization"
DEST="${1:-$MAIN/local-only/episodes/UFactory_850_3}"
mkdir -p "$DEST"
if command -v gcloud >/dev/null 2>&1; then
  export CLOUDSDK_CONFIG="${CLOUDSDK_CONFIG:-$HOME/.gcloud-team}"
  gcloud auth activate-service-account --key-file "$GOOGLE_APPLICATION_CREDENTIALS" >/dev/null
  gcloud storage rsync -r --exclude='\.store_check/.*' "gs://$BUCKET_PATH" "$DEST"
else
  echo "gcloud not found: using python google-cloud-storage (pip install google-cloud-storage)" >&2
  python3 -I - "$DEST" "$BUCKET_PATH" <<'PY'
import sys
from pathlib import Path
from google.cloud import storage
dest, bp = Path(sys.argv[1]), sys.argv[2]
bucket, prefix = bp.split("/", 1)
client = storage.Client.from_service_account_json(__import__("os").environ["GOOGLE_APPLICATION_CREDENTIALS"])
n = 0
for blob in client.list_blobs(bucket, prefix=prefix + "/"):
    rel = blob.name[len(prefix) + 1:]
    if not rel or rel.startswith(".store_check/") or rel.endswith("/"):
        continue
    t = dest / rel
    if t.exists() and t.stat().st_size == blob.size:
        continue
    t.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(str(t))
    n += 1
print(f"downloaded {n} file(s)")
PY
fi
echo "episodes in $DEST:"
for d in "$DEST"/*/; do
  [ -d "$d" ] || continue
  if [ -f "$d/uploaded.json" ]; then echo "  complete   $(basename "$d")"; else echo "  INCOMPLETE $(basename "$d") (no uploaded.json: still uploading)"; fi
done

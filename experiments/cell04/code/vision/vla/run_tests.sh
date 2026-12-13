#!/usr/bin/env bash
# Offline tests of the VLA package: no Brev, no GR00T, no cell. prepare_dataset needs ~/venvs/cell (numpy pandas pyarrow cv2) + ffmpeg;
# policy_client needs ~/venvs/hack (numpy scipy yaml cv2 zmq) and, for the wire tests, msgpack on PYTHONPATH (else they skip with a message).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; V="${FORGIS_VENV_ROOT:-$HOME/venvs}"; rc=0
"$V/cell/bin/python" "$HERE/test_prepare_dataset.py" || rc=1
"$V/hack/bin/python" "$HERE/test_policy_client.py" || rc=1
for f in setup_brev.sh finetune.sh eval_open_loop.sh serve_policy.sh _vla_env.sh; do bash -n "$HERE/$f" || rc=1; done
exit $rc

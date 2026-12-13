#!/usr/bin/env bash
# Isaac Sim data generation and DOPER fine-tune for the SC plug on a Brev H200.
# Usage, on the VM from ~/doper: nohup scripts/brev_isaac_sc.sh > work/isaac_sc.log 2>&1 &
# Settings: see scripts/brev_isaac_pipeline.sh.
exec "$(dirname "$0")/brev_isaac_pipeline.sh" SC "$@"

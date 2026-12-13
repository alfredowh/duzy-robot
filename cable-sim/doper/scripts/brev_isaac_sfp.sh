#!/usr/bin/env bash
# Isaac Sim data generation and DOPER fine-tune for the SFP plug on a Brev H200.
# Usage, on the VM from ~/doper: nohup scripts/brev_isaac_sfp.sh > work/isaac_sfp.log 2>&1 &
# Settings: see scripts/brev_isaac_pipeline.sh.
exec "$(dirname "$0")/brev_isaac_pipeline.sh" SFP "$@"

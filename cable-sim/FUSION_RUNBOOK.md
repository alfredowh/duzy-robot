# Fused insertion network: real-cell runbook

Weights: `cable-sim/fusion_runs/<run>/results/{SFP,SC}_{coarse,fine}.pt` (not in git). Socket frames: `fusion_frames.json`
(CAD at the measured board pose 53, -144 mm, 2.7 deg vs the model). cam1 calibration: `calibrations/cam1_20261213.json`.
Nothing below moves the robot: you move it (pendant / your own tools), with someone at the e-stop.

All commands from `~/ws/insertion-net/cable-sim`, after `set -a; . ~/.config/forgis/cell.env; set +a`, with
`export PYTHONPATH=~/Documents/DuzyRobot/duzy-robot/Hackathon-NvidiaxForgis-CellsAPI` and `W=fusion_runs/fusion-1797139263-24180/results`
(the full run, 2026-12-13: sim closed loop SFP 73 % to 0.25 mm / 1 deg, 90 % within 0.4 mm / 1.5 deg; SC 35 % / 57 %).

## 1. Record the seated pose (once per plug, per board placement)
Seat the plug by hand-guiding / the taught program, gripper closed on it:

    .venv/bin/python fusion_dryrun.py --plug SFP --weights $W --record-seated seated_SFP.json

## 2. Sign check and real test set
Move the plug up the socket axis to ~35 mm (coarse) or ~12 mm (fine), then to known offsets (e.g. +3 mm tool x, then +3 deg yaw).
At each pose:

    .venv/bin/python fusion_dryrun.py --plug SFP --weights $W --stage coarse --seated-tcp seated_SFP.json --save ~/ws/real_SFP

It prints the prediction next to the TRUE offset (from the two TCP poses) and saves cam1, cam2 and both as JSON.
Check: signs of dx, dy, rz agree with the truth; the error is within the sim test numbers (coarse ~1.2-1.7 mm, ~2 deg median).
If a sign is flipped everywhere, stop: the frames JSON or the camera calibration is wrong, not the network.

## 3. Collect fine-tuning data
Same command, ~150 poses per plug spread over +-20 mm / +-15 deg at 25-50 mm (coarse) and +-4 mm / +-6 deg at 3-20 mm (fine).

## 4. Closed loop (with the e-stop)
Per look, the dry run prints the tool move and the target TCP. Apply it with PR #11's correct.py
(`solve_relative(fk, q_now, D)`, guard), or use `fusion_adapter.FusionEstimator` inside insert_stage.
Stop when the status is `aligned`; then the insert phase of PR #11 (compliant push, stall, back off).

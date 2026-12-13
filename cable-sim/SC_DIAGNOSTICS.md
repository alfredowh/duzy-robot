# SC wrist diagnostics

Run from the cable-sim directory. These tests use recorded poses for scoring and
for the initial assisted grasp. The controller still sees wrist crops and robot
feedback. Do not use the diagnostic overrides on the physical arm.

## Paired simulation

For each fixed-board approach, set the temporary joint to the original hand-to-SC
transform at the start of wrist alignment or to the training reference. Keep the
same RGB pick trajectory and wrist model. Measure the achieved transform again
before descent because the physical joint can move slightly. The grasp check
printed at pickup precedes the intervention.

```bash
export CORRECTION_SITE="$HOME/code/intel_hackathon_2026/sim-vla/.venv/lib/python3.12/site-packages"
base=checks/sc_v4_1797128725
out=checks/sc_grasp_$(date +%s)
python servo_trials.py "$out" --sc-ablation "$base/trials" --weights "$base/weights" --pairs 10 --jobs 4
python sc_ablation_report.py "$out"
```

Add `--device cuda` to servo_trials.py for CUDA inference. Each pair requires two simulation runs.
The comparison uses the same device for both conditions. Use a new output directory each time.

## Coverage and background checks

```bash
export CORRECTION_SITE="$HOME/code/intel_hackathon_2026/sim-vla/.venv/lib/python3.12/site-packages"
OPENBLAS_NUM_THREADS=3 python sc_coverage.py
python sc_probe.py
"$HOME/code/intel_hackathon_2026/sim-vla/.venv/bin/python" sc_border.py
MPLBACKEND=Agg python sc_plot.py
```

Results go to `checks/sc_coverage`. The coverage CSV records the last wrist crop
before descent, the achieved hand displacement in generator coordinates, and the
closest training image by normalized grayscale correlation. The pose comes from
the last replay sample before descent. Small differences from the camera timestamp
are possible. A nearby grasp is within 0.15, 0.75, 0.75 mm and 1° per axis.
A nearby tip is within 0.5, 0.5, 1.5 mm and 1° per axis. The two counts are
independent. High correlation alone does not establish a correct action label.

The probe renders five X offsets with the tip 15 mm above the socket, zero
rotation error and a fixed camera calibration. It moves the board and hand
together. The edge test exchanges the first 24 columns between two crops while
leaving the connector and socket pixels unchanged. The fixed reference image is
reused across the ten comparisons.

To repeat the closed-loop edge test, run the paired simulation above with a new
output directory, `--pairs 2` and
`--sc-border-probe checks/sc_coverage/probe/moved_1_ideal.png`. This intentionally
feeds a fixed image strip to the model throughout the approach. Raw crops are
saved separately. This is a sensitivity test only.

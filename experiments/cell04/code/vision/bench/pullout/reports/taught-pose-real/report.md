# Pull-out pose benchmark: taught-pose-real

Generated 2026-12-13T00:04:44, repo 6ba5c0e.

Command: `python run_bench.py --dataset TASK-realization/local-only/datasets/bench-pullout-taught-pose-real --out TASK-realization/code/vision/bench/pullout/reports/taught-pose-real`

Dataset: `TASK-realization/local-only/datasets/bench-pullout-taught-pose-real`, look pose `approach1`, 4 samples; evaluated 3, calibration split 0, left out: 1 goal frame(s) (error 0 by construction).
Sources: {'real': 4}; plug state: {'holder': 4}.

Ground truth and answers are the tool-frame correction that returns the gripper to the taught pose (c1/geometry.py `correction`). Success = answered, xy error norm < 1.0 mm and |yaw error| < 2.0 deg, counted over all n (no answer = failure).

## Result

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| goal_image | 3 | 100.0 | 0.62 | 1.25 | 1.02 | 1.49 | 1.15 | 0.0 | 77.4 |
| null | 3 | 100.0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0 | 0.0 |

**Winner (success rate, then MAE): goal_image**  (baselines are never the winner: null)

## Methods

- **goal_image**: goal-image offset (ECC / phase correlation / ORB) + Jacobian; needs ['cam2', 'goal']; setup 0.0 s
  - goal_image: calibration split unusable for a fit (0 answered samples, need >= 6 with gt spread > 0.5 mm)
  - goal_image Jacobian: NOMINAL 3.0 px/mm * I, UNCALIBRATED (no measured file, no usable calibration split); yaw k = 1.000 image deg per tool deg; J = [[3.0, 0.0], [0.0, 3.0]]
- **null** (baseline): always answers 0 (what doing nothing scores); needs []; setup 0.0 s

NOTE: the baseline `null` scores better than `goal_image` on this dataset (the offsets in it are small or `goal_image` has a bias).

## Method diagnostics (mean of the numeric `info` an adapter returns, over the answered samples)

- goal_image: dx_px -1.85 (mean abs 1.85), dy_px +3.75 (mean abs 3.75), rot_deg +1.02 (mean abs 1.02)

## Failure modes

- goal_image: no answer 0; worst xy errors: 2234-r1_0b_approach1 1.50 mm, 2239-r1_0b_approach1 1.43 mm, 2239-r2_0b_approach1 1.33 mm
- null: no answer 0; worst xy errors: 2234-r1_0b_approach1 0.00 mm, 2239-r1_0b_approach1 0.00 mm, 2239-r2_0b_approach1 0.00 mm

## Plots

![hist_goal_image.png](hist_goal_image.png)

![scatter_goal_image.png](scatter_goal_image.png)

![hist_null.png](hist_null.png)

![scatter_null.png](scatter_null.png)

Per-sample results: `results.jsonl`.

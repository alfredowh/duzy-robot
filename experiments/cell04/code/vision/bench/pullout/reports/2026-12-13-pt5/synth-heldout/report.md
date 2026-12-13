# Pull-out pose benchmark: bench-pullout-v1-heldout

Generated 2026-12-13T00:44:57, repo bad7d65.

Command: `python run_bench.py --dataset TASK-realization/local-only/datasets/pt5-synth-heldout --methods null,goal_image,michal_edge,c1,c2_yolox --opt michal_edge.cache=TASK-realization/local-only/cache --out reports/2026-12-13-pt5/synth-heldout`

Dataset: `TASK-realization/local-only/datasets/pt5-synth-heldout`, look pose `approach1`, 100 samples; evaluated 70, calibration split 30.
Sources: {'synth': 100}; plug state: {'holder': 84, 'empty': 16}.

Ground truth and answers are the tool-frame correction that returns the gripper to the taught pose (c1/geometry.py `correction`). Success = answered, xy error norm < 1.0 mm and |yaw error| < 2.0 deg, counted over all n (no answer = failure).

## Result

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| null | 70 | 100.0 | 2.95 | 2.56 | 2.45 | 6.80 | 4.81 | 11.4 | 0.0 |
| goal_image | 70 | 72.9 | 8.80 | 9.80 | 21.66 | 24.56 | 41.39 | 0.0 | 169.4 |
| michal_edge | 70 | 0.0 | - | - | - | - | - | 0.0 | 168.1 |
| c1 | 70 | 100.0 | 0.40 | 0.58 | 0.23 | 1.51 | 0.55 | 67.1 | 16.4 |
| c2_yolox | 70 | 100.0 | 0.83 | 0.65 | 0.26 | 1.98 | 0.44 | 45.7 | 143.2 |

**Winner (success rate, then MAE): c1**  (baselines are never the winner: null)

## By state

### state = empty

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| null | 11 | 100.0 | 3.31 | 2.92 | 2.41 | 7.76 | 4.11 | 18.2 | 0.0 |
| goal_image | 11 | 81.8 | 9.90 | 7.43 | 26.38 | 30.50 | 42.22 | 0.0 | 167.2 |
| michal_edge | 11 | 0.0 | - | - | - | - | - | 0.0 | 158.7 |
| c1 | 11 | 100.0 | 0.41 | 0.40 | 0.23 | 1.11 | 0.44 | 72.7 | 16.1 |
| c2_yolox | 11 | 100.0 | 0.93 | 0.65 | 0.35 | 2.13 | 0.51 | 45.5 | 125.2 |


### state = holder

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| null | 59 | 100.0 | 2.88 | 2.49 | 2.46 | 6.41 | 4.83 | 10.2 | 0.0 |
| goal_image | 59 | 71.2 | 8.56 | 10.31 | 20.64 | 22.56 | 31.01 | 0.0 | 169.8 |
| michal_edge | 59 | 0.0 | - | - | - | - | - | 0.0 | 169.8 |
| c1 | 59 | 100.0 | 0.40 | 0.61 | 0.23 | 1.58 | 0.55 | 66.1 | 16.4 |
| c2_yolox | 59 | 100.0 | 0.81 | 0.66 | 0.25 | 1.90 | 0.41 | 45.8 | 146.6 |


## Methods

- **null** (baseline): always answers 0 (what doing nothing scores); needs []; setup 0.0 s
- **goal_image**: goal-image offset (ECC / phase correlation / ORB) + Jacobian; needs ['cam2', 'goal']; setup 5.1 s
  - goal_image Jacobian: FITTED on 27 calibration samples of the dataset by least squares (cond 2.4, rms 24.37 px); yaw k = -0.364 image deg per tool deg; J = [[3.285, -1.8], [-0.943, 3.343]]
- **michal_edge**: Michal's cam1 CAD-edge template fit (clamp search + plug refinement), plug pose -> gripper offset at approach1; needs ['cam1']; setup 0.5 s
  - michal_edge: mode=window, part=SFP, ref=nominal; cam1 P from the calibrated T_base_cam1 + nominal intrinsics (no distortion); board plane assumed level at the holder height 12.0 mm
- **c1**: C1 ResNet-18 offset regressor on the cam2 crop (trained on synthetic bench-pullout-v1, ONNX, CPU); needs ['cam2']; setup 0.2 s
  - c1 model: TASK-realization/local-only/models/c1/c1.onnx (outputs ['out', 'state'])
- **c2_yolox**: C2 YOLOX-s boxes (holders, board) -> affine map to the correction (trained on synthetic bench-pullout-v1, ONNX, CPU); needs ['cam2']; setup 0.1 s
  - c2_yolox model: TASK-realization/local-only/models/c2/c2.onnx; offset map TASK-realization/local-only/models/c2/c2_offset.json (fitted on 560 training frames, train MAE dx_mm 0.81, dy_mm 0.80, dz_mm 0.66, dyaw_deg 0.20)

NOTE: the baseline `null` scores better than `goal_image` on this dataset (the offsets in it are small or `goal_image` has a bias).

## Method diagnostics (mean of the numeric `info` an adapter returns, over the answered samples)

- goal_image: dx_px -2.26 (mean abs 18.37), dy_px +19.38 (mean abs 28.01), rot_deg -6.07 (mean abs 7.95)
- c1: p_full +0.86 (mean abs 0.86), sigma +0.10 (mean abs 0.10)
- c2_yolox: h_angle_deg -0.73 (mean abs 2.40), h_len_px +208.88 (mean abs 208.88), n_dets +5.07 (mean abs 5.07)

## Failure modes

- null: no answer 0; worst xy errors: bench-pullout-synth-v1-000075 8.49 mm, bench-pullout-synth-v1-000007 8.49 mm, bench-pullout-synth-v1-000008 8.49 mm
- goal_image: no answer 19 ({'no answer': 19}); worst xy errors: bench-pullout-synth-v1-000451 66.57 mm, bench-pullout-synth-v1-000404 38.73 mm, bench-pullout-synth-v1-000121 34.18 mm
- michal_edge: no answer 70 ({'RuntimeError: Clamp fitted 148 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 159 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 142 mm from the expected holder place (gate 40 mm): a decoy, not used.': 3, 'RuntimeError: Clamp fitted 139 mm from the expected holder place (gate 40 mm): a decoy, not used.': 5, 'RuntimeError: Clamp fitted 135 mm from the expected holder place (gate 40 mm): a decoy, not used.': 6, 'RuntimeError: Clamp fitted 115 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 103 mm from the expected holder place (gate 40 mm): a decoy, not used.': 3, 'RuntimeError: Clamp fitted 121 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 132 mm from the expected holder place (gate 40 mm): a decoy, not used.': 3, 'RuntimeError: Clamp fitted 99 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 137 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 138 mm from the expected holder place (gate 40 mm): a decoy, not used.': 2, 'RuntimeError: Clamp fitted 101 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 144 mm from the expected holder place (gate 40 mm): a decoy, not used.': 2, 'RuntimeError: Clamp fitted 124 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 147 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 143 mm from the expected holder place (gate 40 mm): a decoy, not used.': 2, 'RuntimeError: Clamp fitted 134 mm from the expected holder place (gate 40 mm): a decoy, not used.': 2, 'RuntimeError: Clamp fitted 141 mm from the expected holder place (gate 40 mm): a decoy, not used.': 3, 'RuntimeError: Clamp fitted 136 mm from the expected holder place (gate 40 mm): a decoy, not used.': 4, 'RuntimeError: Clamp fitted 133 mm from the expected holder place (gate 40 mm): a decoy, not used.': 5, 'RuntimeError: Clamp fitted 122 mm from the expected holder place (gate 40 mm): a decoy, not used.': 2, 'RuntimeError: Clamp fitted 120 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 129 mm from the expected holder place (gate 40 mm): a decoy, not used.': 2, 'RuntimeError: Clamp fitted 130 mm from the expected holder place (gate 40 mm): a decoy, not used.': 3, 'RuntimeError: Clamp fitted 163 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 140 mm from the expected holder place (gate 40 mm): a decoy, not used.': 3, 'RuntimeError: Clamp fitted 104 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 155 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 105 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 98 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 146 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 109 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 145 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 111 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1, 'RuntimeError: Clamp fitted 102 mm from the expected holder place (gate 40 mm): a decoy, not used.': 1})
- c1: no answer 0; worst xy errors: bench-pullout-synth-v1-000075 2.30 mm, bench-pullout-synth-v1-000477 2.21 mm, bench-pullout-synth-v1-000008 1.91 mm
- c2_yolox: no answer 0; worst xy errors: bench-pullout-synth-v1-000169 2.52 mm, bench-pullout-synth-v1-000447 2.42 mm, bench-pullout-synth-v1-000066 2.36 mm

## Plots

![hist_null.png](hist_null.png)

![scatter_null.png](scatter_null.png)

![hist_goal_image.png](hist_goal_image.png)

![scatter_goal_image.png](scatter_goal_image.png)

![hist_c1.png](hist_c1.png)

![scatter_c1.png](scatter_c1.png)

![hist_c2_yolox.png](hist_c2_yolox.png)

![scatter_c2_yolox.png](scatter_c2_yolox.png)

Per-sample results: `results.jsonl`.

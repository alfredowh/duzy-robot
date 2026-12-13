# Pull-out pose benchmark: pt5-real-approach1

Generated 2026-12-13T00:45:15, repo bad7d65.

Command: `python run_bench.py --dataset TASK-realization/local-only/datasets/pt5-real-approach1 --methods null,goal_image,michal_edge,c1,c2_yolox --opt michal_edge.cache=TASK-realization/local-only/cache --out reports/2026-12-13-pt5/real-approach1`

Dataset: `TASK-realization/local-only/datasets/pt5-real-approach1`, look pose `approach1`, 9 samples; evaluated 8, calibration split 0, left out: 1 goal frame(s) (error 0 by construction).
Sources: {'real': 4, 'real-cycle': 4, 'real-known-miss': 1}; plug state: {'holder': 9}.

Ground truth and answers are the tool-frame correction that returns the gripper to the taught pose (c1/geometry.py `correction`). Success = answered, xy error norm < 1.0 mm and |yaw error| < 2.0 deg, counted over all n (no answer = failure).

## Result

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| null | 8 | 100.0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0 | 0.0 |
| goal_image | 8 | 100.0 | 1.36 | 4.52 | 1.12 | 10.14 | 1.90 | 0.0 | 155.5 |
| michal_edge | 8 | 37.5 | 13.61 | 2.18 | 10.60 | 14.86 | 12.11 | 0.0 | 77.7 |
| c1 | 8 | 100.0 | 1.60 | 5.86 | 2.83 | 6.73 | 3.39 | 0.0 | 24.5 |
| c2_yolox | 8 | 100.0 | 35.88 | 22.03 | 12.34 | 101.40 | 23.61 | 0.0 | 117.9 |

**Winner (success rate, then MAE): goal_image**  (baselines are never the winner: null)

## By source

### source = real

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| null | 3 | 100.0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0 | 0.0 |
| goal_image | 3 | 100.0 | 0.62 | 1.25 | 1.02 | 1.49 | 1.15 | 0.0 | 145.9 |
| michal_edge | 3 | 100.0 | 13.61 | 2.18 | 10.60 | 14.86 | 12.11 | 0.0 | 202.0 |
| c1 | 3 | 100.0 | 2.01 | 6.40 | 2.92 | 6.90 | 3.12 | 0.0 | 20.9 |
| c2_yolox | 3 | 100.0 | 9.42 | 4.07 | 7.53 | 11.04 | 7.65 | 0.0 | 119.1 |


### source = real-cycle

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| null | 4 | 100.0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0 | 0.0 |
| goal_image | 4 | 100.0 | 1.98 | 6.14 | 0.89 | 12.88 | 1.63 | 0.0 | 183.8 |
| michal_edge | 4 | 0.0 | - | - | - | - | - | 0.0 | 3.1 |
| c1 | 4 | 100.0 | 1.51 | 5.49 | 2.85 | 6.60 | 3.44 | 0.0 | 29.0 |
| c2_yolox | 4 | 100.0 | 12.37 | 21.45 | 15.86 | 44.85 | 23.83 | 0.0 | 117.2 |


### source = real-known-miss

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |
|---|---|---|---|---|---|---|---|---|---|
| null | 1 | 100.0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 100.0 | 0.0 |
| goal_image | 1 | 100.0 | 1.14 | 7.86 | 2.35 | 7.94 | 2.35 | 0.0 | 71.7 |
| michal_edge | 1 | 0.0 | - | - | - | - | - | 0.0 | 3.0 |
| c1 | 1 | 100.0 | 0.70 | 5.71 | 2.50 | 5.75 | 2.50 | 0.0 | 17.4 |
| c2_yolox | 1 | 100.0 | 209.27 | 78.24 | 12.74 | 223.42 | 12.74 | 0.0 | 116.8 |


## Methods

- **null** (baseline): always answers 0 (what doing nothing scores); needs []; setup 0.0 s
- **goal_image**: goal-image offset (ECC / phase correlation / ORB) + Jacobian; needs ['cam2', 'goal']; setup 0.0 s
  - goal_image: calibration split unusable for a fit (0 answered samples, need >= 6 with gt spread > 0.5 mm)
  - goal_image Jacobian: NOMINAL 3.0 px/mm * I, UNCALIBRATED (no measured file, no usable calibration split); yaw k = 1.000 image deg per tool deg; J = [[3.0, 0.0], [0.0, 3.0]]
- **michal_edge**: Michal's cam1 CAD-edge template fit (clamp search + plug refinement), plug pose -> gripper offset at approach1; needs ['cam1']; setup 0.5 s
  - michal_edge: mode=window, part=SFP, ref=nominal; cam1 P from the calibrated T_base_cam1 + nominal intrinsics (no distortion); board plane assumed level at the holder height 12.0 mm
- **c1**: C1 ResNet-18 offset regressor on the cam2 crop (trained on synthetic bench-pullout-v1, ONNX, CPU); needs ['cam2']; setup 0.2 s
  - c1 model: TASK-realization/local-only/models/c1/c1.onnx (outputs ['out', 'state'])
- **c2_yolox**: C2 YOLOX-s boxes (holders, board) -> affine map to the correction (trained on synthetic bench-pullout-v1, ONNX, CPU); needs ['cam2']; setup 0.1 s
  - c2_yolox model: TASK-realization/local-only/models/c2/c2.onnx; offset map TASK-realization/local-only/models/c2/c2_offset.json (fitted on 560 training frames, train MAE dx_mm 0.81, dy_mm 0.80, dz_mm 0.66, dyaw_deg 0.20)

NOTE: the baseline `null` scores better than `goal_image` on this dataset (the offsets in it are small or `goal_image` has a bias).

NOTE: the baseline `null` scores better than `michal_edge` on this dataset (the offsets in it are small or `michal_edge` has a bias).

NOTE: the baseline `null` scores better than `c1` on this dataset (the offsets in it are small or `c1` has a bias).

NOTE: the baseline `null` scores better than `c2_yolox` on this dataset (the offsets in it are small or `c2_yolox` has a bias).

## Method diagnostics (mean of the numeric `info` an adapter returns, over the answered samples)

- goal_image: dx_px +2.70 (mean abs 4.09), dy_px +13.57 (mean abs 13.57), rot_deg +0.75 (mean abs 1.12)
- c1: p_full +0.79 (mean abs 0.79), sigma +0.19 (mean abs 0.19)
- c2_yolox: h_angle_deg +6.37 (mean abs 14.86), h_len_px +304.39 (mean abs 304.39), n_dets +10.25 (mean abs 10.25)

## Failure modes

- null: no answer 0; worst xy errors: 2234-r1_0b_approach1 0.00 mm, 2239-r1_0b_approach1 0.00 mm, 2239-r2_0b_approach1 0.00 mm
- goal_image: no answer 0; worst xy errors: 0022-r2_1_approach1 15.28 mm, 0022-r3_1_approach1 7.94 mm, 0020-r1_1_approach1 7.27 mm
- michal_edge: no answer 5 ({'ValueError: cam1 frame is 960x600, the calibration is for 1920x1200': 5}); worst xy errors: 2239-r2_0b_approach1 15.16 mm, 2239-r1_0b_approach1 13.66 mm, 2234-r1_0b_approach1 12.57 mm
- c1: no answer 0; worst xy errors: 2234-r1_0b_approach1 6.97 mm, 0022-r1_1_approach1 6.62 mm, 2239-r2_0b_approach1 6.61 mm
- c2_yolox: no answer 0; worst xy errors: 0022-r3_1_approach1 223.42 mm, 0020-r1_1_approach1 49.11 mm, 0022-r2_1_approach1 34.90 mm

## Plots

![hist_null.png](hist_null.png)

![scatter_null.png](scatter_null.png)

![hist_goal_image.png](hist_goal_image.png)

![scatter_goal_image.png](scatter_goal_image.png)

![hist_michal_edge.png](hist_michal_edge.png)

![scatter_michal_edge.png](scatter_michal_edge.png)

![hist_c1.png](hist_c1.png)

![scatter_c1.png](scatter_c1.png)

![hist_c2_yolox.png](hist_c2_yolox.png)

![scatter_c2_yolox.png](scatter_c2_yolox.png)

Per-sample results: `results.jsonl`.

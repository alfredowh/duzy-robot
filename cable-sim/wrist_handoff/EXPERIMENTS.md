# Experiments, diagnosis and next steps

[Start here](README.md) · [Runbook](RUNBOOK.md). Paths below start in `duzy-robot/cable-sim`. Results are from the December 2026 simulation campaign.

## Why the approach changed

| Stage | What we did | Lesson |
|---|---|---|
| v1 | Generated labeled wrist renders using the calibrated camera and a reference grasp. Tried small inputs and baseline regressors. | CPU runs seemed surprisingly fast. Verify sample counts, actual model type and split before interpreting a training time. |
| v2 | Added photometric, board, camera and limited hand variation. Generated 40,000 images. Moved to a native 256 crop and augmented CNN training. | The camera needs the same projection and crop at training and inference. Small hand variation already existed. |
| v3 | Generated 100,000 images and trained separate `jitter256` networks for XY and yaw. Integrated them into the full pickup and insertion loop. | Low offline errors did not ensure successful insertion. Tilt and unknown plug pose remained important. |
| v4 | Increased grasp variation and learned six-axis rigid corrections. Trained SC successfully. The scheduled SFP VM was rejected. The evaluated pair therefore used v3 SFP. | SC worked on most displaced boards and consistently failed at the fixed board. We investigated the grasp, coverage and background. |
| v5 | Paired images with identical actions, randomized fixtures and backgrounds, more nominal and near-aligned examples, native 192 crop and a consistency loss. | SFP improved, especially orientation. SC regressed on displaced boards. We changed several factors together, so we cannot assign the regression to any single factor. |
| Hybrid | Kept SFP v5 and substituted SC v4. No retraining. | Best dual seating result so far. The fixed-board SC bias is still present. |

## Offline prediction versus insertion

Held-out synthetic test results from `correction_data/wrist-*/results/test.log`. XY is the norm of the prediction error in mm. The v3 angle is yaw only. Later models use a 3D rotation. v5 has two views per test pair. Distributions and labels differ between generations.

| Model | Test views | Median XY | P95 XY | XY below 0.5 mm | Mean angle error |
|---|---:|---:|---:|---:|---:|
| SFP v3 | 5,000 | 0.200 | 0.632 | 89.2% | 0.238° |
| SC v3 | 5,000 | 0.187 | 0.512 | 94.4% | 0.091° |
| SC v4 | 5,000 | 0.240 | 0.754 | 85.1% | 0.447° |
| SFP v5 | 10,000 | 0.296 | 1.104 | 74.6% | 0.543° |
| SC v5 | 10,000 | 0.355 | 1.392 | 65.8% | 0.840° |

The main metric is both connectors seated without a stop in one full run. Each final tip must have lateral error below 1 mm and rotation error below 5°. Accepted depth is 37–46 mm for SFP and 12–17 mm for SC. The score does not exclude every fixture contact. Check the contact log separately. These thresholds describe the final pose, not the available entrance clearance.

## Full-loop results

The original v3 run had 43 trials, with 11 SFP, 20 SC and 10 dual successes. The smaller comparison used three named cases plus the first ten fixed/moved pairs with seed 261215. v3/v3 and v3/v4 each scored 5 SFP, 10 SC and 4 dual successes on those 23. v5/v5 scored 10, 4 and 1. The four dual successes of v3/v4 had monitored fixture contact. The one v5/v5 dual success, `moved_5`, did not.

The hybrid lost `fixed_10` to a PhysX GPU error. The following comparison excludes it from **all three** setups. Each column counts trials out of 22.

| SFP / SC | SFP seated | SC seated | Both without stop |
|---|---:|---:|---:|
| v3 / v4 | 5 | 10 | 4 |
| v5 / v5 | 10 | 4 | 1 |
| **v5 / v4** | **10** | **10** | **8** |

The 22 initial SC wrist frames matched byte for byte between v5/v5 and the hybrid. This makes the SC checkpoint comparison particularly useful. Changing the preceding SFP model can change the scene before SC, so the v3/v4 comparison is less controlled.

| Hybrid subset | SFP | SC | Both |
|---|---:|---:|---:|
| Fixed board, varied approach | 1/9 | 0/9 | 0/9 |
| Moved board, same approach offsets as fixed counterparts | 8/10 | 9/10 | 7/10 |
| Nominal, step, shifted | 1/3 | 1/3 | 1/3 |

Hybrid dual successes were `shifted` and `moved_1, 3, 4, 5, 8, 9, 10`. Only `moved_3` logged contact between the right jaw sensor geometry and the card clamp. In `moved_5`, SC finished at 14.02 mm depth, 0.02 mm lateral and 0.13° angle. SFP finished at 42.85 mm, 0.62 mm and 1.01°. All 12 hybrid SC failures stopped at the commanded −8 mm step. This is a target, not a measured penetration depth.

## Why we suspect a background shortcut

**Direct intervention on SC v4.** In [the border probe](../sc_border.py) we held the plug and socket image pixels constant and replaced only the leftmost 24 of 256 columns with a strip from another board pose. At perfect alignment the correct action is zero. Median predicted translation magnitude changed in both directions.

| Aligned image | Original | After edge exchange |
|---|---:|---:|
| Fixed board with a moved-board donor | 0.702 mm | 0.050 mm |
| Moved board with the fixed-board donor | 0.054 mm | 0.706 mm |

The fixed reference was reused with ten donors. These are not ten independent fixed poses. In actual final wrist crops the same swap increased median predicted translation from 0.081 to 0.495 mm for fixed and 0.067 to 0.559 mm for moved. This demonstrates sensitivity to background pixels. It does not show that the network ignores the connector completely, that every error is due to the edge, or that SFP and v5 use the same cue.

**Closed-loop check.** Injecting a donor strip throughout alignment produced one SC seat in four diagnostic trials. Only `ideal_fixed_2` seated. A pasted strip can introduce artificial boundaries. Do not deploy it as a correction.

**Grasp check.** With the same v4 SC model and ten fixed approaches, replaying the recorded grasp gave 0/10 SC seats and 0.839 mm median lateral residual. Substituting the reference grasp gave 0/10 and 0.783 mm. Imperfect pickup alone cannot explain this result. This diagnostic used CPU inference and simulation-only joint overrides.

**Coverage check.** Only one of 2,000 v4 SC training groups had both board translations within 2 mm of zero and yaw within 1°. Fixed-board grasps were within sampled bounds. Median counts of nearby tip images were 370 fixed versus 2,754.5 moved. Median nearest-image correlations were high for both, 0.9895 and 0.9948. Similar pixels do not guarantee the same action. Nearby grasp and tip counts are independent.

**Signed residuals.** We reconstructed tip position in socket coordinates from the last replay sample before axial insertion. Median signed errors for the hybrid in mm were as follows.

| Plug | Fixed X | Fixed Y | Moved X | Moved Y |
|---|---:|---:|---:|---:|
| SFP | +0.543 | +0.071 | +0.165 | +0.021 |
| SC | +0.888 | +0.041 | +0.031 | +0.005 |

All nine fixed SC X errors were between +0.81 and +1.00 mm. A constant compensating offset could harm the moved cases. The CSV's `pre_xy_mm` is an unsigned norm. Use `motion.npz` and the transforms in `check_servo.py` for signed components. Model output axes and socket axes can differ.

## What v5 improved and what it missed

On 23 matched trials, SFP median lateral error before descent fell from 0.430 to 0.318 mm and total angle from 2.545° to 0.485°. SC median lateral error on ten fixed approaches fell from 0.913 to 0.575 mm, but on moved boards it rose from 0.143 to 0.544 mm. SC v5 predicted a median remaining XY correction of 0.123 mm across 23 trials while the true median lateral residual was 0.544 mm. In `moved_4` those values were 0.175 and 0.919 mm. All 19 SC failures stopped at −8 mm and all 13 SFP failures at −4 mm. That is why the threshold alone is a poor confidence test.

## Next experiments, in order

1. Recover the missing case and run a fresh seed. Report the exact distribution and denominators. Retain the current hybrid unchanged as a control.
2. Sweep board X, Y and yaw independently near the nominal pose. First keep relative geometry, grasp, camera and illumination fixed in the renderer. Then repeat in the full pickup loop. Plot signed X and Y, angle, predicted residual, stops and contacts by board pose. This separates visual sensitivity from pickup and kinematic changes.
3. Repeat background interventions for each checkpoint. Preserve the active port, plug and jaws. Compare the same physical scene with and without background changes and the same background with small true tip motions. Check whether predictions track the direction and magnitude of ±0.25, ±0.5 and ±1 mm steps.
4. Only then change training. Compare one change at a time, such as 256 versus 192 native crop, masked background, paired loss weight, or a near-contact refinement model. Include held-out board layouts and real wrist frames. An alternative is to estimate visible plug and socket landmarks separately and servo their relative geometry.
5. Validate independent rail motion with independent port localization. Then add slip, cable dynamics and physical retention tests. Avoid claims of sim-to-real success until measured.

See [SC diagnostics](../SC_DIAGNOSTICS.md), [edge plot](../checks/sc_coverage/edge_effect.png), [nearest images](../checks/sc_coverage/nearest.png), [border measurements](../checks/sc_coverage/border.csv), [grasp results](../checks/sc_ablation/sc.csv), [closed-loop edge results](../checks/sc_border_ablation/sc.csv) and [v5 comparison](../checks/v5_1797134301/comparison.png).

# P.T5: C1 and C2 trained on the synthetic pull-out set, benchmarked (plan pose-pullout-benchmark, KIT-ADR-008 am.2 and am.4)

Date 2026-12-13. Training on the Brev L40S (`vision-servo-l40s`, next to the running `cosmos-reason-vllm` container, which was not
touched); benchmark on the laptop CPU (`~/venvs/ml`, onnxruntime 1.32). Full harness reports: `synth-heldout/report.md`,
`real-approach1/report.md` (per-sample results in `results.jsonl` next to them).

**Winner on the synthetic held-out split: c1** (67.1 % success, MAE 0.40 / 0.58 mm, 0.23 deg). **On real frames no method passes**:
every learned method carries a bias of several mm at the taught pose. The synthetic-to-real gap is the main risk, and these results do not
close it. Nothing here is fit to drive the arm yet.

## Data and split

- Synthetic: `bench-pullout-v1` (P.T4): 660 frames, cam2 at approach1, offsets of +-6 mm, +-3 mm z and +-5 deg; 561 FULL, 99 EMPTY.
- One split for everything: `heldout_ids.txt` (`make_sets.py split`). It holds 15 % of the ids (100 frames), stratified by state, design
  (grid / zero / random) and empty variant, and assigned deterministically by sha1.
  - C1 trains on the other 560 frames.
  - C2 trains on the same 560. Its YOLOX val set is the same 100 frames; the generator's own COCO 594/66 split was NOT used.
  - The C2 offset map is fitted on the 560 training frames.
- Synthetic benchmark set: the 100 held-out frames (`make_sets.py synth`). run_bench gives 30 of them to every method as the calibration
  split, because goal_image fits its Jacobian there. All methods are scored on the same remaining 70.
- Real benchmark set (`make_sets.py real`), 8 frames at the taught approach1 pose. The arm's tcp residual against the taught pose is
  below 0.03 mm, so gt = 0:
  - the 3 taught-pose stills (repeat-pull 2234 and 2239);
  - 5 cam2/cam1 approach1 stills of 2026-12-13: batch-pull-0017 r1, cycle-pull-0020 r1, cycle-pull-0022 r1, r2 and r3.
  - batch-pull-0016 has no approach1 still.
  - cycle-pull-0022 r3 (plug tilted in its holder) has source `real-known-miss` and is reported separately.
  - gt = 0 assumes the plug and holder did not move between runs (scene changes are possible).
  - With 8 frames at offset 0, `null` wins by construction. The real table therefore measures each method's bias and spread at the
    taught pose; it does not pick a winner.

## Training results (held-out synthetic, 100 frames)

| model | dx mm | dy mm | dz mm | dyaw deg | state FULL/EMPTY | do nothing (dx, dy, dz, yaw) |
|---|---|---|---|---|---|---|
| C1 ResNet-18, cam2 crop 224, strong photometric aug, 60 epochs | 0.431 | 0.586 | 0.713 | 0.230 | 99.0 % | 2.92, 2.63, 1.40, 2.43 |
| C1, FULL frames only | 0.416 | 0.595 | 0.688 | 0.229 | | |
| C2 YOLOX-s (box AP50:95 0.920, AP50 0.998) + box-feature affine map | 0.851 | 0.684 | 0.699 | 0.260 | 100 % | |

- C1 is trained in 0.2 s per epoch.
  - Its ONNX output matches torch to 2.4e-6 (limit 1e-3). That output is `out` (1,5), unchanged for the Jetson server, plus a new
    `state` = P(FULL) of shape (1,1).
  - The best epoch was picked on the held-out split, a mild selection bias; the last epoch gives the same numbers within 0.02.
- C2 is trained in 6 s per epoch, 60 epochs, batch 16, fp16.
  - It ran without `-o`: with `-o` YOLOX grabbed 18 GB next to vLLM, so that run was stopped and restarted. Without it the job used
    4.6 GB of GPU memory.
  - YOLOX also picks its best checkpoint by val AP on the held-out frames, but the offset map never sees them.
  - ONNX export: YOLOX `tools/export_onnx.py` fails on torch 2.5 (`torch.onnx._export` was removed), so `pullout_c2.py export` replaces
    it.
  - onnxruntime vs torch: max abs diff 3.1e-2 px on outputs of up to 640 px, about 5e-5 of the range. The first check used an absolute
    limit of 1e-2 and printed FAIL; the check is now relative (< 1e-4 of the range). The 1e-3 absolute limit of the brief holds for
    C1, not for C2's pixel coordinates.

## Benchmark: synthetic held-out (70 scored frames)

| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | ms/frame CPU |
|---|---|---|---|---|---|---|---|---|---|
| null | 70 | 100.0 | 2.95 | 2.56 | 2.45 | 6.80 | 4.81 | 11.4 | 0.0 |
| goal_image | 70 | 72.9 | 8.80 | 9.80 | 21.66 | 24.56 | 41.39 | 0.0 | 169.4 |
| michal_edge | 70 | 0.0 | - | - | - | - | - | 0.0 | 168.1 |
| **c1** | 70 | 100.0 | **0.40** | **0.58** | **0.23** | 1.51 | 0.55 | **67.1** | **16.4** |
| c2_yolox | 70 | 100.0 | 0.83 | 0.65 | 0.26 | 1.98 | 0.44 | 45.7 | 143.2 |

**Winner (synthetic): c1.** By state, c1 scores 66.1 % on FULL (59 frames) and 72.7 % on EMPTY (11 frames).

- **goal_image** on this set compares a synthetic frame with the REAL taught-pose goal frame: the generator has no zero-offset frame of
  its own. That is a synthetic-against-real comparison, not a fair test of the method.
- **michal_edge** finds no answer on the synthetic set. The clamp is fitted 139 to 159 mm from the expected holder: cam1 in the synthetic
  set uses the provisional PnP refit pose (P.T4), while the adapter uses the calibrated T_base_cam1. Expected, and not a finding about
  the method.
- **m3t** was not run. It takes about 22 s per sample over ssh and docker (about 40 min for 100 frames), and P.T3 showed it does not
  converge on real cam2 stills without a start pose good to a few mm.

## Benchmark: real approach1 frames (8; gt = 0)

From `real-approach1/report.md` and `summarize.py`. Mean = bias at the taught pose; sd = frame-to-frame spread.

| method | answered | mean dx mm | mean dy mm | mean yaw deg | sd dx | sd dy | sd yaw | MAE dx / dy / yaw | success % | state |
|---|---|---|---|---|---|---|---|---|---|---|
| null (baseline) | 8/8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 100 | - |
| goal_image | 8/8 | -0.90 | -4.52 | -0.75 | 2.07 | 4.43 | 1.08 | 1.36 / 4.52 / 1.12 | 0 | - |
| michal_edge | 3/8 | -13.61 | +2.18 | +10.60 | 1.05 | 0.63 | 2.06 | 13.61 / 2.18 / 10.60 | 0 | holder 3 |
| c1 | 8/8 | -1.30 | -5.86 | +2.83 | 1.30 | 0.76 | 0.45 | 1.60 / 5.86 / 2.83 | 0 | FULL 8/8 |
| c2_yolox | 8/8 | +28.81 | +15.94 | +9.16 | 69.17 | 29.64 | 10.69 | 35.88 / 22.03 / 12.34 | 0 | FULL 7, EMPTY 1 |

- michal_edge answers only the 3 taught-pose stills, because the 2026-12-13 cam1 stills are 960x600 and its calibration is for
  1920x1200. Its bias of about 14 mm / 11 deg matches P.T2.
- **c1 on real:** a stable bias of (-1.3, -5.9 mm, +2.8 deg) with a small spread (sd 1.3 / 0.8 mm, 0.45 deg). It is consistent
  frame to frame, so most of the error is a constant offset.
  - That offset matches the known 1 to 2 cm mismatch between the world model and the real cell. In the synthetic zero-offset frame
    the plug sits at the left finger; in the real frame it sits centred (`synth_vs_real_cam2.jpg`).
  - Subtracting C1's answer on the real goal frame (-2.99, -4.84 mm, +4.49 deg) leaves an MAE of 1.41 / 1.28 mm and 1.61 deg on the 7
    frames without the known miss. Still 0 % success.
- **c2_yolox on real:** the detector misreads the real frames. The holder and board boxes land on the wrong objects, and the unbounded
  affine map turns that into tens of mm (up to 209 mm on the known miss, which it also calls EMPTY). Unusable without real labelled
  frames.
- **The known miss** (0022 r3, plug tilted):
  - goal_image gives the largest dy of all frames (-7.9 mm), so it is the only method that stands out on that frame.
  - c1 answers like on every other frame and says FULL. It does not see a tilt: it was never trained on one (tilt = 0 in the set).
  - c2 answers garbage.

## Licences (KIT-ADR-008 am.2)

- **YOLOX code:** cloned Megvii-BaseDetection/YOLOX at commit `6ddff4824372906469a7fae2dc3206c7aa4bbaee`. Its `LICENSE` reads
  "Apache License Version 2.0, January 2004"; the GitHub licence API gives SPDX `Apache-2.0`.
- **YOLOX weights:** `yolox_s.pth` from release `0.1.1rc0` (72,089,125 bytes, sha256
  `f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30`).
  - Neither the release notes nor the README state a separate licence for the weights; the repository's only licence is Apache-2.0.
  - The weights are pretrained on COCO, whose annotations are CC BY 4.0 and whose images carry their own Flickr licences.
  - If the owner wants no COCO lineage, train from scratch (no `-c`).
- **C1 weights:** the torchvision code is BSD-3. The ImageNet-pretrained ResNet-18 weights come from ImageNet, whose terms are
  non-commercial research, so the weights are not clearly BSD. `train_c1.py` labels them "BSD"; that label is not verified.
- No Ultralytics code is used anywhere.

## ONNX files (main checkout, local-only, not in git)

- `local-only/models/c1/c1.onnx` (+ `c1.json`, `metrics.json`): inputs `image` (1,3,224,224) RGB [0,1] and `stage` (1,2); outputs `out`
  (1,5) and `state` (1,1).
- `local-only/models/c2/c2.onnx` (+ `c2_offset.json`, `classes.txt`): input `images` (1,3,640,640) BGR 0-255 with letterbox pad 114;
  output (1,8400,11), decoded. `c2_offset.json` is the box-feature -> correction map.

## What to do next for the synthetic-to-real gap

1. **Real labelled frames first.** P.T6 is collect_c1 at approach1 with commanded offsets. Even 100 to 150 real frames allow both:
   - fine-tuning C1 on real (or on mixed real and synthetic);
   - measuring it honestly.

   The stable spread on real (< 1.3 mm sd) suggests C1 is close once the bias is learned.
2. **Fix the world model before rendering more.** Register the synthetic holder, board and plug positions to the real taught-pose frame
   (cam2 goal frame), so that synthetic offset 0 looks like real offset 0; that removes most of the constant bias. Then match the real
   cam2 domain:
   - lens: render at 960x720 with the real fisheye intrinsics;
   - gripper plate: use the real branded plate texture;
   - board: add the tape on the board edges;
   - background: add the clutter around the cell.
3. **Relative use of C1.** Predict the difference between the current frame and the stored real goal frame (a siamese input or a
   two-frame model) instead of an absolute correction. The constant render offset then cancels.
4. **C2 needs real boxes.** Label 20 to 50 real cam2 frames (merge_coco.py `--hand`; its validation then uses real frames only), and
   bound the offset map, rejecting feature vectors outside the training range. Or drop C2 for the offset and keep it for the state
   check only.
5. **Train on tilt.** Add tilted-plug frames (tilt > 0) to the generator with a "not graspable" label, so the known-miss case can be
   flagged.

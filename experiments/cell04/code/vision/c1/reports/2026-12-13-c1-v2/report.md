# C1 v2: cam2 offset regressor retrained with Cosmos Transfer and real frames (KIT-ADR-010 am.5 / am.8), 2026-12-13

**Result in one line: the real-frame bias does NOT drop below 1 mm in any meaningful sense.** The synth+Cosmos+real model shows a mean
signed error near 0 on the held-out real frames, but only because it answers about 0 for every real frame: its slope on the real ±2 mm probe
offsets is about 0. It scores the same as "do nothing" (the null row). The other two variants keep a bias of several mm and do not follow
the real offsets either. None of the three is fit to drive the arm, and none replaces `local-only/models/c1/c1.onnx`.

## What was trained (Brev `vision-cosmos-a100`, A100-SXM4-80GB)

`train_c1.py` (ResNet-18, cam2 top-half crop 224 x 224, strong photometric augmentation, 60 epochs, batch 32, lr 3e-4, ImageNet init), the
P.T5 recipe of v1. Each variant was trained with seeds 0, 1 and 2. The best epoch was picked on the synthetic held-out split, never on real
frames.

| variant | training data | samples |
|---|---|---|
| v2-synth | bench-pullout-synth-v1 (Isaac Sim), 560 frames outside `heldout_ids.txt` | 560 |
| v2-synth-cosmos | + bench-pullout-synth-v1-cosmos cam2 (Cosmos Transfer of the same 660 frames, same labels; the same 100 ids held out) | 1120 |
| v2-synth-cosmos-real | + 10 real approach1 frames (`c1-real-v1-train`), each repeated 30 times (`--oversample-c1 30`) | 1420 |

Real labels (`build_real_c1.py`): `geometry.correction(still tcp_pose, taught approach1 tcp_pose)`. So the Jacobian probe frames carry the
offset the arm really reached (for example -2.03 / +2.04 mm), not the nominal ±2 mm. Assumption: the plug and holder did not move between
runs. Only approach1 (stage grasp) frames qualify; the pull-out probe of adaptive-0056 and the put-back frames are at other poses, which C1
has no stage for. The split is by whole run:
- training (10 frames, all with gt about 0): the teach-run goal frame, repeat-pull 2234 r1, 2239 r1 and r2, batch-pull 0017 r1, cycle-pull
  0020 r1, 0022 r1 and r2, 0033 r1 and r2;
- held out (9 frames): adaptive-0051 (jacref, the four ±2 mm probes px / mx / py / my, i0, and i1 at +1.05 mm), adaptive-0104 i0 and
  cycle-pull-0038 r1;
- known miss (1 frame, cycle-pull-0022 r3, plug tilted in the holder): in neither set.
- The only real frames with non-zero offsets are the 0051 probes, and they are held out. **So the real training data can only teach "real
  frame -> 0".** That is exactly what the +real variant learned.

Check that the probe frames show the offset (phase correlation of the cam2 top half against 0051 jacref, full resolution 960 x 720):
- mx: -3.65 px in x; py: +3.80 px in y; my: -3.33 px in y. The signs are opposite as expected, about 1.8 px per mm.
- px: weak peak (0.08). The cable swung between the frames, and a hand is in jacref.
- i1: -1.60 px in x for +1.05 mm.

So the frames are live, not stale, and the eval CAN measure the response. Note the scale: 3.5 px at 960 px width is about 0.8 px in C1's
224 px wide input (x is squeezed 4.3 times, y 1.6 times). A ±2 mm real offset in x is a sub-pixel change for the network.

## Results (mean +- sd over 3 seeds; `eval_c1.md` / `eval_c1.json` hold every model and every frame)

Error = prediction - gt (mm, deg). bias = mean error; "sd dx / dy" = frame-to-frame spread; slope = least-squares slope of the prediction on
gt (1 = follows the offset, 0 = ignores it; only where gt has spread). `null` = always predict 0. `v1` = the deployed `c1.onnx` (P.T5).

### Real, held out (9 frames: 0051 x 7, 0104 x 1, 0038 x 1; 5 of them at gt 0, four probes at about ±2 mm, one at +1.05 mm)

| model | MAE dx | MAE dy | MAE yaw | bias dx | bias dy | bias yaw | slope dx | slope dy |
|---|---|---|---|---|---|---|---|---|
| null (do nothing) | 0.57 | 0.46 | 0.02 | -0.12 | 0.00 | +0.01 | 0 | 0 |
| v1 (deployed) | 2.57 | 5.93 | 3.24 | -2.57 | -5.93 | +3.24 | -0.04 | +0.11 |
| v2-synth | 2.34 +- 0.18 | 4.39 +- 0.69 | 3.43 +- 0.42 | -2.29 +- 0.22 | -4.39 +- 0.69 | +3.43 +- 0.42 | -0.13 +- 0.06 | +0.19 +- 0.03 |
| v2-synth-cosmos | 3.96 +- 0.63 | 3.89 +- 1.00 | 2.55 +- 0.39 | -3.96 +- 0.63 | -3.89 +- 1.00 | +2.55 +- 0.39 | -0.06 +- 0.04 | +0.24 +- 0.02 |
| v2-synth-cosmos-real | 0.60 +- 0.01 | 0.47 +- 0.01 | 0.04 +- 0.01 | -0.15 +- 0.02 | -0.02 +- 0.03 | +0.04 +- 0.01 | 0.00 +- 0.00 | +0.01 +- 0.01 |

### Real, training-side frames (10, all gt about 0; in-sample for the +real variant only)

| model | bias dx | bias dy | bias yaw | sd dx / dy |
|---|---|---|---|---|
| v1 | -1.70 | -6.10 | +2.84 | 1.17 / 1.03 |
| v2-synth | -1.31 +- 0.37 | -5.09 +- 0.70 | +2.68 +- 0.45 | 1.10 / 0.87 |
| v2-synth-cosmos | -2.70 +- 0.34 | -4.26 +- 0.72 | +1.80 +- 0.20 | 1.37 / 1.05 |
| v2-synth-cosmos-real | -0.02 +- 0.02 (in-sample) | -0.01 +- 0.02 | +0.02 | 0.01 / 0.01 |

The brief's v1 bias of -1.3 / -5.9 mm came from the 8 P.T5 frames; most of them are now training-side frames here, where v1 shows
-1.70 / -6.10. On the 9 held-out frames v1 shows -2.57 / -5.93. Same model, different frames: the dy bias is stable, while dx moves by about
1 mm from run to run.

### Synthetic held out (100 frames of `heldout_ids.txt`; regression check) and their Cosmos copies (same 100 ids)

| model | synth MAE dx / dy / yaw | synth slope dx / dy | Cosmos MAE dx / dy / yaw | Cosmos slope dx / dy |
|---|---|---|---|---|
| null | 2.92 / 2.63 / 2.43 | 0 / 0 | 2.92 / 2.63 / 2.43 | 0 / 0 |
| v1 | 0.43 / 0.59 / 0.23 | 0.97 / 0.91 | 1.24 / 1.60 / 1.01 | 0.67 / 0.61 |
| v2-synth | 0.42 / 0.58 / 0.28 | 0.97 / 0.91 | 1.24 / 1.42 / 0.88 | 0.66 / 0.64 |
| v2-synth-cosmos | 0.48 / 0.61 / 0.28 | 0.94 / 0.89 | 0.61 / 0.65 / 0.29 | 0.92 / 0.87 |
| v2-synth-cosmos-real | 0.46 / 0.56 / 0.28 | 0.96 / 0.92 | 0.59 / 0.62 / 0.28 | 0.94 / 0.90 |

(seed sd <= 0.02 mm on every synthetic MAE.)

## What the numbers say

1. **Synthetic performance did not regress.** Every variant keeps about 0.4-0.5 mm / 0.6 mm / 0.3 deg on the synthetic held-out split and
   a slope above 0.9. v2-synth reproduces v1 (0.42 / 0.58 vs 0.43 / 0.59).
2. **Cosmos Transfer closes the gap to Cosmos-styled frames, not to real ones.** On the Cosmos copies of the held-out frames, adding the
   Cosmos set lifts the slope from 0.66 to 0.92 and halves the MAE. On real frames it does not help: the bias moves (dx worse, -2.3 ->
   -4.0 mm; dy slightly better, -4.4 -> -3.9 mm) and the slope stays near 0. So the Cosmos frames are a different domain from both the
   render and the real camera, and learning it does not transfer to real.
3. **No variant follows a real offset.** On the 0051 probes the predictions of v1, v2-synth and v2-synth-cosmos differ by a few tenths of
   a mm between +2 and -2 mm, sometimes with the wrong sign (dx slope -0.04 to -0.13). That holds although the frames visibly shift (see the
   phase correlation above). The learned features do not transfer from synthetic to real at all, so subtracting a constant bias would not
   rescue them either: the result would be "predict 0" with extra noise.
4. **The +real variant: bias about 0, but no information.** Its held-out MAE (0.60 / 0.47 mm) equals the null row (0.57 / 0.46). Its
   slope is 0.00 +- 0.00, and on every real frame it outputs within 0.15 mm of 0, including the ±2 mm probes. Ten real frames at gt 0,
   oversampled 30 times, taught it "real-looking frame -> 0". **Its bias is below 1 mm only in this degenerate sense.** It is not a model
   of the real offset, and it would never correct a real error.
5. Known miss (0022 r3, plug tilted): v1 and v2-synth say dy -4.7 to -5.7 mm (their usual bias), +real says 0. None flags the tilt.

**So: the bias did not drop below 1 mm in a way that matters.** The +real model's mean error is about 0 because it answers 0, and on the
held-out real frames it is no better than not moving.

## What would fix it (for the owner)

- **Real frames with non-zero known offsets in training.** This is collect_c1 at approach1, P.T6: 100-150 frames at ±6 mm / ±5 deg,
  about 20-25 min with someone at the E-stop. The adaptive rounds' Jacobian probes give 4 per round. The data we have can only teach "0".
  The +real pipeline (`build_real_c1.py`, `--format auto --oversample-c1`) takes such a folder as it is. Then split by run and check the
  slope, not only the bias.
- **Input resolution in x.** The 960 px cam2 width is squeezed to 224, so a 2 mm real offset (about 3.6 px) becomes about 0.8 px. A crop
  around the holder or plug region at higher resolution, instead of the full-width top half, would give the network 4 times more signal
  per mm. This changes preprocess.py and therefore the Jetson server; it is a design decision for the owner.
- **Relative use** (P.T5 item 3): feed the current frame together with the real goal frame. The scene's constant offset then cancels, and
  real frames at gt 0 become useful pairs.

## Exported models (main checkout, `local-only/models/c1/`, not in git; the live `c1.onnx` is unchanged)

One per variant, the seed picked by synthetic held-out MAE (never by real frames). Each comes with a sidecar whose `"onnx"` field names
its own file, and carries `"status": "NOT FOR DEPLOYMENT"`.

| file | variant | seed | sha256 (first 16) | ONNX vs torch max abs diff |
|---|---|---|---|---|
| `c1-v2-synth.onnx` (+ `.json`, `.metrics.json`) | synth | 1 | 82c51c8ad035ad70 | 1.4e-6 |
| `c1-v2-synth-cosmos.onnx` | synth + Cosmos | 1 | 14c9c16caa4cd1e2 | 1.4e-6 |
| `c1-v2-synth-cosmos-real.onnx` | synth + Cosmos + real | 0 | 8fa514a979e1fd78 | 9.5e-7 |

All nine models passed the onnxruntime check (max abs diff 0.95e-6 to 2.4e-6, limit 1e-3). The unit tests ran on the A100 before
training (`test_train_c1`, 6 tests, OK). The models and logs of all nine runs stay on the A100 in `~/c1/out/`.

## Reproduce

```
# PC (worktree): real frames -> C1 folders
~/venvs/cell/bin/python code/vision/c1/build_real_c1.py --out local-only/datasets/c1-real-v1
# stage to the A100 ~/c1/: code/c1 (this folder), data/{bench-pullout-synth-v1, bench-pullout-synth-v1-cosmos} (bench_labels.jsonl + cam2/),
# data/c1-real-v1-{train,heldout,knownmiss}, data/heldout_ids.txt (bench/pullout/reports/2026-12-13-pt5), data/c1-v1/ (c1.onnx + c1.json)
rsync -aL -e "ssh -F ~/.brev/ssh_config" <stage>/ vision-cosmos-a100:c1/
# A100, in tmux
bash ~/c1/setup.sh                  # = code/vision/c1/setup_a100.sh (uv venv; torch reused from ~/finetune/venv; onnx, onnxruntime; unit tests)
bash ~/c1/code/c1/run_c1_v2_a100.sh # 3 variants x 3 seeds, then eval_c1.py -> out/eval, DONE-c1v2 rc=N (7 min in all on the A100)
```
Run time (file timestamps, 2026-12-13 UTC): setup 01:56:01, first model 01:56:32, ninth model 02:02:51, eval 02:03:17; 30 to 60 s per training run.

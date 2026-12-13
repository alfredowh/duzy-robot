# Wrist model on the real cell

Two GUI tools for the UF850 cell. Neither tool inserts a connector. Keep a person at the emergency stop. STOP (button or space bar) stops the arm.

| Tool | Use |
|---|---|
| `bias_check.py` | Measure the static bias of the wrist model with known ground truth. Do this first. |
| `align.py` | Free drive with jaws open at 2 cm, close the jaws on a button, guide the connector near its port, then wrist alignment only. |

## Install (robot laptop)

Only [uv](https://docs.astral.sh/uv/) is needed. Each tool declares its dependencies inline (PEP 723): the cell API 0.4.0 (the release the cells run, from github.com/corentinplumet/cell-api) with images, PyTorch, NumPy and OpenCV. The first `uv run` builds and caches the environment, which takes a few minutes because of PyTorch. Later runs start at once.

```bash
uv run cable-sim/real/align.py --plug SC
./cable-sim/real/align.py --plug SC          # the same, through the uv shebang
```

The tools read `ROBOT_IP` and `ROBOT_TOKEN` automatically from the nearest `.env` file in `cable-sim/real/` or a folder above it (the workspace `.env` works). Variables already exported in the shell take priority, then `--host` and `--token` override both. Use `--env-file PATH` for another file. `CELL_HOST` and `CELL_TOKEN` also work. The token is never printed.

Weights default to `cable-sim/correction_data/hybrid_v5_v4` (SFP v5 `relative192`, SC v4 `relative256`). Copy that folder to the laptop, or give `--weights DIR`.

## 1. Measure the bias

```bash
uv run cable-sim/real/bias_check.py --plug SC
```

1. Jaws open to 2 cm and free drive turns on. Put the connector between the jaws, then **Close jaws**.
2. Guide the connector about 3 mm into its port entry (`--entry-mm`), so the socket walls center it. Do not push it to the latch. Release the arm.
3. **Record entry**, then **Lift to 15 mm**. The arm moves straight up (base +Z, which is the socket axis). This pose A is the aligned reference.
4. **Run sweep**. The arm visits ±0.25, ±0.5 and ±1 mm along the model X and Y, and ±1° rotations, around A. The evaluation runs at the end.
5. Optional: put a dark object, a cable or a hand near the board edges in the view and click **Distractor capture**. Remove it and click **Clean capture**.

Results go to `cable-sim/real/runs/bias_<plug>_<time>/`: `rows.csv`, all frames, `summary.json` and `plot.png`. The verdict is PASS when, for X and Y, the expected residual after servoing is below 0.2 mm, the slope is 0.7–1.3, cross-talk is below 0.3, and a distractor moves the prediction less than 0.15 mm.

- **Residual after servo** is −intercept/slope. The loop stops where the prediction is zero, and this is the true correction that remains there.
- The ground truth does not depend on the grasp. For a measured TCP the true action is `inv(V) @ V_A` with `V = TCP @ inv(grip)`. Its only error source is how well the port entry centers the connector at step 2.

Evaluate a saved run again, optionally with other weights:

```bash
uv run cable-sim/real/bias_check.py --evaluate cable-sim/real/runs/bias_SC_... --weights OTHER_DIR
```

## 2. Align

```bash
uv run cable-sim/real/align.py --plug SC            # add --translation-only for the first tests
```

1. Jaws open to 2 cm (`--open-width 0.02`) and free drive turns on. Put the connector between the jaws, then **Close jaws** (`--force`, default 20 N).
2. Guide the connector to about 15 mm above its port, near its axis (training: 12–18 mm, a few mm and degrees). Keep the port in the orange box.
3. **Predict** shows the correction without motion. **One step** moves once. **Auto align** repeats until the prediction is below 0.2 mm and 0.22°. Free drive turns off before the first observation.
4. The arm holds the aligned pose. **Free drive** gives the arm back. **Open jaws** drops the part and needs a second click.

Limits per step are 3 mm and 2° with gain 0.8. The total motion from the first observed pose is limited to 5 mm and 4°. The tool also stops when a prediction is outside the training range. Moves are linear at 5 mm/s (`--speed`). Each step logs the frame, the prediction and the poses in `runs/align_<plug>_<time>/steps.jsonl`.

Converged means only that the model predicts zero. Use `bias_check.py` to learn how far that is from true alignment on the real cell.

## Classical servo (no training)

`classic_servo.py` replaces the CNN with template matching. The wrist camera moves with the hand. Thus the wrist image at the aligned pose is the same at every board position. Teach one reference image per plug, then move the arm until the port patches return to their reference positions.

1. **Teach** with `teach_classic.py`: close the jaws, guide the connector 3 mm into its port, **Record entry**, **Lift to 15 mm**, **Teach**, **Verify**. The arm makes 16 small probe moves around A (±1 mm in x, y, z, ±1° in rx, ry, ±2° in rz, and 4 diagonals). Pixels that do not move belong to the hand. The tool selects textured port patches and fits the image Jacobian (pixel shift per mm or degree). Check `reference_patches.png` in the output folder: green boxes must be on the port, card or adapter, not on the jaws or the cable.
2. **Align** with `align.py --classic DIR`, where DIR is the teach output folder. `bias_check.py --classic DIR` also works.

```bash
uv run cable-sim/real/teach_classic.py --plug SC                    # once per plug
uv run cable-sim/real/align.py --plug SC --classic cable-sim/real/runs/teach_SC_<time>
```

- Each patch is found by normalized cross-correlation, then refined to sub-pixel by ECC. 1 mm is about 2 px in the 1024 × 768 frame. A robust least-squares fit gives x, y, z and rz.
- The tool takes rx and ry from the measured TCP, not from the image. The board is level, so the axis at A is the same at every board position. In the image, tilt and translation look almost the same.
- With `--classic`, `align.py` uses gain 0.5, up to 12 steps, and stops when the lateral prediction is below 0.2 mm, z below 0.6 mm, rx and ry below 0.15° and rz below 0.6°. With gain 0.8 the loop can oscillate along the camera ray.
- The default ROI is the CNN crop. The real camera shows more of the board, so a larger `--roi` at teach time can make rz more accurate.
- Teach again after a change to the camera mount, the jaws, the fingertips or the light.

**Limitation:** the servo aligns the hand to the taught hand pose. A different grasp moves the plug in the jaws, and that error goes through to the result at 1:1. Most of the plug is hidden by the jaws in this view. The plug patch (`use_grasp`) is experimental and is off. On the stand-in it measured only 0.18 mm and −0.10 mm of shift for 1 mm grasp changes. Teach with the same grasp method that the run uses.

Offline closed-loop test on the stand-in (simulation, 12 trials per plug, starts ±2.5 mm, 13–17 mm, ±1° tilt, ±3° yaw). [Log](../checks/classic_servo.txt)

```bash
python cable-sim/real/test_classic.py --plug SC --trials 12 --seed 5
```

| Plug | Nominal grasp: lateral median / max | Grasp error 0.5 mm, 1–1.5°: median / max |
|---|---|---|
| SC | 0.155 / 0.297 mm (6/6 below 0.5 mm) | 0.417 / 0.501 mm |
| SFP | 0.145 / 0.154 mm (6/6 below 0.5 mm) | 0.446 / 0.558 mm |

All 24 trials converged in 3–6 steps at about 0.25 s per image. `bias_check.py --classic` on the stand-in gave PASS: slopes 0.997 and 0.973, residual after servo −0.011 and +0.028 mm. This used the same grasp for teach and check. No real-cell result exists yet.

## Conventions

`grips.json` holds the nominal grasp transform G for the repaired TCP, from `generate_corrections.py`. The cell API and the original wrist calibration use the controller TCP at (0, 0, 172) mm in flange axes. The tools use (−5, 0, 172) mm for the repaired TCP. They convert state reads and motion targets at the API boundary. This assumes the controller still uses its original TCP. `export_grips.py` writes it with the simulation environment. The model action is in `V = TCP @ inv(G)`: origin at the nominal tip, axes of the socket rim when aligned, +Z away from the socket. The command is `TCP @ inv(G) @ step(gain · a) @ G`, the same as `relative_servo.apply_relative`. `test_real_math.py` checks this against the simulation code.

## Offline tests

`sim_cell.py` replaces the cell with a rendered stand-in (current cell scene). It sends nothing. With the simulation environment:

```bash
python cable-sim/real/test_real_math.py
python cable-sim/real/align.py --sim-cell --headless --plug SC --script "c,p,a,q" --settle 0.1
python cable-sim/real/bias_check.py --sim-cell --headless --plug SC --script "c,e,l,w,v,q" --settle 0.1
```

Optional `--sim-start x y h rx ry rz` (tip offset from the port, mm and deg) and `--sim-grasp` (plug-in-hand error). Results on 13 Dec 2026 (hybrid weights):

| Case | `align.py` final true error | `bias_check.py` |
|---|---|---|
| SC, nominal grasp | 0.05 mm | PASS, residual −0.02/+0.04 mm |
| SC, grasp error 0.3/−0.4/0.5 mm, 1/−1.5/2° | 0.50 mm | WARN, residual X −0.43 mm |
| SFP, nominal grasp | 0.15 mm | WARN, X slope 0.68, residual −0.26 mm |
| SFP, grasp error | 0.31 mm, 1.3° | not run |

A plug that is rotated in the hand biases both models by a few tenths of a millimeter. Expect this on the real cell, and measure it with `bias_check.py` after each grasp.

# Pull-out pose benchmark (plan 2026-12-12-pose-pullout-benchmark, P.T1)

Compares pose methods for the pull-out look pose on one data format. Run with `~/venvs/cell/bin/python` (cv2, numpy, matplotlib, pyyaml).

- `dataset.py`: format and loaders (`c1`: collect_c1 / exported synthetic C1 folder, `synth`: raw Isaac Sim run, `taught-pose-real`: frames we have at the taught pose).
  Ground truth `gt` = tool-frame correction back to the taught pose (c1/geometry.py convention). Datasets go to `local-only/datasets/` (not synced).
- `method.py`: `Method` interface (`name`, `needs` of {cam1, cam2, goal, intrinsics}, `setup(ctx)`, `estimate(sample)` -> dict or None).
- `run_bench.py`: `python run_bench.py --dataset DIR --methods goal_image,null [--opt goal_image.jacobian=fit] [--out reports/NAME]` -> results.jsonl, report.md, PNG plots.
- `adapters/`: `goal_image.py` (servo/offset.py + Jacobian: measured file, else fitted on the calibration split, else nominal), `null.py` (always 0).
- Tests: `python -m pytest -q test_bench.py`. Reports: `reports/<dataset>/`.

Add a method: (1) `adapters/<name>.py` with a `Method` subclass (set `name`, `needs`) and `METHOD = <class>`; (2) implement `setup(ctx)` (ctx.calibration = labelled
samples held out of the scoring, ctx.options = `--opt <name>.<key>=<value>`, ctx.notes = lines for the report) and `estimate(sample)`; (3) run `--methods <name>`.

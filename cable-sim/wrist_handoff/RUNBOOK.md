# Reproduce the wrist servo work

[Start here](README.md) · [Results and diagnostics](EXPERIMENTS.md). Run commands on Michał's Ubuntu workstation. No cloud instance is needed for evaluation. This is a snapshot from 13 December 2026. Check actual disk, GPU and VM state before launching.

## Environment and weights

```bash
cd /home/michal/code/forgis_hackathon_2026/duzy-robot/cable-sim
export CORRECTION_SITE="$HOME/code/intel_hackathon_2026/sim-vla/.venv/lib/python3.12/site-packages"
export WEIGHTS="$PWD/correction_data/hybrid_v5_v4"
readlink -f correction_data
df -h /mnt/Data "$PWD"
nvidia-smi -L
sha256sum "$WEIGHTS"/*.pt
```

The Git root is `duzy-robot`. The workspace root above it also has instructions. The local `correction_data` symlink must resolve to `/mnt/Data/projects/forgis_hackathon_2026/datasets/correction_data`. A relative path printed by the generator can still refer to the data drive. Inspect the resolved path before moving or deleting anything. If the mount is missing, restore it first. `move_data.py --corrections-only` is for the old layout while jobs are idle. Do not move the current tree again.

| Hybrid file | SHA-256 |
|---|---|
| SFP_relative192.pt | `228b8e80de63cd8fe91fa5ad6e276b29c41b2d57adba41625732dc3450c9e3a8` |
| SC_relative256.pt | `173f4c6ee3573d119c15ea62f908b88c4337c0a77a8457928e0dd68054b8eebf` |

If the hybrid folder is missing, reconstruct it in a fresh directory. The loader selects `relative192` before `relative256` before `jitter256` for each connector. An extra SC v5 file silently changes the experiment.

```bash
export WEIGHTS="$(mktemp -d "$PWD/correction_data/hybrid_rebuilt_XXXXXXXX")"
cp correction_data/pair-1797131890-349148/results/SFP_relative192.pt \
   correction_data/pair-1797127003-398995/results/SC_relative256.pt "$WEIGHTS/"
sha256sum "$WEIGHTS"/*.pt
```

## Run the full sequence

Use a Python environment with OpenUSD, NumPy and SciPy for the outer runner and scoring. It starts `$HOME/isaacsim/python.sh` for each simulation. The site path above supplies the CNN dependencies. The previous chat could read logs and compute metrics locally but had no working NVIDIA driver at the last check. CPU inference alone does not remove Isaac Sim's GPU requirements.

```bash
out="/mnt/Data/projects/forgis_hackathon_2026/checks/hybrid_$(date +%s)"
python servo_trials.py "$out" --weights "$WEIGHTS" --device cuda \
    --seed 261215 --pairs 10 --jobs 1
```

This repeats all 23 cases. The original used three concurrent jobs. Start with one because one PhysX process died in that run. Concurrency as the cause is unconfirmed. Full reports are `$out/report.txt` and `$out/summary.csv`. For a **new** evaluation use the following command after the environment setup.

```bash
out="/mnt/Data/projects/forgis_hackathon_2026/checks/holdout_$(date +%s)"
python servo_trials.py "$out" --weights "$WEIGHTS" --device cuda \
    --seed 261218 --random-only --pairs 100 --jobs 1
```

This schedules **100 moved plus 100 fixed trials**. There is no moved-only option in the current runner. Use 50 pairs for 100 random trials total. Without `--random-only`, add nominal, step and shifted. The step uses +3 mm X, −2 mm Y and +2° yaw. Shifted adds board pose (+12 mm, −16 mm, +7°). Each pair shares approach errors within ±4 mm XY and ±3° yaw. Moved boards sample X ±20 mm, Y −30 to −18 mm and yaw ±9°. Default approach roll and pitch are zero. This is different from the broader training distribution.

### Recover the missing case only

The hybrid `fixed_10` process failed before final measurements. PhysX reported kernel launch failures, CUDA error 700 and failed pinned-memory allocations before the process was killed. A separate inotify warning is insufficient evidence of a full disk. Inspect the GPU and host memory before retrying. Keep the retry separate from the archived run.

```bash
retry="/mnt/Data/projects/forgis_hackathon_2026/checks/fixed_10_retry_$(date +%s)"
mkdir -p "$retry"
"$HOME/isaacsim/python.sh" insert_plugs.py --vision "$retry" --servo \
    --servo-device cuda --servo-weights "$WEIGHTS" \
    --board 0 0 0 --approach-error 2.21 1.93 0.1 > "$retry/sim.log" 2>&1
grep -E ' final:| skipped:|Contact at|contact pairs:' "$retry/sim.log"
python check_servo.py "$retry"
```

The runner can skip its entire summary if any trial lacks both final pose lines. The archived hybrid summary was rebuilt from the 22 complete logs with `servo_trials.summarize`. For partial runs, check `args.txt`, `exit.txt`, `sim.log`, `results.txt` and `motion.npz` per trial. Use the original seed, flags and weight hashes. Exclude incomplete cases explicitly and match trial IDs before comparing. A completed trial that hit a tracking limit counts as a failure. A simulator crash is missing data.

## Where to look

| Purpose | Location |
|---|---|
| Calibration, camera projections and scene | `../calibrations/`, `camera_config.py`, `sim_camera.py`, `cable_cell.usda`, `cable_station.usdc` |
| Grasp, control, scoring | `vision_run.py`, `insert_plugs.py`, `wrist_servo.py`, `relative_servo.py`, `check_servo.py`, `servo_trials.py` |
| Rendering and model | `generate_corrections.py`, `correction_kernel.py`, `wrist_layout.py`, `check_corrections.py`, `correction_model.py`, `predict_correction.py` |
| Diagnostics | [SC instructions](../SC_DIAGNOSTICS.md), `sc_coverage.py`, `sc_probe.py`, `sc_border.py`, `sc_ablation_report.py`, `sc_plot.py` |
| Original v3 | [43-case report](../checks/v3_gpu_1797120112/report.txt), `correction_data/wrist-1797117674-19640/results/` |
| v3 SFP + v4 SC | [23-case report](../checks/sc_v4_1797128725/trials/report.txt), [shifted replay](../checks/sc_v4_1797128725/shifted.mp4) |
| v5 both | [23-case report](../checks/v5_1797134301/report.txt), [dual success](../checks/v5_1797134301/moved_5.mp4), [SC failure](../checks/v5_1797134301/moved_4.mp4), [slow wrist view](../checks/v5_1797134301/sc_wrist.mp4) |
| Hybrid | [22-case report](../checks/hybrid_1797136220/report.txt), [CSV](../checks/hybrid_1797136220/summary.csv), [failed process](../checks/hybrid_1797136220/fixed_10/sim.log) |

The v5 videos are replays of v5/v5. Do not label them as hybrid footage. Individual runs contain saved wrist crops and motion for replay. Some artifacts are local and may be absent from a clean Git clone.

## Generate and train

Read [CORRECTIONS.md](../CORRECTIONS.md) for all parameters. The generator uses OpenGL and calibrated rays, with NVIDIA EGL for GPU rendering. It does not simulate physical contact, reachability or grip feasibility. Keep the group split. Each connector has 2,500 groups of 20 samples in v3–v5, split 2,000/250/250 for train/validation/test. A group shares its grasp. Seeds for v2, v3, v4 and v5 were 261213, 261214, 261216 and 261217 respectively.

- Randomization includes board XY and yaw, illumination direction and intensity, exposure, white balance, gamma, blur, noise, shadows, fisheye distortion, focal lengths (±1.2%), principal point (±3 px) and camera mount (±1.5 mm and ±0.65° per axis).
- v4 and v5 vary hand displacement relative to the plug by ±0.35/2.5/2.5 mm and ±5/4/4° along tool axes. The relative task includes plug rotation up to ±5° per axis, approach height 12–18 mm and extra near-aligned samples.
- v5 saves 100,000 JPEGs containing 200,000 native views. Each pair shares a grasp, camera calibration and correct action. Layout, background and appearance can vary. A depth pass protects the moving tool, plug and active port. The fixed arm chain is omitted. Loss is supervised smooth L1 plus 0.25 times prediction disagreement. Inference uses one view.
- About 25% of v5 views use the nominal board. Half of these keep the CAD layout. A 35% near-alignment branch samples ±0.35 mm lateral, ±0.35° per axis and 14–16 mm height.
- The training rail ranges are NIC Y −7 to 0 mm with ±4° yaw, SC adapter Y ±30 mm with ±10°, SFP holder X ±23 mm with ±9°, and SC holder X −25 to +19 mm with ±6°. These are mesh-based assumptions. Measure the physical limits.

Run `./train_v5.sh --local-test` for a small CPU test without cloud provisioning. The following two commands are **alternatives** and each requests paid VMs.

```bash
# Generate or resume v5 locally, verify, then request two fresh H200 VMs
./train_v5.sh
```

```bash
# Train only from the existing dataset, including packing and upload
python3 brev_pair.py --data correction_data/v5 --epochs 300
```

Keep the launcher alive. Default v5 settings use 12 local workers, 300 epochs and one single-GPU H200 VM per connector. A repeated launch can rent new machines even when generation skips complete groups. For changed settings use a fresh versioned data path. Avoid overwriting v5. The pair launcher defaults to v4 if the data argument is omitted.

## Brev lessons

- Organization is `alfredowijaya-6e2f59-hq`. Check with `brev --org alfredowijaya-6e2f59-hq ls`. Confirm stopped state after downloads or an interrupted launcher. Preserve stopped VMs for later use.
- B200 capacity was unavailable. The pair launcher requests `gpu-h200-sxm.1gpu-16vcpu-200gb` twice, not one two-GPU VM. It prepares connector-specific archives first. Check each of `pair-*/instances.txt`, `SFP.log` and `SC.log`. One provisioning failure does not terminate the other training job.
- The organization spending limit rejected v4 SFP and later v5 SC. Available credits alone did not guarantee concurrent provisioning. The v5 SC retry succeeded. Its training and test logs are under `correction_data/wrist-1797131890-3491481/results/`. The original failed SC launch log still exists. v5 SFP used `wrist-1797131890-3491480`, and v4 SC used `wrist-1797127003-3989951`.
- An early Brev create returned while the instance was still DEPLOYING after a rate limit. Check the VM inventory before another create. `brev_corrections.sh` now polls for remote execution and GPU readiness for about 20 minutes and retries uploads. Interactive SSH can work before Brev exec or copy is ready.
- `./brev_corrections.sh --reuse DIR` reuses a packed archive on a **new** VM. `./brev_corrections.sh --resume NAME` reconnects to an existing named run. For a prepared archive and an existing idle VM, `./brev_direct.sh RUN VM` uses OpenSSH, refreshes config, attempts startup and checks for a GPU. It can stop the VM on exit. Never target a machine running another job.
- Downloads and checksum verification are already integrated. A direct retry may leave results under `wrist-*/results/` instead of updating the pair directory. Check `test.log`, the checkpoint names and hashes before evaluation. No live VM status is asserted by this handoff.

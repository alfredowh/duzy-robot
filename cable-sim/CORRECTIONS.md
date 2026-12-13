# Wrist correction dataset

## Paired wrist corrections v5

Run `./train_v5.sh` from this directory. Leave the terminal open. This starts GPU
rendering locally, verifies the dataset, then requests two fresh stoppable H200
VMs in `alfredowijaya-6e2f59-hq`. Each gets only its connector's data. The launcher
downloads and checks results and requests a stop for each VM independently.
If Brev rejects one VM, the other job continues. Check each connector log.
The launcher prints the directory containing both logs and `instances.txt`.

- The default folder is `/mnt/Data/projects/forgis_hackathon_2026/datasets/correction_data/v5`.
- The default is 2,500 groups per plug, 20 pairs per group, 300 epochs and 12 render workers.
- Set `WORKERS=6` for fewer workers. Use `RENDER=cpu` for a new software-rendered dataset.
- After an interrupted generation, repeat the same command. Matching complete groups are skipped.
  After VM provisioning, repeating the command requests new machines.
- `./train_v5.sh --local-test` uses temporary storage and CPU rendering, trains both models for
  one epoch and skips cloud provisioning.

The 100,000 JPEG files each contain two native 192 × 192 views side by side.
Use one view for inference. Both views share the same six-axis action, hand
displacement and camera calibration. The loader splits them before normalization.
The crop is columns 416–607 and rows 200–391 of the original 1024 × 768 frame.
Each view gets its own exposure and image effects. A depth pass protects the
moving tool, plug and active port when adding synthetic background textures.
The fixed arm chain is omitted from paired kinematic renders.
The training loss is the supervised smooth L1 loss plus 0.25 times the smooth L1
disagreement between paired predictions. The model logs disagreement on unseen
groups. The simulator selects `SC_relative192.pt` and `SFP_relative192.pt` when available.

About 25% of views use the nominal board pose. Half of those keep the original
fixture layout. An additional 35% near-alignment sampling branch uses ±0.35 mm
lateral, ±0.35° per axis and 14–16 mm height. Other draws use the v4 distribution.

| Fixture | Board axis | Travel from CAD origin | Yaw |
|---|---|---:|---:|
| NIC | Y | −7 to 0 mm | ±4° |
| SC adapter | Y | ±30 mm | ±10° |
| SFP holder | X | ±23 mm | ±9° |
| SC holder | X | −25 to +19 mm | ±6° |

These are augmentation settings inferred from the mesh. Physical travel and
clearance require measurement. Fixture motion applies to training only.
The current full demo still assumes the CAD relation between holder and port for
coarse approach. For large independent offsets, estimate the port separately
before entering the wrist model's working range.

[Example training pairs](media/v5_pairs.jpg)

## Relative wrist corrections v4

The workspace link `correction_data` points to
`/mnt/Data/projects/forgis_hackathon_2026/datasets/correction_data` after migration.
For the previous Data layout, run `python3 move_data.py --corrections-only` once
while the generator and Brev jobs are idle. This moves the directory on the same
disk and updates the link. The v4 launcher also checks the old link before packing.

Run from this directory. Use a new dataset path. The following commands create 100,000
images and train two models on Brev. Omit `--gpu` for CPU rendering.

```bash
python generate_corrections.py correction_data/v4 --resume --relative --seed 261216 --groups 2500 --workers 16 --gpu &&
python check_corrections.py correction_data/v4 &&
python3 brev_pair.py --data correction_data/v4 --epochs 300
```

With a complete dataset, run only the last command. It prepares two archives
before renting two new single-H200 VMs in `alfredowijaya-6e2f59-hq`.
Each receives only its own connector images and labels. Keep the launcher running.
It downloads and verifies each result and requests a stop for each VM independently.
The printed `pair-*/` directory contains `instances.txt`, `SFP.log`, `SC.log` and
the combined `results/` directory. If one job fails, check its log and VM status.
The other job can finish. For a CPU test without Brev, use
`python3 brev_pair.py --local-test` in the training environment.


The generator prints the resolved output path. With `--resume`, it checks
the generation settings, skips complete groups and regenerates incomplete groups.
Stop any older generator before resuming. The alternative single-VM launcher `brev_corrections.sh` creates a fresh
VM by default. Set `BREV_TYPE` to an exact type from `brev search` to pin the
VM size. With two or more GPUs the worker runs one connector per GPU and uses
only GPUs 0 and 1. Launcher `--reuse` reuses a training archive on a new VM.
Launcher `--resume NAME` reconnects to an existing VM.

Use the downloaded results directory printed by the launcher as WEIGHTS.
Run the same cases as v3 first. Add `--tilt 2 -2` for a separate roll and pitch stress test.

```bash
export CORRECTION_SITE="$HOME/code/intel_hackathon_2026/sim-vla/.venv/lib/python3.12/site-packages"
python servo_trials.py "checks/v4_$(date +%s)" --device cuda --weights "$WEIGHTS" --pairs 20 --jobs 3
```

The generator keeps a fixed grasp for 20 images. It varies the hand relative to the
plug by up to ±0.35, ±2.5 and ±2.5 mm and ±5°, ±4° and ±4° in tool axes.
It samples plug roll, pitch and yaw relative to the socket per image up to ±5°,
with extra samples near alignment. Height is 12 to 18 mm. As in v3, 20% of
groups have reduced camera and grasp variation. These are geometric samples.
The generator does not check whether the jaws can hold each sampled pose.

The relative256 model uses the same native 256 × 256 camera crop. Its outputs are
local_x_mm, local_y_mm, local_z_mm and a rotation vector rx_deg, ry_deg, rz_deg.
These are increments in a frame fixed to the gripper at the nominal plug tip.
The rotation vector represents one axis-angle rotation. Do not add it to Euler angles.
For the label, move the actual plug tip onto the socket axis, align all three
axes and preserve its height. Express this rigid motion at the nominal pivot.
The local Z component compensates for tilt and the offset of the true tip from
the pivot. It does not command insertion depth.

At inference, apply the scaled increment to the measured TCP with apply_relative.
Take another image after each move. Stop after eight observations or when
translation is below 0.20 mm and rotation is below 0.22°. A timeout aborts insertion.
The overhead estimate still supplies the approach and socket normal for descent.
The controller does not read the actual plug transform for wrist alignment.
The trial CSV includes the measured roll, pitch, yaw and total rotation error
before descent. These measurements use simulation poses after the run.

## Randomized dataset v2

The 40,000 new images are in `correction_data/v2`. Each plug has 16,000 training images, 2,000 validation images and 2,000 test images. The 20 images in a group share the same camera, board, grasp, plug tilt, ambient light and light direction. Split by group. For each image, the plug position, yaw, light intensity and camera response vary. The CSV schema is the same as v1. See `settings.json` for the seed and `<plug>/<group>/domain.json` for the sampled parameters.

### Camera input

Use the original distorted 1024 × 768 image. With OpenCV, pass the BGR frame directly to `Predictor`. For an RGB array, convert RGB to BGR first. The exact crop starts at column 384 and row 152. It has centre (512, 280) in pixel boundary coordinates. The box is above the image centre because the camera looks obliquely at the plug. A centred square, resized image or letterboxed frame changes the pixel geometry. Keep the same crop for both plugs. Check visibility on the physical wrist during approach. If the mount changes, check calibration and the crop again.

```python
from pathlib import Path
from predict_correction import Predictor
model = Predictor("SC", "jitter256", folder=Path("correction_models_v2"))
dx_mm, dy_mm, dyaw_deg = model(frame_bgr)
# Equivalent input for a pipeline that crops before prediction
crop = frame_bgr[152:408, 384:640]
```

### Ranges

| Parameter | Sampled range |
| --- | --- |
| Board pose about its centre | X ±25 mm, Y from −36 mm to −106.25 mm × abs(sin(yaw)), yaw ±12° |
| Wrist intrinsics | fx and fy ±1.2% independently, cx and cy ±3 pixels |
| Fisheye coefficients | Add up to ±0.004, ±0.003, ±0.001 and ±0.001 |
| Camera mounting | ±1.5 mm and ±0.65° per camera axis |
| Hand displacement relative to plug | TCP X ±0.2 mm, Y ±0.9 mm, Z ±1.2 mm |
| Hand roll, pitch and yaw | ±1.6°, ±0.8°, ±1.2° about TCP axes |
| Plug tilt | ±0.65° about each transverse socket axis |
| Lighting | Random world direction, ambient 0.32–0.68, diffuse 0.36–0.75 |
| Image effects | Exposure, white balance, blur, noise, gamma 0.8–1.25, soft shadow on 35% of images |

About 20% of groups use 15% of the camera, grasp and tilt ranges. This retains examples close to the reference setup. These bounds are design choices. Board motion moves the camera approach with the port. It changes the scene background and illumination. Grasp and calibration changes affect the relative view directly. The renderer does not calculate the robot joint solution or contacts. The added shadows approximate lighting changes. No real transfer or insertion rate follows from these images alone.

### Commands

Run from `cable-sim`. Use the OpenUSD environment for generation. The following optional example creates another 40,000 images with a different seed. It requires NVIDIA EGL and stops if the renderer is software. The GPU accelerates OpenGL rendering only. CPU generation uses the same command without `--gpu` and with `--workers 12`. Use an empty output path that does not exist.

```bash
python generate_corrections.py correction_data/v3 --randomize --seed 261214 --groups 1000 --workers 4 --gpu
python check_corrections.py correction_data/v3
```

To train on the existing v2 images, use a CUDA PyTorch environment. The output directory is separate from the first checkpoints. The training script reads the split sizes from the CSV and holds the grayscale images as bytes until the batch is needed.

```bash
python correction_model.py --kind jitter256 --device cuda --epochs 300 --data correction_data/v2 --out correction_models_v2
python predict_correction.py --kinds jitter256 --data correction_data/v2 --weights correction_models_v2
```

To test the new checkpoints in simulation after training, use the `CORRECTION_SITE` setting from the README and run the following command.

```bash
~/isaacsim/python.sh insert_plugs.py --vision /tmp/servo-v2 --servo --servo-weights correction_models_v2 --board 12 -16 7 --approach-error 3 -2 2
```

## Original dataset v1

Use `correction_data/v1/labels.csv` as the index. Resolve each image path from the directory of the index. Read the JPEG as RGB. For a live 1024 × 768 cam2 frame, use the same crop, without a resize or lens correction.

```python
rgb_crop = rgb[152:408, 384:640]
```

Train one model per plug or supply the plug ID. Use the supplied split. Each plug has 400 training groups, 50 validation groups and 50 test groups. A group uses one grasp offset and 20 independent poses. Group IDs are local to each plug. Use the same split when comparing models.

| CSV fields | Meaning |
| --- | --- |
| image, plug, split, group | Relative path, SFP or SC, train/val/test, grasp group |
| dx_mm, dy_mm | Translation to apply to the plug tip along socket X and Y in mm |
| dyaw_deg | Rotation to apply about the outward socket Z axis through the tip in degrees |
| height_mm | Current tip distance from the entrance plane along socket Z. This is an observation. |
| tool_dx_mm, tool_dy_mm, tool_dz_mm | Same lateral translation in current TCP axes. Use all three components to preserve socket height. |

The labels give corrections. Do not reverse their signs. To combine yaw and translation, rotate about the tip or compensate for the offset from the TCP to the tip. Use a separate approach controller for depth. Start with XY prediction. Supply the measured height if available. A single tilted camera can confuse depth and lateral offsets.

## Simulation

The generator uses the recorded grasp at the start of each insertion in `checks/insertion_clearance/motion.npz`. It loads the USD cell and checks the wrist intrinsics, fisheye coefficients and TCP transform against the calibration JSON. It renders a fixed region from the calibrated rays with OpenGL. The flexible cable is off. These are geometric samples without a contact or reachability test.

The tip is 5–25 mm above the entrance. The lateral error on each axis is uniform within a common range of ±0.5, ±2 or ±7 mm with probabilities 40%, 30% and 30%. Yaw is within ±4°. Each group varies the hand pose relative to the plug by up to 0.15, 0.85 and 1.2 mm along TCP axes and 1° around TCP Z. Light intensity, exposure, colour balance, blur and noise vary per image. Camera mounting and plug tilt are fixed. The simulated test set cannot measure real transfer or latch engagement.

## Reproduce

Run from `cable-sim` with Python, NumPy, SciPy, Pillow, OpenCV, OpenUSD, PyOpenGL and EGL. Use a new output directory. The generator stops if less than 10 GiB is free at a group boundary.

```bash
python generate_corrections.py correction_data/replay --workers 10
python check_corrections.py correction_data/replay
```

For a 400-image check, add `--groups 10` to both commands. The checker reads all images and writes a labelled preview. For a new batch, change `--seed`.

## Train on Brev with the existing local images

Run `./brev_corrections.sh` from `cable-sim` in a terminal with Brev login and SSH access. The launcher checks the local v3 index and image paths, then packs the JPEGs, labels, generation settings and training scripts. It keeps 10 GiB of local disk space free. The local images stay in place. No simulation assets or credentials go into the archive.

The launcher requests one new stoppable VM (B200, H200, H100, L40S, A100 or 4090, in that order) in `alfredowijaya-6e2f59-hq`. It uploads the archive and verifies SHA-256 before training. The VM needs Ubuntu with sudo, a CUDA 12.8 compatible NVIDIA driver and access to the Python package indexes. The default v3 run uses 40,000 training, 5,000 validation and 5,000 test images per plug. If the VM has two or more GPUs, it runs SFP and SC in parallel on the first two. A single GPU runs them in sequence. Use `GPU_NAME=H100 ./brev_corrections.sh` to request only an H100. To retry a failed full run with its original training code and data, use `./brev_corrections.sh --reuse correction_data/<previous-run>`. The launcher verifies the archive checksum and compares its saved labels with the local dataset index. It trains each jitter256 network for 300 epochs and evaluates the best validation checkpoints.

The launcher prints the output path. Under `correction_data/<instance-name>/results/` it saves both checkpoints, the training and test logs, label checksum, generation settings and Python package versions. Use `--servo-weights correction_data/<instance-name>/results` with `--vision` and `--servo` in the simulation. The previous checkpoints stay unchanged.

- `./brev_corrections.sh --smoke` requests a new VM and uses 400 existing images for a one-epoch test. It uses credits.
- `DATA=correction_data/v2 EPOCHS=100 GPU_NAME=L40S ./brev_corrections.sh` selects a different local dataset and epoch count.
- `./brev_corrections.sh --local-test` tests the packaged code on the CPU without Brev. The local Python environment must include PyTorch, NumPy and OpenCV.

Keep the terminal and network connection active. The launcher downloads and verifies only the results, then requests a stop. The unpacked training data remains in `~/<instance-name>` on the stopped VM. The launcher also requests a stop on errors and handled interruptions. If the terminal or network fails, check `brev --org alfredowijaya-6e2f59-hq ls` and use `brev --org alfredowijaya-6e2f59-hq stop <instance-name>` if needed.

## Train and evaluate

Use a Python environment with PyTorch, NumPy and OpenCV. Run `bash train_corrections_gpu.sh` with CUDA. Set PYTHON to the interpreter path if necessary. CUDA results go to `correction_models_cuda`. CPU results go to `correction_models`. To reproduce the CPU run, use these commands.

```bash
python correction_model.py --kind cnn
python correction_model.py --kind mlp --threads 4
python correction_model.py --kind jitter --epochs 55 --threads 5
python correction_kernel.py
python predict_correction.py
```

Each model uses 8,000 training images per plug. Checkpoint selection uses mean lateral error in mm plus 0.1 times mean absolute yaw error in degrees on the validation set. The test log reports Euclidean XY error in mm and absolute yaw error in degrees. The shift test moves the normalized input right and up by one cell each (three camera pixels per axis). CPU times include preprocessing and one prediction with four CPU threads. The height model needs the actual tip height. The bias test adds a fixed error to that input.

```python
from predict_correction import Predictor
model = Predictor("SFP", "jitter")  # Load once per plug.
dx_mm, dy_mm, dyaw_deg = model(frame_bgr)
```

Pass a full cam2 BGR image or the fixed 256 × 256 BGR crop. Preprocessing takes the central 192 × 192 pixels, converts to grayscale, resizes to 64 × 64 and normalizes contrast. Outputs use socket axes. These are offline predictions. Check the signs and scale against real labelled images before use.

## Full 256 × 256 augmented CNN

Use the existing JPEGs. The `jitter256` model keeps the complete 256 × 256 grayscale crop. PixelUnshuffle packs the pixels into channels without resampling. Training shifts the crop by up to six camera pixels on each axis. The benchmark shifts it three pixels per axis. The earlier `jitter` model still uses 64 × 64 inputs.

```bash
python correction_model.py --device cuda --kind jitter256 --epochs 300
python predict_correction.py --cuda-weights --kinds jitter256
```

Training saves the best validation checkpoint for each plug. Evaluation loads the CUDA-trained weights on the CPU. To use the full crop at inference, select the matching checkpoint explicitly.

```python
from predict_correction import Predictor, OUT
model = Predictor("SFP", "jitter256", folder=OUT.with_name("correction_models_cuda"))
dx_mm, dy_mm, dyaw_deg = model(frame_bgr)
```

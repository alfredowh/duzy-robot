# Wrist correction dataset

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

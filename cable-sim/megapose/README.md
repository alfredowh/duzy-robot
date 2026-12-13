# MegaPose RGB for cable pickup

Test [MegaPose](https://github.com/megapose6d/megapose6d#inference-tutorial) on the SFP plug, the duplex SC plug and their holders. The test uses recorded simulation images. The robot controller does not use these estimates yet.

## Run on Brev

From this folder, use `GPU_NAME="H200 H100 L40S A10" ./brev.sh` for a new VM. Use `./brev.sh --resume NAME` to restart a stopped VM after a failure. Replace NAME with the exact `mp-...` instance name. Keep the local run folder. Resume sends the saved examples and the current worker code. It reuses the remote environment when available. It does not create another VM.

The launcher requests a stop on exit. Check the VM status in Brev if the launcher loses its connection. Local results are under `data/brev/NAME/`. Each retry has a separate log. Only a completed run produces predictions and a score table.

## Current result

The [offline check](check.txt) reproduced all 12 pose and grasp errors in the saved classical runs. The first H200 attempt stopped before inference because the environment lacked `roma`. The updated worker installs it and checks the prediction imports before downloading weights. The resume and error paths passed offline tests with a simulated CLI. The GPU run is still unverified.

## Run on a Linux GPU host

Run these commands from this directory. The first run needs network access, Git, uv and a working NVIDIA driver. Use a disk with space for a second Python environment, PyTorch and model weights. Set `MP_RUNTIME` to an absolute directory on that disk if needed.

```bash
./run.sh base-sfp-plug
./run.sh
BLUR_SIGMA=2 ./run.sh
```

The first command tests one plug. The second runs all eight cases. The third repeats them with Gaussian blur of 2 pixels standard deviation. Change the number to test another blur level. Compare the rows in `data/metrics.json` and `data/blur-2/metrics.json`. Each score command writes the cases it processed.

- `run.sh` uses a local Python 3.12 environment in `.venv` for USD export and scoring.
- `infer.sh` clones the upstream repository into `.runtime/upstream`, prints its commit, uses the [upstream Conda environment](https://github.com/megapose6d/megapose6d#option-a-conda-installation) in `.runtime/env`, and downloads weights into `.runtime/megapose-models`. It uses micromamba or Conda. If neither exists, it downloads micromamba on Linux x86-64 with curl and tar. The GPU installation has not been verified in this session.
- To use an existing installation, set `MP_PYTHON` to its absolute Python path. To skip the model download, set `MP_OFFLINE=1` and supply the weights in `$MP_RUNTIME/megapose-models` or `data/megapose-models`. The interpreter must be able to import MegaPose.
- The model is `megapose-1.0-RGB-multi-hypothesis`. Each call estimates one object. No depth image or simulator pose is supplied. The DOPER and Isaac Sim environments stay separate.

## Run inference on a different host

On the machine with the repository, run the following command.

```bash
./run.sh --bundle
```

Copy `data/gpu-inputs.tar.gz` to an empty directory on the GPU host. It contains the runner and 32 input files. It excludes the simulator, reference poses, previous estimates and weights. Run these commands there.

```bash
tar -xzf gpu-inputs.tar.gz
./infer.sh
tar -czf predictions.tar.gz data/examples/*/outputs/object_data.json
```

Copy `predictions.tar.gz` back to this directory. Use the same input set for scoring.

```bash
tar -xzf predictions.tar.gz
./run.sh --score
```

For the blur test, use `BLUR_SIGMA=2 ./run.sh --bundle`. Take the archive from `data/blur-2/` and extract it in a separate GPU work directory. On return, use `tar -xzf predictions.tar.gz -C data/blur-2 --strip-components=1` and `BLUR_SIGMA=2 ./run.sh --score`.

## Inputs and measurement

Use `./run.sh --prepare-only` for the offline check. Inspect `data/boxes.jpg` for the manual detections. Green boxes mark the plugs. Blue boxes mark the holders. This isolates 6D pose estimation with known detections. It does not measure detection recall.

- The source images are the pre-pick cam1 frames in [insertion_clearance](../checks/insertion_clearance/) and [servo_offset_final](../checks/servo_offset_final/). The second board position adds 12 mm in X, −16 mm in Y and 7° of yaw. Each run has one frame per plug. Each frame gives a plug example and a holder example.
- Each 1920 × 1200 frame supplies an 800 × 600 crop at pixel (800, 80). There is no resize. The exporter decomposes the projection stored with each frame and shifts the principal point by the crop origin. The wrist camera is unused.
- Each mesh comes from the visible geometry in [cable_station.usdc](../cable_station.usdc). The PLY uses millimetres and vertex colours. Its origin is the centre of its local bounding box. The flexible cable is absent.
- The estimator receives the crop, camera intrinsics, a hand-marked box, a label and the mesh. The pose references and frame transforms stay in `data/reference.json` outside the example folders.
- The scorer reads `outputs/object_data.json` for each example. It interprets `TWO` as a camera-from-mesh rotation in xyzw order and a translation in metres. It computes `world_from_camera @ camera_from_mesh @ inverse(model_from_mesh)` and applies the [local grasp frame](../grasp.py) for plugs.
- Position error is the distance between CAD origins in mm. Angle error is the full relative rotation in degrees. A 180° reversal counts as an error. Grasp error is the distance between the two grasp points in mm. No latch or retention test runs here.

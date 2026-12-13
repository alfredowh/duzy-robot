# NVIDIA DOPER for cable pickup

Start the DOPER work here. Keep this experiment in `cable-sim/doper/`. A separate experiment uses `../megapose/`. The wrist servo and the main simulation are also under active development. Read [the task guide](../README.md), [local instructions](../AGENTS.md) and [the challenge brief](../Challenge_2_Cable_insertion/cable_insertion_description.docx).

## Objective

Use [NVIDIA DOPER](https://github.com/NVlabs/DOPER) for a learned estimate of the parked plug and holder poses from the overhead RGB camera. The hackathon scores the use of NVIDIA tools in a learned policy. Record which model outputs actually control the grasp. DOPER predicts image keypoints and solves for pose. Its repository supplies training code and downloads pretrained backbone weights. Check availability of task checkpoints before planning the training run.

First measure localization on recorded frames. Then test the grasp pose in simulation. The SFP goes into the NIC at Port A. The duplex SC goes into the blue adapter at Port B. Leave the flexible cable off in the simulation. The wrist CNN already handles final alignment separately.

## Environment

The isolated Python 3.12 environment is at `.venv`. Run from this directory on a machine with network access. The upstream rendering recipes need Blender 4.2 LTS or later. Use the same Blender version on all machines, because a `.blend` file from a newer Blender does not load correctly in an older one. The local machine and the Brev VM use Blender 5.3.1.

```bash
unset PYTHONPATH
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
git clone https://github.com/NVlabs/DOPER.git upstream
(cd upstream && git checkout ff539f35005a50a94cca626ee5218d2437fcfc17 && uv sync --extra usd --extra keypoints)
source .venv/bin/activate
uv pip install pyopengl   # only for scripts/render_backgrounds.py and scripts/evaluate.py
doper --help
```

Record the upstream revision, random seed, dataset split and model configuration. Keep the upstream checkout, weights and generated data separate from the shared simulator. All generated files are in `work/` (not in git).

## Setup status (2026-12-13)

- Upstream revision: `ff539f35005a50a94cca626ee5218d2437fcfc17`. NVlabs supplies no trained DOPER checkpoints. Only the backbone downloads: `convnext_small.dinov3_lvd1689m` from Hugging Face through `timm`, under the Meta DINOv3 license.
- DOPER objects: the two plugs, from the organizer GLB files with their textures. There is one model for each plug. DOPER predicts 48 keypoints, and PnP gives the plug pose. The holder pose comes from the plug pose and the nominal seating in `cable_station.usdc`.
- Outputs that control the grasp: the PnP pose of the plug, through `doper_pose.py`. `pick = plug @ Grip`, with the rotation from `grasp.grasp_axes`. `pull` is the guide axis of the holder pose. Accept a frame only if the detection has a PnP pose, a mean reprojection error of 4 px or less, and 12 or more keypoints with a score of 0.3 or more.
- Frames: `work/objects/<plug>/usd_frame.json` holds the transform from the DOPER object frame (AABB-centred glTF import) to the USD model frame (`ParkedSFP/Geometry`, `ParkedSC/Geometry/SC_plug_connector`). The chamfer residual between the two meshes is 0.000 mm for both plugs.
- Training data: DOPER Blender renders (Eevee, 1024 × 1024, 16 samples). The renders randomize the plug pose, the camera distance (fill factor 0.08–0.45), the view direction (up to 40° from vertical), the ground, the background and the lighting. They also add 1–4 distractor meshes (the other plug, the NIC, the SC adapter and the holder clamps), capsule occluders and edge truncation. The seeds are 1000/1001 for the SFP train/val renders and 2000/2001 for SC.
- Negatives: `scripts/render_backgrounds.py` renders 48 board poses of the simulated cell (x and y ±30 mm, yaw ±12°) with both plugs removed and the holders empty. Each pose has 2 lighting variants. The split is by board pose: 79 train images (with the real preview) and 18 val images. Each training batch has 22 rendered plugs, 4 empty-cell negatives and 6 plug composites on the cell images.
- Training: `scripts/train.sh`, seed 42, batch 32, lr 5e-4 without AMP, 60 epochs, DOPER default model (DINOv3 ConvNeXt-Small, heatmap keypoint head, detection at 640 px, crop at 512 px). The best checkpoint has the lowest validation keypoint error. The first run used the CLI default (lr 2e-3 with AMP). It diverged at epoch 9: every later batch had a non-finite loss. When both models shared one H200, the SC run also hit CUDA OOM during the SFP validation. So each plug now trains alone on its own H200 (SFP on `wrist-1797117674-19640`, SC on `doper-sc`), with `scripts/brev_train_one.sh`. One epoch takes about 113 s without AMP.
- Test data: the recorded runs in `../checks/` (`SFP.png`/`SC.png` with `motion.npz`). The simulator renders these frames, and DOPER trains only on Blender renders. The ground truth is the PhysX sample before each `RGB approach` event. It is used only for scoring.

## Run commands

Local (prepare objects, frames, negatives, smoke checks):

```bash
scripts/prepare_objects.sh                       # .blend, .usda, keypoints, distractors
python scripts/object_frames.py                  # DOPER frame to USD frame, Grip and mount
python scripts/render_backgrounds.py --scenes 48 # empty-cell negatives
scripts/render.sh sfp train 4 1 0                # smoke render
```

Brev VM (`wrist-1797117674-19640`, H200). Copy this directory without `.venv`, `upstream`, `work/data` and `work/runs`, then:

```bash
scripts/brev_setup.sh                            # BLENDER_SERIES=5.3 to match local
nohup scripts/brev_render.sh 2000 150 > work/render.log 2>&1 &
nohup scripts/brev_train_one.sh sfp 60 > work/train_one.log 2>&1 &   # one plug for each VM
```

Rendering speed on the H200 is about 1.3 images/s in total, with 4 Blender workers for each plug. More workers do not make it faster.

Evaluation (local, after you copy `work/runs.tar` back):

```bash
python scripts/evaluate.py --runs-dir work/runs --out work/eval
```

It writes `eval.csv`, `summary.txt` and CAD overlays (green: DOPER, red: ground truth).

## Inputs and frames

- [Baseline cam1 RGB](../checks/insertion_clearance/SFP.png) has both plugs parked. [Second observation](../checks/insertion_clearance/SC.png) follows the SFP attempt. The arm can hide one holder. Use [the offset run](../checks/servo_offset_final/) to check transfer to a different board position.
- [Camera projection](../checks/insertion_clearance/SFP.json) contains the 3 × 4 world-to-pixel projection for the saved frame. The other fields are estimates. Use [recorded motion](../checks/insertion_clearance/motion.npz) and [the replay reader](../vision_video.py) only for scoring or generating labels. Use the sample before each RGB approach.
- The saved simulation uses an undistorted 1920 × 1200 pinhole. The [new real calibration](../../calibrations/overhead_camera_calibration.json) has different intrinsics, extrinsics and nonzero distortion. Match each image to its source. Rectify real frames before using a pinhole solver. The [real preview](../media/real_overhead.png) is only 385 × 241 and shows empty holders. It cannot validate grasp accuracy. The 1024 × 768 wrist camera uses a fisheye lens.
- [Organizer CAD](../Challenge_2_Cable_insertion/) includes the three-rail board, two-part holders, plug GLBs and STLs. Use [the assembled USD](../cable_station.usdc) for transforms, scale and orientation. Stage units are metres. The board top is 12 mm above its origin. Preserve each object's CAD-to-grasp transform if you centre or rescale the mesh.
- Under `/World/Station/Baseplate/` the holders are `SFPPark` and `SCPark`. The plug frames are `ParkedSFP/Geometry` and `ParkedSC/Geometry/SC_plug_connector`. Each has a Grip and Tip. See [grasp axes](../grasp.py), [existing estimator](../parked_pose.py) and [controller interface](../vision_run.py). Keep the extraction direction along the guide when the gripper tilts.

## First benchmark

Compare with [the blur experiment](../checks/holder_blur.txt). Train on multiple board poses and randomize plug seating, exposure, colour, blur, shadows, tape, cable occlusion and camera calibration. Split by scene. Include empty holders as negative examples. Test the first and second picks separately.

Report the number of accepted and rejected frames, holder and grasp errors in mm and degrees, inference time and the run command. Verify a CAD overlay before sending targets to a simulated arm. Keep simulator poses out of inference. Score extraction and final seating separately. Pose alone cannot verify latch engagement or retention.

## Results (2026-12-13, first models)

Models: `work/runs/{sfp,sc}/best.pth`, 60 epochs from scratch, seed 42, upstream `ff539f3`. Validation on Blender renders: SFP keypoint error 6.4 px (epoch 54), SC 10.8 px (epoch 44). On its own render, the SFP model gives score 0.48 and 0.4 px reprojection.

Domain gap. The training renders show free plugs on a plain floor under neutral light. The Isaac Sim overhead frames show upright plugs in their holders under a strong yellow light, with the cable. Without correction, the models detect nothing (best score 0.04). `doper_pose.py` now applies a gray-world white balance to the full frame (on by default, `--no-white-balance` turns it off).

Offline, 155 recorded runs in `../checks` (old overhead camera, plug about 150 px long), tile 640, reprojection gate 20 px, GPU (RTX, 8 GB), log `work/eval.log`, overlays `work/eval/overlays`:

| | accepted | holder median (max) | plug median (max) | grasp median (max) | time |
|---|---|---|---|---|---|
| SFP, pick 1 | 155 / 155 | 13.9 mm 7.9° (37.9 mm 22.2°) | 8.8 mm 10.8° (33.9 mm 24.9°) | 5.0 mm 10.8° (29.7 mm 24.9°) | 547 ms |
| SC, pick 2 | 155 / 155 | 85.4 mm 7.8° (142 mm 175°) | 98.3 mm 6.4° (141 mm 175°) | 99.7 mm 6.4° (140 mm 175°) | 550 ms |

- SFP: the error is a constant bias. On every run DOPER tilts the plug +8 to +13° about the plug x axis and +2 to +6° about z.
- SC: the pose is on the correct camera ray but too far (575 mm, ground truth 461 mm). The plug points almost along the ray, so small keypoint errors (6–12 px) give a large depth error. Some frames are flipped by about 174° (the connector is almost symmetric).

Simulation, current scene (new overhead camera, plug about 75 px), `~/isaacsim/python.sh doper/sim_run.py --vision <dir> [--board X Y YAW]`, DOPER sets the pick, ground truth insertion, logs in `work/sim/<run>/sim.log`:

| run | SFP | SC |
|---|---|---|
| `nominal`, tile 640 | rejected (no detection), skipped | grasp 1.77 mm 5.13°, extraction 65.0 mm, seated by pose: depth 13.98 mm, lateral 0.26 mm, 0.58° |
| `nominal_tile320`, `DOPER_TILE=320` | grasp 2.85 mm 9.24°, outside the grasp limit (3 mm, 7°), skipped | grasp 7.41 mm 5.76°, skipped |
| `shifted`, `--board 12 -16 7`, tile 640 | grasp 19.4 mm 22.3°, skipped | approach missed by 69.1 mm, skipped |

The grasp check in `insert_plugs.py` stopped every bad pick. Latch engagement and retention were not tested. DOPER is not ready to replace the edge estimator (SFP grasp 0.49 mm 0.71°, SC 0.12 mm 0.81°). Next step: render training images that match the cell (upright plug in the holder with a cable stub, overhead camera pose and intrinsics, cell backgrounds, warm light), fine-tune both models, and use a symmetry-aware loss or a pose prior for SC.

## Isaac Sim Replicator data (second iteration)

`isaac/generate.py` makes DOPER COCO data with Isaac Sim 6.2 RTX from `cable_cell.usda`. It uses the textured plug, holders, ports, other plug, gripper and the whole station by internal reference. N environments 30 m apart render through one tiled render product. Each frame, each environment selects a mode:

- free: the plug floats in free space (35% near the parked attitude seen from above, else any attitude), with a cable stub, distractors (holders, NIC, SC port, the other plug, the gripper, primitives), occluders in the line of sight, a textured or flat backdrop, and warm or neutral sphere lights;
- cell (30%): a copy of the station with a board offset and yaw, a camera near the calibrated overhead pose, and the plug parked with a small jitter or lifted.

60% of the images go through a random sensor model (warm colour balance as in `sim_camera.expose`, exposure falloff, vignette, blur, noise). Keypoint visibility comes from the depth image, and the mask from semantic segmentation of the plug.

Checks: keypoint overlays (`--check N`) match the plug in every tile, in free and cell mode, locally (RTX 3070) and on the H200. Two traps of the tiled render product: all tiles use the intrinsics of the first camera (so one focal length per run, `--fx-scale`), and camera moves did not show in the same render, so the cameras stay fixed and the scene moves.

Throughput on one H200, 1024 px tiles (`isaac/bench.sh`, logs `work/bench_*`):

| setting | images/s |
|---|---|
| 1 process, 4 / 9 / 16 / 25 / 36 / 49 / 64 envs, 4 subframes | 6.6 / 8.7 / 9.4 / 10.0 / 10.3 / 10.5 / 10.3 |
| 1 process, 16 envs, 2 / 1 subframes | 12.9 / 15.6 (1 subframe is under-converged) |
| 2 processes x 16 envs, 4 subframes | 18.2 |
| 3 processes x 16 envs, 4 subframes | 18.7 |
| 2 processes x 36 envs, 4 subframes | 11.9 |

Default: 2 processes x 16 envs, 2 subframes. Brev run (one plug per H200, from `~/doper`, with `~/cell` holding the stage files):

```bash
nohup scripts/brev_isaac_sfp.sh > work/isaac_sfp.log 2>&1 &   # SFP VM
nohup scripts/brev_isaac_sc.sh  > work/isaac_sc.log  2>&1 &   # SC VM
```

The pipeline installs Isaac Sim if it is missing, generates 30000 train images in 5 chunks (focal 0.7-1.45x the overhead camera) and 600 val images, merges them (`isaac/merge_coco.py`), and fine-tunes from `work/runs/<label>/best.pth` for 10 epochs at lr 2.5e-4. Output: `work/runs/isaac_<label>/best.pth` and `work/runs_isaac_<label>.tar`. The old Blender SFP renders are in `/mnt/Data/projects/forgis_hackathon_2026/datasets/doper_blender/sfp`.

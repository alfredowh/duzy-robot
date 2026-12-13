# NVIDIA DOPER for cable pickup

Start the DOPER work here. Keep this experiment in `cable-sim/doper/`. A separate experiment uses `../megapose/`. The wrist servo and the main simulation are also under active development. Read [the task guide](../README.md), [local instructions](../AGENTS.md) and [the challenge brief](../Challenge_2_Cable_insertion/cable_insertion_description.docx).

## Objective

Use [NVIDIA DOPER](https://github.com/NVlabs/DOPER) for a learned estimate of the parked plug and holder poses from the overhead RGB camera. The hackathon scores the use of NVIDIA tools in a learned policy. Record which model outputs actually control the grasp. DOPER predicts image keypoints and solves for pose. Its repository supplies training code and downloads pretrained backbone weights. Check availability of task checkpoints before planning the training run.

First measure localization on recorded frames. Then test the grasp pose in simulation. The SFP goes into the NIC at Port A. The duplex SC goes into the blue adapter at Port B. Leave the flexible cable off in the simulation. The wrist CNN already handles final alignment separately.

## Environment

The isolated Python 3.12 environment is at `.venv`. The NVIDIA package and weights are not installed yet. Run from this directory on a machine with network access. The upstream rendering recipes need Blender 4.2 LTS or later.

```bash
unset PYTHONPATH
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
git clone https://github.com/NVlabs/DOPER.git upstream
(cd upstream && uv sync --extra usd --extra keypoints)
source .venv/bin/activate
doper --help
```

Record the upstream revision, random seed, dataset split and model configuration. Keep the upstream checkout, weights and generated data separate from the shared simulator.

## Inputs and frames

- [Baseline cam1 RGB](../checks/insertion_clearance/SFP.png) has both plugs parked. [Second observation](../checks/insertion_clearance/SC.png) follows the SFP attempt. The arm can hide one holder. Use [the offset run](../checks/servo_offset_final/) to check transfer to a different board position.
- [Camera projection](../checks/insertion_clearance/SFP.json) contains the 3 × 4 world-to-pixel projection for the saved frame. The other fields are estimates. Use [recorded motion](../checks/insertion_clearance/motion.npz) and [the replay reader](../vision_video.py) only for scoring or generating labels. Use the sample before each RGB approach.
- The saved simulation uses an undistorted 1920 × 1200 pinhole. The [new real calibration](../../calibrations/overhead_camera_calibration.json) has different intrinsics, extrinsics and nonzero distortion. Match each image to its source. Rectify real frames before using a pinhole solver. The [real preview](../media/real_overhead.png) is only 385 × 241 and shows empty holders. It cannot validate grasp accuracy. The 1024 × 768 wrist camera uses a fisheye lens.
- [Organizer CAD](../Challenge_2_Cable_insertion/) includes the three-rail board, two-part holders, plug GLBs and STLs. Use [the assembled USD](../cable_station.usdc) for transforms, scale and orientation. Stage units are metres. The board top is 12 mm above its origin. Preserve each object's CAD-to-grasp transform if you centre or rescale the mesh.
- Under `/World/Station/Baseplate/` the holders are `SFPPark` and `SCPark`. The plug frames are `ParkedSFP/Geometry` and `ParkedSC/Geometry/SC_plug_connector`. Each has a Grip and Tip. See [grasp axes](../grasp.py), [existing estimator](../parked_pose.py) and [controller interface](../vision_run.py). Keep the extraction direction along the guide when the gripper tilts.

## First benchmark

Compare with [the blur experiment](../checks/holder_blur.txt). Train on multiple board poses and randomize plug seating, exposure, colour, blur, shadows, tape, cable occlusion and camera calibration. Split by scene. Include empty holders as negative examples. Test the first and second picks separately.

Report the number of accepted and rejected frames, holder and grasp errors in mm and degrees, inference time and the run command. Verify a CAD overlay before sending targets to a simulated arm. Keep simulator poses out of inference. Score extraction and final seating separately. Pose alone cannot verify latch engagement or retention.

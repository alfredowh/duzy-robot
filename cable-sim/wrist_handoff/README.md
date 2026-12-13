# Wrist visual servoing — start here

Handoff for the Forgis × NVIDIA Physical AI Hackathon, Challenge 2, 13 December 2026. All performance figures in this briefing come from synthetic images or Isaac Sim. No physical insertion rate was measured.

## Paste this into a new chat

> Continue the cable insertion visual servoing work in `/home/michal/code/forgis_hackathon_2026/duzy-robot/cable-sim`. Read `AGENTS.md` and all three files in `wrist_handoff/`. Keep the v5 SFP + v4 SC hybrid as the reference. The main open problem is a repeatable lateral error at the nominal board pose. SC v4 responds strongly to background pixels. Test where that bias comes from before training again. Keep both connector and socket visible, use wrist feedback for corrections, and reserve true simulation poses for labels, diagnostics and scoring. Keep large files on `/mnt/Data`. Give me copyable commands if you cannot run Isaac Sim or CUDA. Report both connectors seated in one run, tracking stops, contacts and crashes separately.

- [Experiments and evidence](EXPERIMENTS.md) gives the measured results, background tests, limitations and proposed next experiments.
- [Reproduction and operations](RUNBOOK.md) gives the model paths, GPU commands, data generation, Brev recovery and file map.

## What we built

The UF850 with a WSG50 gripper must extract both ends of a cable from holders and insert the SFP module into the NIC at Port A and the duplex SC plug into the adapter at Port B. The current demo runs SFP first. The task allows either order. The priority is one autonomous sequence at the team's board pose. Positions B and C are stretch goals.

The overhead camera can guide pickup and coarse approach. It cannot reliably tell us the exact pose of the connector inside the jaws. The original proposal was to learn the residual from a wrist image with simulator labels, then take another image after each small motion. We expanded this from XY and yaw to translation and rotation about all three axes. Classical RGB fitting still handles the coarse stage. The wrist loop uses a separate supervised CNN per connector. No VLA or reinforcement learning is needed to run it.

**Best tested combination** is `correction_data/hybrid_v5_v4/` with `SFP_relative192.pt` and `SC_relative256.pt`. It seated both in 8 of 22 completed trials, including 7 of 10 moved-board trials and 0 of 9 fixed-board random approaches. One additional simulation crashed. Seven of the eight dual successes had no monitored fixture contact. The nominal case failed. Do not present 70% as the overall rate.

## How the controller works

1. Estimate holder and plug from overhead RGB. Use a temporary assisted grasp in the simulation. Infer the socket pose from the holder fit and the CAD holder-to-port transform. Transfer above the port and approach to about 15 mm.
2. Render the calibrated wrist view. Predict a **correction to apply**, with its sign already encoded. The relative models return local XYZ in mm and a rotation vector in degrees. The frame moves with the hand and has its origin at the nominal tip. The target aligns the actual tip with the socket axis and preserves height. Local Z compensates for tilt and pivot error. It does not specify insertion depth.
3. Apply the increment to the measured TCP with `relative_servo.apply_relative`. Use the rotation vector as axis-angle. Do not add its components to Euler angles. The nominal grip transform comes from the reference replay in `checks/insertion_clearance/motion.npz`. No current true tip pose enters the standard wrist correction.
4. Re-image after each move. For the six-output models the gain is at most 0.8, with per-step limits of 3 mm and 2°. Stop when predicted translation norm is below 0.20 mm and predicted rotation norm below 0.22°. Abort if eight observations do not suffice. The controller also checks prediction bounds and approach height.
5. Descend along the estimated socket normal to a commanded depth of 40 mm for SFP or 14 mm for SC. The wrist CNN no longer corrects during descent. Stop if lateral TCP lag exceeds 2 mm or axial lag exceeds 3 mm. Release and score the final poses.

**The distinction that matters** is predicted convergence versus actual alignment. A model can output nearly zero because it has found a visually familiar image, while the tip is still displaced. A tracking stop during descent can be the first visible symptom. Do not increase the tracking limits to improve the score.

## Camera contract

Use the original distorted 1024 × 768 wrist image with calibration from `../calibrations/wrist_camera_calibration.json`. Check the mount and crop against a physical frame before deployment. The optical view is oblique. The useful region is above the image center.

| Model | Native crop from a full OpenCV BGR frame | Input |
|---|---|---|
| v3 jitter256 and v4 relative256 | `frame[152:408, 384:640]` | 256 × 256 grayscale |
| v5 relative192 | `frame[200:392, 416:608]` | 192 × 192 grayscale |

Pass the full BGR frame to `Predictor` when possible. It calls `correction_model.preprocess`. Convert RGB to BGR first. From the 256 crop, v5 takes `crop[48:240, 32:224]`. This preserves native pixels. Do not shrink the entire image, letterbox it or substitute a centered crop. The early 64 × 64 path lost spatial detail. Its effect on error was never isolated. The later 192 crop deliberately excludes the suspect left edge and still uses native resolution.

## What remains unproven

- The simulation used assisted grasps with the flexible cable off. The physical connector may slip. Cable loads, latch engagement and retention require separate tests.
- Fixtures can slide on rails and rotate in yaw. v5 varies them during training. The full demo still assumes the nominal fixture relationship for coarse targeting. Large independent offsets require separate port detection before wrist alignment.
- The moved-board sample covers a narrow band of negative Y. It does not represent every board pose. Nominal-board performance is the main blocker.
- The hybrid combines existing weights. It was never trained as a joint model. A new scene, camera, crop or grasp convention requires a fresh check.

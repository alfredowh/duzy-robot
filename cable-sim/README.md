# Challenge 2 — Cable insertion

Open [cable_cell.usda](cable_cell.usda) in Isaac Sim to load the complete cell. Keep the referenced files in place. To see the board by itself, open [cable_station.usdc](cable_station.usdc).

Both cable ends start in their holders, as in photo 19635. The SFP module goes into the NIC card at the rear left (Port A). The duplex SC plug goes into the blue adapter at the rear right (Port B). Either end can go first. A successful run removes both connectors from their holders and fully seats each connector in its port. The judge uses a light tug to check borderline insertions. [Organizer brief](Challenge_2_Cable_insertion/cable_insertion_description.docx) · [Task board CAD and part models](Challenge_2_Cable_insertion/README.md)

## Live demo

- Start with both connectors in their holders. The baseline goal is to complete both picks and insertions in one autonomous run at the team's board position. The stretch goal uses marked position B or C.
- Use the 10-minute demo window for autonomous runs. Reset parts between runs as necessary. The clock continues during resets. Teleoperation or touching a part during a run disqualifies that run.
- The judges record the best single-run result for each board position and count all attempts and successful runs. They also assess run quality, recovery, operator controls, creativity, and NVIDIA tools that feed into a learned policy. A learned policy is optional and affects the pipeline score.

## Geometry and scale

The scene uses the supplied three-rail board, 212.5 × 250 × 12 mm. It also uses the supplied holder meshes and the active GLB scenes for the NIC, blue adapter, SFP module, and SC plug. The adapter model includes its clamps. The USD stage uses metres and Z up. The origin is at the centre of the bottom face of the board. The cable holders are at the negative Y end.

With the holders on the near side and the NIC on the left, the SFP holder centre is 62 mm from the left board edge on the upper holder row. The SC holder centre is 172 mm from that edge on the lower row. The blue socket centre is 70 mm from the far board edge. The NIC uses the original CAD placement.

In the December 13 setup, the 290 × 30 × 30 mm aluminium foot is flush with the short table edge. The nearest end of the foot is 160 mm from the far long edge. The nearest board edges are 170 mm from that long edge and 295 mm from the short edge.

The model uses an estimated 1430 × 700 mm tabletop. It uses the prior robot base measurements of 820 mm from the far long edge, 405 mm from the short edge, and 30 mm above the white tabletop. Robot base yaw, holder yaw, camera mount shape, and cable shape are estimates. The December 13 station photos show the profile and board orientation.

## Rebuild and render

From this directory, run the following commands. The first command needs Python with OpenUSD, NumPy, SciPy, and Pillow. The second uses the local Isaac Sim installation and an RTX GPU.

```bash
python build_scene.py
~/isaacsim/python.sh render_scene.py --with-cable
```

The still renderer uses RTX path tracing, 64 samples per pixel, six light bounces, and denoising. Use `--realtime` for a fast preview. For the same rendering method in the Isaac Sim viewport, select **RTX - Interactive (Path Tracing)**. The dome uses a 1K copy of an indoor lighting panorama from the local Isaac Sim installation. The panorama approximates indoor reflections. A patch from the board photo controls the roughness of the black plate. [Photo Studio 01 by Sergej Majboroda, CC0](https://polyhaven.com/a/photo_studio_01)

The renderer saves the [overhead board view](media/overhead.png) and two views of the board at an angle. [Board overview](media/board_oblique.png) · [Board detail](media/board_detail.png). Use `--cell --with-cable` for the cell overview, the [jaw close-up](media/gripper_jaws.png), and both mounted cameras.

## Physics

Press **Play** to run the scene. The table, board, holders, NIC, and SC adapter have fixed collision shapes. The fixture meshes keep the openings in the sockets. Each plug is a movable rigid body. The SFP shell and latch have separate box colliders. Its two boots have cylinder colliders. The SC plug has separate hollow noses, ferrules, and colliders for its body and boots. The adapter has two guide channels, a centre divider, two alignment sleeves, and a stop. These simplified surfaces let the ferrules enter the sleeves.

The saved USD asset includes the cable. The insertion and rendering scripts disable the cable in the session layer by default. To include it in an insertion run, add `--with-cable`. The two plugs remain dynamic in both modes.

The cable uses one chain of 30 rigid links. Each link carries two orange capsules that touch other objects. Ball joints connect the links to each other and to both plugs. The solver uses gravity of 9.81 m/s² and 240 steps per second. The assumed masses are 18 g for the SFP plug, 9 g for the SC plug, and 8 g per metre for the cable. Cable stiffness, insertion force, and retention force have not been measured.

Run the simulation check from this directory:

```bash
~/isaacsim/python.sh check_physics.py
```

The check lets the assembly settle for two seconds. It checks contact with both holders and the table. It then sets a release velocity along each holder opening, measures plug travel, and checks the gap at each joint. The test uses a temporary session layer. [Board physics results](checks/physics_check.txt)

## Full robot cell

The builder composes the board, robot, and gripper in `cable_cell.usda`. The board remains at the origin. The white worktable supports the board and camera post. The adjacent bench supports the robot, perforated mounting plate, and controller. The table frames, floor, and camera mounts have collision shapes. Capsules follow the signal leads and arm harness. The table and post colliders cover the painted hole marks, slot marks, and vent marks.

Select **CellView** to inspect the whole station. The two RGB cameras are at these paths:

| Camera | RGB size | USD path | Saved view |
| --- | --- | --- | --- |
| Fixed post (cam1) | 1920 × 1200 | `/World/Cell/CameraPost/Camera/RGB` | [Post view](media/mast_camera.png) |
| Wrist | 1024 × 768 | `/World/Cell/UF850/WSG50/WristCamera/RGB` | [Wrist view](media/wrist_camera.png) |

The cell references NVIDIA’s Isaac Sim 6.2 UF850 model at `assets/nvidia/uf850/uf850.usd`. Its native PhysX articulation supplies all six joints, links, collision shapes, and drives. The cell sets the base and joint poses to match the photo. The catalog identifies the model as UF850. The specific “850 3” hardware revision remains unverified. The asset and its configuration layers are stored locally for offline use. NVIDIA lists the asset under its 3D Content Sharing Agreement. [NVIDIA catalog](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots.html) · [Original USD](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Robots/Ufactory/uf850/uf850.usd)

The SCHUNK WSG 50 attaches to the native `Arm/link6` flange. Its two slide drives use metres. Set their targets to opposite halves of the desired opening. The repaired gripper midpoint is 78 mm from the left housing edge in the wrist view. On the 146 mm housing this gives a −5 mm offset on housing X. Both slide anchors and `WSG50/GraspTCP` use this offset. The initial slide separation is 44 mm. The full cover is the default and gives a 44 mm gap between its flat faces. To change both tips, select `/World/Cell/UF850` and set the `fingerTips` variant before starting the simulation. With the contact tips removed, the minimum finger clearance is 50 mm. [Gripper geometry and licence](assets/gripper/README.md)

The wrist F/T adapter has an estimated shape and a fixed joint named `WristFT`. The check reads all six reaction components at this joint from the PhysX articulation. Sensor calibration, noise, and hardware force readings are unverified. [Simulation results](checks/cell_physics_check.txt)

The fixed camera uses the December 13 cam1 calibration. The build converts the robot-base pose from OpenCV optical axes to USD camera axes. It sets the USD camera intrinsics and the OpenCV pinhole distortion for Isaac Sim. Run `python build_cell.py` after a calibration update. [Cam1 calibration](../calibrations/overhead_camera_calibration.json)

The build converts the calibrated wrist TCP pose to the USD camera frame and sets the wrist near clip to 0.01 m. The calibration estimates the mount pose to within 1–2 cm and 1°. The overview camera is a separate inspection view. [Wrist camera calibration](../calibrations/wrist_camera_calibration.json)

To rebuild, render, and check the full cell, run these commands from this directory.

```bash
python build_cell.py
~/isaacsim/python.sh render_scene.py --cell --with-cable
~/isaacsim/python.sh check_cell.py
```

The check runs a base joint move and a jaw closing command in a temporary simulation layer. It measures tool travel and jaw gap, checks the wrist camera frame, and checks that both parked plugs stay in their holders. [Cell overview](media/cell_overview.png)

## Compare the RGB views with the cell photos

Run `python render_reference.py` with OpenUSD, SciPy, NumPy, OpenCV with ArUco, PyOpenGL and Mesa EGL. The script saves the [overhead image](media/sim_overhead.png) and the [wrist image](media/sim_wrist.png). If both photos are present, it uses Pillow and the Lato font to make the [comparison](media/camera_comparison.png).

The preview uses an estimated arm pose, a 5 mm jaw gap, the calibration card and the SFP on the table. The SC plug is out of view. These changes apply only to the preview. The motion demo starts with both plugs in their holders.

The Mesa renderer approximates exposure, colour balance, lens blur, dark corners and fixed sensor noise from the photos. It applies the wrist effects after fisheye projection. These settings apply to the RGB observations and replay. They do not change the USD camera calibration, collision shapes or RTX viewport.

The [first camera test](media/camera_demo.mp4) shows the contacts before the grasp changes. Both insertions failed in that [test](checks/camera_demo.txt).

## RGB pick and ground-truth insertion

[Four camera views](media/insertion_clearance.mp4) · [RGB estimates](media/insertion_clearance.png) · [Simulation and offline tests](checks/insertion_clearance.txt)

Both plugs passed the final pose check at the baseline and at two test offsets. The contact monitor reported no contact between the arm and either port fixture or the camera post. It also reported no contact with the wrist camera or bracket. The controller uses these motions.

- For the SFP, tilt the gripper 8° about the jaw closing axis to move link 4 away from the overhead camera. Open the jaws to 26 mm at release to clear the NIC clamp.
- Move the tool above the SC holder before turning the wrist. For the SC plug, rotate the gripper 180° about the pull axis to put the wrist camera on the side opposite the NIC. Tilt the gripper 4° away from the post.
- Keep the pull direction along each holder guide. The gripper tilt does not change this direction. The simulation log reports contacts with the cameras, post and port fixtures separately from the plug pose checks.

Run these commands in this directory. Use Isaac Sim Python for the robot. For the other commands, use Python with OpenUSD, NumPy, SciPy, OpenCV, PyOpenGL and Pillow. The headless camera uses Mesa EGL. The replay uses FFmpeg with libx264 and the Ubuntu Lato fonts.

```bash
python check_parked_pose.py
~/isaacsim/python.sh insert_plugs.py --vision /tmp/cable-pick
python vision_video.py /tmp/cable-pick media/insertion_clearance.mp4
```

To test a board offset in millimetres and degrees, run the command below. It moves the board and both plugs in the session layer. The estimator does not receive the offset.

```bash
~/isaacsim/python.sh insert_plugs.py --vision /tmp/cable-offset --board 12 -16 7
```

- The estimator uses only the 1920 × 1200 overhead image before each pick. The wrist camera supplies a 1024 × 768 view for inspection. The software renderer supplies rectified overhead images with the calibrated intrinsics. It uses the calibrated OpenCV fisheye model for the wrist camera.
- `parked_pose.py` projects the separate CAD assembly in `cable_station.usdc` to make local edge templates. The renderer uses depth to shade the scene and to build CAD templates. The pose fit uses only RGB, camera calibration and the templates. It searches for the clamps across the image over ±20° of yaw. It assumes a level board with a known top height. It refines each plug pose near the nominal pose in its clamp. If fewer than 85% of the plug samples match edges, it also tries initial positions 1 mm to each side along the local Y axis of the clamp. It selects the fit with the lowest cost and rejects weak edge matches.
- The first image locates both fixed clamps. The arm can hide part of the SC clamp after the SFP insertion. The second image updates the SC plug pose. The estimator uses the first measurement of the fixed SC clamp.
- The controller uses the estimated plug frame for the grasp and the clamp frame for the pull direction. It corrects arm drive error from the measured tool pose. The simulator scores the estimates and checks the grasp before it adds the temporary fixed joint. The joint uses the actual relative pose. It does not move the plug into the jaws.
- Without `--servo`, the controller uses ground truth for transfer and insertion after extraction. Both plugs must pass the final pose checks after release. The simulation does not check latch engagement or retention force.
- The output directory contains the two input PNGs, the estimated poses in JSON and `motion.npz` for the replay. Each pose maps local coordinates to world coordinates in metres. The pull vector has unit length. The score is the fraction of projected CAD samples within 2.5 pixels of an image edge.

The recording shows all four views at the same time. It preserves the native pixels of both RGB feeds. The wrist view moves with the gripper. The overhead and both side cameras stay fixed. The replay uses one sample every 10 physics steps for real-time playback at 24 frames per second. It saves the pose overlay as a separate PNG.

The [baseline recording](checks/insertion_clearance/) contains the images, estimates and measured motion. To render it again, use `checks/insertion_clearance` as the input directory for `vision_video.py`.

These tests use the same CAD and camera calibration for the templates and simulated images. They do not measure performance on real camera images.

## Fused networks as skills for an orchestrator (Cosmos)

Four networks (SFP and SC, each coarse and fine) read the fixed overhead camera (cam1) and the wrist camera (cam2). They align a held plug to a port or start holder, or the open gripper to a plug sitting in one, to about 0.2–0.3 mm. They were trained in simulation on the repaired gripper. [`fusion_skills.py`](fusion_skills.py) wraps them as skills that return JSON. Any orchestrator can call them; [`cosmos_orchestrator.py`](cosmos_orchestrator.py) is the Cosmos Reason loop. Cosmos decides what happens next and checks the result. The networks do the last few centimetres.

| Skill | Does | Precondition |
| --- | --- | --- |
| `ready(plug, target, mode)` | One look, no motion. Returns `in_range`, the predicted offset and the network's uncertainty | — |
| `align_and_pick(plug, target)` | Opens the gripper, aligns it to the plug, slides down, closes, checks the grip width, pulls out along the socket axis | Open gripper about 25–50 mm in front of the plug, within ±20 mm and ±20° |
| `align_and_insert(plug, target)` | Aligns the plug, slides in to the seated depth, releases, backs out 40 mm | Plug held about 25–50 mm in front of the target, within ±20 mm and ±20° |
| `abort()` | Stops the arm | — |

`plug` is `SFP` or `SC`. `target` is `port` (SFP: Port A, the left cage; SC: the SC port) or `holder` (the plug's start holder; the axis is the 45° slot). `fusion_skills.TOOLS` describes the skills in the OpenAI tools format.

Python:

```python
import sys; sys.path.insert(0, "cable-sim")
from fusion_skills import Skills
sk = Skills(weights="cable-sim/fusion_runs/<run>/results")
print(sk.ready("SFP", "holder", "pick"))
print(sk.align_and_pick("SFP", "holder"))                 # asks Enter before every motion
print(sk.align_and_insert("SFP", "port", confirm=False))  # no prompts: someone must be at the e-stop
```

Cosmos loop. Cosmos Reason is served with an OpenAI-compatible endpoint, as in PR #11:

```bash
set -a; . ~/.config/forgis/cell.env; set +a                    # CELL_HOST, CELL_TOKEN (never in the repo)
export COSMOS_ENDPOINT=http://127.0.0.1:8000/v1
export FUSION_WEIGHTS=cable-sim/fusion_runs/<run>/results
cp cable-sim/cosmos_moves.example.json cable-sim/cosmos_moves.json   # coarse moves Cosmos may call by name; edit
PYTHONPATH=Hackathon-NvidiaxForgis-CellsAPI cable-sim/.venv/bin/python cable-sim/cosmos_orchestrator.py \
    --moves cable-sim/cosmos_moves.json --goal "Take the SFP out of its holder and insert it into Port A." --log runs/cosmos1
# without a robot: Cosmos decides on saved images and every skill is simulated
cable-sim/.venv/bin/python cable-sim/cosmos_orchestrator.py --dry-run --cam1 a.jpg --cam2 b.jpg
```

- **How it works:** each step sends Cosmos the goal, the last results and the two camera images. Cosmos answers `{"skill": ..., "args": ..., "why": ...}`, and the loop runs the skill and feeds the result back.
- **The code enforces the rules, not Cosmos:**
  - only known skills and moves are run;
  - at most `--max-steps` steps;
  - two failures in a row stop the arm;
  - every motion waits for Enter unless `--auto` (then someone must be at the e-stop).
- **Moves** are coarse motions without vision, such as PR #11's `rounds.py --to-port`, listed by name in `cosmos_moves.json`. Names starting with `_` are ignored.
- **Before the first slide-in on a target:** record the seated pose once. Click the plug fully in, close the gripper in freedrive, then run:

  ```bash
  fusion_dryrun.py --plug SFP --target port --record-seated cable-sim/seated/seated_SFP_port.json
  ```

  Skills read `seated/seated_<PLUG>_<target>.json` (or `FUSION_SEATED_DIR`). The final slide then ends at the real seated depth instead of the CAD's.
- **Cosmos or another orchestrator on a different machine:** run the skills as an HTTP service, as described in [`SKILL_SERVER.md`](SKILL_SERVER.md) (`skill_server.py`, token-protected; the client example is `skill_client_example.py`).
- **Step by step without Cosmos:** `fusion_execute.py`. **Measure the real error with no motion:** `fusion_dryrun.py`. **Simulation check per task:** `sim_closed_loop.py --task port-insert|holder-insert|holder-pick|port-pick`. More detail is in [`FUSION_RUNBOOK.md`](FUSION_RUNBOOK.md).

## Wrist CNN insertion

Run from `cable-sim`. Set `CORRECTION_SITE` to a directory with PyTorch for the Python version in Isaac Sim. The example uses the local training environment. The two trained `jitter256` checkpoints must be in `correction_models_cuda/`. Inference runs on the CPU.

```bash
export CORRECTION_SITE="$HOME/code/intel_hackathon_2026/sim-vla/.venv/lib/python3.12/site-packages"
~/isaacsim/python.sh insert_plugs.py --vision /tmp/wrist-run --servo --approach-error 3 -2 2
python check_servo.py /tmp/wrist-run
python vision_video.py /tmp/wrist-run /tmp/wrist-run.mp4
```

Omit `--approach-error` for the nominal approach. This test option adds X and Y in mm and yaw in degrees to the first wrist waypoint. It does not change the board. Use `--board 12 -16 7` to move the board independently.

- The overhead RGB estimate locates the holder. A separate CAD assembly gives the transform from holder to socket. The fixed hand-to-tip calibration comes from the same reference grasps used for training in `checks/insertion_clearance/motion.npz`. No current socket or plug pose enters the transfer or insertion controller.
- At a nominal tip height of 15 mm, the controller samples the calibrated 256 × 256 camera crop and saves each input as a PNG. It applies the CNN corrections in socket axes about the estimated tip. The maximum lateral step is 3 mm. The controller stops alignment when the predicted lateral correction is below 0.20 mm and yaw is below 0.22°. It rejects invalid predictions and stops after eight observations.
- During descent, the controller uses the socket axis, nominal insertion depth and measured TCP feedback. It stops if the TCP lags by more than 3 mm or moves more than 2 mm laterally from the command. The CNN does not control depth, pitch or roll.
- The simulator still uses object poses to check extraction, attach the temporary grasp joint and score the run. The separate `check_servo.py` script measures the last recorded pose before descent. Replay images show the full camera view. Use the saved wrist crops for the exact CNN input.
- The cable is off by default. A pose pass does not verify latch engagement or retention.

## Ground-truth cable insertion

Run these commands from this directory. The first runs the robot. Add `--gui` for the Isaac Sim window. Add `--video media/insertion.mp4` to save a two-camera replay. The second command tests socket clearance separately.

```bash
~/isaacsim/python.sh insert_plugs.py
~/isaacsim/python.sh insert_plugs.py --fit-only
```

The script reads the plug, grasp, and socket frames from USD. Inverse kinematics supplies joint targets for the UF850. The WSG 50 closes on each plug. A temporary fixed joint assists the grasp during extraction and insertion. At release, the script keeps the compensated arm targets while the jaws open. It then removes the temporary joint. If the approach stops early, the script first resets the drives to the measured arm angles. The two plugs stay dynamic. The flexible cable is off by default. The script changes arm drive settings for this demonstration in the session layer.

The arm extracts the plug along the holder axis, lifts it, aligns it above the correct port, and advances in 2 mm steps. It stops the approach if lateral error exceeds 2 mm or the measured tip falls more than 3 mm behind the command. The final check uses tip depth, lateral offset, and orientation after both releases. It does not test latch engagement or retention force.

The contact offset is 0.05 mm per task collider. The rest offset is zero. For the fit check, the script disconnects the cable and places each plug tip 1 mm above its port. It first offsets both plugs 6.35 mm to check that the rims block entry. It then aligns both plugs and lets gravity move them into the sockets. It measures the free entry depth with contact active. The SFP guide axis follows the 0.774° cage tilt in the CAD. The SFP collision shell uses a 13.3 × 7.85 mm cross section. The SC openings measure 9.4 × 7.7 mm on 12.7 mm centres. These dimensions apply to the simulation model.

[Insertion and collision checks](checks/insertion_check.txt)

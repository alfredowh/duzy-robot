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

In the full cell, the far board edge touches the inner face of the 290 × 30 × 30 mm aluminium foot. The left end of the foot aligns with the left board edge. The outer face of the foot is flush with the far long table edge. The other end is 275 mm from the nearest short table edge. The robot base centre is 820 mm from the far long edge and 405 mm from the same short edge. The model puts its mounting face 30 mm above the white tabletop. The fixed camera optical centre is 870 mm above the tabletop.

The model uses an estimated 1430 × 700 mm tabletop. Camera aim, horizontal lens offset, robot base yaw, holder yaw, and cable shape are estimates. Photos 19635–19646 and the two station photos from December 12 supply the visual references.

## Rebuild and render

From this directory, run the following commands. The first command needs Python with OpenUSD, NumPy, SciPy, and Pillow. The second uses the local Isaac Sim installation and an RTX GPU.

```bash
python build_scene.py
~/isaacsim/python.sh render_scene.py
```

The renderer saves the [overhead board view](media/overhead.png). Use `--cell` for the cell overview and both mounted cameras.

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

The SCHUNK WSG 50 attaches to the native `Arm/link6` flange. Its two slide drives use metres. Set their targets to opposite halves of the desired opening. The initial jaw gap is 44 mm. [Gripper geometry and licence](assets/gripper/README.md)

The wrist F/T adapter has an estimated shape and a fixed joint named `WristFT`. The check reads all six reaction components at this joint from the PhysX articulation. Sensor calibration, noise, and hardware force readings are unverified. [Simulation results](checks/cell_physics_check.txt) The fixed camera lens uses estimated parameters. The wrist camera uses the [cell calibration](../calibrations/wrist_camera_calibration.json). The build converts the calibrated TCP pose to the USD camera frame and sets the wrist near clip to 0.01 m. The calibration estimates the mount pose to within 1–2 cm and 1°. The overview camera is a separate inspection view. The build preserves the three-rail cable board from the earlier scene.

To rebuild, render, and check the full cell, run these commands from this directory.

```bash
python build_cell.py
~/isaacsim/python.sh render_scene.py --cell
~/isaacsim/python.sh check_cell.py
```

The check runs a base joint move and a jaw closing command in a temporary simulation layer. It measures tool travel and jaw gap, checks the wrist camera frame, and checks that both parked plugs stay in their holders. [Cell overview](media/cell_overview.png)

## RGB pick and ground-truth insertion

[Baseline replay](media/rgb_pick.mp4) · [Offset replay](media/rgb_offset.mp4) · [Inspect the RGB fits](media/rgb_pick.png) · [Simulation log](checks/rgb_pick.txt) · [Offline tests](checks/parked_pose_check.txt)

Run these commands in this directory. Use Isaac Sim Python for the robot. For the other commands, use Python with OpenUSD, NumPy, SciPy, OpenCV, PyOpenGL and Pillow. The headless camera uses Mesa EGL. The replay uses FFmpeg with libx264 and the Ubuntu Lato fonts.

```bash
python check_parked_pose.py
~/isaacsim/python.sh insert_plugs.py --vision /tmp/cable-pick
python vision_video.py /tmp/cable-pick media/rgb_pick.mp4
```

To test a board offset in millimetres and degrees, run the command below. It moves the board and both plugs in the session layer. The estimator does not receive the offset.

```bash
~/isaacsim/python.sh insert_plugs.py --vision /tmp/cable-offset --board 12 -16 7
```

- The estimator uses only the 1920 × 1200 overhead image before each pick. The wrist camera supplies a 1024 × 768 view for inspection. The software renderer uses the USD lens settings. It uses a pinhole model for the overhead camera and the calibrated OpenCV fisheye model for the wrist camera.
- `parked_pose.py` projects the separate CAD assembly in `cable_station.usdc` to make local edge templates. Only this template step uses a depth buffer. The estimator uses RGB and camera calibration. It searches for the clamps across the image over ±20° of yaw. It assumes a level board with a known top height. It refines each plug pose near the nominal pose in its clamp. It rejects weak edge matches.
- The first image locates both fixed clamps. The arm can hide part of the SC clamp after the SFP insertion. The second image updates the SC plug pose. The estimator uses the first measurement of the fixed SC clamp.
- The controller uses the estimated plug frame for the grasp and the clamp frame for the pull direction. It corrects arm drive error from the measured tool pose. The simulator scores the estimates and checks the grasp before it adds the temporary fixed joint. The joint uses the actual relative pose. It does not move the plug into the jaws.
- After extraction, the controller uses ground truth for transfer and insertion. Both plugs must pass the final pose checks after release. The simulation does not check latch engagement or retention force.
- The output directory contains the two input PNGs, the estimated poses in JSON and `motion.npz` for the replay. Each pose maps local coordinates to world coordinates in metres. The pull vector has unit length. The score is the fraction of projected CAD samples within 2.5 pixels of an image edge.

The recording shows all four views at the same time. It preserves the native pixels of both RGB feeds. The wrist view moves with the gripper. The overhead and both side cameras stay fixed. The replay uses one sample every 10 physics steps for real-time playback at 24 frames per second. It saves the pose overlay as a separate PNG.

The [baseline recording](checks/rgb_baseline/) contains the images, estimates and motion from the first replay. To render it again, use `checks/rgb_baseline` as the input directory for `vision_video.py`.

These tests use the same CAD and camera calibration for the templates and simulated images. They do not measure performance on real camera images.

## Ground-truth cable insertion

Run these commands from this directory. The first runs the robot. Add `--gui` for the Isaac Sim window. Add `--video media/insertion.mp4` to save a two-camera replay. The second command tests socket clearance separately.

```bash
~/isaacsim/python.sh insert_plugs.py
~/isaacsim/python.sh insert_plugs.py --fit-only
```

The script reads the plug, grasp, and socket frames from USD. Inverse kinematics supplies joint targets for the UF850. The WSG 50 closes on each plug. A temporary fixed joint assists the grasp during extraction and insertion. At release, the script holds the measured arm angles, opens the jaws, and removes the temporary joint. The two plugs stay dynamic. The flexible cable is off by default. The script changes arm drive settings for this demonstration in the session layer.

The arm extracts the plug along the holder axis, lifts it, aligns it above the correct port, and advances in 2 mm steps. It stops the approach if lateral error exceeds 2 mm or the measured tip falls more than 3 mm behind the command. The final check uses tip depth, lateral offset, and orientation after both releases. It does not test latch engagement or retention force.

The contact offset is 0.05 mm per task collider. The rest offset is zero. For the fit check, the script disconnects the cable and places each plug tip 1 mm above its port. It first offsets both plugs 6.35 mm to check that the rims block entry. It then aligns both plugs and lets gravity move them into the sockets. It measures the free entry depth with contact active. The SFP guide axis follows the 0.774° cage tilt in the CAD. The SFP collision shell uses a 13.3 × 7.85 mm cross section. The SC openings measure 9.4 × 7.7 mm on 12.7 mm centres. These dimensions apply to the simulation model.

[Insertion and collision checks](checks/insertion_check.txt)

# KIT-ADR-011 - Calibrate both cameras now, our own way with the ChArUco boards on the table, without changing the organisers' calibration

**Status:** ACCEPTED
**Date:** 2026-12-12
**Deciders:** owner, 2026-12-12 ("ok to teraz bede chciala ... zrobic kalibracje, z pomoca Claude zrobimy kalibracje tak aby nie ruszac ... aruco, masz na stole przy robocie tablice i zrobisz kilka przejazdow i na zywo maja sie obrazy obserwowac, skalibruj ... masz juz dostep i chce by to bylo zadanie do tasku i jak najszybciej mamy je wykonac i dawaj")
**Relation:** KIT-ADR-008, KIT-ADR-009, KIT-ADR-010

## Context

Owner order 2026-12-12 evening after the discussion of whether calibration is needed (it is the hedge for board positions B/C and for the learned models).

## Decision

Now: calibrate cam1 (fixed top, Basler) and cam2 (gripper, Lucid fisheye) of cell 04 with the ChArUco boards already on the table. The robot drives slowly through 15-20 poses over the boards (someone at the E-stop, only one program commands the arm, pedal/SpaceMouse STOP live); at each pose we capture cam1 + cam2 and the controller TCP pose, shown LIVE on the laptop (both images with the detected corners). On the laptop (OpenCV): intrinsics (cam2 fisheye model), cam1 extrinsics to the robot base, cam2 hand-eye to the flange; results with reprojection errors go to our world model (TASK-realization/code/sim/world/cell04_world.yaml) and TASK-realization/configs/; NOTHING is written to the cell or the Jetson (no cell.calibrate save, the organisers' calibration stays untouched). Task 01.1.T7, as fast as possible.

## Consequences

Written the same turn as the instruction; the code that implements it follows or travels in the same commit.

## Amendment 1 (2026-12-12 evening)

Owner (via the conductor): "robisz przejazdy pod roznymi katami i zapisujesz odczyty i tak robisz model kompensacji i kalibracji markerow" - besides the calibration, every reading (cam1 + cam2 image, TCP pose, joints) is kept and a compensation model is fitted: the per-pose residual of the board seen through robot + hand-eye against its mean, and a correction only if it is consistent (leave-one-out better than the constant model). Owner: "nie dotykac, sam skalibruj jak najszybciej" - the board stays where it lies; one large ChArUco board (5 x 7 squares, DICT_4X4_50) was used.

Done this way (implementation facts, code/vision/calibration/):
- Board size from BB's ruler: marker 21 x 21 mm (nominal 22) -> scale 0.9545, square 28.6 mm. The scale the robot chain would prefer is only reported, never used.
- The pedal STOP link was LOST during the run; BB confirmed a person at the E-stop and the run went on with the E-stop plus the script's own stop() on any anomaly.
- move_l poses from tilts drove J5 toward 0 (the guard stopped at -8.5 deg); the rest were planned in joint space (sample_joints.py: FK of the world model, |J5| >= 15 deg, J4/J6 near the start, the board projected into cam2 before moving) and driven with move_j <= 0.3 rad/s.
- The cam1 camera node stopped answering during the run (organisers' side): cam1 has 9 views of the static board, which is all a static board gives; cam1 intrinsics stay nominal (one static view cannot calibrate them).

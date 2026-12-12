# Cell 04 calibration run 2 (2026-12-12)

Data of the camera calibration in `TASK-realization/configs/calibration/cell04_cameras.yaml` (KIT-ADR-011).
14 joint-space poses (`joints.json`, from `sample_joints.py`) over the ChArUco board lying fixed on the table
(5 x 7 squares, DICT_4X4_50, squares 28.5 mm and markers 21 mm by calipers).

- `pose_NN_cam1.jpg` (1920 x 1200), `pose_NN_cam2.jpg` (2048 x 1536): the images at pose NN.
- `poses.jsonl`: per pose the controller `tcp_pose` and joints before and after the images, corners found per camera.
- `solve.json`: everything `solve.py` computed (intrinsics, hand-eye of every method, leave-one-out check, compensation).
- `check_cam1_tcp_NN.jpg`: the controller TCP projected into cam1 (off-image: cam1 was moved and no longer sees the gripper).

Reproduce: `python code/vision/calibration/solve.py <this folder>` (the published result also used the cam2 views of
run 1 for the intrinsics only, `--intrinsics-from`; run 1 is not included because the board moved during it).

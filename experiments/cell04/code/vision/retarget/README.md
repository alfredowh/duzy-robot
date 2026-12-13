# Retarget the taught program to a moved task board (KIT-ADR-008, KIT-ADR-011 am. 2)

Coarse correction from the cameras; the fine alignment at the port stays with the cam2 servo (`code/vision/servo`).
Nothing here moves the arm.

Board gate (KIT-ADR-012 am.3, team): the output program carries `board_ref.json` (the source board moved by D; source without one = the OLD run-5 board) and `--to-world` takes D from the source board to the world board of cell04_world.yaml; `code/vision/board_ref.py` refuses motion from any program more than 10 mm / 2 deg off the world board.

1. **Where is the board now** (`board_shift.py`, cam1): the board outline is segmented in the clean reference image only
   (V < 90 inside the lens circle, border-touching blobs dropped, blobs split by tape joined); its motion into the current
   image comes from ORB features inside that outline, RANSAC similarity (hands, cables, parts moved on the board are
   outliers; refused under 25 inliers). The reference and moved outline corners are back-projected onto the board-top plane
   with the cam1 calibration (`configs/calibration/cell04_cameras.yaml`) and the planar rigid fit gives the shift. Checked
   2026-12-12: live frame with a hand and the cable over the board, board not moved: -0.3 / -0.5 mm, 0.15 deg (665 inliers);
   a synthetic 40 / 25 px + 2 deg move is recovered within 0.04 mm / 0.01 deg. Output: base-frame rigid shift `D` (dx, dy, dyaw about z). Differential, so cam1's
   nominal intrinsics mostly cancel. Reference image: `local-only/calibration/20261212-run2/pose_00_cam1.jpg` (cam1 as
   mounted since 2026-12-12 ~20:40; if cam1 moves again, take a new reference with the board in its model position).

       ~/venvs/cell/bin/python -c "import os; from cell_api import Cell; c=Cell(os.environ['CELL_HOST'], os.environ['CELL_TOKEN']); open('/tmp/now_cam1.jpg','wb').write(c.image('cam1'))"
       ~/venvs/sim/bin/python code/vision/retarget/board_shift.py --ref <ref.jpg> --now /tmp/now_cam1.jpg --debug /tmp/shift.jpg > shift.json

2. **Move the program** (`retarget_program.py`): every key pose and trajectory sample anchored on the board (board, port_a,
   sfp_grip_parked; from `code/sim/world/trajectories/pullplace_ref.json`) gets `tcp_new = D @ tcp_old` and new joints by
   differential IK on the world FK seeded at the old joints (the FK's absolute error cancels). Near the wrist singularity
   (|J5| < 10 deg, the taught grasp poses) J4 is held (weight 0.05) so the forearm does not swing; the orientation
   residual this leaves is reported, and the program is refused above 0.5 mm or 1.5 deg (contact poses) / 3 deg (transit poses), or when |J5| drops below 10 deg.

       ~/venvs/sim/bin/python code/vision/retarget/retarget_program.py programs/pullplace-reference --shift shift.json --out programs/pullplace-retargeted-<tag>
       ~/venvs/cell/bin/python code/cell/tools/replay.py programs/pullplace-retargeted-<tag> --dry-run

Limits: one rigid shift for everything on the board (holders and the NIC taped to it move with it); a holder moved on the
board by itself is not seen; cam1 back-projection assumes the board top 10 mm above the table (a ~2 % scale on the shift).

# Cell 04 camera calibrations (copies; the sources stay with their authors)

| File | Author, source | What | Accuracy (author's own) |
|---|---|---|---|
| `cell04_cameras.yaml` | BB, PR #6 (JabamaRnD:bb/camera-calibration, commit 2406498, 2026-12-12 20:48), KIT-ADR-011 in BB's numbering | cam2 (wrist) intrinsics (rational, 2048x1536) + hand-eye `T_tcp_cam` / `T_flange_cam`; cam1 `T_base_cam` (nominal intrinsics; cam1 was moved during the session); the ChArUco board in the base frame | cam2 0.89 px rms; hand-eye 2.0 mm rms, 2.3 mm leave-one-out |
| `wrist_camera_calibration_michal.json` | Michał, branch feature/cable-insertion-sim, commit 6b33ea2 (2026-12-12 21:04) | cam2 fisheye intrinsics at 1024x768 + `tool_from_camera`, Isaac Sim lens settings | ~1-2 cm / ~1 deg |

**Decision (alfredo, 2026-12-12 22:30): the twin uses BB's poses (wrist `T_tcp_cam`, cam1 `T_base_cam`) in Michał's
scene (his single cell scene and lens settings).** The two wrist hand-eyes differ by 19.0 mm / 2.91 deg (BB's PR names
Michał's value as the organisers' tool result). Both put the table top 39-42 mm below the robot base frame.

Frames: tool / TCP = the frame of the cell's `state()['tcp_pose']` (0.172 m from the flange); camera = OpenCV optical
frame (x right, y down, z forward); metres, quaternions x y z w.

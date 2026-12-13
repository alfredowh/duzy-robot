# scportb-world-1311-live

**LIVE, world-frame poses, untaught (KIT-ADR-008 am.26, BB: real runs without the sim today).** A copy of scportb-world-1235-sim with `sim_only` removed; the grasp and the seat come from the world model (sc_grip_parked LOW confidence, port_b medium), never touched by a person. Person at the pedal. Cell numbers (plug_profile.py, --plug sc): grip window 25-31 mm, release 41.5 mm / 20 N (closed ~28.4 mm + 13 mm), close 0 mm 40 N.


| pose | anchor | TCP mm | IK mm / deg | J5 deg | max dq deg | J6 step | guard | swept |
|---|---|---|---|---|---|---|---|---|
| start | base | [393.4, 66.8, 366.1] | 0.0 / 0.0 | -0.7 (<10) | - | - | OK | - |
| pre_connector1 | holder_sc | [412.2, -69.5, 475.7] | 0.0 / 0.0 | -69.0 | 82.0 | -8.1 | OK | True |
| approach1 | holder_sc | [412.2, -69.5, 10.7] | 0.0 / 0.001 | -6.0 (<10) | 63.0 | -0.0 | OK | True |
| grasp1 | holder_sc | [412.2, -69.5, 10.7] | 0.0 / 0.0 | -6.0 (<10) | 0.0 | 0.0 | OK | True |
| pull_out | holder_sc | [412.2, -69.5, 35.7] | 0.0 / 0.0 | -9.0 (<10) | 3.8 | 0.0 | OK | True |
| lift_up | holder_sc | [412.2, -69.5, 160.7] | 0.0 / 0.0 | -26.0 | 17.1 | 0.0 | OK | True |
| lin_pre_insert | port_b | [578.3, -35.9, 91.1] | 0.0 / 0.0 | -27.5 | 27.0 | 6.0 | OK | True |
| lin_at_port2 | port_b | [578.3, -35.9, 31.1] | 0.0 / 0.0 | -21.9 | 6.3 | 0.0 | OK | True |
| insert | port_b | [578.3, -35.9, 25.1] | 0.0 / 0.0 | -21.4 | 0.7 | -0.0 | OK | True |
| lin_insert_final | port_b | [578.3, -35.9, 21.1] | 0.0 / 0.0 | -21.1 | 0.4 | -0.0 | OK | True |
| lin_insert_deep | port_b | [578.3, -35.9, 7.1] | 0.0 / 0.0 | -19.9 | 1.6 | -0.0 | OK | True |
| lin_retreat_up | port_b | [578.3, -35.9, 32.0] | 0.0 / 0.0 | -22.0 | 2.8 | 0.0 | OK | True |
| lin_retreat | port_b | [578.3, -35.9, 157.0] | 0.0 / 0.0 | -34.2 | 12.4 | 0.0 | OK | True |
| home | base | [393.4, 66.8, 366.1] | 0.0 / 0.0 | -0.7 (<10) | 82.0 | 2.1 | OK | True |

Gripper: close 0 mm 40 N at grasp1; release 25 mm 20 N at lin_insert_deep; open 100 mm at start.
Insert depth (insert -> lin_insert_deep) 18.0 mm: SC seat 14 mm below the mouth (Michal insert_plugs.py:256, seated window 12-17 mm :323) + 4 mm entry.

Notes: {"grasp_tcp_mm": [412.2, -69.5, 10.7], "port_b_mouth_mm": [578.3, -35.9, -11.6], "seat_tcp_mm": [578.3, -35.9, 7.1], "grasp_source": "sc_grip_parked (Michal ParkedSC/Grip, confidence LOW) + 10 mm board x (holders_now) + 9 mm up (jaw clear of the clamp)", "seat_source": "port_b (Michal SCSocketMouth, medium) + grip-to-tip 32.65 mm - seat depth 14.0 mm", "grasp_tilt_deg": 0.0, "jaw_sign": 1.0, "collision_gate": {"ok": true, "segments": [{"to": "start", "clear_mm": 239.6, "obj": "nic", "part": "jawLeft", "ok": true}, {"to": "pre_connector1", "clear_mm": 248.3, "obj": "nic", "part": "jawLeft", "ok": true}, {"to": "approach1", "clear_mm": 14.2, "obj": "holder_sc", "part": "jawRight", "ok": true}, {"to": "grasp1", "clear_mm": 3.4, "obj": "holder_sc", "part": "jawLeft", "ok": true}, {"to": "pull_out", "clear_mm": 5.2, "obj": "holder_sc", "part": "jawLeft", "ok": true}, {"to": "lift_up", "clear_mm": 37.3, "obj": "holder_sc", "part": "jawLeft", "ok": true}, {"to": "sc_via_carry", "clear_mm": 76.1, "obj": "nic", "part": "jawRight", "ok": true}, {"to": "lin_pre_insert", "clear_mm": 50.4, "obj": "nic", "part": "housing", "ok": true}, {"to": "lin_at_port2", "clear_mm": 37.6, "obj": "sc_adapter", "part": "jawLeft", "ok": true}, {"to": "insert", "clear_mm": 31.6, "obj": "sc_adapter", "part": "jawLeft", "ok": true}, {"to": "lin_insert_final", "clear_mm": 27.6, "obj": "sc_adapter", "part": "jawLeft", "ok": true}, {"to": "lin_insert_deep", "clear_mm": 13.7, "obj": "sc_adapter", "part": "jawLeft", "ok": true}, {"to": "lin_retreat_up", "clear_mm": 15.5, "obj": "sc_adapter", "part": "jawLeft", "ok": true}, {"to": "lin_retreat", "clear_mm": 47.0, "obj": "nic", "part": "housing", "ok": true}, {"to": "home", "clear_mm": 66.2, "obj": "nic", "part": "jawRight", "ok": true}]}}

Gates: PASS (build.json).

## Mined runs (KIT-ADR-004 am.9, 2026-12-13 12:40)

Every recorded trajectory under `_tasks/` (7 trajectory.csv) was scanned for the TCP near `port_b` and the SC grip point, on the old and on
the new board: the closest any run came is 88 mm (SC grip, run 2026-12-12-15-touchup-pullplace3) and 102 mm (Port B). No run grasped
the SC plug or seated anything in Port B. teach-sc-portb: `pull_out` is the SFP run-5 pull-out (SFP holder); `b_p1`-`b_p5` are empty-gripper
freedrive poses 185-200 mm above Port B (b_p3-b_p5 with the tool near horizontal); they are not used. Useful from that run: cam1
frame 05_b_p1 shows BOTH SC openings of the blue adapter from above (segmentation/README.md), consistent with `port_b` facing up
(Michal SCSocketMouth z = board +z).

## Draft design

- approach: hover straight above the grasp at the SFP hover height (z 475 mm), down to approach1 = grasp1.
- grasp: TCP at sc_grip_parked + 10 mm board x (holders_now) + 9 mm up (at Michal's Grip the jaws reach 5.6 mm into the holder clamp
  box), tool vertical, jaws (tool x) along board y = across the 10.1 mm side; close 0 mm 40 N; rounds.py --plug sc grip window 8-12 mm.
- pull: pull_out 25 mm straight up, lift_up 150 mm up (the holder axis is taken as vertical: an assumption, check in the sim).
- transfer: lift_up -> sc_via_carry (midpoint, at the lift height) -> lin_pre_insert; min clearance to the NIC group 50 mm (trajplan scene),
  never above it.
- pre-insert: TCP 70 mm (tip) above the port_b mouth, tool vertical; entry (insert) tip 4 mm above; deep tip 14 mm in (18 mm, rounds.py
  insert stage: 1 mm steps at 3 mm/s with the jam watch; after_insert checks depth, TCP deviation and grip before the release).
- J5 margin: approach1 / grasp1 -4.9 deg, pull_out -7.9 deg (under 10 deg: the vertical tool over the SC holder is near the wrist
  singularity). Joint moves between them turn <= 3.8 deg; a move_l correction there is the risk to watch in the sim.

## Before the sim rehearsal

The cam2 goals are the SFP ones (refs_seated/cam2/seated_at_approach1.jpg, the run-5 Port A frame): wrong scene for the SC. In the
SimCell capture them first: `--approach-standoff 20 --capture-goal` (holder standoff goal) and a cam2 still at lin_pre_insert as
`--port-goal` (the program's own nominal pose in the sim's own world model = the goal).

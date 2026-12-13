# Post-mortem: first real-arm runs on the new board, cell 04, C02 (2026-12-13, 12:40-13:33)

Analyst, read-only. Tags: [measured] = a number read from a log, rounds.jsonl or stills.jsonl, or computed here from them (FK of
the logged joints with `World.fk_tcp`, cell04_world.yaml); [read] = stated in a file, ADR or commit; [inferred] = my conclusion.
Paths are relative to `TASK-realization/` of the worktree `<our worktree>`
unless absolute. Logs: `./local-only/vision/logs/`
(`real-M4*.log`, `real-putback.log`); per-move records: `.../local-only/vision/adaptive/rounds.jsonl`. Run folders:
`_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-13-*`.

This builds on the conductor's root-cause review `_tasks/2026-12-12-c03-kitting/review/2026-12-13-m4-port-a-miss.md` (86382e3),
cited as REVIEW. It is verified below, with two corrections (section 2.4).

## Verdict

The arm did the holder half of the task on the first real tries (look, stepped descent, grasp at 30.5 mm, pull, carry through all
vias) and failed the port half for one reason: the Port A poses come from the world model (CAD `port_a` on the board, never measured
on the real NIC), and nothing measured on the real cell checked them before contact. The 53 minutes (12:40-13:33) split as follows: 9 min of useful
arm work; 14 min of code and gate stops, each fixed in minutes but one per run; 4 min of camera aim against a goal frame of the old
board; 14 min of two blind transfers that hit the NIC at the same step, the second with an offset silently clamped to 8 mm; 6 min of
a put-back that dropped the plug; 6 min with no run log. A 5-minute hand-teach of Port A at 13:03 would have replaced the last 30.

## 1. Timeline (12:40 to 13:33)

Times are the run start (folder / log head) and the last record. The arm stood holding the plug from 12:53 to 13:27.

| Start | Run / log | What it did | Stopped where, why | Fix made | Min lost |
|---|---|---|---|---|---|
| 12:40 | look-real-1240 (am.22 exc.1) | hover -> standoff approach1+20 mm (396.2, 20.5, 24.8) -> hover, cam1/cam2 frames | completed, no contact [read README] | - | 0 |
| 12:42 | grasp-real-1242 (exc.2) | 4 x 5 mm monitored steps to approach1 (400.9, 20.8, 5.3), close 40 N | completed: holding, 30.5 mm; open, back to hover [read] | - | 0 |
| 12:46 | adaptive-1246, real-M4.log | full M4 | before_round ABORT: holder_upright UNSURE (no EMPTY ref for the new cam1 mount) + Cosmos/K0 "EMPTY" on a seated plug (old-mount crops) [read] | 0774a83: --capture-refs bootstrap logs the holder checks only; --no-vlm | 2 |
| 12:48 | adaptive-1248, real-M4-2 | standoff, stepped descent | false CONTACT +7.0 mm above approach1: J2 +0.43 A > 0.4 A (sim-calibrated J1-J5 rule) on a free 13 mm descent [measured log] | b2f3111: J1-J5 rule watches J1/J4/J5; J2/J3 keep the real 0.5/0.35 A rule | 4 |
| 12:52 | adaptive-1252, real-M4-3 | descent 20 x 1 mm, grasp 30.5 mm, pull, after_grasp_pull PROCEED 28.3 mm, carry w0a/w0b/w0c | move_j side_w1_retreat refused: J4 -358.2 deg outside +-358.0 (cell_api; sim allows +-360) [measured] | 571214b: via J4 -357.4 deg; --resume insert --carry-from | 1 (3 useful) |
| 12:57 | adaptive-1257, real-M4-4 | resume insert from side_w1_retreat | plan REJECT at t=0 (swept floor: reported start z 229.6 vs FK-anchored 223.9 mm), no motion [read 82f90d6] | 82f90d6 | 4 |
| 13:01 | adaptive-1301, real-M4-5 | resume, same | plan REJECT: carry-back w1_retreat -> lift_up turns J4 183.2 deg > 120 (cable wind), no motion [measured] | 5e02064 | 1 |
| 13:01 | adaptive-1301, real-M4-6 | moved w1_retreat, w1a | workspace NOT CLEAR x3 before w1b (skin 375-559 px, person in area) [measured] | am.24: wait out NOT CLEAR | 2 |
| 13:03 | adaptive-1303, real-M4-7 | carried to lin_pre_insert; four +-2 mm cam2 Jacobian moves | degenerate GOAL-IMAGE Jacobian (rounds.py:440, scene vs the run-5 goal frame) px_per_mm_x 0.39 < 0.5, abort [measured] | analytic port Jacobian, port-local look | 2 |
| 13:05 | adaptive-1305, real-M4-8 | port look x3 tries at lin_pre_insert | port-local vs scene 19-27 mm apart, UNSURE; one CORRECT step (2.33, 1.89) mm, yaw -3 deg; 2 tries BACK OUT; log ends mid try 3 [measured] | am.25 --insert-search (d31f34d) | 2 |
| 13:07 | adaptive-1307, real-M4-9 | search try 1, offset (0, 0): transfer 69 + 7 steps OK | state 5 at transfer lin_at_port2->insert 8/12, 13:12:53 [measured] | e0c0b5b --insert-search-base | 7 |
| 13:14 | adaptive-1314, real-M4-10 | try 1 with base (22, 16.5) | state 5 at the SAME step 8/12, 13:20:59 [measured] | - | 7 |
| 13:25 | adaptive-1325, real-putback | put back into the holder | seat: no contact down to -1.0 mm; released; cam2 "hanging"; re-grasp closed at 19.5 mm = not holding; retreat to hover 13:27:34 [measured] | - | 6 |
| 13:27-13:33 | - | no run log in this window | - | - | (6) |

Partition of 12:40-13:33 = 53 min [measured from the table]: useful 9 (12:40-12:46 look and grasp tests, 12:52-12:55 grasp, pull
and carry); code and gate stops 14 (12:46-12:52 two false stops, 12:55-13:03 three no-motion refusals and NOT CLEAR, none of them
dangerous); camera aim 4 (13:03-13:07); blind transfers 14 (13:07-13:21); put-back 6 (13:21-13:27); unlogged 6 (13:27-13:33). Each blind transfer moved 77 steps of about 2 mm in 188 s and 212 s of motion (2.4-2.75 s per
step). That is about 0.8 mm/s against the planned TRANSFER_MM_S 5 mm/s (`insert_stage.py:79`) [measured rounds.jsonl secs].

## 2. Port A miss: root cause

### 2.1 REVIEW findings, verified

- (1) port_a is CAD on the board, never measured on the NIC: `code/sim/world/cell04_world.yaml:70-83` (`source: Michal
  SFPSocketMouth`, `confidence: medium`) [read, confirmed].
- (2) Clamp: `correct.py:39` `MAX_TOTAL_MM, MAX_TOTAL_DEG = 8.0, 6.0` and `clamp_total` at `:99-110` scale |(22, 16.5)| = 27.5 mm
  to 8 mm [read]. Confirmed on the arm: FK of the logged q_target at `transfer lin_pre_insert->lin_at_port2 69/69` is
  (578.9, 48.1, 172.5) mm in 1307 and (586.1, 46.1, 169.5) mm in 1314. The difference is (+7.2, -2.0, -3.0) mm, |8.05| mm
  [measured]. The correction went mostly into base +x and down, not along the ~24 mm the cam2 port-local numbers asked for. The
  "(taught joints)" label on the corrected transfer steps is misleading (`rounds.py:227`) [read].
- (3) Partly. The 1303 abort is NOT the port Jacobian: the message "degenerate Jacobian at lin_pre_insert rejected" is
  `rounds.py:440` (HardFail of `ensure_jacobian`, the goal-image Jacobian from four +-2 mm moves), not `insert_stage.py:1008`
  ("degenerate port Jacobian"), and the analytic port Jacobian first appears in 1305 [read]. The 0.39 px/mm says the scene
  registration against the run-5 goal frame does not respond to motion (section 3), not that the projected port ROI misses the
  port. The rule "a degenerate Jacobian or an UNSURE look = STOP the try" still stands [inferred].

### 2.2 Why "the path went 24 mm in +y": it did not, and the stop pose is not the port

At the stopped step both runs show the same joint jump. This is the joint change from q_before to q_after, against the commanded
q_target - q_before [measured, rounds.jsonl]:

| run | commanded dq (deg) J1..J6 | actual dq after the stop (deg) |
|---|---|---|
| 1307 step 8/12 | -0.512 -0.773 -0.340 +0.559 -1.864 -1.276 | **+2.905** -0.139 -0.061 +0.095 -0.336 -0.205 |
| 1314 step 8/12 | -0.505 -0.768 -0.349 +0.570 -1.863 -1.266 | **+2.905** -0.141 -0.062 +0.101 -0.338 -0.207 |

- The commanded path never left y 46-49 mm. FK of the q_target sequence lin_at_port2 -> insert 1..8/12 stays at y 48.1-48.7
  (1307) and 46.1-46.8 (1314), rising z 172.5 -> 184.1 mm [measured].
- After the stop, J1 sits +2.905 deg off, OPPOSITE to the commanded -0.51 deg, identical to 0.001 deg in both runs. Joint error
  3.41-3.42 deg. At a reach of about 580 mm, 2.9 deg of J1 is about 29 mm of tangential motion, which here is +y. FK(q_after) is
  (575.0, 78.9, 182.9) and (582.2, 77.3, 179.8). The controller TCPs in the brief, (574.5, 73.3, 179.8) and (581.7, 71.9, 176.7),
  are the same poses less the ~5 mm model error [measured].
- So the "24 mm in +y" is the arm's position AFTER the stop, not a planned path and not a measurement of the port. A deterministic
  J1 excursion of identical size after both stops is what a controller collision reaction (stop plus rebound) produces. Contact
  followed by a pedal stop would leave the arm at the contact pose [inferred, strong]. Coordinator report 0867d15 ("Port A off by
  24 mm") reads the stop pose as the port offset. That number should not be used to correct the port.

### 2.3 Collision or pedal

- State 5, "arm stopped; mode error", `stopped_by_watch: null`: our jam watch did not fire. The controller stopped the arm
  [measured]. J2 current at the stop was 3.30 / 3.49 A against 2.80 / 2.73 A at the load gate (+0.50 / +0.76 A) [measured]. The
  transfer step is a 15 mm rise, which does not change gravity load by that much [inferred].
- `effort` is a stale constant: the same [.., 36.83, -19.22, 0.93, -1.13, ..] in both runs and in the gate record [measured], and
  `wrench` is absent (NaN in the put-back jam record). Current is the only live load signal on the cell.
- Conclusion: a controller collision detection on contact with the NIC/cage during the rise to `insert`, followed by the J1
  rebound [inferred]. There is no log evidence of the pedal: no pedal event is logged at all. Confirm on the controller error code
  or ask BB [open].

### 2.4 Corrections to REVIEW

- REVIEW (1).3 says the "FK / controller error is ruled out at the 1 mm level" from joint errors of 0.006 deg. Joint tracking is
  not TCP accuracy. Measured controller TCP against program TCP at the same joints:
  - lin_pre_insert: (466.1, -21.7, 217.0) vs (466.2, -17.2, 216.7), -4.5 mm in y [measured, 1305 stills.jsonl];
  - lin_at_port2: (579.1, 42.3, 171.0) vs (578.7, 48.1, 171.1), -5.8 mm in y [brief].
  
  The retarget kept the run-5 anchors (taught minus model FK: 1.4-3.7 mm at the port group, 8-12.5 mm at the holder group
  [measured]) while the joints moved by up to 32 deg [read retarget.log]. The anchor is only valid near the joints it was measured
  at. This is a second, ~5-6 mm error at the port, smaller than the CAD error but not zero, and pointing -y.
- REVIEW's "real port ~22-24 mm away" rests on 0867d15, i.e. on the stop pose (2.2). The CAD error is real (2.5), and its size
  is of that order, but by the cam2 evidence (port-local, 2.5), not by the stop pose.
- REVIEW (1).6 / (3): the 1303 degenerate Jacobian is the goal-image one, not the port one (2.1).

### 2.5 Evidence that the real NIC is not at the model's port_a

The sim goal `code/vision/autorun/refs/sim/goals/pullplace-reference-world-1020/lin_pre_insert_cam2.jpg` (the world model) was
cropped side by side with the live `runs/2026-12-13-adaptive-1305/cam2/r1_P3_look0.jpg` (same pose to 4.5 mm), both with the
projected port ROI [141, 97, 380, 311]. The card is inside the ROI in both, so the ROI was not wildly off. But the live card is
turned by roughly 15-20 deg in the image against the model, and its two cage mouths sit about 25-40 px higher and slightly to the
right [read, frames; pixel estimates by eye]. With the analytic port J [[1.73, 0.38], [-0.37, 1.95]] px/mm, that is roughly 15-25 mm
plus a yaw. The port look reported yaw -15.54 deg and port-local (+20.7, +16.8) mm, |26.7| mm [measured real-M4-8.log]. These agree
with the frame. A 4.5 mm pose error cannot make a 15-20 deg card turn [inferred]. Both 1305 frames
also show a person's hands at the NIC and board during the look (13:05-13:06) [read, frames]. When and how the NIC was handled
remains REVIEW's open point.

## 3. Port look at lin_pre_insert (1305)

- Goal frame [read `insert_stage.py:712-721`, `servo/goals.py:102-111`]: on the cell (`VISION_BACKEND` not sim) `goal_path` skips
  the program's own goal and returns `goals.frame_path("pullplace-reference", "lin_pre_insert", "cam2")`. That is the run-5 teach
  frame `runs/2026-12-12-16-teach-run5/frames/12_lin_pre_insert_t0755922ms_cam2.jpg`, taken on the OLD board with the OLD black
  fingers, another scene and another lighting. Put side by side with the live frame (new orange fingers, other background, a person
  in view), nothing in the scene matches.
- Numbers [measured real-M4-8.log]:
  - port-local over 8 grabs: x +20.7..+24.0, y +15.6..+18.95 mm; one look repeated within 0.19 mm;
  - scene over the same grabs: x +42.1..+47.5, y +16.3..+24.8 mm; the re-looks differed by 0.35-3.9;
  - the two never agreed within 18.7 mm.
- Which one was right: neither is validated.
  - The scene estimate registers against a frame of another board and another gripper. It is meaningless, and its non-repetition
    shows that [inferred].
  - Port-local was the right one, as far as the frames can say. It is local to a ROI that does contain the card; it repeated
    (within 0.19 mm in one look, within about 3 mm over 8 grabs); and its size (~27 mm) and its yaw (-15.5 deg) match the card
    turn and shift visible against the model frame (2.5) [inferred, from frames]. The sub-mm accuracy is unproven, and its axes
    were never converted to the tool frame (REVIEW 2.1 (2)).
  - The one CORRECT step it produced, (2.33, 1.89) mm with yaw -3.0 deg, was then lost to UNSURE looks [measured].
- What would have worked:
  1. a cam2 goal of THIS board with the new fingers, captured at lin_pre_insert right after a hand-teach of the insert (REVIEW rank 1);
  2. failing that, a hover-check: lin_at_port2 +30 mm with the plug overlaid on the cage mouth before any transfer;
  3. a rule that refuses an old-scene goal on the cell. The sim already refuses one for the same reason (comment at
     `insert_stage.py:717`), but the cell path does not.

## 4. Calibration: model against the real cell (all numbers found)

| Item | Value | Source |
|---|---|---|
| tcp_offset in the world | z 0.174 m | cell04_world.yaml robot.tcp_offset [read] |
| model FK vs controller TCP over the reference program | mean 6.51, p95 11.93, max 13.19 mm | same, fk_err_mm [read] |
| team finding on the real TCP length | 0.160 m, not 0.172 m (real2sim ff2c9cb), still open | duzy-robot-integration.md:49,106 [read] |
| T_fix (rigid nominal-FK -> controller over 21 taught poses) | residual mean 4.0, max 8.5 mm | cell04_world.yaml sim_base_in_board [read] |
| board fit (place_board_now 05:47) | corners 5.95-6.72 px; cam1 calib ~4 mm / 1.3 deg; SFP grip point minus TCP datum (8.9, 17.5) mm | cell04_world.yaml board [read] |
| holders vs CAD | both about +10 mm in board x; holder_sfp real vs Michal (16.4, -43.2) mm | cell04_world.yaml holder_sfp [read] |
| retarget | t (-153.8, +18.7) mm, yaw -6.75 deg; holder group by holder_sfp (-153.67, 8.72), port group by port_a (-153.77, 18.72) | retarget.log [read] |
| anchor shift (taught minus model FK) | holder group 8.3-12.5 mm, port group 1.4-3.8 mm | computed from key_poses.json [measured] |
| controller vs program at the port | lin_pre_insert -4.5 mm y; lin_at_port2 -5.8 mm y | 2.4 [measured / brief] |
| cam1 Port A projection check | "2.0 px" at 05:52 (4ff44c4) | REVIEW (1).5 [read] |
| cam2 Jacobian real vs sim at approach1 | [[0.97, -0.01], [0.03, 1.61]] vs [[0.54, -0.16], [-0.04, 0.99]] (about 0.6x) | full-motion-fix-plan.md:175 [read] |
| sim M4c (adaptive-sim-1247) | port aim 0.03 mm, depth 22.01 / 21.78 mm, tcp_dev_abs 6.49 mm, PASS plan 8de0c9cb2777 | station-sim-M4c2.log [measured] |
| grasp prior start | (-0.56, +0.13) mm | real-M4-3.log [measured] |

The world agrees with the cell at the holder: it was measured there, by BB's datum and the +10 mm correction. It does not agree at
the NIC, which was never measured. Three model errors stack at the port:
1. the CAD port_a, size unknown (2.5);
2. the stale anchors, about 5-6 mm (2.4);
3. the TCP length, which is open: 0.174 in the world, 0.172 as the team assumed, 0.160 per real2sim. 12-14 mm of TCP length
   becomes a position error along the tool axis, and at the tilted insert axis (37 deg from the pull axis) part of it is lateral
   [inferred].

The sim checks the plan against the same world, so its 0.03 mm says nothing about the cell (REVIEW section 2).

## 5. Put-back failure (13:25, real-putback.log, adaptive-1325)

- Seat [measured]: --no-align, so the seat pose is the grasp pose. Steps from +3 mm to -1.0 mm found no contact (J2 2.02-2.27 A,
  tracking <= 0.0034). seat_offset_mm (0.74, -2.96, 0.60). tcp_dev 1.00 mm, abs 3.11 mm. No jam ("push current/standstill/wrench:
  not available").
- cam2 [read frames]: compare S1 (1252 `r1_S1_approach1_closed.jpg`, seated plug at the grasp) with S3 (1325
  `r1_S3_seat_closed_t1.jpg`, same TCP pose). The plug sits differently in the fingers: the label and body are higher and more of
  the plug shows below the fingers. After the open, S6 (`r1_S6_after_leave.jpg`) shows the SFP lying tilted across the holder with
  its orange fibre attached. That is the "hanging" (strip_diff 57.6 > 45).
- Cause [inferred]: the plug moved in the fingers during the two NIC collisions and the controller rebounds (2.2). The 28.3 mm grip
  width hides a slip along the plug axis. The plug bottom was then above the holder seat at the grasp pose, so nothing was felt
  down to -1 mm, and on release the plug fell over (the fibre may pull it). The re-grasp at the grasp pose returned holding True, reached_goal False at
  19.5 mm [measured]: the fingers stopped on SOMETHING narrower than the standing plug (28.3 mm). That fits the toppled plug
  clamped crosswise, or the fibre or holder edge. It was rejected only by the 26-34 mm window, then opened and retreated. So the
  plug may have been disturbed further; its state after 13:27 is worse than "unknown" and needs a look by hand [inferred].
- Missing: a held-plug check after any collision. S1 against the current cam2 plug strip would have shown the slip before the
  descent. The "unmeasured (NCC 0.56-0.71)" plug template already failed at S2 (1252) [measured].

## 6. What worked (with numbers)

- Standoff look: approach1 + 20 mm, all moves reached, no contact, plug centred between the open fingers (1240). In 1248 and 1252
  the standoff look gave residual 0.00 mm [measured].
- Stepped descent: 1242 used 4 x 5 mm with no contact. After the J2 rule fix (b2f3111), 1252 went 20 x 1 mm to approach1 with no
  false contact; the 1248 false contact had been +7.0 mm up on J2 +0.43 A [measured].
- Grasp: 40 N, holding True, 30.5 mm in 1242 and 1252. The plug was centred in cam2 [measured].
- Pull: pull_out and lift_up at the grasp total (-0.56, +0.13) mm. after_grasp_pull PROCEED at 28.3 mm (window 26-34) with the
  seat-corridor check. The grip held 28.3 mm on every resume from 12:53 to 13:25 [measured].
- Carry through the vias:
  - w0a / w0b / w0c at 0.15 rad/s (J4 62.6, J6 68.8, J4 44.0 deg turns);
  - w1 -> w1a -> w1b -> w2 -> v_above -> lin_pre_insert, joint error about 0.002 deg;
  - 69 transfer steps to lin_at_port2, max joint error 0.014 deg [measured].
- --capture-refs bootstrap: wrote cam1_full_holder_cell.jpg at the hover, cam1_empty_holder_cell.jpg at lift_up, and a clear
  workspace ref per pose for the new cam1 mount (0774a83) [read].
- Safety layer:
  - three plans were refused before any motion (J4 limit, swept floor, cable wind 183.2 deg);
  - the workspace check stopped on a person three times;
  - the controller stopped both collisions [measured].

## 7. The second port (SC into Port B): why it was never driven

1. All arm time after 12:53 went to Port A, holding the SFP. The order was SFP into A first, then SC into B (am.26, 13:10) [read].
2. The program was ready only on paper: `programs/scportb-world-1311-live` (44192a8, 13:11) is a copy of the sim program with
   sim_only removed and "world-frame poses untaught" [read]. port_b is CAD in the board frame, `confidence: medium`
   (cell04_world.yaml:84-96), the same failure mode as Port A [read].
3. No sim run of that live program and no real check of the SC grip: the cell window 25-31 mm and the 45 deg plug axis
   (`sc_program --grasp-axis`) are untested on the arm [read 44192a8].
4. After 13:27 the SFP lies across the holder in an unknown state (5). The cell had to be reset by hand before any next task
   [measured / read].
5. A run on world-frame Port B poses would repeat the Port A collision with the same certainty. REVIEW is right to forbid it
   before a teach [inferred].

## 8. What is needed for the next real session (ranked)

1. **Hand-teach, about 10 min with BB.**
   - Port A with the plug held: lin_at_port2, insert, lin_insert_deep, joints and TCP.
   - SC: grasp at the SC holder, then the Port B inlet and seat.
   - At lin_pre_insert, capture a NEW cam2 goal for each port: this board, new fingers.
   - Write the taught minus world deltas into `port_a` / `port_b` with `source: BB teach <time>, confidence: measured`.
   This gives a ground truth that does not depend on CAD, the anchors or the TCP length.
2. **A real pre-contact check before any transfer.** Hover at lin_at_port2 +30 mm and overlay the plug on the detected cage mouth
   in cam2, max 2-3 mm; otherwise stop. A degenerate port Jacobian or an UNSURE look = STOP. Never "go blind" (am.25) on poses that
   were never touched on this board.
3. **Fix the transfer correction mapping** (REVIEW 2.1 (2)):
   - plan_insert must reject or log `p_look["clamped"]`;
   - an explicit search base gets its own cap and `clamp=False`;
   - port-local offsets are converted to the tool frame (R_tool^T R_port);
   - the offset is applied as a guarded move to the corrected look pose, not as the first 9.7 mm transfer step [measured 1314:
     lin_pre_insert (466.2, -17.2, 218.0) -> step 1 (475.0, -18.2, 214.4)].
4. **Cell-side goal frames only.** On the cell, refuse a goal frame whose program or board differs from the run (the run-5 frame
   was used in 1305).
5. **Calibrate the model against the cell near the NIC.**
   - Re-fit the anchors per pose group from the controller TCP at the retargeted joints (4.5-5.8 mm now).
   - Settle the TCP length: 0.174 / 0.172 / 0.160 m, with a touch test on a known point.
   - Re-measure port_a from the teach in (1), and check whether port_b moved by the same vector.
6. **A real seat profile.** Record the first real seated insert (currents along the last 5 mm) so the in-window jam rule can run on
   the cell. Until then `--insert-search` runs the cumulative rules to the bottom. Current is the only live load signal: effort is
   stale and wrench is absent.
7. **Recovery after a collision.**
   - Take a still on every HARD_FAIL in the insert stage; 1307/1314 have no frame at the stop.
   - Read the controller error code (collision against pedal).
   - Check the held plug against S1 before any put-back.
   - Put back only after a cam2 re-seat check; if the plug slipped, re-grasp at the holder first.
8. **Speed of the transfer.** 2.4-2.75 s per 2 mm step (0.8 mm/s, 10 min for two attempts). Once the port is taught, raise the
   free-space part (lin_pre_insert -> lin_at_port2) to the planned 5 mm/s and keep the slow steps for the last 15 mm only.
9. **One question per sha** (TK-ADR-096 spirit): 1307 and 1314 asked the same question twice. The clamp was knowable from
   `correct.py` before the second 6-minute run.

Closing steps for the tasks that come out of this (st start <ID> ... st done <ID> --evidence; report in reports/sp/<ID>/report.md;
results and logs kept with the run): items 1, 5 and 6 need BB at the arm; items 2, 3, 4 and 7 are code with tests and a sim
dry-run; item 8 follows item 1.

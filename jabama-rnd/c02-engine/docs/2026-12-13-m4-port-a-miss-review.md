# M4 Port A miss on the real arm (2026-12-13, 13:00-13:25) - root cause review

Reviewer: analyst (read-only). Tags: [measured] = computed or read as a number from a log/file here; [read] = stated in a file or
commit; [inferred] = my conclusion. Paths below are relative to `TASK-realization/` in the vision-servo worktree
`<our worktree>` unless absolute.

## Verdict

The 24 mm is a WORLD-MODEL error at Port A, not a retarget-math, FK or controller error: `port_a` in the world is the CAD position
relative to the board (never measured on the real NIC after it was re-placed), and the retarget carried the taught port poses
exactly onto that model point. Sim agreed to 0.03 mm because sim is built from the same world file. The manual offset (+22, +16.5)
WAS passed in but was silently clamped to 8 mm and applied in the tool frame of `lin_pre_insert`, so the plug still hit the NIC at
the same transfer step. Fastest safe fix: BB hand-teaches Port A (and Port B) on the board as it stands now.

## Evidence: the runs

| Run (worktree `_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/`) | Log (`./local-only/vision/logs/`) | Result |
|---|---|---|
| 2026-12-13-adaptive-1303 | real-M4-7.log | HARD_FAIL degenerate port Jacobian at lin_pre_insert (px_per_mm_x 0.39) - port not where cam2 expects it [read] |
| 2026-12-13-adaptive-1305 | real-M4-8.log | cam2 looks P1..P3 at lin_pre_insert, TCP (466.1, -21.7, 217.0) mm [measured, stills.jsonl] |
| 2026-12-13-adaptive-1307 | real-M4-9.log | `--insert-search`, total (0, 0): stop at `transfer lin_at_port2->insert 8/12`, state 5, J2 current 3.30 A [read] |
| 2026-12-13-adaptive-1314 | real-M4-10.log | `--insert-search --insert-search-base 22,16.5`, total (22.0, 16.5): stop at the SAME step 8/12, J2 3.49 A [read] |
| 2026-12-13-adaptive-1325 | cc-live-m4-real.log tail | put-back, re-grasp not holding (19.5 mm) - plug state unknown [read] |

Full per-step records: `./local-only/vision/adaptive/rounds.jsonl` (last 3 lines).

## (1) Where the 24 mm comes from

1. Port A is a CAD point in the board frame, never re-measured. `code/sim/world/cell04_world.yaml:70-82`: `port_a: parent board,
   xyz (-0.0395, 0.0471, 0.1812)`, `source: Michal SFPSocketMouth (NIC, CAD cross section)`, `confidence: medium` [read]. The same
   file's history (`git log -- code/sim/world/cell04_world.yaml`) changes the board pose (0b6e299, 05:48) and the holders
   (394968b, 10:05: "holders re-placed from the live cam1 frame (+10 mm board x)") but never `port_a` [read]. So the model says "the
   NIC sits where CAD puts it on the board". If the real NIC was removed and re-placed, nothing in the world knows it [inferred].
2. The retarget math is consistent with the model [measured]. `programs/pullplace-reference-world-1020/retarget.json`: D = yaw
   -6.75 deg, t (-153.8, +18.7) mm, port group anchored by `port_a`. I recomputed: old board (673.31, 68.31) mm, -82.68 deg ->
   old port_a world xy (715.0, 113.5); taught run-5 `insert` TCP (721.8, 116.4) - the old taught pose and the old model agree
   within ~7 mm (TCP vs socket mouth along a tilted axis). New board (522.9, 7.39), -89.43 deg -> new port_a (569.6, 47.4); D
   applied to the old port_a gives (569.6, 47.4) too; retargeted `insert` TCP (576.7, 49.5) (README table). The retarget did
   exactly what the model asked; the plan inlet y 49.5 is the model's port, the real port is ~22-24 mm away [measured + read
   coord report 0867d15].
3. FK / controller error is ruled out at the 1 mm level [measured]: lin_pre_insert reached with max joint error 0.006 deg
   (1303 report), the first transfer step tcp_err 4.4 mm only because it starts the corrected chain (1314 rounds.jsonl), the
   pull-out from the holder (same FK, same board fit, holder corrected +10 mm on the board) worked. A 24 mm FK error would have
   missed the holder too [inferred].
4. Board-fit error is a smaller candidate: the holder group (fit from BB's SFP datum + live cam1, 10:05) works, and the board
   yaw/position errors that would put the port 24 mm off while the holder (about 80 mm away on the same board) is within ~1 mm
   need a yaw error of ~15 deg, which the 6 px corner fit excludes [inferred]. The 10 mm holder correction "on the board"
   (9e51dfb message) shows the CAD-on-board layout was already wrong by 10 mm for the holders; the same was never checked for
   the NIC [read + inferred].
5. Note: 4ff44c4 (05:52) claims "Port A 2.0 px" projection vs live cam1. Either the NIC was re-placed after 05:52, or the
   projected point lands on the wrong cage feature ("projects onto the upper NIC cage") - a top-down 2 px match on a card edge
   does not pin the socket mouth along the card [inferred; not verified, no 05:52 vs 13:00 cam1 diff done here].
6. cam2 agrees with a real port shift: port-local +21..24 / +16..18 mm over 4 grabs (e0c0b5b message) and the degenerate
   port Jacobian in 1303 (px_per_mm_x 0.39: the ROI projected from the model port does not contain the port) [read].

## (2) Why sim showed 0.03 mm, and the check that would have caught it

- Sim scene = the same `cell04_world.yaml` (board + CAD port_a). The retarget's own check "sim truth approach1 vs holder_sfp
  (-0.03, 0.00, -0.01) mm, port 0.00" (9e51dfb) and the M4 rehearsal "Port A aim 0.03 mm" compare the plan with the model that
  generated it: a tautology for any error of the model itself [read + inferred]. The sim only proves kinematics, clearance and
  sequencing, never where the real port is.
- Checks that would have caught it before contact (cheapest first):
  a. Real "hover-check" move: run the port group to `lin_at_port2` lifted +30 mm (or stop at `lin_pre_insert`) and take cam2:
     the plug must point at the cage mouth. 1303 already failed this implicitly (degenerate Jacobian) - treat a degenerate port
     Jacobian as a STOP, not a retry.
  b. Project the planned `insert`/`lin_insert_deep` plug tip into the live cam1 and cam2 frames (hand-eye + K) and require the
     overlay to sit on the detected cage mouth within ~2 mm before any transfer step.
  c. Gate in `retarget_program.py`: refuse a port group whose anchor has `confidence: medium` and source CAD unless a real
     measurement (taught touch or cam2 port fit) newer than the last NIC handling exists.

## (3) Why the manual offset did not move the stop point (exact path)

1. `--insert-search-base 22,16.5` -> `insert_stage.py:327` cfg -> `:1437-1442`: total = {dx 22.0, dy 16.5} (logged
   "SEARCH offset (+0, +0) mm -> total {'dx_mm': 22.0, 'dy_mm': 16.5 ...}") [read, real-M4-10.log].
2. `insert_stage.py:1460` `plan = self.plan_insert(total)` -> `:1018` `p_look = r.plan_total(total, ..., pose=self.look)` ->
   `rounds.py:239-245` -> `correct.joint_delta_for_tool_delta` with `clamp=True` (`correct.py:127-133`) -> `clamp_total`
   (`correct.py:99-110`, `MAX_TOTAL_MM, MAX_TOTAL_DEG = 8.0, 6.0` at `correct.py:39`). |(22, 16.5)| = 27.5 mm is scaled to
   8 mm: (6.4, 4.8) mm. `plan_insert` uses `p_look["target_tcp"]` and never logs or checks `p_look["clamped"]` (only
   `rounds.move` with a plan prints CLAMPED via `correct.describe`, and the transfer steps are sent with plan=None, which is why
   the log says "(taught joints)" for corrected joints - misleading label, `rounds.py:227`) [read].
3. The 8 mm is applied as a TOOL-frame delta at `lin_pre_insert` (`plan_total` -> `tool_delta_T`), then carried rigidly by
   `L = T(target) inv(T(look))` to every waypoint (`insert_stage.py:1019-1031`, `corrected()` at `:170-175`). The cam2 numbers are
   PORT-LOCAL (e0c0b5b); the tool frame at lin_pre_insert is a different frame, so even the 8 mm went in a different world
   direction [read + inferred].
4. Result [measured from rounds.jsonl, run 1314 minus 1307, same step index]: joint targets differ by J2 -1.14 deg, J3 -1.27 deg,
   J6 +0.09..+0.34 deg, J1/J4/J5 < 0.25 deg - a few mm, mainly in reach/height, not the ~24 mm world +y the port needs. Both runs
   stop at `transfer lin_at_port2->insert 8/12`, i.e. the plug meets the NIC card at the same place.
   Fix (if used): plan_insert must refuse or explicitly un-clamp (`clamp=False` with its own 30 mm cap for `insert_search_base`),
   and convert port-local offsets to the tool frame (R_tool^T R_port) before adding them; log `p_look["clamped"]`.

## (4) Fastest safe fix before 14:30

| Rank | Option | Time | Risk | Why |
|---|---|---|---|---|
| 1 | (a) BB hand-teaches Port A on the board now: with the plug held, freedrive to `lin_at_port2` (inlet, plug in front of the mouth), `insert` and `lin_insert_deep`; record joints + TCP; then capture a new cam2 reference at `lin_pre_insert` | 3-5 min teach + 5 min to patch the 3-4 port poses into world-1020 and re-run the swept/guard check (dry-run replay) | lowest | ground truth, independent of the world model, cam1 and cam2; the vias up to `lin_pre_insert` already work on the real arm |
| 2 | (b) fix the clamp/frame bug + apply cam2's +22/+16.5 | 20-30 min code + tests + sim re-run | medium | depends on a measurement that a full-frame check disagreed with, and on a frame conversion nobody has run on the arm |
| 3 | (c) re-fit port_a from cam1 now | 15-30 min | high | cam1 already "matched" Port A at 2 px (4ff44c4) and was 24 mm off on the arm; a top-down view does not pin the mouth along the card |

Recommended sequence (a): after the teach, write the delta (taught `insert` TCP minus world-1020 `insert` (576.7, 49.5, 186.4)) into
`cell04_world.yaml` `port_a` with `source: BB teach 2026-12-13 HH:MM, confidence: measured`, so the sim and the plan agree with the
real port again; then one slow real run with `--insert-search` (search offsets +-2 mm, `insert_stage.py:96`) from the taught
poses. Delta > 3 mm between the teach and any later cam2 look = stop.

Port B: same failure mode. `cell04_world.yaml:84-96` `port_b` is also CAD-in-board-frame (`confidence: medium`), and the M5 program
`programs/scportb-world-1311-live` has "world-frame poses untaught" (44192a8) [read]. Rank the same: (a) BB hand-teaches Port B
(inlet + seated pose, ~3 min) before the first real SC run; do NOT run M5 on world-frame Port B poses. Before the teach, check
whether Port B moved by the same vector as Port A (if both ports moved together, the board fit is suspect and the holders should
be re-checked too) [inferred].

## Open points (not verified here)

- When exactly the NIC was re-placed relative to the 05:52 cam1 projection check.
- Stills at the stop pose: no cam1/cam2 still was saved at `transfer 8/12` (1307/1314 hold only `ws_*` frames before the transfer);
  add a still on every HARD_FAIL in the insert stage.
- Plug state after 1325 (re-grasp at 19.5 mm, "hanging": true): check the holder before the next run.

## Next steps (owners)

1. BB: teach Port A inlet/insert/deep and Port B inlet/seat on the current board (freedrive), record with the teach tool.
2. vision-servo: patch world-1020 port poses from the teach, update `port_a`/`port_b` in the world with measured source, new cam2
   port reference at lin_pre_insert, dry-run replay, then one real slow insert.
3. vision-servo (after the demo): plan_insert clamp/frame bug (3), degenerate-Jacobian = STOP, still on HARD_FAIL, retarget gate (2c).

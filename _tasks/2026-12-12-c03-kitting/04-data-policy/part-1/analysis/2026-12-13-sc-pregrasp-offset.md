# Where is the SC plug really? Offset at the pre-grasp, measured from the 2026-12-13 real runs

Task 2026-12-12-c03-kitting, topic 04-data-policy, part 1. Host PC3. Runs 2026-12-13-07/08/09. No robot motion.
Scripts: `by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/measure-2026-12-13/`. Images and crops (people in frame, git-ignored):
`local-only/phone-s24/2026-12-13-real2sim/` and `.../measure/`.

## Question
At the SC pre-grasp the operator saw the fingertips > 10 mm off the plug. Which way, how much, and why?

## Result (best estimate, +-3 mm)
The real SC plug sits **~19.5 mm higher (base z) and ~3 mm further from the robot (base x)** than `pick_plan.py`
(default `--z-source calib`) assumes; base y is fine (within 1-2 mm). Relative to the scene's own height
(`--z-source scene`, +14.8 mm) it is still ~5 mm higher. The calib z correction (-14.8 mm) has the wrong SIGN for this
cell: the ChArUco-based table height (board face at base z -41.8 mm, PR #6) disagrees with the scene (30 mm mount) AND
with these measurements (they imply the tabletop at ~-25 mm, i.e. the base mount face ~25 mm over the table).

## Method
1. **Phone side views** (Galaxy S24, alfredo's own intrinsics from hurobo scaled to 4000x2252, undistorted). In a side
   view the plug axis lies in the image plane. Scale from the SC body (25.0 x 15 mm, CAD); the plug axis through the
   middle of the boot-side face, perpendicular to it; the fingertip apex (cell TCP 0.172 m = the real fingertip ends,
   measured by ruler). Planned: TCP on the axis, 56.2 mm above the boot face at the pre-grasp, 21.2 mm at the half stop.

   | photo | pose | scale px/mm | closer than planned | below the axis |
   |---|---|---|---|---|
   | 02:33:48 | half | 14.4 | 11.3 mm | 18.6 mm |
   | 02:30:10 | pre-grasp | 14.1 | 5.2 mm | 19.8 mm |
   | 02:41:36 | pre-grasp | 10.7 | 10.9 mm | 14.0 mm |
   | mean | | | 9.1 | 17.5 |

   Checks: body length 14.1-16.4 mm (CAD 15), axis vs face 85-87 deg; finger centre by apex vs by edges within 1 mm.
   02:33:51 (too oblique, body cut off) was not used.
   Plug displacement (dx, dz) vs the plan: 0.707(dx+dz) = below, 0.707(dz-dx) = closer -> dz 17.6-21.2, dx 2-10 mm.
2. **Wrist camera** (cam2 frames at 2048x1536 = its calibration's size; rational model; T_tcp_cam Daniilidis, 2.0 mm /
   0.46 deg rms): the scene's plug + holder projected from the real joints. Observed: the real holder features ~39 px
   above (+-7 px for the hand-eye) and ~21 px beside the calib projection. Predicted for +14.8 z: -18 px; for the phone
   mean (+5.9 x, +18.8 z): -52 px; phone range -33..-77 px. The wrist image is ~4x more sensitive to x than z here
   (dv = -1.24 dz - 4.95 dx px/mm); jointly with the phone: dz ~ +19.5, dx ~ +3 mm. The ~4 mm sideways residual is
   within the hand-eye uncertainty (the front phone photo shows the plug centred to 1-2 mm).
   A free 3D edge (chamfer) fit was tried and rejected: it slid onto tape and board edges (optimum at the search border).

## Sanity checks
- Signs: in every side view the fingertips sit on the robot/table side of the axis line; a higher plug moves up in the
  wrist image, as observed.
- The arm tracked the plan within 1.6 mrad (< 1 mm at the TCP); the plug reseated at 02:30 gives the same numbers
  before/after.
- Not explained by a TCP length error (that would move only along the axis) nor by a gripper offset on the mount
  (the wrist camera is calibrated to the TCP and still sees the plug higher).

## Recommendations
1. Measure at the cell with a ruler: tabletop -> robot base mounting face (scene 30 mm, ChArUco implies ~45 mm, these
   measurements imply ~25 mm). Also the task board + holder height over the table.
2. Until then plan with `--z-source scene` and expect ~5 mm still too low; go to the pre-grasp slowly and re-photograph.
3. Re-check the cam1 extrinsics (PR #6) in z: anything using cam1 for heights inherits ~20 mm.
4. Optional: cam1 top view for base x/y of the holders (dx ~ +3 mm here, weakly constrained).

## Ruler check at the cell (2026-12-13 ~03:35, alfredo) - CONFIRMED
The robot stands on its own table (black optical breadboard + a 10 mm silver adapter plate), the task board and the
ChArUco board on the white table next to it. From the floor: white tabletop 750 mm, breadboard top 764 mm, adapter
plate 10 mm -> **robot mounting face 24 mm over the white tabletop** (scene 30, ChArUco 44.8, this analysis ~25 +- 3).
- Consequence for cam1 (PR #6): its T_base_board puts the ChArUco face 41.8 mm under the base = 17.8 mm under the
  tabletop it lay on -> cam1's extrinsics are ~18-21 mm off in z.
- Fix: patch `by-pc/PC3-HP-ZBOOK-FURY-16-G9/patches/2026-12-13-measured-base-height.patch` (pick_plan
  MEASURED_BASE_OVER_TABLE_M = 0.024, z source "measured" = default; isaac_twin uses it; pick_real accepts it).
  SC pre-grasp TCP z 0.0421 -> 0.0629 m; plan from the run-07 start PASS (0 mesh hits, TCP >= 25 mm over the board).
  Expected residual vs this analysis: ~1 mm square to the axis, ~3 mm along it (base x), within +-3 mm.

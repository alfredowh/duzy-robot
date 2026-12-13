# KIT-ADR-007 - Cell 04's TCP (flange -> fingertip ends) is ~0.160 m, not 0.172 m

**Status:** PROPOSED (Claude, from alfredo's measurements at the cell 2026-12-13; the team confirms)
**Date:** 2026-12-13
**Deciders:** team (not BB); alfredo asked for the write-up ("yes" to "draft the decision record", 2026-12-13)
**Supersedes:** -
**Amends:** KIT-ADR-005 (the camera calibrations' tool frame), KIT-ADR-006 (the twin's gripper)
**Topic:** calibration, gripper
**Sets:** TCP z 0.160 m (+-2 mm) from the flange face for planning, twin and console on UFactory_850_3; camera
calibrations given in the 0.172 m frame are re-expressed, not re-used with the new number.
**Evidence:** runs 2026-12-13-15..18 in 04-data-policy/part-1 (README each), NOTES 2026-12-13 07:5x, session log
by-pc/PC3-HP-ZBOOK-FURY-16-G9/notes/2026-12-13-real2sim-test2-log.md

## Context

`code/cell/forgisx-december-docs/cells/UFactory_850_3/tool.yaml` (organisers) gives TCP xyz [0, 0, 0.172], "2026-12-11:
TCP z by ruler, flange face to the fingertips' ends, closed". Our code takes it over: `sim_cell.TCP_M`,
`isaac_twin.TCP_M`, `pick_plan` (via `tool()`), `wrist_mount.py`, the wrist hand-eye `T_tcp_cam` (BB) and the new cam1
calibration's `tool_from_board` (`~/Downloads/overhead_camera_calibration.json`, 2026-12-13 05:39) are expressed in it.

On 2026-12-13, with the gripper straight down over the white table and a printed sun gear (tip dia 42, height 15 mm by
caliper) as a height gauge, the real fingertips stood higher than the 0.172 model said.

## Measurements (cell 04, 2026-12-13)

| check | result |
|---|---|
| run 18: fingertips moved 15 mm straight down beside the gear; the user compares them with the gear's top face | fingertip ends 7.5 mm BELOW the gear top = 7.5 mm over the table; model (0.172) -4.9 mm -> **12.4 mm short** |
| run 17: ruler, fingers below the grey WSG body (B - g, same ruler: its zero offset cancels) + flange -> body 86.5 mm (ruler 2026-12-12) | 73.5 + 86.5 = **160 mm** |
| arm/table: wrist camera (rigid to the flange) on the gear, runs 15/16, 0.16-0.21 m range | table at the model height within ~2-3 mm |
| table: NEW cam1 calibration + ChArUco (28.25 mm squares, measured) flat on the white table | board face -21 +- 5 mm vs the ruler's -24 mm |
| run 17 single ruler readings (g 30, H 196, B 103.5 mm) | ~7.5 mm high (zero margin of the ruler?): not used alone |

So the arm and the table are where the model puts them; the fingertip ends are ~12 mm closer to the flange.

## Decision (proposed)

1. TCP z = **0.160 m** for UFactory_850_3 in our code (planner, twin, console, gear driver), +-2 mm. Keep the organisers'
   tool.yaml as is (their file; the robot node keeps the controller TCP at the flange anyway) and ask them whether the
   fingers changed since 2026-12-11.
2. Re-express, do not re-calibrate: a camera on the gripper is fixed to the FLANGE, so
   `T_tcp160_cam = Trans(0, 0, +0.012) @ T_tcp172_cam` for the wrist camera; cam1's `tool_from_board` likewise
   (+0.012 m along tool z). cam1's `base_from_camera` is unaffected.
3. The twin's jaws: they reach ~18 mm below the real fingertips (0.172 + 5.7 mm "ForceSensor" finger part vs 0.160):
   shorten them to end at 0.160; until then the gear driver's `--allow-jaw-table-mm` exception is the only workaround.
4. Re-check after the change with one model-free test: fingertips straight down onto a known-height gauge (the gear top).

## Consequences

- SC/SFP picks planned with 0.172 stop ~12 mm short of the grip line along the approach axis (45 deg for SC: ~8.5 mm
  low-and-back, see `_tasks/.../analysis/2026-12-13-sc-pregrasp-offset.md`): part of test 1's offset may be this.
- Every number derived with 0.172 (pre-grasp distances, grasp depth, contact checks) changes by 12 mm along tool z.
- Open: test 1's "below the axis" offset (~17.5 mm) is only partly explained (~11 mm predicted); re-measure at the SC
  pre-grasp with the new TCP.

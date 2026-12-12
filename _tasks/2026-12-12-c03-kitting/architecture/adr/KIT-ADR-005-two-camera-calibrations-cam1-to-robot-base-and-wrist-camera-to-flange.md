# KIT-ADR-005 - Two camera calibrations: cam1 to the robot base, the wrist camera to the flange

**Status:** PROPOSED (Claude, asked by alfredo to decide, 2026-12-12; the team confirms)
**Date:** 2026-12-12
**Deciders:** alfredo, 2026-12-12 ("so decide whether we need 3 calibrations or 2? and choose the best ones")
**Supersedes:** -
**Amends:** -
**Relation:** KIT-ADR-004
**Topic:** calibration
**Sets:** cam1 gets an eye-to-hand calibration, the wrist camera an eye-in-hand one, both with cell_api's calibrate(); the board's pose is measured with them, not calibrated on its own.
**Evidence:** code/cell/forgisx-cell-api/docs/guide.md ("Calibrating a camera"); docs/PLAN.md v1 (closed-loop insertion fed by pose estimation)

## Context

Plan v1 (docs/PLAN.md) inserts in a closed loop: estimate the 6-DoF poses of the hole and the connector, plan a
trajectory, execute, measure the error. The poses come from cameras; the trajectory is in the robot's base frame. The
cell has cam1 (Basler, fixed top view, RGB, no depth); the setup adds a wrist camera (NOTES 2026-12-12 11:12). The
question: camera to robot, camera to hand, camera to table: which ones?

## Decision

1. **cam1 -> robot base** (eye-to-hand): `cell.calibrate("cam1")`, the WSG holds the ChArUco board. First, since cam1
   exists now. Gives cam1's lens and its pose in the base frame: every pose cam1 estimates goes straight into a trajectory.
2. **Wrist camera -> flange** (eye-in-hand): `cell.calibrate("<wrist cam>", mount="tool")`, the board flat on the
   table, once the camera is mounted and registered. Needed because the gripper hides the hole from cam1 during the
   last millimetres, and the connector tolerance is ~1 mm: the closed loop's final approach and "get error" run on it.
3. **No camera -> table calibration.** The table's or the board's pose is a measurement, not a calibration: a ChArUco
   board on the taskboard, seen by the calibrated cam1, gives the board's pose in the base frame (cross-check: touch one
   point with the TCP). Re-measured at the start of each session, it shows whether the board moved, and it places the
   board in the sim scene (code/sim layout.yaml). The board top's known height also gives monocular pose estimation the
   depth cam1 lacks.

## Consequences

- Before 1: set the workspace box in cells/UFactory_850_3/workspace.yaml (empty now; the calibration needs it to
  start). Someone at the emergency stop (the collect steps are new motions). Save only after PASSED: it replaces cam1's
  calibration for everyone using cell 04.
- The WSG must hold a ChArUco board firmly: a small board or a printed handle.
- 2 depends on the wrist camera being mounted and added to the cell's config (organisers).
- After 1: the sim's context camera takes the real pose and lens (code/sim/cable_scene/layout.yaml, cameras.context).

## Rejected alternatives

- Camera -> table instead of camera -> robot: still needs table -> robot (a touch-off), so two errors add up, and the
  TCP length (172 mm) was only measured with a ruler.
- Three calibrations (adding camera -> table): it adds nothing once 1 is done (decision point 3).
- cam1 only, no wrist camera calibration: the gripper occludes the hole at the moment the loop needs it most.

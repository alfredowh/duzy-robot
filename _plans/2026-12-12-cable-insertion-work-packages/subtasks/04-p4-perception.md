# P4: Perception

Group: Engineered. Fills slot: Locate (`locate`). In tracks: T0, T1, T2, T4, T5.
Owner: _(name)_. Effort (hours): 5-7. Risk: Med. Plan: `../plan.md`, work package P4.

## Goal

Wrist camera: grasp offset of the plug in the fingers. Context camera: find a moved plug (stretch).

## Interface it must honour

- `locate_plug(ctx_img) -> plug_pose; grasp_offset(wrist_img) -> (dx, dy, dyaw)`

## Scope

- Output: grasp_offset(), locate_plug(); hand-eye with cell.calibrate (ChArUco)
- Needs: wrist + context camera
- Depends on: P0 Cell platform and safety

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Grasp offset in mm from the wrist image, repeatable over 20 grasps
- Day 2 (Sun 12:00): locate_plug() finds a plug moved by +-50 mm
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

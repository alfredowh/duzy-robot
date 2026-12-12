# P8: Automatic scene building (video to USD)

Group: Sim. Fills slot: Sim scene (`sim`). In tracks: T2, T4, T5.
Owner: _(name)_. Effort (hours): 8-10. Risk: High. Plan: `../plan.md`, work package P8.

## Goal

One command turns a phone video of the cell into a metric USD scene in Isaac Sim with the robot, gripper, board, connector and cameras: no GUI steps, so it can be rebuilt any time.

## Interface it must honour

- `sim/scene.usd + Isaac Lab env id`

## Scope

- Output: build_scene.py: video -> frames -> camera poses (COLMAP) -> NuRec / 3DGUT reconstruction -> USD; ChArUco in the video sets scale and table frame; UF850 URDF->USD at the hand-eye base pose; WSG prismatic fingers; collision proxies for table, board, connector (~1 mm clearance); wrist + context cameras from calibration -> sim/scene.usd
- Needs: phone, Brev duzy-gpu (L40S)
- Depends on: nothing: can start now

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): build_scene.py runs end to end on one video; robot sits at the right place in the scene
- Day 2 (Sun 12:00): Rebuild from a new video without hand edits; stretch: live scene update during the demo
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

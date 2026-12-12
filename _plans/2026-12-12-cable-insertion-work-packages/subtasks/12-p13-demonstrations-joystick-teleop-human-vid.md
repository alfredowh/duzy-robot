# P13: Demonstrations: joystick teleop (+ human videos)

Group: Learning. Fills slot: Data (`data`). In tracks: T1, T3, T4.
Owner: _(name)_. Effort (hours): 6-8. Risk: Med. Plan: `../plan.md`, work package P13.

## Goal

Collect the demonstrations the policy learns from: joystick teleop on the cell, scripted auto-demos from P2's loop, and human videos as a stretch.

## Interface it must honour

- `LeRobot v2 dataset dir + modality.json + dataset card`

## Scope

- Output: 50+ labelled joystick episodes (reach + grasp to the pre-insert pose) via record_start/stop; auto-demos from the self-resetting loop; stretch: human-video episodes retargeted to gripper trajectories
- Needs: DualShock 3 or SpaceMouse on the cell computer, person at the e-stop
- Depends on: P0 Cell platform and safety

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): 20 joystick episodes recorded and labelled (Start = success, Select = failure) by 18:00
- Day 2 (Sun 12:00): 50+ episodes plus auto-demos; stretch: 20 human-video episodes retargeted
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

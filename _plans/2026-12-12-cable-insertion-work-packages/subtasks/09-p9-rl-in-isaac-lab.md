# P9: RL in Isaac Lab

Group: Sim. Fills slot: Insert (`insert`). In tracks: T2, T4.
Owner: _(name)_. Effort (hours): 10-14. Risk: High. Plan: `../plan.md`, work package P9.

## Goal

Factory/FORGE-style insertion env; residual policy on top of the scripted spiral, trained with randomised grasp offsets.

## Interface it must honour

- `insert(pre: PreInsert, offset) -> InsertResult{ok, depth_mm, trace, reason}`

## Scope

- Output: Isaac Lab env, residual policy, insert_rl() with the insert signature, sim success curve
- Needs: Brev L40S, the connector geometry
- Depends on: P8 Automatic scene building (video to USD)

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Env runs with a plain table if P8 is late; scripted spiral as the sim baseline
- Day 2 (Sun 12:00): Residual beats the scripted spiral in sim; on the robot only if it also wins there
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

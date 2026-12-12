# P2: Scripted grasp and insert

Group: Engineered. Fills slot: Grasp + reach (`reach`), Insert (`insert`). In tracks: T0, T1, T2, T4, T5.
Owner: _(name)_. Effort (hours): 8-10. Risk: Med. Plan: `../plan.md`, work package P2.

## Goal

Taught poses, straight push on compliant tips, spiral fallback, jam back-off, 3 strikes then regrasp.

## Interface it must honour

- `reach(plug_pose | None) -> PreInsert{tcp_pose, grasp_ok, width}`
- `insert(pre: PreInsert, offset) -> InsertResult{ok, depth_mm, trace, reason}`

## Scope

- Output: reach_scripted(), insert_scripted() with the slot signatures
- Needs: cell 04, person at the e-stop
- Depends on: P0 Cell platform and safety, P1 Hardware and fixtures

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Latched insertion at the fixed plug pose, 5 tries
- Day 2 (Sun 12:00): >= 9/10 at the fixed pose; jam recovery works live
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

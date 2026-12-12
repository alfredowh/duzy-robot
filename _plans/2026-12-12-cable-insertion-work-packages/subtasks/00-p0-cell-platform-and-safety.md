# P0: Cell platform and safety

Group: Foundation. Fills slot: Cell I/O (`cell`). In tracks: T0, T1, T2, T3, T4, T5.
Owner: _(name)_. Effort (hours): 4-6. Risk: Low. Plan: `../plan.md`, work package P0.

## Goal

One wrapper around cell_api that every module uses, with a stub mode, the attempt log and the safety layer.

## Interface it must honour

- `CellIO: move_j / servo / gripper / images / state (incl. effort, estimated wrench) / record / stop; AttemptLog.write(attempt)`

## Scope

- Output: code/cable/cell_io.py (real + stub), AttemptLog JSONL schema, configs/poses.yaml (taught poses), safety layer (current cap, workspace box, timeouts)
- Needs: cell 04, CELL_TOKEN
- Depends on: nothing: can start now

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Stub and real mode both run a taught move; recording on; log schema frozen by 14:00
- Day 2 (Sun 12:00): Servo bridge shared with P6 (chunks -> servo, 0.5 rad/s, <= 0.1 rad per target)
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

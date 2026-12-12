# P11: Orchestrator and UI

Group: Product. Fills slot: Orchestrator + UI (`orchestrate`). In tracks: T0, T1, T2, T3, T4, T5.
Owner: _(name)_. Effort (hours): 6-8. Risk: Low. Plan: `../plan.md`, work package P11.

## Goal

State machine locate -> grasp -> reach -> insert -> verify -> retry that loads modules by name from track.yaml; web UI.

## Interface it must honour

- `run(track.yaml, n) -> attempts; web UI start / stop / live trace`

## Scope

- Output: code/cable/run.py, configs/tracks/*.yaml, web UI: start / stop, live residual + audio trace, cameras, attempt history, explanations
- Needs: -
- Depends on: P0 Cell platform and safety

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): End to end on stubs; switching a module is a one-line track.yaml change
- Day 2 (Sun 12:00): Live trace with contact and click marked
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

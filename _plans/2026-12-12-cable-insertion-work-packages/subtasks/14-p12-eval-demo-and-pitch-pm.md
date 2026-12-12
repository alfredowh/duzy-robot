# P12: Eval, demo and pitch (PM)

Group: Product. Fills slot: Eval + pitch (`eval`). In tracks: T0, T1, T2, T3, T4, T5.
Owner: _(name)_. Effort (hours): ongoing. Risk: Low. Plan: `../plan.md`, work package P12.

## Goal

Same start poses for every A/B, a metrics sheet, the demo script, backup video, the pipeline self-assessment.

## Interface it must honour

- `ab_run(tracks, start_poses) -> metrics.csv; demo script; backup video`

## Scope

- Output: ab_run(), metrics.csv, runs in RUNS.md, backup video, pitch
- Needs: -
- Depends on: P11 Orchestrator and UI

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Organiser questions answered; first good run recorded as backup video
- Day 2 (Sun 12:00): A/B table, three rehearsals, pitch
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

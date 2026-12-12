# P3: Contact sensing and verify

Group: Engineered. Fills slot: Verify (`verify`). In tracks: T0, T1, T2, T3, T4, T5.
Owner: _(name)_. Effort (hours): 6-8. Risk: High. Plan: `../plan.md`, work package P3.

## Goal

Force-aware without an F/T sensor: the controller's estimated wrench and joint torques (from currents), a microphone click, the coloured band, the pull test.

## Interface it must honour

- `verify(attempt) -> Seated{seated, confidence, signals}`

## Scope

- Output: contact.py (estimated wrench stream, contact event), verify(); kitchen-scale calibration of the estimate in N
- Needs: kitchen scale, USB mic
- Depends on: P0 Cell platform and safety

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Estimated wrench sees contact; pull test and depth check in verify()
- Day 2 (Sun 12:00): Seated / jammed classifier on the logged traces (with the click and the band as labels)
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

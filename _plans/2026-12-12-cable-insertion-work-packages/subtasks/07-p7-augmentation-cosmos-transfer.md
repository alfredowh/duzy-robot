# P7: Augmentation (Cosmos Transfer)

Group: Learning. Fills slot: Data (`data`). In tracks: T3, T4.
Owner: _(name)_. Effort (hours): 4. Risk: Med. Plan: `../plan.md`, work package P7.

## Goal

Re-light and re-texture the demo videos so the VLA survives venue light; actions unchanged.

## Interface it must honour

- `LeRobot v2 dataset dir + modality.json + dataset card`

## Scope

- Output: augmented LeRobot dataset
- Needs: H100 or L40S, 2-4 GPU-h
- Depends on: P5 Data pipeline

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): 10 clips augmented and checked by eye
- Day 2 (Sun 12:00): Augmented set in a P6 run, compared with the plain one
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

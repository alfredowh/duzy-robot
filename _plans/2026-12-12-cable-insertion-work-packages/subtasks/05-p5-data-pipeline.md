# P5: Data pipeline

Group: Learning. Fills slot: Data (`data`). In tracks: T1, T3, T4.
Owner: _(name)_. Effort (hours): 4-6. Risk: Med. Plan: `../plan.md`, work package P5.

## Goal

Organisers' dataset and our own recordings in one LeRobot v2 format that GR00T loads; self-resetting auto-label loop.

## Interface it must honour

- `LeRobot v2 dataset dir + modality.json + dataset card`

## Scope

- Output: data/cable-*/ (LeRobot v2 + modality.json), converter script, dataset card, Flora demo scores
- Needs: dataset access, disk (local-only/)
- Depends on: P0 Cell platform and safety

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Given dataset converted and loading in the GR00T dataloader by 18:00
- Day 2 (Sun 12:00): Our scripted attempts converted and added (auto-labelled)
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

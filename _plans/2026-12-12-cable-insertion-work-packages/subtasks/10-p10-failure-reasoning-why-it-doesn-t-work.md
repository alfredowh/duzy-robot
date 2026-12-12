# P10: Failure reasoning: why it doesn't work

Group: Product. Fills slot: Explain (`explain`). In tracks: T1, T2, T4, T5.
Owner: _(name)_. Effort (hours): 4-6. Risk: Low. Plan: `../plan.md`, work package P10.

## Goal

Cosmos Reason 2 reads a failed attempt's clip, wrench trace and log and says why it failed, from a fixed list; the answer drives the retry and feeds the agentic fallback (P14).

## Interface it must honour

- `explain(attempt) -> {cause, suggestion}`

## Scope

- Output: explain(): cause in {grasp offset, edge catch, half-seated, dropped, cable pull, perception, other} + evidence + suggestion; shown in the UI; handed to P14 as the failure constraint
- Needs: build.nvidia.com API key
- Depends on: P0 Cell platform and safety

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Runs offline on 10 logged failures; agreement with a human label
- Day 2 (Sun 12:00): Live in the UI; stretch: the reasoning starts P14's repair loop after 3 failures in a row
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

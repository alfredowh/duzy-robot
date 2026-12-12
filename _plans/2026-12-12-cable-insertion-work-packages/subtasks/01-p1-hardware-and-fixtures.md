# P1: Hardware and fixtures

Group: Foundation. Fills slot: Fingers + fixtures (`hardware`). In tracks: T0, T1, T2, T3, T4, T5.
Owner: _(name)_. Effort (hours): 3 + print time. Risk: Med. Plan: `../plan.md`, work package P1.

## Goal

Printed parts that make the grasp repeatable and the insert compliant.

## Interface it must honour

- `Printed parts + configs/hardware.yaml (tip stiffness, cradle pose)`

## Scope

- Output: V-groove RCC fingertips (2-3 stiffnesses), plug cradle, wrist camera mount (if not on the cell), mic mount, coloured band on the plug
- Needs: 3D printer, calipers, connector sample
- Depends on: nothing: can start now

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Tips and cradle printed and mounted by 16:00
- Day 2 (Sun 12:00): Best stiffness chosen from the P2 attempt log
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

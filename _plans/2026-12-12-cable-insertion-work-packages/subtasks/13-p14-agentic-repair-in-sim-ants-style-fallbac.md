# P14: Agentic repair in sim (ANTS-style fallback)

Group: Sim. Fills slot: Insert (`insert`), Explain (`explain`). In tracks: T4, T5.
Owner: _(name)_. Effort (hours): 8-12. Risk: High. Plan: `../plan.md`, work package P14.

## Goal

When the robot keeps failing: rebuild the failure in sim (real2sim), let a coding agent rewrite the insert program over our primitive API, attack it in sim, and send back only a version that passes the gate.

## Interface it must honour

- `insert(pre: PreInsert, offset) -> InsertResult{ok, depth_mm, trace, reason}`
- `explain(attempt) -> {cause, suggestion}`

## Scope

- Output: repair loop: failure reasoning (P10) -> scene.usd + measured plug/board pose + grasp offset (P8, P4) -> coding agent rewrites insert_program.py (approach angle, offsets, search pattern, force cap) -> adversary perturbs grasp offset, friction, cable pull, pose -> gate: nominal cases + all past failures must still pass -> slow run on the robot
- Needs: scene.usd, an LLM API (coding agent), Brev L40S or local RTX for sim
- Depends on: P8 Automatic scene building (video to USD), P10 Failure reasoning: why it doesn't work, P2 Scripted grasp and insert

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Primitive API frozen (the same calls P2 uses); one recorded failure reproduced in sim
- Day 2 (Sun 12:00): One repaired insert program accepted by the gate and tried slowly on the robot
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

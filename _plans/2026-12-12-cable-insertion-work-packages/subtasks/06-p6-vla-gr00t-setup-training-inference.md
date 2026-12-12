# P6: VLA: GR00T setup, training, inference

Group: Learning. Fills slot: Grasp + reach (`reach`). In tracks: T1, T3, T4.
Owner: _(name)_. Effort (hours): 10-14 + training. Risk: High. Plan: `../plan.md`, work package P6.

## Goal

GR00T N1.7 fine-tuned for grasp + reach to the pre-insert pose, served to the cell through the servo bridge.

## Interface it must honour

- `reach(plug_pose | None) -> PreInsert{tcp_pose, grasp_ok, width}`

## Scope

- Output: training config (NEW_EMBODIMENT, wrist + context cams, 6 joints + gripper), checkpoints, policy server, reach_vla() with the reach signature
- Needs: local 2x RTX PRO 6000 (~6 h per 10k steps); Brev 8x L40S for a parallel run
- Depends on: P0 Cell platform and safety, P5 Data pipeline

## Out of scope

- Any other slot's logic: call it through its signature or a stub.
- Direct `cell_api` calls outside P0's wrapper.

## Verification

- Day 1 (Sat 18:00): Tiny run end to end; inference server answers; training of the real run started by 20:00
- Day 2 (Sun 12:00): Checkpoint on the robot; A/B against reach_scripted() on the same start poses
- Runs through the orchestrator with a one-line `track.yaml` change, in stub mode and on the cell.

# P15: Demo UI: twin view and live status panel

Group: Product. Extends P11's web UI (one UI, not a second app). Owner: alfredo (asked for it, 2026-12-12; team confirms).
Effort (hours): 3-5. Risk: Medium (headless Isaac Sim frames). Plan: `../plan.md`; design:
`_analysis/2026-12-12-real2sim-v3-brainstorm/design.md` section 8. **Reminder set for 2026-12-13 morning.**

## Goal

The live pitch demo (2026-12-13 17:00) shows this UI plus the one-pager (architecture + NVIDIA stacks in development
and rollout).

## Scope

- **Start / Stop.** STOP is never gated (rule 01) and calls the cell's stop, not only the UI's state.
- **Twin frames**: frames from headless Isaac Sim (rendered twin, ghost arm = real joints over the rehearsed plan),
  a few fps, so the sim does not slow down.
- **Live status panel**: sync state AGREE / SOFT / HARD; L0 values (joint error vs rehearsal, effort residual);
  L1 values (render-and-compare IoU, pose residual); last resync and why; the version in use (v1 / v2 / v3).
  Until P16 feeds it, it shows a mock-up, labelled as such.
- Needs: P11 (UI shell), P16 (twin and monitor values).

## Verification

- Start / Stop work on stubs (SimCell) and on the cell with someone at the e-stop.
- Frames update while the sim step time stays within budget (P16 benchmark).

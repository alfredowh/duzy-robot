# KIT-ADR-006 - v3: a real2sim twin; rehearse in Isaac Sim, replay on the real arm, a monitor watches

**Status:** PROPOSED (alfredo agreed each point, 2026-12-12 evening; the team confirms)
**Date:** 2026-12-12
**Deciders:** alfredo, 2026-12-12 ("we do have a realtime real2sim pipeline and run the policy or rehearsed in the sim ... the cable insertion is done by mirroring the policy ran in sim and mirrored in the real"; "the easier is the one we should try"; "I would actually prefer all the obj in sim bcs it might be shift in real")
**Supersedes:** -
**Amends:** -
**Relation:** KIT-ADR-004, KIT-ADR-005; docs/PLAN.md v3 (proposed)
**Topic:** sim, architecture
**Sets:** v3 mirror mode = rehearse in sim then replay the same servo batches on the real arm; the same controller code via a SimCell with cell_api.Cell's interface; every object a prim updated by batched pose writes; a layered disagreement monitor; the v3 case is the pick (not the plug-in); live twin on the laptop, the Brev GPU on demand if the laptop is too slow; L0 on the cell's Jetson only if the null run shows it matters.
**Evidence:** _analysis/2026-12-12-real2sim-v3-brainstorm/ (design.md, research/A, B, C)

## Context

v1 scripts the take-out and the move and closes the loop only for the insertion. v2 (Kosma, design pending) computes
the trajectory from 6-DoF poses. alfredo's v3 idea: a real-time real2sim twin in Isaac Sim, the motion run in sim and
mirrored on the real UF850, the twin kept in sync during the rollout and resynced when sim and real disagree, like
a virtual controller running next to the real one. The pitch is 2026-12-13 17:00, so v3 is pitch + partial prototype.

## Decision

1. **Mirror mode: rehearse, then replay.** Each segment is planned and rehearsed in sim, then sent to the real arm as
   the same timed `servo()` batches. A ghost arm follows the real joints. Lockstep (rejected: Wi-Fi jitter, 1 s
   self-stop, erases the prediction) and sim-runs-ahead (roadmap, v4) are not used now.
2. **The same controller**: a `SimCell` with `cell_api.Cell`'s methods, forked from the organisers' `FakeCell`, runs
   the cell's own `ServoLoop` on the Isaac Sim UF850 with sim time. Wandelbots NOVA was checked and is not used (no
   UFactory robot); not cited in the pitch (alfredo: "dont cite NOVA").
3. **Scene update**: every object is a prim; batched pose writes with a per-object rate and deadband; a free object is
   teleported, a grasped one gets its in-hand offset, an object in contact is never teleported (stop instead). A
   benchmark decides whether slow objects drop to on-trigger only.
4. **Monitor**: L0 at 125 Hz (joints vs lag-shifted rehearsal, effort, gripper) stops at once; L1 at 1-5 Hz
   (render-and-compare from cam1, pose residual) resyncs. Every pose source goes through one `PoseEstimate` interface,
   so v2's estimator plugs in (v4).
5. **The v3 case is the pick** (pick, lift, move to hover above the socket). The plug-in stays with the v1/v2 closed loop.
6. **The cable is not simulated**; plugs are rigid with SDF colliders. Newton stays on the roadmap for later use cases
   (cable, many parallel twins, differentiable tuning); revisit after the pitch (alfredo: "i dont want to limited to not
   considering newton").
7. **Compute**: live twin, SimCell, monitor and UI on the laptop (Isaac Sim 6.0.0, headless); training and batch
   rehearsal on the RTX PRO 6000 box. If the laptop shows a latency or runtime problem, the twin moves to the Brev L40S,
   started on demand and stopped when idle (P17); the laptop stays the only link to the cell.
8. **L0 on the Jetson only if the null run shows it matters** (Wi-Fi RTT p99 > ~50 ms or a dropout > ~200 ms): a
   small plain-Python watchdog next to the gateway, the organisers allow it (alfredo, 2026-12-12). Otherwise nothing
   new runs on the Jetson.
9. **Owner** of the twin and the monitor: alfredo.

## Consequences

- Every real motion is rehearsed before it runs; STOP stays ungated (rule 01).
- A null run at the cell (someone at the e-stop) is needed before any threshold means anything.
- `scene.usda` has never been opened in Isaac Sim: that is the first blocker.
- v4 (v2 + v3) stays open until v2's design is known.

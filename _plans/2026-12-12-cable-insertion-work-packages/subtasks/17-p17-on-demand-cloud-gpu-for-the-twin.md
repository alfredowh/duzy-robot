# P17: On-demand cloud GPU for the twin

Group: Sim / infra. Owner: alfredo. Effort (hours): 2-3. Risk: Medium. Decision: KIT-ADR-006 point 7.
Design: `_analysis/2026-12-12-real2sim-v3-brainstorm/design.md` section 11.

## Goal

Only if the laptop (RTX A5500, Isaac Sim 6.0.0) shows a latency or runtime problem: run the twin on the Brev L40S
(`duzy-gpu`, ~USD 1.74/h from the ~USD 1000 credit), started on demand, never left running idle.

## Scope

- `twin-gpu up`: `brev start duzy-gpu`, wait until ready, SSH tunnel, start Isaac Sim headless + SimCell there.
- `twin-gpu down`: `brev stop duzy-gpu`.
- Idle watchdog on the instance: stop it after ~20 min without a connected client.
- The laptop stays the only link to the cell (the cloud cannot reach the cell's Wi-Fi): it relays robot state and
  camera frames up and the rehearsed plan down. L0 never runs in the cloud.

## Verification

- `up` -> frames reach the demo UI; `down` -> `brev ls` shows the instance stopped.
- Idle watchdog tested once with a short timeout.

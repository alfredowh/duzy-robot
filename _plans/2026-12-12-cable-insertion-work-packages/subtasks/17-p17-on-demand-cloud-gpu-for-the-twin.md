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

## State (2026-12-12 evening)

- Written: `code/twin_gpu/` (`twin-gpu up|down|status|ssh|logs`, `idle_watchdog.sh`, `config.env.example`, README).
- Checked without starting the instance: syntax, `status` against Brev, the watchdog's three paths in dry-run mode.
- Open, at the first real `up`: does `shutdown -h` inside the instance stop billing (Brev shows STOPPED)?; install
  Isaac Sim there (driver 565, run the compatibility check); end-to-end `up` -> frames -> `down`.

## Live test 2026-12-12 19:03-19:15 (~USD 0.30)

up 43 s, down < 1 min. Two bugs fixed (watchdog pgrep, shared SSH master). The watchdog's OS shutdown leaves the
instance UNHEALTHY in Brev, not STOPPED (likely still billing): open decision how the idle guard stops it for real.

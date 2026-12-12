# twin_gpu: the v3 twin on the Brev GPU, only on demand (P17)

The twin runs on the laptop first. Only if the laptop shows a latency or runtime problem do we move it to the Brev L40S
(`duzy-gpu`, ~USD 1.74/h from the hackathon credit). These scripts make sure the GPU only runs while we use it.
Decision: KIT-ADR-006 point 7; task: `_plans/2026-12-12-cable-insertion-work-packages/subtasks/17-...`.

```bash
cp code/twin_gpu/config.env.example code/twin_gpu/config.env   # once; adjust TUNNELS / TWIN_CMD
code/twin_gpu/twin-gpu up       # start, watchdog, twin (if TWIN_CMD), tunnel, budget cap
code/twin_gpu/twin-gpu status   # state, tunnel, cap, hours and cost so far
code/twin_gpu/twin-gpu down     # stop; waits until Brev shows STOPPED
```

## Guards against burning credit

| Guard | Where | Fires when |
|---|---|---|
| `twin-gpu down` | laptop, by hand | we are done |
| budget cap | laptop, background timer armed by `up` | `MAX_HOURS` (3 h) after `up` |
| idle watchdog (`idle_watchdog.sh`), **warn only** | on the instance | no SSH/tunnel from the laptop, no client on the tunnelled ports and no fresh `~/twin_gpu/keepalive` for `IDLE_MIN` (20 min): logs a warning (`twin-gpu status` shows it). `ACTION=shutdown` exists but does not stop billing (see the live test) |

A long batch job that should run with nobody connected keeps the instance up with `touch ~/twin_gpu/keepalive` (at
least every `IDLE_MIN` minutes).

## Network

The cloud cannot reach the cell's Wi-Fi. The laptop stays the only link to the cell: it talks to the cell with
`cell_api` and to the twin through the SSH tunnel. L0 (the stop check) never runs in the cloud. Nothing here talks to
the cell or the robot.

## Live test (2026-12-12 19:03-19:15, cost ~USD 0.30)

- `up` from STOPPED to ready in 43 s. `down` -> Brev STOPPED in under a minute.
- Found and fixed: (1) the watchdog never started (`pgrep -f` matched its own remote shell) -> pid files;
  (2) Brev's ssh_config shares one connection (`ControlMaster auto`, `ControlPersist 600`): our tunnel handed its
  forwards to the shared master and exited, so the forwards outlived `down` and the instance never saw "laptop gone"
  -> twin-gpu uses its own connections (`ControlMaster=no`).
- Watchdog: tunnel closed 19:06:21, the instance shut itself down ~6 min later (2 min limit + checks + boot of the
  check), **but Brev then showed it UNHEALTHY, not STOPPED**: an OS shutdown does not stop the instance in Brev, so it
  probably keeps billing. `twin-gpu down` then stopped it properly. So the in-instance shutdown is NOT a safe guard on
  its own; the reliable guards are `down` and the laptop-side budget cap.

## Checked / not checked (2026-12-12)

- Checked without starting the instance: syntax; `status` against the real Brev org (duzy-gpu STOPPED); the
  watchdog in dry-run mode on the laptop: idle -> shutdown, an open client connection -> busy, fresh keepalive -> busy.
- **Not checked yet (first real `up`):**
  - whether `shutdown -h` inside the instance makes Brev show it STOPPED and stops billing. If not, the watchdog
    must call Brev instead. Check `brev ls` 5 min after a short-timeout test (`IDLE_MIN=2`);
  - Isaac Sim on the instance: not installed there yet. The instance has driver 565 (the laptop runs Isaac Sim 6.0.0 on
    560), so the driver should be fine; run `isaac-sim.compatibility_check.sh` there first;
  - the end-to-end path (`up` -> frames in the demo UI -> `down`).

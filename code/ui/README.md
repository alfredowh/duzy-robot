# Twin console (P15 demo UI)

A local web app that runs "rehearse in the twin, then replay on the target" and shows what happens while it runs.
It is the working version of the mock-up in `docs/pitch/v3-twin-onepager.html`. The mock-up's review is
`_tasks/2026-12-12-c03-kitting/review/2026-12-12-v3-onepager-ui-review.md`. The design is in
`_analysis/2026-12-12-real2sim-v3-brainstorm/design.md` (sections 2, 5 and 8).

Files: `server.py` (stdlib HTTP server and run logic), `static/index.html` (the page), `run_demo.sh` (starts
everything), `test_e2e.py` (end-to-end test against the sim gateway).

## Start

```bash
code/ui/run_demo.sh                       # sim gateway (127.0.0.1:15560) + console on http://127.0.0.1:8090/
code/ui/run_demo.sh --twin                # + headless Isaac Sim twin (http://127.0.0.1:8080, 30-40 s to boot)
code/ui/run_demo.sh --twin --local-l0     # + l0_watchdog.py on 127.0.0.1:15591 (the Jetson watchdog, run locally)
code/ui/run_demo.sh -- --band 0.03        # arguments after -- go to server.py
```

Ctrl-C stops everything the script started: each process group gets SIGINT, then SIGTERM, then SIGKILL. Logs are
written to `local-only/ui/logs/`.

`--twin` checks first whether an Isaac Sim process is already running (an executable `.../kit/kit` or
`.../kit/python/bin/python3`). If one is, the script does not start a second one, because the GPU has only 16 GB.
The twin is started from the repo root: started from `code/twin/`, Kit hung at startup on this laptop.

The server runs in **code/twin's uv env** (Python 3.12). `code/ui`'s own env is Python 3.10, and the organisers'
FakeCell needs 3.11 or newer. `server.py` puts `code/twin` on `sys.path`. To start the server by hand:

```bash
cd code/twin && uv run python ../ui/server.py --gateway-port 15560 [--jetson-l0 127.0.0.1:15591] [--allow-real]
```

## Controls

| Control | What it does |
|---|---|
| **STOP** (button, **Esc**, **Space**) | Never gated. It fires on pointer *press*. Space is ignored only while a checkbox or select has focus. `POST /api/stop`: (1) sets the stop flag that every running `play()` monitor checks, (2) calls `stop()` on the active target from a **fresh** `cell_api.Cell`. cell_api opens a new REQ socket per call, so the stop never queues behind a running `state()` or `servo()`. Each HTTP request has its own thread. (3) It stops the in-process twin SimCell, then reports how long the stop reply and the run thread's end took. It also aborts a resume hold. |
| **sim / real** | The target. `sim` is `sim_gateway.py` on 127.0.0.1, reached with the fake token. `real` is disabled unless the server was started with `--allow-real` **and** `CELL_TOKEN` is in the environment. Then it uses `configs/cell.yaml`. The target cannot change during a run. |
| **Motion** | `joint wave (continuous)`: J2 lifts, J1 yaws, J6 turns, all back. This motion is defined in the UI (`server.wave_plan`), and every joint that moves keeps moving until the end. `joint wiggle`: the null run's `trajectory.joint_wiggle`. `pick:sfp` / `pick:sc`: from `code/twin/pick_plan.py` when it is there; the menu says why when it is not. A pick runs its segments one by one, and each gripper event (`gripper_move`) runs between segments, where the plan holds still. |
| **Speed** | Peak joint speed for wave and wiggle (0.1 or 0.05 rad/s). Pick paths use their own speed. |
| **Inject a disagreement** | Sim target only, wave and wiggle only. From t = 4 s, the stream sent to the target moves J6 off the plan (0.12 rad, ramped over 2 s), like `sim_gateway.py --inject-mode batch`. The sync state goes AGREE, then SOFT, then HARD, and L0 stops the arm. |
| **Cell clear, someone at the e-stop** | Required by the server for Run and Resume on the real target. On sim it is optional. |
| **Run** | Sync: read the target's joints and restart the twin's SimCell there. Plan. Rehearse in the SimCell (real time). If the rehearsal left the plan by more than the band, **nothing is replayed**. Otherwise replay the same stream on the target with the L0 monitor. |
| **Resync** | Read the target's joints and restart the twin's SimCell there. Refused during a run. |
| **Hold 1.5 s: resync, re-rehearse, replay** | Shown after a stop. Runs the same motion again from the arm's current pose. |
| **cam1 image** | Shows `image("cam1")` from the target every 1.5 s, in place of the joint table. On the sim gateway this is FakeCell's gradient (labelled so). Off by default. |

Sync state (the big word): **AGREE** when the target's joints are within `--soft` (20 mrad) of the rehearsal at the
same plan time. **SOFT** below `--band` (50 mrad). **HARD** at or above the band. A HARD reading stops the arm.
**STOPPED** after an operator stop. **RESYNC** while the twin is resynced. **IDLE** when no run is active. L0 stops
when any of these is true: the error against the **plan** exceeds the band (`trajectory.joint_band_monitor`; it also
checks mode != ready and a state older than 0.25 s), the error against the **rehearsal** exceeds the band, or the
operator pressed STOP. With `--jetson-l0 HOST:PORT`, each replayed stream first arms the watchdog through
`l0_link.JetsonL0`, and the run refuses to start without the watchdog's ack.

## What is real, what is not connected

| Panel | Source |
|---|---|
| Target chip, state() latency, state age, mode | real: the target's `state()`, polled at 20 Hz on its own connection (10 Hz on the real target, 4 Hz during a real run) |
| Joint table (left view) | real: measured joints, and the twin's joints (its SimCell; during a replay, the rehearsal at the replay's time) |
| Isaac twin view | real when `isaac_twin.py` runs: its MJPEG, proxied at `/twin/stream`. Otherwise a "Twin offline" placeholder. The console feeds the twin at 30 Hz over UDP 127.0.0.1:5570: `leader` = rehearsal / twin SimCell, `ghost` = target joints. `run_demo.sh` starts the sim gateway with `--no-mirror`, so the gateway's own mirror does not fight this feed. |
| Plan timeline | real: the plan's segments, the current plan time, and markers for gripper events and the injected disagreement |
| Prims table | arm, ghost and jaws are real (ages from the twin's `/stats`). Plugs, sockets and board: **not connected**, because there is no pose source yet (v2) |
| L0 box | real: joint error against the rehearsal and against the plan, a 6 s sparkline with the soft and stop lines, the state() call p50 and max, and the last STOP timing. Effort residual: **not connected** |
| L1 box | **not connected**: render-and-compare is not built |
| Jetson L0 chip | real when `--jetson-l0` is given (armed, watching, disarmed). Otherwise "not configured" |

## Test results (2026-12-12, this laptop, sim gateway only; the real cell was never contacted)

`cd code/twin && uv run python ../ui/test_e2e.py` (needs `run_demo.sh` running). Last run: twin online, local L0
watchdog armed, **PASS**.

| Check | Result |
|---|---|
| Full wave run, 0.1 rad/s, 18.8 s | done. Joint error vs plan max 12.0 mrad (lag), vs rehearsal max 1.0 mrad. AGREE throughout. 196 servo batches |
| STOP mid-replay, 3 tries (t = 2.0, 3.5, 5.0 s) | stop() replied in 4.5-12.3 ms. Run thread ended 17.8-31.1 ms after the request. Sim arm velocity 0 (read straight from the gateway on a separate connection) after 23.0-36.6 ms. No drift in the following 0.5 s. Gateway reply "stopped: the servo ended". Without the twin: 18.7-21.4 ms to velocity 0 |
| STOP during the rehearsal | stop 2.2 ms, run thread ended 10.1 ms, the target did not move |
| Injected disagreement | AGREE, then SOFT at t = 4.45 s, then HARD at 4.96 s, when L0 stopped the arm (sim vs real 51 mrad). Arm velocity 0 afterwards |
| Wiggle at 0.1 rad/s (first test round) | in 2 of 5 rehearsals the twin itself froze at the end of J1's last segment: robot_sdk ServoLoop's `_braking_speed` rounds to 0 (README_l0.md). The rehearsal was 200 mrad off the plan, so the console now refuses to replay such a rehearsal. The wave motion avoids the freeze. |
| Pick (`pick:sc` from the sim gateway's home pose, local L0 watchdog armed per segment) | planned in 40.2 s (90.8 s plan, 7 segments, 2 gripper events). Rehearsal 16.0 mrad vs plan. Replay done: 16.9 mrad vs plan, 3.7 mrad vs rehearsal, AGREE throughout, 921 batches, both `gripper_move` calls reached their goal. Whole run 226 s |

Screenshots in `local-only/ui/`: `idle.png`, `running.png`, `stopped.png`, `l0-stop.png`, `pick-replay.png`
(headless Chrome via `?poll`: fetch polling and single twin frames, because an open SSE stream stops headless
Chrome's virtual-time screenshot).

## Not done / known limits

- **The real target was never used**: no `--allow-real`, no CELL_TOKEN, and 192.168.252.29 / 192.168.16.30 were never
  contacted. The real path is the same code with a different `Cell(...)`. Its first use needs someone at the e-stop
  (rule 01). Neither the wave nor the console's pick replay (segment by segment) has run on the real arm.
- L1 (render-and-compare), the effort residual and object poses are not connected. They are labelled so on the page.
- The pick's gripper events run between segments. The arm is not monitored while the gripper moves (no `play()`
  runs then). The status poller still reads the state.
- `run_demo.sh --twin` hung once with Kit started from `code/twin/`. The fix (start it from the repo root, as the
  working manual start did) is in the script but **not re-tested through the script**: the twin was handed over to
  another session. The tests above used a twin started by hand from the repo root.
- A pick plan takes about 40 s to compute (pick_plan checks both grasp flips). The page shows "Planning the path".
- Rehearsal runs in real time (SimCell is wall-clock), so a run takes twice the plan's duration.
- The cam1 image on the real target goes over the event Wi-Fi. Leave it off during runs.
- Serves on 127.0.0.1 only. `--host` can change that, but anyone on that network could then press Run.

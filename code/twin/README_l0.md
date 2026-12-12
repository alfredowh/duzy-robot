# L0 watchdog on the Jetson

`l0_watchdog.py` is a small process that runs on the cell's Jetson, next to the gateway. When the arm leaves
the rehearsed plan it calls `stop()`.

The laptop's own L0 check (`trajectory.joint_band_monitor`) goes through the event Wi-Fi. There, one `cell_api` call
takes 75 ms typical and up to about 1 s, so that check can be blind for a second. On the Jetson the same `state()`
and `stop()` calls take about 1 ms. The laptop check stays on, and the watchdog adds a second check that is fast and
close to the arm. Someone must still stand at the emergency stop (rule 01).

## What it does

- Reads the token from the **first line of stdin**. It never takes the token as an argument and never reads it from
  a file.
- Listens for the laptop's plan on UDP (default `0.0.0.0:5591`). It acks every message to the sender.
- While a plan is armed and started, it polls `state()` (`--hz`, default 100). It calls `stop()` on a separate,
  pre-connected socket. The stop has no condition in front of it and never waits behind a `state()` that is in
  flight. It stops when:
  - any joint is further than `band` from the plan at `now - t0 - lag_s` (checked from `--grace-s 0.3` s on);
  - `mode != "ready"`;
  - `age_s > --max-age` (0.1 s), or `state()` gives no answer within `--max-age`;
  - with `--heartbeat-s S`: no heartbeat from the laptop for S seconds.
- After a stop it is *tripped*: it stops watching until the next `arm`. It disarms itself `--linger-s` (3 s) after
  the plan ends.
- **It cannot move the arm.** `ALLOWED = {"state", "stop"}` is checked in `Gateway.request()`, every request carries
  empty args, and the client code is vendored (it does not import `cell_api`). Asking it for `move_j` raises
  `PermissionError`.
- It logs every decision (`armed`, `started`, `STOP` with reason, errors, reaction time, `tripped`, `disarmed`) to
  stdout and to a JSON-lines file (`--log`, default `./l0_watchdog-<time>.jsonl`). Once a second it also logs a
  `watch` line: loop rate (`hz`), `state()` round trip p50/max, and the worst joint error in that second.
- Needs only the standard library and `pyzmq`. Tested with Python 3.10 and 3.12.

## Messages (UDP, JSON; long ones zlib-compressed)

| laptop sends | watchdog does | ack |
|---|---|---|
| `{"cmd":"arm","traj":[[t,[6 joints rad]],...],"band":rad,"lag_s":s}` | keeps the plan; not started yet | `{"ack":"arm","points":n}` |
| `{"cmd":"start","t":s}` (`t` = seconds since play() began, about 0) | `t0 = receipt - t`; starts watching | `{"ack":"start","armed":true}` |
| `{"cmd":"ping","t":s}` every 0.1 s | heartbeat; `t0 = min(t0, receipt - t)` (the least delayed message gives the best t0) | none |
| `{"cmd":"disarm"}` | stops watching | `{"ack":"disarm"}` |

A whole plan must fit in one datagram (64 KB after zlib). A 462-point wiggle is 29 KB of JSON, 3.3 KB compressed.

## Laptop side

`l0_link.JetsonL0` handles the messages. `rehearse_replay.py replay --jetson-l0 HOST[:PORT]` uses it:

1. Before each `play()` it sends `arm` with the rehearsed trajectory, `--jetson-band` (default `--band`) and
   `--jetson-lag` (default `--dead + --tau`). Without an ack it refuses to start, so nothing moves.
2. It sends `start` from `play(..., on_start=...)`. This new hook is called with play's time zero; play() is
   otherwise unchanged. After that it sends heartbeats every 0.1 s (it resends `start` until acked).
3. It sends `disarm` after `play()`.

Known gap: if the watchdog dies in the middle of a run, the laptop does not notice. The laptop's own L0 still runs.

## Install and start on the Jetson (not run yet; the cell was not touched)

The gateway listens on the Jetson's own addresses (`cells/UFactory_850_3/cell.yaml`, `gateway.bind`:
192.168.16.30 and 192.168.252.29), **not on 127.0.0.1**. On the Jetson, point the watchdog at its wired address.
Traffic to a host's own address stays inside the host, so the calls are still local.

```bash
# from the repo root on the laptop; <user> = the Jetson login the organisers gave
scp code/twin/l0_watchdog.py <user>@192.168.252.29:~/l0_watchdog.py
ssh <user>@192.168.252.29 'python3 -c "import zmq; print(zmq.__version__)"'   # pyzmq there? else: pip3 install --user pyzmq

# start it: the token goes over ssh's stdin, never into argv or a file (echo is a shell builtin: not in ps)
read -rs CELL_TOKEN        # paste the team token, Enter (or have it already in the shell's env)
echo "$CELL_TOKEN" | ssh <user>@192.168.252.29 \
  'python3 ~/l0_watchdog.py --gateway 192.168.16.30:5560 --udp 0.0.0.0:5591 --heartbeat-s 0.5'
# its log streams back here; Ctrl-C ends ssh (check with: ssh ... 'pkill -f l0_watchdog.py')

# or, so it survives the ssh session: in tmux on the Jetson
ssh -t <user>@192.168.252.29 tmux new -s l0
#   read -rs T; echo "$T" | python3 ~/l0_watchdog.py --gateway 192.168.16.30:5560 --heartbeat-s 0.5; unset T

# then on the laptop (a REAL run: someone at the e-stop)
cd code/twin && uv run --env-file ~/.config/forgis/cell.env python rehearse_replay.py replay --jetson-l0 192.168.252.29
```

UDP port 5591 must be open from the laptop to the Jetson. If it is blocked, `arm` gets no ack and the replay
refuses to start.

## Local test bench (all on 127.0.0.1, never the cell)

`sim_gateway.py` serves SimCell (the organisers' FakeCell set up as the UF850) behind a ZMQ ROUTER, the way the real
gateway does: `state` and `capabilities` are answered at once, every other command runs in its own thread, and
replies are `cell_api.protocol`'s (images included). The **unmodified** `cell_api.Cell("127.0.0.1", "fake-token",
port=...)` drives it. SimCell's UDP mirror to the twin stays on.

```bash
cd code/twin
uv run python sim_gateway.py --port 15560 [--inject-offset 0.2 --inject-after 3 --inject-mode batch]
echo fake-token | python3 l0_watchdog.py --gateway 127.0.0.1:15560 --udp 127.0.0.1:15591 --heartbeat-s 0.5
uv run python rehearse_replay.py replay --sim-gateway 15560 --jetson-l0 127.0.0.1:15591 --path square --yes \
    [--band 0.5 --jetson-band 0.05]   # (b): the laptop's band wide, so only the watchdog can trip
```

With `--sim-gateway`, runs go to `local-only/sim-gateway-runs/`, not to the task's `runs/`. Injection modes:
`batch` moves J6 of every servo batch by the offset, so the stream is no longer the plan and only a check against the
plan sees it. `servo` uses FakeCell's `servo_offset_rad`: the servo misses its targets.

## Test results (2026-12-12, this laptop, watchdog on /usr/bin/python3 3.10)

**(a) Clean run** (TCP square, 17 s, band 0.05 rad, lag 0.1 s): armed, started, watched, no breach, disarmed by the
laptop. Loop rate 100-101 Hz (the `--hz` cap). `state()` round trip p50 1.17 ms, max 3.8 ms. Worst joint error
against the plan: 0.0015 rad. With `--hz 0` (no cap): about 1500 Hz, p50 0.55 ms.

**(b) Injected disagreement** (`--inject-mode batch`, 0.2 rad on J6; the laptop's band 0.5, the watchdog's 0.05),
4 runs:

| run | breaching state reply -> stop reply | breaching sample's stamp -> stop reply | injection -> stop reply | laptop's play() ended after the watchdog's stop |
|---|---|---|---|---|
| b | 12.1 ms | 14.3 ms | 399 ms | +23 ms |
| b1 | 5.7 ms | 12.9 ms | 377 ms | +30 ms |
| b2 | 6.2 ms | 10.1 ms | 380 ms | +46 ms |
| b3 | 6.8 ms | 10.6 ms | 476 ms | +42 ms |

- The watchdog stopped on the first tick that showed a breach. The gateway replied `stopped: the servo ended`.
- The sim arm then held still (J6 0.05379 before and after).
- The laptop's next batch was refused (`not servoing`), so `play()` ended with `stopped: servo batch refused`.
- Injection -> stop is mostly the servo's acceleration-limited ramp toward the offset target (J6 needs about 0.35 s
  to drift 0.05 rad). It is not the watchdog's delay.

**(b') `--inject-mode servo`** (the servo misses J6 by 0.2 rad): robot_sdk's ServoLoop has its own check (the arm
within 0.026 rad of its command) and ended the stream first. The watchdog still stopped 2.4 ms after it saw the
breach; the gateway replied "nothing was moving".

**Heartbeat**: the laptop went silent and the watchdog called stop 0.50 s after the last ping (stop round trip
1.9 ms).

**Not tested here**: the stale-state and `mode != ready` stops (no switch for them in the sim gateway), and
everything on the real Jetson.

**Seen on the way (organisers' robot_sdk ServoLoop)**: the joint-space wiggle through the sim gateway froze the
whole stream at t ≈ 8.4 s (twice). This happens when J1 finishes its last segment:
1. J1's command was left 2e-22 rad from the batch's last point.
2. `_braking_speed(2e-22)` comes out exactly 0 (`sqrt(0.25 + tiny) - 0.5`).
3. The `toward` factor that is shared by all joints then became 0, so every joint stood still. Nothing raised an
   error.

The laptop's L0 caught it (joint error 0.05 rad, about 2 s later). The in-process rehearsal and the real run
(2026-12-12-02) did not hit it, so it depends on timing. The arm stays still, but a replay can stall on the real cell
too.

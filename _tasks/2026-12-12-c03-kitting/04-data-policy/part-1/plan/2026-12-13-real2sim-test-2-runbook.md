# Runbook: real2sim test 2 on cell 04, with the Isaac twin on the NVIDIA GPU cloud (Brev)

Task 2026-12-12-c03-kitting, topic 04-data-policy, part 1. Written 2026-12-13 ~04:00 by the session that ran test 1
(runs 2026-12-13-04..09). For a NEW Claude session (or a person) at the laptop PC3, robot free, someone at the cell.
Repo: `/home/eeschner/duzy-robot` (branch `real2sim`, with uncommitted console work) and test 1's branch
`worktree-jetson-l0-script` (pushed; checked out at `/home/eeschner/duzy-robot/.claude/worktrees/jetson-l0-script`,
below `$W`). Scripts and patches named here live in `$W` unless the path says otherwise.

## 0. Read first (context, ~10 min)
1. `/home/eeschner/duzy-robot/CLAUDE.md` + `.claude/rules/` (safety: someone at the e-stop for EVERY new motion; STOP
   never gated; token only in `CELL_TOKEN`), `docs/PLAN.md` (v3 = this twin).
2. Test 1, newest facts first:
   - `$W/by-pc/PC3-HP-ZBOOK-FURY-16-G9/notes/2026-12-13-real2sim-real-arm.md` (hand-over: what works, open points)
   - `$W/_tasks/2026-12-12-c03-kitting/04-data-policy/part-1/analysis/2026-12-13-sc-pregrasp-offset.md` (why the
     first pick was ~20 mm too low; ruler: the robot base is 24 mm over the white table)
   - run READMEs `$W/_tasks/2026-12-12-c03-kitting/04-data-policy/part-1/runs/2026-12-13-0{4..9}-*/README.md`
3. How the user wants real tests run: interactive, one stage at a time, ask before EVERY motion (AskUserQuestion), slow
   near the parts, a planned STOP partway through each approach, check the wrist camera right before each replay.

## 1. Goal and pass criteria
| # | test | pass |
|---|---|---|
| T1 | redo test 1's first test with the CLOUD twin: console wave on the real arm, Jetson L0 armed, operator STOP at half | stop() < 150 ms; real vs rehearsal < 15 mrad; twin online with the cloud frames; Jetson no false trip |
| T2 | SC pick to the pre-grasp at the MEASURED height (default now), 0.05 rad/s | fingertips on the plug axis within ~3 mm, ~56 mm above the plug body's boot face (phone side photo + wrist frame) |
| T3 | approach in stages at 0.01 rad/s (2 mm/s): STOP at 50 %, 75 %, then to the grasp, jaws open | fingertip ends ~7 mm past the plug's grip line, plug centred, nothing touched |
| T4 | gripper check BEFORE closing: command 40 / 20 / 10 mm, measure the real jaw gap with the ruler | reported vs real width known (test 1: 40 mm commanded -> 34.6 mm reported) |
| T5 | close on the plug (8.1 mm, 10 N), extract 70 mm, hover over port B | plug held, no slip; never the insertion (open loop, sim only) |
Stop the session at any failed criterion and write it up (section 6) before changing anything.

## 2. Before anything moves
### 2.1 Code state (laptop)
- Already applied in `/home/eeschner/duzy-robot`: `2026-12-13-console-retry-slowpick.patch` (02:10), and
  `2026-12-13-measured-base-height.patch` (03:43; `pick_plan.Z_SOURCE = "measured"`, base 24 mm over the table).
- NOT yet applied, apply now (each from the repo root; prints "patching file ..."):
  ```
  patch -p1 -d /home/eeschner/duzy-robot < $W/by-pc/PC3-HP-ZBOOK-FURY-16-G9/patches/2026-12-13-console-jetson-real-only.patch
  patch -p1 -d /home/eeschner/duzy-robot < $W/by-pc/PC3-HP-ZBOOK-FURY-16-G9/patches/2026-12-13-notes-runs.patch
  ```
  The first fixes a real bug: a SIM-target run armed the REAL Jetson watchdog (it then stops the real arm).
- Check: `grep -n "MEASURED_BASE_OVER_TABLE_M\|^Z_SOURCE" /home/eeschner/duzy-robot/code/twin/pick_plan.py` -> 0.024 and "measured".
- Processes: `pgrep -af 'ui/server.py|sim_gateway.py|isaac_twin.py|run_demo'`. A sim-only console + local twin
  started 03:30 by another session runs OLD code (twin log: "robot raised +14.8 mm"). Ask the user before stopping a
  process you did not start; it must be restarted to load the patches.

### 2.2 The GPU cloud twin (Brev `duzy-gpu`, L40S, USD 1.74/h)
**Known blocker (03:30):** `brev start` answered "Organization spending limit exceeded. Contact support to increase
your limit." Check first; if it still says so, the team captain (alfredo) asks the organisers / Brev support, and test 2
runs with the LOCAL twin (2.2b) instead. Do not retry in a loop.
```
B=$W/code/twin/brev_twin.sh          # usage: sed -n 2,24p $B
~/.local/bin/brev start duzy-gpu && ~/.local/bin/brev refresh
~/.local/bin/brev ls                 # wait for: duzy-gpu RUNNING ... READY
SRC_REPO=/home/eeschner/duzy-robot bash $B sync   # REQUIRED after the patches: copies code/twin (+ scene, calib)
bash $B start --fps 8                # twin on the instance (first boot ~3.5 min, then 12-16 s)
bash $B tunnel                       # laptop: HTTP 127.0.0.1:8082, feed UDP 127.0.0.1:5572 (relay over ssh)
bash $B status                       # twin /stats, GPU, relay, tunnel
ssh duzy-gpu 'grep "robot raised" ~/twin_run/isaac_twin.log'   # MUST say -6.0 mm (30 -> 24 mm): measured height
```
Measured in test 1 (sim): end to end input -> frame 265 ms at 8 fps (laptop twin 227 ms); boot 12-16 s; 3 GB GPU.
**Billing runs until `bash $B down`** (no auto-stop). Put that in the cleanup (section 5) and say so to the user.

2.2b Fallback, local twin: the console's `run_demo.sh --twin` (below without the twin flags); the local twin log is
`/home/eeschner/duzy-robot/local-only/ui/logs/isaac_twin.log` and must say "robot raised -6.0 mm".

### 2.3 Console with the real target, the cloud twin and the Jetson
```
cd /home/eeschner/duzy-robot && set -a && . ~/.config/forgis/cell.env && set +a
code/ui/run_demo.sh -- --allow-real --jetson-l0 192.168.252.29 \
    --twin-http http://127.0.0.1:8082 --twin-udp 127.0.0.1:5572        # cloud twin (no --twin: no local Isaac)
# local twin instead: code/ui/run_demo.sh --twin -- --allow-real --jetson-l0 192.168.252.29
```
Run it in the background, log to the run folder. Console: http://127.0.0.1:8090/ (STOP button, Esc, Space).
Check `/api/status`: `real_allowed` true, `jetson.configured` true, `twin.online` true.

### 2.4 Jetson L0 watchdog (cell 04's Jetson, 192.168.252.29)
```
J=$W/by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/jetson_l0.sh
$J login     # the USER runs it (SSH password; never in a file / chat / memory); opens a desktop box if no terminal
$J start     # run in the background: gateway 192.168.16.30:5560, UDP 5591, heartbeat 0.5 s
$J status
```
Test 1 checks to repeat (no motion): `cd /home/eeschner/duzy-robot/code/twin && uv run --env-file
~/.config/forgis/cell.env python l0_still_test.py --jetson 192.168.252.29:5591 --seconds 10` (must not trip), and the
trip test (no motion; the watchdog must stop the resting arm in ~25 ms, "nothing was moving"):
```
cd /home/eeschner/duzy-robot/code/twin && uv run --env-file ~/.config/forgis/cell.env python -c "
import time; from l0_link import JetsonL0; from rehearse_replay import real_cell
c = real_cell(); st = c.state(); assert st['mode'] == 'ready', st['mode']
q = list(st['position']); qx = q[:5] + [q[5] + 0.1]
l0 = JetsonL0('192.168.252.29:5591'); print(l0.arm([(0.0, qx), (5.0, qx)], band=0.05, lag_s=0.1))
l0.on_start(time.monotonic()); time.sleep(2.0); l0.disarm(); print(c.state()['mode'])"
$J status   # its log shows STOP ... reaction_ms
```
After a stop the arm reads `disabled`: `enable()` (no motion).

### 2.5 The cell (someone there)
- After an e-stop the 850 stays `emergency_stop` (joints NaN) until `recover()`; after a STOP it reads `disabled`
  until `enable()`. Both enable the motors, no motion: ask first.
- SC plug seated in its holder (45 deg), SFP in its holder, gripper empty, everyone out of reach except the e-stop
  person. cam1 CANNOT see beside the gripper body: hands there show only on the wrist camera.
- Ask the organisers for a LAN cable to the cell network (Wi-Fi gaps > 0.8 s end runs; see 7).

## 3. Run each test (the same loop every time)
1. Ask (AskUserQuestion) with: what moves, how far, how fast, how long; someone at the e-stop?
2. Start the logger, then the driver, both writing into the run folder (section 4):
   ```
   R=/home/eeschner/duzy-robot/_tasks/2026-12-12-c03-kitting/04-data-policy/part-1/runs/<run id>; mkdir -p $R
   python3 $W/by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/console_logger.py $R &      # read-only, 5 Hz
   python3 -u $W/_tasks/2026-12-12-c03-kitting/04-data-policy/part-1/runs/2026-12-13-05-console-wave-stop/console_run.py \
       real pick:sc --until pregrasp --speed 0.05 > $R/driver.log 2>&1
   ```
   `console_run.py` options: `--until pregrasp|grasp|close|extract|hover`, `--speed` (rad/s joint peak; it also caps
   picks: 0.05 -> 6.7 mm/s, 0.01 -> 2 mm/s in straight lines), `--max-line-mm-s 6` (STOP during the rehearsal if
   faster), `--stop-in "approach along" --stop-seg-frac 0.5` (planned STOP inside the approach), `--stop-at 0.5` (STOP
   at that fraction of the whole replay). Any driver error sends STOP.
3. ~20 s before the replay (the console goes plan -> twin rehearsal -> replay WITHOUT pausing): grab cam1 + the wrist
   camera (`Cell.image("cam1"/"cam2")`), look for hands and the plug in its holder; STOP if anything is off.
4. After the stop: read the arm (mode, joints, TCP via `trajectory.tcp_pose`), grab both cameras, ask the user for
   phone photos (side view at plug height + front view; Galaxy S24, 1x).
5. Write the run's README + RUNS.md line + NOTES.md line + the session log line BEFORE the next motion.

Gotchas from test 1: a watcher can read the PREVIOUS run's phase ("stopped") before the new run starts (wait until
`running` is true); the console re-plans from where the arm is and, for a pick, goes BACK to the pre-grasp first;
the wrist camera node restarted once (resolution 1024x768 -> 2048x1536; its calibration is for 2048x1536).

## 4. Logging (enough for another session to continue cold)
Per run, folder `/home/eeschner/duzy-robot/_tasks/2026-12-12-c03-kitting/04-data-policy/part-1/runs/<YYYY-MM-DD-NN-short>/`:
| file | from | why |
|---|---|---|
| `README.md` | you | goal, git SHA + patches applied, z source (measured), speed, twin (cloud/local + its URL), result, numbers, decision |
| `driver.log` | console_run.py | phases, guard, STOP replies, final joints, console events of the run |
| `console_status.jsonl`, `console_events.jsonl` | console_logger.py | 5 Hz: phase, t_plan, real joints/mode/age, L0 errors, Jetson state, twin stats |
| `jetson_l0.jsonl` | `scp` of the watchdog's log from `corentinplumet@192.168.252.29:~/team04/l0/l0-*.jsonl` (newest) | armed/started/STOP/reaction times on the Jetson |
| `twin_stats.json` | `curl http://127.0.0.1:8082/stats` (cloud) or `:8080` (local), before + after | fps, leader age, collisions |
| `cam1-*.jpg`, `wrist-*-crop.jpg` | the cell cameras | before the replay + at each stop; crop the wrist frame to jaws + plug (people in frame stay out of git) |
| phone photos | the user | `local-only/phone-s24/<date>-real2sim-2/` named `HHMM-SS_<pose>_<view>.jpg` (git-ignored) |
Plus one line per run in `.../runs/RUNS.md`, a line in `/home/eeschner/duzy-robot/NOTES.md` (newest first, with time),
and a running session log `/home/eeschner/duzy-robot/by-pc/PC3-HP-ZBOOK-FURY-16-G9/notes/<date>-real2sim-test2-log.md`
(one line per step: time, action, result, next) that a new session reads first.
Never: the token, the Jetson password, phone photos with people, files > 200 MB in git.

## 5. Cleanup (always, also after a failure)
`$J stop` and `$J logout`; stop the console you started (Ctrl-C / SIGINT to its run_demo.sh PID, not someone else's);
**`bash $B down`** (stops the cloud twin and the instance: billing ends; check `brev ls` says STOPPED); tell the user
where the arm stands (pose, mode, jaws) and what the teammate must do first (`enable()`, move away from the plug).
Commit (isolated worktree if the session is isolated; otherwise ask) and push; never main.

## 6. If a criterion fails
Write the numbers first (README + session log), then propose a fix and ASK. Height/pose offsets: re-measure with the
phone side views (`$W/by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/measure-2026-12-13/`: `phone_prep.py`, `crop.py`,
`side_calc.py`; S24 intrinsics in `local-only/phone-s24/2026-12-13-real2sim/camera_intrinsics_s24_photo4000x2252.json`)
and the wrist frames (`project_wrist.py`, `wrist_predict.py`); see the analysis for the method and its pitfalls.

## 7. Known open points (from test 1)
- Event Wi-Fi: single connects > 1 s; play() retries 0.8 s (patch); a longer gap still ends a run safely. LAN cable.
- cam1 extrinsics (PR #6) ~18-21 mm off in z: do not use cam1 for heights until recalibrated.
- Gripper width offset (40 commanded, 34.6 reported): T4 before any close.
- Remaining ~3 mm in base x at the SC holder (within the measurement accuracy): watch it at the 50 % stop.
- Console UX: no pause per segment, picks restart from the pre-grasp, no automatic run folder (the logger covers the
  state stream).

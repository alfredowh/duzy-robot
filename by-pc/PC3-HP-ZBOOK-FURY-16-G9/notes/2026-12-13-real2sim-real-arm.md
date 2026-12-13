# real2sim on the real arm, cell 04 (2026-12-13, 01:40-02:40 CET)

Runs: `_tasks/2026-12-12-c03-kitting/04-data-policy/part-1/runs/2026-12-13-04..09` (README in each).

## What works
- Jetson L0 watchdog (`code/twin/l0_watchdog.py` on the Jetson): start and stop tests without motion, then armed in every
  real console run; no false trip in motion; reacts in 15-27 ms. Start / stop / status from the laptop:
  `by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/jetson_l0.sh login|start|status|stop|logout` (one SSH login per 8 h; the password is
  never stored; `login` opens a desktop password box when there is no terminal).
- Console (code/ui, `run_demo.sh --twin -- --allow-real --jetson-l0 192.168.252.29`, env from `~/.config/forgis/cell.env`):
  rehearse in the twin -> arm the Jetson -> replay on the real arm; operator STOP answered in 38-94 ms.
- Slow picks: with patch `patches/2026-12-13-console-retry-slowpick.patch` the console's speed (rad/s) caps a pick too
  (0.05 -> x2.7, 6.7 mm/s in straight lines; 0.01 -> x9-13, 1.3-2 mm/s).

## Open
1. **Pose offset**: at the SC pre-grasp the fingertips are > 10 mm off the real plug (operator). Across the jaws it looks
   centred (cam1, wrist, phone); in the phone side views (run 09) the side views put the fingertips ~10-20 mm BELOW the plug axis. Likely cause: the 14.8 mm
   --z-source calib height correction (ChArUco thickness estimated). Next: re-plan with --z-source scene, compare.
2. **Event Wi-Fi**: single connects > 1 s end runs (cell_api opens a new connection per call). `play()` retries a failed
   connection for 0.8 s (patch above); at 02:38 a longer gap still ended a run (ping avg 71 ms, max 444 ms). TODO: a wired
   LAN link from the laptop to the cell's network (ask the organisers), or run the replay loop on the Jetson.
3. **Console bug**: a SIM-target run arms the REAL Jetson watchdog (it then calls stop() on the real arm). Fix:
   `patches/2026-12-13-console-jetson-real-only.patch` (apply, restart the console).
4. The wrist camera node restarted itself once (02:31); afterwards 2048x1536 instead of 1024x768.
5. cam1 cannot see the area beside the gripper body: check hands with the wrist camera or at the cell.
6. Brev twin (`code/twin/brev_twin.sh`, `code/twin/udp_tcp_relay.py`): works with a console on the sim target
   (end to end 265 ms at 8 fps vs 227 ms local); to use it for the real console: restart the console with
   `--twin-http http://127.0.0.1:8082 --twin-udp 127.0.0.1:5572`. The instance `duzy-gpu` bills USD 1.74/h until
   `brev_twin.sh down`.

## State left
- Arm: `disabled` at the SC pre-grasp (~70 mm in front of the SC plug), jaws 34.9 mm. `enable()` / `recover()` first;
  move away from the plug carefully.
- Nothing of this session runs against the cell (console, twin, sim gateway, Jetson watchdog, SSH connection all closed).

## To apply in the working copy (one line each, from any shell)
```
patch -p1 -d /home/eeschner/duzy-robot < by-pc/PC3-HP-ZBOOK-FURY-16-G9/patches/2026-12-13-console-jetson-real-only.patch
patch -p1 -d /home/eeschner/duzy-robot < by-pc/PC3-HP-ZBOOK-FURY-16-G9/patches/2026-12-13-notes-runs.patch
```
(`2026-12-13-console-retry-slowpick.patch` is already applied there.)

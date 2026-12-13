# code/vision/live - two-camera live page (read only)

`live_two_cams.py` shows cam1 + cam2 + robot state in a browser, with an optional goal overlay and offset. It calls only
`state()`, `gripper_state()` and `image()` (one call at a time) and never commands the arm or the gripper (KIT-ADR-008, KIT-ADR-010).

```
set -a; . ~/.config/forgis/cell.env; set +a
~/venvs/cell/bin/python code/vision/live/live_two_cams.py                      # then open http://127.0.0.1:8090/
~/venvs/cell/bin/python code/vision/live/live_two_cams.py --cam1-every 3 --cam2-every 6 --state-every 1
~/venvs/cell/bin/python code/vision/live/live_two_cams.py --goal-program programs/pullplace-reference --goal-pose lin_at_port2
~/venvs/cell/bin/python code/vision/live/live_two_cams.py --goal-program programs/pullplace-reference --auto-goal --goal-pose lin_at_port2
~/venvs/cell/bin/python code/vision/live/live_two_cams.py --save-dir local-only/datasets/live-1   # also keep every bundle
```

- Bundle per image grab: state before, frame, state after. cam2 takes ~2.9 s over Wi-Fi, so cam2 defaults to every 6 s.
- Arm moving: image grabs are skipped whenever the last `state()` read says `moving` is true (also with `--ignore-lock`) and
  the page shows `paused: arm moving`. Defaults: cam1 every 3 s, cam2 every 6 s, state every 1 s, only while the arm is still.
- Motion lock: while `local-only/vision/motion.lock` (main checkout) exists, image grabs pause and the page shows
  `paused: <program> moving`; state keeps polling at 1 Hz. `--ignore-lock` grabs anyway.
- Goal: `--goal-pose` takes the goal cam1/cam2 frames of that key pose (key_poses.json, frames of the source teach run);
  `--auto-goal` takes the pose whose joints are nearest to the current ones (at most `--auto-max-deg`, default 3), `--goal-pose` is the
  fallback. `cam2_overlay.jpg` = goal edges in green on the live frame (`--overlay blend`: 50/50). If `code/vision/servo/offset.py`
  defines `estimate_offset(current_bgr, goal_bgr)`, dx/dy px, rot and conf show on the page, else `offset: n/a`.
- Output (default `local-only/vision/live/` of the main checkout): `cam1.jpg`, `cam2.jpg`, `cam2_overlay.jpg` (<= 960 px wide, atomic
  replace), `state.json`, `index.html`. The page is served on `--bind` (default 127.0.0.1) `--port` (default 8090, alias `--http-port`, 0 = no server). The cell's own port is now `--cell-port` (or `CELL_PORT`).
- Ctrl-C / SIGTERM stop cleanly; one log line per 10 bundles. Token only from `CELL_TOKEN`, host from `CELL_HOST`.

## Share the live page (another laptop on the event Wi-Fi)

```
set -a; . ~/.config/forgis/cell.env; set +a
~/venvs/cell/bin/python code/vision/live/live_two_cams.py --bind 0.0.0.0 --port 8090 --goal-program programs/pullplace-reference --auto-goal
```

At start it prints the URL with the IP of this laptop's interface toward the cell (UDP connect, no traffic). The other person opens
`http://<IP>:8090/` and sees cam1, cam2, the state and the goal overlay. The page has no login: use it on the event Wi-Fi only.

- "Save frame" button (or key `s`, label field optional; `POST /grab` with `{"label": "..."}`) stores the bundle the viewer already holds,
  never an extra cell call: the last cam1 and cam2 JPEGs at the full received size (not the 960 px view), the state before and after
  and the gripper width. Files: `local-only/datasets/<YYYYmmdd>-shared-grabs/` of the main checkout (`--grab-dir` to change),
  `cam1/<NNNNNN>_<label>.jpg`, `cam2/<NNNNNN>_<label>.jpg`, `grabs.jsonl`. The reply and the page show the counter and the last name.
- `--auto-save-every SEC`: also saves a bundle every SEC s while the arm is still and a new frame arrived.
- No endpoint exposes `CELL_TOKEN` or the environment; error texts are scrubbed. `--token-free-only` checks the served files at start.

Tests (offline, fake cell): `~/venvs/cell/bin/python -m pytest code/vision/live -q`

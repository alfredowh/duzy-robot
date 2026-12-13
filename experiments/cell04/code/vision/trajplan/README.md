# trajplan: trajectory search with Cosmos Reason deciding waypoints (KIT-ADR-008 am.20)

Fastest search of a pull -> carry -> insert trajectory in the station-now world (code/sim/world/cell04_world.yaml, the USD scene of
code/sim/brev/cell04_base.usda) around the keypoints of `programs/pullplace-reference-world-1020`:

| file | what |
|---|---|
| geometry.py | obstacles (board, NIC group, SC adapter, holders, parked plugs) from the USD prim bounds, holders at their REAL yaml positions; gripper housing / jaws / carried plug placed with T_fix @ FK (as the sim); fibre cable proxy |
| candidates.py | keypoints, coarse / fine candidates (free-space keypoints only; contact poses = taught only), IK on the sim-world FK, the hard gates |
| render.py | Isaac Sim renders (cam1, cam2, overview) of every candidate by a SECOND headless sim_server.py on the Brev L40S (scratch tree ~/trajplan-c12, ports 8093 / 5571, tmux `trajplan-render`); the shared sim (8092 / 5561, lease "sim") is never touched |
| cosmos_judge.py | one Cosmos Reason request per candidate (Reason1-7B, T 0.3, n = 3 votes), a neutral fact prompt, the decision in code, raw answers logged |
| search.py | coarse pass, one render batch, Cosmos in numeric order with early stop, fine pass where needed, final chain check, new program + trajplan_report.md |
| test_trajplan.py | offline tests (gates on synthetic geometry, the parser on canned answers, the search with fake render / judge) |

    ~/venvs/sim/bin/python code/vision/trajplan/search.py                     # writes programs/pullplace-reference-world-<HHMM>-cosmos
    ~/venvs/sim/bin/python code/vision/trajplan/search.py --no-render --no-cosmos --out /tmp/x   # numeric only
    ~/venvs/sim/bin/python -m pytest code/vision/trajplan/test_trajplan.py -q  # pc1-test-ok: offline unit suite

Needs the Cosmos tunnel on 127.0.0.1:8000 (code/vision/supervisor/tunnel.sh) and ssh to `vision-servo-l40s`. Work files (renders,
search.log, cosmos_raw.jsonl) go to local-only/trajplan/<date-time>/. The chosen program is then run by the adaptive loop:
`rounds.py --program programs/pullplace-reference-world-<HHMM>-cosmos --insert --dry-run` first.

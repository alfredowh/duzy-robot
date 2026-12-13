# Teach checklist for BB: SC into Port B (KIT-ADR-004 am.9, about 10 min, after M4)

This draft (`scportb-world-1235-sim`) is SIM ONLY: its grasp and seat come from the world model. Your teach replaces exactly those
poses. Everything else (approach, pull, carry via, entry, retreat, gripper events, gates, board_ref) is built from your marks by one command.

Start (someone at the E-stop, freedrive):

    ~/venvs/cell/bin/python code/cell/tools/teach_record.py --name sc-portb-final

Type at the prompt, in this order (names are free; the ORDER and the two gripper events are what the tool reads):

| # | You do | Type | Becomes |
|---|---|---|---|
| 1 | home / start | `start` | start (the program uses its own start/home) |
| 2 | jaws open around the SC body in its holder, tool vertical, jaws across the THIN 10 mm side | `g 30 20` then `sc_grasp` | approach1 = grasp1 (taught joints) |
| 3 | close | `g 0 40` (never above 40 N, KIT-ADR-008 am.11) | close event; check the width reads about 10 mm |
| 4 | pull straight up out of the holder, about 100-150 mm | `sc_lift` | lift_up (taught); pull_out = grasp + 25 mm straight up |
| 5 | carry beside the NIC (never over it) to 60-90 mm above Port B, tool vertical, plug over the blue adapter | `above_b` | lin_pre_insert = the cam2 port look (taught) |
| 6 | slowly down until the plug is fully seated (latch) | `seated` | lin_insert_deep (taught); entry = seated - 18 mm along the tool axis |
| 7 | open partly | `g 25 20` | release event (a full `o` is also accepted: replaced by 25 mm 20 N) |
| 8 | up and away | `q` | end of the teach |

The three poses that matter: `sc_grasp` (2), `above_b` (5), `seated` (6, it sets the seat depth: the program enters 18 mm above it =
4 mm above the mouth + the 14 mm SC seat of Michal's model, insert_plugs.py:256).

Then, ONE command (prints every gate; rc 0 = PASS), about 1 min:

    ~/venvs/sim/bin/python code/vision/retarget/sc_program.py from-teach _tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/<the new run> --out programs/scportb-world-$(date +%H%M)

Then, as for every program (KIT-ADR-008 am.22, sim before real):

    code/vision/adaptive/rounds.py 1 --insert --dry-run --plug sc --approach-standoff 20 --program programs/scportb-world-<HHMM> --no-op-check --no-vlm
    VISION_BACKEND=sim code/vision/adaptive/cycle_adaptive.sh 1 --insert --plug sc --approach-standoff 20 --program programs/scportb-world-<HHMM>

The tool refuses a teach without a close event, without an open event after it, or with fewer than two poses between them.

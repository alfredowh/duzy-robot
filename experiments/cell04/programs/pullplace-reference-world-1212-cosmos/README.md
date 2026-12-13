# pullplace-reference-world-1212-cosmos

Written by `code/vision/trajplan/search.py` (KIT-ADR-008 am.20) from `programs/pullplace-reference-world-1020` in the station-now world.
Changed against the source: hover `pre_connector1` +15 mm base y, `lift_up` -15 mm base x (plug 45 mm instead of 32 mm from the NIC
on the pull_out -> lift_up segment), `side_w0a_wrist_trade` -15 mm base x. Every other pose is the source's. Details, candidates,
Cosmos verdicts, timing: `trajplan_report.md` (Cosmos did NOT pass its negative control: the choice is the numeric ranking).

Dry run: `rounds.py 1 --insert --dry-run --program programs/pullplace-reference-world-1212-cosmos --no-op-check --no-vlm` rc 0
(2026-12-13 12:20). Not run in the sim or on the arm yet.

SUPERSEDED by programs/pullplace-reference-world-1220-cosmos (12:20): this search moved the hover and lift_up, which are cam1 look poses; do not run this program.

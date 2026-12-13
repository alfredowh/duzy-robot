# pullplace-reference-world-1220-cosmos

Written by `code/vision/trajplan/search.py` (KIT-ADR-008 am.20) from `programs/pullplace-reference-world-1020` in the station-now world.
Only change against the source: `side_w0a_wrist_trade` -15 mm base x (FK TCP 449.7 -> 434.7 mm x; plug 60.7 mm instead of 46.9 mm from
the NIC at the via). The hover and lift_up (cam1 look poses) and every contact pose are the source's. Details, candidates, Cosmos
verdicts, timing (200 s): `trajplan_report.md`. Cosmos did NOT pass its negative control: the choice is the numeric ranking.

Dry run: `rounds.py 1 --insert --dry-run --program programs/pullplace-reference-world-1220-cosmos --no-op-check --no-vlm` rc 0
(2026-12-13 12:25); its log differs from the 1020 dry run only in the side_w0a segments, plus the sim-before-real gate warning
(KIT-ADR-008 am.22: no sim record for this plan yet). Not run in the sim or on the arm.

# KIT-ADR-002: Challenge C03 kitting; cell preference by gripper

Status: ACCEPTED (challenge), PROPOSED (cell)   Date: 2026-12-12   Decided by: team (challenge); cell order PROPOSED; amended 2026-12-12

## Context
Three challenges (C01 gear, C02 cable, C03 kitting). All cells are driven through `cell_api`; the robot brand matters less than the gripper and the measured fields.
## Decision
C03 kitting with defect rejection. Cell request: 1 Dobot Nova 5 + Robotiq Hand-E, 2 UFactory 850 + OnRobot RG2-FT; avoid SCHUNK EGP-C and Zimmer (two-position grippers: no width, no force), KUKA iisy (enabling switch per move).
## Consequences
Grasp verification from gripper width / grip_detected (and wrench on RG2-FT). First test: grasp of a thin block from the crate.
## Evidence
`../../../../../_analysis/2026-12-11-hackathon-challenges/C03-kitting-defects/analysis.md` (BB's workspace, not in this repo); cell_api guide (gripper section), research task 2026-12-10.

## Amendment 1 (2026-12-12)

The team got cell 3, a UFactory 850 (gateway 192.168.252.29, cell_api port 5560 open, ping OK from PC2B on 2026-12-12). This is the second preference of this ADR (UFactory 850, F/T-equipped family). The gripper and F/T sensor on cell 3 (OnRobot RG2-FT, RG2-FT beta or Schunk WSG 50 with F/T) are confirmed by capabilities() once the token is set; documentation research: _research/2026-12-12-ufactory-850-cell3-docs/.

Owner: "adres 192.168.252.29 robto to ufactory 850 3"

## Amendment 2 (2026-12-12)

Confirmed by the gateway on 2026-12-12 09:38: our cell is UFactory_850_3 (table label 04, 192.168.252.29:5560), WSG 50-110 gripper, one top camera cam1, joint current measured at 125 Hz, no wrench. The first token handed out (accepted by UFactory_850_1 only) was replaced by the correct one. Config without token: configs/cell.yaml.

Owner: "sprobuj tera zten 3. j amam cell 04"

## Amendment 3 (2026-12-12)

The challenge part of this ADR is superseded by KIT-ADR-004: the team does cable insertion. The cell (UFactory_850_3, WSG 50-110) stays.

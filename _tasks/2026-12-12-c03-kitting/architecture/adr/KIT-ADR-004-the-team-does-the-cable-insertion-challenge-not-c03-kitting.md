# KIT-ADR-004 - The team does the cable insertion challenge, not C03 kitting

**Status:** ACCEPTED (team, not BB, 2026-12-12)
**Date:** 2026-12-12
**Deciders:** team, reported by alfredo, 2026-12-12 ("we decided to do rhe cable insertiob")
**Supersedes:** KIT-ADR-002 (the challenge part only; the cell, UFactory_850_3 with a WSG 50-110, stays)
**Amends:** -
**Relation:** KIT-ADR-002, KIT-ADR-003
**Topic:** challenge
**Sets:** Work follows the cable insertion plan package; the simulation twin is built from the organisers' cable insertion CAD.
**Evidence:** _analysis/2026-12-12-cable-insertion-brainstorm/design.md; _plans/2026-12-12-cable-insertion-work-packages/; code/sim/ (cable insertion USD scene)

## Context

KIT-ADR-002 chose C03 (switchgear kitting). On 2026-12-12 the team compared it with cable insertion (brainstorm and
work packages above, deck docs/deck/cable-insertion-reach-and-click.pptx) and chose cable insertion. The task folder
is still named after C03; renaming it is BB's call (task owner).

## Decision

1. The team's challenge is cable insertion: an SC plug into an SC port and an SFP module into a NIC card, on the
   organisers' taskboard, on our cell UFactory_850_3 (table label 04).
2. The plan of record is `_plans/2026-12-12-cable-insertion-work-packages/` (PROPOSED there; tracks and owners still to agree).
3. The simulation scene comes from the organisers' CAD: `code/sim/` (fetch, build, Isaac Sim view).

## Consequences

- KIT-ADR-003 (scripted kitting + GR00T for C03) no longer applies as written; its GR00T-for-the-pipeline idea carries
  over to the cable plan's policy track.
- The kitting topics (02-perception, 03-defects) need new parts for cable insertion, or closing: BB / coordinator to decide.
- The cell, the cell_api rules, the safety rules and the run naming stay as they are.

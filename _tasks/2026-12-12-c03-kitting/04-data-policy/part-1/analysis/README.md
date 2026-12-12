---
state: open
title: 04-data-policy part 1
started: 2026-12-12
topics: []
---
# Analysis - 04-data-policy part 1

Author: claude session forgis-hackathon (f0cb6898), pc1-wsl (ROB-BUKRYJ-B), user bartlomiejbukryj, model unknown, 2026-12-12T04:09:44Z

Task: 2026-12-12-c03-kitting
Topic: 04-data-policy
Part: 1
Milestone: M1
Previous part: -
Session: -
Host: -
ADR folder: architecture/adr

## Findings
- [2026-12-12-gpu-compute-budget.md](2026-12-12-gpu-compute-budget.md): 30k GR00T steps take ~18 h on local 2x RTX PRO 6000 (normal); USD 1,000 Brev credit = ~5-9 cloud runs (best value: Crusoe 8x L40S) or ~575 h of 1x L40S for Isaac Sim.

## Recommendations
- Train GR00T locally; spend Brev credit on Isaac Sim/Replicator (`duzy-gpu`) and parallel training runs only (see the budget file).

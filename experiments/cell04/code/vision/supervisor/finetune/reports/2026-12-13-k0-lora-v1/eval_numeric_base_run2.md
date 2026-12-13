# K0 holder state on 14 held-out real frames

| decider | accuracy | FULL->FULL | FULL->EMPTY | FULL->none | EMPTY->EMPTY | EMPTY->FULL | EMPTY->none |
|---|---|---|---|---|---|---|---|
| numeric | 13/14 = 0.93 | 8 | 0 | 0 | 5 | 1 | 0 |
| base | 10/14 = 0.71 | 4 | 4 | 0 | 6 | 0 | 0 |

| frame | truth | flag | numeric | base | base votes |
|---|---|---|---|---|---|
| 2026-12-13-batch-pull-0016__r1_0_home | FULL |  | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0032__r1_0_hover | FULL |  | FULL | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0033__r1_0_hover | FULL |  | FULL | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0033__r1_1_approach1 | FULL | gripper | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0033__r1_2_lift_up | EMPTY |  | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0033__r2_0_hover | EMPTY | hand | FULL | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0033__r2_1_approach1 | FULL | gripper | FULL | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0037__r1_0_hover | EMPTY |  | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__clear_approach_r1_1 | FULL |  | FULL | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__clear_putback_r1_1 | EMPTY |  | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__r1_0_hover | FULL |  | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0038__r1_1_approach1 | FULL | gripper | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0038__r1_2_lift_up | EMPTY |  | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__r2_0_hover | EMPTY | lying | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |

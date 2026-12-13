# K0 holder state on 14 held-out real frames

| decider | accuracy | FULL->FULL | FULL->EMPTY | FULL->none | EMPTY->EMPTY | EMPTY->FULL | EMPTY->none |
|---|---|---|---|---|---|---|---|
| numeric | 13/14 = 0.93 | 8 | 0 | 0 | 5 | 1 | 0 |
| lora_v1_synth | 14/14 = 1.00 | 8 | 0 | 0 | 6 | 0 | 0 |
| base_on_a100 | 13/14 = 0.93 | 7 | 1 | 0 | 6 | 0 | 0 |

| frame | truth | flag | numeric | lora_v1_synth | base_on_a100 | lora_v1_synth votes | base_on_a100 votes |
|---|---|---|---|---|---|---|---|
| 2026-12-13-batch-pull-0016__r1_0_home | FULL |  | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0032__r1_0_hover | FULL |  | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0033__r1_0_hover | FULL |  | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0033__r1_1_approach1 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0033__r1_2_lift_up | EMPTY |  | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0033__r2_0_hover | EMPTY | hand | FULL | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0033__r2_1_approach1 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0037__r1_0_hover | EMPTY |  | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__clear_approach_r1_1 | FULL |  | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0038__clear_putback_r1_1 | EMPTY |  | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__r1_0_hover | FULL |  | FULL | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__r1_1_approach1 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0038__r1_2_lift_up | EMPTY |  | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__r2_0_hover | EMPTY | lying | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |

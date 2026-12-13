# K0 holder state on 38 held-out real frames

| decider | accuracy | FULL->FULL | FULL->EMPTY | FULL->none | EMPTY->EMPTY | EMPTY->FULL | EMPTY->none |
|---|---|---|---|---|---|---|---|
| numeric | 37/38 = 0.97 | 19 | 0 | 0 | 18 | 1 | 0 |
| base | 28/38 = 0.74 | 17 | 2 | 0 | 11 | 8 | 0 |
| lora_on_l40s | 36/38 = 0.95 | 17 | 2 | 0 | 19 | 0 | 0 |

| frame | truth | flag | numeric | base | lora_on_l40s | base votes | lora_on_l40s votes |
|---|---|---|---|---|---|---|---|
| 2026-12-13-batch-pull-0016__r1_0_home | FULL |  | FULL | FULL | FULL | ['EMPTY', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0032__r1_0_hover | FULL |  | FULL | EMPTY | FULL | ['FULL', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0033__r1_0_hover | FULL |  | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0033__r1_1_approach1 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0033__r1_2_lift_up | EMPTY |  | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0033__r2_0_hover | EMPTY | hand | FULL | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0033__r2_1_approach1 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0037__r1_0_hover | EMPTY |  | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__clear_approach_r1_1 | FULL |  | FULL | EMPTY | FULL | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0038__clear_putback_r1_1 | EMPTY |  | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__r1_0_hover | FULL |  | FULL | FULL | FULL | ['EMPTY', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0038__r1_1_approach1 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-cycle-pull-0038__r1_2_lift_up | EMPTY |  | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-cycle-pull-0038__r2_0_hover | EMPTY | lying | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0051__r1_0_hover | FULL |  | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0051__r1_1_approach1_i0 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0051__r1_1_approach1_i1 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0051__r1_1_approach1_jacref | FULL | gripper | FULL | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0051__r1_2_lift_up | EMPTY |  | EMPTY | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0051__r1_jac_approach1_mx | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0051__r1_jac_approach1_my | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0051__r1_jac_approach1_px | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0051__r1_jac_approach1_py | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0056__r1_jac_pull_out_mx | EMPTY | above | EMPTY | EMPTY | EMPTY | ['FULL', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0056__r1_jac_pull_out_my | EMPTY | above | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0056__r1_jac_pull_out_px | EMPTY | above | EMPTY | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0056__r1_jac_pull_out_py | EMPTY | above | EMPTY | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0056__r1_pb_align_i0 | EMPTY | above | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0056__r1_pb_jacref | EMPTY | above | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0056__r1_pb_release_0 | EMPTY | lying | EMPTY | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0104__r1_0_hover | FULL |  | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0104__r1_1_approach1_i0 | FULL | gripper | FULL | FULL | FULL | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] |
| 2026-12-13-adaptive-0104__r1_2_lift_up | EMPTY |  | EMPTY | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0104__r1_3_put_back | FULL |  | FULL | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0104__r1_pb_align_i1 | EMPTY | above | EMPTY | EMPTY | EMPTY | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0104__r1_pb_align_i2 | EMPTY | above | EMPTY | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0104__r1_pb_align_i3 | EMPTY | above | EMPTY | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |
| 2026-12-13-adaptive-0104__r1_pb_align_i4 | EMPTY | above | EMPTY | FULL | EMPTY | ['FULL', 'FULL', 'FULL', 'FULL', 'FULL'] | ['EMPTY', 'EMPTY', 'EMPTY', 'EMPTY', 'EMPTY'] |

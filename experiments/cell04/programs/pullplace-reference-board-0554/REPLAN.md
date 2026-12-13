# Re-plan for the moved board

T_board_new = sim-world's station-now board (0.5229, 0.00739, -0.0418) m, yaw -89.4 deg, flat (cell04_world.yaml at 4ff44c4; projection vs live cam1: corners 4.4-6.1 px, Port A 2.0 px). T_board_old = (0.6694, 0.0643, -0.0418) m, yaw -90.41 deg: the old placement CONSISTENT with the cam2 measurement of the move (the same three board features in seated_at_approach1 00:44 and in BB's freedrive still 05:40:53, via the cam2 hand-eye: translation (-146.5, -59.3) mm, yaw +1.01 deg about (555.7, 72.5) mm, 1 sigma ~4 mm / 1.5 deg, dz 0 +- 5 mm). NOT the old yaml board (0.6733, 0.0683, yaw -82.68): that pairing rotates the program by 7.7 deg and puts approach1 at (400.1, 33.2) mm, 16.6 mm from BB's freedrive datum (397.1, 16.6); this pairing puts it at (401.6, 20.5), 4 mm from it. See _analysis/2026-12-12-trajectory-automation/2026-12-13-station-now-check.md.

board old  xyz mm [669.4, 64.3, -41.8] rpy deg [0.0, 0.0, -90.41]
board new  xyz mm [522.9, 7.4, -41.8] rpy deg [0.0, 0.0, -89.4]

| pose | old TCP mm | new TCP mm | delta mm | J5 old/new deg | max dq deg | IK err mm/deg | guard |
|---|---|---|---|---|---|---|---|
| pre_connector1 | [605.9, 84.6, 475.7] | [459.0, 26.6, 475.7] | [-146.8, -58.0, 0.0] | -21.7 / -16.2 | 40.8 | 0.000 / 0.000 | ok |
| approach1 | [548.2, 79.9, 4.7] | [401.4, 20.9, 4.7] | [-146.8, -59.0, 0.0] | -2.3 / -16.0 | 23.8 | 0.000 / 0.000 | ok |
| grasp1 | [548.2, 79.9, 4.7] | [401.4, 20.9, 4.7] | [-146.8, -59.0, 0.0] | -2.3 / -16.0 | 23.8 | 0.000 / 0.000 | ok |
| pull_out | [526.0, 77.2, 29.6] | [379.3, 17.8, 29.6] | [-146.7, -59.4, 0.0] | -2.2 / -14.8 | 23.6 | 0.000 / 0.000 | ok |
| lift_up | [613.1, 93.1, 167.2] | [466.1, 35.2, 167.2] | [-147.0, -57.9, 0.0] | -2.2 / -9.6 | 24.3 | 0.000 / 0.000 | ok |
| align_j6 | [732.8, 63.1, 230.1] | [586.3, 7.3, 230.1] | [-146.5, -55.8, 0.0] | -7.5 / -16.0 | 24.8 | 0.000 / 0.000 | ok |
| lin_pre_insert | [619.9, 37.2, 216.7] | [473.9, -20.6, 216.7] | [-146.0, -57.8, 0.0] | -69.7 / -63.6 | 26.9 | 0.000 / 0.000 | ok |
| lin_at_port2 | [723.9, 115.3, 171.1] | [576.5, 59.3, 171.1] | [-147.4, -56.0, 0.0] | -52.1 / -49.0 | 28.7 | 0.000 / 0.000 | ok |
| insert | [721.8, 116.4, 186.4] | [574.3, 60.4, 186.4] | [-147.4, -56.0, 0.0] | -71.7 / -70.8 | 28.0 | 0.000 / 0.000 | ok |
| lin_insert_final | [721.6, 116.3, 175.1] | [574.1, 60.3, 175.1] | [-147.4, -56.0, 0.0] | -68.7 / -67.8 | 27.8 | 0.000 / 0.000 | ok |
| lin_insert_deep | [720.9, 114.3, 164.7] | [573.5, 58.3, 164.7] | [-147.4, -56.0, 0.0] | -67.5 / -66.5 | 27.6 | 0.000 / 0.000 | ok |
| lin_retreat_up | [719.6, 118.2, 179.8] | [572.1, 62.2, 179.8] | [-147.5, -56.0, 0.0] | -69.7 / -68.8 | 27.8 | 0.000 / 0.000 | ok |
| lin_regrasp | [719.6, 118.2, 179.8] | [572.1, 62.2, 179.8] | [-147.5, -56.0, 0.0] | -69.7 / -68.8 | 27.8 | 0.000 / 0.000 | ok |
| lin_press_1 | [719.1, 121.2, 167.4] | [571.6, 65.1, 167.4] | [-147.5, -56.0, 0.0] | -68.1 / -67.0 | 27.8 | 0.000 / 0.000 | ok |
| lin_press_2 | [719.1, 121.2, 167.4] | [571.6, 65.1, 167.4] | [-147.5, -56.0, 0.0] | -68.1 / -67.0 | 27.8 | 0.000 / 0.000 | ok |
| gripper@4951 | [719.1, 121.2, 167.4] | [571.6, 65.1, 167.4] | [-147.5, -56.0, 0.0] | -68.1 / -67.0 | 27.8 | 0.000 / 0.000 | ok |
| lin_press_3 | [718.8, 120.2, 158.3] | [571.3, 64.2, 158.3] | [-147.5, -56.0, 0.0] | -67.5 / -66.3 | 27.8 | 0.000 / 0.000 | ok |
| lin_release | [718.8, 120.2, 158.3] | [571.3, 64.2, 158.3] | [-147.5, -56.0, 0.0] | -67.5 / -66.3 | 27.8 | 0.000 / 0.000 | ok |
| lin_retreat_up2 | [719.6, 118.2, 179.8] | [572.1, 62.2, 179.8] | [-147.5, -56.0, 0.0] | -69.7 / -68.8 | 27.8 | 0.000 / 0.000 | ok |
| lin_retreat | [648.9, -181.7, 282.7] | [648.9, -181.7, 282.7] | [0.0, 0.0, 0.0] | -84.6 / -84.6 | 0.0 | 0.000 / 0.000 | KEPT (free space, box) |
| side_w0a_wrist_trade | [596.7, 95.0, 181.6] | [449.7, 36.8, 181.6] | [-147.0, -58.2, 0.0] | -1.2 / -7.4 | 35.6 | 0.000 / 0.000 | ok |
| side_w0b_wrist_trade | [585.5, 88.8, 197.7] | [438.6, 30.4, 197.7] | [-146.9, -58.4, 0.0] | -0.2 / -5.5 | 93.8 | 0.000 / 0.000 | ok |
| side_w0c_wrist_trade | [557.9, 84.5, 228.1] | [411.1, 25.6, 228.1] | [-146.8, -58.9, 0.0] | -3.1 / -4.8 | 66.7 | 0.000 / 0.000 | ok |
| side_w1_retreat | [448.5, 68.5, 347.1] | [448.5, 68.5, 347.1] | [0.0, 0.0, 0.0] | -21.2 / -21.2 | 0.0 | 0.000 / 0.000 | KEPT (free space, box) |
| side_w1a_reorient | [448.6, 58.5, 347.1] | [448.6, 58.5, 347.1] | [0.0, 0.0, 0.0] | -41.5 / -41.5 | 0.0 | 0.000 / 0.000 | KEPT (free space, box) |
| side_w1b_reorient | [448.7, 48.5, 347.1] | [448.7, 48.5, 347.1] | [0.0, 0.0, 0.0] | -59.1 / -59.1 | 0.0 | 0.000 / 0.000 | KEPT (free space, box) |
| side_w2_reorient | [448.8, 38.5, 347.1] | [448.8, 38.5, 347.1] | [0.0, 0.0, 0.0] | -73.3 / -73.3 | 0.0 | 0.000 / 0.000 | KEPT (free space, box) |
| side_v_above_pre_insert | [619.1, 36.9, 315.6] | [473.1, -20.9, 315.6] | [-146.0, -57.8, 0.0] | -78.2 / -73.6 | 27.2 | 0.000 / 0.000 | ok |

| segment | swept ok | TCP z min mm | min abs J5 deg | max joint step deg | bad samples |
|---|---|---|---|---|---|
| start -> pre_connector1 | True | 363.7 | 0.71 (J5 < 2) | 135.0 | [] |
| pre_connector1 -> approach1 | True | 2.8 | 15.99 | 66.6 | [] |
| approach1 -> grasp1 | True | 4.7 | 15.99 | 0.0 | [] |
| grasp1 -> pull_out | True | 4.7 | 14.76 | 6.1 | [] |
| pull_out -> lift_up | True | 29.6 | 9.58 | 17.8 | [] |
| lift_up -> align_j6 | True | 167.2 | 9.58 | 185.0 | [] |
| align_j6 -> lin_pre_insert | True | 219.5 | 15.99 | 118.9 | [] |
| lin_pre_insert -> lin_at_port2 | True | 172.9 | 49.01 | 29.3 | [] |
| lin_at_port2 -> insert | True | 171.1 | 49.01 | 21.8 | [] |
| insert -> lin_insert_final | True | 175.0 | 67.78 | 3.0 | [] |
| lin_insert_final -> lin_insert_deep | True | 164.7 | 66.47 | 1.3 | [] |
| lin_insert_deep -> lin_retreat_up | True | 164.7 | 66.47 | 2.3 | [] |
| lin_retreat_up -> lin_regrasp | True | 179.8 | 68.77 | 0.0 | [] |
| lin_regrasp -> lin_press_1 | True | 167.4 | 67.04 | 1.7 | [] |
| lin_press_1 -> lin_press_2 | True | 167.4 | 67.04 | 0.0 | [] |
| lin_press_2 -> gripper@4951 | True | 167.4 | 67.04 | 0.0 | [] |
| gripper@4951 -> lin_press_3 | True | 158.2 | 66.32 | 0.7 | [] |
| lin_press_3 -> lin_release | True | 158.3 | 66.32 | 0.0 | [] |
| lin_release -> lin_retreat_up2 | True | 158.3 | 66.32 | 2.5 | [] |
| lin_retreat_up2 -> lin_retreat | True | 179.8 | 68.78 | 26.6 | [] |
| lin_retreat -> home | False | 282.7 | 0.71 (J5 < 2) | 310.8 | [[0.21, [767.6, -118.1, 459.5]], [0.23, [773.0, -116.2, 478.4]], [0.26, [776.2, -115.3, 495.9]], [0.28, [777.3, -115.4, 511.7]]] |
| side:lift_up -> side_w0a_wrist_trade | True | 163.2 | 7.38 | 16.8 | [] |
| side:side_w0a_wrist_trade -> side_w0b_wrist_trade | True | 177.6 | 5.5 | 6.3 | [] |
| side:side_w0b_wrist_trade -> side_w0c_wrist_trade | True | 193.4 | 4.79 | 72.1 | [] |
| side:side_w0c_wrist_trade -> side_w1_retreat | True | 223.7 | 4.79 | 68.6 | [] |
| side:side_w1_retreat -> side_w1a_reorient | True | 344.9 | 21.17 | 20.3 | [] |
| side:side_w1a_reorient -> side_w1b_reorient | True | 344.6 | 41.47 | 17.6 | [] |
| side:side_w1b_reorient -> side_w2_reorient | True | 344.7 | 59.12 | 14.1 | [] |
| side:side_w2_reorient -> side_v_above_pre_insert | True | 315.6 | 73.26 | 7.1 | [] |
| side:side_v_above_pre_insert -> lin_pre_insert | True | 216.7 | 63.61 | 10.0 | [] |

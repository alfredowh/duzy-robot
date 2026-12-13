# Trajectory search 1220 (KIT-ADR-008 am.20)

Source program `programs/pullplace-reference-world-1020`, output `programs/pullplace-reference-world-1220-cosmos`. World `code/sim/world/cell04_world.yaml` (station-now board (0.523, 0.007) m, yaw -89.4 deg).
Numeric gates are hard (candidates.py); Cosmos Reason (nvidia/Cosmos-Reason1-7B on the Brev L40S, 3 votes, T 0.3) decides among the valid candidates and can veto (cosmos_judge.py). Raw answers: `cosmos_raw.jsonl`. Candidate table: `candidates.json`.

## Timing

| step | s |
|---|---|
| numeric_coarse_s | 4.1 |
| render_coarse_s | 112.5 |
| cosmos_coarse_s | 81.2 |
| total_s | 200.0 |
| cosmos_calls | 19 |
| cosmos_call_s_mean | 4.13 |

Render batches: coarse: {"rc": 0, "seconds": 96.8, "stills": 57, "samples": 352}

## Calibration controls

| control | numeric | rendered | Cosmos | reasons |
|---|---|---|---|---|
| control:negative | clear -8.0 mm (nic) | True | True (3/0) | The gripper is holding the SFP plug and moving towards Port A on the NIC. The holder is nearby but not directly in contact yet. Since the gripper is in motion, the gap between the plug and the holder  |
| control:positive | clear 180.4 mm (nic/plug) | True | True (3/0) | The gripper is holding the SFP plug, which is positioned near the NIC's SFP port. Since the plug is being carried towards the port, there is a small gap as the plug hasn't been inserted yet. The align |

**WARNING: Cosmos did not veto the negative control (a pose that collides with the NIC). Its verdicts below carry no evidence on contact; the choice is in effect the numeric ranking.**

## Per keypoint

### pre_connector1

Choice: `pre_connector1:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| pre_connector1:c0 **chosen** | [0, 0, 0, 0] | ok | 303.1 (nic/jawLeft) | 19.7 |  | -13.83 | - | True 3/0 | The gripper is positioned directly above the plug, indicating proximity and alignment. The plug appears ready for graspi |

### approach1

Choice: `approach1:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| approach1:c0 **chosen** | [0, 0, 0, 0] | ok | 6.4 (holder_sc/jawLeft) | 17.5 | 136.3 | -15.77 | - | True 3/0 | The gripper is positioned directly above the SFP plug, which is standing upright in its holder. There is minimal space b |

### pull_out

Choice: `pull_out:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| pull_out:c0 **chosen** | [0, 0, 0, 0] | ok | 40.0 (board/plug) | 17.5 | 136.3 | -14.5 | - | True 3/0 | The gripper has just pulled the SFP plug upward, indicating a small gap as the plug is being extracted. Since the plug i |

### lift_up

Choice: `lift_up:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| lift_up:c0 **chosen** | [0, 0, 0, 0] | ok | 26.4 (nic/plug) | 29.2 | 136.3 | -8.96 | - | True 3/0 | The gripper is carrying the SFP plug through free space towards Port A on the NIC, indicating proximity but not direct c |

### side_w0a_wrist_trade

Choice: `side_w0a_wrist_trade:c2` offset [-15, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| side_w0a_wrist_trade:c0 | [0, 0, 0, 0] | ok | 46.9 (nic/plug) | 27.8 | 136.4 | -2.83 | - | - |  |
| side_w0a_wrist_trade:c1 | [15, 0, 0, 0] | ok | 34.1 (nic/plug) | 26.5 | 136.5 | -2.75 | - | - |  |
| side_w0a_wrist_trade:c2 **chosen** | [-15, 0, 0, 0] | ok | 60.7 (nic/plug) | 29.2 | 136.3 | -2.88 | - | True 3/0 | The SFP plug being carried by the gripper is close but not yet aligned with the NIC port. The gap suggests it's within r |
| side_w0a_wrist_trade:c3 | [0, 15, 0, 0] | FAIL j5 | 47.2 (nic/plug) | 28.0 | 135.9 | -1.98 | - | - |  |
| side_w0a_wrist_trade:c4 | [0, -15, 0, 0] | ok | 47.3 (nic/plug) | 27.5 | 136.7 | -3.76 | - | - |  |
| side_w0a_wrist_trade:c5 | [0, 0, 15, 0] | FAIL swept,wind | 55.2 (nic/plug) | 27.9 | 139.0 | -2.61 | - | - |  |
| side_w0a_wrist_trade:c6 | [0, 0, 0, 8] | FAIL wind | 46.5 (nic/plug) | 27.8 | 144.7 | -2.83 | - | - |  |
| side_w0a_wrist_trade:c7 | [0, 0, 0, -8] | FAIL wind | 46.5 (nic/plug) | 27.8 | 144.8 | -2.83 | - | - |  |

### side_w0b_wrist_trade

Choice: `side_w0b_wrist_trade:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| side_w0b_wrist_trade:c0 **chosen** | [0, 0, 0, 0] | ok | 65.2 (nic/plug) | 62.7 | 136.3 | 3.13 | - | True 3/0 | The gripper is holding the SFP plug and moving towards Port A on the NIC. The holder is nearby, but since the plug is al |
| side_w0b_wrist_trade:c1 | [15, 0, 0, 0] | ok | 53.6 (nic/plug) | 54.6 | 136.3 | 3.0 | - | - |  |
| side_w0b_wrist_trade:c2 | [-15, 0, 0, 0] | ok | 78.0 (nic/plug) | 64.0 | 136.4 | 3.22 | - | - |  |
| side_w0b_wrist_trade:c3 | [0, 15, 0, 0] | FAIL wind | 65.9 (nic/plug) | 49.9 | 137.0 | 4.09 | - | - |  |
| side_w0b_wrist_trade:c4 | [0, -15, 0, 0] | FAIL swept | 66.3 (nic/plug) | 62.8 | 136.4 | 2.38 | - | - |  |
| side_w0b_wrist_trade:c5 | [0, 0, 15, 0] | FAIL swept | 74.8 (nic/plug) | 49.3 | 136.6 | 2.73 | - | - |  |
| side_w0b_wrist_trade:c6 | [0, 0, 0, 8] | FAIL wind | 64.9 (nic/plug) | 50.0 | 146.5 | 3.13 | - | - |  |
| side_w0b_wrist_trade:c7 | [0, 0, 0, -8] | FAIL wind | 65.5 (nic/plug) | 50.0 | 146.2 | 3.13 | - | - |  |

### side_w0c_wrist_trade

Choice: `side_w0c_wrist_trade:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| side_w0c_wrist_trade:c0 **chosen** | [0, 0, 0, 0] | ok | 90.5 (board/plug) | 68.7 | 136.3 | -1.86 | - | True 3/0 | The SFP plug being carried by the gripper is close but not yet aligned with the NIC's Port A, indicating the gripper is  |
| side_w0c_wrist_trade:c1 | [15, 0, 0, 0] | ok | 85.1 (board/plug) | 67.5 | 136.7 | -1.53 | - | - |  |
| side_w0c_wrist_trade:c2 | [-15, 0, 0, 0] | ok | 96.5 (board/plug) | 69.9 | 136.4 | -2.35 | - | - |  |
| side_w0c_wrist_trade:c3 | [0, 15, 0, 0] | FAIL limits,wind | 92.5 (board/plug) | 68.6 | 139.3 | -2.17 | - | - |  |
| side_w0c_wrist_trade:c4 | [0, -15, 0, 0] | FAIL wind | 89.3 (board/plug) | 68.8 | 139.7 | -2.55 | - | - |  |
| side_w0c_wrist_trade:c5 | [0, 0, 15, 0] | FAIL wind | 104.3 (board/plug) | 69.3 | 137.2 | -4.66 | - | - |  |
| side_w0c_wrist_trade:c6 | [0, 0, 0, 8] | FAIL wind | 90.5 (board/plug) | 68.6 | 149.8 | -1.86 | - | - |  |
| side_w0c_wrist_trade:c7 | [0, 0, 0, -8] | FAIL wind | 90.5 (board/plug) | 68.7 | 139.1 | -1.86 | - | - |  |

### side_w1_retreat

Choice: `side_w1_retreat:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| side_w1_retreat:c0 **chosen** | [0, 0, 0, 0] | ok | 180.4 (nic/plug) | 98.3 | 136.3 | -21.17 | - | True 3/0 | The SFP plug being carried by the gripper is close but not aligned with the NIC port. The gripper is moving the plug tow |
| side_w1_retreat:c1 | [15, 0, 0, 0] | ok | 174.1 (nic/plug) | 97.8 | 136.3 | -20.67 | - | - |  |
| side_w1_retreat:c2 | [-15, 0, 0, 0] | ok | 187.3 (nic/plug) | 98.9 | 136.4 | -21.78 | - | - |  |
| side_w1_retreat:c3 | [0, 15, 0, 0] | FAIL limits | 181.5 (nic/plug) | 98.4 | 136.6 | -21.08 | - | - |  |
| side_w1_retreat:c4 | [0, -15, 0, 0] | ok | 180.1 (nic/plug) | 98.2 | 136.2 | -21.36 | - | - |  |
| side_w1_retreat:c5 | [0, 0, 15, 0] | ok | 193.9 (nic/plug) | 99.3 | 136.4 | -23.39 | - | - |  |
| side_w1_retreat:c6 | [0, 0, 0, 8] | ok | 180.4 (nic/plug) | 98.3 | 127.2 | -21.17 | - | - |  |
| side_w1_retreat:c7 | [0, 0, 0, -8] | FAIL wind | 180.5 (nic/plug) | 98.3 | 150.8 | -21.17 | - | - |  |

### side_w1a_reorient

Choice: `side_w1a_reorient:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| side_w1a_reorient:c0 **chosen** | [0, 0, 0, 0] | ok | 178.7 (nic/plug) | 175.6 | 136.3 | -41.47 | - | True 3/0 | The SFP plug is being carried by the gripper, which is moving it towards Port A on the NIC. Since the gripper is holding |
| side_w1a_reorient:c1 | [15, 0, 0, 0] | ok | 172.5 (nic/plug) | 171.6 | 136.3 | -41.39 | - | - |  |
| side_w1a_reorient:c2 | [-15, 0, 0, 0] | ok | 185.5 (nic/plug) | 176.8 | 136.3 | -41.63 | - | - |  |
| side_w1a_reorient:c3 | [0, 15, 0, 0] | ok | 179.2 (nic/plug) | 175.3 | 136.4 | -41.16 | - | - |  |
| side_w1a_reorient:c4 | [0, -15, 0, 0] | ok | 178.9 (nic/plug) | 175.9 | 136.3 | -41.79 | - | - |  |
| side_w1a_reorient:c5 | [0, 0, 15, 0] | ok | 192.3 (nic/plug) | 177.3 | 136.3 | -43.48 | - | - |  |
| side_w1a_reorient:c6 | [0, 0, 0, 8] | FAIL wind | 178.7 (nic/plug) | 175.6 | 137.1 | -41.47 | - | - |  |
| side_w1a_reorient:c7 | [0, 0, 0, -8] | FAIL wind | 178.8 (nic/plug) | 175.6 | 137.1 | -41.47 | - | - |  |

### side_w1b_reorient

Choice: `side_w1b_reorient:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| side_w1b_reorient:c0 **chosen** | [0, 0, 0, 0] | ok | 176.3 (nic/plug) | 173.6 | 136.3 | -59.12 | - | True 3/0 | The SFP plug being carried by the gripper is close to the gripper fingers, indicating minimal distance. Since the grippe |
| side_w1b_reorient:c1 | [15, 0, 0, 0] | ok | 170.3 (nic/plug) | 169.7 | 136.3 | -59.34 | - | - |  |
| side_w1b_reorient:c2 | [-15, 0, 0, 0] | ok | 183.0 (nic/plug) | 174.6 | 136.3 | -58.97 | - | - |  |
| side_w1b_reorient:c3 | [0, 15, 0, 0] | ok | 176.2 (nic/plug) | 173.2 | 136.3 | -58.63 | - | - |  |
| side_w1b_reorient:c4 | [0, -15, 0, 0] | ok | 177.2 (nic/plug) | 173.9 | 136.3 | -59.61 | - | - |  |
| side_w1b_reorient:c5 | [0, 0, 15, 0] | ok | 190.0 (nic/plug) | 175.1 | 136.3 | -60.94 | - | - |  |
| side_w1b_reorient:c6 | [0, 0, 0, 8] | FAIL wind | 176.4 (nic/plug) | 173.6 | 137.1 | -59.12 | - | - |  |
| side_w1b_reorient:c7 | [0, 0, 0, -8] | FAIL wind | 176.4 (nic/plug) | 173.6 | 137.1 | -59.12 | - | - |  |

### side_w2_reorient

Choice: `side_w2_reorient:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| side_w2_reorient:c0 **chosen** | [0, 0, 0, 0] | ok | 174.1 (nic/plug) | 149.9 | 136.3 | -73.26 | - | True 3/0 | The gripper is holding the SFP plug securely, and there is minimal space between the plug and the gripper fingers, indic |
| side_w2_reorient:c1 | [15, 0, 0, 0] | ok | 168.0 (nic/plug) | 149.3 | 136.3 | -73.63 | - | - |  |
| side_w2_reorient:c2 | [-15, 0, 0, 0] | ok | 180.7 (nic/plug) | 150.5 | 136.3 | -72.96 | - | - |  |
| side_w2_reorient:c3 | [0, 15, 0, 0] | ok | 173.4 (nic/plug) | 149.4 | 136.3 | -72.59 | - | - |  |
| side_w2_reorient:c4 | [0, -15, 0, 0] | ok | 175.5 (nic/plug) | 150.3 | 136.3 | -73.93 | - | - |  |
| side_w2_reorient:c5 | [0, 0, 15, 0] | ok | 187.7 (nic/plug) | 151.0 | 136.3 | -74.87 | - | - |  |
| side_w2_reorient:c6 | [0, 0, 0, 8] | FAIL wind | 174.2 (nic/plug) | 149.9 | 141.1 | -73.26 | - | - |  |
| side_w2_reorient:c7 | [0, 0, 0, -8] | FAIL wind | 174.0 (nic/plug) | 149.9 | 137.7 | -73.26 | - | - |  |

### side_v_above_pre_insert

Choice: `side_v_above_pre_insert:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| side_v_above_pre_insert:c0 **chosen** | [0, 0, 0, 0] | ok | 148.2 (nic/plug) | 80.0 | 136.3 | -70.31 | - | True 3/0 | The SFP plug being carried by the gripper is positioned close to the gripper's fingers, indicating minimal distance. Sin |
| side_v_above_pre_insert:c1 | [15, 0, 0, 0] | ok | 142.5 (nic/plug) | 83.8 | 136.4 | -70.7 | - | - |  |
| side_v_above_pre_insert:c2 | [-15, 0, 0, 0] | ok | 154.6 (nic/plug) | 80.4 | 136.3 | -69.96 | - | - |  |
| side_v_above_pre_insert:c3 | [0, 15, 0, 0] | ok | 144.4 (nic/plug) | 84.4 | 136.3 | -69.61 | - | - |  |
| side_v_above_pre_insert:c4 | [0, -15, 0, 0] | ok | 152.7 (nic/plug) | 80.1 | 136.4 | -71.01 | - | - |  |
| side_v_above_pre_insert:c5 | [0, 0, 15, 0] | ok | 161.4 (nic/plug) | 80.6 | 136.5 | -71.87 | - | - |  |
| side_v_above_pre_insert:c6 | [0, 0, 0, 8] | FAIL wind | 148.4 (nic/plug) | 80.1 | 151.3 | -70.31 | - | - |  |
| side_v_above_pre_insert:c7 | [0, 0, 0, -8] | FAIL wind | 148.1 (nic/plug) | 85.0 | 142.0 | -70.31 | - | - |  |

### lin_pre_insert

Choice: `lin_pre_insert:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| lin_pre_insert:c0 **chosen** | [0, 0, 0, 0] | ok | 86.3 (board/jawLeft) | 80.0 | 136.3 | -60.4 | - | True 3/0 | The gripper is holding the SFP plug, which is near the NIC's SFP port. The plug is aligned with the port, indicating rea |
| lin_pre_insert:c1 | [15, 0, 0, 0] | ok | 81.5 (nic/plug) | 82.0 | 136.3 | -60.99 | - | - |  |
| lin_pre_insert:c2 | [-15, 0, 0, 0] | ok | 80.2 (board/jawRight) | 81.0 | 136.4 | -59.84 | - | - |  |
| lin_pre_insert:c3 | [0, 15, 0, 0] | ok | 78.2 (nic/jawRight) | 80.0 | 136.5 | -59.73 | - | - |  |
| lin_pre_insert:c4 | [0, -15, 0, 0] | ok | 81.2 (board/jawRight) | 80.9 | 136.2 | -61.07 | - | - |  |
| lin_pre_insert:c5 | [0, 0, 15, 0] | ok | 83.9 (nic/plug) | 80.9 | 136.2 | -61.85 | - | - |  |
| lin_pre_insert:c6 | [0, 0, 0, 8] | FAIL wind | 87.3 (board/jawLeft) | 80.2 | 144.0 | -60.4 | - | - |  |
| lin_pre_insert:c7 | [0, 0, 0, -8] | FAIL wind | 85.2 (board/jawLeft) | 80.3 | 144.0 | -60.4 | - | - |  |

### lin_at_port2

Choice: `lin_at_port2:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| lin_at_port2:c0 **chosen** | [0, 0, 0, 0] | ok | 144.9 (sc_adapter/plug) | 84.9 |  | -45.58 | - | True 3/0 | The plug being held by the gripper is positioned directly in front of the NIC's upper SFP cage, indicating proper alignm |

### insert

Choice: `insert:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| insert:c0 **chosen** | [0, 0, 0, 0] | ok | 154.4 (sc_adapter/housing) | 145.0 |  | -67.68 | - | True 3/0 | The plug is positioned near the target port, indicating alignment. The small gap suggests precise placement, and the lac |

### lin_insert_final

Choice: `lin_insert_final:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| lin_insert_final:c0 **chosen** | [0, 0, 0, 0] | ok | 146.3 (sc_adapter/plug) | 137.0 |  | -64.72 | - | True 3/0 | The plug is positioned near the NIC's SFP port, aligning its long axis with the opening. There is minimal space between  |

### lin_insert_deep

Choice: `lin_insert_deep:c0` offset [0, 0, 0, 0] - cosmos good, margin fine (early stop); final chain check ok

| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |
|---|---|---|---|---|---|---|---|---|---|
| lin_insert_deep:c0 **chosen** | [0, 0, 0, 0] | ok | 136.0 (sc_adapter/plug) | 137.0 |  | -63.49 | - | True 3/0 | The plug is positioned near the NIC's SFP port, aligned with the opening, indicating readiness for insertion without sig |

## Chosen chain (joint-linear segments)

| from | to | clear mm (obj) | min abs J5 deg | max joint step deg | swept bad |
|---|---|---|---|---|---|
| pre_connector1 | approach1 | 19.7 (plug_sc_parked) | 14.01 | 67.1 | 0 |
| approach1 | pull_out | 17.5 (board) | 14.62 | 6.1 | 0 |
| pull_out | lift_up | 31.7 (nic) | 9.47 | 17.7 | 0 |
| lift_up | side_w0a_wrist_trade | 29.2 (nic) | 3.43 | 59.1 | 0 |
| side_w0a_wrist_trade | side_w0b_wrist_trade | 62.7 (nic) | 0.14 | 72.5 | 0 |
| side_w0b_wrist_trade | side_w0c_wrist_trade | 68.7 (nic) | 0.04 | 44.0 | 0 |
| side_w0c_wrist_trade | side_w1_retreat | 98.3 (board) | 3.62 | 19.3 | 0 |
| side_w1_retreat | side_w1a_reorient | 177.3 (nic) | 23.02 | 20.3 | 0 |
| side_w1a_reorient | side_w1b_reorient | 175.6 (nic) | 43.08 | 17.6 | 0 |
| side_w1b_reorient | side_w2_reorient | 173.6 (nic) | 60.41 | 14.1 | 0 |
| side_w2_reorient | side_v_above_pre_insert | 149.9 (nic) | 70.57 | 6.7 | 0 |
| side_v_above_pre_insert | lin_pre_insert | 80.0 (nic) | 61.3 | 9.9 | 0 |
| lin_pre_insert | lin_at_port2 | 84.9 (board) | 46.93 | 30.9 | 0 |
| lin_at_port2 | insert | 145.0 (sc_adapter) | 47.59 | 22.1 | 0 |
| insert | lin_insert_final | 147.3 (sc_adapter) | 64.99 | 3.0 | 0 |
| lin_insert_final | lin_insert_deep | 137.0 (sc_adapter) | 63.6 | 1.2 | 0 |

Tool wind grasp -> lin_pre_insert: taught 136.4 deg, chosen 136.3 deg (gate: <= max(120, taught) + 0.5).
## Analysis (written after the run)

### The world used
- Newest world: `code/sim/world/cell04_world.yaml` sha256 ede34f53... (commit 394968b): board (0.5229, 0.0074, -0.0418) m, yaw -89.43 deg
  (place_board_now.py 05:47, station NOW); holders re-placed from the live cam1 frame (+10 mm board x vs the model), SFP grip point =
  BB's freedrive datum; cam1 = team calibration 05:39; sim base in board = T_fix (rigid FK -> controller fit, 4.0 mm mean, 8.5 mm max).
- USD scene: `code/sim/brev/cell04_base.usda` = Michal's `cable_cell.usda` (team-repo-latest/cable-sim) + our arm placement. The Brev
  copy of the yaml and of sim_server.py is byte-identical to this worktree (sha256 checked before the run).
- Robot: UF850 chain of `code/sim/world/world.py`, TCP 0.174 m; joints by numeric IK through each keypoint's controller-vs-FK anchor.
- Collision objects (`code/vision/trajplan/geometry.py`): USD prim bounds of the board (212.5 x 250 x 12 mm), the NIC group (card
  holder base, card clamp, NIC card), the SC adapter, both holders and both parked plugs; holders and plugs at the yaml (real) positions.

### The fibre cable
- Modelled in the USD: `/World/Station/Cable`, 30 rigid links on spherical joints, two capsules per link (r 0.9 mm, ~21 mm long),
  about 0.63 m, from the SFP plug boot (link 0 at board (-0.044, -0.115, 0.081) m) down to the table beside the board (link 14 at
  y -0.355 m, z 0.002 m) and back to the SC plug (link 29). Masses 8 g/m; stiffness not measured (team README).
- NOT active in our Isaac sim: sim_server.py sets `/World/Station/Cable` inactive (the chain explodes under the kinematic plug carry,
  seen 2026-12-13 01:10). The renders therefore show no cable, and Cosmos cannot judge strain or wrapping from them.
- Proxy in the gates instead: parked = the USD rest polyline with each end moved by its holder shift, clearance >= 3 mm from the
  gripper; carried = a capsule chord from the plug boot to the SC plug boot, which must not cut the gripper housing / jaws beyond the
  first 60 mm (wrap) and must stay shorter than 0.9 x 0.63 m (strain). Every taught and chosen pose passes (chord 96-366 mm,
  5-31 mm from the gripper bodies).

### Cosmos as the decision maker: calibration result
- The negative control (lift_up pushed 34 mm towards the NIC, the plug 8 mm inside the NIC card, plainly visible in the cam1 render
  frames/00097_cam1.jpg) was answered good 3/0; the positive control too. A second, more direct probe after the run (cam1 crop of
  the gripper and the NIC, "OVERLAP or CLEAR", 3 votes) answered CLEAR 3/3 on the collision frame as well as on two clear frames.
- So nvidia/Cosmos-Reason1-7B does not see contact or near-contact in these renders: every one of its 19 verdicts (in both searches, 12:12 and 12:20) was good 3/0, its
  veto never fired, and the choice was in effect the numeric ranking (first candidate in score order). The numeric gates carry the
  safety; Cosmos adds no evidence here until a model or prompt passes the negative control.
- PhysX cross-check: sim_server's collision probes reported no first contact in the whole batch, including the negative control
  (the carried plug is kinematic and is not one of the probes), so that check is not evidence either.

### Decisions taken in this implementation (not in the brief)
- Only free-space keypoints are varied (side vias, lin_pre_insert). The hover pre_connector1 and lift_up are cam1 LOOK poses (before_round
  / after_put_back holder stills, the --capture-refs FULL / EMPTY references, the after_grasp_pull upright check: the arm must be out of
  cam1's holder view there), so they keep the taught pose; the first search (programs/pullplace-reference-world-1212-cosmos, superseded)
  had moved them by 15 mm on the strength of a Cosmos that cannot see contact. Contact poses (approach1/grasp1, pull_out, port
  poses) keep the taught pose: a lateral or yaw offset there changes the grasp or the insertion axis, and am.16 forbids a sideways or
  yaw change at the end of a put-back. They are still gate-checked, rendered and judged.
- Gates are relative where the taught program itself is closer than the absolute limit (the taught program must pass every gate):
  clearance 10 mm or taught - 1 mm, J5 2 deg or taught - 0.5 deg (the w0 wrist-trade vias cross J5 ~ 0 on purpose, am.7).
- Cable wind: the taught path already sweeps 136.4 deg of tool rotation from the grasp to lin_pre_insert (121 deg from lift_up), above
  the brief's 120 deg. The gate is therefore "no more than max(120, taught) + 0.5 deg"; every +-8 deg yaw candidate failed it.
- Rendering does not move the shared sim arm: a second headless sim_server on the same L40S (scratch tree ~/trajplan-c12, ports
  8093/5571), GPU 28.2 of 46 GB in use before the start.

### Gate holes (open)
- The approach1 -> pull_out -> lift_up segments exclude the SFP holder along their whole length (the plug starts inside it), so the
  plug leaving the clamp is not checked against the holder; the taught poses are used there unchanged.
- The arm links (upper arm, forearm, wrist) are not in the swept check; only the WSG 50 housing, the jaws and the carried plug.
- The cable proxy is geometric only; the real fibre route and stiffness are not measured and the sim has no active cable.

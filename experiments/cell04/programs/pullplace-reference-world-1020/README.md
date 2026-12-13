# pullplace-reference-world-1020

`programs/pullplace-reference-j6short` retargeted to a moved task board by `code/vision/retarget/retarget_program.py` (KIT-ADR-008, KIT-ADR-011 am. 2).

Shift: --to-world: source board [0.67331, 0.06831] -82.68 deg -> world board [0.5229, 0.00739] -89.43 deg; --anchor-groups (old world /tmp/claude-1000/s/228620815430/scratchpad/world_0b6e299p.yaml): holder group ['approach1', 'grasp1', 'lift_up', 'pre_connector1', 'pull_out'] by holder_sfp [-153.67, 8.72] mm, port group by port_a [-153.77, 18.72] mm; translation [-153.8, 18.7] mm, yaw -6.75 deg.
Poses anchored to the board moved, base-anchored poses kept. Play with `code/cell/tools/replay.py programs/pullplace-reference-world-1020 --dry-run` first; the fine alignment at the port stays with the cam2 servo (code/vision/servo).

```
start              base             kept
pre_connector1     board            tcp [605.9, 84.6, 475.7] -> [457.9, 21.5, 475.7] mm, dq max 27.76 deg, ik 0.000 mm 0.00 deg
approach1          sfp_grip_parked  tcp [548.2, 79.9, 4.7] -> [400.1, 23.7, 4.7] mm, dq max 23.83 deg, ik 0.005 mm 0.05 deg
grasp1             sfp_grip_parked  tcp [548.2, 79.9, 4.7] -> [400.1, 23.7, 4.7] mm, dq max 23.83 deg, ik 0.005 mm 0.05 deg
pull_out           sfp_grip_parked  tcp [526.0, 77.2, 29.6] -> [377.7, 23.6, 29.6] mm, dq max 23.55 deg, ik 0.006 mm 0.06 deg
lift_up            board            tcp [613.1, 93.1, 167.2] -> [466.2, 29.1, 167.2] mm, dq max 24.30 deg, ik 0.035 mm 0.19 deg
align_j6           board            tcp [732.8, 63.1, 230.1] -> [581.4, -4.8, 230.1] mm, dq max 25.96 deg, ik 0.047 mm 0.23 deg
lin_pre_insert     port_a           tcp [619.9, 37.2, 216.7] -> [466.2, -17.2, 216.7] mm, dq max 31.23 deg, ik 0.000 mm 0.00 deg
lin_at_port2       port_a           tcp [723.9, 115.3, 171.1] -> [578.7, 48.1, 171.1] mm, dq max 31.94 deg, ik 0.000 mm 0.00 deg
insert             port_a           tcp [721.8, 116.4, 186.4] -> [576.7, 49.5, 186.4] mm, dq max 32.67 deg, ik 0.000 mm 0.00 deg
lin_insert_final   port_a           tcp [721.6, 116.3, 175.1] -> [576.5, 49.4, 175.1] mm, dq max 32.34 deg, ik 0.000 mm 0.00 deg
lin_insert_deep    port_a           tcp [720.9, 114.3, 164.7] -> [575.6, 47.5, 164.7] mm, dq max 32.18 deg, ik 0.000 mm 0.00 deg
lin_retreat_up     port_a           tcp [719.6, 118.2, 179.8] -> [574.7, 51.5, 179.8] mm, dq max 32.37 deg, ik 0.000 mm 0.00 deg
lin_regrasp        port_a           tcp [719.6, 118.2, 179.8] -> [574.7, 51.5, 179.8] mm, dq max 32.37 deg, ik 0.000 mm 0.00 deg
lin_press_1        port_a           tcp [719.1, 121.2, 167.4] -> [574.6, 54.5, 167.4] mm, dq max 32.27 deg, ik 0.000 mm 0.00 deg
lin_press_2        port_a           tcp [719.1, 121.2, 167.4] -> [574.6, 54.5, 167.4] mm, dq max 32.27 deg, ik 0.000 mm 0.00 deg
lin_press_3        port_a           tcp [718.8, 120.2, 158.3] -> [574.1, 53.6, 158.3] mm, dq max 32.24 deg, ik 0.000 mm 0.00 deg
lin_release        port_a           tcp [718.8, 120.2, 158.3] -> [574.1, 53.6, 158.3] mm, dq max 32.24 deg, ik 0.000 mm 0.00 deg
lin_retreat_up2    port_a           tcp [719.6, 118.2, 179.8] -> [574.7, 51.5, 179.8] mm, dq max 32.37 deg, ik 0.000 mm 0.00 deg
lin_retreat        base             kept
home               base             kept
```

# sim: the cable insertion scene in USD

A USD scene of our cell for the cable insertion task: the UF850 (cell 04) with its WSG 50-110, on a table, in front of
the organisers' taskboard with its holders, the NIC card, the SC port, and the SC plug and SFP module in their
cable-end clamps. For Isaac Sim / Isaac Lab (plan P8 and later), built from CAD, no GUI steps.

```bash
cd code/sim
uv run cable_scene/fetch_cad.py        # once: the organisers' CAD (Google Drive) -> local-only/cad/cable-insertion/
uv run cable_scene/build_scene.py      # -> local-only/sim/cable-insertion/scene.usda + parts/*.usdc (~3 MB)
uv run cable_scene/render_preview.py   # -> local-only/sim/cable-insertion/preview.png (matplotlib, no Isaac Sim)
```

The CAD and the scene stay in `local-only/` (git-ignored): the repo is public and the CAD is the organisers'.
Anyone can rebuild both with the three commands above.

## What is in it

| Prim | What | Source |
|---|---|---|
| `/World/UF850` | articulation: base, link1..link6 (UFactory's visual + collision STLs), J1..J6 revolute with the URDF's limits and position drives; starts in a home pose solved by IK (tool down, TCP at 0.40, 0, 0.30) | `cell_description/urdf/uf850.urdf.xacro` |
| `/World/UF850/wsg_*` | WSG 50-110 as datasheet-size boxes, two prismatic fingers (0-55 mm each, 80 N), TCP 0.172 m from the flange | `cells/UFactory_850_3/tool.yaml`; no gripper CAD in the repo |
| `/World/Taskboard` | the 2-rail board, card holder + NIC card, SC port + its two clamps, cable-end holders A (SC) and B (SFP): static, exact triangle colliders | organisers' CAD |
| `/World/Objects` | SC plug and SFP module: rigid bodies, convex decomposition, start **kinematic** (the cable that holds them up is not modelled) | organisers' CAD |
| `/World/Cameras` | `context_cam` (cam1, top view) and `wrist_cam` on the gripper | both poses ESTIMATE |

All poses are in [`cable_scene/layout.yaml`](cable_scene/layout.yaml). How the parts sit on the board was worked out from the CAD
(ray casts and sections: rails at y = 5 and 50 mm match the cable-end bases' ears; the card base's key fits the dovetail;
the SC port's ears rest on the T-slots either side of the port window). Everything marked ESTIMATE there needs a
measurement at the cell: the robot base and the board on the table, the cameras, how each holder is turned, and how the
connectors sit in their clamps.

## Not checked yet

- Not opened in Isaac Sim (this laptop has none). The physics uses plain UsdPhysics plus PhysX's joint state
  (`PhysicsJointStateAPI`), so the arm should start in its home pose. First run: open `scene.usda`, press Play,
  and the arm should hold still.
- Drive gains and link masses are first guesses (the URDF has no inertias).
- For insertion RL, the plug and port colliders probably need PhysX SDF collision instead of convex decomposition.
- The cable (a deformable body between the two plugs) is not modelled.

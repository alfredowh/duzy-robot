# refs_seated_sim: SimCell references for the adaptive loop (KIT-ADR-015 am.1)

Rendered by the Isaac Sim SimCell (after the 01:54 UTC restart: anchored tcp, cam2 960x720 with the full field of view, softer lights; first version 02:25 on sim e0b7efa) on 2026-12-13 ~03:05, program
pullplace-reference-j6short, after `GET /api/reset_plug` (SFP standing in its holder), gripper open (0.1 m), arm at rest.

| File | Pose | Use |
|---|---|---|
| `cam2_approach1_taught.jpg` | approach1 (taught joints), plug between the open fingers | `--goal` of rounds.py / cycle_adaptive.sh in sim |
| `cam1_approach1_taught.jpg` | approach1 | evidence: cam1 with the arm down |
| `cam1_hover.jpg` | pre_connector1 | evidence: cam1 with the arm out of the board region |

The same cam2 frame is the c02_run S2 goal in sim: `autorun/refs/sim/goals/pullplace-reference/approach1_cam2.jpg` (servo/goals.py
takes rendered goals under VISION_BACKEND=sim). The workspace reference is `autorun/refs/cam1_clear_sim.jpg`
(`workspace_clear.py --write-ref`, arm at start): CLEAR at home (1.2), hover (2.1) and, with the sim ROI of
`autorun/refs/sim/roi_sim.json`, at approach1 (3.8); the real ROI reads 24.8 there because the sim arm casts a hard shadow over the
left board half. The cam1 ROIs and FULL / EMPTY references of the sim are in `autorun/refs/sim/` (backend.cam1_params).

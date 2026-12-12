---
state: open
title: Cable insertion modular work packages and tracks
started: 2026-12-12
last_report: 2026-12-12
---

# Status

- [ ] **T0** Team picks a track and names an owner per work package (meeting)
- [ ] **T1** Interfaces frozen: slot signatures, AttemptLog schema, track.yaml format (Sat 14:00)
- [ ] **P0** Cell platform and safety: Stub and real mode both run a taught move; recording on; log schema frozen by 14:00 (`subtasks/00-p0-cell-platform-and-safety.md`)
- [ ] **P1** Hardware and fixtures: Tips and cradle printed and mounted by 16:00 (`subtasks/01-p1-hardware-and-fixtures.md`)
- [ ] **P2** Scripted grasp and insert: Latched insertion at the fixed plug pose, 5 tries (`subtasks/02-p2-scripted-grasp-and-insert.md`)
- [ ] **P3** Contact sensing and verify: Estimated wrench sees contact; pull test and depth check in verify() (`subtasks/03-p3-contact-sensing-and-verify.md`)
- [ ] **P4** Perception: Grasp offset in mm from the wrist image, repeatable over 20 grasps (`subtasks/04-p4-perception.md`)
- [ ] **P5** Data pipeline: Given dataset converted and loading in the GR00T dataloader by 18:00 (`subtasks/05-p5-data-pipeline.md`)
- [ ] **P6** VLA: GR00T setup, training, inference: Tiny run end to end; inference server answers; training of the real run started by 20:00 (`subtasks/06-p6-vla-gr00t-setup-training-inference.md`)
- [ ] **P7** Augmentation (Cosmos Transfer): 10 clips augmented and checked by eye (`subtasks/07-p7-augmentation-cosmos-transfer.md`)
- [ ] **P8** Automatic scene building (video to USD): build_scene.py runs end to end on one video; robot sits at the right place in the scene (`subtasks/08-p8-automatic-scene-building-video-to-usd.md`)
- [ ] **P9** RL in Isaac Lab: Env runs with a plain table if P8 is late; scripted spiral as the sim baseline (`subtasks/09-p9-rl-in-isaac-lab.md`)
- [ ] **P10** Failure reasoning: why it doesn't work: Runs offline on 10 logged failures; agreement with a human label (`subtasks/10-p10-failure-reasoning-why-it-doesn-t-work.md`)
- [ ] **P11** Orchestrator and UI: End to end on stubs; switching a module is a one-line track.yaml change (`subtasks/11-p11-orchestrator-and-ui.md`)
- [ ] **P13** Demonstrations: joystick teleop (+ human videos): 20 joystick episodes recorded and labelled (Start = success, Select = failure) by 18:00 (`subtasks/12-p13-demonstrations-joystick-teleop-human-vid.md`)
- [ ] **P14** Agentic repair in sim (ANTS-style fallback): Primitive API frozen (the same calls P2 uses); one recorded failure reproduced in sim (`subtasks/13-p14-agentic-repair-in-sim-ants-style-fallbac.md`)
- [~] **P15** Demo UI (working console against the sim gateway: code/ui, STOP 23-37 ms in sim, real target locked behind --allow-real; not yet run on the real cell): twin view and live status panel (extends P11): start/stop, headless Isaac Sim frames, status panel; for the 2026-12-13 17:00 pitch. REMINDER: alfredo handles this 2026-12-13 morning (`subtasks/15-p15-demo-ui-twin-view-and-status-panel.md`)
- [ ] **P16** v3 real2sim twin and disagreement monitor (KIT-ADR-006, PROPOSED): scene opens, null run, SimCell, prim-update benchmark, L0 monitor (`subtasks/16-p16-v3-real2sim-twin-and-disagreement-monitor.md`)
- [~] **P17** On-demand cloud GPU for the twin: `twin-gpu up/down` (Brev duzy-gpu), idle auto-stop, laptop relays cell traffic; used only if the laptop is too slow (`subtasks/17-p17-on-demand-cloud-gpu-for-the-twin.md`)
- [ ] **P12** Eval, demo and pitch (PM): Organiser questions answered; first good run recorded as backup video (`subtasks/14-p12-eval-demo-and-pitch-pm.md`)
- [ ] **D2** Day-2 plan and fallbacks (plan.md, last section): status round 08:30, checks 09:30 / 11:00 / 13:00, freeze 15:00
- [x] **P16.a** SimCell (code/twin/sim_cell.py: FakeCell as the UF850, URDF kinematics, 100 Hz / 2 deg servo, lag model, UDP mirror) + one player for sim and real (trajectory.py) + rehearse_replay.py: sim rehearsal runs (2026-12-12 20:00)
- [x] **P16.b** Null run on cell 04: static 60 s (run 2026-12-12-01-null-static: noise 7e-6 rad, state age p99 16.7 ms, but a cell_api call 75 ms typ., up to 1 s) and the first rehearse -> replay on the real arm (run 2026-12-12-02-null-replay-wiggle: completed, arm ~0.1 s behind the stream, error <= 0.007 rad)
- [x] **P16.c** Isaac Sim twin viewer on the team's scene (code/twin/isaac_twin.py): UDP in, MJPEG out, ghost; SC pick rehearsed in the twin (rehearse_pick_twin.py, frames local-only/twin/pick/frames/)
- [x] **P16.d** L0 watchdog for the Jetson + local sim gateway: local test stop 6-12 ms after the breach; on the Jetson (still test, 2026-12-12 22:45) 20 Hz, state() p50 1.3 ms, gateway CPU unchanged, no false stop
- [ ] **P16.e** Twin on Michał's scene (feature/cable-insertion-sim 6b33ea2) with BB's camera poses (configs/calibration/, decision 2026-12-12 22:30); refresh local-only/sim/team-setup after the pick-plan and UI agents finish

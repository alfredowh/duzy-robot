# Requirements - C03 kitting (from the kick-off slides and the C03 photo; source: ../../_analysis/2026-12-11-hackathon-challenges/ (BB's workspace, not in this repo))

| ID | Requirement | Acceptance | Source | Topic |
|---|---|---|---|---|
| KIT-REQ-001 | The demo runs fully autonomously for 10 minutes, unlimited tries | a 10-min run without a hand on the cell | kick-off slides | 05 |
| KIT-REQ-002 | Good blocks end in the kit, defective blocks in the reject bin | per-block verdict and place logged | C03 photo / brief | 01, 03 |
| KIT-REQ-003 | Every attempt is recorded (robot, gripper, cameras) | episode id per attempt | cell_api record_* | 04 |
| KIT-REQ-004 | No grasp of zero or two blocks goes unnoticed | width / grip_detected check after each grasp | design | 01 |
| KIT-REQ-005 | An NVIDIA tool is part of the pipeline (TensorRT on the Jetson, Isaac Sim, Cosmos or GR00T) | named in the pitch with evidence | judging: Pipeline | 03, 04 |
| KIT-REQ-006 | A UI shows start/stop, counters and the verdict | screenshot | judging: UI | 05 |
| KIT-REQ-007 | Safety: someone at the E-stop for every new motion; STOP never gated | rule in CLAUDE.md | cell_api docs | all |

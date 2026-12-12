# NVIDIA physical-AI stack, as of Dec 2026, for C03 kitting

Research done 2026-12-12 by web search. Verify versions on site; some numbers are estimates (marked ~).

## 2026 changes that matter
- **Cosmos 3** (Jun 1 2026) merges Predict + Transfer + Reason into one family (Super 64B / Nano 16B / Edge 4B). Old repos in maintenance.
- **GR00T N1.7** = current downloadable GR00T (3B VLA on Cosmos-Reason2-2B). GR00T 2 announced at CoRL (Nov 9), no weights found as of Dec 12.
- **Isaac Lab Mimic → AutoData**.
- Public GR00T N1.7 fine-tune for **UF850** exists: huggingface.co/dodoleonarnci/uf850-groot-pickplace (101 Quest teleop eps, base + wrist cam 640x480, 7-D action = 6 joints + gripper, 20k steps, frozen VL backbone). Unverified, but a great `modality.json` template.

## Tools, what they do for us
| Step | Tool | Role in C03 | Compute / time | Verdict |
|---|---|---|---|---|
| Collect | cell-api `jog_*` + `record_*` | teleop demos, MCAP | cell | **core** |
| Collect | Isaac Capture (ex Isaac Teleop) | XR teleop → LeRobot | Quest/AVP | optional |
| Prepare | **Flora** (NVlabs, Oct 2026, Apache-2.0) | TempSeg sub-task splits, Captioner instructions, Rewarder 1–5 score → drop bad demos | 1x H100 80 GB, ~130 GB weights, ~23 min per example batch, ~3 h setup | **core (cheap pipeline points)** |
| Prepare | Cosmos Curator / Cosmos Data Factory | large-scale curation | overkill for ~100 eps | mention only |
| Augment | **Cosmos 3 Generator (Transfer role)** or Transfer2.5-2B | re-render demo videos: lighting, table texture, distractors. Appearance only, keep actions valid | ~minutes/clip on H100, ~2–4 GPU-h for 50 clips | **core** |
| Augment | AnomalyGen (cdf-anomalygen) | inpaint synthetic defects from a few examples → defect detector data | small | strong for stretch |
| Simulate | Isaac Sim 6.2 / Isaac Lab 3.0 (Newton or PhysX) | digital twin, sim demos. **No UF850 asset** (xArm6/7 only) → import URDF, WSG as prismatic 2-finger | L40S/RTX Pro (needs RT cores), 6–10 h | ambitious |
| Simulate | AutoData | ~10 sim demos → hundreds of trajectories (MimicGen) | Linux, needs sim scene early | ambitious |
| Simulate | NuRec / 3DGS | phone scan of our cell → USD background | ~2–3 h + 1 GPU-h | nice visual |
| Simulate | Replicator | domain-randomised labelled images of good/defect parts | | stretch |
| Train | **GR00T N1.7** fine-tune, `NEW_EMBODIMENT` + `modality.json`, LeRobot v2 | language-conditioned pick/present/place skills | 1x H100 ≥40 GB, ~1–3 h for 10–20k steps; inference ≥16 GB (4090 / Orin / Thor ~28 Hz TRT) | **core** |
| Train | Cosmos Policy / Cosmos3-Edge policy | video-latent action model | 8x H100 x 48 h → too big | slides only |
| Refine | Isaac Lab 3.0 RL post-training for GR00T | | experimental | skip unless sim is done |
| Reason | **Cosmos Reason 2 (8B)** free API on build.nvidia.com | parse kit instruction, explain defects, planner | ~1 h via API | **core**, not the pass/fail gate |
| Perceive | TAO 6 (C-RADIOv2 / NV-DINOv2), FoundationPose, Fast-FoundationStereo, cuRobo v2 | defect classifier, 6D pose, stereo depth, motion planning for scripted fallback | | pick per need |
| Monitor | VSS 3.3 | inspection log / QA report summarisation | | optional UI flair |

## Budget (€1000 ≈ $1150)
Brev: H100 ~$2/h, A100-40GB ~$1.10/h, L4 ~$0.17/h. L40S ~$1.2–1.8/h elsewhere. Cosmos Reason API free.
Plan: H100 for GR00T + Flora (~40 h ≈ $100), L40S for Isaac Sim (~30 h ≈ $50), H100 for Cosmos augmentation (~10 h ≈ $25). **Keep >€700 reserve**; money is not the constraint, time is.

## Key links
- GR00T: github.com/NVIDIA/Isaac-GR00T
- Flora: github.com/NVlabs/Flora, research.nvidia.com/labs/gear/flora/
- Cosmos: github.com/nvidia/cosmos, nvidia-cosmos.github.io/cosmos-cookbook
- Cosmos Reason 2 API: build.nvidia.com/nvidia/cosmos-reason2-8b
- AutoData: isaac-sim.github.io/AutoData
- AnomalyGen: github.com/NVIDIA/cdf-anomalygen
- NuRec phone → Isaac Sim: developer.nvidia.com/blog/reconstruct-a-scene-in-nvidia-isaac-sim-using-only-a-smartphone/
- cuRobo: github.com/NVlabs/curobo

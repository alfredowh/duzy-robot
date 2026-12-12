# NVIDIA toolchain for Challenge 3 (switchgear kitting): what is achievable in about 30 h

Written 2026-12-12. Raw captures in `pages/`, ledger in `sources.md`. Items marked UNVERIFIED are inference or not in a page we could read; ESTIMATE = not measured.
Cell facts used: UFactory 850 (6 joints) + Weiss WSG 50-110, one camera `cam1` (Basler, dataset 15 fps, recorded cut to the dataset size, 640x480 unless the organisers say otherwise), Jetson Orin Nano, episodes in `gs://hackathon-nvidia/<cell>/<episode>/` as ROS 2 MCAP + `episode.json` (guide.md "Getting your episodes", recording.md). A policy runs on laptop or "a GPU machine it talks to" and sends joint targets to the cell servo (`examples/policy_loop.py`, guide.md "Running a policy").

## 0. Findings that change the plan
1. GR00T N1.7 (3B) needs 16 GB+ VRAM for inference (README: "Jetson AGX Thor/Orin", not Orin Nano) and 40 GB+ for fine-tuning. The Orin Nano (8 GB shared) is NOT a realistic policy host in 30 h. Run the policy server on a Brev GPU, tunnel it to a team laptop (`brev port-forward`), and let the laptop drive the cell with `policy_loop.py` (Brev instances cannot reach the cell LAN, laptops can: see ../2026-12-12-nvidia-brev-access/index.md). Reports that a 3B VLA fits 8 GB via Torch-TensorRT + ExecuTorch (AlphaSignal, Nvidia forum) are single-source and UNVERIFIED; do not plan on it.
2. GR00T N1.7's vision-language backbone IS Cosmos-Reason2-2B (README), so "Cosmos Reason" is in the policy for free: say so in the demo.
3. Flora (NVIDIA GEAR, released 2026-10) is three models: TempSeg (action intervals), Captioner (instruction per action), Rewarder (success/failure + rationale + rubric). Inference code `NVlabs/Flora` (also `NVIDIA/Flora`), weights `nvidia/Flora-TempSeg|Captioner|Rewarder`; validated on H100 80 GB, Python 3.12. This is the cheapest legitimate "prepare data" step: filter failed demos and write per-clip instructions into the GR00T dataset.
4. The cell's own converter `cell-datasets` ("converts episodes into LeRobot-format datasets") is referenced in recording.md but https://cell-api.readthedocs.io/en/latest/datasets/ returned 404 (captured in `pages/`). Plan to write our own converter from `examples/read_episode.py` (it already gives per-step joints, tool pose, gripper, frame, action = next state). Ask the organisers for `cell-datasets` at the desk.
5. Cosmos Transfer 2.5 needs 65.4 GB VRAM (docs/inference.md): an 80 GB H100/A100 only, not L40S. 93 frames at 720p take ~264 s on H100 PCIe; the distilled Edge model (4 steps, strictly 93 frames) is ~7.7x faster (~65-80 s). Augmenting 60 episodes is a budget decision, not a given.

## 1. Recommended minimal pipeline (ranked)

Pipeline blueprint in the brief: teleop -> Flora/Curator -> Transfer -> Isaac Sim -> GR00T/Cosmos Policy -> RL -> deploy. Score = NVIDIA tools whose output reaches the final policy, so the chain must be real data flow, not demos on slides.

### MUST (the spine; about 18-20 h of the 30)
| # | Step | NVIDIA tool in the data path | Output reaching the policy |
|---|---|---|---|
| M1 | Teleop demos on the cell (freedrive/controller), 60-100 episodes, language task per episode; mark outcome success/failure | cell teleop | raw MCAP in GCS |
| M2 | Own converter MCAP -> GR00T-flavoured LeRobot v2 (`meta/modality.json`, parquet, mp4 for cam1) | LeRobot format | training dataset |
| M3 | Flora-Rewarder (terminal reward) drops failed/odd demos; Flora-TempSeg + Captioner write per-pick instructions ("pick blue block, place in kit bin" / "pick defective block, place in reject bin") | **Flora** | clean, annotated dataset |
| M4 | Post-train **GR00T N1.7-3B** (`NEW_EMBODIMENT`, joint-space, cam1 only) on one H100/A100/L40 instance | **GR00T (+ Cosmos-Reason2 backbone)** | the policy |
| M5 | Serve policy on Brev (`gr00t` policy server), laptop runs `policy_loop.py` against the cell; operator UI (start/stop/instruction) | GR00T inference | demo |

### SHOULD (add only if M1-M5 produce a moving policy by about hour 16)
| # | Step | Why |
|---|---|---|
| S1 | **Cosmos Transfer 2.5** (distilled Edge, edge control) on cam1 videos: change lighting/table/background, keep the same actions; 2-3 variants of 20-30 episodes, merged into the training set | second NVIDIA tool in the data path; helps the lighting/background change at the venue |
| S2 | **Cosmos Curator** run on the episode videos for splitting/filtering/dedup and as the pipeline's documented curation stage | adds a named tool; its docs point to Curator Next recipes, API still evolving: timebox 2 h |
| S3 | Open-loop evaluation (`gr00t/eval/open_loop_eval.py`) per checkpoint + closed-loop on the cell | needed anyway to choose a checkpoint |

### STRETCH (only with a spare person; do not block the spine)
| # | Step | Note |
|---|---|---|
| X1 | **Isaac Sim** twin with the supplied block CAD and Replicator to render labelled block images (colour, defect classes) for a small defect classifier or for GR00T pre-filtering | UF850/WSG50 not in the Isaac Sim asset catalog (xArm7 and xarm_gripper are); needs URDF import + gripper joint fixing; Isaac Sim needs an RTX GPU (L40S), not A100/H100 |
| X2 | **Cosmos Policy** (Cosmos-Predict2-2B fine-tuned) as a second policy to compare with GR00T | only LIBERO and ALOHA checkpoints exist; custom-robot recipe not confirmed in a readable page; a second training run competes for credits |
| X3 | Cosmos-Reason2 as zero-shot defect judge on crops | quick demo; 2B needs a 24 GB GPU per the offline notes |
| X4 | Isaac Lab RL refine | skip: no twin, no reward, no time |

## 2. Per-tool table

Realistic = within 30 h for a 5-person team. Roles are generic (rename to real people): **Ops** = two teleop operators, **ML** = ML lead (GR00T), **Infra** = Brev/GPU, **Sim** = simulation person, **Int** = integration/UI.

| Tool | What it does | Input / output | Setup effort on Brev | 30 h? | Who | Sources |
|---|---|---|---|---|---|---|
| Flora (TempSeg, Captioner, Rewarder) | Segments video into actions, writes an instruction per action, scores episode success with a rationale (project page: 57.1% annotation quality at about USD 0.72 per video hour, NVIDIA's own number) | in: mp4 (robot profiles `yam` = parallel gripper, 1 or 3 cams); out: JSON with timestamps, captions; rewarder JSON `outcome`, `rationale`; weights from HF `nvidia/Flora-*` | two venvs (annotation: torch 2.11 cu128; rewarder separate), Python 3.12, validated on H100 80 GB; about 1-2 h | YES | ML | pages/raw.githubusercontent.com-NVlabs-Flora-main-README.md.md; research.nvidia.com-labs-gear-flora.md |
| Cosmos Curator | Pipelines for video splitting, annotation, filtering, dedup, dataset generation (Ray, Docker/Pixi, K8s charts) | in: video folders; out: curated clips + metadata | heavy repo (submodule, Pixi/Docker); docs `docs/client/end-user-guide.md`; UNVERIFIED how long on one box | MAYBE (timebox 2 h, fall back to a script that does the same split/filter and cite it as Curator-style) | Infra | pages/github.com-nvidia-cosmos-cosmos-curate.md; raw...cosmos-curate-main-README.md.md |
| Cosmos Transfer 2.5 | Multi-controlnet video-to-video (edge, depth, seg, blur) to restyle a scene while keeping geometry | in: mp4 + prompt + control spec JSON; out: mp4 (93-frame chunks, 720p 16 fps); distilled Edge = 4 steps | Docker or `uv sync --extra=cu128`, HF token + licence, CUDA 12.8, Ampere+; 65.4 GB VRAM -> H100/A100 80 GB; 1-2 h setup | MAYBE (S1) | Infra then ML | pages/raw...cosmos-transfer2.5-main-docs-setup.md.md; ...docs-i-a49456a1.md |
| Cosmos Policy | Cosmos-Predict2-2B post-trained in one stage into a policy that outputs action chunks, future images and values; planning optional | in: robot demos (LIBERO/ALOHA/RoboCasa style); out: actions/future frames/values; LIBERO inference about 6.8 GB VRAM | checkpoints exist for LIBERO and ALOHA only; custom-robot recipe UNVERIFIED (repo URL we tried returned 404, project page and paper arXiv 2601.16163 captured) | NO as primary; STRETCH comparison | ML if spare | pages/research.nvidia.com-labs-cosmos-lab-cosmos-policy.md; search-search-cosmos-policy-iclr-2026.md |
| Cosmos Reason (2B) | VLM for physical reasoning; it is the GR00T N1.7 backbone; usable as zero-shot judge | in: image/video + text; out: text; needs HF licence (gated) | transformers>=4.57; 2B needs about 24 GB GPU (offline notes, ESTIMATE) | YES as backbone (free); judge = MAYBE | ML | pages/raw...Isaac-GR00T-main-README.md.md; 2026-12-10 offline notes |
| GR00T N1.7 (3B) (N1.6 on branch `n1d6`, non-commercial; N1.7 Apache-2.0 code + NVIDIA Open Model License weights) | VLA: vision + language + state -> 16-step action chunk (diffusion head) | in: **GR00T-flavoured LeRobot v2** (parquet + mp4 + `meta/modality.json`, stats), a modality config registered under `NEW_EMBODIMENT`; out: checkpoint, policy server (ZMQ, port 5555 in eval docs) | `install_deps.sh` / uv, CUDA 12.8, Python 3.12; fine-tune 40 GB+ (H100/L40; A6000 works slower); README timing: H100 batch-1 step 115 ms, L40 190 ms; example: 2000 steps global batch 32 on 5 demos (1x H100); our run: 5k-10k steps ESTIMATE 1-4 h | YES | ML | pages/raw...Isaac-GR00T-main-README.md.md; ...getting_started-fine-74c234f6.md; ...data-40f86e0e.md; ...hard-918b1744.md |
| Isaac Sim + Isaac Lab | Photoreal sim, Replicator synthetic data, RL | in: URDF/USD, CAD (STEP -> USD via CAD converter); out: rendered images with labels, sim rollouts | Brev launchable (browser VS Code + streamed Isaac Sim, L40S/RTX class; A100/H100 cannot render); URDF import via the ROS 2 URDF node (not on WSL2); UF850 and WSG50 not in the asset catalog; WSG50 mimic joints and xArm gripper jitter reported on forums | NO for a full twin; MAYBE for a block-only Replicator scene (X1) | Sim | pages/search-search-xarm850-urdf-isaac-sim-wsg50.md; docs.isaacsim...urdf_import_export; ../2026-12-12-nvidia-brev-access/index.md section 4 |
| TensorRT / Jetson Orin Nano deploy | Run policy at the cell | GR00T 3B inference spec says 16 GB+; N1.7 has ONNX/TensorRT export; reported 28 Hz on Jetson AGX Thor | Orin Nano 8 GB shares RAM with the OS; TRT engine build needs the full model in memory (forum/AlphaSignal) | NO for GR00T 3B; MAYBE only for a small perception model (YOLO/classifier) | nobody | pages/search-search-jetson-orin-nano-8gb-gr00t-tensorrt.md; ...GR00T-main-scripts-deployment-README.md.md |
| LeRobot conversion | Dataset format used by GR00T (v2 flavour) and LeRobot | in: MCAP (`/robot/state`, `/gripper/state`, `/cameras/cam1/image`, `/robot/servo_applied`, `/gripper/command`); out: parquet + mp4 + `modality.json` | none (CPU); about 3-4 h to write and validate; `cell-datasets` not reachable | YES (M2, critical path) | ML + Int | pages/cell-api.readthedocs.io-en-latest-datasets.md (404); code/cell/examples/read_episode.py; guide.md |

## 3. Step-by-step for the MUST items

Order of operations (do M1 and the Brev account fix in parallel from hour 0; the Brev credit issue is tracked in ../2026-12-12-nvidia-brev-access/index.md).

**M1 Record demos (Ops, hours 0-6, in parallel with setup).** `cell.record_start("pick a blue block from the source bin and place it in the kit bin")` ... `cell.record_stop(outcome="success", score=1.0)`; failures: `outcome="failure"`; discard: `keep=False`. Use one wording per behaviour (kit-blue, kit-black, kit-beige, reject-defect) with 15-25 episodes each, vary block positions and orientations, keep the camera and lighting fixed in the first half, change them in the second. Target 60-100 episodes; keep the last 8 aside as validation.

**Download (Int).**
```
export CLOUDSDK_CONFIG=~/.gcloud-team
gcloud auth activate-service-account --key-file ~/team_key.json
gcloud storage rsync -r gs://hackathon-nvidia/<cell> episodes/<cell>      # skip folders without uploaded.json
```
Then upload to the instance: `brev copy -r episodes <inst>:/home/ubuntu/workspace/`.

**M2 Convert (ML).** Build on `read_episode.py`: match by `header.stamp`, skip the first 1-2 s, one row per cam1 frame at 15 fps. Dataset layout (GR00T-flavoured LeRobot v2): `meta/info.json`, `meta/episodes.jsonl`, `meta/tasks.jsonl`, `meta/modality.json`, `meta/stats.json`, `data/chunk-000/episode_XXXXXX.parquet`, `videos/chunk-000/observation.images.cam1/episode_XXXXXX.mp4` (H.264, not AV1). State = 6 joints + gripper width; action = next-step joints (`/robot/servo_applied`, or next state for hand demos) + gripper command, joint space (`ActionType.NON_EEF`, joints RELATIVE, gripper ABSOLUTE as in the SO100 example). Read `getting_started/data_preparation.md` and `data_config.md` for the exact `modality.json` and `annotation.human.task_description` key; check with the repo's demo loader before training. Modality config skeleton: video `["cam1"]`, state `["arm","gripper"]`, action horizon 16, language key as above, `register_modality_config(cfg, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)`.

**M3 Flora (ML, on the Brev GPU).**
```
git clone https://github.com/NVIDIA/Flora.git && cd Flora
python3.12 -m venv .venv-rewarder && source .venv-rewarder/bin/activate
pip install -r rewarder/batch_utils/requirements.txt
python -m rewarder.batch_utils.terminal_reward --model nvidia/Flora-Rewarder ...   # flags: see rewarder/batch_utils/README.md
python3.12 -m venv .venv-annotation && source .venv-annotation/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r captioner/batch_utils/requirements.txt
python captioner/infer.py --video ep.mp4 --profile yam --output ep.json     # parallel-gripper profile; one camera is accepted
```
Use Rewarder verdicts to drop episodes that disagree with our own success label; use Captioner/TempSeg timestamps to cut the multi-pick episodes into single-pick clips and fill `tasks.jsonl`. Keep the JSON outputs: they are the evidence for the pipeline score. Check README flags before running (the exact Rewarder arguments were not copied here).

**M4 Post-train GR00T (ML).**
```
git clone https://github.com/NVIDIA/Isaac-GR00T && cd Isaac-GR00T
bash scripts/deployment/<platform>/install_deps.sh        # dGPU x86: uv env, CUDA 12.8, Python 3.12 (see README Installation)
hf auth login                                              # Cosmos-Reason2-2B is gated: accept the licence first
export NUM_GPUS=1
CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
  --base-model-path nvidia/GR00T-N1.7-3B --dataset-path /home/ubuntu/workspace/kitting_ds \
  --embodiment-tag NEW_EMBODIMENT --modality-config-path kitting_config.py \
  --num-gpus $NUM_GPUS --output-dir /home/ubuntu/workspace/out --save-steps 1000 --max-steps 6000 \
  --global-batch-size 32 --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 --dataloader-num-workers 4
uv run python gr00t/eval/open_loop_eval.py --dataset-path ... --embodiment-tag NEW_EMBODIMENT --model-path out/checkpoint-6000 --traj-ids 0 1 2 --steps 400
```
First run a 200-step smoke test on `demo_data/cube_to_bowl_5` to separate setup errors from data errors (the guide's own advice); then the real run in tmux with `tee`, push checkpoints to HF/Git (instances can be deleted when credits end). `brev create` defaults to 20 GB VRAM: set `--min-vram 40 --min-disk 200` (Brev notes).

**M5 Serve and drive (Int + ML).** On Brev start the server from the GR00T policy docs (`getting_started/policy.md`; the eval docs use host 127.0.0.1, port 5555), then on the laptop: `brev port-forward <inst> --port 5555:5555` and a small adapter inside `policy_loop.py`'s `policy(observation)` that sends cam1 (resized to the dataset size, BGR->RGB as in training), joints, gripper and the instruction to the server and returns joint targets; `policy_loop.py` already enforces a latency check and a 10 deg delta limit, raise it only after an observed run. Measure round-trip time first (venue Wi-Fi + tunnel); if the chunk (16 steps at 15 fps = about 1 s) arrives late, execute fewer steps per query. Someone at the emergency stop.

**S1 Transfer (Infra, only after M4 smoke test passes).**
```
git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5 && cd cosmos-transfer2.5 && git lfs pull
uv sync --extra=cu128 && source .venv/bin/activate && hf auth login
python examples/inference.py -i <spec.json> -o outputs/edge --model=edge/distilled
```
Spec: `video_path` (93-frame cam1 clip), `prompt` (e.g. "same robot cell, warm evening lighting, grey table"), `guidance: 3`, `num_steps: 4`, `edge.control_weight: 1.0`. Keep actions and states unchanged, replace only the video frames; clips must be exactly 93 frames. Run on an 80 GB card.

## 4. Risks
1. **Brev credits unresolved** (code "already used"): nothing in M3-M5 runs without a GPU. Mitigation: ../2026-12-12-nvidia-brev-access/index.md action list; ask the NVIDIA desk now. Fallback with no GPU: none for GR00T; LeRobot ACT/SmolVLA on a laptop CPU would not carry the pipeline score.
2. **One camera at 640x480** (cell downsizes from 1920x1200): small defects (cracked side, missing screw, snapped rail foot) may be invisible. Colour sorting is feasible; defect rejection may need a separate close-up pass or a classifier. Do not promise defect detection by the VLA alone.
3. **Demo count and quality**: GR00T's own smoke test uses 5 demos; 60-100 is a guess (ESTIMATE). A policy that picks from a jumbled bin needs coverage of positions; prefer many short single-pick episodes.
4. **Converter risk** (critical path): `cell-datasets` not reachable; stamp alignment, first-seconds gaps, joint order, `modality.json` keys. Validate by loading with GR00T's dataset class and running the 5-demo smoke test pipeline on our data before full training.
5. **Latency/closed loop**: Brev -> laptop -> cell over event Wi-Fi; action chunking mitigates; no Jetson fallback for 3B.
6. **Transfer cost**: 65 GB VRAM and minutes per 6 s clip: 60 episodes x 30 s is roughly 5 h of H100 on the distilled model per variant (ESTIMATE); cap at 20-30 clips.
7. **Isaac Sim** UF850/WSG50 assets missing and gripper joint issues; a twin is a full-time job for one person for most of the window. Keep as stretch.
8. **Licences/gated models**: Cosmos-Reason2-2B and Cosmos checkpoints need HF login and licence acceptance; do it before the instance is billed.
9. **Source gaps**: Cosmos Policy custom-robot recipe, Curator end-user guide, GR00T `data_preparation.md` details and Flora Rewarder flags were not fully read; a person must read them while setting up. GR00T N1.6 vs N1.7: use N1.7 (commercial licence, current docs); N1.6 is on branch `n1d6`.

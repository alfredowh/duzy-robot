# vla - GR00T N1.7 fine-tune package for cell 04 (KIT-ADR-010 amendment 2)

Goal: a vision-language-action policy (NVIDIA Isaac GR00T) fine-tuned on OUR cell 04 episodes (cam1 + cam2 + 6 joints + gripper width + the task string of
`record_start`), trained and served on the Brev L40S `vision-servo-l40s`, evaluated OPEN-LOOP on held-out episodes first. ACT (`../act/`) stays the small
on-Jetson policy. In the pipeline this is **stage 43** (next to 42 = ACT); the pipeline files are not edited, this folder is self-contained:

```
10 fetch episodes -> 11 extract frames -> 20 to_lerobot (ACT) -> 42 train ACT (Brev) -> 50/60 Jetson
          \-> act/episodes_to_lerobot.py extract (the intermediate, both cameras)
                \-> 43 VLA: prepare_dataset.py -> setup_brev.sh -> finetune.sh -> eval_open_loop.sh -> serve_policy.sh -> policy_client.py (shadow)
```
Stage 43 (default line N1.6, no Hugging Face token) takes the same INTERMEDIATE as stage 20 (not stage 20's LeRobot output, see "Deviation"), so no second download or extraction is needed.

## What to expect (read this first)
With the ~10 episodes that exist today (and even 50 later) of one near-identical replayed program, this is a **pipeline demonstration**, not a deployable policy.
Expect open-loop curves that follow the mean trajectory of the demonstrations, a language input that carries almost no information (one or two task strings),
and little robustness to start offsets or a moved plug (the data are replays with a few mm of random offset, KIT-ADR-010). 10 episodes is far below what
GR00T is normally fine-tuned on (tens to hundreds of demonstrations per task); 50 will track better but still not generalise. The goal-image servo (KIT-ADR-008)
stays the working path; the open-loop number is only the first, necessary gate, never a safety argument.

## GR00T line: default N1.6, no Hugging Face token (`GR00T_LINE=n1.6|n1.5|n1.7`)
The owner cannot make a Hugging Face token, and **N1.7 loads the gated `nvidia/Cosmos-Reason2-2B`** (its README: "Hugging Face access (required)"). So every script takes
`GR00T_LINE`, and the **default is `n1.6`: the newest line that needs no token.** Verified from the tags' source and the HF API (saved in `_research/2026-12-12-gr00t-finetune/`):

| Line | Repo tag | Base checkpoint (HF API `gated`) | Backbone | Token needed |
|---|---|---|---|---|
| **N1.6 (default)** | `n1.6.1-release` (= n1.6 + pyproject/Dockerfile fixes) | `nvidia/GR00T-N1.6-3B`, `gated=False` | Eagle-Block2A-2B-v2 **vendored in the repo**: `gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2/` (config, tokenizer, processor, model code); `eagle_backbone.py` builds it with `AutoConfig.from_pretrained(<that folder>)` + `AutoModel.from_config`, the processor loads from the same folder, the weights come with the base checkpoint. `model_name` is only a string check (`nvidia/Eagle-Block2A-2B-v2` is not a downloadable repo) | **no** |
| N1.5 | `n1.5-release` | `nvidia/GR00T-N1.5-3B`, `gated=False` | Eagle 2.5, vendored in `gr00t/model/backbone/eagle2_hg_model/` (config, code, tokenizer files); `AutoConfig.from_pretrained(DEFAULT_EAGLE_PATH)` + `from_config`; weights in the base checkpoint | **no** |
| N1.7 | `n1.7-release` | `nvidia/GR00T-N1.7-3B` | `nvidia/Cosmos-Reason2-2B`, **gated** HF model | **yes** |
Why N1.6 and not N1.5: newest no-token line, same API family as N1.7 (modality config `.py`, `launch_finetune.py`, `run_gr00t_server.py`, the same ZeroMQ wire format, the same relative joint actions), so the eval and the client code are shared; N1.5 is a different stack (data-config class, `scripts/gr00t_finetune.py`, pip install, Python 3.10, absolute actions only, LoRA available).
Differences handled per line (all in `_vla_env.sh`, `finetune.sh`, `eval_open_loop.*`, `serve_policy.sh`, `setup_brev.sh`):
- **N1.6.1**: `stats.py` has no `--modality-config-path` (n1.7 has), so `stats_cli.py` registers our config and calls the repo's `generate_stats` / `generate_rel_stats`; `launch_finetune.py`, `run_gr00t_server.py` flags are the ones of n1.7; open-loop eval uses my own per-joint script (the tag's `open_loop_eval.py` also reports one overall MSE only).
- **N1.5**: `cell04_n15_data_config.py` (class `Cell04DataConfig`, same keys and horizon 16, absolute actions) replaces the modality config; `scripts/gr00t_finetune.py --data-config cell04_n15_data_config:Cell04DataConfig --batch-size` (per GPU) `--report_to tensorboard`; server `scripts/inference_service.py --server` binds to ALL interfaces (no host parameter at that tag), so `serve_policy.sh` sets an API token (`GR00T_API_TOKEN`, file `~/vla/serving.token`, mode 600) that the client sends; the wire format is flat (`video.cam1`, `state.joints`, reply `action.joints`). **N1.5 is written only**, the least verified line.
- `modality.json` is the same for all lines; the same `train/`, `heldout/` folders serve every line.
- Checkpoints: `~/vla/ckpt/<line>/checkpoint-N` (e.g. `/home/shadeform/vla/ckpt/n1.6`), repo `~/vla/Isaac-GR00T-<line>`.
N1.7 (the model the first version of this package was written for) stays selectable: `GR00T_LINE=n1.7` plus `HF_TOKEN` and access to Cosmos-Reason2-2B (README of its tag: 16 GB+ inference, 40 GB+ fine-tuning, projector + diffusion head only, `main` already renames `--action-horizon` to `--execution-horizon`, hence the tag pin).
**Not run**: the no-token claim comes from reading the code and the HF API, not from an install; the first `setup_brev.sh` / `finetune.sh` run is the test. If a line still reaches for a gated file, the HF error names it.

## Licence
**N1.6 (default) and N1.5 are NON-COMMERCIAL**, N1.7 is the permissive one:
| Line | Code | Weights |
|---|---|---|
| N1.6 | tag `n1.6.1-release` LICENSE = "NVIDIA License": "3.3 Use Limitation. The Work and any derivative works thereof only may be used or intended for use non-commercially ... for non-commercial research purposes only" (the README header of the same tag still says Apache-2.0: the LICENSE file is the binding text) | HF model card: NVIDIA One-Way Noncommercial License; the LICENSE file in the model repo says the same |
| N1.5 | Apache-2.0 (LICENSE of `n1.5-release`) | NVIDIA One-Way Noncommercial License (HF model card: "ready for non-commercial use") |
| N1.7 | Apache-2.0 | NVIDIA Open Model License ("Models are commercially usable"); the gated Cosmos-Reason2-2B backbone needs its own licence acceptance |
A hackathon demo is non-commercial research, which the One-Way licence allows; **a fine-tuned N1.6/N1.5 checkpoint is a derivative work: it stays non-commercial and must not go into a product.** A person decides if that is acceptable for the team (the owner should be told). Not read in full: the exclusions ("military, surveillance, ...") and the redistribution clauses.

## Verified vs only written
| Item | Status |
|---|---|
| GR00T facts (version, tag, CLI flags, data format, wire protocol, licence) | read from the tag's files, saved under `_research/2026-12-12-gr00t-finetune/` |
| `prepare_dataset.py`, schema validator | **verified offline**: synthetic intermediate, real ffmpeg H.264 encode, ffprobe frame count = rows (`test_prepare_dataset.py`, 7 tests) |
| `policy_client.py`: wire encode/decode vs a fake ZMQ server, observation shapes, RGB squeeze, guard chain, every closed-loop refusal | **verified offline** (`test_policy_client.py`, 26 tests incl. the n1.5 flat wire format and the per-line table) |
| FK (`world.py`) vs the 56 taught tcp poses of both programs | measured: worst 12.5 mm and 2.5 deg, mean 5-6 mm; covered by the guard's 30 mm box margin, plausibility limit 25 mm |
| Brev instance facts | read only: L40S 46068 MiB, driver 595.91 (CUDA 13.2), ffmpeg 4.4.2, Python 3.10, user `shadeform`, 589 GB free, 70 GB RAM, 12 CPU, no uv, no git-lfs |
| `setup_brev.sh`, `finetune.sh`, `eval_open_loop.sh`, `eval_open_loop.py` (GR00T part), `serve_policy.sh`, `stats_cli.py` | **written only**: bash syntax and `--dry-run` command lines for all three lines checked (`test_policy_client.py`, class Lines); never run (no install, no training in this task). `eval_open_loop.py` copies the calls of GR00T's own `open_loop_eval.py` (n1.6.1 and n1.7 identical; n1.5 from `scripts/eval_policy.py`). Unverified: the exact checkpoint folder layout, `uv sync` / pip install on this image, that no gated file is touched at run time (read from source only) |
| `cell04_gr00t_config.py` (n1.6, n1.7), `cell04_n15_data_config.py` (n1.5) | **written only** (need `gr00t`; mirror the SO100 examples of the tags; both compile) |
| Real episodes | **none read**: the GCS team key is still MISSING; the dataset and the quality are untested |

## Deviation from the brief
The brief said "our LeRobot output -> GR00T layout". Stage 20 writes LeRobot **v3**, cam2 only by default and `--images` (no mp4); GR00T N1.7 needs **v2.1 with mp4
videos** of both cameras. So `prepare_dataset.py` reads the documented **intermediate** of `act/episodes_to_lerobot.py extract` (steps.npz + JPEGs, both cameras) and
writes v2.1 directly. The alternative (GR00T's `scripts/lerobot_conversion/convert_v3_to_v2.py` on the stage-20 output) still needs mp4 re-encoding and a hand-copied modality.json.
Also: checkpoints go to `/home/shadeform/vla/ckpt/<line>` (the instance user is `shadeform`, not `ubuntu`).

## Data design
- `modality.json` / `cell04_gr00t_config.py`: video `cam1`, `cam2`; state `joints[6]` (rad) + `gripper[1]` (m); action `joints[6]` + `gripper[1]`; language `annotation.human.task_description`.
  State and action are stored ABSOLUTE (action = the next step's joints and width, exactly what `episodes_to_lerobot.py` writes); GR00T turns the joint action into a delta
  from the current state (RELATIVE), the gripper stays ABSOLUTE. Horizon 16 (`delta_indices` 0..15) = the SO100 example, about 1 s at the cell's ~15 Hz; the model's own limit is 40.
  The server returns absolute targets (`decode_action` converts relative to absolute with the passed state).
- Images: the intermediate is the WHOLE camera frame squeezed to `--size` (224). The client squeezes live frames the same way. Do not use the cell example's `as_recorded()` (it centre-crops).
  Option: `extract --size 256` for a little more detail (extract and client `--size` must match).
- Split: `prepare_dataset.py` writes `train/`, `heldout/` and `split.json` (default 20 %, at least 1 episode, evenly spaced). GR00T trains on everything it is given, so the held-out episodes are a separate folder and the eval report records `dataset_role` and `overlap_with_train`.
- Episodes shorter than 32 steps (twice the horizon) are dropped: the loader trims the last horizon steps.

## VRAM on the L40S (48 GB; 46068 MiB usable)
- **N1.6 (default)**: NVIDIA gives no VRAM figure for N1.6 fine-tuning: its README says "1 H100 node or L40 node ... optimal", A6000 also works. The architecture and the default mode are the same as N1.7 (VLM backbone and vision tower frozen, projector + diffusion head tuned, `tune_llm`/`tune_visual` False), with a smaller Eagle 2B backbone, so I expect it to fit the L40S at global batch 32 like N1.7 (NVIDIA: under about 35 GB). **Expectation, not a measurement.** N1.6 has **no LoRA**; the fallback is `--batch 16 --grad-accum 2`.
- N1.5: the L40 is again the stated hardware; the 24 GB RTX 4090 needs `--no-tune_diffusion_model`; **LoRA exists** (`--lora-rank 64 --lora-alpha 128`, README: "we recommend the full model").
- N1.7 (NVIDIA hardware guide): 40 GB+, default mode "stays under about 35 GB" at batch 32, `--tune-llm` / `--tune-visual` need 80 GB+ (never used here); L40 max batch 213 (2 cameras, frozen backbone).
- Inference needs 16 GB+ for N1.7 (L40 PyTorch eager about 7.8 Hz, TensorRT 26 Hz at 4 denoising steps, 1 camera); the same order for N1.6/N1.5. The Orin Nano cannot run any of them; the policy server stays on Brev.

## Steps in order (times and costs are ESTIMATES at 1.18 USD/h while the instance runs)
| # | Where | What | Time | Cost |
|---|---|---|---|---|
| 0 | laptop | tests: `code/vision/vla/run_tests.sh` | 1 min | 0 |
| 1 | laptop | `extract` with both cameras, then `prepare_dataset.py` (needs the episodes: GCS key MISSING) | 5 min per 10 episodes | 0 |
| 2 | laptop | `brev copy` the package and the dataset | 2-5 min | instance idle |
| 3 | Brev | `bash ~/vla/setup_brev.sh` (default line n1.6, no token) | 10-25 min | 0.2-0.5 USD |
| 4 | Brev | `bash ~/vla/finetune.sh --detach` (stats, 2000 steps) | 25-45 min | 0.5-0.9 USD |
| 5 | laptop | `eval_open_loop.sh --instance vision-servo-l40s` | 5-10 min | 0.1-0.2 USD |
| 6 | Brev + laptop | `serve_policy.sh --detach`, port-forward, `policy_client.py` (shadow) | per session | 1.18 USD/h while it runs |
Steps 2-5 together: about 1.2-2 h = 1.4-2.4 USD; stop the instance when step 5 ends (ADR-010 am.1). An idle instance is the real cost: 24 h = 28 USD.

## The exact commands
```
# 0 laptop: tests (PYTHONPATH=<dir with msgpack> for the wire tests)
code/vision/vla/run_tests.sh

# 1 laptop: dataset (after stage 10 downloaded the episodes)
~/venvs/cell/bin/python code/vision/act/episodes_to_lerobot.py extract --episodes local-only/episodes/UFactory_850_3 --out local-only/datasets/c02-intermediate --cameras cam1 cam2
~/venvs/cell/bin/python code/vision/vla/prepare_dataset.py --intermediate local-only/datasets/c02-intermediate --out local-only/datasets/gr00t-c02 --holdout 2
cat local-only/datasets/gr00t-c02/split.json       # which episode is held out; check the task strings

# 2 laptop: copy
brev copy code/vision/vla vision-servo-l40s:~/vla
brev exec vision-servo-l40s 'mkdir -p ~/vla/data'
brev copy local-only/datasets/gr00t-c02 vision-servo-l40s:~/vla/data/        # the scripts also find ~/vla/data/gr00t-c02

# 3 Brev: setup, default line n1.6 = NO token (for n1.7: GR00T_LINE=n1.7 and export HF_TOKEN=... typed into the shell, never into a file)
brev shell vision-servo-l40s                       # then on the instance:  bash ~/vla/setup_brev.sh
# 4 Brev: fine-tune, watch the log
bash ~/vla/finetune.sh --detach                    # prints the log path; marker 'DONE-vla-finetune rc=';  tail -F ~/vla/logs/finetune-n1.6-*.log
# 5 laptop: open-loop eval + copy back (local-only/vla/eval/<checkpoint id>/report.json and traj_N.png)
code/vision/vla/eval_open_loop.sh --instance vision-servo-l40s
# 6 serve and ask (shadow mode: nothing is sent to the arm)
brev exec vision-servo-l40s 'bash ~/vla/serve_policy.sh --detach'          # prints the checkpoint id
brev port-forward vision-servo-l40s -p 5555:5555                           # own terminal
~/venvs/hack/bin/pip install msgpack pyzmq                                 # once
~/venvs/hack/bin/python code/vision/vla/policy_client.py --intermediate local-only/datasets/c02-intermediate --episode <a held-out episode> --step 40 --task "<task string from tasks.jsonl>"
```
Note: if `brev copy` nests the folder differently on your CLI version, the scripts find the package where it lands (they use their own folder) and the data under `~/vla/data` or `~/vla/data/<name>`.

## Closed loop is NOT enabled
`policy_client.py` is a shadow client: it never calls a motion function of the cell, and a test scans its source for them. Every chunk point passes `guard.py` (KIT-ADR-012) via forward kinematics:
first point vs the current pose, each next point vs the previous one (kind "correction"), the box on every point, the chunk end vs the current pose (kind "look"), a per-point joint-step limit, the gripper range.
One reject drops the whole chunk. The guard limits are not touched.
`--allow-closed-loop` refuses unless: an open-loop `report.json` exists; it is for the held-out folder with no overlap with the training episodes; its `checkpoint_id` equals `--checkpoint-id` (the id `serve_policy.sh` printed);
every joint's mean RMSE is under `--max-joint-rmse-deg` and the gripper under `--max-gripper-rmse-m` (both REQUIRED, no default). Even then `send_to_arm()` raises: **a person decides** whether the policy drives the arm and
wires the guarded targets into `code/cell/examples/policy_loop.py` (`Gr00tPolicyAdapter` has its policy shape) with someone at the emergency stop. A low open-loop error is necessary, never sufficient:
it does not measure drift, contact, or a moved plug.

## Needs a person / MISSING
1. GCS team key (`team_key.json`) for the episodes (stage 10).
2. Only for `GR00T_LINE=n1.7`: Hugging Face access to the gated `nvidia/Cosmos-Reason2-2B` and a token (`HF_TOKEN`). The default line n1.6 needs neither.
2b. Owner's OK that the default lines' weights are non-commercial only (see Licence).
3. `pip install msgpack pyzmq` into `~/venvs/hack` for the client.
4. The decision to drive the arm from the policy (see above).

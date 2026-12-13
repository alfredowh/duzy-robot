# K0 holder-state LoRA v1 for Cosmos-Reason1-7B (KIT-ADR-008 amendment 8), 2026-12-13

## Result (14 held-out real frames: 8 FULL, 6 EMPTY)

| decider | accuracy | FULL->FULL | FULL->EMPTY | EMPTY->EMPTY | EMPTY->FULL | source |
|---|---|---|---|---|---|---|
| numeric nearest-reference (`holder_numeric.py`) | 13/14 = 0.93 | 8 | 0 | 5 | 1 | `eval_numeric_base.md` |
| base Cosmos-Reason1-7B, live vLLM on the L40S (run 1) | 10/14 = 0.71 | 4 | 4 | 6 | 0 | `eval_numeric_base.md` |
| base, live vLLM on the L40S (run 2, 25 min later) | 10/14 = 0.71 | 4 | 4 | 6 | 0 | `eval_numeric_base_run2.md` (identical votes, 5/5 each) |
| base, vLLM v0.35.0 on the A100 (same weights, same prompt) | 13/14 = 0.93 | 7 | 1 | 6 | 0 | `eval_numeric_lora_v1_synth_base_on_a100.md` |
| **LoRA v1 (real + synth), vLLM v0.35.0 + `--lora-modules` on the A100** | **14/14 = 1.00** | 8 | 0 | 6 | 0 | `eval_numeric_lora_v1_synth_base_on_a100.md` |
| LoRA v1, HF transformers greedy, 1 vote (`train_lora.py` quick eval) | 14/14 = 1.00 | 8 | 0 | 6 | 0 | `v1-synth/quick_eval.json` |
| LoRA real-only (ablation, no synth), HF greedy, 1 vote | 14/14 = 1.00 | 8 | 0 | 6 | 0 | `v1-realonly/quick_eval.json` |

All vLLM rows go through `cosmos_check.holder_state` itself (refs + crop + `HOLDER_FEWSHOT`, 5 votes at temperature 0, supermajority 4);
no "no supermajority" result occurred. The tuned model voted 5/5 on every frame, and its raw answers are the trained reason sentences
("The silver SFP module stands upright in the right grey holder, as in image 1. / FULL"), so vLLM really applied the adapter (the base
answers with a bare word). Latency of one `holder_state` call (5 votes): median 4.8 s for the LoRA vs 2.2 s for the base on the same A100
server (calls interleaved frame by frame), 1.8 s for the base on the L40S. The LoRA path is about 2.2 times slower than the base by
itself (adapter compute plus the longer answer, about 1 s per vote); expect the same on the L40S. It stays inside the 10 s per-call limit.
Confound: the A100 base row came from a server started with `--enable-lora`, on other hardware. The base snapshot is the same on both
boxes (375e24000b24baed78f4618d3dd779e47cd96323, checked), so the 10/14 vs 13/14 difference is not a different base model.

What the numbers say, and what they do not:
- The frames the base model got wrong in the field (0032 r1_0_hover, 0033 r1_0_hover; 0016 r1_0_home, EMPTY 3/3 in the field before the
  crop-resize fix of cosmos_check.crop_jpeg and FULL 5/5 here) are all in the held-out set; the tuned model answers all three FULL 5/5.
  Only two of the three are still base-model failures with today's prompt.
- The base model is on a knife edge: the same weights and prompt give 10/14 on the L40S (deterministic, reproduced) and 13/14 on the A100.
  So **the tuned model's L40S accuracy is not measured yet**; it was only served on the A100. Measure it on the L40S after the switch
  (README, "Serving") before amendment 7 is lifted.
- 14 frames from 5 runs is a small test: 14/14 vs 13/14 for the numeric check is one frame. The one frame the numeric check missed is
  0033 r2_0_hover (a hand over the holder): d_full_min 26.86 vs d_empty 26.92, a coin toss; the model said EMPTY. A hand over the
  holder is outside the normal K0 picture, so on normal frames the two are tied on this set.
- The rim frames (plug resting on the holder rim) are in training only; the tuned model's answer on a new rim frame is not measured.
- The tuned model was trained on the same camera, holder and plug (25 real frames from 6 other runs). It has not seen a new holder
  position, new lighting or a different plug; it is a fit to this cell.

## Data (`counts.json`, contact sheets `sheet_eval.jpg`, `sheet_train.jpg`, `sheet_synth.jpg`)

| set | FULL | EMPTY | note |
|---|---|---|---|
| real, held out (runs batch-pull-0016, cycle-pull-0032, -0033, -0037, -0038) | 8 | 6 | unaugmented, never in training |
| real, training frames (batch-pull-0017, cycle-pull-0020, -0022, repeat-pull-2234, -2239, 20261212-shared-grabs) | 13 | 12 | x10 = 130 + 120 samples (variant 0 = exact crop, 9 jittered) |
| real, dropped | | | 10 frames: plug tilted against the holder or carried over it by the gripper (put_back), neither FULL nor EMPTY |
| synthetic (Isaac Sim bench-pullout-synth-v1 cam1) | 75 | 75 | training only; synth-specific crop (the provisional synth cam1 pose does not match HOLDER_CROP) |
| synthetic Cosmos Transfer (`bench-pullout-synth-v1-cosmos`) | - | - | did not exist when the set was built |

Training samples: 400 (real + synth), 250 (real only). Every label was set by looking at the right-holder crop (`labels_real.csv`,
policy in its header). Findings while labelling:
- The tags of the stills do not always match the picture: the cam1 stream lags, e.g. cycle-pull-0022 `r1_2_lift_up` still shows the
  plug in the holder at the grasp (labelled FULL, flag `stale`). Labelling by tag alone would have been wrong on such frames.
- Four frames show the plug resting on the holder rim, not seated (flag `rim`, labelled EMPTY; 0017 r2_0_home is the known miss). One of
  them (0022 r2_0_hover) was followed by a successful grasp, probably because approach1 pushed the plug down. All four are training
  frames, none is held out, so the headline is the same with and without them.
- The numeric check's references (seg_check: repeat-pull-2239 r1/r2 start and lift_up) and `refs/holder_full.jpg` (repeat-pull-2239
  r2_0_start, matched by mean pixel difference 1.4) are training-side runs, not in the held-out set.

## Training

- Stack: HF transformers 5.20.2 + peft 0.21.3 + torch 2.14.1 (cu130), a plain loop (`train_lora.py`), bf16, gradient checkpointing,
  batch 1, grad accumulation 8, AdamW lr 1e-4, cosine with 10 % warmup, 2 epochs.
- LoRA r 16, alpha 32, dropout 0.05 on q/k/v/o/gate/up/down of the language model only (regex excludes `visual`; checked: no adapter key
  contains `visual`; 392 tensors, 165 MB). The vision tower and the merger are frozen.
- Loss on the answer tokens only (the chat template's prompt, incl. its default system line, masked).
- GPU: A100-SXM4-80GB (`vision-cosmos-a100`), shared with the Cosmos Transfer job (about 32 GB); peak 20.4 GB for training.
- Time: 1609 s training (100 optimizer steps, 800 samples) + quick eval + merge = 1662 s total. Loss 2.3 -> about 0.01.
- Outputs on the A100: `~/finetune/runs/v1-synth/adapter` and `~/finetune/runs/v1-synth/merged` (16 GB, bf16, with processor).
  Copies of the adapter: L40S `~/k0-lora/v1-synth/adapter`, PC1 `local-only/models/k0-lora-v1-synth/adapter`. The merged model exists
  only on the A100 (lost when that instance is stopped); `merge_adapter.py` rebuilds it from the adapter on any box with the base model
  (CPU or GPU, a few minutes). vLLM serves the adapter directly, so the merged model is not needed for the switch.
- vLLM v0.35.0 loads the adapter with `--enable-lora --max-lora-rank 16 --lora-modules holder=<dir>` (verified on the A100: the model
  list shows `holder`, the eval above went through it).

## Choice of tool and licences (sources in `_research/2026-12-13-cosmos-reason-finetune/`)

- NVIDIA cosmos-rl (Apache-2.0) states that post-training is now developed in NVIDIA/cosmos-framework; the Cosmos-Reason1 repo (Apache-2.0)
  states the model is in `transformers>=4.51.3`. For one small LoRA on 400 samples plain transformers + peft (both Apache-2.0) is the
  smallest dependency set and needs no token, no Redis and no launcher; that is what was used.
- Model weights: NVIDIA Open Model License (HF card `license_name: nvidia-open-model-license`). The adapter and the merged model are
  derivative models under that licence: commercial use and distribution are allowed under its terms (attribution, the Trustworthy-AI
  terms; the licence ends on guardrail bypass or patent suits). Base architecture Qwen2.5-VL-7B-Instruct (Apache-2.0).
- Data: our own cell frames and our own Isaac Sim renders; no third-party data.

## Ablation (real only vs real + synth)

Same recipe on the 250 real samples only (63 steps, 811 s total on the A100): HF greedy quick eval 14/14, the same answers as the
real + synth model on every held-out frame. On this held-out set the synthetic frames neither help nor hurt; the gain over the base
model comes from the real frames. The real-only adapter was not served through vLLM (only the HF quick eval); it is kept on the A100
(`~/finetune/runs/v1-realonly/adapter`) and on PC1 (`local-only/models/k0-lora-v1-realonly/adapter`). v1-synth stays the candidate
because it was verified through vLLM + `holder_state`; with 14 frames the two cannot be told apart.

# Cosmos Reason checkpoint supervisor (KIT-ADR-008 amendment 3)

A vision-language model looks at the stills of the C02 run at five standstill checkpoints and answers `ok` / `retry` / `abort` as JSON.
It never commands motion. It can only make a run STRICTER:

| supervisor says | effect in `c02_run.py` |
|---|---|
| abort | the run stops (K0: ABORT_PRECONDITION, before any motion; K1-K3: ABORT; K4: the retreat still runs, the result becomes ABORT) |
| retry | one fresh still at standstill and one more question; if it is still retry, treated as abort |
| ok | changes nothing: a failed numeric check (plug not in holder, path blocked, not held, offset abort) still fails the run |
| no answer (unreachable, error, > 10 s) or `unsure` (unparsable, confidence 0) | the numeric checks decide alone |

Off by default: `c02_run.py --supervisor cosmos [--supervisor-endpoint http://127.0.0.1:8000/v1]`. `image()` is never called for it: it reuses
the stills the run grabbed at standstill (a retry grabs one more still, also at standstill). Every request and answer goes to
`<run folder>/supervisor.jsonl` (checkpoint, image file names, prompt text without the pixels, raw answer incl. reasoning, parsed verdict, ms);
`report.md` has a `supervisor` column in the state table and a `## Supervisor` table.

| checkpoint | state | images | question |
|---|---|---|---|
| K0 | S0 precheck | cam1 | plug in the holder, path free |
| K1 | S2 look | cam2 current + goal frame | same plug and holder, direction of the offset; measured dx/dy given |
| K2 | S3 | cam2 + gripper width | plug between the fingers. After `step_grasp` on the corrected path; on the plain replay (approach1 to lift_up has no stop at the grasp) it is asked at the lift_up standstill |
| K3 | S3 after pull-out | cam1 + cam2 | socket empty, plug held |
| K4 | S7 after release | cam2 | plug seated in Port A |

## Checkpoint choice (verified 2026-12-12, pages saved in `_research/2026-12-12-cosmos-reason/`)

- **nvidia/Cosmos-Reason2-8B** (HF card: Qwen3-VL architecture, fine-tuned from Qwen3-VL-8B-Instruct, 8.77 B parameters in BF16, released 2026-04). Cosmos-Reason2 2B, 8B and 32B exist; Cosmos-Reason1-7B is the older generation.
- Why 8B: the 2B is clearly weaker on the model card's benchmarks (general overall 62.2 vs 73.7); the 32B does not fit the L40S in bf16 (about 65 GB of weights). The 8B is the largest that fits with room to spare.
- **VRAM**: weights 8.77 B x 2 bytes = about 17.5 GB (computed from the card's parameter count). The model card and README state a minimum of 32 GB of GPU memory; the L40S has 48 GB. The server is capped at `--gpu-memory-utilization 0.55` (about 26 GB), which leaves about 21 GB for other jobs on the instance (KIT-ADR-010: synthetic data, training). Raise `GPU_UTIL` if nothing else runs.
- **Licence**: NVIDIA Open Model License (HF tag `nvidia-open-model-license`; card shows `License: other` in the API). Commercial use, derivative models and distribution are allowed (royalty-free, perpetual, revocable); the terms stop if you bypass a safety guardrail or sue over patents, and the AI-ethics (Trustworthy AI) terms apply. Read the licence text on the model page before any distribution. The repo is **gated (auto)**: the Hugging Face account behind `HF_TOKEN` must first click "agree" on https://huggingface.co/nvidia/Cosmos-Reason2-8B.
- Not an officially tested platform: the README lists H100, GB200, DGX Spark and Jetson Thor. The L40S (Ada) is NOT in that list; the model is a plain Qwen3-VL architecture that vLLM supports, so it should run, but this is not verified until the first start.

## Serving and prompt format (from the model card and the Cosmos-Reason2 README)

- vLLM >= 0.11.0 recommended; the script pins **vllm 0.35.0** (docker image `vllm/vllm-openai:v0.35.0`, tag exists on Docker Hub, current on PyPI 2026-12-12).
- Flags from the README: `--max-model-len` 8192 to 16384 (script: 8192), `--reasoning-parser qwen3`, `--port 8000`. Added by us: `--limit-mm-per-prompt '{"image": 4, "video": 0}'` (images only, saves memory), `--served-model-name nvidia/Cosmos-Reason2-8B`, `--gpu-memory-utilization 0.55`, listen on 127.0.0.1 only.
- The card says the model thinks first: `<think>\nreasoning\n</think>\n\n<answer>\nanswer\n</answer>` (its system-prompt hint: "Answer the question in the following format: ..."). With `--reasoning-parser qwen3` vLLM returns the reasoning in `reasoning_content` and the answer in `content`; without the parser both are in `content`. `cosmos_check.py` handles both: it takes the LAST JSON object after the last `</think>`, and an answer that ends inside `<think>` is `unsure`.
- Images go as OpenAI `image_url` data URLs (JPEG, longer side at most 768 px, about 430 vision tokens for a 768x576 frame). Video: the card says use fps 4; not used here, stills only.
- Our prompt: a fixed description of the cell (SFP plug, grey holder, Port A SFP cage on the NIC bracket, fisheye cam2 on the gripper, mounted rotated 180 degrees), the checkpoint question, then "think briefly (at most five short sentences), then ONE JSON object". `max_tokens` 700, temperature 0.2.

## Setup on the Brev instance (L40S, `vision-servo-l40s`)

```
brev ls                                                         # wait for STATUS RUNNING, SHELL READY
brev exec vision-servo-l40s 'nvidia-smi; docker --version; df -h'
brev copy code/vision/supervisor/serve_cosmos_reason.sh vision-servo-l40s:~/serve_cosmos_reason.sh
brev exec vision-servo-l40s 'HF_TOKEN=<token> bash ~/serve_cosmos_reason.sh start'   # token only in this env var
brev exec vision-servo-l40s 'tail -F ~/cosmos-reason/serve.log'                      # under Monitor; first start: about 17.5 GB download + CUDA graphs
brev exec vision-servo-l40s 'bash ~/serve_cosmos_reason.sh wait 1800'                # prints READY and the health check
```
`serve_cosmos_reason.sh start|wait|health|status|logs|stop`; without `HF_TOKEN` it prints `MISSING: HF_TOKEN` and exits 3. Mode `auto` uses docker when `docker info` shows an nvidia runtime, else a `uv` venv with pip `vllm==0.35.0` (override with `MODE`, `VLLM_IMAGE`, `VLLM_SPEC`). If the container fails on the instance's driver (CUDA mismatch), try `VLLM_IMAGE=vllm/vllm-openai:v0.32.0-cu129` or `MODE=pip`.

## Tunnel (laptop)

```
bash code/vision/supervisor/tunnel.sh          # brev port-forward vision-servo-l40s -p 8000:8000 in the background + curl /health
bash code/vision/supervisor/tunnel.sh stop
```
The flag is `-p local_port:remote_port` (checked with `brev port-forward --help`). The server only listens on 127.0.0.1 of the instance; nothing is exposed publicly.

## Manual test on saved frames

```
python3 code/vision/supervisor/cosmos_check.py K0 --cam1 runs/2026-12-12-repeat-pull-2239/cam1/s0_precheck.jpg
python3 code/vision/supervisor/cosmos_check.py K3 --cam1 runs/2026-12-12-repeat-pull-2239/cam1/s3_lift_up.jpg --cam2 runs/2026-12-12-repeat-pull-2239/cam2/s3_lift_up.jpg --width-mm 12.5
python3 code/vision/supervisor/cosmos_check.py K1 --cam2 <current cam2> --goal <goal cam2> --dx-px 3 --dy-px -2
```
(The run folder `runs/2026-12-12-repeat-pull-2239` was not in the git worktree when this was written, so the exact file names above are the c02_run.py layout, not checked against that folder.) Test a known-good frame AND a known-bad one (for example the cam1 frame of the empty holder for K0, which must give abort or retry) before trusting the supervisor in a live run.

## Latency (ESTIMATE, not measured)

About 450 vision tokens per image, 1-3 images, about 600 prompt tokens, at most 700 output tokens. An 8B bf16 model on one L40S decodes at roughly 35-50 tokens/s for one stream (estimate from memory bandwidth, 864 GB/s / 17.5 GB), so a 150-300 token reasoning plus JSON answer is about 4-8 s, plus 0.3-0.5 s prefill and the tunnel round trip. The 10 s limit is therefore tight for long reasoning: the prompt asks for at most five sentences. If the real numbers are slower, lower `MAX_TOKENS` or ask for the JSON only. A timeout is not an error for the run (numeric checks decide).

## What is verified

- Verified offline (`# pc1-test-ok: offline unit suite`, `~/venvs/cell/bin/python -m unittest discover -s vision/supervisor -t vision/supervisor` and `-s vision/solution/runtime -t vision/solution/runtime` from `TASK-realization/code`): prompt building, image downscale, parsing of reasoning before JSON, `reasoning_content` field, garbage -> unsure, timeout -> None, unreachable -> None, the CLI, and in `c02_run.py`: all checkpoints at standstill, supervisor ok + numeric fail = fail, supervisor abort + numeric ok = abort (K0, K1, K3, K4), retry then ok / retry twice, None / unsure / exception = numeric alone, end to end against a fake OpenAI server with `supervisor.jsonl`.
- NOT verified: the real model's answers, its latency, that vLLM 0.35.0 starts on the instance's driver and Ada GPU, the licence acceptance of the HF account, the corrected-path K2 branch (the fake cell never produces a correction), the tunnel and `serve_cosmos_reason.sh` themselves (syntax checked with `bash -n`, and the `MISSING: HF_TOKEN` refusal run).

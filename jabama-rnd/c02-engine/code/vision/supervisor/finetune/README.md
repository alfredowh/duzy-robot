# K0 holder-state LoRA for Cosmos-Reason1-7B (KIT-ADR-008 amendment 8)

LoRA SFT of `nvidia/Cosmos-Reason1-7B` (Qwen2.5-VL-7B) on our own labelled cam1 holder crops, so that the K0 question of
`cosmos_check.holder_state` (refs + crop + `HOLDER_FEWSHOT`, answer ends with FULL or EMPTY) is answered right. Results, contact sheets,
per-frame tables: `reports/2026-12-13-k0-lora-v1/report.md`.

| file | what |
|---|---|
| `labels_real.csv` | real cam1 frames, labelled by looking at the right-holder crop (policy in the file header), frozen 2026-12-13 00:45 (runs up to cycle-pull-0038) |
| `build_dataset.py` | builds `train.jsonl` / `eval.jsonl` + images + contact sheets; held-out = whole runs (`HOLDOUT_RUNS`); real training frames augmented; synth frames balanced and capped |
| `setup_box.sh` | GPU box: uv venv (torch, transformers, peft), model download, vLLM image pull |
| `train_lora.py` | transformers + peft LoRA (r 16, alpha 32, LM linear layers only, vision tower frozen), loss on answer tokens, saves adapter + merged model + quick eval |
| `serve_lora.sh` | vLLM v0.35.0 + `--enable-lora --lora-modules holder=<adapter>` on 127.0.0.1:8001 (for eval on the training box) |
| `merge_adapter.py` | base + adapter -> merged bf16 model (the merged copy of v1 exists only on the A100) |
| `eval.py` | base vs tuned (both through `holder_state`, 5 votes) vs numeric nearest-reference, accuracy + confusion + per-frame table |

## Reproduce

```
# PC1 (data lives in the main checkout's local-only/ and in the worktree runs/)
python3 code/vision/supervisor/finetune/build_dataset.py --out local-only/datasets/k0-holder-sft-v1            # real + synth
python3 code/vision/supervisor/finetune/build_dataset.py --out local-only/datasets/k0-holder-sft-v1-realonly --no-synth
rsync -a local-only/datasets/k0-holder-sft-v1* <box>:~/finetune/data/
# GPU box, in tmux
bash ~/finetune/setup_box.sh
venv/bin/python train_lora.py --data data/k0-holder-sft-v1 --out runs/v1-synth
bash serve_lora.sh start                                   # ADAPTER=~/finetune/runs/v1-synth/adapter PORT=8001
# PC1: ssh -f -N -L 127.0.0.1:8001:127.0.0.1:8001 <box>
python3 code/vision/supervisor/finetune/eval.py --data local-only/datasets/k0-holder-sft-v1 --out <report dir> \
    --tuned http://127.0.0.1:8001/v1 --tuned-model holder --tuned-name lora_v1_synth
```
(build_dataset.py and eval.py need cv2 + numpy: `~/venvs/cell/bin/python` on PC1.)

## Serving the tuned model on the L40S

Done 2026-12-13 01:50 UTC: `cosmos-reason-vllm` on the L40S runs with the LoRA flags below; `/v1/models` lists `nvidia/Cosmos-Reason1-7B`
and `k0-holder-v1`. `cosmos_check.HOLDER_MODEL` reads `COSMOS_HOLDER_MODEL` (default: the base model). K0 asks the adapter only when the
runtime sets `COSMOS_HOLDER_MODEL=k0-holder-v1`; KIT-ADR-008 amendment 7 stays in force until the owner decides. L40S measurement:
`reports/2026-12-13-k0-lora-l40s/report.md`. Eval-only labels of the frames after the freeze: `labels_real_eval_ext.csv` (never merge them
into `labels_real.csv`: build_dataset.py would train on them).


The adapter is on the L40S at `~/k0-lora/v1-synth/adapter` (also on PC1 in `local-only/models/k0-lora-v1-synth/adapter`). The live
container `cosmos-reason-vllm` runs without LoRA support, so it has to be restarted once with the LoRA flags (same image, port, mounts
and memory as now; about 1-2 minutes without K0 answers, during which the numeric check decides alone):

```
ssh vision-servo-l40s
docker rm -f cosmos-reason-vllm
docker run -d --name cosmos-reason-vllm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface -v $HOME/k0-lora/v1-synth/adapter:/adapters/k0-holder-v1:ro \
  vllm/vllm-openai:v0.35.0 --model nvidia/Cosmos-Reason1-7B --host 0.0.0.0 --served-model-name nvidia/Cosmos-Reason1-7B \
  --max-model-len 8192 --gpu-memory-utilization 0.55 --limit-mm-per-prompt '{"image": 4, "video": 0}' --port 8000 \
  --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules k0-holder-v1=/adapters/k0-holder-v1
curl -s http://127.0.0.1:8000/v1/models     # lists nvidia/Cosmos-Reason1-7B AND k0-holder-v1
```
The base model stays available under its old name (K1-K4 keep using it); only K0 asks the adapter.

Order: (1) restart vLLM as above, (2) confirm `/v1/models` lists `k0-holder-v1`, (3) only then point K0 at it. Keep the base model as
the code default and switch by environment, so a box without the adapter keeps working (a wrong model name makes holder_state return
None, i.e. K0 silently falls back to the numeric check):
```
# cosmos_check.py, next to DEFAULT_MODEL
HOLDER_MODEL = os.environ.get("COSMOS_HOLDER_MODEL", DEFAULT_MODEL)   # KIT-ADR-008 am.8: COSMOS_HOLDER_MODEL=k0-holder-v1
# in holder_state()
    model = model or HOLDER_MODEL          # was: model or DEFAULT_MODEL
```
then run with `COSMOS_HOLDER_MODEL=k0-holder-v1`. (`test_cosmos_check.py` line 112 asserts `cc.DEFAULT_MODEL` in a request; with the
env var unset in the tests that assertion still holds.)

Then rerun `eval.py` against the L40S (`--no-base --tuned http://127.0.0.1:8000/v1 --tuned-model k0-holder-v1 --tuned-name lora_on_l40s`)
before amendment 7 is lifted: the base model gave different answers on the A100 and on the L40S (see the report), so the tuned
model's L40S result has to be measured, not assumed. Each LoRA `holder_state` call (5 votes) took about 4.8 s on the A100 vs 2.2 s for
the base.

`merge_adapter.py` rebuilds the merged bf16 model from the adapter (not needed for vLLM, which serves the adapter directly).

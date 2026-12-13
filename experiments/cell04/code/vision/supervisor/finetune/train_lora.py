#!/usr/bin/env python3
"""LoRA SFT of nvidia/Cosmos-Reason1-7B (Qwen2.5-VL-7B) on the K0 holder-state dataset (KIT-ADR-008 amendment 8).

Runs on the GPU box (setup_box.sh venv). HF transformers + peft, a plain training loop (no TRL), bf16, gradient checkpointing,
LoRA only on the language-model linear layers (the vision tower and the merger stay frozen: the Qwen2.5-VL vision blocks also have
gate/up/down_proj, so the target is a regex that excludes "visual").
The prompt is built exactly like cosmos_check.holder_state sends it to vLLM: one user turn [image, image, image, HOLDER_FEWSHOT], no
system message (the chat template adds its default one, as vLLM does), add_generation_prompt; the loss is on the answer tokens only.

    python train_lora.py --data <dataset dir> --out <run dir> [--epochs 2] [--rank 16] [--lr 1e-4] [--accum 8] [--no-merge]
Writes <out>/adapter (peft LoRA), <out>/merged (full bf16 model + processor, unless --no-merge), <out>/train_log.jsonl,
<out>/quick_eval.json (greedy generate on eval.jsonl, one vote; the real comparison is eval.py through vLLM).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import time

import torch
from PIL import Image

MODEL = "nvidia/Cosmos-Reason1-7B"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def messages(n_images, question):
    return [{"role": "user", "content": [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": question}]}]


def encode(processor, sample, root, with_answer=True):
    imgs = [Image.open(root / p).convert("RGB") for p in sample["images"]]
    prompt = processor.apply_chat_template(messages(len(imgs), sample["question"]), tokenize=False, add_generation_prompt=True)
    if not with_answer:
        return processor(text=[prompt], images=imgs, return_tensors="pt")
    tail = sample["answer"] + "<|im_end|>\n"
    enc = processor(text=[prompt + tail], images=imgs, return_tensors="pt")
    tail_ids = processor.tokenizer(tail, add_special_tokens=False)["input_ids"]
    ids = enc["input_ids"][0]
    assert ids[-len(tail_ids):].tolist() == tail_ids, "answer tokens do not line up with the end of the sequence"
    labels = torch.full_like(ids, -100)
    labels[-len(tail_ids):] = ids[-len(tail_ids):]
    enc["labels"] = labels.unsqueeze(0)
    return enc


def last_word(text):
    hits = re.findall(r"\b(FULL|EMPTY)\b", text.upper())
    return hits[-1] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-merge", action="store_true")
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    root, out = pathlib.Path(a.data), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, evals = load_jsonl(root / "train.jsonl"), load_jsonl(root / "eval.jsonl")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(a.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    regex = r"^(?!.*visual).*\.(" + "|".join(TARGETS) + r")$"
    hit = [n for n in names if re.match(regex, n)]
    print(f"LoRA targets: {len(hit)} linear layers, e.g. {hit[:2]} ... {hit[-1]}; none in the vision tower: {not any('visual' in n for n in hit)}")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, target_modules=regex, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_total = math.ceil(len(train) * a.epochs / a.accum)
    warm = max(1, steps_total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total))))
    log = open(out / "train_log.jsonl", "w")
    model.train()
    n_fwd, step, run_loss = 0, 0, 0.0
    order = []
    while len(order) < int(len(train) * a.epochs):
        idx = list(range(len(train)))
        random.shuffle(idx)
        order += idx
    order = order[:int(len(train) * a.epochs)]
    for i, k in enumerate(order):
        batch = {kk: v.cuda() for kk, v in encode(processor, train[k], root).items()}
        loss = model(**batch).loss / a.accum
        loss.backward()
        run_loss += loss.item()
        n_fwd += 1
        if n_fwd % a.accum == 0 or i == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "of": steps_total, "samples": i + 1, "loss": round(run_loss, 4), "lr": sched.get_last_lr()[0],
                   "s": round(time.time() - t0, 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 5 == 0 or step == steps_total:
                print(rec, flush=True)
            run_loss = 0.0
    train_s = time.time() - t0
    model.save_pretrained(out / "adapter")
    processor.save_pretrained(out / "adapter")
    print(f"adapter saved to {out / 'adapter'} after {train_s:.0f} s")

    model.eval()
    model.config.use_cache = True
    res = []
    with torch.no_grad():
        for s in evals:
            batch = {kk: v.cuda() for kk, v in encode(processor, s, root, with_answer=False).items()}
            gen = model.generate(**batch, max_new_tokens=80, do_sample=False)
            text = processor.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            res.append({"id": s["id"], "label": s["label"], "flag": s.get("flag", ""), "pred": last_word(text), "text": text})
            print(s["id"], s["label"], "->", res[-1]["pred"], "|", text.replace("\n", " / ")[:120], flush=True)
    acc = sum(r["pred"] == r["label"] for r in res) / max(1, len(res))
    (out / "quick_eval.json").write_text(json.dumps({"accuracy": acc, "train_s": round(train_s), "steps": step, "samples": len(order),
                                                     "args": vars(a), "results": res}, indent=1))
    print(f"quick eval (HF generate, greedy, 1 vote): {acc:.3f} on {len(res)} held-out frames")

    if not a.no_merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(out / "merged", safe_serialization=True)
        processor.save_pretrained(out / "merged")
        print(f"merged model saved to {out / 'merged'}")
    print(f"TOTAL {time.time() - t0:.0f} s, GPU {torch.cuda.get_device_name(0)}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()

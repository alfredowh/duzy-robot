#!/usr/bin/env python3
"""Rebuild the merged bf16 model from a LoRA adapter (KIT-ADR-008 amendment 8): base Cosmos-Reason1-7B + adapter -> merge_and_unload.
Needs the setup_box.sh venv (torch, transformers, peft); runs on CPU too (about 16 GB RAM, a few minutes) or on a GPU.
    python merge_adapter.py --adapter <dir with adapter_model.safetensors> --out <dir> [--model nvidia/Cosmos-Reason1-7B] [--device cpu|cuda]
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="nvidia/Cosmos-Reason1-7B")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
base = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device)
merged = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
merged.save_pretrained(a.out, safe_serialization=True)
AutoProcessor.from_pretrained(a.model).save_pretrained(a.out)
print(f"merged model saved to {a.out}")

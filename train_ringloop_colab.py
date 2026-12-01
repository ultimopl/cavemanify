#!/usr/bin/env python3
"""Colab Attention-Only LoRA trainer for WebBrain-RingLoop-16B-A1.4B
on curriculum-ordered (1★ -> 4★) Caveman Raylib C + coding traces.

Targets ONLY attention projections on layers 0..15 (freezing final 20% layers 16..19,
all MoE experts, and all loop bridge parameters).
"""
import json
import math
import os
import re
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from peft import LoraConfig, get_peft_model
import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao
_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False

if "default" not in ROPE_INIT_FUNCTIONS:
    def _default_rope_init(config, device=None, **kwargs):
        base = getattr(config, "rope_theta", 10000.0)
        if hasattr(config, "rope_parameters") and isinstance(config.rope_parameters, dict):
            base = config.rope_parameters.get("rope_theta", base)
        partial = getattr(config, "partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
        dim = int(head_dim * partial)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    ROPE_INIT_FUNCTIONS["default"] = _default_rope_init

MODEL_ID = os.environ.get("MODEL_ID", "webbrain-one/WebBrain-RingLoop-16B-A1.4B")
DATA_PATH = os.environ.get("DATA_PATH", "/content/ringloop_raylib_caveman.jsonl")
OUT_DIR = os.environ.get("OUT_DIR", "/content/ringloop-caveman-raylib-lora")
EPOCHS = int(os.environ.get("EPOCHS", "1"))
LR = float(os.environ.get("LR", "3e-4"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "32"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "8"))
MAX_LEN = int(os.environ.get("MAX_LEN", "1536"))
FREEZE_LAST_FRAC = float(os.environ.get("FREEZE_LAST_FRAC", "0.20"))


class RingLoopSFTDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int):
        self.samples = []
        skipped = 0
        assistant_marker = "<role>ASSISTANT</role>"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                text = row["text"]
                idx = text.find(assistant_marker)
                if idx < 0:
                    continue
                prompt_part = text[: idx + len(assistant_marker)]
                full_ids = tokenizer.encode(text, add_special_tokens=False)
                prompt_ids = tokenizer.encode(prompt_part, add_special_tokens=False)
                if tokenizer.eos_token_id is not None:
                    full_ids = full_ids + [tokenizer.eos_token_id]
                if len(full_ids) > max_len:
                    full_ids = full_ids[:max_len]
                if len(prompt_ids) >= len(full_ids) - 16:
                    skipped += 1
                    continue
                labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
                self.samples.append({
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "difficulty": row.get("difficulty", 1),
                })
        print(f"Loaded {len(self.samples)} tokenized samples (skipped {skipped}), max_len={max_len}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def discover_attn_targets(model, freeze_last_frac: float):
    """Find attention linear projections in layers 0 .. N*(1-freeze_last_frac)-1."""
    layer_indices = set()
    attn_linear_names = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        m = re.search(r"layers\.(\d+)\.", name)
        if not m:
            continue
        li = int(m.group(1))
        layer_indices.add(li)
        if any(k in name for k in ("attention", "self_attn", "attn")):
            # Exclude gates/routers/norms; keep QKV / Q / K / V / O / dense
            leaf = name.split(".")[-1]
            if leaf in ("query_key_value", "dense", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj"):
                attn_linear_names.append((li, name))

    n_layers = max(layer_indices) + 1 if layer_indices else 20
    cutoff = int(round(n_layers * (1.0 - freeze_last_frac)))
    selected = [name for li, name in attn_linear_names if li < cutoff]
    print(f"Discovered {n_layers} layers -> adapting layers 0..{cutoff - 1} (freezing {cutoff}..{n_layers - 1})")
    print(f"Selected {len(selected)} attention linear modules; sample: {selected[:6]}")
    return selected


def main():
    t0 = time.time()
    print(f"=== Loading {MODEL_ID} ===")
    print(f"CUDA available: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM: {props.total_memory / 1e9:.1f} GB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        quantization_config=bnb_cfg,
        device_map={"": 0},
    )
    model.config.use_cache = False

    target_modules = discover_attn_targets(model, FREEZE_LAST_FRAC)
    if not target_modules:
        raise RuntimeError("No attention linear modules discovered!")

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Skip gradient checkpointing in 4-bit NF4 on A100-40GB (~2x faster, ~30GB VRAM headroom)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    ds = RingLoopSFTDataset(DATA_PATH, tokenizer, MAX_LEN)
    total_steps = math.ceil(len(ds) / GRAD_ACCUM) * EPOCHS
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(5, int(total_steps * 0.08)),
        num_training_steps=total_steps,
    )

    model.train()
    global_step = 0
    for epoch in range(EPOCHS):
        # Epoch 0: strict curriculum order (1★ -> 4★); Epochs 1+: shuffled
        shuffle = epoch > 0
        loader = DataLoader(ds, batch_size=1, shuffle=shuffle)
        running_loss = 0.0
        n_accum = 0
        ep_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(model.device)
            labels = batch["labels"].to(model.device)
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss / GRAD_ACCUM
            loss.backward()
            running_loss += out.loss.item()
            n_accum += 1

            if n_accum == GRAD_ACCUM or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                avg_l = running_loss / max(1, n_accum)
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"epoch={epoch+1}/{EPOCHS} step={global_step}/{total_steps} "
                    f"loss={avg_l:.4f} lr={lr_now:.2e} elapsed={time.time()-ep_t0:.1f}s",
                    flush=True,
                )
                running_loss = 0.0
                n_accum = 0

        print(f"--- Finished epoch {epoch+1}/{EPOCHS} in {time.time()-ep_t0:.1f}s ---", flush=True)

    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    print(f"=== Saved Attention-Only LoRA to {OUT_DIR} in {time.time()-t0:.1f}s ===")
    for p in sorted(Path(OUT_DIR).iterdir()):
        print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

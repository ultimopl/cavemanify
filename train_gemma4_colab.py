#!/usr/bin/env python3
"""Colab Attention-Only LoRA trainer for google/gemma-4-26B-A4B-it
on curriculum-ordered (1★ -> 4★) Caveman C + Raylib C + Python coding dataset.

Targets ONLY text-model attention projections (q_proj, k_proj, v_proj, o_proj)
on layers 0..23 (freezing final 20% layers 24..29, all 128 MoE experts, and
vision/audio encoders).
"""
import json
import math
import os
import re
import time
from pathlib import Path

import torch
try:
    import unsloth  # noqa: F401 - apply Unsloth patches before transformers/peft
except ImportError:
    pass
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model
import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao

_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False

MODEL_ID = os.environ.get("MODEL_ID", "google/gemma-4-26B-A4B-it")
DATA_PATH = os.environ.get("DATA_PATH", "/content/gemma4_caveman_coding.jsonl")
OUT_DIR = os.environ.get("OUT_DIR", "/content/gemma4-26b-caveman-coding-lora")
EPOCHS = int(os.environ.get("EPOCHS", "1"))
LR = float(os.environ.get("LR", "2e-4"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "32"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "16"))
MAX_LEN = int(os.environ.get("MAX_LEN", "1536"))
FREEZE_LAST_FRAC = float(os.environ.get("FREEZE_LAST_FRAC", "0.20"))


def detect_gemma4_thought_delimiters(tokenizer):
    """Render a probe conversation with thinking enabled to confirm exact tags."""
    try:
        probe = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "thinking": "PLAN", "content": "ANS"},
            ],
            tokenize=False,
            enable_thinking=True,
        )
        if "PLAN" in probe and "ANS" in probe:
            print(f"Native chat_template supports 'thinking' field! Sample:\n{probe[-160:]}")
            return "native_thinking"
    except Exception as e:
        print(f"Probe with thinking field note: {e}")

    probe2 = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    print(f"Generation prompt tail: {repr(probe2[-80:])}")
    return probe2


class Gemma4CavemanDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int):
        self.samples = []
        skipped = 0
        mode = detect_gemma4_thought_delimiters(tokenizer)

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                prompt = row["prompt"]
                think = row["think"]
                answer = row["answer"]

                prompt_text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                if mode == "native_thinking":
                    full_text = tokenizer.apply_chat_template(
                        [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "thinking": think, "content": answer},
                        ],
                        tokenize=False,
                        enable_thinking=True,
                    )
                else:
                    # Gemma 4 thinking channel format: <|channel>thought\n...<channel|>...<turn|>
                    if "<|channel>thought" in prompt_text:
                        full_text = f"{prompt_text}{think}<channel|>{answer}<turn|>\n"
                    else:
                        full_text = f"{prompt_text}<|channel>thought\n{think}<channel|>{answer}<turn|>\n"

                full_ids = tokenizer.encode(full_text, add_special_tokens=False)
                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                if len(full_ids) > max_len:
                    full_ids = full_ids[:max_len]
                if len(prompt_ids) >= len(full_ids) - 16:
                    skipped += 1
                    continue
                labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
                self.samples.append({
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                })

        print(f"Loaded {len(self.samples)} tokenized Gemma 4 samples (skipped {skipped}), max_len={max_len}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def discover_text_attn_targets(model, freeze_last_frac: float):
    """Find text-backbone attention linear projections in layers 0..N*(1-frac)-1."""
    layer_indices = set()
    attn_linear_names = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        # Strictly exclude vision / audio / multimodal projector modules
        if any(bad in name for bad in ("vision", "audio", "multi_modal", "embed_vision", "embed_audio")):
            continue
        m = re.search(r"layers\.(\d+)\.", name)
        if not m:
            continue
        li = int(m.group(1))
        layer_indices.add(li)
        if "self_attn" in name or "attn" in name:
            leaf = name.split(".")[-1]
            if leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
                attn_linear_names.append((li, name))

    n_layers = max(layer_indices) + 1 if layer_indices else 30
    cutoff = int(round(n_layers * (1.0 - freeze_last_frac)))
    selected = [name for li, name in attn_linear_names if li < cutoff]
    print(f"Discovered {n_layers} text layers -> adapting layers 0..{cutoff - 1} (freezing {cutoff}..{n_layers - 1})")
    print(f"Selected {len(selected)} text attention linear modules; sample: {selected[:6]}")
    return selected


def main():
    t0 = time.time()
    print(f"=== Loading {MODEL_ID} ===")
    print(f"CUDA: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    if vram_gb >= 70.0:
        print(f"Detected {vram_gb:.1f} GB GPU -> loading native BF16 (fastest, zero quant overhead)!")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
    else:
        print(f"Detected {vram_gb:.1f} GB GPU -> loading 4-bit MoE via Unsloth FastModel")
        from unsloth import FastModel
        model, proc = FastModel.from_pretrained(
            model_name=MODEL_ID,
            max_seq_length=MAX_LEN,
            load_in_4bit=True,
            full_finetuning=False,
        )
        tokenizer = getattr(proc, "tokenizer", proc)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False

    target_modules = discover_text_attn_targets(model, FREEZE_LAST_FRAC)
    if not target_modules:
        raise RuntimeError("No text attention linear modules discovered!")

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

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ds = Gemma4CavemanDataset(DATA_PATH, tokenizer, MAX_LEN)
    total_steps = math.ceil(len(ds) / GRAD_ACCUM) * EPOCHS
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(4, int(total_steps * 0.08)),
        num_training_steps=total_steps,
    )

    model.train()
    global_step = 0
    for epoch in range(EPOCHS):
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
    print(f"=== Saved Gemma 4 Attention-Only LoRA to {OUT_DIR} in {time.time()-t0:.1f}s ===")
    for p in sorted(Path(OUT_DIR).iterdir()):
        print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

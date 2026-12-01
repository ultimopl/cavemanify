#!/usr/bin/env python3
"""
Stage 2: Universal Attention-Only QLoRA trainer ("Cavemanify" any HF reasoning model).
Freezes 100% of MoE FFN experts, routers, and embeddings; trains ONLY q/k/v/o attention
projections so knowledge stays intact while thinking shrinks 40-60%.

Works with Qwen3.8-35B-A3B, Gemma 4 26B-A4B, RingLoop-16B-A1.4B, etc.

Usage (on a rented 48GB/80GB CUDA GPU):
  pip install torch transformers peft bitsandbytes trl datasets accelerate
  python3 2_train_attn_lora.py \
    --model <hf_model_id> \
    --data train_caveman.jsonl \
    --out ./caveman-lora \
    --think-open "<think>" --think-close "</think>"
"""
import argparse
import json
from pathlib import Path


def build_dataset(data_path: Path, tokenizer, think_open: str, think_close: str):
    from datasets import Dataset

    rows = []
    for line in data_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        assistant_text = f"{think_open}\n{r['reasoning_caveman']}\n{think_close}\n{r['answer']}"
        msgs = [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": assistant_text},
        ]
        # Render with the model's native chat template
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        rows.append({"text": text})
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    ap.add_argument("--data", required=True, type=Path, help="JSONL produced by 1_collect_and_compress.py")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for attention-only LoRA adapter")
    ap.add_argument("--think-open", default="<think>", help="Opening think tag (e.g. '<think>' or '<|thought|>')")
    ap.add_argument("--think-close", default="</think>", help="Closing think tag (e.g. '</think>' or '<|/thought|>')")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    # Caveling trick: ONLY train attention projections; freeze all MoE experts & embeddings.
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    ds = build_dataset(args.data, tokenizer, args.think_open, args.think_close)
    print(f"Training attention-only LoRA (r={args.rank}) on {len(ds)} examples -> {args.out}")

    sft_cfg = SFTConfig(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        max_length=args.max_seq_len,
        dataset_text_field="text",
        gradient_checkpointing=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        peft_config=lora_cfg,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"Saved attention-only LoRA adapter to {args.out}")


if __name__ == "__main__":
    main()

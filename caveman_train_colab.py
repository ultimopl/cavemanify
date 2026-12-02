#!/usr/bin/env python3
"""Universal Colab Attention-Only LoRA Trainer (SFT + Optional Zero-Extra-VRAM DPO).

Works with any Hugging Face causal/reasoning model (dense or MoE: WebBrain-RingLoop,
Qwen3, Gemma 4, DeepSeek-R1-Distill, Llama, etc.):
  1. Auto-discovers ONLY attention linear projections (freezing all MLP/MoE experts,
     routers, norms, embeddings, loop bridges, and vision encoders).
  2. Renders universal `sft.jsonl` (`messages` with `reasoning_content` + `content`)
     through the model's own `tokenizer.apply_chat_template`, masking prompt tokens.
  3. Stage 3a: Attention-Only LoRA SFT on the sentence-ablated verified CoTs.
  4. Stage 3b (optional): Lightweight DPO on `(chosen=pruned, rejected=longest)` pairs
     using `model.disable_adapter()` as the exact frozen base reference (0 extra VRAM).
  5. Saves a portable PEFT LoRA adapter ready for `bake_lora_gguf.py` or HF merge.
"""
import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from peft import LoraConfig, get_peft_model

# Compatibility shims for Colab PEFT + custom remote-code RoPE models (e.g. BailingMoeV2/RingLoop)
try:
    import peft.import_utils as _peft_iu
    _peft_iu.is_torchao_available = lambda: False
except Exception:
    pass
try:
    import peft.tuners.lora.torchao as _peft_tao
    _peft_tao.is_torchao_available = lambda: False
except Exception:
    pass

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


ATTN_LEAF_NAMES = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "query_key_value", "qkv_proj", "dense", "out_proj",
    "c_attn", "c_proj",
}
ATTN_PARENT_HINTS = ("attention", "self_attn", "attn")
EXCLUDE_HINTS = ("vision", "visual", "mm_projector", "multi_modal", "audio", "router", "gate", "mlp", "moe", "expert")


def render_prompt_and_completion(
    tokenizer,
    user_prompt: str,
    reasoning: str,
    content: str,
    think_open: str,
    think_close: str,
    max_len: int,
) -> tuple[list[int], list[int]] | None:
    """Render (prompt_ids, full_ids) using the model's native chat template."""
    try:
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        prompt_str = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

    if reasoning.strip():
        if prompt_str.rstrip().endswith(think_open):
            comp_str = f"\n{reasoning.strip()}\n{think_close}\n{content.strip()}"
        else:
            comp_str = f"{think_open}\n{reasoning.strip()}\n{think_close}\n{content.strip()}"
    else:
        if prompt_str.rstrip().endswith(think_open):
            comp_str = f"\n{think_close}\n{content.strip()}"
        else:
            comp_str = content.strip()

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    comp_ids = tokenizer.encode(comp_str, add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        comp_ids = comp_ids + [tokenizer.eos_token_id]

    full_ids = (prompt_ids + comp_ids)[:max_len]
    if len(prompt_ids) >= len(full_ids) - 8:
        return None
    return prompt_ids, full_ids


class UniversalSFTDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int, think_open: str, think_close: str):
        self.samples = []
        skipped = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                msgs = row.get("messages") or []
                user_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                asst_msg = next((m for m in msgs if m.get("role") == "assistant"), None)
                if not user_msg or not asst_msg:
                    skipped += 1
                    continue
                rendered = render_prompt_and_completion(
                    tokenizer,
                    user_msg,
                    asst_msg.get("reasoning_content", ""),
                    asst_msg.get("content", ""),
                    think_open,
                    think_close,
                    max_len,
                )
                if rendered is None:
                    skipped += 1
                    continue
                prompt_ids, full_ids = rendered
                labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
                self.samples.append({
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                })
        print(f"[SFT] Loaded {len(self.samples)} samples (skipped {skipped}), max_len={max_len}", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class UniversalDPODataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int, think_open: str, think_close: str):
        self.pairs = []
        skipped = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                ch = render_prompt_and_completion(
                    tokenizer, row["prompt"], row.get("chosen_reasoning", ""), row.get("chosen_content", ""),
                    think_open, think_close, max_len,
                )
                rj = render_prompt_and_completion(
                    tokenizer, row["prompt"], row.get("rejected_reasoning", ""), row.get("rejected_content", ""),
                    think_open, think_close, max_len,
                )
                if ch is None or rj is None:
                    skipped += 1
                    continue
                self.pairs.append({
                    "ch_ids": torch.tensor(ch[1], dtype=torch.long),
                    "ch_plen": len(ch[0]),
                    "rj_ids": torch.tensor(rj[1], dtype=torch.long),
                    "rj_plen": len(rj[0]),
                })
        print(f"[DPO] Loaded {len(self.pairs)} preference pairs (skipped {skipped})", flush=True)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def discover_attn_targets(model, freeze_last_frac: float) -> list[str]:
    """Auto-discover attention-only linear projections across HF transformer architectures."""
    layer_indices = set()
    candidates = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        low = name.lower()
        if any(ex in low for ex in EXCLUDE_HINTS):
            continue
        m = re.search(r"(?:layers|blocks|h)\.(\d+)\.", name)
        if not m:
            continue
        li = int(m.group(1))
        layer_indices.add(li)
        leaf = name.split(".")[-1]
        if leaf in ATTN_LEAF_NAMES and any(h in low for h in ATTN_PARENT_HINTS):
            candidates.append((li, name))

    if not candidates:
        raise RuntimeError("No attention linear projections discovered! Check model architecture.")

    n_layers = max(layer_indices) + 1
    cutoff = int(round(n_layers * (1.0 - freeze_last_frac)))
    selected = [name for li, name in candidates if li < cutoff]
    print(f"[LoRA] Discovered {n_layers} layers -> adapting layers 0..{cutoff - 1} (freezing {cutoff}..{n_layers - 1})", flush=True)
    print(f"[LoRA] Selected {len(selected)} attention modules; sample: {selected[:6]}", flush=True)
    return selected


def seq_logprob(model, input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Length-normalized mean log-probability over completion tokens (prevents length-bias blowup in CoT DPO)."""
    out = model(input_ids=input_ids)
    logits = out.logits[:, prompt_len - 1 : -1, :]
    targets = input_ids[:, prompt_len:]
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return tok_logp.mean()


def main():
    ap = argparse.ArgumentParser(description="Universal Cavemanify Attention-Only LoRA Trainer")
    ap.add_argument("--model-id", required=True, help="HF model ID (e.g. webbrain-one/WebBrain-RingLoop-16B-A1.4B)")
    ap.add_argument("--sft-data", required=True, help="Path to sft.jsonl from caveman_ablate.py")
    ap.add_argument("--dpo-data", default="", help="Optional path to dpo_pairs.jsonl for Stage 3b DPO")
    ap.add_argument("--out-dir", required=True, help="Output directory for PEFT LoRA adapter")
    ap.add_argument("--quant", choices=["4bit", "bf16"], default="4bit", help="Base model loading precision")
    ap.add_argument("--epochs", type=int, default=2, help="SFT epochs")
    ap.add_argument("--lr", type=float, default=2e-4, help="SFT learning rate")
    ap.add_argument("--dpo-epochs", type=int, default=1, help="DPO epochs (if --dpo-data given)")
    ap.add_argument("--dpo-lr", type=float, default=5e-5, help="DPO learning rate")
    ap.add_argument("--dpo-beta", type=float, default=0.1, help="DPO beta")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--freeze-last-frac", type=float, default=0.20, help="Fraction of top layers to keep frozen")
    ap.add_argument("--think-open", default="<think>")
    ap.add_argument("--think-close", default="</think>")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing (saves VRAM)")
    args = ap.parse_args()

    t0 = time.time()
    print(f"=== Universal Cavemanify Trainer: {args.model_id} ===", flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"trust_remote_code": True, "device_map": {"": 0}}
    if args.quant == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs)
    model.config.use_cache = False

    target_modules = discover_attn_targets(model, args.freeze_last_frac)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    if args.grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # --- Stage 3a: Attention-Only SFT ---
    sft_ds = UniversalSFTDataset(args.sft_data, tokenizer, args.max_len, args.think_open, args.think_close)
    if len(sft_ds) == 0:
        raise RuntimeError("No valid SFT samples loaded!")

    total_steps = max(1, math.ceil(len(sft_ds) / args.grad_accum) * args.epochs)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(2, int(total_steps * 0.08)), num_training_steps=total_steps
    )

    model.train()
    gstep = 0
    sft_losses = []
    for ep in range(args.epochs):
        loader = DataLoader(sft_ds, batch_size=1, shuffle=True)
        run_loss, n_acc = 0.0, 0
        ep_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(model.device)
            labels = batch["labels"].to(model.device)
            out = model(input_ids=input_ids, labels=labels)
            loss_val = out.loss.item()
            (out.loss / args.grad_accum).backward()
            del out, input_ids, labels
            run_loss += loss_val
            n_acc += 1
            if n_acc == args.grad_accum or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                gstep += 1
                avg_l = run_loss / max(1, n_acc)
                sft_losses.append(avg_l)
                print(
                    f"[SFT] ep={ep+1}/{args.epochs} step={gstep}/{total_steps} loss={avg_l:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-ep_t0:.1f}s",
                    flush=True,
                )
                run_loss, n_acc = 0.0, 0

    # Save intermediate SFT checkpoint before DPO
    out_dir = Path(args.out_dir)
    sft_ckpt = out_dir / "sft_ckpt"
    sft_ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(sft_ckpt)
    print(f"[SFT] Saved intermediate checkpoint to {sft_ckpt}", flush=True)

    # --- Stage 3b: Optional Zero-Extra-VRAM DPO (1x graph memory via exact chain-rule split) ---
    dpo_losses = []
    if args.dpo_data and Path(args.dpo_data).exists() and args.dpo_epochs > 0:
        dpo_ds = UniversalDPODataset(args.dpo_data, tokenizer, args.max_len, args.think_open, args.think_close)
        if len(dpo_ds) > 0:
            dpo_steps = max(1, math.ceil(len(dpo_ds) / args.grad_accum) * args.dpo_epochs)
            dpo_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.dpo_lr, weight_decay=0.01)
            dpo_sched = get_cosine_schedule_with_warmup(
                dpo_opt, num_warmup_steps=max(1, int(dpo_steps * 0.1)), num_training_steps=dpo_steps
            )
            dstep = 0
            for ep in range(args.dpo_epochs):
                loader = DataLoader(dpo_ds, batch_size=1, shuffle=True)
                run_loss, n_acc = 0.0, 0
                ep_t0 = time.time()
                dpo_opt.zero_grad(set_to_none=True)
                for step, batch in enumerate(loader):
                    ch_ids = batch["ch_ids"].to(model.device)
                    ch_plen = int(batch["ch_plen"].item())
                    rj_ids = batch["rj_ids"].to(model.device)
                    rj_plen = int(batch["rj_plen"].item())

                    with torch.no_grad():
                        with model.disable_adapter():
                            ref_ch = seq_logprob(model, ch_ids, ch_plen).item()
                            ref_rj = seq_logprob(model, rj_ids, rj_plen).item()
                        pi_ch_val = seq_logprob(model, ch_ids, ch_plen).item()
                        pi_rj_val = seq_logprob(model, rj_ids, rj_plen).item()

                    margin = args.dpo_beta * ((pi_ch_val - ref_ch) - (pi_rj_val - ref_rj))
                    loss_val = float(-F.logsigmoid(torch.tensor(margin)).item())
                    # Exact derivative: d(-log(sigmoid(m)))/d(pi_ch) = -beta * (1 - sigmoid(m))
                    grad_w = -args.dpo_beta * (1.0 - float(torch.sigmoid(torch.tensor(margin)).item())) / args.grad_accum

                    # Backward chosen, free graph, then backward rejected (1x VRAM)
                    pi_ch = seq_logprob(model, ch_ids, ch_plen)
                    (grad_w * pi_ch).backward()
                    del pi_ch, ch_ids

                    pi_rj = seq_logprob(model, rj_ids, rj_plen)
                    ((-grad_w) * pi_rj).backward()
                    del pi_rj, rj_ids

                    run_loss += loss_val
                    n_acc += 1
                    if n_acc == args.grad_accum or (step + 1) == len(loader):
                        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                        dpo_opt.step()
                        dpo_sched.step()
                        dpo_opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        dstep += 1
                        avg_l = run_loss / max(1, n_acc)
                        dpo_losses.append(avg_l)
                        print(
                            f"[DPO] ep={ep+1}/{args.dpo_epochs} step={dstep}/{dpo_steps} loss={avg_l:.4f} "
                            f"elapsed={time.time()-ep_t0:.1f}s",
                            flush=True,
                        )
                        run_loss, n_acc = 0.0, 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    summary = {
        "model_id": args.model_id,
        "quant": args.quant,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "freeze_last_frac": args.freeze_last_frac,
        "num_target_modules": len(target_modules),
        "sft_samples": len(sft_ds),
        "sft_final_loss": round(sft_losses[-1], 4) if sft_losses else None,
        "dpo_steps": len(dpo_losses),
        "dpo_final_loss": round(dpo_losses[-1], 4) if dpo_losses else None,
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== Saved Attention-Only LoRA to {out_dir} in {summary['wall_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

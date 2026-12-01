#!/usr/bin/env python3
"""
Stage 3: Deploy a trained attention-only Caveman LoRA onto any BC-250 GGUF.

Two modes:
  1) lora  - Convert HF PEFT adapter -> llama.cpp LoRA GGUF (~30-60 MB).
             Use at runtime with ANY quant (IQ2_M, IQ3_S, Q4_K_M):
               llama-server -m model.gguf --lora caveman-lora.gguf
               (or --lora-scaled caveman-lora.gguf:0.7 to dial caveman intensity)

  2) graft - Swap blk.*.attn_* tensors byte-for-byte from a merged donor GGUF
             into any pre-quantized GGUF (zero runtime LoRA overhead).
"""
import argparse
import subprocess
import sys
from pathlib import Path

GRAFT_SCRIPT = Path(__file__).resolve().parent / "graft_caveling_attn.py"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    p_lora = sub.add_parser("lora", help="Convert PEFT LoRA dir to llama.cpp LoRA GGUF")
    p_lora.add_argument("--llama-cpp", required=True, type=Path, help="Path to llama.cpp repo (e.g. ~/src/llama-mainline)")
    p_lora.add_argument("--base", required=True, help="HF base model ID or local dir (config/tokenizer)")
    p_lora.add_argument("--adapter", required=True, type=Path, help="PEFT adapter dir from 2_train_attn_lora.py")
    p_lora.add_argument("--out", required=True, type=Path, help="Output LoRA GGUF path")
    p_lora.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"])

    p_graft = sub.add_parser("graft", help="Byte-graft blk.*.attn_* from donor GGUF into target GGUF")
    p_graft.add_argument("--target", required=True, type=Path, help="Pre-quantized target GGUF (e.g. IQ2_M / Ora)")
    p_graft.add_argument("--donor", required=True, type=Path, help="Merged caveman donor GGUF (Q8_0/F16 attn)")
    p_graft.add_argument("--out", required=True, type=Path, help="Output hybrid GGUF path")

    args = ap.parse_args()

    if args.mode == "lora":
        conv = args.llama_cpp / "convert_lora_to_gguf.py"
        if not conv.exists():
            sys.exit(f"Not found: {conv}")
        cmd = [
            sys.executable, str(conv),
            "--base", args.base,
            "--outfile", str(args.out),
            "--outtype", args.outtype,
            str(args.adapter),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print(f"\nReady! Run on BC-250 with:\n  llama-server -m <your-quant.gguf> --lora {args.out}")
    else:
        cmd = [sys.executable, str(GRAFT_SCRIPT), str(args.target), str(args.donor), str(args.out)]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

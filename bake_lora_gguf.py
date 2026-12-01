#!/usr/bin/env python3
"""Consolidate (graft) a PEFT Attention-Only LoRA (adapter_model.safetensors) directly
into an existing quantized GGUF model, with arbitrary alpha scaling and optional Q8_0
upcasting for adapted attention tensors.

All non-adapted tensors (MoE experts, FFN, norms, embeddings, loop bridges) are copied
byte-for-byte untouched. Runs in ~15-30s on CPU without needing FP16 full-model re-quant.

Supports:
  - BailingMoeV2 / WebBrain-RingLoop (query_key_value -> attn_qkv, dense -> attn_output)
  - Standard Llama / Qwen / Gemma (q_proj -> attn_q, k_proj -> attn_k, v_proj -> attn_v, o_proj -> attn_output)
"""
import argparse
import json
import os
import re
import struct
import sys
import types
from pathlib import Path

import numpy as np

# Allow importing gguf from llama.cpp checkout without PyYAML
if "yaml" not in sys.modules:
    sys.modules["yaml"] = types.ModuleType("yaml")

for cand in (
    "/home/lucas/src/llama-mainline/gguf-py",
    os.path.expanduser("~/src/llama-mainline/gguf-py"),
):
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

import gguf
from gguf import quants

LEAF_TO_GGUF = {
    "query_key_value": "attn_qkv.weight",
    "qkv_proj": "attn_qkv.weight",
    "dense": "attn_output.weight",
    "o_proj": "attn_output.weight",
    "q_proj": "attn_q.weight",
    "k_proj": "attn_k.weight",
    "v_proj": "attn_v.weight",
}


def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    """Minimal pure-numpy safetensors reader (handles F32, F16, BF16)."""
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        tensors = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_offset + start)
            raw = f.read(end - start)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype} for {k}")
            tensors[k] = arr
    return tensors


def build_gguf_deltas(lora_dir: Path, alpha_mult: float) -> dict[str, np.ndarray]:
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = cfg["r"]
    lora_alpha = cfg["lora_alpha"]
    scale = (lora_alpha / r) * alpha_mult
    raw = load_safetensors_numpy(lora_dir / "adapter_model.safetensors")

    pairs = {}
    for k, arr in raw.items():
        m = re.search(r"layers\.(\d+)\..*\.([A-Za-z0-9_]+)\.(lora_[AB])\.weight$", k)
        if not m:
            continue
        li, leaf, ab = int(m.group(1)), m.group(2), m.group(3)
        gguf_suffix = LEAF_TO_GGUF.get(leaf)
        if not gguf_suffix:
            print(f"[warn] unmapped LoRA key: {k}")
            continue
        gguf_name = f"blk.{li}.{gguf_suffix}"
        pairs.setdefault(gguf_name, {})[ab] = arr

    deltas = {}
    for gname, d in sorted(pairs.items()):
        if "lora_A" not in d or "lora_B" not in d:
            continue
        # PyTorch Linear weight is (out_features, in_features); delta = scale * (B @ A)
        delta = (d["lora_B"] @ d["lora_A"]) * scale
        deltas[gname] = delta.astype(np.float32)
    print(f"Loaded {len(deltas)} LoRA attention deltas (r={r}, lora_alpha={lora_alpha}, alpha_mult={alpha_mult}, scale={scale:.3f})")
    return deltas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Input base GGUF path")
    ap.add_argument("--lora-dir", required=True, help="PEFT adapter directory (adapter_model.safetensors + adapter_config.json)")
    ap.add_argument("--out", required=True, help="Output consolidated GGUF path")
    ap.add_argument("--alpha", type=float, default=1.0, help="Extra LoRA strength multiplier (e.g., 1.0, 1.5, 2.0)")
    ap.add_argument("--upcast-q8", action="store_true", default=True, help="Store grafted attention tensors as Q8_0 (default: True)")
    ap.add_argument("--keep-type", action="store_true", help="Keep original quant type instead of Q8_0 upcast")
    args = ap.parse_args()

    deltas = build_gguf_deltas(Path(args.lora_dir), args.alpha)
    reader = gguf.GGUFReader(args.base, "r")
    arch = reader.get_field("general.architecture").contents()
    writer = gguf.GGUFWriter(args.out, arch)

    # Copy all KV metadata faithfully
    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        val_type = field.types[0]
        if val_type == gguf.GGUFValueType.ARRAY:
            elem_type = field.types[1]
            arr = field.contents()
            writer.add_array(k, arr)
        else:
            val = field.contents()
            add_fn = {
                gguf.GGUFValueType.UINT8: writer.add_uint8,
                gguf.GGUFValueType.INT8: writer.add_int8,
                gguf.GGUFValueType.UINT16: writer.add_uint16,
                gguf.GGUFValueType.INT16: writer.add_int16,
                gguf.GGUFValueType.UINT32: writer.add_uint32,
                gguf.GGUFValueType.INT32: writer.add_int32,
                gguf.GGUFValueType.FLOAT32: writer.add_float32,
                gguf.GGUFValueType.BOOL: writer.add_bool,
                gguf.GGUFValueType.STRING: writer.add_string,
                gguf.GGUFValueType.UINT64: writer.add_uint64,
                gguf.GGUFValueType.INT64: writer.add_int64,
                gguf.GGUFValueType.FLOAT64: writer.add_float64,
            }[val_type]
            add_fn(k, val)

    grafted = 0
    rel_l2s = []
    for t in reader.tensors:
        name = t.name
        if name in deltas:
            # Dequantize base tensor -> FP32; note gguf shape is (ne0, ne1) = (in, out) -> numpy (out, in)
            w = quants.dequantize(t.data, t.tensor_type).astype(np.float32)
            delta = deltas[name]
            if w.shape != delta.shape:
                if w.T.shape == delta.shape:
                    delta = delta.T
                else:
                    raise ValueError(f"Shape mismatch for {name}: gguf={w.shape}, delta={delta.shape}")
            base_norm = float(np.linalg.norm(w)) + 1e-12
            rel_l2 = float(np.linalg.norm(delta)) / base_norm
            rel_l2s.append(rel_l2)
            w_new = w + delta
            out_type = t.tensor_type if args.keep_type else gguf.GGMLQuantizationType.Q8_0
            qdata = quants.quantize(w_new, out_type)
            writer.add_tensor(name, qdata, raw_dtype=out_type)
            grafted += 1
        else:
            writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)

    print(f"Writing consolidated GGUF -> {args.out} (grafted {grafted}/{len(deltas)} tensors, mean rel L2={np.mean(rel_l2s)*100:.3f}%)")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()
    print(f"Done! Size: {os.path.getsize(args.out) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Create an alpha-interpolated Caveling-2-Mini-Ora-2.6bpw GGUF:
  W(alpha) = (1 - alpha) * W_base_attn + alpha * W_caveling_attn
placed into Inkling-2-Mini-Ora-2.6bpw.gguf's 7.97 GiB MoE skeleton.

alpha = 0.0 -> pure base Inkling-2-Mini attention (Q8_0/BF16)
alpha = 0.5 -> half-caveman
alpha = 1.0 -> full Caveling-2-Mini
alpha = 1.5 -> hyper-caveman
alpha = 2.0 -> extreme over-compression
"""
import argparse
import os
import struct
import sys
import types
import numpy as np

# Load gguf.quants without requiring PyYAML
sys.modules["yaml"] = types.ModuleType("yaml")
sys.path.insert(0, os.path.expanduser("~/src/llama-mainline/gguf-py"))
sys.path.insert(0, os.path.expanduser("~/bin"))

import gguf.quants as gq
from gguf.constants import GGMLQuantizationType as GT
from graft_caveling_attn import align_up, copy_chunk, parse_gguf, write_kv_val, write_str


def dequant_any(raw: bytes, ttype: int) -> np.ndarray:
    if ttype == 0:  # F32
        return np.frombuffer(raw, dtype=np.float32).copy()
    if ttype == 30:  # BF16
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).copy()
    arr = np.frombuffer(raw, dtype=np.uint8)
    return gq.dequantize(arr, GT(ttype)).astype(np.float32)


def quant_q8_0(x: np.ndarray) -> bytes:
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    d = amax / 127.0
    inv = np.where(d != 0, 1.0 / d, 0.0)
    qs = np.clip(np.rint(x * inv), -127, 127).astype(np.int8)
    d16 = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d16
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quant_bf16(x: np.ndarray) -> bytes:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ora-base", required=True)
    ap.add_argument("--attn-base", required=True)
    ap.add_argument("--attn-cav", required=True)
    ap.add_argument("--alpha", required=True, type=float)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ver, align, kvs, ora_t, ora_data = parse_gguf(args.ora_base)
    _, _, _, base_t, base_data = parse_gguf(args.attn_base)
    _, _, _, cav_t, cav_data = parse_gguf(args.attn_cav)
    bmap = {t["name"]: t for t in base_t}
    cmap = {t["name"]: t for t in cav_t}

    out_tensors = []
    cur_off = 0
    blended = 0

    for ot in ora_t:
        name = ot["name"]
        if ".attn_" in name and name in bmap and name in cmap:
            ct = cmap[name]
            out_tensors.append({
                "name": name, "dims": ct["dims"], "type": ct["type"],
                "offset": cur_off, "nbytes": ct["nbytes"],
                "mode": "blend",
                "base_t": bmap[name], "cav_t": ct,
            })
            blended += 1
            cur_off = align_up(cur_off + ct["nbytes"], align)
        else:
            out_tensors.append({
                "name": name, "dims": ot["dims"], "type": ot["type"],
                "offset": cur_off, "nbytes": ot["nbytes"],
                "mode": "ora", "src_off": ora_data + ot["offset"],
            })
            cur_off = align_up(cur_off + ot["nbytes"], align)

    new_kvs = []
    for k, vt, v in kvs:
        if k == "general.name" and vt == 8:
            v = f"Caveling-2-Mini-Ora-2.6bpw-a{args.alpha:.2f}"
        new_kvs.append((k, vt, v))

    print(f"Blending {blended} attn_* tensors at alpha={args.alpha:.2f} -> {args.out}")
    with open(args.ora_base, "rb") as fo_in, open(args.attn_base, "rb") as fb, open(args.attn_cav, "rb") as fc, open(args.out, "wb") as fout:
        fout.write(b"GGUF")
        fout.write(struct.pack("<IQQ", ver, len(out_tensors), len(new_kvs)))
        for k, vt, v in new_kvs:
            write_str(fout, k)
            fout.write(struct.pack("<I", vt))
            write_kv_val(fout, vt, v)
        for t in out_tensors:
            write_str(fout, t["name"])
            fout.write(struct.pack("<I", len(t["dims"])))
            fout.write(struct.pack(f"<{len(t['dims'])}Q", *t["dims"]))
            fout.write(struct.pack("<IQ", t["type"], t["offset"]))
        pad = align_up(fout.tell(), align) - fout.tell()
        if pad:
            fout.write(b"\x00" * pad)
        data_origin = fout.tell()

        for t in out_tensors:
            target_pos = data_origin + t["offset"]
            if fout.tell() < target_pos:
                fout.write(b"\x00" * (target_pos - fout.tell()))
            if t["mode"] == "ora":
                fo_in.seek(t["src_off"])
                copy_chunk(fo_in, fout, t["nbytes"])
            else:
                bt, ct = t["base_t"], t["cav_t"]
                if abs(args.alpha - 1.0) < 1e-6:
                    fc.seek(cav_data + ct["offset"])
                    copy_chunk(fc, fout, ct["nbytes"])
                elif bt["type"] == 0 and ct["type"] == 0 and args.alpha == 0.0:
                    fb.seek(base_data + bt["offset"])
                    copy_chunk(fb, fout, bt["nbytes"])
                else:
                    fb.seek(base_data + bt["offset"]); braw = fb.read(bt["nbytes"])
                    fc.seek(cav_data + ct["offset"]); craw = fc.read(ct["nbytes"])
                    bw = dequant_any(braw, bt["type"])
                    cw = dequant_any(craw, ct["type"])
                    w = bw + args.alpha * (cw - bw)
                    if ct["type"] == 0:
                        out_b = w.astype(np.float32).tobytes()
                    elif ct["type"] == 30:
                        out_b = quant_bf16(w)
                    elif ct["type"] == 8:
                        out_b = quant_q8_0(w)
                    else:
                        raise ValueError(f"Unsupported target type {ct['type']} on {t['name']}")
                    assert len(out_b) == ct["nbytes"], f"Size mismatch on {t['name']}: {len(out_b)} vs {ct['nbytes']}"
                    fout.write(out_b)

    print(f"Done! {args.out}: {os.path.getsize(args.out)/1024**3:.2f} GiB")


if __name__ == "__main__":
    main()

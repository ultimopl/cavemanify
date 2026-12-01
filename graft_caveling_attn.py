#!/usr/bin/env python3
"""
Graft Caveling-2-Mini's fine-tuned attention tensors (blk.*.attn_*) from a Caveling GGUF
into Inkling-2-Mini-Ora-2.6bpw.gguf byte-for-byte (zero requantization loss!).

Usage:
  python3 graft_caveling_attn.py <base_ora.gguf> <caveling_donor.gguf> <output.gguf>
"""
import os
import struct
import sys

GGML_TYPES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 39: (32, 17), 40: (64, 36),
}
KV_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def align_up(off: int, align: int) -> int:
    return (off + align - 1) // align * align


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def write_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def read_kv_val(f, vt: int):
    if vt in KV_FMTS:
        fmt = KV_FMTS[vt]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vt == 8:
        return read_str(f)
    if vt == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if et in KV_FMTS:
            fmt = KV_FMTS[et]
            raw = f.read(struct.calcsize(fmt) * n)
            return (et, raw, n)
        return (et, [read_kv_val(f, et) for _ in range(n)], n)
    raise ValueError(f"Unknown KV type {vt}")


def write_kv_val(f, vt: int, val):
    if vt in KV_FMTS:
        f.write(struct.pack(KV_FMTS[vt], val))
    elif vt == 8:
        write_str(f, val)
    elif vt == 9:
        et, data, n = val
        f.write(struct.pack("<IQ", et, n))
        if et in KV_FMTS:
            f.write(data)
        else:
            for item in data:
                write_kv_val(f, et, item)
    else:
        raise ValueError(f"Unknown KV type {vt}")


def parse_gguf(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Bad magic in {path}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kvs = []
        alignment = 32
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = read_kv_val(f, vt)
            if k == "general.alignment":
                alignment = int(v)
            kvs.append((k, vt, v))
        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})
        data_start = align_up(f.tell(), alignment)
        file_size = os.path.getsize(path)
        # Compute exact byte length per tensor from sorted offsets (works for ANY GGML type, even unknown!)
        by_off = sorted(tensors, key=lambda t: t["offset"])
        for i, t in enumerate(by_off):
            next_off = by_off[i + 1]["offset"] if i + 1 < len(by_off) else (file_size - data_start)
            # If type is known, compute exact nbytes; else use gap up to next tensor
            if t["type"] in GGML_TYPES:
                bs, ts = GGML_TYPES[t["type"]]
                ne = 1
                for d in t["dims"]:
                    ne *= d
                t["nbytes"] = (ne // bs) * ts
            else:
                t["nbytes"] = next_off - t["offset"]
        return ver, alignment, kvs, tensors, data_start


def copy_chunk(src_f, dst_f, nbytes: int):
    rem = nbytes
    while rem > 0:
        chunk = src_f.read(min(rem, 16 * 1024 * 1024))
        if not chunk:
            raise EOFError("Unexpected EOF")
        dst_f.write(chunk)
        rem -= len(chunk)


def main():
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <base_ora.gguf> <caveling_donor.gguf> <output.gguf>", file=sys.stderr)
        sys.exit(1)
    base_path, donor_path, out_path = sys.argv[1:4]

    ver, alignment, kvs, base_tensors, base_data = parse_gguf(base_path)
    _, _, _, donor_tensors, donor_data = parse_gguf(donor_path)
    donor_map = {t["name"]: t for t in donor_tensors}

    # Build output tensor plan: swap all blk.*.attn_* tensors from donor
    out_tensors = []
    cur_off = 0
    grafted = 0
    graft_bytes_old = 0
    graft_bytes_new = 0
    for bt in base_tensors:
        name = bt["name"]
        if ".attn_" in name and name in donor_map:
            dt = donor_map[name]
            assert bt["dims"] == dt["dims"], f"Shape mismatch on {name}: {bt['dims']} vs {dt['dims']}"
            out_tensors.append({
                "name": name, "dims": dt["dims"], "type": dt["type"],
                "offset": cur_off, "nbytes": dt["nbytes"],
                "src": "donor", "src_off": donor_data + dt["offset"],
            })
            grafted += 1
            graft_bytes_old += bt["nbytes"]
            graft_bytes_new += dt["nbytes"]
            cur_off = align_up(cur_off + dt["nbytes"], alignment)
        else:
            out_tensors.append({
                "name": name, "dims": bt["dims"], "type": bt["type"],
                "offset": cur_off, "nbytes": bt["nbytes"],
                "src": "base", "src_off": base_data + bt["offset"],
            })
            cur_off = align_up(cur_off + bt["nbytes"], alignment)

    # Update general.name metadata
    new_kvs = []
    for k, vt, v in kvs:
        if k == "general.name" and vt == 8:
            v = "Caveling-2-Mini-Ora-2.6bpw"
        new_kvs.append((k, vt, v))

    print(f"Grafting {grafted} attn_* tensors ({graft_bytes_old/1e6:.1f} MB -> {graft_bytes_new/1e6:.1f} MB)")
    print(f"Writing {out_path} ({len(out_tensors)} tensors)...")

    with open(base_path, "rb") as fb, open(donor_path, "rb") as fd, open(out_path, "wb") as fo:
        fo.write(b"GGUF")
        fo.write(struct.pack("<IQQ", ver, len(out_tensors), len(new_kvs)))
        for k, vt, v in new_kvs:
            write_str(fo, k)
            fo.write(struct.pack("<I", vt))
            write_kv_val(fo, vt, v)
        for t in out_tensors:
            write_str(fo, t["name"])
            fo.write(struct.pack("<I", len(t["dims"])))
            fo.write(struct.pack(f"<{len(t['dims'])}Q", *t["dims"]))
            fo.write(struct.pack("<IQ", t["type"], t["offset"]))
        pad = align_up(fo.tell(), alignment) - fo.tell()
        if pad:
            fo.write(b"\x00" * pad)
        data_origin = fo.tell()
        for t in out_tensors:
            target_pos = data_origin + t["offset"]
            if fo.tell() < target_pos:
                fo.write(b"\x00" * (target_pos - fo.tell()))
            sf = fd if t["src"] == "donor" else fb
            sf.seek(t["src_off"])
            copy_chunk(sf, fo, t["nbytes"])

    print(f"Done! {out_path}: {os.path.getsize(out_path)/1024**3:.2f} GiB")


if __name__ == "__main__":
    main()

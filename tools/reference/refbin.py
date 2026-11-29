"""Reader for the BPLR reference files written by bpl_reference (format in tools/reference/bpl_reference.cpp)."""
import struct

import numpy as np


def read_bplr(path):
    with open(path, "rb") as f:
        b = f.read()
    if b[:4] != b"BPLR":
        raise ValueError(f"{path}: not a BPLR file")
    version, n_vocab, n_prompt, n_gen, n_full, topk, flags = struct.unpack_from("<7I", b, 4)
    if version != 1:
        raise ValueError(f"{path}: unsupported version {version}")
    o = 32
    prompt = np.frombuffer(b, "<i4", n_prompt, o); o += 4 * n_prompt
    gen = np.frombuffer(b, "<i4", n_gen, o); o += 4 * n_gen
    rows = n_prompt + n_gen - 1
    top_ids = np.empty((rows, topk), np.int32)
    top_val = np.empty((rows, topk), np.float32)
    for r in range(rows):
        top_ids[r] = np.frombuffer(b, "<i4", topk, o); o += 4 * topk
        top_val[r] = np.frombuffer(b, "<f4", topk, o); o += 4 * topk
    n_full_rows = min(rows, n_prompt - 1 + n_full)
    full = np.frombuffer(b, "<f4", n_full_rows * n_vocab, o).reshape(n_full_rows, n_vocab); o += 4 * n_full_rows * n_vocab
    if o != len(b):
        raise ValueError(f"{path}: {len(b) - o} unexpected trailing bytes")
    return {"n_vocab": n_vocab, "prompt": prompt, "gen": gen, "top_ids": top_ids, "top_val": top_val, "full": full,
            "kv_f32": bool(flags & 1), "single_prefill": bool(flags & 2)}

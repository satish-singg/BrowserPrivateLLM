#!/usr/bin/env python3
"""Compare the engine's GGUF reader (a dump from tests/native/test_gguf.c) with the reference pipeline's
inventory.json (gguf-py): version, counts, every key's type and value (arrays by length and the SHA-256
of their contents, as the inventory records them), and every tensor's type, shape, absolute offset and size.

  check_gguf_reader.py LLAMA_CPP_DIR DUMP.tsv INVENTORY.json     exit code 1 on any difference
"""
import hashlib
import json
import struct
import sys

sys.path.insert(0, f"{sys.argv[1]}/gguf-py")
import gguf  # noqa: E402

dump, inv = sys.argv[2], json.load(open(sys.argv[3]))
meta, problems, seen = inv["metadata"], [], set()


def val(text, vt):
    name = gguf.GGUFValueType(vt).name
    if name == "STRING":
        return bytes.fromhex(text).decode("utf-8")
    if name == "BOOL":
        return text == "1"
    if name in ("FLOAT32", "FLOAT64"):
        return float(text)
    return int(text)


def same(a, b, vt):
    if gguf.GGUFValueType(vt).name == "FLOAT32":
        return struct.pack("<f", a) == struct.pack("<f", b)
    return a == b


tensors = {}
for line in open(dump, encoding="utf-8"):
    f = line.rstrip("\n").split("\t")
    if f[0] == "header":
        v, nt, nkv = int(f[1]), int(f[2]), int(f[3])
        for k, got in (("GGUF.version", v), ("GGUF.tensor_count", nt), ("GGUF.kv_count", nkv)):
            if meta[k]["value"] != got:
                problems.append(f"{k}: reader {got}, inventory {meta[k]['value']}")
    elif f[0] == "kv":
        key, vt, text = f[1], int(f[2]), f[3]
        seen.add(key)
        m = meta.get(key)
        if m is None:
            problems.append(f"{key}: not in the inventory"); continue
        if m["type"] != gguf.GGUFValueType(vt).name:
            problems.append(f"{key}: type {gguf.GGUFValueType(vt).name}, inventory {m['type']}"); continue
        got = val(text, vt)
        if not same(got, m["value"], vt):
            problems.append(f"{key}: {got!r}, inventory {m['value']!r}")
    elif f[0] == "arr":
        key, et, n = f[1], int(f[2]), int(f[3])
        seen.add(key)
        items = [val(x, et) for x in f[4].split(",")] if n else []
        m = meta.get(key)
        tname = f"array[{gguf.GGUFValueType(et).name}]"
        if m is None or m["type"] != tname or m["length"] != n:
            problems.append(f"{key}: {tname} of {n}, inventory {m and (m['type'], m['length'])}"); continue
        h = hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()
        if h != m["sha256"]:
            problems.append(f"{key}: contents differ from the inventory")
    elif f[0] == "tensor":
        tensors[f[1]] = {"type": gguf.GGMLQuantizationType(int(f[2])).name, "shape": [int(x) for x in f[3].split(",")],
                         "offset": int(f[4]), "bytes": int(f[5])}
missing = [k for k in meta if not k.startswith("GGUF.") and k not in seen]
if missing:
    problems.append(f"keys the reader did not report: {missing[:5]}")
want = {t["name"]: {k: t[k] for k in ("type", "shape", "offset", "bytes")} for t in inv["tensors"]}
if set(want) != set(tensors):
    problems.append(f"tensor names differ: {sorted(set(want) ^ set(tensors))[:5]}")
for name in sorted(set(want) & set(tensors)):
    if want[name] != tensors[name]:
        problems.append(f"{name}: reader {tensors[name]}, inventory {want[name]}")
print(f"gguf reader vs inventory ({inv['file']}): {len(seen)} keys, {len(tensors)} tensors, {len(problems)} difference(s)")
for p in problems[:10]:
    print("  " + p)
sys.exit(1 if problems else 0)

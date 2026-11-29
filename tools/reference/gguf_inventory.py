#!/usr/bin/env python3
"""Inventory of a GGUF file: header, every metadata key (arrays summarised with length, first items and a
SHA-256 of their contents) and every tensor (type, shape in ggml order, absolute offset, byte size).

Also checks what the engine's loader will rely on: GGUF version 2 or 3, general.alignment a positive
multiple of 8, unique tensor names, data offsets aligned and inside the file (checked as offset <= size
and bytes <= size - offset), no two tensors overlapping, byte sizes consistent with type and shape
(computed with Python integers, so a malformed shape cannot overflow). Exit code 1 if a check fails.

Usage: gguf_inventory.py LLAMA_CPP_DIR MODEL.gguf OUT.json
"""
import hashlib, json, math, os, sys

llama_dir, path, out = sys.argv[1:4]
sys.path.insert(0, f"{llama_dir}/gguf-py")
import numpy as np  # noqa: E402
import gguf  # noqa: E402

r = gguf.GGUFReader(path)
size = os.path.getsize(path)


def summarise(field):
    if field.types and field.types[0] == gguf.GGUFValueType.ARRAY:
        items = [field.contents(i) for i in range(len(field.data))] if field.data != [-1] else []
        h = hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()
        return {"type": f"array[{field.types[-1].name}]", "length": len(items), "first": items[:8], "sha256": h}
    v = field.contents()
    if isinstance(v, (np.generic,)):
        v = v.item()
    return {"type": field.types[0].name if field.types else "?", "value": v}


meta = {k: summarise(f) for k, f in r.fields.items()}
problems = []
version = meta.get("GGUF.version", {}).get("value")
if version not in (2, 3):
    problems.append(f"GGUF version {version} is not 2 or 3")
align = meta.get("general.alignment", {}).get("value", 32)
if not isinstance(align, int) or align <= 0 or align % 8:
    problems.append(f"general.alignment {align!r} is not a positive multiple of 8")
    align = 32
names = [t.name for t in r.tensors]
for n in sorted({n for n in names if names.count(n) > 1}):
    problems.append(f"tensor name {n} appears more than once")
tensors = []
for t in r.tensors:
    bs, ts = gguf.GGML_QUANT_SIZES[t.tensor_type]
    ne = [int(x) for x in t.shape]
    expect = math.prod(ne) // bs * ts
    if ne[0] % bs:
        problems.append(f"{t.name}: first dimension {ne[0]} is not a multiple of the {t.tensor_type.name} block size {bs}")
    if t.n_bytes != expect:
        problems.append(f"{t.name}: {t.n_bytes} bytes, expected {expect} for {t.tensor_type.name} {ne}")
    if t.data_offset % align:
        problems.append(f"{t.name}: offset {t.data_offset} not aligned to {align}")
    if not (t.data_offset <= size and t.n_bytes <= size - t.data_offset):
        problems.append(f"{t.name}: ends at {t.data_offset + t.n_bytes}, past the end of the file ({size})")
    tensors.append({"name": t.name, "type": t.tensor_type.name, "shape": ne, "offset": int(t.data_offset), "bytes": int(t.n_bytes)})
spans = sorted((t["offset"], t["offset"] + t["bytes"], t["name"]) for t in tensors)
for (a0, a1, an), (b0, b1, bn) in zip(spans, spans[1:]):
    if b0 < a1:
        problems.append(f"{an} and {bn} overlap")
types = {}
for t in tensors:
    types[t["type"]] = types.get(t["type"], 0) + t["bytes"]
inv = {"file": os.path.basename(path), "size": size, "alignment": align, "tensor_count": len(tensors),
       "bytes_by_type": types, "tied_output": not any(t["name"] == "output.weight" for t in tensors),
       "problems": problems, "metadata": meta, "tensors": tensors}
with open(out, "w") as f:
    json.dump(inv, f, indent=1, ensure_ascii=False, default=str)
print(f"{os.path.basename(path)}: GGUF v{meta['GGUF.version']['value']}, {len(tensors)} tensors, {len(meta)} keys, "
      f"bytes by type {types}, {'tied' if inv['tied_output'] else 'separate'} output head, {len(problems)} problem(s)")
for p in problems:
    print("  PROBLEM", p)
sys.exit(1 if problems else 0)

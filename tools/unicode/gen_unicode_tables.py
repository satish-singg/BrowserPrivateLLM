#!/usr/bin/env python3
"""Generate engine/tokenizer/unicode_tables.h: the Unicode data the tokenizer needs, as the Hugging Face
tokenizer that serves as the oracle (the pinned `tokenizers` library) uses it.

  gen_unicode_tables.py OUT.h

The oracle takes its character classes and its normalisation data from two different Unicode versions:
its regular-expression engine (Oniguruma) classifies code points by Unicode 16.0, and its NFC normaliser
(the Rust unicode-normalization crate) uses Unicode 15.1 data without the decomposition of U+11938. So
the classes come from unicodedata2 16.0.0 and the normalisation data from unicodedata2 15.1.0, minus every
mapping the oracle's own NFD does not apply and every combining class the oracle does not have (its
normaliser treats combining marks newer than its data as class 0; a probe finds them); both packages
are installed into .tools/ on first use. The
tables are checked against the oracle before anything is written:

  * letters (\\p{L}), numbers (\\p{N}) and whitespace (\\s) for every code point;
  * NFC of every single code point, of every composition pair, and of 20,000 random mark sequences,
    computed with these tables by a Python copy of the C algorithm, against the oracle's NFC normaliser.

Tables (all sorted, searched by binary search):
  cat runs        [first, last, class] for class L = 1, N = 2, whitespace = 3 (other code points: 0)
  ccc runs        [first, last, canonical combining class] for nonzero classes
  decompositions  full canonical decomposition (applied recursively) of every code point that has one,
                  except Hangul syllables, which are decomposed algorithmically
  compositions    primary composites: (first, second) -> composite, without composition exclusions
"""
import glob
import importlib.util
import os
import random
import subprocess
import sys

CLASS_VERSION, NORM_VERSION = "16.0.0", "15.1.0"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def unicodedata2(version):
    """unicodedata2 at the given version, from .tools/unicodedata2-<version>/ (installed on first use)."""
    target = os.path.join(ROOT, ".tools", f"unicodedata2-{version}")
    found = glob.glob(os.path.join(target, "unicodedata2*.so")) + glob.glob(os.path.join(target, "unicodedata2*.pyd"))
    if not found:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", target, f"unicodedata2=={version}"], check=True)
        found = glob.glob(os.path.join(target, "unicodedata2*.so")) + glob.glob(os.path.join(target, "unicodedata2*.pyd"))
    spec = importlib.util.spec_from_file_location("unicodedata2", found[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.unidata_version != version:
        sys.exit(f"{found[0]} has Unicode {mod.unidata_version}, need {version}")
    return mod


ud = unicodedata2(CLASS_VERSION)      # character classes
un = unicodedata2(NORM_VERSION)       # normalisation data
from tokenizers import Regex, normalizers, pre_tokenizers  # noqa: E402

CPS = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
SBASE, LBASE, VBASE, TBASE, LCOUNT, VCOUNT, TCOUNT = 0xAC00, 0x1100, 0x1161, 0x11A7, 19, 21, 28
NCOUNT, SCOUNT = VCOUNT * TCOUNT, LCOUNT * VCOUNT * TCOUNT
WHITESPACE = [0x9, 0xA, 0xB, 0xC, 0xD, 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]


def is_hangul(c):
    return SBASE <= c < SBASE + SCOUNT


def cls(c):
    if c in WS:
        return 3
    k = ud.category(chr(c))[0]
    return 1 if k == "L" else 2 if k == "N" else 0


ORACLE_NFD = normalizers.NFD()


def canon_map(c):
    """Single-level canonical decomposition mapping, or None (also when the oracle does not apply it)."""
    d = un.decomposition(chr(c))
    if d and not d.startswith("<") and ORACLE_NFD.normalize_str(chr(c)) == chr(c):
        return None
    if not d or d.startswith("<"):
        return None
    return [int(x, 16) for x in d.split()]


def full_decomp(c):
    m = canon_map(c)
    if m is None:
        return [c]
    out = []
    for x in m:
        out += full_decomp(x)
    return out


WS = set(WHITESPACE)

# ---- oracle check of the character classes
text = "".join(map(chr, CPS))
for pat, k in ((r"\p{L}", 1), (r"\p{N}", 2), (r"\s", 3)):
    keep = set()
    for _, (a, b) in pre_tokenizers.Split(Regex(pat), behavior="removed").pre_tokenize_str(text):
        keep.update(range(a, b))
    oracle = {CPS[i] for i in range(len(CPS)) if i not in keep}
    ours = {c for c in CPS if cls(c) == k}
    if oracle != ours:
        bad = sorted(oracle ^ ours)
        sys.exit(f"class {pat}: {len(bad)} code points differ from the oracle, e.g. {[hex(x) for x in bad[:8]]}")
print(f"classes: L, N and whitespace agree with the oracle on all {len(CPS)} code points")

# ---- tables
def runs(values):
    out, start, prev, val = [], None, None, None
    for c in CPS + [0x110000]:
        v = values(c) if c < 0x110000 else 0
        if start is not None and (v != val or c != prev + 1):
            out.append((start, prev, val)); start = None
        if v and start is None:
            start, val = c, v
        prev = c
    return out


cat_runs = runs(cls)
ORACLE_NFC = normalizers.NFC()


def oracle_knows_ccc(c):
    """Whether the oracle's normaliser has code point c's (nonzero) combining class. A class never changes
    once assigned, so the oracle has either this class or none (0); a probe against a mark of another
    class tells which: the oracle swaps the two marks only if it knows both classes."""
    k = un.combining(chr(c))
    probe = "a" + chr(c) + "\u0334" if k > 1 else "a\u0301" + chr(c)     # U+0334: class 1, U+0301: class 230
    return ORACLE_NFC.normalize_str(probe) != probe


known_ccc = {c for c in CPS if un.combining(chr(c)) and oracle_knows_ccc(c)}
unknown_ccc = sorted(c for c in CPS if un.combining(chr(c)) and c not in known_ccc)
print(f"combining classes: the oracle knows {len(known_ccc)}; {len(unknown_ccc)} marks of Unicode {NORM_VERSION} count as class 0")
ccc_runs = runs(lambda c: un.combining(chr(c)) if c in known_ccc else 0)
decomp = {c: full_decomp(c) for c in CPS if not is_hangul(c) and canon_map(c) is not None}
comps = {}
for c in CPS:
    m = canon_map(c)
    if m is not None and len(m) == 2 and un.normalize("NFC", chr(c)) == chr(c):
        comps[(m[0], m[1])] = c
max_dlen = max(len(v) for v in decomp.values())
u8 = lambda s: len("".join(map(chr, s)).encode())  # noqa: E731
byte_ratio = max(max(u8(v) / u8([c]) for c, v in decomp.items()), 3.0)   # Hangul: 3 bytes -> 3 x 3 bytes
for (a, b), c in comps.items():
    assert u8([c]) <= u8([a, b]), "a composite is longer in UTF-8 than its parts"
assert byte_ratio <= 3.0, byte_ratio
# code points after decomposition per input UTF-8 byte (U+01D5: 2 bytes -> 3 code points)
cp_ratio = max(len(v) / u8([c]) for c, v in decomp.items())
assert cp_ratio <= 2.0, cp_ratio


# ---- Python copy of the C NFC (engine/tokenizer/tokenizer.c), checked against the oracle
def ccc_of(c):
    lo, hi = 0, len(ccc_runs)
    while lo < hi:
        mid = (lo + hi) // 2
        if ccc_runs[mid][1] < c:
            lo = mid + 1
        else:
            hi = mid
    return ccc_runs[lo][2] if lo < len(ccc_runs) and ccc_runs[lo][0] <= c else 0


def nfc(s):
    d = []
    for ch in s:
        c = ord(ch)
        if is_hangul(c):
            si = c - SBASE
            d += [LBASE + si // NCOUNT, VBASE + (si % NCOUNT) // TCOUNT] + ([TBASE + si % TCOUNT] if si % TCOUNT else [])
        else:
            d += decomp.get(c, [c])
    i = 0   # canonical ordering: stable sort of each run of nonzero classes
    while i < len(d):
        if ccc_of(d[i]) == 0:
            i += 1; continue
        j = i
        while j < len(d) and ccc_of(d[j]) != 0:
            j += 1
        d[i:j] = sorted(d[i:j], key=ccc_of)
        i = j
    out, starter, last_cc = [], -1, 0   # canonical composition
    for c in d:
        cc = ccc_of(c)
        if starter >= 0 and (last_cc < cc or (last_cc == 0 and len(out) - 1 == starter)):
            s = out[starter]
            comp = None
            if LBASE <= s < LBASE + LCOUNT and VBASE <= c < VBASE + VCOUNT:
                comp = SBASE + ((s - LBASE) * VCOUNT + (c - VBASE)) * TCOUNT
            elif is_hangul(s) and (s - SBASE) % TCOUNT == 0 and TBASE < c < TBASE + TCOUNT:
                comp = s + (c - TBASE)
            else:
                comp = comps.get((s, c))
            if comp is not None:
                out[starter] = comp
                continue
        if cc == 0:
            starter = len(out)
        last_cc = cc
        out.append(c)
    return "".join(map(chr, out))


oracle_nfc = normalizers.NFC()
cases = [chr(c) for c in CPS] + [chr(a) + chr(b) for (a, b) in comps] + ["각", "각", "가"]
rng = random.Random(1)
marks = [c for c in CPS if ccc_of(c)]
bases = [ord(x) for x in "aAeEoOuUiIcCnNsSyYwWzZ"] + [a for a, _ in comps][:400]
for _ in range(20000):
    cases.append("".join(chr(rng.choice(bases if rng.random() < 0.4 else marks)) for _ in range(rng.randint(1, 6))))
bad = [t for t in cases if nfc(t) != oracle_nfc.normalize_str(t)]
if bad:
    sys.exit(f"NFC: {len(bad)} of {len(cases)} cases differ from the oracle, e.g. {[t.encode('unicode_escape') for t in bad[:5]]}")
print(f"NFC: {len(cases)} cases agree with the oracle")

# ---- write the header
pool, dec_rows = [], []
for c in sorted(decomp):
    v = decomp[c]
    dec_rows.append((c, len(pool), len(v)))
    pool += v
assert len(pool) < 1 << 16 and max_dlen < 8


def arr(ctype, name, items, per=8):
    lines = [", ".join(items[i:i + per]) for i in range(0, len(items), per)]
    return f"static const {ctype} {name}[{len(items)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


out = [f"""// unicode_tables.h - generated by tools/unicode/gen_unicode_tables.py: character classes from Unicode
// {CLASS_VERSION}, normalisation from Unicode {NORM_VERSION} limited to the mappings and combining classes
// the oracle tokenizer applies (checked against it). Do not edit.
#ifndef BPL_UNICODE_TABLES_H
#define BPL_UNICODE_TABLES_H
#include <stdint.h>

#define BPL_UNICODE_CLASS_VERSION "{CLASS_VERSION}"
#define BPL_UNICODE_NORM_VERSION "{NORM_VERSION}"
#define BPL_UCLS_OTHER 0
#define BPL_UCLS_LETTER 1
#define BPL_UCLS_NUMBER 2
#define BPL_UCLS_SPACE 3
#define BPL_MAX_DECOMP {max_dlen}          // longest full canonical decomposition, in code points
#define BPL_NFC_BYTE_RATIO 3               // NFC output is at most this many times the input, in UTF-8 bytes
#define BPL_NFC_CP_PER_BYTE 2              // decomposed code points per input UTF-8 byte, at most

// Runs are parallel arrays (first, last, value), sorted and disjoint. Decompositions: bpl_udec_ref[i] =
// offset into bpl_udec_pool << 3 | length. Compositions: key = first << 21 | second.
"""]
out.append(arr("uint32_t", "bpl_ucat_first", [f"0x{a:X}" for a, _, _ in cat_runs]))
out.append(arr("uint32_t", "bpl_ucat_last", [f"0x{b:X}" for _, b, _ in cat_runs]))
out.append(arr("uint8_t", "bpl_ucat_class", [str(v) for _, _, v in cat_runs], 24))
out.append(arr("uint32_t", "bpl_uccc_first", [f"0x{a:X}" for a, _, _ in ccc_runs]))
out.append(arr("uint32_t", "bpl_uccc_last", [f"0x{b:X}" for _, b, _ in ccc_runs]))
out.append(arr("uint8_t", "bpl_uccc_class", [str(v) for _, _, v in ccc_runs], 24))
out.append(arr("uint32_t", "bpl_udec_cp", [f"0x{c:X}" for c, _, _ in dec_rows]))
out.append(arr("uint32_t", "bpl_udec_ref", [f"0x{(o << 3) | n:X}" for _, o, n in dec_rows]) )
out.append(arr("uint32_t", "bpl_udec_pool", [f"0x{c:X}" for c in pool]))
ck = sorted(comps)
out.append(arr("uint64_t", "bpl_ucomp_key", [f"0x{(a << 21) | b:X}ull" for a, b in ck], 4))
out.append(arr("uint32_t", "bpl_ucomp_val", [f"0x{comps[k]:X}" for k in ck]))
out.append("\n#endif\n")
open(sys.argv[1], "w").write("".join(out))
print(f"wrote {sys.argv[1]}: {len(cat_runs)} class runs, {len(ccc_runs)} ccc runs, {len(dec_rows)} decompositions "
      f"({len(pool)} code points), {len(comps)} compositions")

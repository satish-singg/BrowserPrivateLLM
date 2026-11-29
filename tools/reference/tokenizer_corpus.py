#!/usr/bin/env python3
"""Deterministic tokenizer test corpus (>= 2,000 strings) and its expected token ids.

  tokenizer_corpus.py corpus OUT.tsv                      write the corpus as bpl_reference input
  tokenizer_corpus.py oracle CORPUS.tsv TOKENIZER.json OUT.tsv   ids from the Hugging Face tokenizers library
  tokenizer_corpus.py compare CORPUS.tsv EXPECTED.tsv OTHER.tsv OTHER_NFC.tsv OUT.jsonl REPORT.json
                                                          join corpus and expected ids into the engine's
                                                          fixture, and report where OTHER disagrees.
                                                          A disagreement is explained (normalisation) when
                                                          OTHER on the NFC-normalised text (OTHER_NFC)
                                                          gives the expected ids; exit code 1 if any
                                                          disagreement is unexplained

Corpus lines: name <TAB> parse_special <TAB> add_special <TAB> hex(UTF-8). parse_special=1 means special
token text such as <|im_start|> becomes the special token; 0 means it is tokenized as ordinary text.
add_special is always 0: chat formatting is spelled out in the text.

Categories: English prose, contractions and case, numbers, whitespace runs, punctuation, code, scripts
(CJK, Devanagari, Tamil, Arabic, Hebrew, Cyrillic, Greek, Thai), emoji (skin tones, ZWJ sequences, flags,
keycaps), combining marks and NFC/NFD pairs, zero-width and bidirectional controls, special-token text
with and without special parsing, URLs and paths, mixed-language lines, random code points, and long
inputs up to 60,000 characters.
"""
import json, random, sys, unicodedata

WORDS = ("the of and to in is was for that with as on by at from his her they this have had not are but "
         "which be one all were when we there can an your what said each she do how their if will up other "
         "about out many then them these so some would make like into time has look two more write go see "
         "number no way could people my than first water been call who oil its now find long down day did get "
         "come made may part browser private model token engine memory kernel thread quantise inference").split()
SCRIPTS = {
    "han": (0x4E00, 0x9FFF), "hiragana": (0x3041, 0x3096), "katakana": (0x30A1, 0x30FA), "hangul": (0xAC00, 0xD7A3),
    "devanagari": (0x0905, 0x0939), "tamil": (0x0B85, 0x0BB9), "arabic": (0x0621, 0x064A), "hebrew": (0x05D0, 0x05EA),
    "cyrillic": (0x0410, 0x044F), "greek": (0x0391, 0x03C9), "thai": (0x0E01, 0x0E2E),
}
SENTENCES = ["我们在浏览器里运行语言模型。", "これはテストです。", "한국어 문장입니다.", "यह एक परीक्षण वाक्य है।",
             "இது ஒரு சோதனை.", "هذه جملة اختبار.", "זהו משפט בדיקה.", "Это тестовое предложение.",
             "Αυτή είναι μια δοκιμή.", "นี่คือการทดสอบ", "Ünïcödé façade naïve café résumé", "Straße Größe Übermaß"]
CODE = ['def f(x):\n    return x * 2\n', 'for (int i = 0; i < n; i++) { s += a[i]; }', '{"key": [1, 2.5, null, true]}',
        '<div class="a">hi</div>', 'SELECT id, name FROM users WHERE id = 42;', 'git -c push.negotiate=true push',
        'const xs = arr.map((v) => v ** 2);', '#include <stdio.h>\nint main(void){puts("ok");}', '    \tindented\n\n\n',
        'x = [i for i in range(10) if i % 2]', 'fn main() { println!("{}", 1 + 1); }', 'if [[ -f "$f" ]]; then echo ok; fi']
EMOJI = ["😀", "👍🏽", "👨‍👩‍👧‍👦", "🏳️‍🌈", "🇮🇳", "🇺🇸", "1️⃣", "❤️", "🧑🏿‍💻", "🫠", "👩🏻‍❤️‍💋‍👨🏼", "☕"]
SPECIAL = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]


def build():
    R = random.Random(20261129)
    out = []

    def add(cat, text, parse_special=1):
        out.append((f"{cat}_{sum(1 for o in out if o[0].startswith(cat + '_')):04d}", parse_special, text))

    for _ in range(300):
        s = " ".join(R.choice(WORDS) for _ in range(R.randint(1, 25)))
        add("english", (s[0].upper() + s[1:] + R.choice([".", "?", "!", "", "..."])) if s else s)
    for w in ["I'm", "you're", "it's", "DON'T", "they'll", "we've", "he'd", "Can't", "O'Neill", "rock'n'roll", "'quoted'", "''"]:
        for form in (w, w.upper(), w.lower(), " " + w, w + "s"):
            add("contraction", form)
    for _ in range(40):
        add("case", "".join(R.choice([c.upper(), c.lower()]) for c in R.choice(WORDS) * R.randint(1, 3)))
    for _ in range(200):
        k = R.randint(0, 5)
        add("number", [str(R.randint(0, 10 ** R.randint(1, 18))), f"{R.uniform(-1e6, 1e6):.{R.randint(0, 8)}f}",
                       f"{R.randint(1, 31):02d}/{R.randint(1, 12):02d}/{R.randint(1900, 2100)}", f"{R.randint(0, 10**9):,}",
                       f"+91 {R.randint(10**9, 10**10 - 1)}", f"v{R.randint(0, 9)}.{R.randint(0, 99)}.{R.randint(0, 999)}"][k])
    for _ in range(200):
        parts = [R.choice([" ", "  ", "\t", "\n", "\r\n", "\n\n", "\u00a0", "\u3000", "x", "ab", "."]) * R.randint(1, 20) for _ in range(R.randint(1, 6))]
        add("whitespace", "".join(parts))
    for ws in [" ", "\n", "\t", "  \n", " \t \n "]:
        add("whitespace_only", ws * 3)
    for _ in range(150):
        add("punct", "".join(R.choice("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~…—–“”‘’«»¿¡§¶•") for _ in range(R.randint(1, 30))))
    for _ in range(200):
        c = R.choice(CODE)
        add("code", R.choice([c, c * 2, c.replace("    ", "\t"), c.upper(), " " + c]))
    for name, (a, b) in SCRIPTS.items():
        for _ in range(30):
            add("script_" + name, "".join(chr(R.randint(a, b)) for _ in range(R.randint(1, 40))))
    for s in SENTENCES:
        for form in (s, s * 3, " " + s, s + "\n"):
            add("sentence", form)
    for _ in range(150):
        add("emoji", "".join(R.choice(EMOJI + [" ", "a", "!"]) for _ in range(R.randint(1, 12))))
    for _ in range(50):
        w = R.choice(SENTENCES + ["é", "Å", "ñ", "ệ", "ﬁ", "Ω", "ẞ", "K"])
        add("nfc", unicodedata.normalize("NFC", w))
        add("nfd", unicodedata.normalize("NFD", w))
    for _ in range(50):
        z = R.choice(["\u200b", "\u200c", "\u200d", "\ufeff", "\u200e", "\u200f", "\u202e", "\u2066", "\u00ad"])
        add("zero_width", z.join(R.choice(WORDS) for _ in range(R.randint(1, 6))))
    for _ in range(60):
        t = "".join(R.choice(SPECIAL + [" hi ", "user\n", "\n", "text", "<|im_sta", "|>", "<think", "<<|im_end|>>"]) for _ in range(R.randint(1, 8)))
        add("special_parsed", t, 1)
        add("special_text", t, 0)
    add("chat", "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", 1)
    for _ in range(50):
        add("url", R.choice([f"https://example.com/{R.choice(WORDS)}?q={R.randint(0, 999)}&x=y#frag",
                             f"/home/{R.choice(WORDS)}/{R.choice(WORDS)}.gguf", f"C:\\Users\\{R.choice(WORDS)}\\file.txt",
                             f"{R.choice(WORDS)}.{R.choice(WORDS)}@mail.example.org"]))
    for _ in range(50):
        add("mixed", " ".join(R.choice(WORDS + SENTENCES + EMOJI + ["123", "x86_64"]) for _ in range(R.randint(2, 10))))
    for _ in range(150):
        cps = []
        while len(cps) < R.randint(1, 20):
            c = R.randint(0x20, 0x2FFFF)
            if not 0xD800 <= c <= 0xDFFF:
                cps.append(chr(c))
        add("random_cp", "".join(cps))
    add("long", "a" * 20000)
    add("long", " " * 20000)
    add("long", "\n" * 5000)
    add("long", "1234567890" * 3000)
    add("long", "".join(R.choice(WORDS) + " " for _ in range(10000))[:60000])
    add("long", "".join(R.choice(SENTENCES) for _ in range(1000)))
    add("long", "".join(R.choice(EMOJI) for _ in range(5000)))
    add("long", "".join(R.choice(CODE) for _ in range(800)))
    add("empty", "")
    return out


def write_tsv(path, rows):
    with open(path, "w") as f:
        for name, ps, text in rows:
            f.write(f"{name}\t{ps}\t0\t{text.encode('utf-8').hex()}\n")


def read_corpus(path):
    rows = []
    for line in open(path):
        name, ps, _, hx = (line.rstrip("\n").split("\t") + [""])[:4]
        rows.append((name, int(ps), bytes.fromhex(hx).decode("utf-8")))
    return rows


def read_ids(path):
    out = {}
    for line in open(path):
        name, ids = (line.rstrip("\n").split("\t") + [""])[:2]
        out[name] = [int(x) for x in ids.split(",") if x]
    return out


def main():
    mode = sys.argv[1]
    if mode == "corpus":
        rows = build()
        write_tsv(sys.argv[2], rows)
        print(f"corpus: {len(rows)} strings, {sum(len(t) for _, _, t in rows)} characters")
    elif mode == "oracle":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(sys.argv[3])
        with open(sys.argv[4], "w") as f:
            for name, ps, text in read_corpus(sys.argv[2]):
                tok.encode_special_tokens = not ps
                ids = tok.encode(text, add_special_tokens=False).ids
                f.write(f"{name}\t{','.join(map(str, ids))}\n")
        print(f"oracle: ids written to {sys.argv[4]}")
    elif mode == "compare":
        corpus, exp, other, other_nfc = read_corpus(sys.argv[2]), read_ids(sys.argv[3]), read_ids(sys.argv[4]), read_ids(sys.argv[5])
        explained, unexplained = [], []
        with open(sys.argv[6], "w") as f:
            for name, ps, text in corpus:
                f.write(json.dumps({"name": name, "parse_special": bool(ps), "text": text, "ids": exp[name]}, ensure_ascii=True) + "\n")
                if other.get(name) != exp[name]:
                    e = {"name": name, "text": text[:200], "expected": exp[name][:64], "other": (other.get(name) or [])[:64]}
                    (explained if other_nfc.get(name) == exp[name] else unexplained).append(e)

        def by_cat(lst):
            cats = {}
            for b in lst:
                c = b["name"].rsplit("_", 1)[0]
                cats[c] = cats.get(c, 0) + 1
            return cats
        rep = {"strings": len(corpus), "disagreements": len(explained) + len(unexplained),
               "explained_by_nfc_normalisation": len(explained), "explained_by_category": by_cat(explained),
               "unexplained": len(unexplained), "unexplained_by_category": by_cat(unexplained),
               "policy": "Hugging Face ids are expected; a llama.cpp disagreement is explained when llama.cpp gives the expected ids "
                         "for the NFC-normalised text (the Hugging Face tokenizer normalises to NFC, llama.cpp does not); "
                         "an unexplained disagreement fails the reference build",
               "examples_unexplained": unexplained[:50], "examples_explained": explained[:20]}
        json.dump(rep, open(sys.argv[7], "w"), indent=1, ensure_ascii=False)
        print(f"compare: {len(corpus)} strings, {len(explained)} disagreement(s) explained by NFC normalisation "
              f"{json.dumps(by_cat(explained))}, {len(unexplained)} unexplained {json.dumps(by_cat(unexplained))}")
        if unexplained:
            raise SystemExit(1)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

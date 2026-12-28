"""The word list behind the per-word flag: a read Persian word that is not in it is marked unsure.

    python -m khatkhan.lexicon build OUT_DIR     # from KHATKHAN_DATA/text/wiki/fa-00001.parquet -> OUT_DIR/lexicon.txt.gz

Why a word list and not the reader's own scores: k1 is confidently wrong. On PersianML's printed pages 20.6 % of the
words on lines it is sure of are wrong, and no rule built from its character scores (weakest character, the three
weakest, geometric mean, near-missed characters, margins) beat the plain mean (2026-11-26). Misreads mostly make
words that do not exist. Flagging words seen fewer than 3 times in one Persian Wikipedia shard, on top of the line
flag, caught 65.5 % of the wrong words instead of 47 %, for 26.9 % of words flagged instead of 20.0 %; on the Reza2kn
lines 74 % instead of 51 %.

The list is made from Wikipedia text (CC BY-SA 4.0) and is shipped beside the model, not in this repository.
"""
from __future__ import annotations

import gzip
import re
import sys
from collections import Counter
from pathlib import Path

MIN_COUNT = 3
# A lone letter is unsure, except «و». On PersianML k5c read 193 lone letters other than «و» and 30 were on the page;
# 16 wrong ones sat on sure lines, silent, like a headline's «ن» read twice where two boxes overlapped.
# Lone «و» was right 842 times in 853 (2026-12-14).
LONE_OK = {"و"}
_FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "‌": None})
_WORD = re.compile(r"[؀-ۿ‌]+")
_DIGIT = re.compile(r"[٠-٩۰-۹]")
_MARKS = re.compile(r"[ً-ٰٟۖ-ۭـ]")


def norm(w: str) -> str:
    return _MARKS.sub("", w.translate(_FOLD))


def build(out_dir: Path):
    import pyarrow.parquet as pq
    from khatkhan import paths
    c = Counter()
    for t in pq.read_table(paths.sub("text", "wiki", "fa-00001.parquet"), columns=["text"]).column("text"):
        c.update(norm(w) for w in _WORD.findall(t.as_py()))
    words = sorted(w for w, n in c.items() if n >= MIN_COUNT and len(w) >= 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "lexicon.txt.gz", "wt", encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")
    print(out_dir / "lexicon.txt.gz", len(words), "words")


_FAMILY = {**{c: "latin" for c in "0123456789"}, **{c: "persian" for c in "۰۱۲۳۴۵۶۷۸۹"},
           **{c: "arabic" for c in "٠١٢٣٤٥٦٧٨٩"}}
_RTL_LETTER = re.compile("[\u0621-\u064a\u066e-\u06d3\u06d5\u06ee\u06ef\u06fa-\u06ff]")   # letters, not digits or ٪


def number_unsure(word: str) -> bool:
    """A read number that print almost never has: digits glued to Persian letters («و۷», «۲۹قضازدایی»; Latin codes
    such as E۱۰۱ are fine), or one number in two digit styles (۱۲34). On k1's 75 printed PersianML pages these were
    46 and part of 23 of the 150 wrong numbers that passed the digit check (2026-11-27)."""
    if not any(c in _FAMILY for c in word):
        return False
    fams = {_FAMILY[c] for c in word if c in _FAMILY}
    if len(fams) > 1:
        return True
    # table cells run together: two or more percent signs in one token («ثابت٪۱۵٪۰٪۷»), or two kinds of separator
    # (a time and a money amount glued, «۲:۹۳۰۶۹۶,۰۸»)
    if sum(word.count(c) for c in "%٪") >= 2 or len({c for c in word if c in ":,٬٫،"} ) >= 2:
        return True
    for i in range(len(word) - 1):
        a, b = word[i], word[i + 1]
        if (a in _FAMILY and _RTL_LETTER.match(b)) or (_RTL_LETTER.match(a) and b in _FAMILY):
            return True
        # a list number run into its first word with no space («4.صحیح», «۳)سعی»): the space was missed
        if a in _FAMILY and b in ".)" and i + 2 < len(word) and _RTL_LETTER.match(word[i + 2]):
            return True
    return False


class Lexicon:
    def __init__(self, path: Path | str):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            self.words = set(f.read().split())

    def unsure(self, text: str) -> list[tuple[int, int]]:
        """Character spans of Persian words (2+ letters, no digits) that are not in the list, and of numbers glued
        to letters or mixing digit styles (number_unsure)."""
        out = []
        for m in _WORD.finditer(text):
            w = norm(m.group())
            if len(w) >= 2 and not _DIGIT.search(m.group()) and w not in self.words:
                out.append(m.span())
            elif len(w) == 1 and w not in LONE_OK:
                out.append(m.span())
        out += [m.span() for m in re.finditer(r"\S+", text) if number_unsure(m.group())]
        return sorted(set(out))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))

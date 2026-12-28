"""The reader's alphabet: PP-OCRv5 `arabic`'s 747 characters, plus the half-space (ZWNJ).

The CTC table is ["<blank>"] + alphabet + [" "], so the model has len(alphabet) + 2 classes (stock: 747 + 2 = 749).

The stock list has every Persian letter (پ چ ژ گ ی ک, ۀ), Persian digits ۰-۹, Arabic-Indic digits ٠-٩, Latin 0-9 and
٪ ٫ ٬ ، ؛ ؟, but no ZWNJ (U+200C). It also lists ٠-٩ ٪ ٫ ٬ ۰-۹ and some presentation forms twice (positions
685-707 and 725-747). PaddleOCR's label encoder keeps the *last* index of a repeated character (`dict[char] = i` in
order), so the second copies are the ones the stock model learnt to emit; this encoder does the same.

ZWNJ and then UNK (U+FFFD, from k2 on) are appended last, so they sit just before the space class: 0..747 are
unchanged, ZWNJ is 748, UNK 749 and space moves to 750. Each new row starts as a copy of the space row with a lower
bias (train/model_io.py), so the extended model reads exactly as before until training teaches it the difference.
UNK stands for text of another script or a Latin letter with a mark the alphabet lacks (generator/foreign.py).
k1 was trained before UNK and has 750 classes; a model's own rec.dict.txt says which alphabet it has.

Khatkhan reads Persian and Dari only, but keeps the joint alphabet (Arabic ي ك ة and the rest): j4, the earlier model Khatkhan starts from, has this head, and a smaller head would throw away rows the model already trained. The generator
never writes an Arabic-only letter into a label, and the reader folds ي ك ى to ی ک (khatkhan/reader.py).
"""
from __future__ import annotations

from pathlib import Path

from khatkhan import paths

ZWNJ = "‌"
UNK = "\ufffd"    # something Khatkhan cannot read (another script, a marked Latin letter): the line is always flagged
ADDED = [ZWNJ, UNK]


def stock_chars(stock: Path | None = None) -> list[str]:
    import yaml
    d = stock or paths.sub("models", "stock")
    return list(yaml.safe_load(open(d / "inference.yml", encoding="utf-8"))["PostProcess"]["character_dict"])


def load(stock: Path | None = None) -> tuple[list[str], dict[str, int]]:
    """(alphabet lines, char -> CTC class index)."""
    chars = stock_chars(stock) + ADDED
    idx = {}
    for i, c in enumerate(chars):
        idx[c] = i + 1          # last occurrence wins; class 0 is blank
    idx[" "] = len(chars) + 1
    return chars, idx


def encode(visual: str, idx: dict[str, int]) -> list[int]:
    return [idx[c] for c in visual]


def table(chars: list[str]) -> list[str]:
    return ["<blank>"] + chars + [" "]

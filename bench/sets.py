"""Public evaluation sets: (id, image, truth) in a fixed order. Evaluation only: none of them is ever trained on, and
their text is kept out of the generator (generator/lines.py, Exclude).

  persianml    PersianML/persian-ocr-benchmark (Hugging Face), 100 Persian pages with transcriptions, as
               KHATKHAN_DATA/bench/persianml/ (bench_data/ocr_eval.jsonl and bench_data/images/). Licence "other":
               fine to evaluate on, not a set the README's release numbers can rest on.
  persianml_print, _official, _handwriting, _poetry
               the same pages by type, sorted by eye from contact sheets of all 100 (2026-11-23). A quarter is
               handwriting (class notes, letters), out of Khatkhan's scope; "official" is letters, forms, bills,
               receipts, ID cards, statements, certificates; "print" is books, newspapers, screens, posters, tables.
  persianml_printed  every page but the handwritten ones.
  fa_printed   Reza2kn/persian-ocr-double-benchmark (Hugging Face), printed split: 6,669 Persian line images, as
               KHATKHAN_DATA/bench/fa_printed/printed-*.parquet.
"""
from __future__ import annotations

import json
import re

from khatkhan import paths

PML_HANDWRITTEN = {1, 12, 17, 22, 23, 24, 29, 30, 38, 39, 40, 41, 42, 45, 48, 56, 63, 76, 77, 79, 80, 81, 86, 89, 91}
PML_OFFICIAL = {2, 4, 6, 15, 27, 28, 33, 35, 36, 37, 46, 47, 49, 50, 51, 55, 57, 58, 59, 65, 73, 92, 93, 94, 97, 99, 100}
PML_POETRY = {69, 85}   # a Shahnameh page and a children's poem book
PML_TYPES = ["persianml_print", "persianml_official", "persianml_handwriting", "persianml_poetry"]
LINE_SETS = {"fa_printed"}
# a type of page is scored from the reading of its whole set (one reading, filtered by the type's ids)
PARENT = {**{t: "persianml" for t in PML_TYPES + ["persianml_printed"]}}
SETS = ["persianml", "persianml_printed", *PML_TYPES, "fa_printed"]
PUBLIC_TEXT = ["persianml", "fa_printed"]   # whose truth the generator keeps out


def _pml_type(n: int) -> str:
    return ("handwriting" if n in PML_HANDWRITTEN else "official" if n in PML_OFFICIAL else
            "poetry" if n in PML_POETRY else "print")


def items(name: str):
    """dict(id, src: path or image bytes, truth: {"units": [text, ...]}, line: bool)."""
    if name.startswith("persianml"):
        root = paths.sub("bench", "persianml", "bench_data")
        f = root / "ocr_eval.jsonl"
        if not f.exists():
            raise SystemExit(f"no {f}: download PersianML/persian-ocr-benchmark into KHATKHAN_DATA/bench/persianml")
        for l in open(f, encoding="utf-8-sig"):
            r = json.loads(l)
            t = _pml_type(int(r["id"].split("_")[1]))
            if name == "persianml_printed" and t == "handwriting" or name in PML_TYPES and name != f"persianml_{t}":
                continue
            units = [u for u in re.split(r"\r?\n", r["text"]) if u.strip()]
            yield dict(id=r["id"], src=root / r["image"], truth=dict(units=units), line=False)
    elif name == "fa_printed":
        import pyarrow.parquet as pq
        files = sorted(paths.sub("bench", "fa_printed").glob("printed-*.parquet"))
        if not files:
            raise SystemExit("no KHATKHAN_DATA/bench/fa_printed/printed-*.parquet: download Reza2kn/persian-ocr-double-benchmark")
        for f in files:
            for i, r in enumerate(pq.read_table(f).to_pylist()):
                yield dict(id=f"{f.stem}:{i}", src=r["image"]["bytes"], truth=dict(units=[r["label"]]), line=True)
    else:
        raise SystemExit(f"unknown set {name}; sets: {', '.join(SETS)}")


def there(name: str) -> bool:
    """Whether a set of PUBLIC_TEXT is on this computer."""
    if name == "fa_printed":
        return any(paths.sub("bench", name).glob("printed-*.parquet"))
    return paths.sub("bench", name, "bench_data", "ocr_eval.jsonl").exists()


def truth_text(name: str):
    """The truth's text only, without decoding any image."""
    if name == "fa_printed":
        import pyarrow.parquet as pq
        for f in sorted(paths.sub("bench", "fa_printed").glob("printed-*.parquet")):
            yield from pq.read_table(f, columns=["label"]).column("label").to_pylist()
        return
    for it in items(name):
        yield from it["truth"]["units"]


def load(src):
    import cv2
    import numpy as np
    if isinstance(src, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.imread(str(src))
    if img is None:   # gif, some webp
        from PIL import Image
        img = cv2.cvtColor(np.array(Image.open(src).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img

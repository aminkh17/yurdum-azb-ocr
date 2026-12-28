"""The line generator as one seeded object, and the commands to look at what it makes.

    export KHATKHAN_DATA=...; export DYLD_LIBRARY_PATH=/opt/homebrew/lib       # macOS: Pillow's libraqm needs FriBidi
    python -m generator.generate sample OUT 200 [--seed 7] [--split train]  # images + labels.jsonl, resumable
    python -m generator.generate sheet OUT                                  # contact sheets to look at
    python -m generator.generate stats OUT                                  # what the sample covers
    python -m generator.generate speed                                      # lines a second on one core

`Generator(seed, split).at(i)` is line i of the stream, the same on every run: a training worker draws its own
indexes, and `sample` writes one image and one labels.jsonl row per line as it goes, so a restart skips what is
written. 6 % of lines are comb fields (render.comb); the rest are text lines (generator/lines.py, render.line).
`--split test` draws the held-out fonts: for testing only, never for training.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from generator import fonts as FT
from generator import lines as L
from generator import pad, render
from generator.text import wiki_sentences
from khatkhan import alphabet, bidi, paths

P_COMB = 0.06
MAX_ASPECT = 30.0     # the reader reads longer crops in halves (khatkhan/reader.py)
WIKI_N = 60000
_WIKI = {}


def wiki(n: int = WIKI_N) -> list[str]:
    if n not in _WIKI:
        p = paths.sub("text", "wiki", "fa-00001.parquet")
        if not p.exists():
            raise SystemExit(f"no {p}: run python -m generator.fetch --wiki")
        _WIKI[n] = wiki_sentences(p, n, random.Random(12345))
    return _WIKI[n]


def missing() -> list[str]:
    """What the generator needs and this computer does not have, each with how to get it; empty when it can draw."""
    from PIL import features
    out = []
    if not features.check("raqm"):
        out.append("FriBidi, which Pillow draws Persian with (brew install fribidi and DYLD_LIBRARY_PATH=/opt/homebrew/lib, or apt install libfribidi0)")
    if not (paths.sub("models", "stock") / "inference.yml").exists():
        out.append(f"{paths.sub('models', 'stock', 'inference.yml')} (docs/data.md)")
    if not FT.files("train"):
        out.append(f"fonts in {FT.folder('train')} (python -m generator.fetch --fonts, or your own)")
    if not paths.sub("text", "wiki", "fa-00001.parquet").exists():
        out.append("Wikipedia's text (python -m generator.fetch --wiki)")
    if not all(paths.sub("text", "wikidata", f"{n}_fa_{c}.csv").exists() for n in ("people", "places") for c in ("iran", "afghanistan")):
        out.append("names and places (python -m generator.fetch --lists)")
    if not paths.sub("text", "attested.json").exists():
        out.append("text/attested.json (python -m generator.fetch --attest)")
    return out


class Generator:
    def __init__(self, seed: int, split: str = "train", wiki_n: int = WIKI_N, points: bool = False):
        self.seed, self.split, self.points = seed, split, points
        self.fonts = FT.load(split)
        self.chars = alphabet.load()[0]
        self.lines = L.Lines(seed, self.chars, wiki(wiki_n), points=points)
        self.pad = pad.pad_model()
        self.comb_labels = self.lines.voc["fa"].comb_labels
        self.foreign = (FT.load_foreign(), self.lines.latin)

    def at(self, i: int):
        """(crop at height 48, visual label, meta) for line i."""
        rng = random.Random(self.seed * 1_000_003 + i)
        self.lines.rng = random.Random(rng.random())
        while True:
            if rng.random() < P_COMB:
                r = render.comb(rng, self.fonts, self.comb_labels, self.pad)
            else:
                lang, t, extras = next(self.lines)
                r = render.line(rng, lang, t, extras, self.fonts, lambda: next(self.lines)[1], self.pad, self.foreign, raised=self.points)
            if r is not None and r[0].shape[1] / r[0].shape[0] <= MAX_ASPECT:
                return r


def sample(out: Path, n: int, seed: int, split: str):
    (out / "img").mkdir(parents=True, exist_ok=True)
    lab = out / "labels.jsonl"
    done = {json.loads(l)["i"] for l in open(lab, encoding="utf-8")} if lab.exists() else set()
    if len(done) >= n:
        print("done", len(done)); return
    g = Generator(seed, split)
    with open(lab, "a", encoding="utf-8") as w:
        for i in range(n):
            if i in done:
                continue
            im, vis, meta = g.at(i)
            cv2.imwrite(str(out / "img" / f"{i:05d}.png"), im)
            w.write(json.dumps(dict(i=i, image=f"img/{i:05d}.png", line=i, label=vis, text=bidi.to_logical(vis), split=split, seed=seed, **meta),
                               ensure_ascii=False) + "\n")
            w.flush()
            if i % 200 == 0:
                print(i, flush=True)
    print("lines dropped for sharing text with an evaluation set:", g.lines.dropped)


def sheet(out: Path, per: int = 50):
    """Contact sheets: each line as the reader sees it, its label drawn beside it, and what it went through."""
    from PIL import Image, ImageDraw, ImageFont
    rows = sorted((json.loads(l) for l in open(out / "labels.jsonl", encoding="utf-8")), key=lambda r: r["i"])
    # labels are drawn in a test font: it only displays them, nothing is trained on the sheet
    lab_font = ImageFont.truetype(str(FT.folder("test") / "NotoNaskhArabic[wght].ttf"), 22, layout_engine=ImageFont.Layout.RAQM)
    sp = FT.folder("train") / "NotoSansArabic[wdth,wght].ttf"
    small = ImageFont.truetype(str(sp), 13) if sp.exists() else ImageFont.load_default()
    (out / "sheets").mkdir(exist_ok=True)
    W, RH = 1800, 78
    for s in range(0, len(rows), per):
        canvas = Image.new("RGB", (W, RH * per), (255, 255, 255)); d = ImageDraw.Draw(canvas)
        for k, r in enumerate(rows[s:s + per]):
            im = cv2.imread(str(out / "img" / f"{r['i']:05d}.png"))[:, :, ::-1]
            y = k * RH
            canvas.paste(Image.fromarray(im[:, :min(im.shape[1], 1000)]), (4, y + 2))
            d.text((W - 8, y + 52), r["text"], font=lab_font, fill=(0, 0, 160), direction="rtl", anchor="rs")
            info = f"{r['i']} {r['lang']} {r.get('font', '?')} {r.get('height', '')}px {'ring0 ' if r.get('ring_zero') else ''}" \
                   f"{' '.join(r.get('print', []) + r.get('photo', []))} {r.get('leader', '')}"
            d.text((6, y + 56), info, font=small, fill=(110, 110, 110))
            d.line([(0, y + RH - 1), (W, y + RH - 1)], fill=(220, 220, 220))
        canvas.save(out / "sheets" / f"sheet_{s // per:02d}.jpg", quality=82)
    print("sheets in", out / "sheets")


DIG = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "0123456789" * 2)
MONTHS = L.F.MONTHS + L.F.DARI_MONTHS


def stats(out: Path):
    rows = [json.loads(l) for l in open(out / "labels.jsonl", encoding="utf-8")]
    c = Counter()
    for r in rows:
        t, lang = r["text"], r["lang"]
        tl = t.translate(DIG)
        c[f"lang {lang}"] += 1
        c[f"height {r.get('height')}"] += 1
        if set("يكى") & set(t):
            c["ERROR Arabic yeh/kaf in a label"] += 1
        c["digits Persian"] += bool(re.search("[۰-۹]", t)); c["digits Arabic-Indic"] += bool(re.search("[٠-٩]", t))
        c["digits Latin"] += bool(re.search("[0-9]", t))
        if "۰" in t:
            c["Persian zero, ring-zero font" if r.get("ring_zero") else "Persian zero, dot-zero font"] += 1
        if re.search("[٠-٩]", t) and r.get("ring_zero"):
            c["ERROR Arabic-Indic digit in a ring-zero font"] += 1
        c["half-space (ZWNJ)"] += "‌" in t
        c["IBAN"] += bool(re.search(r"(IR|DE|AT)[0-9]{2}", tl.replace(" ", "")))
        c["national code (10 digits)"] += bool(re.search(r"(?<![0-9])[0-9]{10}(?![0-9])", tl.replace("-", "")))
        c["Solar Hijri date"] += lang in ("fa", "prs") and bool(
            re.search(r"1[234][0-9]{2}[/-][0-9]{1,2}[/-][0-9]{1,2}|[0-9]{1,2}/[0-9]{1,2}/1[234][0-9]{2}", tl) or
            re.search(r"[0-9]{1,2} (" + "|".join(MONTHS) + r") 1[234][0-9]{2}", tl))
        c["fill-in leader"] += bool(r.get("leader"))
        for k in r.get("print", []) + r.get("photo", []):
            c[f"damage {k}"] += 1
    for k in sorted(c):
        print(f"{k:45s} {c[k]:6d}  {100 * c[k] / len(rows):5.1f} %")
    fonts = Counter(r.get("font") for r in rows)
    print("fonts used:", len(fonts), ";", ", ".join(f"{k} {v}" for k, v in fonts.most_common(8)), "...")


def speed(n: int = 300):
    g = Generator(11, "train")
    t0 = time.time()
    for i in range(n):
        g.at(i)
    dt = time.time() - t0
    print(f"{n / dt:.1f} lines/s on one core ({1000 * dt / n:.0f} ms a line)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d  # noqa: E731
    if cmd == "sample":
        sample(Path(sys.argv[2]), int(sys.argv[3]), arg("--seed", 7), arg("--split", "train"))
    elif cmd == "sheet":
        sheet(Path(sys.argv[2]))
    elif cmd == "stats":
        stats(Path(sys.argv[2]))
    elif cmd == "speed":
        speed()

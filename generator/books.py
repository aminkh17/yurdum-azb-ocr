"""Training lines from born-digital book PDFs: the text comes from the PDF itself, the picture from rendering the
page and putting it through the scan simulator (scansim), so each line is a real typesetter's line in a real
font, looking scanned or photographed, with its exact text.

    python -m generator.books index DIR        # KHATKHAN_DATA/books/index.jsonl: the usable lines of every PDF in DIR
    python -m generator.books sample OUT N     # N simulated pages with their line crops and labels, to look at

The books themselves are never committed; the index holds their text and stays in KHATKHAN_DATA. PDFs kept for evaluation are
named in KHATKHAN_DATA/books/heldout.txt, one file name a line, and never indexed: `index` stops when that list is not there
(an empty one says that none is held out).

Text from glyph positions. pdftotext's plain output puts a space before many glyphs of ی (a Word export of
Hengameh Nahid's Beatrix Potter: "خر ید", "ر یچارد", 10 % of words not words). Its -bbox-layout output gives every
glyph's box instead, in visual order, so a line is rebuilt from where the glyphs sit: two glyphs are in one word when
the gap between them is small. On that book's 14 pt text a word gap is 3.6 pt and the gap a non-joining letter
leaves inside a word 0-2.1 pt; the threshold is set per page by splitting its gaps in two (Otsu). A glyph's own
text is already logical (the ligature ﻼ is ل then ا), so a word is its glyphs in reverse, a number its glyphs as
they stand.

What is kept: a line every Persian word of which is in the word list (khatkhan.words, from Wikipedia), with no Latin
letters, two words or more, and nothing that the evaluation filter (generator.lines.Exclude) matches. A line the
rebuild got wrong almost always has a run-together or broken word in it, so it is dropped rather than taught.
"""
from __future__ import annotations

import gzip
import json
import random
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from khatkhan import bidi, paths
from khatkhan.lexicon import norm

MARK = re.compile(r"[ً-ٰٟۖ-ۭ]")
LETTER = re.compile(r"[ء-يٮ-ۓ]")
LATIN = re.compile(r"[A-Za-z]")
PERSIAN_WORD = re.compile(r"[ء-يٮ-ۓە-ۿ‌]+")
# the stock line finder's margins round the ink, as shares of the ink height (generator/pages.py measured them)
PAD = dict(side=0.16, top=0.18, bottom=0.07)


def page_lines(pdf: Path, page: int) -> tuple[list[dict], tuple[float, float]]:
    """[{text (logical), box [x0, y0, x1, y1] in pt}], (page width, height) in pt."""
    x = subprocess.run(["pdftotext", "-bbox-layout", "-f", str(page), "-l", str(page), str(pdf), "-"],
                       capture_output=True, text=True).stdout
    x = re.sub(r"<!DOCTYPE[^>]*>", "", x).replace('xmlns="http://www.w3.org/1999/xhtml"', "")
    try:
        root = ET.fromstring(x)
    except ET.ParseError:
        return [], (0, 0)
    pg = next(root.iter("page"), None)
    size = (float(pg.get("width")), float(pg.get("height"))) if pg is not None else (0, 0)
    glyphs = []
    for ln in root.iter("line"):
        g = []
        for w in ln.iter("word"):
            t = MARK.sub("", unicodedata.normalize("NFKC", w.text or ""))
            if t.strip():
                g.append((float(w.get("xMin")), float(w.get("xMax")), float(w.get("yMin")), float(w.get("yMax")), t))
        if g:
            glyphs.append(sorted(g))
    glyphs = _merge_strays(glyphs)
    # gaps measured in each line's own glyph height, so headings and footnotes in other sizes split right too
    gh = [float(np.median([t[3] - t[2] for t in g])) for g in glyphs]
    gaps = sorted((b[0] - a[1]) / h for g, h in zip(glyphs, gh) for a, b in zip(g, g[1:]) if b[0] - a[1] > 0.25)
    thr = _otsu(gaps) if len(gaps) > 10 else 0.08
    out = []
    for g, h in zip(glyphs, gh):
        words = [[g[0][4]]]
        for a, b in zip(g, g[1:]):
            if (b[0] - a[1]) / h > thr:
                words.append([])
            words[-1].append(b[4])
        text = " ".join("".join(w[::-1]) if LETTER.search("".join(w)) else "".join(w) for w in words[::-1])
        box = [min(t[0] for t in g), min(t[2] for t in g), max(t[1] for t in g), max(t[3] for t in g)]
        out.append(dict(text=text, box=box))
    return out, size


def _merge_strays(glyphs: list[list]) -> list[list]:
    """pdftotext sometimes cuts one printed line into two, even inside a word: 19 of 283 lines of the first book
    ended cut ("نزدی" with its ک in the other half). Lines with the same top and bottom (within a sixth of their
    height) and less than one line height apart are one line; a column gutter is wider."""
    lines = [list(g) for g in glyphs]
    merged = True
    while merged:
        merged = False
        for i in range(len(lines)):
            for j in range(len(lines)):
                if i == j or not lines[i] or not lines[j]:
                    continue
                A, B = lines[i], lines[j]
                ay0, ay1 = min(t[2] for t in A), max(t[3] for t in A)
                by0, by1 = min(t[2] for t in B), max(t[3] for t in B)
                h = max(ay1 - ay0, by1 - by0)
                if abs(ay0 - by0) > h / 6 or abs(ay1 - by1) > h / 6 and min(ay1, by1) - max(ay0, by0) < 0.6 * h:
                    continue
                if B[0][0] - A[-1][1] < h and B[0][0] >= A[0][0]:
                    A.extend(B); A.sort(); lines[j] = []; merged = True
        lines = [l for l in lines if l]
    return lines


def _otsu(v: list[float]) -> float:
    best, thr = -1.0, 1.5
    n = len(v); tot = sum(v); left = 0.0
    for i in range(1, n):
        left += v[i - 1]
        m0, m1 = left / i, (tot - left) / (n - i)
        s = i * (n - i) * (m1 - m0) ** 2
        if s > best:
            best, thr = s, (v[i - 1] + v[i]) / 2
    return thr


def words_list() -> dict[str, int]:
    c = {}
    with gzip.open(paths.sub("text", "words.tsv.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            w, n = line.rstrip("\n").split("\t")
            c[w] = int(n)
    c.setdefault("و", 1)
    return c


def why_not(text: str, known: dict, ex) -> str | None:
    """None if the line is kept, else the reason it is not.

    A rebuild that went wrong leaves a lone letter (a word broken: "ک", "گ") or a long glued run
    ("خواهشمنازتوایناست"); a real line has at most one word Wikipedia lacks, and it is the line worth most (on the
    first book: میدوخت, گربهاش, سیمپکین)."""
    if LATIN.search(text):
        return "latin"
    ws = PERSIAN_WORD.findall(text)
    if len(text.split()) < 2 or not ws:
        return "short"
    unknown = [w for w in ws if norm(w) not in known]
    if any(len(norm(w)) < 2 for w in unknown):
        return "broken word"
    if len(unknown) > 1 or any(len(norm(w)) > 10 for w in unknown):
        return "unknown words"
    if ex.bad(text):
        return "evaluation text"
    return None


def pages(pdf: Path) -> int:
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", info)
    return int(m.group(1)) if m else 0


def heldout() -> set[str]:
    f = paths.sub("books", "heldout.txt")
    if not f.exists():
        raise SystemExit(f"no {f}: name in it, one a line, the PDFs kept for evaluation (or leave it empty)")
    return {l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}


def index(src: Path):
    """Write KHATKHAN_DATA/books/index.jsonl, one row per page with three kept lines or more. Restarts skip books
    already indexed."""
    from collections import Counter
    from generator.lines import Exclude
    known, ex, held = words_list(), Exclude.load(), heldout()
    out = paths.sub("books", "index.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["pdf"] for l in open(out, encoding="utf-8")}
    total = Counter()
    with open(out, "a", encoding="utf-8") as f:
        for pdf in sorted(src.rglob("*.pdf")):
            rel = str(pdf.relative_to(src))
            if rel in done or pdf.name in held:
                continue
            c = Counter()
            for p in range(1, pages(pdf) + 1):
                lines, size = page_lines(pdf, p)
                keep = []
                for l in lines:
                    r = why_not(l["text"], known, ex)
                    c[r or "kept"] += 1
                    if r is None:
                        keep.append(l)
                if len(keep) >= 3:
                    f.write(json.dumps(dict(pdf=rel, page=p, size=size, lines=keep), ensure_ascii=False) + "\n")
            print(rel, dict(c), flush=True)
            total += c
    print("all", dict(total))


def render(pdf: Path, page: int, dpi: float) -> np.ndarray:
    png = subprocess.run(["pdftoppm", "-r", f"{dpi:.0f}", "-f", str(page), "-l", str(page), "-singlefile", "-png", str(pdf)],
                         capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


def ink_box(img: np.ndarray, box: list[float]) -> list[float] | None:
    """The line's box shrunk to its ink: the PDF box is the font's whole height, ascent to descent."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(x0, 0), max(y0, 0)
    a = img[y0:y1, x0:x1]
    if a.size == 0:
        return None
    g = a.min(2) if a.ndim == 3 else a
    ink = g < min(160, int(np.percentile(g, 95)) - 40)
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    if len(rows) < 3 or len(cols) < 3:
        return None
    return [x0 + cols[0], y0 + rows[0], x0 + cols[-1] + 1, y0 + rows[-1] + 1]


def runs_on(g: np.ndarray, thr: int, box: list[float]) -> bool:
    """Ink just past the line's left or right end, in its middle band: the line goes on in a glyph the PDF put in
    another line ("موش کوچ" + "ک" on the first book), so its text is not all of what the picture shows. g: the page
    in grey (darkest channel), thr: below it is ink."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    band = slice(int(y0 + 0.3 * h), int(y1 - 0.3 * h) + 1)
    for a, b in ((int(x0 - 0.6 * h), int(x0) - 1), (int(x1) + 1, int(x1 + 0.6 * h))):
        a, b = max(a, 0), min(b, g.shape[1])
        if b > a and (g[band, a:b] < thr).sum() > 0.02 * h * (b - a):
            return True
    return False


class Books:
    """Line crops at height 48 with visual labels, from simulated renders of indexed book pages."""

    def __init__(self, seed: int, root: Path | None = None):
        self.rng = random.Random(seed)
        self.root = root or paths.sub("books", "pdf")
        self.rows = [json.loads(l) for l in open(paths.sub("books", "index.jsonl"), encoding="utf-8")]

    def page(self, i: int | None = None):
        """[(crop48, visual label, logical text)] for one simulated page, and the simulator's meta."""
        from scansim import simulate
        rng = self.rng if i is None else random.Random(i)
        row = self.rows[rng.randrange(len(self.rows))]
        # rendered straight at the size of the final picture (the simulator's own choice of long side), not larger
        # and shrunk at the end: every step of the simulator costs by the pixel
        long_side = rng.choice([rng.randint(800, 1300), rng.randint(1200, 1800), rng.randint(1700, 2600)])
        dpi = long_side * 72 / max(row["size"])
        img = render(self.root / row["pdf"], row["page"], dpi)
        if img is None:
            return [], {}
        k = dpi / 72
        g = img.min(2)
        thr = min(160, int(np.percentile(g[::4, ::4], 95)) - 40)
        quads, texts = [], []
        for l in row["lines"]:
            b = ink_box(img, [v * k for v in l["box"]])
            if b is None or runs_on(g, thr, b):
                continue
            h = b[3] - b[1]
            x0, y0 = b[0] - PAD["side"] * h, b[1] - PAD["top"] * h
            x1, y1 = b[2] + PAD["side"] * h, b[3] + PAD["bottom"] * h
            quads.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]); texts.append(l["text"])
        if not quads:
            return [], {}
        out, q, meta = simulate(img, np.float32(quads), rng=rng, long_side=long_side)
        from generator.scanned import cut
        res = cut(rng, out, q, texts)
        return res, meta


def sample(out: Path, n: int):
    out.mkdir(parents=True, exist_ok=True)
    B = Books(0)
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            lines, meta = B.page(i)
            for j, (crop, vis, text) in enumerate(lines):
                name = f"{i:03d}_{j:02d}.png"
                cv2.imwrite(str(out / name), crop)
                f.write(json.dumps(dict(file=name, text=text, meta=meta), ensure_ascii=False) + "\n")
            print(i, len(lines), meta.get("mode"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "index":
        index(Path(sys.argv[2]))
    elif sys.argv[1] == "sample":
        sample(Path(sys.argv[2]), int(sys.argv[3]))

"""Readers compared on the held-out Wikisource books: pages nobody trained on, their proofread text as the truth.

    python -m bench.heldout read MODEL [MODEL ...] [--pages N] [--edge on|off] [--curved on|off] [--out NAME] [--nreader DIR]   # NAME.jsonl in place of MODEL[-curved-on|off].jsonl
    python -m bench.heldout table MODEL [MODEL ...]     characters and words wrong, per book

Up to N pages per book (default 12, spread evenly over its proofread pages). Each page is read whole and scored by
the character error rate of the reading against the page's true text, both normalised as in matching (no vowel
marks, no half-spaces, Persian letters and digits). The page's running head, page number and footnotes are in the
truth or the reading but not always both, and the line order comes from the same detector for every reader, so the
rate overstates each reader's own errors; it is the difference between readers that this measures.

Results are written page by page to KHATKHAN_DATA/bench/heldout/MODEL.jsonl; a rerun skips pages already scored.
"""
from __future__ import annotations

import json
import sys

import cv2

from generator.realbooks import HELD_OUT, _norm, ws_pages
from khatkhan import paths


# Books scanned as two-page spreads: one PDF page shows two book pages, and Wikisource keeps the text of each spread
# under one of its two pages. Scored against its own page alone, a Lankaran spread came out 41-84 % wrong for every
# reader; against its own page with the next or the previous, the right pair is 8-11 % and the wrong one 63-75 %
# (k5, 12 pages, 2026-11-28), so the best of the three is the same pair for any reader worth scoring.
SPREADS = {"سرگذشت_وزیر_خان_لنکران_-_میرزا_فتحعلی_آخوندزاده_-_نشر_لوزک"}


def truth(book, pg, reading, by_page):
    """The page's true text, normalised; for a two-page spread, the pairing with a neighbour that fits."""
    from rapidfuzz.distance import Levenshtein
    own = " ".join(by_page[pg])
    if book not in SPREADS:
        return _norm(own)
    cands = [own] + [" ".join(by_page[a] + by_page[b]) for a, b in ((pg, pg + 1), (pg - 1, pg)) if a in by_page and b in by_page]
    a = _norm(reading)
    return min((_norm(c) for c in cands), key=lambda t: Levenshtein.normalized_distance(a, t))


def pages(n: int):
    for book in sorted(HELD_OUT):
        try:
            ps = list(ws_pages(book) or [])
        except FileNotFoundError:
            print("missing", book, flush=True)
            continue
        if not ps:
            print("no pdf pages", book, flush=True)
            continue
        by_page = {pg: words for pg, _, words in ps}
        k = min(n, len(ps))              # until 2026-12-23 a book of 8 pages gave pages 2 and 4 twice and never its last
        pick = [ps[int(len(ps) * (i + 0.5) / k)] for i in range(k)]
        for pg, img, words in pick:
            yield book, pg, img, by_page


def _img(book, pg, load):
    f = paths.sub("bench", "heldout", "pages", book, f"{pg:04d}.png")
    if f.exists():
        return cv2.imread(str(f))
    im = load()
    if im is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), im)
    return im


def read(models: list[str], n: int, edge: bool | None = None, name: str | None = None, curved: bool | None = None,
         nreader: str | None = None):
    from rapidfuzz.distance import Levenshtein
    from khatkhan.reader import Reader
    todo = list(pages(n))
    print(len(todo), "pages", flush=True)
    for m in models:
        tag = "" if curved is None else "-curved-" + ("on" if curved else "off")
        out = paths.sub("bench", "heldout", f"{name or m + tag}.jsonl")
        done = set()
        if out.exists():
            done = {(r["book"], r["page"]) for r in map(json.loads, open(out, encoding="utf-8"))}
        out.parent.mkdir(parents=True, exist_ok=True)
        kw = {} if edge is None else dict(edge=edge)
        if curved is not None:
            kw["curved"] = curved
        if nreader:             # the Nastaliq reader on the lines the finder marks
            kw["nastaliq_model"] = nreader
        r = Reader(paths.sub("models", m), notes=True, **kw)
        with open(out, "a", encoding="utf-8") as f:
            for book, pg, load, by_page in todo:
                if (book, pg) in done:
                    continue
                im = _img(book, pg, load)
                if im is None:
                    continue
                lines = r.read_page(im)
                reading = " ".join(l.text for l in lines)
                a, b = _norm(reading), truth(book, pg, reading, by_page)
                d = Levenshtein.distance(a, b)
                f.write(json.dumps({"book": book, "page": pg, "chars": len(b), "errors": d, "reading": reading},
                                   ensure_ascii=False) + "\n")
                f.flush()
                print(m, book, pg, f"{100 * d / max(len(b), 1):.1f}%", flush=True)


# Held-out books whose layout, not their letters, decides the score: the spreads are read across both pages, and the
# 1909 Sur-e Esrafil issue had its columns read across and its masthead read as text (41 % of characters wrong for
# k4 and k5, 2026-11-28). The table gives a total without them as well, so a reading change shows where it lands.
LAYOUT = SPREADS | {"Sur-e_Esrafil_15_Ṣafar_1327_8_März_1909"}


def table(models: list[str]) -> str:
    """Characters and words wrong per book, in %. Words are counted on the same normalised texts (no vowel marks, no
    half-spaces), split at spaces, so a word Wikisource spaces differently is wrong: the word rate is stricter than
    what a reader sees."""
    from rapidfuzz.distance import Levenshtein
    res = {m: {} for m in models}
    for m in models:
        for r in map(json.loads, open(paths.sub("bench", "heldout", f"{m}.jsonl"), encoding="utf-8")):
            res[m][(r["book"], r["page"])] = r
    common = set.intersection(*(set(v) for v in res.values()))
    by_book = {}
    for book in {b for b, _ in common}:
        by_book[book] = {pg: words for pg, _, words in ws_pages(book)}
    books = sorted(by_book)
    head = " | ".join(f"chars {m}" for m in models) + " | " + " | ".join(f"words {m}" for m in models)
    rows = [f"| book | pages | {head} |", "|---|---|" + "---|" * (2 * len(models))]
    tot = {k: {m: [0, 0, 0, 0] for m in models} for k in ("all", "text")}

    def cells(c):
        return (" | ".join(f"{100 * c[m][0] / c[m][1]:.1f}" for m in models) + " | "
                + " | ".join(f"{100 * c[m][2] / c[m][3]:.1f}" for m in models))

    for book in books:
        keys = [k for k in common if k[0] == book]
        c = {m: [0, 0, 0, 0] for m in models}
        for m in models:
            for k in keys:
                r = res[m][k]
                t = truth(book, k[1], r["reading"], by_book[book])
                tw, aw = t.split(), _norm(r["reading"]).split()
                c[m][0] += r["errors"]; c[m][1] += r["chars"]
                c[m][2] += Levenshtein.distance(aw, tw); c[m][3] += len(tw)
            for part in ("all",) + (() if book in LAYOUT else ("text",)):
                tot[part][m] = [x + y for x, y in zip(tot[part][m], c[m])]
        rows.append(f"| {book[:40]} | {len(keys)} | {cells(c)} |")
    n_text = len([k for k in common if k[0] not in LAYOUT])
    rows.append(f"| **all but the layout cases** | {n_text} | {cells(tot['text'])} |")
    rows.append(f"| **all** | {len(common)} | {cells(tot['all'])} |")
    return "\n".join(rows)


if __name__ == "__main__":
    a = sys.argv[1:]
    n = int(a[a.index("--pages") + 1]) if "--pages" in a else 12
    edge = {"on": True, "off": False}[a[a.index("--edge") + 1]] if "--edge" in a else None
    cv = {"on": True, "off": False}[a[a.index("--curved") + 1]] if "--curved" in a else None
    name = a[a.index("--out") + 1] if "--out" in a else None
    nr = a[a.index("--nreader") + 1] if "--nreader" in a else None
    ms = [x for x in a[1:] if x not in ("--pages", str(n), "--edge", "--curved", "on", "off", "--out", name, "--nreader", nr)]
    if a[0] == "read":
        read(ms, n, edge, name, cv, nr)
    else:
        print(table(ms))

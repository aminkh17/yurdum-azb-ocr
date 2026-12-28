"""Khatkhan on public pages nobody trained on, sorted from easy to hard, all read and scored in one way.

    python -m bench.pagesets pdfs                 # level 1: make the PDFs, check their text layers, read the failed ones
    python -m bench.pagesets read [SET ...]       # levels 2-5: read every page (or line) once, timed; resumable
    python -m bench.pagesets time2 [SET ...]      # the same pages again, for their times only (the machine is shared)
    python -m bench.pagesets table [--md FILE]    # one table of every level
(needs `uv run --extra bench --extra convert --extra generator`)

Sets (one whose data is not in KHATKHAN_DATA is left out of the table):
  1 pdf          24 Persian Wikipedia articles of about one page, each written as a PDF by seven producers (below); the
                 text taken from the PDF where khatkhan.textlayer passes it, the page read from its picture where not
  2 books        the nine modern held-out Wikisource books of bench.heldout (108 pages), their proofread text
  3 persianml-news  PersianML's old newspaper pages
  4 persianml    PersianML printed pages (75: books, papers, screens, forms, letters; many phone photos)
    photos       80 generated pages as phone photos (scansim), held-out fonts
  5 sur-lines    1,142 line images of Sur-e Esrafil 1907-09 (three whole issues), their text settled by volunteers or by
                 agreeing readers
    sur-pages    the held-out Wikisource issue of Sur-e Esrafil (15 Safar 1327), whole pages
    constitution the 1907 print of the Constitution (held-out Wikisource book), whole pages
    lankaran     the held-out Lankaran book (old print, scanned as two-page spreads): shown apart, in no level

Every page is read by Reader(MODEL) with every default, 4 threads, one page at a time, pages over 2,560 px on the long
side scaled down first (as bench.score). Readings, item by item with their time and the machine's load, go to
KHATKHAN_DATA/runs/RUN/read/SET.jsonl; a restart skips what is done.

What is counted, on every set the same way (words normalised as bench/score.py does, folded: no vowel marks, no
half-spaces, Arabic and Persian kaf and yeh, hamza forms and teh marbuta merged, digits by value):
  - characters wrong per line: each line the reader gives, against the stretch of the true text it fits best (the
    stretch's ends may move by 8 characters, `fit`), summed over lines. Order and lost lines do not
    count; letters, spaces and junk lines (a running head the truth leaves out) do. On line sets, the line itself.
  - characters wrong per page: the page's whole text, in the reader's order, against the true page: what a user
    copying the page gets, layout and lost lines included.
  - words right: 1 - word edit distance / true words, in the reader's order; and words found, in any order.
  - numbers silently wrong: true numbers read as another number and shown as sure (line confidence and every digit
    over the flag's thresholds; bench/score.py's "wrong, silent (digit gate)"), of all true numbers; beside it the
    wrong ones that were flagged. Numbers the truth lacks (page numbers, footnote markers Wikisource leaves out) are
    not counted: on the books all 19 sure numbers "not in the truth" were such, read right.
  - lines flagged: read lines whose confidence is under bench/score.py's CONF (shown as unsure).
  - time: seconds a page (median, 90th percentile), the whole wait for read_page, the faster of two passes page by
    page (`read`, then `time2`), on the machine as it was; "load" is the median load average while it was taken.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench import score as S
from bench import sets as SETS
from khatkhan import paths

RUN = "2026-12-26-quality-levels-k8"      # one folder a model: a restart skips pages read, by whichever model (k5c: 2026-12-18-quality-levels)
MODEL = "khatkhan-k8"
MAX_SIDE = 2560
# PersianML's old newspaper pages (Ettela'at and others, 1960s-1979; sorted by eye from a contact sheet, 2026-12-19):
# read in the persianml reading
PML_NEWS = {9, 10, 31, 32, 43, 52, 67}
LEVELS = [("1", "pdf"), ("2", "books"), ("3", "persianml-news"), ("4", "persianml"), ("4", "photos"), ("5", "sur-lines"),
          ("5", "sur-pages"), ("5", "constitution"), ("-", "lankaran")]
SUR = "Sur-e_Esrafil_15_Ṣafar_1327_8_März_1909"
CONSTITUTION = "قانون_اساسی_(مطبعه_شاهنشاهی،_۱۳۲۵_قمری)"
LANKARAN = "سرگذشت_وزیر_خان_لنکران_-_میرزا_فتحعلی_آخوندزاده_-_نشر_لوزک"
# sets with a reading and a scorer of their own: name -> an object with public (whose the pages are), file(run), read(run) and
# score() -> what score_set gives. None here; a module that adds one puts it in LEVELS too
EXTRA = {}


def run_dir(*p) -> Path:
    return paths.sub("runs", RUN, *p)


def pdf_dir() -> Path:
    """The level 1 articles and PDFs: made once, the same for every model's run."""
    return paths.sub("runs", "2026-12-18-quality-levels", "pdf")


def rows(f: Path) -> list[dict]:
    return [json.loads(l) for l in open(f, encoding="utf-8")] if f.exists() else []


def pct(v, q):
    return float(np.percentile(np.asarray(v, float), q)) if len(v) else float("nan")


# ------------------------------------------------------------------------------------------------------------------
# The items of each set: dict(id, load() -> BGR image, units: [true text, ...], line: bool)

def _heldout(books):
    from bench.heldout import _img, pages
    for book, pg, load, by_page in pages(12):
        if book in books:
            units = [" ".join(by_page[pg])]
            if book == LANKARAN:      # a spread: its text may be kept under either page (bench/heldout.py SPREADS)
                alt = [" ".join(by_page[a] + by_page[b]) for a, b in ((pg, pg + 1), (pg - 1, pg)) if a in by_page and b in by_page]
                yield dict(id=f"{book}:{pg}", load=lambda b=book, p=pg, l=load: _img(b, p, l), units=units, alt=[[a] for a in alt], line=False)
            else:
                yield dict(id=f"{book}:{pg}", load=lambda b=book, p=pg, l=load: _img(b, p, l), units=units, line=False)


def items(name: str):
    import cv2
    from generator.realbooks import HELD_OUT
    if name == "books":
        yield from _heldout(HELD_OUT - {SUR, CONSTITUTION, LANKARAN})
    elif name == "sur-pages":
        yield from _heldout({SUR})
    elif name == "constitution":
        yield from _heldout({CONSTITUTION})
    elif name == "lankaran":
        yield from _heldout({LANKARAN})
    elif name in ("persianml", "persianml-news"):
        for it in SETS.items("persianml_printed"):
            if name == "persianml-news" and int(it["id"].split("_")[1]) not in PML_NEWS:
                continue
            yield dict(id=it["id"], load=lambda s=it["src"]: SETS.load(s), units=it["truth"]["units"], line=False)
    elif name == "photos":
        gen = paths.sub("runs", "2026-12-15-lines", "sets", "gen")
        for r in rows(gen / "pages.jsonl"):
            f = gen / "img" / f"{r['id']}-photo.jpg"
            yield dict(id=r["id"], kind=r["kind"], load=lambda f=f: cv2.imread(str(f)), units=r["units"], line=False)
    elif name == "sur-lines":
        # KHATKHAN_DATA/bench/sur-esrafil-test: lines.jsonl (line, image, text, settled_by) and its pictures; CC0, version 2026-12-08
        d = paths.sub("bench", "sur-esrafil-test")
        for r in rows(d / "lines.jsonl"):
            yield dict(id=r["line"], settled_by=r["settled_by"], load=lambda f=d / r["image"]: cv2.imread(str(f)), units=[r["text"]], line=True)
    else:
        raise SystemExit(f"unknown set {name}")


# ------------------------------------------------------------------------------------------------------------------
# Reading

def line_row(l) -> dict:
    from khatkhan.lexicon import norm as lnorm
    d = dict(box=[round(float(v), 1) for v in l.box], text=l.text, conf=round(float(l.conf), 4),
             dmin=None if l.weakest_digit is None else round(float(l.weakest_digit), 4))
    if l.fixed:
        d["fixed"] = sorted({lnorm(l.text[a:b]) for a, b in l.fixed})
    return d


def reader():
    from khatkhan.reader import Reader
    return Reader(paths.sub("models", MODEL), threads=4)


def read_one(r, img, line: bool):
    import cv2
    if line:
        t0 = time.perf_counter(); ls = [r.read_line(img)]; t = time.perf_counter() - t0
        return ls, t, 1.0
    k = min(1.0, MAX_SIDE / max(img.shape[:2]))
    t0 = time.perf_counter()
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    ls = r.read_page(small)
    return ls, time.perf_counter() - t0, k


def read(sets: list[str], run: str = ""):
    """run "" for the readings scored, "-time2" for a second pass kept for its times only."""
    r = None
    for s in sets:
        if s in EXTRA:
            EXTRA[s].read(run); continue
        f = run_dir("read", f"{s}{run}.jsonl"); f.parent.mkdir(parents=True, exist_ok=True)
        done = {x["id"] for x in rows(f)}
        n = 0
        for it in items(s):
            if it["id"] in done:
                continue
            img = it["load"]()
            if img is None:
                print("unreadable", it["id"], flush=True); continue
            if r is None:
                r = reader(); read_one(r, img, it["line"])          # warm
            ls, t, k = read_one(r, img, it["line"])
            row = dict(id=it["id"], s=round(t, 4), load=round(os.getloadavg()[0], 1),
                       lines=[dict(line_row(l), box=[round(v / k, 1) for v in l.box]) for l in ls])
            with open(f, "a", encoding="utf-8") as w:
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if n % 25 == 0 or not it["line"] and n % 5 == 0:
                print(s, n, f"{t:.2f} s", flush=True)
        print(s, "read", n, "new", flush=True)


# ------------------------------------------------------------------------------------------------------------------
# Scoring

def nt(text: str) -> str:
    return " ".join(S.key(w) for w in S.tokens(text, True))


def align(r, htext):
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
    a = fuzz.partial_ratio_alignment(r, htext)
    if not a:
        return len(r), 0, 0
    return Levenshtein.distance(r, htext[a.dest_start:a.dest_end]), a.dest_start, a.dest_end


FIT = 8     # characters the stretch's ends may move


def fit(r, htext, s, e, spaces=True):
    """The error against the best stretch near [s, e): partial_ratio_alignment's stretch is as long as the reference
    line, so where the reader has two spaces more the stretch drops a letter at each end and the line counts 4 wrong for
    2 (seen on newspaper pages: 1 in 4 of the lines with word-gap errors). spaces=False compares without any space."""
    from rapidfuzz.distance import Levenshtein
    rr = r if spaces else r.replace(" ", "")
    best = (len(rr), s, e)
    for a in range(max(0, s - FIT), min(len(htext), s + FIT) + 1):
        for b in range(max(a, e - FIT), min(len(htext), e + FIT) + 1):
            t = htext[a:b] if spaces else htext[a:b].replace(" ", "")
            d = Levenshtein.distance(rr, t, score_cutoff=best[0])
            if d < best[0]:
                best = (d, a, b)
    return best


def line_errors(lines, truth: str):
    """(errors, characters) of each read line against its best stretch of the true text."""
    out = []
    for l in lines:
        s = nt(l["text"])
        if not s:
            continue
        if not truth:
            out.append((len(s), len(s))); continue
        err, a, b = align(s, truth)
        out.append((min(err, fit(s, truth, a, b)[0]), len(s)))
    return out


def score_item(units, lines, line=False) -> Counter:
    lines = [l for l in lines if l.get("text", "").strip()]
    c = Counter(items=1)
    truth = nt(" ".join(units))
    hyp = nt(" ".join(l["text"] for l in lines))
    pe = S.lev(truth, hyp)
    c.update(pE=pe, pN=len(truth))
    le = line_errors(lines, truth)
    if line:
        c.update(lE=pe, lN=len(truth))
    else:
        c.update(lE=sum(e for e, _ in le), lN=sum(n for _, n in le))
    acc = Counter()
    S.score_seq(units, lines, True, acc)
    c.update(wE=acc["S"] + acc["D"] + acc["I"], wN=acc["N"], hit=acc["hit"])
    c.update(nTrue=acc["num"], nSilent=acc["num_wrong_silent_digit"], nFlagged=acc["num_wrong_flagged"])
    c.update(lines=len(lines), flagged=sum(1 for l in lines if l.get("conf") is not None and l["conf"] < S.CONF))
    return c


def best_alt(it, lines):
    """For a two-page spread, the truth that fits: its own page, or with the page before or after."""
    cands = [it["units"]] + it.get("alt", [])
    hyp = nt(" ".join(l["text"] for l in lines))
    return min(cands, key=lambda u: S.lev(nt(" ".join(u)), hyp) / max(len(nt(" ".join(u))), 1))


READ_AS = {"persianml-news": "persianml"}


def score_set(name: str):
    """(Counter of the set, [per-item Counters], [seconds], [loads], extra)."""
    got = {x["id"]: x for x in rows(run_dir("read", f"{READ_AS.get(name, name)}.jsonl"))}
    per, secs, loads = [], [], []
    for it in items(name):
        x = got.get(it["id"])
        if x is None:
            continue
        units = best_alt(it, x["lines"]) if "alt" in it else it["units"]
        per.append(score_item(units, x["lines"], it["line"]))
        secs.append(x["s"]); loads.append(x.get("load", 0))
    return per, secs, loads


def boot(per, e, n, draws=2000):
    if len(per) < 2:
        return float("nan"), float("nan")
    E = np.array([p[e] for p in per], float); N = np.array([p[n] for p in per], float)
    idx = np.random.default_rng(0).integers(0, len(per), size=(draws, len(per)))
    v = 100 * E[idx].sum(1) / np.maximum(N[idx].sum(1), 1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def row_cells(per, secs, loads, unit="page"):
    A = sum(per, Counter())
    f = lambda e, n: f"{100 * A[e] / A[n]:.1f}" if A[n] else "-"  # noqa: E731
    ci = lambda e, n: (lambda lo, hi: f" [{lo:.1f}-{hi:.1f}]" if lo == lo else "")(*boot([p for p in per if p[n]], e, n)) if A[n] else ""  # noqa: E731
    words = (f"{100 * (1 - A['wE'] / A['wN']):.1f}" if "wE" in A else "-") + f" / {100 * A['hit'] / A['wN']:.1f}" if A["wN"] else "-"
    num = f"{A['nSilent']} of {A['nTrue']} ({A['nFlagged']} flagged)" if A["nTrue"] else "-"
    ms = lambda q: pct(secs, q) * (1000 if unit in ("line", "ms") else 1)  # noqa: E731
    t = f"{ms(50):.1f} / {ms(90):.1f} ms" if unit in ("line", "ms") else f"{ms(50):.2f} / {ms(90):.2f} s"
    return (f"{f('lE', 'lN')}{ci('lE', 'lN')} | {f('pE', 'pN')}{ci('pE', 'pN')} | {words} | {num} | "
            f"{f('flagged', 'lines')} | {t} | {np.median(loads):.0f}")


# ------------------------------------------------------------------------------------------------------------------
# Level 1: born-digital PDFs

PDF_ARTICLES = 24        # the first half tunes khatkhan.textlayer's thresholds, the second half reports
PRODUCERS = ["khatkhan-vazirmatn", "khatkhan-noto", "chrome-vazirmatn", "chrome-noto", "broken-forms", "broken-latin", "broken-none"]
FONTS = {"vazirmatn": "Vazirmatn[wght].ttf", "noto": "NotoNaskhArabic[wght].ttf"}
_LETTERS = "[ء-يپچژکگی]"


def articles(n=PDF_ARTICLES, seed=20261219):
    """n Persian Wikipedia articles of one page: paragraphs of 60+ characters, mostly Persian letters, cut after about
    1,400 characters, at least three numbers among them. The first n/2 tune, the rest report."""
    import random
    import pyarrow.parquet as pq
    t = pq.read_table(paths.sub("text", "wiki", "fa-00001.parquet"), columns=["id", "title", "text"])
    idx = list(range(t.num_rows)); random.Random(seed).shuffle(idx)
    out = []
    for i in idx:
        r = t.slice(i, 1).to_pylist()[0]
        paras = []
        for p in r["text"].split("\n"):
            p = re.sub(r"\s+", " ", p).strip()
            letters = re.findall(r"[^\W\d_]", p)
            if len(p) < 60 or not letters or len(re.findall(_LETTERS, p)) < 0.85 * len(letters):
                continue
            paras.append(p)
            if sum(map(len, paras)) > 1400:
                break
        if sum(map(len, paras)) >= 900 and len(re.findall(r"[0-9۰-۹]+", " ".join(paras))) >= 3:
            out.append(dict(id=f"wiki-{r['id']}", title=r["title"], paras=paras))
            if len(out) == n:
                return out
    return out


def _forms(text: str) -> str:
    """Letters to their joined shapes (presentation forms), as old producers wrote them; reading order kept."""
    import unicodedata
    right = set("اآأإدذرزژوؤةۀ")
    def joins(c):
        return "ء" < c <= "ي" or c in "پچژکگیۀ"
    def name(c):
        n = unicodedata.name(c, "")
        return n if n.startswith("ARABIC LETTER") else None
    out = []
    for i, c in enumerate(text):
        nm = name(c)
        if not nm or c == "ء":
            out.append(c); continue
        prev = text[i - 1] if i else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        a = bool(prev) and joins(prev) and prev not in right and prev != "ء"
        b = c not in right and bool(nxt) and joins(nxt) and nxt != "ء"
        form = {(True, True): "MEDIAL", (True, False): "FINAL", (False, True): "INITIAL", (False, False): "ISOLATED"}[(a, b)]
        try:
            out.append(unicodedata.lookup(f"{nm} {form} FORM"))
        except KeyError:
            try:
                out.append(unicodedata.lookup(f"{nm} {'FINAL' if a else 'ISOLATED'} FORM"))
            except KeyError:
                out.append(c)
    return "".join(out)


def _latin(chars: str) -> str:
    """An old font's own encoding: each Persian letter stands on a Latin-1 code point (as Zar and Lotus once did)."""
    return "".join(chr(0xC0 + ord(c) % 64) if "؀" <= c <= "ۿ" else c for c in chars)


def khatkhan_pdf(out: Path, paras: list[str], font: str, variant: str = ""):
    """One A4 page of right-aligned 12 pt lines, written by khatkhan.pdf (the writer of `khatkhan convert`)."""
    from khatkhan import pdf
    from khatkhan.document import Block, Page, Piece, Row
    face = pdf.Face(paths.sub("fonts", "test", FONTS[font]), 400)
    measure = pdf.measurer([face], [face])
    size, pitch, x1, x0, y = 12.0, 20.0, 545.0, 50.0, 70.0
    blocks = []
    for p in paras:
        text = _forms(p) if variant == "forms" else p
        rs, line = [], []
        def flush():
            nonlocal y
            if not line:
                return
            t = " ".join(line); w = measure(t) * size; y += pitch
            rs.append(Row([Piece(t, [x1 - w, y - size, x1, y + 0.3 * size], base=y)], [x1 - w, y - size, x1, y + 0.3 * size]))
        for w in text.split():
            if line and measure(" ".join(line + [w])) * size > x1 - x0:
                flush(); line = []
            line.append(w)
        flush(); y += pitch * 0.5
        blocks.append(Block("para", [x0, rs[0].box[1], x1, rs[-1].box[3]], rs, align="right", size=size))
    page = Page(595.0, 842.0, blocks)
    keep = pdf._Subset.to_unicode
    if variant == "latin":
        def tu(self):
            code = self.code
            self.code = {(g, _latin(t)): v for (g, t), v in code.items()}
            try:
                return keep(self)
            finally:
                self.code = code
        pdf._Subset.to_unicode = tu
    elif variant == "none":
        def tu(self):
            code = self.code; self.code = {}
            try:
                return keep(self)
            finally:
                self.code = code
        pdf._Subset.to_unicode = tu
    try:
        pdf.write(out, [page], [face], [face], mark=False)
    finally:
        pdf._Subset.to_unicode = keep
    return y < 800


def chrome_pdf(out: Path, paras: list[str], font: str, work: Path):
    import html
    import subprocess
    f = paths.sub("fonts", "test", FONTS[font])
    h = work / f"{out.stem}.html"
    h.write_text(f"<!doctype html><html dir=rtl lang=fa><meta charset=utf-8><style>@page{{size:A4;margin:20mm}}"
                 f"@font-face{{font-family:K;src:url('{f.as_uri()}')}}body{{font-family:K;font-size:12pt;line-height:1.6}}"
                 f"</style><body>" + "".join(f"<p>{html.escape(p)}</p>" for p in paras) + "</body></html>", encoding="utf-8")
    chrome = os.environ.get("KHATKHAN_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={work / 'profile'}",
                    f"--print-to-pdf={out}", h.as_uri()], capture_output=True, timeout=120, check=True)


def make_pdfs():
    from khatkhan.tmp import tempdir
    d = pdf_dir(); d.mkdir(parents=True, exist_ok=True)
    if (d / "articles.jsonl").exists():
        return rows(d / "articles.jsonl")          # shared by every run and other tools: never written again
    arts = articles()
    with open(d / "articles.jsonl", "w", encoding="utf-8") as w:
        for a in arts:
            w.write(json.dumps(a, ensure_ascii=False) + "\n")
    with tempdir("levels-pdf") as work:
        for a in arts:
            for p in PRODUCERS:
                f = d / f"{a['id']}-{p}.pdf"
                if f.exists():
                    continue
                kind, font = p.split("-")
                if kind == "khatkhan":
                    khatkhan_pdf(f, a["paras"], font)
                elif kind == "chrome":
                    chrome_pdf(f, a["paras"], font, work)
                else:
                    khatkhan_pdf(f, a["paras"], "vazirmatn", font)
            print("pdfs", a["id"], flush=True)
    return arts


def pdfjs_texts(files: list[Path]) -> dict:
    """Each PDF's page texts as pdf.js (the browser page's extractor) gives them, if node and pdfjs-dist are at hand:
    KHATKHAN_PDFJS names a node_modules folder holding pdfjs-dist; else browser/'s own, once `npm ci` has run there."""
    import subprocess
    nm = os.environ.get("KHATKHAN_PDFJS") or str(Path(__file__).resolve().parents[1] / "browser" / "node_modules")
    if not (Path(nm) / "pdfjs-dist").exists():
        return {}
    js = Path(__file__).with_name("pagesets_pdfjs.mjs")
    r = subprocess.run(["node", str(js), nm] + [str(f) for f in files], capture_output=True, text=True, timeout=600)
    if r.returncode:
        print("pdf.js failed:", r.stderr[-500:], flush=True); return {}
    return json.loads(r.stdout)


def check_pdfs():
    """Every page of every PDF: its text by PDFium (and by pdf.js where at hand), and the page read from its picture
    as `khatkhan convert` renders it (2,600 px on the long side), so the text layer's verdict can be scored either way.
    One row per page to pdf/rows.jsonl; the verdict itself is taken at table time (verdicts())."""
    from khatkhan import textlayer
    from khatkhan.pdf import Scan
    d = pdf_dir()
    arts = [json.loads(l) for l in open(d / "articles.jsonl", encoding="utf-8")]
    out = run_dir("pdf", "rows.jsonl"); out.parent.mkdir(parents=True, exist_ok=True)
    done = {x["id"] for x in rows(out)}
    files = [d / f"{a['id']}-{p}.pdf" for a in arts for p in PRODUCERS]
    js = pdfjs_texts([f for f in files if not any(x.startswith(f.stem + ":") for x in done)])
    r = None
    for k, a in enumerate(arts):
        for p in PRODUCERS:
            f = d / f"{a['id']}-{p}.pdf"
            t0 = time.perf_counter(); texts = textlayer.page_texts(f); t1 = time.perf_counter()
            for i, text in enumerate(texts):
                key = f"{a['id']}-{p}:{i + 1}"
                if key in done:
                    continue
                row = dict(id=key, article=a["id"], producer=p, part="tune" if k < len(arts) // 2 else "report", page=i + 1,
                           pages=len(texts), ms_text=round(1000 * (t1 - t0) / len(texts), 2), text=text)
                jt = js.get(str(f))
                if jt and i < len(jt):
                    row["pdfjs"] = jt[i]
                if r is None:
                    r = reader()
                img, _ = Scan([f]).image(i)
                t4 = time.perf_counter(); ls = r.read_page(img); t5 = time.perf_counter()
                row.update(s_read=round(t5 - t4, 3), load=round(os.getloadavg()[0], 1), lines=[line_row(l) for l in ls])
                with open(out, "a", encoding="utf-8") as w:
                    w.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(key, len(ls), "lines", f"{t5 - t4:.2f} s", flush=True)


def verdicts(rs, field="text"):
    """khatkhan.textlayer's verdict on each row's text (field "pdfjs": pdf.js's), with its time in ms."""
    from khatkhan import textlayer
    words = textlayer.word_list(paths.sub("models", MODEL))
    for x in rs:
        if field not in x:
            continue
        t0 = time.perf_counter(); v = textlayer.check(x[field], words); t1 = time.perf_counter()
        x[field + "_v"] = v; x[field + "_ms"] = 1000 * (t1 - t0)
    return rs


def text_lines(text: str) -> list[dict]:
    """A text layer as read lines: sure (it has no confidence), one per line of the extracted text."""
    return [dict(text=l, conf=None, dmin=None) for l in text.replace("\r", "").split("\n") if l.strip()]


def pdf_rows(part=None):
    d = pdf_dir()
    arts = {a["id"]: a for a in (json.loads(l) for l in open(d / "articles.jsonl", encoding="utf-8"))}
    rs = verdicts(verdicts([x for x in rows(run_dir("pdf", "rows.jsonl")) if part in (None, x["part"])]), "pdfjs")
    return arts, rs


def pdf_table(part=None, field="text") -> list[str]:
    arts, rs = pdf_rows(part)
    rs = [x for x in rs if field in x]
    name = {"text": "PDFium", "pdfjs": "pdf.js"}[field]
    out = [f"| producer | pages | {name}: passed | why not | words known as they are / backwards % (mean) "
           "| text if taken: chars wrong per line / per page % | words right / found % | numbers silently wrong "
           "| read from the picture: chars wrong per line / per page % | words right % |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for p in PRODUCERS:
        g = [x for x in rs if x["producer"] == p]
        if not g:
            continue
        T = sum((score_item(arts[x["article"]]["paras"], text_lines(x[field])) for x in g), Counter())
        R = sum((score_item(arts[x["article"]]["paras"], x["lines"]) for x in g), Counter())
        kinds = Counter(x[field + "_v"].kind for x in g if not x[field + "_v"].take)
        pc = lambda A, e, n: f"{100 * A[e] / A[n]:.2f}" if A[n] else "-"  # noqa: E731
        out.append(f"| {p} | {len(g)} | {sum(x[field + '_v'].take for x in g)} | {', '.join(f'{k} {n}' for k, n in kinds.most_common()) or '-'} | "
                   f"{100 * np.mean([x[field + '_v'].hit for x in g]):.0f} / {100 * np.mean([x[field + '_v'].hit_back for x in g]):.0f} | "
                   f"{pc(T, 'lE', 'lN')} / {pc(T, 'pE', 'pN')} | {100 * (1 - T['wE'] / max(T['wN'], 1)):.1f} / {100 * T['hit'] / max(T['wN'], 1):.1f} | "
                   f"{T['nSilent']} of {T['nTrue']} | {pc(R, 'lE', 'lN')} / {pc(R, 'pE', 'pN')} | {100 * (1 - R['wE'] / max(R['wN'], 1)):.1f} |")
    return out


def pdf_level(part=None, field="text"):
    """Born-digital pages as Khatkhan would treat them: ((per item, seconds, loads) taken, (...) read from the picture)."""
    arts, rs = pdf_rows(part)
    taken, read_ = ([], [], []), ([], [], [])
    for x in rs:
        units = arts[x["article"]]["paras"]
        t = (x["ms_text"] + x[field + "_ms"]) / 1000
        if x[field + "_v"].take:
            taken[0].append(score_item(units, text_lines(x[field]))); taken[1].append(t); taken[2].append(x.get("load", 0))
        else:
            read_[0].append(score_item(units, x["lines"])); read_[1].append(t + x["s_read"]); read_[2].append(x.get("load", 0))
    return taken, read_


# ------------------------------------------------------------------------------------------------------------------
# The table

HEAD = ("| level | set | items | public | chars wrong per line % [95 % CI] | chars wrong per page % [95 % CI] | words right / found % "
        "| numbers silently wrong (of true numbers) | lines flagged % | time median / p90 | load |")


def table() -> str:
    out = [HEAD, "|" + "---|" * (HEAD.count("|") - 1)]
    pub = {"pdf": "can be (made from Wikipedia text and open fonts)", "books": "yes (Wikisource)",
           "persianml": "yes (licence 'other')", "persianml-news": "yes (licence 'other')", "photos": "can be (generated)", "sur-lines": "can be (CC0)",
           "sur-pages": "yes (Wikisource)", "constitution": "yes (Wikisource)", "lankaran": "yes (Wikisource)",
           **{k: v.public for k, v in EXTRA.items()}}
    file = lambda s, run="": EXTRA[s].file(run) if s in EXTRA else run_dir("read", f"{READ_AS.get(s, s)}{run}.jsonl")  # noqa: E731
    for lv, s in LEVELS:
        if s == "pdf":
            if not run_dir("pdf", "rows.jsonl").exists():
                continue
            for field, name in (("text", "PDFium"), ("pdfjs", "pdf.js")):
                taken, read_ = pdf_level("report", field)      # the half the check's thresholds were not set on
                n = len(taken[0]) + len(read_[0])
                if not n:
                    continue
                out.append(f"| 1 | pdf ({name}), text taken | {len(taken[0])} of {n} pages | {pub[s]} | {row_cells(*taken, unit='ms')} |")
                if read_[0]:
                    out.append(f"| 1 | pdf ({name}), refused: read from the picture | {len(read_[0])} of {n} pages | | {row_cells(*read_)} |")
            continue
        if not file(s).exists():
            continue
        per, secs, loads = EXTRA[s].score() if s in EXTRA else score_set(s)
        two = file(s, "-time2")
        if two.exists():
            # the faster of the two passes, page by page: the machine is shared (load 7-14 on 2026-12-19) and the same
            # page took up to 1.6 times longer from pass to pass, always with the same text
            ids = {it["id"] for it in items(s)} if s not in EXTRA else None
            one = [x for x in rows(file(s)) if ids is None or x["id"] in ids]
            t2 = {x["id"]: x for x in rows(two)}
            pairs = [(min(x["s"], t2[x["id"]]["s"]), min(x.get("load", 0), t2[x["id"]].get("load", 0))) for x in one if x["id"] in t2]
            secs, loads = [a for a, _ in pairs] or secs, [b for _, b in pairs] or loads
        unit = "line" if s == "sur-lines" else "page"
        out.append(f"| {lv} | {s} | {len(per)} {unit}s | {pub[s]} | {row_cells(per, secs, loads, unit)} |")
    return "\n".join(out)


def main(a: list[str]):
    cmd = a[0] if a else "table"
    sets = [x for x in a[1:] if not x.startswith("--")] or [s for _, s in LEVELS if s != "pdf" and s not in READ_AS]
    if cmd == "pdfs":
        make_pdfs(); check_pdfs()
        print("\n".join(pdf_table()))
    elif cmd == "read":
        read(sets)
    elif cmd == "time2":
        read(sets, "-time2")
    elif cmd == "table":
        t = table()
        if run_dir("pdf", "rows.jsonl").exists():
            for part in ("tune", "report"):
                for field, name in (("text", "PDFium"), ("pdfjs", "pdf.js")):
                    t += f"\n\nLevel 1 by producer, {part} half (12 articles), text by {name}:\n\n" + "\n".join(pdf_table(part, field))
        print(t)
        if "--md" in a:
            Path(a[a.index("--md") + 1]).write_text(t + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])

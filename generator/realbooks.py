"""Training lines from real book scans whose text was typed separately: Persian Wikisource (the page's proofread
text) and Ganjoor (the verses of the poems linked to a page of the printed edition they were typed from).

    python -m generator.realbooks heldout                  # write the held-out books' text to KHATKHAN_DATA/exclude/
    python -m generator.realbooks match [--workers W]      # cut and match every page; KHATKHAN_DATA/real/
    python -m generator.realbooks stats                    # lines kept and dropped, per book
    python -m generator.realbooks sheet OUT [N]            # a contact sheet of kept lines with their labels

How a page is matched. The reader (k4) finds and reads the lines. The page's true text is taken as one run of
words, whatever its line breaks (many Wikisource pages join a paragraph into one line). Each reading is matched to
the stretch of true text it is closest to, cut at word ends, and kept only if
  - at most MAX_CER of its characters differ (the reading is a pointer to the true text, not the label),
  - no stretch of one to three true words is left between it and the matched line next to it in the text, which is
    what a word the line finder cut off at a line's end leaves behind (a whole unmatched line leaves more),
  - its label passes the evaluation filter and fits the alphabet, and the reader took no raised note out of it.
The label is the true text, never the reading; lines that do not match cleanly are dropped.
Every page's result is written as it is done; a restart skips done pages.
"""
from __future__ import annotations

import json
import os
import pickle
import random
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from khatkhan import alphabet, bidi, paths

MAX_CER = 0.25
MIN_CHARS = 4
QUALITY = (3, 4)       # Wikisource: proofread (3) and validated (4); problematic and unproofread pages are skipped

# Whole books kept out of training for evaluation, text and all (decided 2026-11-28). Other printings of Chahar
# Maqala and of Charand-o-Parand (Sur-e Esrafil's column) are evaluated on.
HELD_OUT = {
    "Sur-e_Esrafil_15_Ṣafar_1327_8_März_1909",
    "قانون_اساسی_(مطبعه_شاهنشاهی،_۱۳۲۵_قمری)",
    "سرگذشت_وزیر_خان_لنکران_-_میرزا_فتحعلی_آخوندزاده_-_نشر_لوزک",
    "Azari-zabane-bastan",
    "Parcham-kasravi-01-01",
    "تاریخ_مختصر_احزاب_سیاسی_پس_از_شهریور_ماه_۱۳۲۰",
    "Majlis_Melli_1",
    "سه_قطره_خون",
    "اسیر_فروغ_فرخزاد",
    "Shahriyarane_Gomnam",
    "ChaharMaqaleh",
    "CharandVaParand",
}
# lithographs, calligraphy and handwriting: out of scope (printed only)
OUT_OF_SCOPE = {"SalaamaanWaAbsaal"}


# --------------------------------------------------------------------------------------------------------------
# True text

def _strip_templates(s: str) -> str:
    """Wikisource markup to the words printed on the page. Couplets {{ب|a|b}} become two lines; formatting templates
    keep their last argument; page headers ({{سصم|right|centre|left}}) keep their parts; anything else is dropped."""
    s = re.sub(r"<pagequality[^>]*/>", "", s)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<ref[^>/]*/>", "", s)
    refs = re.findall(r"<ref[^>]*>(.*?)</ref>", s, flags=re.S)
    s = re.sub(r"<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = s + "\n" + "\n".join(refs)          # footnotes are printed at the page's foot
    s = re.sub(r"\[\[(?:پرونده|File|تصویر|Image):[^\]]*\]\]", "", s)
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", s)
    s = re.sub(r"<[^>]+>", "\n", s)
    for _ in range(4):      # innermost templates first
        def tpl(m):
            parts = [p.strip() for p in m.group(1).split("|")]
            name, args = parts[0], [p for p in parts[1:] if "=" not in p or p.startswith("=")]
            if name in ("ب", "ب۱", "بیت", "وب۲"):
                return "\n" + "\n".join(a for a in args if a) + "\n"
            if name in ("سصم", "RunningHeader", "تت"):
                return "\n" + "\n".join(a for a in args if a) + "\n"
            if not args:
                return "\n"
            return args[-1]
        s = re.sub(r"\{\{([^{}]*)\}\}", tpl, s)
    s = re.sub(r"\{\||\|\}|^\|-.*$|^!", "\n", s, flags=re.M)
    s = re.sub(r"'''?|^[:;*#=]+|=+$", "", s, flags=re.M)
    s = s.replace("&nbsp;", " ").replace("__NOTOC__", "")
    return s


def page_words(wikitext: str) -> list[str]:
    from generator.text import clean
    return clean(_strip_templates(wikitext)).split()


# --------------------------------------------------------------------------------------------------------------
# Sources: (book id, page key, image loader, true words)

WS = lambda: paths.sub("wikisource")
GJ = lambda: paths.sub("ganjoor")


def ws_books() -> list[str]:
    out = []
    for d in sorted(WS().iterdir()):
        if (d / "done").exists() and d.name not in HELD_OUT and d.name not in OUT_OF_SCOPE:
            out.append(d.name)
    return out


def gj_books() -> list[str]:
    return sorted(d.name for d in GJ().iterdir() if (d / "poems.jsonl").exists()) if GJ().exists() else []


def ws_pages(book: str):
    d = WS() / book
    meta = json.load(open(d / "meta.json"))
    scan = d / meta["file"].replace(" ", "_")
    if not scan.exists():
        scan = d / meta["file"]
    if scan.suffix.lower() != ".pdf":
        return              # DjVu: no ddjvu on this machine
    for l in open(d / "pages.jsonl", encoding="utf-8"):
        p = json.loads(l)
        if p.get("missing") or p.get("quality") not in QUALITY:
            continue
        words = page_words(p["wikitext"])
        if len(words) >= 5:
            yield p["page"], (lambda n=p["page"]: pdf_page(scan, n)), words


def gj_pages(book: str):
    d = GJ() / book
    by_page = {}
    for l in open(d / "poems.jsonl", encoding="utf-8"):
        p = json.loads(l)
        for pg in p["pages"]:
            by_page.setdefault(pg, []).append(p)
    for pg in sorted(by_page):
        f = d / "pages" / (pg[1:] + ".jpg")
        if not f.exists():
            continue
        from generator.text import clean
        words = []
        for p in by_page[pg]:       # a page holds the end of one poem and the start of the next: all their verses
            for v in p["verses"]:
                words += clean(v[3]).split()
        yield pg, (lambda f=f: cv2.imread(str(f))), words


def pdf_page(pdf: Path, n: int) -> np.ndarray | None:
    """The page at its scan's own resolution (the largest image on it), long side kept to 2,400 px."""
    info = subprocess.run(["pdfimages", "-list", "-f", str(n), "-l", str(n), str(pdf)], capture_output=True,
                          text=True).stdout.splitlines()[2:]
    px = max((max(int(r.split()[3]), int(r.split()[4])) for r in info if len(r.split()) > 4), default=0)
    long_side = min(max(px, 1600), 2400)
    png = subprocess.run(["pdftoppm", "-f", str(n), "-l", str(n), "-singlefile", "-png", "-scale-to", str(long_side),
                          str(pdf)], capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) if png else None


# --------------------------------------------------------------------------------------------------------------
# Matching

def _norm(s: str) -> str:
    """For matching only: marks and the half-space ignored, digits as Latin."""
    from generator.lines import Exclude
    return Exclude.norm(s)


def match_page(lines, words: list[str]):
    """[(line index, label, cer)] for the readings that match a clean stretch of the true words."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz import fuzz
    nw = [_norm(w) for w in words]
    starts, pos = [], 0
    for w in nw:
        starts.append(pos); pos += len(w) + 1
    joined = " ".join(nw)
    cands = []
    for i, l in enumerate(lines):
        r = _norm(l.text)
        if len(r.replace(" ", "")) < MIN_CHARS:
            continue
        al = fuzz.partial_ratio_alignment(r, joined, score_cutoff=50)
        if al is None:
            continue
        # the stretch cut at word ends: try each start and end word near the alignment's ends
        a = max(0, np.searchsorted(starts, al.dest_start, "right") - 1)
        b = max(a, np.searchsorted(starts, al.dest_end, "left") - 1)
        best = None
        for s in range(max(0, a - 1), min(len(nw), a + 2)):
            for e in range(max(s, b - 1), min(len(nw), b + 2)):
                t = " ".join(nw[s:e + 1])
                d = Levenshtein.distance(r, t)
                if best is None or d < best[0]:
                    best = (d, s, e)
        d, s, e = best
        cer = d / max(len(" ".join(nw[s:e + 1])), 1)
        cands.append((s, e, i, cer))
    # one reading per stretch of text: overlapping matches keep the closer one
    cands.sort(key=lambda c: c[3])
    taken, kept = np.zeros(len(nw), bool), []
    for s, e, i, cer in cands:
        if taken[s:e + 1].any():
            continue
        taken[s:e + 1] = True
        kept.append((s, e, i, cer))
    kept.sort()
    out = []
    for k, (s, e, i, cer) in enumerate(kept):
        if cer > MAX_CER:
            continue
        left = s - (kept[k - 1][1] + 1) if k else None
        right = (kept[k + 1][0] - e - 1) if k + 1 < len(kept) else None
        if any(g is not None and 1 <= g <= 3 for g in (left, right)):
            continue        # a word or three of true text left unread beside it: probably cut off this line
        out.append((i, " ".join(words[s:e + 1]), cer))
    return out


def same_digits(reading: str, label: str) -> bool:
    """The same digits in the same order. The first 200-line check (2026-11-28) found labels missing what the line
    shows: a verse number in the margin («۲۰۵»), a footnote marker «(۱)»; the 25 % character rule let them through."""
    d = lambda t: re.sub(r"\D", "", _norm(t))
    return d(reading) == d(label)


def edges_agree(reading: str, label: str) -> bool:
    """The first and the last word of the label close to the reading's. The same check found a label with a word the
    line does not show («غیرقابل» for a printed «قابل», the word cut at the line before)."""
    from rapidfuzz.distance import Levenshtein
    r, t = _norm(reading).split(), _norm(label).split()
    if not r or not t:
        return False
    return all(Levenshtein.normalized_distance(a, b) <= 0.34 for a, b in ((r[0], t[0]), (r[-1], t[-1])))


class Matcher:
    def __init__(self, threads: int = 2):
        from khatkhan.reader import Reader
        from generator.lines import Exclude
        self.r = Reader(paths.sub("models", "khatkhan-k4"), notes=True, threads=threads)
        self.ex = Exclude.load()
        self.idx = {c: i for i, c in enumerate(self.r.table)}     # the reader's own letters (k4's rec.dict.txt)

    def page(self, img, words):
        from khatkhan.reader import crop_quad
        from generator.render import _to48
        lines = self.r.read_page(img)
        res, why = [], {"read": len(lines)}
        for i, label, cer in match_page(lines, words):
            l = lines[i]
            vis = bidi.to_visual(label)
            reason = None
            if l.notes:
                reason = "note"
            elif any(c not in self.idx for c in vis):
                reason = "alphabet"
            elif self.ex.bad(label):
                reason = "excluded"
            elif not same_digits(l.text, label):
                reason = "digits"
            elif not edges_agree(l.text, label):
                reason = "edges"
            elif l.quad is None or (l.box[3] - l.box[1]) < 14:
                reason = "small"
            if reason:
                why[reason] = why.get(reason, 0) + 1
                continue
            crop = _to48(crop_quad(img, l.quad))
            ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
            res.append((jpg.tobytes(), vis, label, round(cer, 3), l.text))
        why["kept"] = len(res)
        return res, why


def _book_job(args):
    """One share of a book: the pages whose number in the book's list falls in this share (big books are split so
    no worker is left with a 3,000-page book at the end)."""
    src, book, share, shares, threads = args
    out = paths.sub("real", src)
    out.mkdir(parents=True, exist_ok=True)
    tag = book if shares == 1 else f"{book}~{share}"
    if (out / f"{tag}.done").exists() or (out / f"{book}.done").exists():
        return tag, "skip"
    done = set()
    for f in out.glob(f"{book}*.jsonl"):        # pages done under any share, or by an earlier unsplit run
        if f.stem != book and not f.stem.startswith(book + "~"):
            continue
        for l in open(f, encoding="utf-8"):
            try:
                done.add(str(json.loads(l)["page"]))
            except Exception:
                pass
    m = Matcher(threads)
    pages = ws_pages(book) if src == "wikisource" else gj_pages(book)
    total = {}
    with open(out / f"{tag}.pkl", "ab") as fd, open(out / f"{tag}.jsonl", "a", encoding="utf-8") as fl:
        for k, (key, load, words) in enumerate(pages):
            if k % shares != share or str(key) in done:
                continue
            img = load()
            if img is None:
                why = {"unreadable": 1}; res = []
            else:
                res, why = m.page(img, words)
            for r in res:       # the lines first, then the log line that marks the page done
                pickle.dump(r + (book, key), fd)
            fd.flush(); os.fsync(fd.fileno())
            fl.write(json.dumps({"page": key, **why}, ensure_ascii=False) + "\n"); fl.flush()
            for k2, v in why.items():
                total[k2] = total.get(k2, 0) + v
    (out / f"{tag}.done").write_text(json.dumps(total) + "\n")
    return tag, total


PAGES_PER_SHARE = 250


def match(workers: int = 5):
    from multiprocessing import get_context
    books = [("wikisource", b) for b in ws_books()] + [("ganjoor", b) for b in gj_books() if (GJ() / b / "done").exists()]
    jobs = []
    for src, b in books:
        f = (WS() / b / "pages.jsonl") if src == "wikisource" else (GJ() / b / "poems.jsonl")
        n = sum(1 for _ in open(f))
        shares = max(1, -(-n // PAGES_PER_SHARE))
        jobs += [(n / shares, (src, b, i, shares, 2)) for i in range(shares)]
    jobs = [j for _, j in sorted(jobs, key=lambda x: -x[0])]
    with get_context("spawn").Pool(workers) as pool:
        for tag, r in pool.imap_unordered(_book_job, jobs):
            print(tag, r, flush=True)


def load(path: Path, logged_pages: set | None = None):
    """The kept lines of one book: (jpg, visual label, label, cer, book, page). A record written after the page's
    log line was not (a crash between the two) is still whole; a torn last record is ignored."""
    out = []
    with open(path, "rb") as f:
        while True:
            try:
                out.append(pickle.load(f))
            except EOFError:
                break
            except Exception:
                break
    return out


# --------------------------------------------------------------------------------------------------------------
# Held-out text, stats, sheet

def heldout():
    """The held-out books' true text into KHATKHAN_DATA/exclude/heldout_wikisource.txt, so the evaluation filter keeps
    it out of every training source (generated lines included); then rebuild the filter."""
    from generator.lines import Exclude
    out = []
    for book in sorted(HELD_OUT):
        d = WS() / book
        if not (d / "pages.jsonl").exists():
            print("missing", book); continue
        for l in open(d / "pages.jsonl", encoding="utf-8"):
            p = json.loads(l)
            if p.get("wikitext"):
                out += [s for s in _strip_templates(p["wikitext"]).split("\n") if len(s.split()) >= 2]
    p = paths.sub("exclude", "heldout_wikisource.txt")
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(len(out), "lines ->", p)
    Exclude(Exclude.sources()).save()
    print("filter rebuilt")


def stats():
    for src in ("wikisource", "ganjoor"):
        d = paths.sub("real", src)
        if not d.exists():
            continue
        tot = {}
        for f in sorted(d.glob("*.jsonl")):
            t = {}
            for l in open(f, encoding="utf-8"):
                for k, v in json.loads(l).items():
                    if k != "page":
                        t[k] = t.get(k, 0) + v
            n = sum(1 for l in open(f))
            print(f"{src:10} {f.stem[:40]:40} pages {n:5} read {t.get('read', 0):7} kept {t.get('kept', 0):7}"
                  f" ({100 * t.get('kept', 0) / max(t.get('read', 1), 1):.0f} %)")
            for k, v in t.items():
                tot[k] = tot.get(k, 0) + v
        print(src, tot)


def sheet(out: Path, n: int = 60):
    files = sorted(paths.sub("real").rglob("*.pkl"))
    lines = [r for f in files for r in load(f)]
    rng = random.Random(0)
    pick = rng.sample(lines, min(n, len(lines)))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sheet.jsonl", "w", encoding="utf-8") as f:
        for k, r in enumerate(pick):
            im = cv2.imdecode(np.frombuffer(r[0], np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out / f"{k:03d}.png"), im)
            f.write(json.dumps({"file": f"{k:03d}.png", "label": r[2], "cer": r[3], "reading": r[4], "book": r[5], "page": r[6]},
                               ensure_ascii=False) + "\n")
    print(len(lines), "lines;", len(pick), "written to", out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "heldout":
        heldout()
    elif cmd == "match":
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 5
        match(w)
    elif cmd == "stats":
        stats()
    elif cmd == "sheet":
        sheet(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 60)

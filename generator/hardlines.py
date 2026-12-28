"""Real book lines the reader still gets wrong, read again by a model that sees only the picture.

realbooks.py keeps a line when the reader of its day (k4) came close to the true text: 45 % of 462,631 lines were dropped,
13,768 of them for their digits. What trains the reader is therefore the print it could read already. Here pages are drawn
from the same books, the current reader reads them, and the lines it does not read as the typed text has them are cut out
for a blind reading. A line trains when the blind reader was sure of it (decided 2026-12-24: a second source is not needed).

    python -m generator.hardlines pool OUT [PAGES] [--workers W] [--per-book K] [--only SOURCE]   # pages read, hard lines cut out; resumable
    python -m generator.hardlines sheets OUT [LINES] [--typed]  # numbered sheets of 8 lines, in batches of 20 sheets
    python -m generator.hardlines compare OUT                 # the readings beside both sources: OUT/compared.jsonl
    python -m generator.hardlines pages OUT                   # whole pages read blind: their lines found by the reader, OUT/pages/lines.jsonl
    python -m generator.hardlines labels OUT NAME             # both kinds as training lines: KHATKHAN_DATA/agreed/NAME.pkl

Books held out for evaluation are not in the lists, and every line passes the evaluation filter. OUT lies in KHATKHAN_DATA.
"""
from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from khatkhan import paths

PER, SHEETS = 8, 20
TEXT = 0.7              # below this score a crop held no print to read: all 37 empty ones of the first 320 (Nastaliq, pictures), 4 others
NOT_JOINING = "اآدذرزژوۀأإؤ"


def norm(t: str) -> str:
    """One form for comparing: letters and spacing as printed, one kind of dash, Persian digits and letters."""
    t = unicodedata.normalize("NFC", t).translate(str.maketrans("يىك٠١٢٣٤٥٦٧٨٩0123456789", "ییک" + "۰۱۲۳۴۵۶۷۸۹" * 2))
    t = re.sub(r"[–—−]", "-", t.replace("ـ", ""))
    t = " ".join(t.split())
    return "".join(c for i, c in enumerate(t) if not (c == "‌" and i and t[i - 1] in NOT_JOINING))


def letters(t: str) -> str:
    """Letters and digits alone: no spacing, no marks, no signs."""
    return "".join(c for c in norm(t) if c.isalnum())


def pdf_page(pdf, n: int):
    """realbooks.pdf_page with PDFium in place of poppler, which this machine has lost: the page at its scan's resolution,
    the long side 1,600 to 2,400 px."""
    import pypdfium2 as P
    import pypdfium2.raw as raw
    d = P.PdfDocument(str(pdf)); p = d[n - 1]
    px = max((max(o.get_px_size()) for o in p.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=3)), default=0)
    im = p.render(scale=min(max(px, 1600), 2400) / max(p.get_size()), rev_byteorder=False, force_bitmap_format=raw.FPDFBitmap_BGR).to_numpy()[:, :, :3].copy() if n <= len(d) else None
    d.close()
    return im


def _pages(name):
    def get(book):
        from generator import realbooks as B
        return (B.ws_pages if name == "wikisource" else B.gj_pages)(book)
    return get


def _books(name):
    def get():
        from generator import realbooks as B
        return (B.ws_books if name == "wikisource" else B.gj_books)()
    return get


# a source of pages: its books, and book -> (page, load() -> picture, the words of its typed text or None). Another one is
# added by filling both before pool() is called, in a module of its own that the pool's processes import too
SOURCES = {"wikisource": _books("wikisource"), "ganjoor": _books("ganjoor")}
PAGES = {"wikisource": _pages("wikisource"), "ganjoor": _pages("ganjoor")}


def _job(a):
    out, src, book, keys, threads = a
    from generator import realbooks as B
    from generator.lines import Exclude
    from khatkhan.reader import Reader, crop_quad
    f = Path(out) / "pool" / f"{src}-{book}.jsonl"
    done = {json.loads(l)["page"] for l in open(f, encoding="utf-8")} if f.exists() else set()
    if set(keys) <= done:
        return book, 0
    r, ex, n = Reader(paths.sub("models", "khatkhan-k6"), threads=threads), Exclude.load(), 0
    B.pdf_page = pdf_page
    B.MAX_CER = 0.6                # the reader may be far off here; the blind reading decides
    for key, load, words in PAGES[src](book):
        if str(key) not in keys or str(key) in done:
            continue
        img = load()
        if img is None:
            continue
        lines = r.read_page(img); label = {i: (t, c) for i, t, c in B.match_page(lines, words)} if words else {}
        rows, c = [], Counter(lines=len(lines))
        H, W = img.shape[:2]
        for i, l in enumerate(lines):
            t, cer = label.get(i, (None, None))
            x0, y0, x1, y1 = l.box
            if l.quad is None or y1 - y0 < 14 or x1 - x0 < 0.06 * W or len(letters(l.text)) < 3:
                c["small"] += 1; continue
            if ex.bad(l.text) or t and ex.bad(t):
                c["evaluation"] += 1; continue
            if t and letters(t) == letters(l.text) and not re.search(r"\d", t):
                c["read right"] += 1; continue
            c["hard"] += 1
            h = y1 - y0
            see = img[max(0, int(y0 - 0.2 * h)):min(H, int(y1 + 0.2 * h)), max(0, int(x0 - 12)):min(W, int(x1 + 12))]
            name = f"{src}-{book}-{key}-{i:03d}".replace("/", "_")
            for kind, im in (("see", see), ("crop", crop_quad(img, l.quad))):
                (Path(out) / kind).mkdir(exist_ok=True)
                cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(Path(out) / kind / f"{name}.jpg")
            rows.append(dict(id=name, src=src, book=book, khatkhan=l.text, conf=round(l.conf, 3), dmin=l.weakest_digit, typed=t, cer=cer and round(cer, 3)))
        with open(f, "a", encoding="utf-8") as w:
            w.write(json.dumps(dict(page=str(key), count=c, hard=rows), ensure_ascii=False) + "\n")
        n += 1
    return book, n


def pool(out: Path, pages: int, workers: int, per: int, only: str | None = None):
    from multiprocessing import get_context
    (out / "pool").mkdir(parents=True, exist_ok=True)
    rng, jobs = random.Random(20), []
    for src, books in SOURCES.items():
        for b in books() if only in (None, src) else ():
            keys = [str(k) for k, _, _ in PAGES[src](b)]
            if keys:
                jobs.append((str(out), src, b, rng.sample(keys, min(per, len(keys))), 2))
    rng.shuffle(jobs)
    n = 0
    with get_context("spawn").Pool(workers) as p:
        for b, k in p.imap_unordered(_job, jobs):
            n += k; print(b, k, n, flush=True)
            if n >= pages:
                break


def pooled(out: Path) -> list:
    return [h for f in sorted((out / "pool").glob("*.jsonl")) for l in open(f, encoding="utf-8") for h in json.loads(l)["hard"]]


def sheets(out: Path, n: int, typed: bool = False):
    """Lines not yet on a sheet, the books in turn so that no book fills a batch."""
    meta = [json.loads(f.read_text()) for f in sorted((out / "sheets").glob("*/lines.json"))]
    used = {m["id"] for b in meta for m in b}
    by = defaultdict(list)
    for h in pooled(out):
        # with a typed text the lines where it and the reader have other letters: of 214 such lines the blind reading took
        # the typed text's side 110 times, the reader's 85 and neither 19 times: neither of them can be trusted alone
        if h["id"] not in used and h["conf"] >= TEXT and (not typed or h["typed"] and letters(h["typed"]) != letters(h["khatkhan"])):
            by[h["book"]].append(h["id"])
    rng = random.Random(21); ids = []
    for v in by.values():
        rng.shuffle(v)
    while any(by.values()) and len(ids) < n:
        ids += [v.pop() for v in by.values() if v]
    ids = ids[:n]
    for b in range(0, len(ids), PER * SHEETS):
        name = f"b{len(meta) + b // (PER * SHEETS) + 1:03d}"; d = out / "sheets" / name; d.mkdir(parents=True)
        rows = []
        for s, k in enumerate(range(b, min(b + PER * SHEETS, len(ids)), PER), 1):
            ims = [cv2.imdecode(np.fromfile(out / "see" / f"{i}.jpg", np.uint8), cv2.IMREAD_COLOR) for i in ids[k:min(k + PER, b + PER * SHEETS)]]
            ims = [cv2.resize(m, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
                   for m in ims for f in [min(1400 / m.shape[1], 80 / m.shape[0])]]
            w, strip = max(m.shape[1] for m in ims) + 80, []
            for q, m in enumerate(ims, 1):
                row = np.full((m.shape[0] + 14, w, 3), 255, np.uint8); row[7:7 + m.shape[0], w - m.shape[1] - 5:w - 5] = m
                cv2.putText(row, str(q), (8, row.shape[0] // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
                strip += [row, np.full((3, w, 3), 160, np.uint8)]
                rows.append(dict(id=ids[k + q - 1], sheet=f"s{s:02d}", n=q))
            cv2.imwrite(str(d / f"s{s:02d}.png"), np.vstack(strip))
        (d / "lines.json").write_text(json.dumps(rows, ensure_ascii=False))
        print(name, len(rows))


def compare(out: Path):
    rows = {h["id"]: h for h in pooled(out)}
    c, res = Counter(), []
    for f in sorted((out / "readings").glob("*.jsonl")):
        at = {(m["sheet"], m["n"]): m["id"] for m in json.loads((out / "sheets" / f.stem / "lines.json").read_text())}
        for l in open(f, encoding="utf-8"):
            x = json.loads(l); h = rows[at[x["sheet"], int(x["n"])]]
            t = x["text"]; e = lambda o, g=letters: bool(o) and bool(g(t)) and g(o) == g(t)  # noqa: E731,B023
            k = ("empty" if not letters(t) else "typed and Khatkhan" if e(h["typed"]) and e(h["khatkhan"]) else "typed" if e(h["typed"]) else
                 "Khatkhan" if e(h["khatkhan"]) else "alone, no typed text" if not h["typed"] else "alone")
            c[k, bool(x["sure"])] += 1
            res.append(dict(h, read=t, sure=bool(x["sure"]), agrees=k, whole=e(h["typed"], norm) or e(h["khatkhan"], norm)))
    with open(out / "compared.jsonl", "w", encoding="utf-8") as w:
        w.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)
    print(f"{len(res)} lines\n| the blind reading has the letters of | sure | not sure |\n|---|---|---|")
    for k in sorted({k for k, _ in c}):
        print(f"| {k} | {c[k, True]} | {c[k, False]} |")


def pages(out: Path):
    """Each printed line of a page read whole, found among the lines the reader cuts out of the picture: the two are each
    other's nearest, and no other text on the page is nearly as near. Unmatched lines are left out, never guessed."""
    from rapidfuzz.distance import Levenshtein

    from khatkhan.reader import Reader, crop_quad
    d = out / "pages"; (d / "crop").mkdir(exist_ok=True)
    f = d / "lines.jsonl"; done = {json.loads(l)["page"] for l in open(f, encoding="utf-8")} if f.exists() else set()
    r, book = Reader(paths.sub("models", "khatkhan-k6"), threads=4), {p["id"]: p["book"] for p in json.loads((d / "pages.json").read_text())}
    for g in sorted((d / "text").glob("*.json")):
        if g.stem in done:
            continue
        T = [x for x in json.loads(g.read_text())["lines"] if letters(x["text"])]
        img = cv2.imread(str(d / "img" / f"{g.stem}.png")); L = [l for l in r.read_page(img) if l.quad is not None and letters(l.text)]
        D = np.array([[Levenshtein.normalized_distance(letters(x["text"]), letters(l.text)) for l in L] for x in T]).reshape(len(T), len(L))
        rows = []
        for i, x in enumerate(T):
            if not len(L):
                break
            j = int(D[i].argmin())
            if D[i, j] > 0.35 or D[:, j].argmin() != i or np.sum(D[i] < D[i, j] + 0.2) > 1 or np.sum(D[:, j] < D[i, j] + 0.2) > 1:
                continue
            name = f"{g.stem}-{j:03d}"; cv2.imencode(".jpg", crop_quad(img, L[j].quad), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(d / "crop" / f"{name}.jpg")
            rows.append(dict(id=name, book=book[g.stem], khatkhan=L[j].text, conf=round(float(L[j].conf), 3), read=x["text"], sure=bool(x["sure"])))
        with open(f, "a", encoding="utf-8") as w:
            w.write(json.dumps(dict(page=g.stem, lines=len(T), rows=rows), ensure_ascii=False) + "\n")
        print(g.stem, len(T), "read,", len(L), "found,", len(rows), "matched", flush=True)


DIGITS = "۰۱۲۳۴۵۶۷۸۹", "0123456789"


def label(read: str, khatkhan: str) -> str | None:
    """The blind reading as the training labels are written. The readers were told to write every digit in its Persian
    form and every dash as a hyphen, so which form was printed comes from the reader's own reading of the line; where the
    two hold other numbers and the printed form is in doubt, no label."""
    t = " ".join(read.replace("ـ", "").split())
    t = re.sub(r" +([.،؛:؟!»)\]])", r"\1", re.sub(r"([«(\[]) +", r"\1", t))
    # typewriters set a raised «ء» for the hamza above and a straight quote for the tanwin: the letter that is meant
    t = re.sub(r"هء(?![آ-ی])", "هٔ", re.sub(r"(?<!قر)(?<!بر)(?<!جر)اء(?=[بپتثجچحخدذرزژسشصضطظعغفقکگلمنهی])", "أ", re.sub(r"وء(?=[آ-ی])", "ؤ", t)))
    if t.count('"') % 2:
        t = re.sub(r'(?<=[آ-ی]ا)"(?![آ-ی])', "ً", t, count=1)
    dig = lambda s: [c for c in s if c.isdecimal()]  # noqa: E731
    a, b = dig(t), dig(khatkhan)
    if len(b) > len(a):          # most often a raised note number, which the readers leave out: such a label teaches losing digits
        return None
    if any(c in DIGITS[1] for c in a + b):
        if [int(c) for c in a] != [int(c) for c in b]:
            return None
        it = iter(b); t = "".join(next(it) if c.isdecimal() else c for c in t)
    da, db = re.findall(r"[-–—−]", t), re.findall(r"[-–—−]", khatkhan)
    if len(da) == len(db):
        it = iter(db); t = re.sub(r"[-–—−]", lambda m: next(it), t)
    return t


def note_marks(out: Path) -> dict:
    """Raised note numbers a second look found, by the reading they belong to: {reading: [(word before, number)]}. The
    first readings left them out; k6 lost 12 of the 13 on 38 book pages (2026-12-24)."""
    res = defaultdict(list)
    for f in sorted((out / "notes").glob("*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if "page" in r:
                T = [x["text"] for x in json.loads((out / "pages" / "text" / f"{r['page']}.json").read_text())["lines"]]
                at = {i: t for i, t in enumerate(T)}
            else:
                at = {x["n"]: x["text"] for x in map(json.loads, open(out / "readings" / f"{r['batch']}.jsonl", encoding="utf-8")) if x["sheet"] == r["sheet"]}
            for m in r["marks"]:
                k = m["line"] if "page" in r else m["n"]
                if m["raised"] and k in at:
                    res[at[k]].append((m["after"], m["mark"]))
    return res


def with_marks(t: str, marks: list) -> str | None:
    """The label with its raised numbers after their words; None when a word is not there exactly once."""
    for after, mark in marks:
        at = [m.end() for m in re.finditer(r"(?<![\w\u200c])" + re.escape(after) + r"(?![\w\u200c])", t)] if after else []
        if len(at) != 1:
            return None
        t = t[:at[0]] + mark + t[at[0]:]
    return t


def outvoted(r: dict) -> bool:
    """Do the typed text and k6 change a letter of the blind reading in one same way? Of 30 lines where all three
    differ, proofread by a person (2026-12-24), the blind reading was wrong in 8: this finds 7 of them, and 4 of the
    22 right ones."""
    from generator.relabel import changes, letters as plain
    a = plain(r["read"])
    return bool(r.get("typed")) and bool(changes(a, plain(r["typed"])) & changes(a, plain(r["khatkhan"])))


def labels(out: Path, name: str):
    from generator.lines import Exclude
    from generator.render import _to48
    from khatkhan import alphabet, bidi
    import pickle
    ex, (_, idx), c, same = Exclude.load(), alphabet.load(), Counter(), Counter()
    src = [(out / "crop", json.loads(l)) for l in open(out / "compared.jsonl", encoding="utf-8")]
    f = out / "pages" / "lines.jsonl"
    # every fifth page stays out of training: the measure of what the new reader gained on these books' print
    src += [(out / "pages" / "crop", x) for l in open(f, encoding="utf-8") for r in [json.loads(l)] if int(r["page"][1:]) % 5 != 4
            for x in r["rows"]] if f.exists() else []
    marks = note_marks(out)
    dst = paths.sub("agreed"); dst.mkdir(parents=True, exist_ok=True); tmp = dst / f"{name}.pkl.part"
    with open(tmp, "wb") as fd, open(out / f"{name}.jsonl", "w", encoding="utf-8") as w:
        for d, r in src:
            c["lines"] += 1
            if not r["sure"] or "�" in r["read"] or not letters(r["read"]):
                c["not sure"] += 1; continue
            if outvoted(r):
                c["typed text and k6 against it"] += 1; continue
            # pages read later have their marks in the text, in braces: taken out for the comparison with k6's digits,
            # which misses nearly every mark, and put back after it
            put = [(w, m) for w, m in re.findall(r"([^\s{}]+)\{([^{}]+)\}", r["read"])] + marks.get(r["read"], [])
            t = label(re.sub(r"\{[^{}]*\}", "", r["read"]), r["khatkhan"])
            if t is None and put:                # k6 may have read the mark: no more digits than the marks make
                t = label(re.sub(r"\{[^{}]*\}", "", r["read"]), re.sub(r"\d", "", r["khatkhan"])) \
                    if not re.search(r"\d", re.sub(r"\{[^{}]*\}", "", r["read"])) else None
            if t is None:
                c["digits in doubt"] += 1; continue
            t = with_marks(t, put)
            if t is None:
                c["note mark not placed"] += 1; continue
            c["with a note mark"] += bool(put)
            if "@" in t or ex.bad(t):
                c["evaluation or private"] += 1; continue
            vis = bidi.to_visual(t)
            if any(ch not in idx for ch in vis):
                c["alphabet"] += 1; continue
            im = cv2.imdecode(np.fromfile(d / f"{r['id']}.jpg", np.uint8), cv2.IMREAD_COLOR)
            pickle.dump((cv2.imencode(".jpg", _to48(im), [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes(), vis, t, r["id"]), fd)
            w.write(json.dumps(dict(id=r["id"], book=r["book"], label=t, khatkhan=r["khatkhan"]), ensure_ascii=False) + "\n")
            c["kept"] += 1
            same["as k6 reads it" if t == r["khatkhan"] else "other letters" if letters(t) != letters(r["khatkhan"]) else "other spacing, marks or signs"] += 1
    tmp.rename(dst / f"{name}.pkl"); (dst / f"{name}.json").write_text(json.dumps(dict(c, **same), ensure_ascii=False, indent=1))
    print(dict(c), dict(same))


def main(a):
    opt = lambda k, d: int(a[a.index(k) + 1]) if k in a else d  # noqa: E731
    if len(a) < 2:
        print(__doc__)
    elif a[0] == "pool":
        pool(Path(a[1]), int(a[2]) if len(a) > 2 and a[2].isdigit() else 700, opt("--workers", 3), opt("--per-book", 8), a[a.index("--only") + 1] if "--only" in a else None)
    elif a[0] == "sheets":
        sheets(Path(a[1]), int(a[2]) if len(a) > 2 else 1600, "--typed" in a)
    elif a[0] == "compare":
        compare(Path(a[1]))
    elif a[0] == "pages":
        pages(Path(a[1]))
    elif a[0] == "labels":
        labels(Path(a[1]), a[2])


if __name__ == "__main__":
    main(sys.argv[1:])

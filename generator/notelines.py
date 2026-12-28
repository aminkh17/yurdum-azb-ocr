"""Put the raised footnote numbers back into the labels of the real book lines.

    python -m generator.notelines plan SEEN OUT.jsonl            # what to do with each line that may carry one
    python -m generator.notelines write PLAN SRC DST             # KHATKHAN_DATA/SRC -> DST: labels mended, unsure lines dropped
    python -m generator.notelines tall PLAN SEEN SRC DST [N]     # the number reader's lines, cut taller from the pages

SEEN: a folder with full-*.jsonl, the marks khatkhan.raised saw on every training page. generator/realbooks takes each
Wikisource <ref> out of the running text and Ganjoor's text has none, so 4,896 of 202,846 Wikisource labels run over a printed
number they do not have. A number is put in only where three things agree: the place (the <ref>, or for Ganjoor the letters the
mark stands beside), the picture (a mark was seen there), and the count (it follows the others on its page). A line that
should carry a mark and does not pass is dropped, as a line with a mark nobody can place.
"""
from __future__ import annotations

import json
import pickle
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from khatkhan import bidi, numbers as N, paths

FA = "۰۱۲۳۴۵۶۷۸۹"
SURE = 0.8
NEAR = 4            # letters between the place the text gives and the place the picture gives
CROWDED = 0.15      # a Ganjoor book with marks on more of its lines: a line without one seen is not trusted either


def bare(s: str) -> str:
    from generator.realbooks import _norm
    return _norm(s).replace(" ", "")


def ref_places(wikitext: str):
    """(the page's text as `bare` gives it, [offset of each <ref> in it])"""
    from generator.realbooks import _strip_templates
    from generator.text import clean
    pat = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S)
    mark = "ژژژژ"
    refs = pat.findall(wikitext)
    body = _strip_templates(pat.sub(mark, wikitext))
    s = bare(clean(body))
    parts = s.split(mark)
    if len(parts) != len(refs) + 1:
        return None, []
    at, n = [], 0
    for p in parts[:-1]:
        n += len(p); at.append(n)
    return "".join(parts), at


def index_in(label: str, k: int) -> int:
    """The place in `label` where `k` of its bare letters are behind."""
    for j in range(len(label) + 1):
        if len(bare(label[:j])) >= k:
            return j
    return len(label)


def places(rd, crop) -> list[tuple[str, float]]:
    """(character, its middle as a share of the width) as the reader emits them, left to right."""
    from khatkhan.reader import REC_H, rec_preprocess
    w = int(np.ceil(REC_H * crop.shape[1] / crop.shape[0])); bw = max(16, -(-w // 8) * 8)
    idx = rd.rec.run(None, {rd.rec.get_inputs()[0].name: rec_preprocess(crop, bw)[None]})[0][0].argmax(1)
    return [(rd.table[i], (t + .5) * bw / len(idx) / w) for t, i in enumerate(idx) if i and (t == 0 or i != idx[t - 1])]


def letter_at(rd, crop, x: float, label: str) -> int | None:
    """How many bare letters of `label` stand before (right of) a mark at `x`; the reader's own digits are passed over."""
    from rapidfuzz.distance import Levenshtein
    em = places(rd, crop)
    if not em:
        return None
    # to the edge of a word: the widest white near the mark
    right = "".join(c for c, p in em if p > x)
    read, want = bare(bidi.to_logical(right)), bare(label)
    whole = bare(bidi.to_logical("".join(c for c, _ in em)))
    if Levenshtein.normalized_distance(whole, want) > 0.3:
        return None
    k = len(read)
    for op in Levenshtein.opcodes(whole, want):
        if op.src_start <= k <= op.src_end:
            return min(op.dest_end, op.dest_start + (k - op.src_start))
    return k


def word_edges(label: str) -> list[int]:
    """Bare-letter counts at which a word of `label` ends."""
    out, n = [], 0
    for w in label.split():
        n += len(bare(w)); out.append(n)
    return out


def pages(seen: Path):
    for f in sorted(Path(seen).glob("full-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            yield json.loads(l)


def value(d: str) -> int:
    return int(N.latin(d))


def plan(seen, out):
    from khatkhan.reader import Reader, crop_quad
    from generator import realbooks as B
    rd = Reader(paths.sub("models", "khatkhan-k7"), threads=4)
    labels = defaultdict(lambda: defaultdict(list))
    root = paths.sub("real-clean-2")
    for f in sorted(root.rglob("*.pkl")):
        for r in B.load(f):
            labels[f.parent.name, r[5]][str(r[6])].append(r[2])
    by = defaultdict(dict)
    for p in pages(seen):
        by[p["at"][0], p["at"][1]][p["at"][2]] = p
    total = Counter()
    with open(out, "w", encoding="utf-8") as fo:
        for (src, book), P in sorted(by.items()):
            c = Counter()
            put = lambda page, label, do, new=None: (c.update([do]), fo.write(json.dumps(
                dict(at=[src, book, page], label=label, do=do, new=new), ensure_ascii=False) + "\n"))
            wiki = {}
            if src == "wikisource":
                for l in open(B.WS() / book / "pages.jsonl", encoding="utf-8"):
                    j = json.loads(l)
                    if str(j["page"]) in P:
                        wiki[str(j["page"])] = ref_places(j["wikitext"])
            marked = sum(any(x >= SURE for x in r[2]) for p in P.values() for r in p["rows"]) / max(1, sum(p["lines"] for p in P.values()))
            loader = {str(k): load for k, load, _ in (B.ws_pages if src == "wikisource" else B.gj_pages)(book)}
            for page, p in P.items():
                rows = {r[4]: r for r in p["rows"] if r[4]}
                text, refs = wiki.get(page, ("", []))
                need, unsure = [], src == "wikisource" and text is None
                for lab in dict.fromkeys(labels[src, book][page]):
                    b = bare(lab); at = []
                    if refs:
                        a = text.find(b)
                        if a < 0 or text.find(b, a + 1) >= 0:
                            put(page, lab, "not found in a page with notes, dropped"); continue
                        # a note at the very start of the line stands at the end of the one before
                        at = [(k, r - a) for k, r in enumerate(refs) if a < r <= a + len(b)]
                    if at or lab in rows:
                        need.append((lab, at, rows.get(lab)))
                    elif unsure:
                        put(page, lab, "notes of the page not placed, dropped")
                    elif src == "ganjoor" and marked > CROWDED:
                        put(page, lab, "no mark seen in a crowded book, dropped")
                if not need:
                    continue
                if refs or not unsure and src == "wikisource":
                    # the count: what the page's marks say about its first number
                    off = Counter()
                    for lab, at, r in need:
                        if r and len(at) == len(r[0]):
                            for (k, _), d in zip(at, r[0][::-1]):        # marks are left to right, notes right to left
                                off[value(d) - k] += 1
                    first = off.most_common(1)[0] if off else (None, 0)
                    first = first[0] if first[1] >= 2 or first == (1, 1) else None
                    for lab, at, r in need:
                        if not at:
                            put(page, lab, "mark seen, none in the text, dropped" if max(r[2]) >= SURE else "speck, kept")
                        elif not r or len(r[0]) != len(at):
                            put(page, lab, "marks seen and notes differ, dropped")
                        elif first is None or not 0 < first + at[-1][0] < 100:
                            put(page, lab, "no count, dropped")
                        elif any(value(d) != first + k and not str(first + k).startswith(str(value(d))) and s >= SURE
                                 for (k, _), d, s in zip(at, r[0][::-1], r[2][::-1])):
                            put(page, lab, "another number seen, dropped")
                        else:
                            img = loader[page]() if page in loader else None
                            crop = crop_quad(img, np.float32(r[5]).reshape(4, 2))
                            got = [letter_at(rd, crop, x, lab) for x in r[1][::-1]]
                            if any(g is None or abs(g - n) > NEAR for g, (_, n) in zip(got, at)):
                                put(page, lab, "place differs, dropped"); continue
                            new = lab
                            for k, n in reversed(at):
                                j = index_in(lab, n); new = new[:j] + N.raise_digits(str(first + k)) + new[j:]
                            put(page, lab, "mended", new)
                else:
                    seq = sorted(((r[5][1] // 12, -x, value(d), id(r), i) for r in p["rows"] for i, (d, x) in enumerate(zip(r[0], r[1]))))
                    seq = [(round(a), b, v, q, i) for a, b, v, q, i in seq]
                    good = set()
                    for i, s in enumerate(seq):
                        if i and seq[i - 1][2] == s[2] - 1 or i + 1 < len(seq) and seq[i + 1][2] == s[2] + 1:
                            good.add((s[3], s[4]))
                    for lab, _, r in need:
                        if any((id(r), i) not in good or s < SURE for i, s in enumerate(r[2])):
                            put(page, lab, "mark not in the count, dropped"); continue
                        img = loader[page](); crop = crop_quad(img, np.float32(r[5]).reshape(4, 2)); new, ok, edges = lab, True, word_edges(lab)
                        for d, x in zip(r[0], r[1]):                  # left to right: the last place in the label first
                            g = letter_at(rd, crop, x, lab)
                            e = min(edges, key=lambda e: abs(e - g)) if g is not None else None
                            if e is None or abs(e - g) > 1:
                                ok = False; break
                            j = index_in(lab, e); new = new[:j] + N.raise_digits(d) + new[j:]
                        put(page, lab, "mended" if ok else "place differs, dropped", new if ok else None)
            total += c; print(src, book, dict(c), flush=True)
    print("all", dict(total))


def kept_out(P: dict) -> set:
    """Every tenth page with a mended line, whole, for the test: 27 of the 34 raised numbers of the blind-read pages were on
    lines k7 had trained on with the right label (and it read 1 of the 34), so those cannot judge k8."""
    import hashlib
    return {k[:3] for k, r in P.items() if r["new"] and int(hashlib.md5("|".join(k[:3]).encode()).hexdigest(), 16) % 10 == 0}


def load_plan(f) -> dict:
    return {(*r["at"], r["label"]): r for r in map(json.loads, open(f, encoding="utf-8"))}


def write(plan_file, src, dst):
    from generator.lines import Exclude
    from generator.packed import files
    from generator.realbooks import load
    from generator.relabel import write as save
    P, ex, total = load_plan(plan_file), Exclude.load(), Counter()
    test = kept_out(P)
    for f in files(src):
        rows = []
        for r in load(f):
            if (f.parent.name, r[5], str(r[6])) in test:
                total["kept out for the test"] += 1; continue
            q = P.get((f.parent.name, r[5], str(r[6]), r[2]))
            if q and "dropped" in q["do"]:
                total["dropped"] += 1; continue
            if q and q["new"]:
                new = N.lower(q["new"]).translate(str.maketrans("0123456789", FA)) if not re.search("[0-9]", q["label"]) else N.lower(q["new"])
                if ex.bad(new):
                    total["evaluation text"] += 1; continue
                r = (r[0], bidi.to_visual(new), new, *r[3:]); total["mended"] += 1
            rows.append(r); total["kept"] += 1
        save(dst, src, f, rows)
    print(dict(total))


def tall(plan_file, seen, src, dst, n=20000):
    """Lines with a number in the label, the mended ones, and as many without any (`n` at most), broken print first."""
    from generator import realbooks as B
    from khatkhan.reader import crop_quad
    from rapidfuzz import fuzz, process
    P = load_plan(plan_file); test = kept_out(P); out = paths.sub(dst); out.mkdir(parents=True, exist_ok=True)
    rng, want, plain = random.Random(5), defaultdict(list), []
    for f in sorted(paths.sub(src).rglob("*.pkl")):
        for r in B.load(f):
            k = (f.parent.name, r[5], str(r[6])); q = P.get((*k, r[2]))
            if k in test or q and "dropped" in q["do"]:
                continue
            if q and q["new"]:
                want[k].append((r[2], q["new"], "mended"))
            elif re.search(r"\d", r[2]):
                want[k].append((r[2], r[2], "number"))
            else:
                plain.append((0 if q else 1, rng.random(), k, r[2]))        # a speck that is no number first
    have = sum(map(len, want.values()))
    for _, _, k, lab in sorted(plain)[:min(n, have)]:
        want[k].append((lab, lab, "none"))
    c, books = Counter(), defaultdict(set)
    for k in want:
        books[k[:2]].add(k[2])
    seen_pages = {tuple(p["at"]): p for p in pages(seen) if tuple(p["at"]) in want}
    for (s, book), ks in sorted(books.items()):
        f = out / f"{s}-{book}.pkl"
        if f.exists():
            continue
        rows = []
        for key, load, _ in (B.ws_pages if s == "wikisource" else B.gj_pages)(book):
            k = (s, book, str(key)); p = seen_pages.get(k)
            if str(key) not in ks or p is None:
                continue
            img = load()
            if img is None:
                continue
            quads = {r[4]: r[5] for r in p["rows"] if r[4]}
            names = [B._norm(t[4]) for t in p["text"]]
            for lab, new, kind in want[k]:
                if lab in quads:
                    q = np.float32(quads[lab]).reshape(4, 2)
                else:
                    m = process.extractOne(B._norm(lab), names, scorer=fuzz.ratio, score_cutoff=85)
                    if m is None:
                        c["line not found"] += 1; continue
                    x0, y0, x1, y1 = p["text"][m[2]][:4]; q = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                crop = N.prepare(crop_quad(img, N.taller(q)))
                ok, jpg = cv2.imencode(".jpg", ((crop + 1) * 127.5).round().astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append((jpg.tobytes(), N.tokens(bidi.to_visual(new)), new, (s, book, str(key)), kind)); c[kind] += 1
        part = f.with_suffix(".part")
        with open(part, "wb") as fd:
            for r in rows:
                pickle.dump(r, fd)
        part.rename(f); print(book, len(rows), flush=True)
    print(dict(c))


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "plan":
        plan(*a)
    elif sys.argv[1] == "write":
        write(*a)
    else:
        tall(*a[:4], *(int(x) for x in a[4:]))

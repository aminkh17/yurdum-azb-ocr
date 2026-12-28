"""Dev and test lines for the Nastaliq reader, and the readers read on them, timed.

    python -m bench.nreader make dev|test                      # KHATKHAN_DATA/runs/<RUN>/sets/<set> (resumable, font by font)
    python -m bench.nreader read SET MODEL [MODEL ...] [--tag T]  # readings item by item, models taken in turn
    python -m bench.nreader table SET MODEL [MODEL ...]        # characters wrong, clean and damaged; ms a line

Sets (drawn by bench/common.py: a page of 20 lines drawn large, brought down to an ink height,
clean and as a phone photo, scan or copy (scansim, one damage per page), cut by Khatkhan's line finder, or by the line's
own box with the finder's margins where it did not find the line whole):
  dev   IranNastaliq 2.001 (the training face, text it never saw) and Gulzar (OFL, held out of training): tuning and the
        choice between runs only
  test  IranNastaliq 1.001 (a version the reader never saw; version 3 is sold, not given away): read once, at the end
  fa_printed  bench/sets.py's printed Persian lines (6,669), each picture read as one line: what the
        Nastaliq reader does to ordinary print when the script finder sends it the wrong line
  fontlines  the 2026-12-15 baseline lines (KHATKHAN_DATA/runs/2026-12-15-lines/sets/fontlines), Nastaliq and the two
        ordinary faces IRNazanin and Vazirmatn, read in place, never redrawn (not published: fonts of unclear licence)
Ink heights 16, 24 and 32 px, a page each in turn: 16 px is the earlier baseline's largest, and Nastaliq's ink box is
about twice its letter bodies, so 24-32 px is where a page scanned at 200-300 dpi puts it. The damage turns with the
page too, so damaged 16-px lines are all photos, 24-px scans and 32-px copies: per size, "damaged" is one kind of
damage; over all sizes the three are mixed about equally.

Text: half the lines are half-lines of verse from the Ganjoor poems generator/nastaliq.py keeps out of training (id
ending in 0; dev takes the even ones, test the odd ones), half are Persian Wikipedia pieces outside the 60,000
sentences training lines are cut from, a third of them with a number. No Latin letters.

Models: `k5c` is KHATKHAN_DATA/models/khatkhan-k5c; any other name is a folder in KHATKHAN_DATA/runs/<RUN>/models (rec.onnx,
rec.dict.txt, rec.json). No word model, 4 threads, one line at a time; the models take turns item by item, so a busy
second of the shared machine favours none of them. Scoring: bench/score.py's folded CER.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter

import cv2
import numpy as np

from bench import score as S
from bench import sets as BS
from bench.common import _quad, draw, drawable, pct, pick, reader, rows
from khatkhan import paths

RUN = "2026-12-18-nastaliq-reader"
THREADS = 4
PAGES, PER_PAGE = 13, 20
SIZES = (16, 24, 32)
DAMAGE = ("photo", "scan", "copy")
SETS = {
    "dev": {"IranNastaliq-2.001": ("fonts", "train", "IranNastaliq.ttf"),
            "Gulzar": ("fonts", "dev-nastaliq", "Gulzar-Regular.ttf")},
    "test": {"IranNastaliq-1.001": ("fonts", "test-nastaliq", "IranNastaliq-v1.ttf")},
}
FONTLINES = ("IranNastaliq", "NotoNastaliqUrdu[wght]", "IRNazanin", "Vazirmatn[wght]")


def run_dir(*parts):
    return paths.sub("runs", RUN, *parts)


def texts(name):
    """next(k, ok): the k-th line's text for this set, every character in ok."""
    from generator.generate import wiki
    from generator.nastaliq import verses
    from generator.text import wiki_sentences
    rng = random.Random({"dev": 1218, "test": 2412}[name])
    vs = verses(held=True)[{"dev": 0, "test": 1}[name]::2]
    rng.shuffle(vs)
    known = set(wiki())
    plain, num = [], []
    for s in wiki_sentences(paths.sub("text", "wiki", "fa-00001.parquet"), 200000, random.Random(77)):
        if s in known or re.search(r"[A-Za-zً-ْ]", s):
            continue
        w = s.split()
        if len(w) < 5:
            continue
        k = rng.randint(0, len(w) - 5)
        t = " ".join(w[k:k + rng.randint(4, 8)])
        (num if re.search(r"\d", t) else plain).append(t)
    rng.shuffle(plain); rng.shuffle(num)

    def take(k, ok):
        while True:
            t = vs.pop() if k % 2 == 0 else num.pop() if k % 6 == 1 else plain.pop()
            if set(t) <= ok:
                return t
    return take


def make(name):
    from generator import fonts as FT
    from generator.scanned import padded
    from khatkhan.reader import crop_quad
    from scansim import simulate
    out = run_dir("sets", name); (out / "crops").mkdir(parents=True, exist_ok=True)
    f = out / "lines.jsonl"
    done = {r["font"] for r in rows(f) if r.get("last")}
    kept = [r for r in rows(f) if r["font"] in done]
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    det, stream = reader("k5c"), texts(name)
    for fname, fpath in SETS[name].items():
        font = FT.Font(paths.sub(*fpath)); ok = drawable(font)
        tt = [[stream(k, ok) for k in range(PER_PAGE)] for _ in range(PAGES)]
        if fname in done:
            continue
        new = []
        for p in range(PAGES):
            big, boxes = draw(font, tt[p], 100 + p)
            th = float(np.median([b[3] - b[1] for b in boxes]))
            px = SIZES[p % len(SIZES)]
            for cond in ("clean", DAMAGE[p % len(DAMAGE)]):
                q = np.float32([_quad(b) for b in boxes]); pq = np.float32([padded(b) for b in boxes])
                both = np.concatenate([q, pq])
                if cond == "clean":
                    s = px / th
                    img = cv2.resize(big, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); both = both * s
                else:
                    kw = dict(seed=5000 + p, mode=cond)
                    _, qq, _ = simulate(big, both, long_side=2000, **kw)
                    got = float(np.median(np.linalg.norm(qq[:len(q), 3] - qq[:len(q), 0], axis=1)))
                    img, both, _ = simulate(big, both, long_side=max(64, round(2000 * px / got)), **kw)
                q, pq = both[:len(q)], both[len(q):]
                found = [np.asarray(v, np.float32) for v in det.detect(img)]
                for k, t in enumerate(tt[p]):
                    hit = pick(found, q[k])
                    fn = f"{fname}_{px}_{cond}_{p:02d}_{k:02d}.png"
                    cv2.imwrite(str(out / "crops" / fn), crop_quad(img, pq[k] if hit is None else hit))
                    new.append(dict(id=f"{fname}:{px}:{cond}:{p}:{k}", font=fname, px=px, cond=cond, text=t, img=fn,
                                    found=hit is not None))
        new[-1]["last"] = True
        with open(f, "a", encoding="utf-8") as w:
            w.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new))
        print(name, fname, len(new), f"found whole {np.mean([r['found'] for r in new]):.2f}", flush=True)


def items(name):
    if name == "fa_printed":      # ordinary printed lines (bench/sets.py)
        for it in BS.items(name):
            yield dict(id=it["id"], src=it["src"], text=" ".join(it["truth"]["units"]),
                       meta=dict(font="fa_printed", px=0, cond="clean"))
        return
    if name == "fontlines":
        src = paths.sub("runs", "2026-12-15-lines", "sets", "fontlines")
        for r in rows(src / "lines.jsonl"):
            if r["font"] in FONTLINES:
                yield dict(id=r["id"], src=src / "crops" / r["img"], text=r["text"], meta=r)
        return
    d = run_dir("sets", name)
    for r in rows(d / "lines.jsonl"):
        yield dict(id=r["id"], src=d / "crops" / r["img"], text=r["text"], meta=r)


def model_dir(m):
    return paths.sub("models", "khatkhan-k5c") if m == "k5c" else run_dir("models", m)


class _Reader:
    def __init__(self, m):
        from khatkhan.reader import Reader
        self.r = Reader(model_dir(m), threads=THREADS)
        self.r.words = None; self.r.virastar = None
        warm = np.full((48, 400, 3), 255, np.uint8); cv2.putText(warm, "123", (40, 40), 0, 1, (0, 0, 0), 2)
        for _ in range(5):
            self.r.recognize([warm])

    def read(self, img, tight=True):
        t0 = time.perf_counter()
        l = self.r.read_line(img, tight=tight)
        return l.text, float(l.conf), round(1000 * (time.perf_counter() - t0), 2)


def read(name, models, tag=""):
    """tag: a second reading into read-<tag>/, e.g. a timing pass on a quiet machine."""
    its = list(items(name))
    files, done, rs = {}, {}, {}
    for m in models:
        f = run_dir("read-" + tag if tag else "read", m, f"{name}.jsonl"); f.parent.mkdir(parents=True, exist_ok=True)
        done[m] = {r["id"] for r in rows(f)}
        if any(i["id"] not in done[m] for i in its):
            rs[m], files[m] = _Reader(m), open(f, "a", encoding="utf-8")
    n = 0
    for it in its:
        todo = [m for m in rs if it["id"] not in done[m]]
        if not todo:
            continue
        img = BS.load(it["src"])
        for m in todo[n % len(todo):] + todo[:n % len(todo)]:
            text, conf, ms = rs[m].read(img, tight=name != "fa_printed")
            files[m].write(json.dumps(dict(id=it["id"], text=text, conf=round(conf, 4), ms=ms), ensure_ascii=False) + "\n")
            files[m].flush()
        n += 1
        if n % 500 == 0:
            print(name, n, flush=True)
    print(name, "read", n, "new; models", ", ".join(rs) or "none", flush=True)


def counts(truth, text):
    a = Counter()
    S.score_seq([truth], [dict(text=text, conf=1.0, dmin=None)] if text.strip() else [], True, a)
    return a["cE"], a["cN"]


def scores(name, m, keyf, tag=""):
    """{key: (CER %, lines, ms median, ms p90)} over the items read by model m."""
    got = {r["id"]: r for r in rows(run_dir("read-" + tag if tag else "read", m, f"{name}.jsonl"))}
    acc = {}
    for it in items(name):
        r = got.get(it["id"])
        if r is None:
            continue
        e, n = counts(it["text"], r["text"])
        a = acc.setdefault(keyf(it["meta"]), [0, 0, []])
        a[0] += e; a[1] += n; a[2].append(r["ms"])
    return {k: (100 * e / max(n, 1), len(ms), pct(ms, 50), pct(ms, 90)) for k, (e, n, ms) in acc.items()}


def table(name, models, tag=""):
    def key(meta):
        f = meta["font"]
        px = meta["px"]
        if name == "fontlines" and px != 16:
            return None
        return (f, px if name != "fontlines" else 16, "clean" if meta["cond"] == "clean" else "damaged")
    print(f"| set {name}: font | px | " + " | ".join(models) + " |\n|---|---|" + "---|" * len(models))
    res = {m: scores(name, m, key, tag) for m in models}
    keys = sorted({k for m in models for k in res[m] if k is not None})
    for f, px, cond in keys:
        print(f"| {f} {cond} | {px} | " + " | ".join(
            f"{res[m][(f, px, cond)][0]:.1f}" if (f, px, cond) in res[m] else "-" for m in models) + " |")
    # by font and condition over every size, and the time a line
    agg = {m: scores(name, m, lambda meta: (meta["font"], "clean" if meta["cond"] == "clean" else "damaged"), tag)
           for m in models}
    print("\nall sizes:")
    for k in sorted({k for m in models for k in agg[m]}):
        print(f"| {k[0]} {k[1]} | " + " | ".join(f"{agg[m][k][0]:.1f}" if k in agg[m] else "-" for m in models) + " |")
    for m in models:
        ms = [r["ms"] for r in rows(run_dir("read-" + tag if tag else "read", m, f"{name}.jsonl"))]
        print(f"{m}: {len(ms)} lines, ms a line median {pct(ms, 50):.1f} p90 {pct(ms, 90):.1f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    tag = ""
    if "--tag" in args:
        k = args.index("--tag"); tag = args[k + 1]; del args[k:k + 2]
    cmd = args[0]
    if cmd == "make":
        make(args[1])
    elif cmd == "read":
        read(args[1], args[2:], tag)
    elif cmd == "table":
        table(args[1], args[2:], tag)

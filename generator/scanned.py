"""Training lines cut from whole simulated scans: a generated page (generator/pages.py: Wikipedia text in the
training fonts, as prose, headings, lists, forms and tables) goes through the scan simulator (scansim), and each
line is cut out with the stock line finder's margins, as the reader will meet it.

    python -m generator.scanned make N [--workers W] [--seed S]   # N lines into KHATKHAN_DATA/scans/, in shards
    python -m generator.scanned sheet OUT                         # a contact sheet of cached lines with labels

Why a cache: a simulated page costs about a second per core for some 15-25 lines, so about 5 lines a second
against 40 for the line generator, and k3 trained on 900 lines a second (2026-11-27). The lines are made once on
a desktop's cores and read back during training (train.py --scans). Shards of 2,000 lines; a restart skips finished
shards. Every line's text passes the evaluation filter.
"""
from __future__ import annotations

import math
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from khatkhan import bidi, paths

# the stock line finder's margins round the ink, as shares of the ink height (generator/pages.py measured them)
PAD = dict(side=0.16, top=0.18, bottom=0.07)
SHARD = 2000


def padded(box):
    x0, y0, x1, y1 = box
    h = y1 - y0
    x0, y0 = x0 - PAD["side"] * h, y0 - PAD["top"] * h
    x1, y1 = x1 + PAD["side"] * h, y1 + PAD["bottom"] * h
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class Judge:
    """Whether a simulated line can still be read at all. A label on a line nobody can read teaches the reader to
    invent text: the first cache sheet (2026-11-27) had 4 blank and 6 blurred-out crops in 40, all with full labels.
    Blank ones have almost no contrast (under 40 grey levels between the 3rd and 97th percentile, readable ones 50 and
    up); blurred-out ones overlap readable ones on every simple sharpness measure, so k3 judges them: a line is
    dropped when k3 gets more than MAX_CER of its characters wrong (0.7 still let half-faded copies through). Lines k3 gets partly wrong
    stay: those are the ones to learn from."""
    MIN_CONTRAST = 45
    MAX_CER = 0.5

    def __init__(self):
        from khatkhan.reader import Reader
        self.r = Reader(paths.sub("models", "khatkhan-k3"), threads=1)
        self.r.words = None
        self.dropped = {"small": 0, "blank": 0, "unreadable": 0}

    def ok(self, crop48, vis) -> bool:
        from rapidfuzz.distance import Levenshtein
        g = cv2.cvtColor(crop48, cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(g, [3, 97])
        if hi - lo < self.MIN_CONTRAST:
            self.dropped["blank"] += 1
            return False
        got = self.r.recognize([crop48])[0][0]
        a, b = vis.replace("\u200c", "").replace(" ", ""), got.replace("\u200c", "").replace(" ", "")
        if Levenshtein.distance(a, b) > self.MAX_CER * max(len(a), 1):
            self.dropped["unreadable"] += 1
            return False
        return True


def cut(rng, img, quads, texts, judge: Judge | None = None):
    """[(crop at height 48, visual label, logical text)] for each quad of the simulated page. Corners jitter by 3 % of
    the box height, as a line finder's boxes do; crops under 14 px high are dropped (text some 11 px high: under
    10 px the generator's lines were often not readable by eye), and so are lines the judge finds unreadable."""
    from generator.render import _to48
    res = []
    for quad, text in zip(quads, texts):
        h = float(np.linalg.norm(quad[3] - quad[0]))
        quad = quad + np.float32([rng.gauss(0, 0.03) for _ in range(8)]).reshape(4, 2) * h
        cw, ch = int(round(np.linalg.norm(quad[1] - quad[0]))), int(round(np.linalg.norm(quad[3] - quad[0])))
        if cw < 8 or ch < 14:
            if judge is not None:
                judge.dropped["small"] += 1
            continue
        m = cv2.getPerspectiveTransform(np.float32(quad), np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]))
        crop = cv2.warpPerspective(img, m, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        c48, vis = _to48(crop), bidi.to_visual(text)
        if judge is not None and not judge.ok(c48, vis):
            continue
        res.append((c48, vis, text))
    return res


class Scanned:
    def __init__(self, seed: int):
        from generator.generate import Generator, wiki
        from generator.lines import Exclude
        self.seed = seed
        self.gen = Generator(seed)
        self.ex = Exclude.load()
        self.judge = Judge()
        self.sent = [s for s in wiki() if len(s.split()) >= 4]

    def page(self, i: int):
        from generator.pages import Page
        from scansim import simulate
        rng = random.Random(self.seed * 7_000_003 + i)
        self.gen.lines.rng = random.Random(rng.random())
        p = Page(rng, self.gen, self.sent).build()
        keep = [(b, t) for b, t in zip(p.boxes, p.texts) if t.strip() and not self.ex.bad(t)]
        if not keep:
            return [], {}
        img = cv2.cvtColor(np.asarray(p.img), cv2.COLOR_RGB2BGR)
        out, q, meta = simulate(img, np.float32([padded(b) for b, _ in keep]), rng=rng)
        return cut(rng, out, q, [t for _, t in keep], self.judge), meta


def _work(args):
    seed, shard, n, out = args
    dst = out / f"{seed}_{shard:05d}.pkl"
    if dst.exists():
        return shard, 0, 0, {}
    cv2.setNumThreads(1)
    S = Scanned(seed * 100_003 + shard)
    lines, i = [], 0
    while len(lines) < n:
        i += 1
        res, meta = S.page(i)
        for crop, vis, text in res:
            ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
            lines.append((jpg.tobytes(), vis, text, meta.get("mode", "")))
    tmp = dst.with_suffix(".part")
    with open(tmp, "wb") as f:
        pickle.dump(lines[:n], f)
    tmp.rename(dst)
    return shard, n, len(lines), dict(S.judge.dropped)


def make(n: int, workers: int, seed: int):
    from multiprocessing import get_context
    out = paths.sub("scans")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, s, SHARD, out) for s in range(math.ceil(n / SHARD))]
    with get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(_work, jobs):
            print("shard", *r, flush=True)


def load(shards: list[Path]):
    lines = []
    for p in shards:
        with open(p, "rb") as f:
            lines += pickle.load(f)
    return lines


def sheet(out: Path, n: int = 40):
    lines = load(sorted(paths.sub("scans").glob("*.pkl"))[:1])
    rng = random.Random(0)
    pick = rng.sample(lines, min(n, len(lines)))
    W = 1000
    rows = []
    for jpg, vis, text, mode in pick:
        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        im = im[:, :W] if im.shape[1] > W else cv2.copyMakeBorder(im, 0, 0, 0, W - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        rows.append(cv2.copyMakeBorder(im, 3, 3, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    cv2.imwrite(str(out), np.vstack(rows))
    for _, _, text, mode in pick:
        print(mode, text)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "make":
        w = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
        s = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
        make(int(a[1]), w, s)
    elif a[0] == "sheet":
        sheet(Path(a[1]))

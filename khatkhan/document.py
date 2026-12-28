"""From read lines to a document: what a Word file or a typed PDF needs to look like the scan.

    page = layout_page(img, lines, width_pt)      # one scanned page -> Page
    harmonise(pages, measure)                      # letter sizes settled over the whole document

The reader gives lines with boxes in reading order. Here they become rows (pieces of one printed line joined again),
rows become paragraphs and headings with their alignment, indent and spacing, the rest of the ink becomes pictures, and
the running head and page number are set apart. Everything is measured in the scan's pixels and turned into points by
the page's real size, so a writer needs no knowledge of the image.

Letter size comes from width, not height: a detector box is padded and a line of Persian is as tall as its tallest
letters happen to be, but the width of a whole line divided by the width of the same text in the output font is the size
at which that font fills the same space, which is exactly what keeps the lines and pages of the copy where they were.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import cv2
import numpy as np

from khatkhan import bidi

HOPELESS = 0.6      # a line scored under this is kept as a picture of the scan: a logo or ruined print, not text
NASTALIQ_HOPELESS = 0.7     # the same for a Nastaliq line by the Nastaliq reader's own score (Line.nread): on the dev lines
# (bench/nconvert.py ctable dev, word model on) 0.7 sent 6 of the 7 lines with over half their characters wrong to the
# pictures and none of the 843 with under a tenth wrong; 0.6 only 4 of the 7, and 0.8 lost 3 good lines
LINE_CONF, DIGIT_CONF = 0.90, 0.993     # as khatkhan/__main__.py: under these a line or a number is shown as unsure
A4_W, A4_H = 595.3, 841.9


@dataclass
class Piece:
    """Text read in one go, with where its ink stands."""
    text: str
    box: list                                   # x0, y0, x1, y1 of the ink, in points
    unsure: list = field(default_factory=list)  # (start, end) spans to mark
    base: float = 0.0                           # y of the baseline
    color: list = field(default_factory=list)   # r, g, b of the ink; empty for ordinary black
    ground: list = field(default_factory=list)  # r, g, b of a coloured strip it is printed on; empty for paper


@dataclass
class Row:
    """One printed line: pieces from right to left; a gap between two pieces is wider than a word space."""
    pieces: list
    box: list

    @property
    def base(self):
        return max(self.pieces, key=lambda p: p.box[2] - p.box[0]).base


@dataclass
class Block:
    kind: str                       # para, heading, table, image, head, foot
    box: list
    rows: list = field(default_factory=list)
    align: str = "both"             # right, center, left, both
    indent: float = 0.0             # first line, from the right, in points (negative: hanging)
    column: list = field(default_factory=lambda: [0.0, 0.0])     # x0, x1 of the text column it stands in
    size: float = 0.0               # letter size in points
    bold: bool = False
    pitch: float = 0.0              # baseline to baseline
    image: str | None = None        # file name of a picture
    text: str = ""                  # what the reader made of a picture it could not read, for the picture's description
    table: dict | None = None       # n_rows, n_cols, ruled, cells: [row, col, row_span, col_span, box, rows]


@dataclass
class Page:
    width: float
    height: float
    blocks: list                    # in reading order
    ground: list = field(default_factory=list)  # r, g, b of a page printed in colour all over; empty for paper
    marks: list = field(default_factory=list)   # small pictures (bullets, ornaments): [box, file name]
    rules: list = field(default_factory=list)   # printed lines: x0, y0, x1, y1
    turn: float = 0.0               # degrees the scan was turned to stand straight (level()); every box is in the
                                    # straightened page, so a scan laid under the text must be turned the same way

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        def rows(rs):
            return [Row([Piece(**p) for p in r["pieces"]], r["box"]) for r in rs]
        bl = []
        for b in d["blocks"]:
            b = dict(b, rows=rows(b["rows"]))
            if b.get("table"):
                b["table"] = dict(b["table"], cells=[c[:5] + [rows(c[5])] for c in b["table"]["cells"]])
            bl.append(Block(**b))
        return Page(d["width"], d["height"], bl, d.get("ground", []), d.get("marks", []), d["rules"], d.get("turn", 0.0))


def marks(line) -> list:
    """Every span of a Line that must be shown as unsure: the whole line when its score is low, else its unsure
    words and its numbers when a digit is weak (the same rule as `khatkhan read`)."""
    import re
    if line.conf < LINE_CONF or getattr(line, "nastaliq", False):
        return [(0, len(line.text))]
    spans = [tuple(s) for s in line.unsure]
    if line.weakest_digit is not None and line.weakest_digit < DIGIT_CONF:
        spans += [m.span() for m in re.finditer(r"\S*\d\S*", line.text)]
    out = []
    for a, b in sorted(set(spans)):
        if out and a < out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Ink

def ink_mask(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)


def _tighten(ink: np.ndarray, box):
    """(ink box, baseline) of a detected line. The baseline is the row most of the ink lies on, as in
    reader.raised_runs; the sides are the first and last columns with ink, specks left out."""
    H, W = ink.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    sub = ink[y0:y1, x0:x1]
    if sub.size and sub.any():
        band = sub.mean(1) > 0.8        # a rule or the edge of a coloured strip caught in the box, not letters
        if band.any() and not band.all():
            sub = sub * ~band[:, None]
    if sub.size == 0 or not sub.any():
        return list(map(float, box)), float(box[3])
    cols = np.flatnonzero(sub.sum(0) >= max(1, 0.04 * (y1 - y0)))
    rows = np.flatnonzero(sub.sum(1) >= 1)
    if not cols.size:
        return list(map(float, box)), float(box[3])
    prof = np.convolve(sub.sum(1).astype(float), np.ones(3), "same")
    h = y1 - y0
    lo = int(0.35 * h)                  # a band of dots or a kaf's bar above is never the baseline
    base = lo + int(prof[lo:].argmax()) if h > 6 else h
    return [float(x0 + cols[0]), float(y0 + rows[0]), float(x0 + cols[-1] + 1), float(y0 + rows[-1] + 1)], float(y0 + base + 1)


def _bullet(ink: np.ndarray, box, text: str):
    """The box of a list's bullet that the line finder took into the line and the reader passed over: a small round
    thing alone at the right end, half way up. Its ink would otherwise count as the line's width."""
    x0, y0, x1, y1 = (int(v) for v in box)
    sub, h = ink[y0:y1, x0:x1], y1 - y0
    if not text or not (text[0].isalpha() or text[0] in "«(\"") or sub.shape[1] < 3 * h or h < 8:
        return None
    on = sub.sum(0) > 0
    n = len(on) - 1
    while n > 0 and not on[n]:
        n -= 1
    a = n
    while a > 0 and on[a]:
        a -= 1
    g = a
    while g > 0 and not on[g]:
        g -= 1
    ys = np.flatnonzero(sub[:, a + 1:n + 1].sum(1))
    if not ys.size:         # print too faint for the ink mask
        return None
    w, t = n - a, ys[-1] - ys[0] + 1
    if a - g < 0.35 * h or not 0.1 * h <= w <= 0.6 * h or t > 1.6 * w or w > 1.6 * t or not 0.25 * h < (ys[0] + ys[-1]) / 2 < 0.85 * h:
        return None
    return [x0 + a + 1, y0 + int(ys[0]), x0 + n + 1, y0 + int(ys[-1]) + 1]


def _coloured(c) -> bool:
    """A printed colour, not grey, and not the yellow or brown of old paper."""
    h, s, v = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV)[0, 0]
    return bool(s > 70 and v > 40 and not (8 <= h <= 32 and v > 120))


def _rgb(c) -> list:
    return [int(v) for v in c[::-1]]


def _lum(px: np.ndarray) -> np.ndarray:
    # Apple's Accelerate sets the overflow and division flags inside a clean matmul; numpy then prints false warnings
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return px @ np.float32([0.114, 0.587, 0.299])


def _colours(img: np.ndarray, box, page) -> tuple[list, list]:
    """(ink, ground) of a line, each empty when it is ordinary: black on the page's own paper."""
    x0, y0, x1, y1 = (int(v) for v in box)
    sub = img[max(0, y0):y1, max(0, x0):x1]
    if sub.ndim != 3 or sub.size == 0:
        return [], []
    px = sub.reshape(-1, 3)
    lum = _lum(px)
    t, _ = cv2.threshold(lum.astype(np.uint8).reshape(1, -1), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = lum <= t
    light = dark.mean() > 0.5           # the fewer are the letters
    letters, rest = px[~dark] if light else px[dark], px[dark] if light else px[~dark]
    if len(letters) < 20 or len(rest) < 20:
        return [], []
    ll = _lum(letters)
    core = letters[ll >= np.percentile(ll, 60)] if light else letters[ll <= np.percentile(ll, 40)]   # without the soft edges
    ink, ground = np.median(core, 0), np.median(rest, 0)
    other = _coloured(ground) and np.abs(ground - page).max() > 40
    return _rgb(ink) if _coloured(ink) or (light and (other or _coloured(page))) else [], _rgb(ground) if other else []


def _stroke(ink: np.ndarray, box) -> float:
    """Typical pen width in a box: twice the mean distance to paper along the strokes' middle."""
    x0, y0, x1, y1 = (int(v) for v in box)
    sub = ink[max(0, y0):y1, max(0, x0):x1]
    if sub.size == 0 or not sub.any():
        return 0.0
    d = cv2.distanceTransform(cv2.copyMakeBorder(sub.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)
    ridge = d[(d > 0) & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8)))]
    return 2 * float(ridge.mean()) if ridge.size else 0.0


# ----------------------------------------------------------------------------------------------------------------
# Lines to rows to blocks

def _overlap(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _same_row(a, b):
    h = min(a[3] - a[1], b[3] - b[1])
    return h > 0 and _overlap(a[1], a[3], b[1], b[3]) >= 0.5 * h


def _union(bs):
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


def to_rows(pieces: list) -> list:
    """pieces: (Piece, detector box) in reading order. Two that follow each other on one row, the second left of the
    first, are one printed line; a gap under 1.2 line heights is a word space the detector cut at."""
    out, cur = [], []
    for p, db in pieces:
        if cur and _same_row(cur[-1][1], db) and db[2] <= cur[-1][1][0] + 0.5 * (db[3] - db[1]):
            q, qb = cur[-1]
            h = min(qb[3] - qb[1], db[3] - db[1])
            if q.box[0] - p.box[2] < 1.2 * h:
                big = q if q.box[2] - q.box[0] >= p.box[2] - p.box[0] else p
                # the right one is read first, but with no Persian letter in either the left one is
                f, g = (q, p) if any(bidi._rtl(c) for c in q.text + p.text) else (p, q)
                n = len(f.text) + 1
                cur[-1] = (Piece(f.text + " " + g.text, _union([q.box, p.box]), f.unsure + [[a + n, b + n] for a, b in g.unsure],
                                 big.base, big.color, big.ground), _union([qb, db]))
            else:
                cur.append((p, db))
            continue
        if cur:
            out.append(cur)
        cur = [(p, db)]
    if cur:
        out.append(cur)
    return [Row([p for p, _ in c], _union([p.box for p, _ in c])) for c in out]


def _runs(rows: list, mh: float, group: list | None = None) -> list:
    """Rows in reading order cut into runs that stand in one text column. `beside`: another row stands level with this
    one and apart from it, so it is inside a set of columns. `group`: a row of another group (a ruled box) never goes on
    a run."""
    n = len(rows)
    B = [r.box for r in rows]
    beside = [any(j != i and _same_row(B[i], B[j]) and _overlap(B[i][0], B[i][2], B[j][0], B[j][2]) < 0 for j in range(n))
              for i in range(n)]
    runs, cur, ext = [], [], None
    for i in range(n):
        if cur:
            p = B[cur[-1]]
            ov = _overlap(p[0], p[2], B[i][0], B[i][2])
            ok = B[i][1] > p[1] and ov > 0.3 * min(p[2] - p[0], B[i][2] - B[i][0]) and B[i][1] - p[3] < 4 * mh
            if ok and beside[i] != beside[cur[-1]]:
                within = B[i][0] >= ext[0] - 0.7 * mh and B[i][2] <= ext[2] + 0.7 * mh
                if beside[i]:       # into columns: only a row as wide as the run goes on
                    ok = within and abs(B[i][0] - ext[0]) < mh and abs(B[i][2] - ext[2]) < mh
                else:               # past the end of the shorter column
                    ok = within
            if not ok or (group is not None and group[i] != group[cur[-1]]):
                runs.append(cur); cur = []
        cur.append(i)
        ext = _union([B[k] for k in cur])
    if cur:
        runs.append(cur)
    return runs, beside


def to_blocks(rows: list, group: list | None = None, frames: dict | None = None) -> list:
    """`group`: for each row the ruled box it stands in, or None; `frames`: x0, x1 of each box. The rows of a box are
    blocks of their own, measured against the box and not the page."""
    if not rows:
        return []
    hs = sorted(r.box[3] - r.box[1] for r in rows)
    mh = max(1.0, hs[len(hs) // 2])
    runs, beside = _runs(rows, mh, group)
    # a speck read as a row (a dot or a stray mark in a corner) does not set the page's edges: one 5 pt wide at a letter's
    # bottom left stood 21 pt left of the text, and with rows measured straight its eight lines all came out
    # "short", each a paragraph of its own
    page = _union([r.box for r in rows if r.box[2] - r.box[0] >= mh] or [r.box for r in rows])
    out = []
    for run in runs:
        rs = [rows[i] for i in run]
        own = _union([r.box for r in rs])
        # a box holds labels more often than a paragraph: a line set larger than the next keeps its own size (the
        # gazette's telephone number over its address, 1.2 times as tall)
        boxed = group is not None and group[run[0]] is not None
        if boxed:
            col = list(frames[group[run[0]]])
        elif any(beside[i] for i in run):
            right, left = sorted(r.box[2] for r in rs), sorted(r.box[0] for r in rs)
            col = [left[len(left) // 10], right[-1 - len(right) // 10]] if len(rs) >= 5 else [own[0], own[2]]
        else:
            col = [page[0], page[2]]
        gaps = sorted(b.base - a.base for a, b in zip(rs, rs[1:])) or [0.0]
        pitch = gaps[len(gaps) // 2]
        cur, prev = [], None

        def shape(r):
            sl, sr = r.box[0] - col[0], col[1] - r.box[2]
            if sl > 1.5 * mh and sr > 1.5 * mh and abs(sl - sr) < max(mh, 0.12 * (col[1] - col[0])):
                return "center"
            if sr > 0.35 * (col[1] - col[0]) and sl < 2 * mh:
                return "left"
            return "full" if sl < 1.2 * mh else "short"

        def flush():
            if cur:
                out.append(_block(list(cur), col, mh, shape, pitch))
            cur.clear()
        for r in rs:
            s = shape(r)
            if prev is not None:
                ps, d, hr = shape(prev), r.base - prev.base, (r.box[3] - r.box[1]) / max(1.0, prev.box[3] - prev.box[1])
                indented = col[1] - r.box[2] > 0.7 * mh and col[1] - prev.box[2] < 0.5 * mh
                tabbed = len(r.pieces) > 1 or len(prev.pieces) > 1
                if (s == "center") != (ps == "center") or (s == "left") != (ps == "left") or ps == "short" or indented or tabbed \
                        or d > 1.45 * pitch or not 0.6 < hr < 1.67 or (boxed and not 0.87 < hr < 1.15):
                    flush()
            cur.append(r); prev = r
        flush()
    return out


def _block(rs, col, mh, shape, pitch) -> Block:
    kinds = [shape(r) for r in rs]
    if all(k == "center" for k in kinds):
        align = "center"
    elif all(k == "left" for k in kinds):
        align = "left"
    else:
        align = "both" if len(rs) > 1 else "right"
    ind = 0.0
    if align in ("both", "right"):
        first = col[1] - rs[0].box[2]
        rest = sorted(col[1] - r.box[2] for r in rs[1:])
        ind = first - (rest[len(rest) // 2] if rest else 0.0)
        ind = ind if abs(ind) > 0.6 * mh else 0.0
    gaps = sorted(b.base - a.base for a, b in zip(rs, rs[1:]))
    return Block("para", _union([r.box for r in rs]), rs, align, ind, list(col), pitch=gaps[len(gaps) // 2] if gaps else 0.0)


# ----------------------------------------------------------------------------------------------------------------
# Pictures and printed rules

def _grey(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _dark(g: np.ndarray, boxes: list, mh: float):
    """(how dark a printed line is at least, what is that dark, the wide dark areas with a margin: shadow, pictures,
    the table a photographed page lies on)."""
    limit = _limit(g, boxes)
    solid = (g < limit).astype(np.uint8)            # a local threshold hollows out a thick rule
    wide = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((max(5, int(0.6 * mh)),) * 2, np.uint8))    # shadow, pictures
    return limit, solid, cv2.dilate(wide, np.ones((max(3, int(0.5 * mh)),) * 2, np.uint8))


def _limit(g: np.ndarray, boxes: list) -> float:
    """How dark a printed line is at least: half way from the paper to the letters."""
    paper = float(np.median(g))
    dark = [np.percentile(g[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1], 5) for b in boxes[:80] if b[2] > b[0] and b[3] > b[1]]
    return paper - 0.5 * (paper - (float(np.median(dark)) if dark else 0.0))


def find_rules(img: np.ndarray, ink: np.ndarray, boxes: list, mh: float) -> list:
    """Straight printed lines at least 6 line heights long and thinner than a third of one: [x0, y0, x1, y1]. They are
    at least half as dark against the paper as the letters are: a fold in the paper is a long thin line too."""
    g, out, n = _grey(img), [], max(30, int(6 * mh))
    limit, solid, wide = _dark(g, boxes, mh)
    ink = (ink | solid) & (1 - wide)
    for k in ((n, 1), (1, n)):
        m = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k[0] and max(1, k[0] // 3), max(1, k[1] // 3))))
        c, _, st, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, c):
            x, y, w, h, a = st[i]
            if min(w, h) <= 0.6 * mh and a / max(w, h) <= max(3.0, 0.45 * mh) \
                    and np.median(g[y:y + h, x:x + w].min(0 if w > h else 1)) < limit:
                out.append([float(x), float(y), float(x + w), float(y + h)])
    # a long stroke through the middle of a line is the line's own: a kashida, or heavy letters on one baseline
    out = [r for r in out if not (r[2] - r[0] > r[3] - r[1] and any(
        b[1] + 0.2 * (b[3] - b[1]) < (r[1] + r[3]) / 2 < b[1] + 0.85 * (b[3] - b[1]) and _overlap(r[0], r[2], b[0], b[2]) > 0.5 * (r[2] - r[0])
        for b in boxes))]
    # a rule a little aslant breaks into pieces that go on where the last one ended
    out.sort()
    done = []
    for r in out:
        flat = r[2] - r[0] > r[3] - r[1]
        for d in done:
            if flat and d[2] - d[0] > d[3] - d[1] and r[0] - d[2] < 2 * mh and abs((r[1] + r[3]) - (d[1] + d[3])) < mh:
                d[:] = _union([d, r]); break
        else:
            done.append(list(r))
    return done


def find_pictures(img: np.ndarray, ink: np.ndarray, lines: list, rules: list, mh: float, limit: float | None = None,
                  pale: list | None = None, typed: list | None = None) -> list:
    """Boxes of what is printed but is not text: the ink outside every line box and rule, joined over two line heights,
    at least 4 line heights each way. A dark band along the edge of the scan (binding shadow, the facing page) is not a
    picture: it touches the edge and is narrow or nearly all dark. limit (_dark): how dark a printed line is at least;
    with it, what is much fainter than the letters is no picture (FAINT) and its box is added to `pale`. typed: the
    boxes of the lines that will be set as type, which a picture is cut clear of; what the line finder took for a line
    inside a picture and the reader could not read (a ring in a drawing) is the picture's own."""
    H, W = ink.shape
    f = max(1, int(mh / 8))
    m = ink.copy()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    paper = float(np.median(g))
    m |= (g < 0.45 * paper).astype(np.uint8)                # the inside of a dark picture is no "ink" to a local threshold
    for x0, y0, x1, y1 in lines:
        p = 0.15 * (y1 - y0)
        m[max(0, int(y0 - p)):int(y1 + p) + 1, max(0, int(x0 - p)):int(x1 + p) + 1] = 0
    for x0, y0, x1, y1 in rules:
        m[max(0, int(y0) - 2):int(y1) + 3, max(0, int(x0) - 2):int(x1) + 3] = 0
    own = m
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    s = cv2.resize(m * 255, (W // f + 1, H // f + 1), interpolation=cv2.INTER_AREA)
    s = (s > 25).astype(np.uint8)
    k = max(3, int(1.2 * mh / f))
    s = cv2.morphologyEx(cv2.copyMakeBorder(s, k, k, k, k, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))[k:-k, k:-k]
    c, _, st, _ = cv2.connectedComponentsWithStats(s)
    out = []
    for i in range(1, c):
        x, y, w, h, a = (int(v) * f for v in st[i])
        x1, y1 = min(W, x + w), min(H, y + h)
        if w < 4 * mh or h < 4 * mh or st[i][4] < 0.25 * st[i][2] * st[i][3]:
            continue
        edge = x <= 0.01 * W or y <= 0.01 * H or x1 >= 0.99 * W or y1 >= 0.99 * H
        # the shadow runs along most of the edge and fades to one side; a picture printed to the edge has detail
        along = (x <= 0.01 * W or x1 >= 0.99 * W) and h > 0.5 * H and w < 0.35 * W \
            or (y <= 0.01 * H or y1 >= 0.99 * H) and w > 0.5 * W and h < 0.35 * H
        if edge and (along or min(w / W, h / H) < 0.06 or w * h > 0.85 * W * H):
            continue
        b = [x, y, x1, y1]
        if sum(b[0] <= (l[0] + l[2]) / 2 <= b[2] and b[1] <= (l[1] + l[3]) / 2 <= b[3] for l in lines) >= 3:
            continue        # text is printed on it: paper in shadow or a tinted ground
        if sum(max(0, _overlap(b[0], b[2], l[0], l[2])) * max(0, _overlap(b[1], b[3], l[1], l[3])) for l in lines) > 0.4 * w * h:
            continue
        if CLEAR and limit is not None:
            # the other side of the leaf showing through, a stain, a watermark: its darkest tenth is not a fifth as
            # far below the paper as the letters are (the page's other side and a pale hatched ground at most 0.14 on
            # the tuning pages, a rubber stamp's ring 0.25, the palest true picture, a street map, 0.55)
            v = np.bincount(g[y:y1, x:x1][own[y:y1, x:x1] > 0], minlength=256).cumsum()
            if FAINT and v[-1] and paper - int(np.searchsorted(v, 0.1 * v[-1])) < FAINT * 2 * (paper - limit):
                if pale is not None:
                    pale.append(b)
                continue
        # what is left of a cut picture is kept down to one line height each way: two signatures with their typed dates
        # between them were 2.5 line heights tall after the cut, and with the old limit of 4 they were on no page at all
        b = clear_of(b, lines if typed is None else typed, mh) if CLEAR else b
        if b and b[2] - b[0] >= mh and b[3] - b[1] >= mh:
            out.append(b)
    return out


CLEAR = True        # a picture is cut back so that it covers no typed line, what is faint is no
                    # picture, an unread line's picture keeps off the read ones, a stroke inside letters is no rule
FAINT = 0.0         # off. A picture whose own ink is a smaller share than this of the letters' darkness would be none (0.2
                    # took away the other side's print showing through). It met no such patch on 175 pages it was not
                    # chosen on, and a stamp's ring stood at 0.25: a faded stamp must not vanish from the page unsaid.
                    # Kept clear of the typed lines, a pale patch that stays hides nothing


def clear_of(b: list, lines: list, mh: float):
    """b cut back, side by side, until no line reaches more than a third of a line height into it; None when nothing is
    left. What was joined to the picture between and beside the lines (spots, show-through) covered their ends. Each
    cut is the one that leaves most of the picture."""
    b, p = list(b), mh / 3
    while True:
        over = [l for l in lines if _overlap(b[0], b[2], l[0], l[2]) > p and _overlap(b[1], b[3], l[1], l[3]) > p]
        if not over:
            return b
        l = over[0]
        cuts = [[l[2], b[1], b[2], b[3]], [b[0], b[1], l[0], b[3]], [b[0], l[3], b[2], b[3]], [b[0], b[1], b[2], l[1]]]
        b = max(cuts, key=lambda c: max(0, c[2] - c[0]) * max(0, c[3] - c[1]))
        if b[2] <= b[0] or b[3] <= b[1]:
            return None


# ----------------------------------------------------------------------------------------------------------------
# A page

RULED = True        # ruled boxes as blocks of their own, their frames and worn rules drawn


def ruled(img: np.ndarray, lines: list, tables: list, rules: list, mh: float):
    """(khatkhan.rules.Rules of the page, the printed lines to draw: `rules` with the boxes' frames and the free rules
    the table finder's strokes show). find_rules misses what is short or worn: a box's sides are 2-4 line heights
    tall, and a worn column rule comes in pieces under 6 line heights (the official gazette: no box and a
    fifth of the column rule were drawn). A piece find_rules found inside a longer rule gives the rule its weight."""
    from khatkhan import rules as RU
    from khatkhan.tables import _quad_of
    g = _grey(img)
    rl = RU.without(RU.find(g, [_quad_of(l) for l in lines], mh), tables)
    _, _, wide = _dark(g, [l.box for l in lines], mh)
    H, W = g.shape[:2]

    def printed(r):         # not the paper's edge on a photo: that runs along a wide dark area (the table under it)
        x0, y0, x1, y1 = (int(round(v)) for v in r)
        m = wide[max(0, y0 - 2):min(H, y1 + 3), max(0, x0 - 2):min(W, x1 + 3)]
        flat = x1 - x0 > y1 - y0
        return m.size > 0 and float(m.max(0 if flat else 1).mean()) < 0.3
    new = [[min(p, q) - 1, a, max(p, q) + 1, b] for a, b, p, q in rl.v]
    for a, b, p, q in rl.h:
        y = (p + q) / 2
        # as in find_rules: a long stroke through the middle of a line is the line's own
        own = any(l.box[1] + 0.2 * (l.box[3] - l.box[1]) < y < l.box[1] + 0.85 * (l.box[3] - l.box[1])
                  and _overlap(a, b, l.box[0], l.box[2]) > 0.5 * (b - a) for l in lines)
        if b - a >= 6 * mh and not own:
            new.append([a, min(p, q) - 1, b, max(p, q) + 1])
    new = [r for r in new if printed(r)]
    for x0, y0, x1, y1 in rl.boxes:
        new += [[x0, y0 - 1, x1, y0 + 1], [x0, y1 - 1, x1, y1 + 1], [x0 - 1, y0, x0 + 1, y1], [x1 - 1, y0, x1 + 1, y1]]
    out = [list(r) for r in rules]
    for e in new:
        flat = e[2] - e[0] > e[3] - e[1]
        k, c = (0, 1) if flat else (1, 0)           # along the rule, across it
        part = [r for r in out if (r[2] - r[0] > r[3] - r[1]) == flat and abs((r[c] + r[c + 2]) - (e[c] + e[c + 2])) / 2 < mh
                and _overlap(r[k], r[k + 2], e[k], e[k + 2]) > 0.5 * (r[k + 2] - r[k])]
        if any(r[k] <= e[k] + mh and r[k + 2] >= e[k + 2] - mh for r in part):
            continue                                # drawn already, whole
        if part:
            w = max(r[c + 2] - r[c] for r in part) / 2; m = (e[c] + e[c + 2]) / 2
            e[c], e[c + 2] = m - w, m + w
            e[k], e[k + 2] = min([e[k]] + [r[k] for r in part]), max([e[k + 2]] + [r[k + 2] for r in part])
            out = [r for r in out if not any(r is x for x in part)]
        out.append([float(v) for v in e])
    return rl, out


LEVEL = True        # straighten a turned page before laying it out


def level(img: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    """(the page turned so that lines sloping by `degrees` run level, on a sheet of the same size; the 2x3 matrix that
    takes a point of `img` there). The same size keeps the paper's size in points; a corner that turns out of the sheet
    is margin on a page turned by a few degrees, and the paper's own colour fills the corners that turn in."""
    H, W = img.shape[:2]
    m = cv2.getRotationMatrix2D((W / 2, H / 2), degrees, 1.0)
    paper = np.median(img[::7, ::7].reshape(-1, img.shape[2]) if img.ndim == 3 else img[::7, ::7].reshape(-1), 0)
    fill = tuple(float(v) for v in np.atleast_1d(paper))
    return cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill), m


def straight(img: np.ndarray, lines: list, tables: list = ()) -> tuple[np.ndarray, list, list, float, np.ndarray | None]:
    """(img, lines, tables, degrees, matrix): a page whose lines slope is turned straight, and its lines and cells with it.
    The reader levels a turned page only for its own use and gives every line back as it stands in the picture: the
    upright box around a sloping line is taller than the line by its width times the slope (a 1,500-pixel line turned
    3 degrees: 79 pixels more, two line heights), so neighbouring boxes overlap, rows were joined or split and each
    took its neighbours' ink for its baseline. Typed, rows stood on top of each other: 5 of the 21 rows of columns-1
    at 1.5 degrees, 9 of 37 of columns-17 at 5."""
    from khatkhan.reader import MIN_TURN, move, page_angle
    quads = [l.quad for l in lines if getattr(l, "quad", None) is not None]
    turn = page_angle(quads) if LEVEL and len(quads) == len(lines) else 0.0
    if abs(turn) < MIN_TURN:
        return img, lines, tables, 0.0, None
    img, m = level(img, turn)
    out, box = [], lambda q: (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))

    def moved(t):
        q = np.float32(move(t.quad, m)); return replace(t, quad=q, box=box(q))
    for l in lines:
        q = move(l.quad, m)
        out.append(replace(l, quad=q, box=box(q)))
    return img, out, [replace(moved(t), cells=[moved(c) for c in t.cells]) for t in tables], float(turn), m


SHEET = True        # leave out the desk round a photographed sheet (khatkhan/sheet.py)
sheet_seen, sheet_mask = False, None        # of the last page laid out


def _speck(b, mh: float) -> bool:
    return b[3] - b[1] < 0.5 * mh and b[2] - b[0] < mh


def _on_paper(img: np.ndarray, ink: np.ndarray, lines: list) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(img, ink, mask) with what lies round the sheet painted in the paper's colour and without ink."""
    global sheet_seen, sheet_mask
    from khatkhan import sheet
    m = sheet.find(_grey(img), [l.box for l in lines if readable(l)]) if SHEET else None
    if m is not None:
        # a line of print outside: what was found is a white panel on a tinted page, and a headline above it would be
        # painted over. Of the 175 sheets found on 345 pages (photos, old print,
        # PersianML) one had such a line outside: «پذیرش» in the head of PersianML image_034, no sheet at all
        hs = sorted(l.box[3] - l.box[1] for l in lines)
        mh, (H, W) = hs[len(hs) // 2], m.shape
        if any(not _speck(l.box, mh) and not m[max(0, min(H - 1, int((l.box[1] + l.box[3]) / 2))), max(0, min(W - 1, int((l.box[0] + l.box[2]) / 2)))] for l in lines):
            m = None
    sheet_seen, sheet_mask = m is not None, m
    if m is None:
        return img, ink, None
    on, img = m > 0, img.copy()
    img[~on] = np.median(img[::7, ::7][on[::7, ::7]], 0)
    return img, ink * m, m


def layout_page(img: np.ndarray, lines: list, width_pt: float | None = None, tables: list = (), save=None) -> Page:
    """lines: reader.Line in reading order, in img's pixels. tables: khatkhan.tables.Table with the same coordinates.
    save(crop) stores a picture and returns its name. A turned page is laid out straightened (straight())."""
    img, lines, tables, turn, _ = straight(img, lines, tables)
    H, W = img.shape[:2]
    if width_pt is None:            # a photo has no paper size: the A4 page it fits into
        width_pt = min(A4_W, A4_H * W / H) if H >= W else min(A4_H, A4_W * W / H)
    k = width_pt / W
    # the rules are looked for on the picture as it came, and those off the sheet are dropped at the end: with the desk
    # painted over, the page's middle grey changed, a shadow counted as a wide dark area and the rule in it was lost
    raw, all_ink = img, ink_mask(img)
    img, ink, paper = _on_paper(img, all_ink, lines)
    # the line finder's margin can reach past the paper, where there is nothing to measure
    lines = [replace(l, box=(max(0.0, min(W - 1.0, l.box[0])), max(0.0, min(H - 1.0, l.box[1])),
                             max(1.0, min(float(W), l.box[2])), max(1.0, min(float(H), l.box[3])))) for l in lines]
    hs = sorted(l.box[3] - l.box[1] for l in lines) or [H / 50]
    mh = hs[len(hs) // 2]
    boxes = [l.box for l in lines]
    rules = find_rules(raw, all_ink, boxes, mh)
    # pale: patches of the other side showing through or of stained paper. What the line finder took for a line there
    # and the reader could not read, and what looks like a rule there (a row of the other side's print: six black
    # rules on one simulated scan), belongs to the patch as it did when the patch was kept as a picture
    pale = []
    pics = find_pictures(img, ink, boxes + [t.box for t in tables], rules, mh, _limit(_grey(raw), boxes), pale,
                         [l.box for l in lines if readable(l)] + [t.box for t in tables]) if save else []
    lost, specks = [], []
    if save:
        every = lines
        lines, lost = keep_readable(every, pics + pale, mh)
        if CLEAR:
            lost = uncover(lost, [l.box for l in lines], mh)
        if paper is not None:           # the desk's grain taken for print: only specks, a line there means no sheet (_on_paper)
            off = lambda b: not paper[min(H - 1, int((b[1] + b[3]) / 2)), min(W - 1, int((b[0] + b[2]) / 2))]  # noqa: E731
            every = [l for l in every if readable(l) or not off(l.box)]
        # too small to set or to stand as a block of its own, but the line finder took it for print: kept where it was
        kept = [l.box for l in lines] + pics + pale + [b for b, _ in lost]
        specks = [[int(v) for v in l.box] for l in every if not any(
            _overlap(l.box[0], l.box[2], b[0], b[2]) > 0 and _overlap(l.box[1], l.box[3], b[1], b[3]) > 0 for b in kept)]
    lines = [l for l in lines if l.text.strip()]
    from khatkhan import rules as RU, sheet
    from khatkhan.numbers import raised_in
    rl, drawn = ruled(raw, lines, tables, rules, mh) if RULED else (RU.Rules(), rules)
    if paper is not None:
        drawn = [r for r in drawn if not sheet.on_edge(paper, r, mh)]
    if CLEAR:
        drawn = [r for r in drawn if not in_letters(r, boxes)]
    inbox = RU.box_of(rl, [l.box for l in lines]) if rl.boxes else [None] * len(lines)

    def pt(b):
        return [round(v * k, 2) for v in b]
    ps, strokes = [], {}
    page = np.median(img[::7, ::7].reshape(-1, img.shape[2]), 0) if img.ndim == 3 else np.zeros(3)
    dots = []
    for l, held in zip(lines, inbox):
        ib, base = _tighten(ink, l.box)
        dot = _bullet(ink, ib, l.text) if save else None
        if dot:
            dots.append(dot)
            ib = _tighten(ink, [l.box[0], l.box[1], dot[0] - 1, l.box[3]])[0]
        if not any(c.isalpha() for c in l.text):
            base = ib[3]                # digits stand on the line; the row with most of their ink can be anywhere
        text, spans = raised_in(l.text, l.raised, marks(l))
        p = Piece(text, pt(ib), spans, round(base * k, 2), *_colours(img, ib, page))
        strokes[id(p)] = _stroke(ink, ib) * k
        ps.append((p, pt(l.box), held))

    def cell_of(b):
        x, y = (b[0] + b[2]) / 2 / k, (b[1] + b[3]) / 2 / k
        for ti, t in enumerate(tables):
            if t.box[0] <= x <= t.box[2] and t.box[1] <= y <= t.box[3]:
                inside = [ci for ci, c in enumerate(t.cells) if c.box[0] <= x <= c.box[2] and c.box[1] <= y <= c.box[3]]
                return ti, inside[0] if inside else None
        return None
    flow, cells, first = [], {}, {}
    for p, db, held in ps:
        at = cell_of(db)
        if at is None or at[1] is None:
            flow.append((p, db, held))
        else:
            cells.setdefault(at, []).append((p, db)); first.setdefault(at[0], len(flow))
    if rl.boxes:            # a box's lines are rows and blocks of their own, never joined to what stands beside the box
        rows, group, a = [], [], 0
        for b in range(1, len(flow) + 1):
            if b == len(flow) or flow[b][2] != flow[a][2]:
                rs = to_rows([f[:2] for f in flow[a:b]])
                rows += rs; group += [flow[a][2]] * len(rs); a = b
        blocks = to_blocks(rows, group, {n: (x0 * k, x1 * k) for n, (x0, _, x1, _) in enumerate(rl.boxes)})
    else:
        blocks = to_blocks(to_rows([f[:2] for f in flow]))
    for ti, t in enumerate(tables):
        cs = [[c.row, c.col, c.row_span, c.col_span, pt(c.box), to_rows(cells.get((ti, ci), []))] for ci, c in enumerate(t.cells)]
        _insert(blocks, Block("table", pt(t.box), column=[pt(t.box)[0], pt(t.box)[2]],
                              table=dict(n_rows=t.n_rows, n_cols=t.n_cols, ruled=bool(t.ruled), cells=cs)))
    for b, text in [(b, "") for b in pics] + lost:
        x0, y0, x1, y1 = (int(v) for v in b)
        _insert(blocks, Block("image", pt(b), column=[pt(b)[0], pt(b)[2]], align="center", image=save(img[y0:y1, x0:x1]), text=text))
    _head_and_foot(blocks, H * k, mh * k)
    _weights(blocks, strokes)
    small = []
    if save:
        seen = boxes + pics + [b for b, _ in lost] + drawn
        for x0, y0, x1, y1 in find_marks(img, ink, seen, [l.box for l in lines], mh) + dots + specks:
            small.append([pt([x0, y0, x1, y1]), save(img[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1])])
    intable = [t.box for t in tables] + pics + pale
    rules = [r for r in drawn if not any(t[0] - mh <= (r[0] + r[2]) / 2 <= t[2] + mh and t[1] - mh <= (r[1] + r[3]) / 2 <= t[3] + mh for t in intable)
             and (r[2] - r[0] > r[3] - r[1] and 0.01 * H < r[1] < 0.99 * H or 0.01 * W < r[0] < 0.99 * W and r[3] - r[1] > r[2] - r[0])]
    return Page(round(width_pt, 2), round(H * k, 2), blocks, _rgb(page) if _coloured(page) else [], small, [pt(r) for r in rules],
                round(turn, 3))


def find_marks(img: np.ndarray, ink: np.ndarray, taken: list, lines: list, mh: float) -> list:
    """Boxes of small printed things nothing else has claimed: a lone figure the line finder passed over, an ornament, a
    list's bullets. Print must not vanish without a trace, and dirt must not become print: at least 0.6 line heights
    high and dark throughout, or a compact dot just right of where a line begins."""
    H, W = ink.shape
    g = _grey(img)
    paper = float(np.median(g))
    m = (ink > 0) & (g < 0.6 * paper)
    for b in taken:
        p = 0.12 * mh
        m[max(0, int(b[1] - p)):int(b[3] + p) + 1, max(0, int(b[0] - p)):int(b[2] + p) + 1] = False
    j = cv2.dilate(m.astype(np.uint8), np.ones((max(1, int(0.2 * mh)),) * 2, np.uint8))
    c, lab, st, _ = cv2.connectedComponentsWithStats(j)
    out = []
    for i in range(1, c):
        x, y, w, h, _ = (int(v) for v in st[i])
        if w < 0.15 * mh or h < 0.15 * mh or x < 0.03 * W or y < 0.02 * H or x + w > 0.97 * W or y + h > 0.98 * H:
            continue                                    # dust, and the dark rim of a scan
        ys, xs = np.nonzero(m[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == i))
        if not xs.size:
            continue
        b = [x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1]
        w, h, full = b[2] - b[0], b[3] - b[1], xs.size / max(1, (b[2] - b[0]) * (b[3] - b[1]))
        if h >= 0.6 * mh and w >= 0.2 * mh and full > 0.12:
            out.append((b, False))
        elif 0.12 * mh <= min(w, h) and max(w, h) < 0.6 * mh and max(w, h) < 1.8 * min(w, h) and full > 0.25:
            yc = (b[1] + b[3]) / 2
            if any(0 < b[0] - l[2] < 2.5 * mh and l[1] + 0.2 * (l[3] - l[1]) < yc < l[3] - 0.1 * (l[3] - l[1]) for l in lines):
                out.append((b, True))
    big, dots = [b for b, d in out if not d], [b for b, d in out if d]
    return (big if len(big) <= 12 else []) + (dots if len(dots) <= 2 * len(lines) else [])   # more is a dirty scan


def readable(l) -> bool:
    """Set as type, not kept as a picture. A Nastaliq line (reader.Line.nastaliq) is a picture too: k5c reads it badly,
    often with a high score; unless the Nastaliq reader read it (Line.nread) and does not find its own
    reading hopeless."""
    if not l.text.strip():
        return False
    if getattr(l, "nastaliq", False):
        return (getattr(l, "nread", None) or 0.0) >= NASTALIQ_HOPELESS
    return l.conf >= HOPELESS


def keep_readable(lines: list, pics: list, mh: float):
    """(lines to set as type, [(box, text)] to keep as pictures). Setting what the reader could not read gives a page of
    large nonsense; the scan itself says more. Lost lines that touch become one picture, and one that lies on a picture
    already belongs to it."""
    read = readable
    good, bad = [l for l in lines if read(l)], [l for l in lines if not read(l)]
    groups = []
    for l in bad:
        b, p = list(l.box), 0.5 * mh
        if any(_overlap(b[0], b[2], q[0], q[2]) > 0.5 * (b[2] - b[0]) and _overlap(b[1], b[3], q[1], q[3]) > 0.5 * (b[3] - b[1]) for q in pics):
            continue
        if _speck(b, mh):
            continue
        near = [g for g in groups if _overlap(b[0] - p, b[2] + p, g[0][0], g[0][2]) > 0 and _overlap(b[1] - p, b[3] + p, g[0][1], g[0][3]) > 0]
        # never over a line that was read: it would be in the copy twice
        whole = _union([b] + [g[0] for g in near])
        if near and not any(_overlap(whole[0], whole[2], g.box[0], g.box[2]) > 0 and _overlap(whole[1], whole[3], g.box[1], g.box[3]) > 0.3 * mh for g in good):
            groups = [g for g in groups if g not in near] + [(whole, " ".join([g[1] for g in near] + [l.text]))]
        else:
            groups.append((b, l.text))
    return good, groups


def in_letters(r, boxes: list) -> bool:
    """An upright stroke that runs inside lines of print for most of its length, half a line height or more from
    their ends, is their own ink: the alef of a headline six small lines tall, or digits standing under each other
    (a rule between columns or along a table stands beside the lines, not in them)."""
    if r[2] - r[0] > r[3] - r[1]:
        return False
    x = (r[0] + r[2]) / 2
    return sum(max(0.0, _overlap(r[1], r[3], b[1], b[3])) for b in boxes
               if b[0] + 0.5 * (b[3] - b[1]) < x < b[2] - 0.5 * (b[3] - b[1])) > 0.5 * (r[3] - r[1])


def uncover(lost: list, good: list, mh: float) -> list:
    """The unread lines kept as pictures, kept off the lines that were read. A box that holds three read
    lines is a frame round them, and one that lies mostly in a single read line is a second box on the same print:
    neither is kept. A box with a read line in it (a masthead with its date line, four rows of a column taken as one
    line) is cut back to its largest part without one (clear_of). On a photo of a bent page the boxes of neighbouring
    lines overlap by half and more: an unread line there, with no read line in it, is cut only if half of it is
    left, else kept whole between its neighbours; a strip of it would show nothing, and dropped it would be a line
    of the page lost."""
    out = []
    for b, text in lost:
        over = [g for g in good if _overlap(b[0], b[2], g[0], g[2]) > 0 and _overlap(b[1], b[3], g[1], g[3]) > 0]
        if over:
            area = (b[2] - b[0]) * (b[3] - b[1])
            inside = sum(b[0] <= (g[0] + g[2]) / 2 <= b[2] and b[1] <= (g[1] + g[3]) / 2 <= b[3] for g in over)
            if inside >= 3 or max(_overlap(b[0], b[2], g[0], g[2]) * _overlap(b[1], b[3], g[1], g[3]) for g in over) > 0.7 * area:
                continue
            c = clear_of(b, over, mh)
            if inside and (not c or c[3] - c[1] < 0.5 * mh or c[2] - c[0] < mh):
                continue
            if c and (inside or (c[2] - c[0]) * (c[3] - c[1]) >= 0.5 * area):
                b = c
        out.append((b, text))
    return out


def _insert(blocks: list, b: Block):
    """Put a picture or table into the reading order: before the first block that starts below its middle and shares
    its width, else after the last one above it."""
    at = None
    yc = (b.box[1] + b.box[3]) / 2
    for i, o in enumerate(blocks):
        if _overlap(b.box[0], b.box[2], o.box[0], o.box[2]) > 0:
            if (o.box[1] + o.box[3]) / 2 > yc:
                at = i if at is None else at
                break
            at = None
    blocks.insert(len(blocks) if at is None else at, b)


def _head_and_foot(blocks: list, height: float, mh: float):
    """A one-row block at the very top with a clear gap under it is the running head, one at the bottom that is short or
    a number is the page number. Only these two places, and never a line that looks like a title (much larger)."""
    import re
    text = [b for b in blocks if b.kind == "para"]
    if len(text) < 4:
        return
    top = min(text, key=lambda b: b.box[1]); bot = max(text, key=lambda b: b.box[3])
    for b, side in ((top, "head"), (bot, "foot")):
        level = [o for o in text if _same_row(o.box, b.box)]
        if any(len(o.rows) > 1 for o in level):
            continue
        words = " ".join(p.text for o in level for r in o.rows for p in r.pieces)
        number = re.fullmatch(r"[\W_]*\d{1,4}[\W_]*", words) is not None
        rest = [o for o in text if o not in level]
        if not rest:
            continue
        if side == "head":
            gap = min(o.box[1] for o in rest) - b.box[3]
            ok = b.box[1] < 0.15 * height and (number or (re.search(r"\d", words) and len(words) < 80 and gap > 0.5 * mh))
        else:
            ok = b.box[3] > 0.85 * height and number
        if ok:
            for o in level:
                o.kind = side


def _weights(blocks: list, strokes: dict):
    """Headings and bold: a centred or short block much larger or with a heavier pen than the page's running text."""
    rows = [(r, b) for b in blocks for r in b.rows]
    if not rows:
        return
    h = lambda r: r.box[3] - r.box[1]
    w = lambda b: float(np.median([strokes.get(id(p), 0.0) for r in b.rows for p in r.pieces] or [0.0]))
    body = [b for b in blocks if b.kind == "para" and len(b.rows) >= 2] or [b for b in blocks if b.rows]
    mh = float(np.median([h(r) for b in body for r in b.rows]))
    mw = float(np.median([w(b) for b in body for _ in b.rows])) or 1.0
    for b in blocks:
        if b.kind != "para":
            continue
        bh = float(np.median([h(r) for r in b.rows]))
        heavy = w(b) / mw
        b.bold = heavy > 1.3 and heavy > 0.95 * bh / mh
        n = sum(len(p.text) for r in b.rows for p in r.pieces)
        if len(b.rows) <= 3 and n < 120 and all(len(r.pieces) == 1 for r in b.rows) and (bh > 1.35 * mh or (b.bold and b.align != "left")):
            b.kind = "heading"


def harmonise(pages: list, measure) -> float:
    """Letter sizes for every block, from the width of its lines in the output font (measure(text, bold) is the width
    at size 1). Returns the document's body size. A block within 12 % of it gets exactly that size: a printed book has
    one body size, and the scatter is the reader's and the font's, not the printer's."""
    def est(rows, bold):
        v = []
        for r in rows:
            for p in r.pieces:
                w = measure(p.text, bold)
                if w > 0 and len(p.text) >= 4:
                    # letterspaced type is wide, not large: a letter is never so much smaller than its size
                    cap = (2.2 if any(c.isalpha() for c in p.text) else 1.7) * (p.box[3] - p.box[1])
                    v.append((min(cap, (p.box[2] - p.box[0]) / w), w))
        if not v:
            return 0.0
        v.sort()
        half, t = sum(w for _, w in v) / 2, 0.0
        for s, w in v:
            t += w
            if t >= half:
                return s
        return v[-1][0]
    every, tall = [], []
    h = lambda b: float(np.median([r.box[3] - r.box[1] for r in b.rows])) if b.rows else 0.0  # noqa: E731
    for pg in pages:
        for b in pg.blocks:
            rows = [r for c in b.table["cells"] for r in c[5]] if b.table else b.rows
            b.size = est(rows, b.bold)
            if b.kind == "para" and len(b.rows) >= 2 and b.size:
                every += [b.size] * len(b.rows); tall += [h(b)] * len(b.rows)
    if not every:
        every = [b.size for pg in pages for b in pg.blocks if b.size] or [12.0]
        tall = [h(b) for pg in pages for b in pg.blocks if b.rows] or [0.0]
    body, bh = float(np.median(every)), float(np.median(tall))
    for pg in pages:
        for b in pg.blocks:
            if b.kind == "image":
                continue
            # a short line's width says little about its size (one stretched word moves it by a third), so one or two
            # lines as tall as the body's are body, unless the width says otherwise loudly
            n = sum(len(p.text) for r in b.rows for p in r.pieces)
            near = 0.12 if n > 120 or b.table else 0.35 if bh and 0.75 < h(b) / bh < 1.3 else 0.12
            if not b.size or abs(b.size / body - 1) < near:
                b.size = body
            b.size = min(b.size, 1.3 * b.pitch) if b.pitch else b.size
            b.size = round(2 * min(96.0, max(5.0, b.size))) / 2
    return round(2 * body) / 2

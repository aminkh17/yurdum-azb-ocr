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

import re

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
    flat: dict | None = None        # the map of a photographed page (khatkhan.flat.Flat.to_dict): every box is on the sheet put flat,
                                    # and the map is the way back to the photo
    left: list = field(default_factory=list)    # what is on the scan and not on this page, said and not hidden: ["spots", box]
                                    # for a margin's brown spots, ["ornament", box, text] for a heading's ornament that is a
                                    # small picture now, with the text the reader had read in it
    moved: list = field(default_factory=list)   # dx, dy in points: how far everything was moved on the sheet to even out the margins
                                    # (khatkhan.even), so the way back to the scan is to take it off first; empty when nothing was moved
    turn: float = 0.0               # degrees the scan was turned to stand straight (level()); every box is in the
                                    # straightened page, so a scan laid under the text must be turned the same way

    def to_dict(self):
        d = asdict(self)
        for k in ("left", "moved"):     # nothing left out: nothing said
            if not d[k]:
                del d[k]
        return d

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
        return Page(d["width"], d["height"], bl, d.get("ground", []), d.get("marks", []), d["rules"], turn=d.get("turn", 0.0), flat=d.get("flat"), left=d.get("left", []), moved=d.get("moved", []))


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


def _shorter(l, text: str, start: int):
    """The line with `text`, its own from the character `start` on: every place in it moved along."""
    n = len(text)
    span = lambda v: [(max(0, a - start), min(n, b - start)) for a, b in v if b > start and a - start < n]  # noqa: E731
    return replace(l, text=text, unsure=span(l.unsure), raised=[(min(n, max(0, a - start)), *q) for a, *q in l.raised])


def _bullet(ink: np.ndarray, box, text: str, solid: bool = False):
    """The box of a list's bullet that the line finder took into the line and the reader passed over: a small round
    thing alone at the right end, half way up. Its ink would otherwise count as the line's width. solid: half of its
    square is ink at least, or it is a small word («به» at the start of a paragraph passes for a dot)."""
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
    if solid and sub[ys[0]:ys[-1] + 1, a + 1:n + 1].mean() < 0.5:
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


TWINS = 0.6         # how much of their ink two ornaments share, laid on each other as they are or mirrored


def _ornaments(ink: np.ndarray, box, text: str) -> list:
    """The boxes of the two ornaments a heading stands between, or none: alike or mirrored, clear of the letters by a third
    of the line's height and by wider gaps than there are between the words (a line that begins and ends with one word
    is no heading between ornaments). The line finder takes them into the line and the reader passes over them, so the heading's
    width was that of all three and it was typed up to twice its size, over what stands under it."""
    x0, y0, x1, y1 = (int(v) for v in box)
    sub, h = ink[y0:y1, x0:x1], y1 - y0
    if h < 8 or sub.shape[1] < 3 * h or not text or not text[0].isalpha() or not text[-1].isalpha():
        return []
    on = np.flatnonzero(sub.sum(0) >= max(1, 0.04 * h))         # as _tighten: specks left out
    if not on.size:
        return []
    gaps, words = np.diff(on), text.split()
    cut = np.flatnonzero(gaps > 0.33 * h)                   # the first and the last gap
    if len(cut) < 2 or len(words) > 1 and words[0] == words[-1] or \
            min(gaps[cut[0]], gaps[cut[-1]]) < 1.25 * max(gaps[cut[0] + 1:cut[-1]], default=0):
        return []
    # the reader read every word it saw: with no more groups of ink than words, the outer two are words themselves («علی نقی
    # خان» in small print, where any two short words look alike)
    if (gaps > min(0.33 * h, 0.5 * min(gaps[cut[0]], gaps[cut[-1]]))).sum() + 1 <= len(words):
        return []
    a, b = (int(on[0]), int(on[cut[0]]) + 1), (int(on[cut[-1] + 1]), int(on[-1]) + 1)
    wa, wb, inner = a[1] - a[0], b[1] - b[0], on[cut[-1]] + 1 - on[cut[0] + 1]
    if min(wa, wb) < 0.4 * h or max(wa, wb) > 1.25 * min(wa, wb) or max(wa, wb) > 4 * h or inner < h:
        return []
    out, own = [], []
    for u, v in (a, b):
        ys = np.flatnonzero(sub[:, u:v].any(1))
        own.append(sub[ys[0]:ys[-1] + 1, u:v]); out.append([x0 + u, y0 + int(ys[0]), x0 + v, y0 + int(ys[-1]) + 1])
    if max(len(o) for o in own) > 1.25 * min(len(o) for o in own):
        return []
    p, q = (cv2.resize(o * 255, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) for o in own)
    alike = max(float(np.minimum(p, t).sum() / max(1.0, np.maximum(p, t).sum())) for t in (q, q[:, ::-1]))
    return out if alike >= TWINS else []


BESIDE = True       # what stands beside a heading's letters is no letter (_beside), and a rule is no line's ink (_without_rules)
SIGN = re.compile(r"[^\w\s]|[_۰٠0]")      # what an ornament is read as: a sign or the round zero, never another digit or a letter


def _without_rules(ink: np.ndarray, rules: list, boxes: list, mh: float) -> np.ndarray:
    """The ink less the level rules that run along the whole of a line's box. A rule close under a running head was taken for
    the head's lowest ink: the page number stood on the rule, and nothing to its sides was white any more
   . A form's blank («نام: ____») begins inside its line and stays the line's."""
    H, W = ink.shape
    n, out = max(24, int(1.2 * mh)), ink
    for r in rules:
        if r[2] - r[0] <= r[3] - r[1]:
            continue
        for b in boxes:
            if _overlap(r[0], r[2], b[0], b[2]) < 0.9 * (b[2] - b[0]) or _overlap(r[1] - 2, r[3] + 2, b[1], b[3]) <= 0:
                continue
            ya, yb, xa, xb = max(0, int(r[1]) - 2), min(H, int(r[3]) + 3), max(0, int(b[0]) - n), min(W, int(b[2]) + n)
            # long level runs of ink only: a letter's foot that reaches the rule stays
            m = cv2.morphologyEx(cv2.copyMakeBorder(ink[ya:yb, xa:xb], 1, 1, n, n, cv2.BORDER_CONSTANT), cv2.MORPH_OPEN, np.ones((1, n), np.uint8))
            m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, n), np.uint8)), np.ones((3, 1), np.uint8))
            if out is ink:
                out = ink.copy()
            u, v = max(0, int(b[0]) - 1), min(W, int(b[2]) + 2)
            out[ya:yb, u:v][m[1:-1, n:-n][:, u - xa:v - xa] > 0] = 0
    return out


def _headings(boxes: list, rules: list, mh: float) -> list:
    """For each line's box: (x0, x1) of its column's text when the line has the place of a heading, else None. White over it
    and under it, or a printed rule, more than between the lines of the text; alone on its row; neither the page's first
    row nor its last (a running head, a page number). How short it is and whether it stands in the middle is asked of its letters
    (_central): ornaments make a short line wide. Only such a line may lose what an ornament was read as (_beside)."""
    n, out = len(boxes), [None] * len(boxes)
    yc = [(b[1] + b[3]) / 2 for b in boxes]
    for i, b in enumerate(boxes):
        if any(j != i and _same_row(b, c) for j, c in enumerate(boxes)):
            continue
        mine = sorted((j for j in range(n) if j != i and _overlap(b[0], b[2], boxes[j][0], boxes[j][2]) > 0), key=lambda j: yc[j])
        over, under = [j for j in mine if yc[j] < yc[i]], [j for j in mine if yc[j] > yc[i]]
        if not over or not under:
            continue
        # the text it heads, or the text over it: the lines next to it that are nearly as wide as the widest of them
        for some in (under[:10], over[-10:]):
            most = max(boxes[j][2] - boxes[j][0] for j in some)
            wide = [j for j in some if boxes[j][2] - boxes[j][0] >= 0.85 * most]
            if len(wide) >= 2 and most >= 8 * mh:
                break
        else:
            continue
        x0, x1 = float(np.median([boxes[j][0] for j in wide])), float(np.median([boxes[j][2] for j in wide]))
        steps = sorted(yc[q] - yc[p] for p, q in zip(some, some[1:]) if not _same_row(boxes[p], boxes[q]))
        pitch = max(mh, steps[len(steps) // 2]) if steps else 1.5 * mh

        def white(j):
            lo, hi = sorted((yc[i], yc[j]))
            return hi - lo >= 1.2 * pitch or any(
                r[2] - r[0] > r[3] - r[1] and lo < (r[1] + r[3]) / 2 < hi and _overlap(r[0], r[2], b[0], b[2]) > 0.5 * (b[2] - b[0]) for r in rules)
        if white(over[-1]) and white(under[0]):
            out[i] = (x0, x1)
    return out


def _central(col, u: float, v: float, p: float, q: float) -> bool:
    """A heading's letters, u to v, in a line from p to q: short beside the column, clear of both its edges, and in its middle,
    they or the whole line."""
    w, mid = col[1] - col[0], (col[0] + col[1]) / 2
    return v - u <= 0.7 * w and min(u - col[0], col[1] - v) >= 0.12 * w and (abs((u + v) / 2 - mid) <= 0.08 * w or abs((p + q) / 2 - mid) <= 0.04 * w)


def _may_be(c: str, w: float, t: float, h: float) -> bool:
    """Could ink w wide and t tall be the sign or the letter that was read there, in a line h tall?"""
    if c in "-–—ـ_":
        return t <= 0.3 * h
    if c in ".،,·•۰٠0":
        return w <= 0.45 * h and t <= 0.55 * h
    if c.isalpha():
        return w <= 1.3 * h and t >= 0.2 * h
    return w <= 0.7 * h


def _beside(ink: np.ndarray, box, l, col=None) -> tuple[list, str, list]:
    """([the ink box left of the letters, or None; right of them], the text without what was read there, [characters taken off its
    start, off its end]) of a line. The reader says where it read each letter (Line.spots): ink that stands apart from
    the outermost letters, where it read nothing or only signs that are far narrower than that ink, is an ornament of
    however many pieces, on one side or both. The heading's width was that of all of them, and it was
    typed up to three times its size, over the rule and the page number above it.

    Nothing read is taken off a line that is no heading (col: _headings), nor off a heading when the ink next to the letters
    can be what was read there: a dash, a colon, «ص» or «ه . ش .» at a line's end vanished from the copied text. In doubt
    the text stays, and only its size is held down (harmonise)."""
    none = [None, None], l.text, [0, 0]
    x0, y0, x1, y1 = (int(v) for v in box)
    sub, h, spots = ink[y0:y1, x0:x1], y1 - y0, getattr(l, "spots", None)
    if not spots or h < 8 or sub.shape[1] < 1.5 * h:
        return none
    lx, lw = l.box[0], l.box[2] - l.box[0]
    at = [(c, lx + u * lw - x0) for c, u in spots if not c.isspace()]
    # a zero in a number with another digit is a digit («673.000.000»)
    text = "".join(c[0] for c, _ in at)
    number = {k for m in re.finditer(r"\d[\d.,:/٫٬،\-]*", text) if re.search(r"[^۰٠0]", m[0]) for k in range(*m.span())}
    # and a letter alone between two spaces is what some ornaments are read as («ه» for a ring and an arrow)
    ends = {0, len(at)} | {sum(not c.isspace() for c, _ in spots[:k]) for k, (c, _) in enumerate(spots) if c.isspace()}
    lone = {k for k, (c, _) in enumerate(at) if c.isalpha() and k in ends and k + 1 in ends}
    solid = [x for k, (c, x) in enumerate(at) if k in number or k not in lone and not SIGN.fullmatch(c)]
    if not solid:
        return none
    on = np.flatnonzero(sub.sum(0) >= max(1, 0.04 * h))
    if not on.size:
        return none
    cut = np.flatnonzero(np.diff(on) > APART * h)
    a, b = np.r_[on[0], on[cut + 1]], np.r_[on[cut], on[-1]] + 1     # the groups of ink, left to right
    e = 0.15 * h
    # each letter's own group is the nearest: wide-set digits are read a little beside themselves
    near = lambda x: int(np.argmin(np.maximum(0, np.maximum(a - x, x - b))))
    tall = lambda g: int(np.ptp(np.flatnonzero(sub[:, a[g]:b[g]].any(1)))) + 1
    # a colon or a bracket whose ink has the size of one is one («شغل :», «( ۱ )»), whatever stands beyond it
    for c, x in at:
        g = near(x)
        t = tall(g)
        if c in ":؛" and b[g] - a[g] <= 0.35 * h and t > 1.5 * (b[g] - a[g]) or c in "()[]" and b[g] - a[g] <= 0.5 * h and t > 1.8 * (b[g] - a[g]):
            solid.append(x)
    mine = sorted({near(x) for x in solid})
    first, last = mine[0], mine[-1]
    # and so is each sign or lone letter next to them, outwards, as long as the ink can be it
    read = {}
    for c, x in at:
        read.setdefault(near(x), []).append(c[0])
    fits = lambda g: g in read and any(_may_be(c, b[g] - a[g], tall(g), h) for c in read[g])
    # a dot the reader passed over («. . .») does not end them
    dot = lambda g: g not in read and b[g] - a[g] <= 0.3 * h and tall(g) <= 0.3 * h
    while first > 0 and (fits(first - 1) or first > 1 and dot(first - 1) and fits(first - 2)):
        first -= 1
    while last < len(a) - 1 and (fits(last + 1) or last < len(a) - 2 and dot(last + 1) and fits(last + 2)):
        last += 1
    heads = col is not None and _central(col, x0 + a[first], x0 + b[last], x0 + a[0], x0 + b[-1])
    out, taken = [None, None], [0, 0]
    for k, (u, v) in enumerate(((0, first), (last + 1, len(a)))):
        if u == v:
            continue
        p, q = int(a[u]), int(b[v - 1])
        there = [i for i, (_, x) in enumerate(at) if p - e <= x <= q + e or u <= near(x) < v]
        if there and not heads:
            continue
        signs, dashes, one = len(there), sum(at[i][0] in "-–—ـ_" for i in there), sum(i in lone for i in there)
        # a dash is as long as it likes («— ۷۱ —»), a letter twice as wide as a sign
        # nor are the blank of a form and a dash no one read an ornament: long, level and thin
        blank = sum(int(b[g] - a[g]) for g in range(u, v) if b[g] - a[g] > 0.3 * h and tall(g) <= 0.15 * h)
        if q - p - blank - (0.45 * (signs + one) + 1.2 * dashes) * h < WIDER * h:
            continue
        # the signs read there go with it: from the text's start for what stands right of the letters, else from its end
        t, n = l.text if k == 1 else l.text[::-1], 0
        while signs and n < len(t) and (t[n].isspace() or SIGN.fullmatch(t[n]) or one and t[n].isalpha() and t[n + 1:n + 2].isspace()):
            signs -= not t[n].isspace(); one -= t[n].isalpha(); n += 1
        if signs:               # the text's end is not what was read on this ink: in doubt it stays
            continue
        while n and n < len(t) and t[n].isspace():
            n += 1
        ys = np.flatnonzero(sub[:, p:q].any(1))
        out[k] = [x0 + p, y0 + int(ys[0]), x0 + q, y0 + int(ys[-1]) + 1]
        taken[1 - k] = n
    return (out, l.text[taken[0]:len(l.text) - taken[1]], taken) if sum(taken) < len(l.text) else none


APART, WIDER = 0.18, 0.6    # of the line's ink height: the white between letters and an ornament, and how much wider than the signs read there it is


TINT = 0.3          # of the paper's brightness: how far the ink's red, green and blue part before a photo's line is in colour


def _tinted(c, by) -> bool:
    """In colour beside `by`, the paper under the same light. A warm lamp makes black print brown (a dark brown counts as
    a strong colour: it is almost no light, unevenly mixed), but against the paper's own share of each colour it is black."""
    r = np.float32(c) / np.maximum(1.0, np.float32(by))
    return float(r.max() - r.min()) > TINT


def _colours(img: np.ndarray, box, page, photo: bool = False) -> tuple[list, list]:
    """(ink, ground) of a line, each empty when it is ordinary: black on the page's own paper. photo: the light is not
    the scanner's white, so a colour is told against the paper beside it (_tinted)."""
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
    if photo:
        other = _tinted(ground, page * ground.max() / max(1.0, float(page.max())))
        return _rgb(ink) if _tinted(ink, page * ground.max() / max(1.0, float(page.max())) if other else ground) or (light and other) else [], _rgb(ground) if other else []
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


def follow_rules(ink: np.ndarray, rules: list, mh: float) -> list:
    """The level rules of a photographed page with their ends where their ink ends. The map puts the text flat, and a rule over
    it, near the fold, may still bend: only its straight part was found, and of two rules over one page 100 of 1,000 pixels were
    not drawn. From either end the ink is followed column by column, over a thin run no more than a pixel or two higher or
    lower than the last; what is thicker is a letter that touches it."""
    H, W = ink.shape
    thick, out = max(4, int(0.12 * mh)), []
    for r in rules:
        r = list(r)
        if r[2] - r[0] > r[3] - r[1]:
            for k, step in ((0, -1), (2, 1)):
                x, y, miss = int(r[k]) - (k == 2), (r[1] + r[3]) / 2, 0
                # where its ink is at this end: a rule a little aslant ends above or below its middle
                near = np.flatnonzero(ink[max(0, int(y - 0.3 * mh)):int(y + 0.3 * mh) + 1, min(W - 1, max(0, x))])
                if near.size:
                    near = near + max(0, int(y - 0.3 * mh)); y = float(near[np.argmin(np.abs(near - y))])
                last = x
                while miss <= 0.3 * mh and 0 <= x + step < W:
                    x += step
                    a, b = max(0, int(y) - 2), min(H, int(y) + 3)
                    on = np.flatnonzero(ink[a:b, x])
                    if not on.size:
                        miss += 1; continue
                    p = q = a + int(on[np.argmin(np.abs(on + a - y))])
                    while p > 0 and ink[p - 1, x] and q - p <= thick:
                        p -= 1
                    while q < H - 1 and ink[q + 1, x] and q - p <= thick:
                        q += 1
                    if q - p >= thick:
                        miss += 1; continue
                    y, last, miss = (p + q) / 2, x, 0
                r[k] = float(min(r[0], last)) if k == 0 else float(max(r[2], last + 1))
        # a second piece of the same rule reaches the same ends now
        if not any(abs(r[1] + r[3] - q[1] - q[3]) < 0.6 * mh and abs(r[0] - q[0]) < mh and abs(r[2] - q[2]) < mh and r[2] - r[0] > r[3] - r[1] and q[2] - q[0] > q[3] - q[1] for q in out):
            out.append(r)
    return out


def find_pictures(img: np.ndarray, ink: np.ndarray, lines: list, rules: list, mh: float, limit: float | None = None,
                  pale: list | None = None, typed: list | None = None, stains: list | None = None) -> list:
    """Boxes of what is printed but is not text: the ink outside every line box and rule, joined over two line heights,
    at least 4 line heights each way. A dark band along the edge of the scan (binding shadow, the facing page) is not a
    picture: it touches the edge and is narrow or nearly all dark. limit (_dark): how dark a printed line is at least;
    with it, what is much fainter than the letters is no picture (FAINT) and its box is added to `pale`. typed: the
    boxes of the lines that will be set as type, which a picture is cut clear of; what the line finder took for a line
    inside a picture and the reader could not read (a ring in a drawing) is the picture's own. stains: what is surely
    nothing but brown spots of old paper (_spots) is no picture either, and its box is added here."""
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
        if stains is not None and _spots(img, own, b, mh):
            stains.append([int(v) for v in b])
            continue
        # what is left of a cut picture is kept down to one line height each way: two signatures with their typed dates
        # between them were 2.5 line heights tall after the cut, and with the old limit of 4 they were on no page at all
        b = clear_of(b, lines if typed is None else typed, mh) if CLEAR else b
        if b and b[2] - b[0] >= mh and b[3] - b[1] >= mh:
            out.append(b)
    return out


def _spots(img: np.ndarray, ink: np.ndarray, b: list, mh: float) -> bool:
    """Is this patch nothing but the brown spots that age and damp leave in paper? Many small round spots lying
    loose, brown against the paper. One stroke, one piece larger than a spot, grey or black dots, or dots set as densely as a
    drawing's, and the patch stays a picture; so it does when a far fainter look shows a larger thing among the spots: a
    worn stamp and a pencil note must not vanish. On a grey scan no spot can be told from print, and all patches stay.
    On generated margins spots cover 0.02-0.05 of the patch, drawings of dots 0.17; 0-0.07 of the spots
    are drawn out, 0.3-1 of a worn stamp's pieces; blue lies 0.08-0.12 deeper than red in spots, 0-0.04 in grey ink."""
    if img.ndim != 3:
        return False
    x0, y0, x1, y1 = (int(v) for v in b)
    sub, m = img[y0:y1, x0:x1], ink[y0:y1, x0:x1]
    c, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    seen = st[1:, 4] >= 4                                           # less than that is the scan's grain
    w, h, area = (st[1:][seen, k] for k in (2, 3, 4))
    if len(w) < SPOTS or area.sum() > 0.07 * m.size or np.maximum(w, h).max() > 0.6 * mh:
        return False
    long, short = np.maximum(w, h), np.minimum(w, h)
    if ((long >= 5) & ((long > 2.2 * short) | (area < 0.4 * w * h))).sum() > 0.08 * len(w):     # a smaller one has no shape
        return False
    # the paper's share of each colour that each spot keeps: brown takes blue away first and red last
    paper = np.maximum(1.0, [np.median(sub[..., k][m == 0]) for k in range(3)])
    at, px = lab[m > 0], sub[m > 0]
    n = np.maximum(1, np.bincount(at, minlength=c))
    r = np.stack([np.bincount(at, px[:, k], minlength=c) / n / paper[k] for k in range(3)], 1)[1:][seen]
    d = r[:, 2] - r[:, 0]
    if np.median(d) < 0.06 or (d > 0.02).mean() < 0.95 or np.median(r[:, 1] - r[:, 0]) < 0:
        return False
    g = cv2.blur(_grey(sub), (3, 3))
    weak = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 5)
    st = cv2.connectedComponentsWithStats(weak, connectivity=8)[2][1:]
    return not len(st) or int(st[:, 2:4].max()) <= mh


SPOTS = 12          # spots at least, before a patch can be a stain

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


def layout_page(img: np.ndarray, lines: list, width_pt: float | None = None, tables: list = (), save=None, flat=None) -> Page:
    """lines: reader.Line in reading order, in img's pixels. tables: khatkhan.tables.Table with the same coordinates.
    save(crop) stores a picture and returns its name. A turned page is laid out straightened (straight()); flat: the
    reader's map of a photographed page (khatkhan/flat.py), which is laid out on the sheet put flat and cut to its paper."""
    if flat is not None:
        from khatkhan.flat import flatten
        if width_pt is not None:        # a pixel of the sheet is one of the photo, in the middle of the page
            width_pt *= flat.shape[1] / img.shape[1]
        (img, lines, tables), turn = flatten(flat, img, lines, tables), 0.0
    else:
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
    pale, stains = [], [] if BESIDE else None
    pics = find_pictures(img, ink, boxes + [t.box for t in tables], rules, mh, _limit(_grey(raw), boxes), pale,
                         [l.box for l in lines if readable(l)] + [t.box for t in tables], stains) if save else []
    if flat is not None:
        from khatkhan.flat import off_page
        pics, _ = off_page(pics, [], [l.box for l in lines if readable(l)], (W, H), mh)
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
    if flat is not None:
        _, drawn = off_page([], drawn, [l.box for l in lines], (W, H), mh)
        drawn = follow_rules(all_ink, drawn, mh)
    inbox = RU.box_of(rl, [l.box for l in lines]) if rl.boxes else [None] * len(lines)

    def pt(b):
        return [round(v * k, 2) for v in b]
    ps, strokes = [], {}
    page = np.median(img[::7, ::7].reshape(-1, img.shape[2]), 0) if img.ndim == 3 else np.zeros(3)
    dots = []
    free = _without_rules(ink, drawn, boxes, mh) if BESIDE else ink
    said = []
    places = _headings([l.box for l in lines], drawn, mh) if save and BESIDE else [None] * len(lines)
    for l, held, col in zip(lines, inbox, places):
        cell = any(t.box[0] <= (l.box[0] + l.box[2]) / 2 <= t.box[2] and t.box[1] <= (l.box[1] + l.box[3]) / 2 <= t.box[3] for t in tables)
        clean = ink if cell else free
        ib, base = _tighten(clean, l.box)
        if save and BESIDE and not cell:
            sides, words, off = _beside(clean, ib, l, col)
            if any(sides):
                dots += [b for b in sides if b]
                ib, base = _tighten(clean, [sides[0][2] + 1 if sides[0] else l.box[0], l.box[1], sides[1][0] - 1 if sides[1] else l.box[2], l.box[3]])
                # what was read there is on the page only as a small picture: said
                said += [["ornament", pt(b), t] for b, t in zip(sides, (l.text[len(l.text) - off[1]:].strip(), l.text[:off[0]].strip())) if b and t]
                l = _shorter(l, words, off[0])
        dot = _bullet(clean, ib, l.text, flat is not None) if save else None
        if dot:
            dots.append(dot)
            ib = _tighten(clean, [l.box[0], l.box[1], dot[0] - 1, l.box[3]])[0]
        pair = _ornaments(clean, ib, l.text) if save and not dot else []
        if pair:
            dots += pair
            ib, base = _tighten(clean, [pair[0][2] + 1, l.box[1], pair[1][0] - 1, l.box[3]])
        if not any(c.isalpha() for c in l.text):
            base = ib[3]                # digits stand on the line; the row with most of their ink can be anywhere
        text, spans = raised_in(l.text, l.raised, marks(l))
        p = Piece(text, pt(ib), spans, round(base * k, 2), *_colours(img, ib, page, flat is not None))
        strokes[id(p)] = _stroke(clean, ib) * k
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
    intable = [t.box for t in tables] + pics + pale + (stains or [])
    rules = [r for r in drawn if not any(t[0] - mh <= (r[0] + r[2]) / 2 <= t[2] + mh and t[1] - mh <= (r[1] + r[3]) / 2 <= t[3] + mh for t in intable)
             and (r[2] - r[0] > r[3] - r[1] and 0.01 * H < r[1] < 0.99 * H or 0.01 * W < r[0] < 0.99 * W and r[3] - r[1] > r[2] - r[0])]
    return Page(round(width_pt, 2), round(H * k, 2), blocks, _rgb(page) if _coloured(page) and flat is None else [], small, [pt(r) for r in rules],
                turn=round(turn, 3), flat=flat and flat.to_dict(), left=[["spots", pt(b)] for b in stains or []] + said)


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
    return (big if len(big) <= 12 else []) + (dots if len(dots) <= 2 * len(lines) else []) + (    # more is a dirty scan
        _numbers(m, big + dots, lines, mh) if BESIDE else [])


def _numbers(m: np.ndarray, found: list, lines: list, mh: float) -> list:
    """Small print in the page's first or last row, or beyond it, that the line finder passed over: a page number beside
    the running head is 0.4 line heights tall in small type, and was taken for dirt. m: the ink no one
    has claimed. Digits are thin strokes; a round full spot is none. At most two at each end, or it is a dirty scan."""
    if len(lines) < 4:
        return []
    H, W = m.shape
    x0, x1 = min(b[0] for b in lines) - mh, max(b[2] for b in lines) + mh
    out = []
    for end in (min(lines, key=lambda b: b[1] + b[3]), max(lines, key=lambda b: b[1] + b[3])):
        head = end[1] + end[3] < H
        ya, yb = (max(0.02 * H, end[1] - 3 * mh), end[3] + 0.7 * mh) if head else (end[1] - 0.7 * mh, min(0.98 * H, end[3] + 3 * mh))
        a, b, u, v = int(ya), int(yb), int(max(0.03 * W, x0)), int(min(0.97 * W, x1))
        if b - a < 2 or v - u < 2:
            continue
        sub = m[a:b, u:v].astype(np.uint8)
        n, k = max(24, int(1.2 * mh)), max(1, int(0.35 * mh))
        # a rule too bent to be found as one ties the number to itself
        sub &= 1 - cv2.dilate(cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((1, n), np.uint8)), np.ones((3, 1), np.uint8))
        c, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(sub, np.ones((max(1, k // 3), k), np.uint8)))
        own = []
        for i in range(1, c):
            x, y, w, h, _ = (int(q) for q in st[i])
            on = sub[y:y + h, x:x + w] * (lab[y:y + h, x:x + w] == i)
            ys, xs = np.nonzero(on)
            if not xs.size:
                continue
            w, h = int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1
            q = [u + x + int(xs.min()), a + y + int(ys.min()), u + x + int(xs.max()) + 1, a + y + int(ys.max()) + 1]
            if not 0.25 * mh <= h <= 1.5 * mh or not 0.1 * mh <= w <= 4 * mh or xs.size > 0.65 * w * h and h < 1.8 * w or xs.size < 0.12 * w * h:
                continue
            # cut by the region's border: a part of something larger
            if q[0] <= u or q[2] >= v or q[1] <= a or q[3] >= b:
                continue
            if not any(_overlap(q[0], q[2], f[0], f[2]) > 0 and _overlap(q[1], q[3], f[1], f[3]) > 0 for f in found):
                own.append(q)
        out += own if len(own) <= 2 else []
    return out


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
    # a page number beside the running head says nothing about its weight: the round zeros of «۳۰۰» pass for a heavy pen
    said = lambda b: [p for r in b.rows for p in r.pieces if any(c.isalpha() for c in p.text)] or [p for r in b.rows for p in r.pieces]  # noqa: E731
    w = lambda b: float(np.median([strokes.get(id(p), 0.0) for p in said(b)] or [0.0]))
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


ASCENT, DESCENT = 0.46, 0.30     # of the letter size: what a line keeps free above its baseline and under it
AIR = 0.08          # of the letter size: the white kept between a printed rule and the letters, where there is room
LARGER = 1.6        # how much more a short line's letters may outgrow the page's than its ink does: a line without tall letters is low
# what these signs need over the baseline and under it in the output font (Noto Naskh), for a line beside a printed rule
TALL = ((0.84, "آأإٔ"), (0.78, "گ()[]{}؟?!/|"), (0.70, "الکكطظdbfhklt"), (0.60, "۰۱۲۳۴۵۶۷۸۹0123456789"))
DEEP = ((0.31, "جچحخعغمنیيىئوؤرزژقصضسشلپgjpqy"), (0.15, "()[]{}،؛,;/|"))


def _reach(text: str, table, least: float) -> float:
    return next((v for v, cs in table if any(c in cs for c in text)), least)


def _bars(page, rows: list) -> list:
    """The page's level rules for keep_apart, those a point or two apart as one: rules, y (top, bottom), and the pieces of
    the rows printed over and under them, by row. A box's side is none: it stands where its uprights end."""
    level = sorted((r for r in page.rules if r[2] - r[0] > r[3] - r[1]), key=lambda r: r[1] + r[3])
    up = [r for r in page.rules if r[2] - r[0] <= r[3] - r[1]]
    out = []
    for r in level:
        y = (r[1] + r[3]) / 2
        if any(r[0] - 4 < u[0] < r[2] + 4 and u[1] - 4 < y < u[3] + 4 for u in up):
            continue
        # a stroke of a headline's own letters, or a form's blank: in the line, and shorter than it
        if any(p.box[1] < y < p.box[3] and 0.7 * (r[2] - r[0]) < _overlap(r[0], r[2], p.box[0], p.box[2]) < 0.9 * (p.box[2] - p.box[0]) for l, _ in rows for p in l.pieces):
            continue
        w = min(1.0, (r[3] - r[1]) / 2)
        if out and y - out[-1]["mid"] < 5 and _overlap(r[0], r[2], *out[-1]["x"]) > 0:
            v = out[-1]
            v["rules"].append(r); v["y"][1] = y + w; v["mid"] = y; v["x"] = (min(v["x"][0], r[0]), max(v["x"][1], r[2]))
        else:
            out.append(dict(rules=[r], y=[y - w, y + w], mid=y, x=(r[0], r[2]), over={}, under={}))
    for v in out:
        y = sum(v["y"]) / 2
        for i, (r, b) in enumerate(rows):
            on = [p for p in r.pieces if _overlap(p.box[0], p.box[2], *v["x"]) > 2]
            # only a line near enough to touch it
            if on and min(abs(p.base - y) for p in on) < 1.5 * b.size:
                v["over" if sum(p.box[1] + p.box[3] for p in on) / 2 / len(on) < y else "under"][i] = on
    return out


def keep_apart(page) -> int:
    """No typed line is set over another, whatever the picture was: the last step of the layout, once the
    letter sizes are known. From the top of the page down, a line that stands too near under one above it (nearer than
    0.75 of a letter size, both of one size) is moved down as far as needed, and the page grows when its last line does
    not fit any more. Two that only touch at their ends on one row are parted there instead. A printed rule keeps clear of
    the letters over it and under it too: it moves where there is room, else the line under it. Returns how
    many lines moved."""
    rows = []
    for b in page.blocks:
        if b.kind != "image":
            rows += [(r, b) for r in ([r for c in b.table["cells"] for r in c[5]] if b.table else b.rows) if r.pieces]
    low, high = lambda r: max(p.base for p in r.pieces), lambda r: min(p.base for p in r.pieces)  # noqa: E731
    order = sorted(range(len(rows)), key=lambda i: (high(rows[i][0]), -rows[i][0].box[2], i))

    def part(p, q) -> bool:
        """Two pieces on one row that share only their ends: cut both back to the middle of what they share."""
        a, b = (p, q) if p.box[0] + p.box[2] <= q.box[0] + q.box[2] else (q, p)
        over = a.box[2] - b.box[0]
        if over > 0.25 * min(a.box[2] - a.box[0], b.box[2] - b.box[0]):
            return False
        a.box[2] = b.box[0] = round((a.box[2] + b.box[0]) / 2, 2)
        return True
    done, moved = [], 0
    bars, laid = _bars(page, rows), []
    for i in order + [None]:
        # a rule comes once every line that was printed above it stands: it keeps clear of them, and what is under it of it
        for v in [v for v in bars if i is None or i in v["under"]]:
            bars.remove(v); laid.append(v)
            lo = max((p.base + _reach(p.text, DEEP, 0.02) * rows[j][1].size for j, ps in v["over"].items() for p in ps), default=0.0)
            hi = min((p.base - _reach(p.text, TALL, 0.55) * rows[j][1].size for j, ps in v["under"].items() for p in ps), default=page.height)
            # and a little white besides where there is room for it: just clear still looks as if it touched
            air = min(AIR * max((rows[j][1].size for j in [*v["over"], *v["under"]]), default=0.0), max(0.0, (hi - lo - v["y"][1] + v["y"][0]) / 2))
            to = max(lo + air - v["y"][0], min(0.0, hi - air - v["y"][1]))
            if abs(to) > 0.02:
                for q in v["rules"]:
                    q[1] = round(q[1] + to, 2); q[3] = round(q[3] + to, 2)
                v["y"] = [v["y"][0] + to, v["y"][1] + to]
        if i is None:
            break
        r, b = rows[i]
        ps = sorted(r.pieces, key=lambda p: p.box[0] + p.box[2])
        if any(_overlap(p.box[0], p.box[2], q.box[0], q.box[2]) > 0 and not part(p, q) for p, q in zip(ps, ps[1:])) \
                or any(_overlap(p.box[0], p.box[2], q.box[0], q.box[2]) > 0 for k, p in enumerate(ps) for q in ps[k + 1:]):
            # one on the other: side by side over the row's width, each by its own
            x, wide = min(p.box[0] for p in ps), max(p.box[2] for p in ps)
            k = (wide - x) / max(0.01, sum(p.box[2] - p.box[0] for p in ps))
            for p in ps:
                w = (p.box[2] - p.box[0]) * k
                p.box[0], p.box[2] = round(x, 2), round(x + w, 2); x += w
        # each line above pushes; what is pushed can meet the next one, so until nothing is too near
        shift, again = 0.0, True
        while again:
            again = False
            for v in laid:
                for p in v["under"].get(i, ()):
                    need = v["y"][1] + _reach(p.text, TALL, 0.55) * b.size - p.base - shift
                    if need > 0.02:
                        shift, again = shift + need, True
            for s, c in done:
                need = DESCENT * c.size + ASCENT * b.size
                for p in r.pieces:
                    for q in s.pieces:
                        gap = p.base + shift - q.base
                        if gap >= need - 0.02 or gap <= -(DESCENT * b.size + ASCENT * c.size) + 0.02 \
                                or _overlap(p.box[0], p.box[2], q.box[0], q.box[2]) <= 0:
                            continue
                        if abs(gap) < 0.3 * min(b.size, c.size) and part(p, q):
                            continue
                        shift, again = shift + need - gap, True
        if shift > 0:
            moved += 1
            for p in r.pieces:
                p.base = round(p.base + shift, 2); p.box[1] = round(p.box[1] + shift, 2); p.box[3] = round(p.box[3] + shift, 2)
        r.box = _union([p.box for p in r.pieces]) if shift > 0 else r.box
        done.append((r, b))
    if moved:
        for b in page.blocks:
            if b.rows:
                b.box = _union([r.box for r in b.rows])
        page.height = round(max([page.height] + [low(r) + (DESCENT + 0.5) * b.size for r, b in rows]), 2)
    return moved


EVEN = True         # straight line ends, even margins, one sheet size (khatkhan/even.py); the benches that hold a typed page
                    # against the place of its print switch it off


def settle(pages: list, measure):
    """The last steps for typed pages, once the letter sizes are known: line ends, lines kept apart, margins."""
    from khatkhan import even
    for pg in pages:
        if EVEN:
            even.line_ends(pg, measure)
        keep_apart(pg)
    if EVEN:
        even.margins(pages)


def harmonise(pages: list, measure, apart: bool = True) -> float:
    """Letter sizes for every block, from the width of its lines in the output font (measure(text, bold) is the width
    at size 1). Returns the document's body size. A block within 12 % of it gets exactly that size: a printed book has
    one body size, and the scatter is the reader's and the font's, not the printer's. apart: no line is left over
    another and the margins are evened (settle); off for text hidden on its scan, which lies where the scan's words are."""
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
            # a short line's letters are never so much larger than the page's when their ink is not
            if bh and h(b) and n <= 120 and not b.table:
                b.size = min(b.size, max(body, LARGER * body * h(b) / bh))
            b.size = min(b.size, 1.3 * b.pitch) if b.pitch else b.size
            b.size = round(2 * min(96.0, max(5.0, b.size))) / 2
    if apart:
        settle(pages, measure)
    return round(2 * body) / 2

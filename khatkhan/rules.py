"""Printed rules on a page, and what they say about its layout.

    rl = find(grey, quads, mh)              # Rules: free vertical and horizontal rules, and ruled boxes
    rl = without(rl, tables)                # a table found by khatkhan/tables.py keeps its own rules
    quads = cut(quads, rl, mh)              # no text line runs across a column rule

The strokes are those of the table finder (tables._strokes, tables._pieces: long thin runs of ink, tolerant of a small
lean), so nothing new is computed in kind. Strokes that touch are one drawing, and a drawing is one of three things:

  - a frame with nothing ruled inside: a box. Its text is one block (a price or telephone box beside a masthead was
    read line by line together with the header lines level with it);
  - a grid, or a frame with rules inside: a table, or a form. Left alone here: the table finder knows cells, and a row
    of single digits cut at every rule loses digits;
  - anything else: free rules. A vertical one at least SEPARATOR line heights tall stands between two columns, a
    horizontal one ends a section.

Everything is in the coordinates of the grey picture given; `mh` is the height of the page's median line box.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from khatkhan import tables as T

# Strokes looked for: ACROSS and DOWN line heights long at least (a box of two short lines has sides 2 line heights
# tall; the table finder uses 2.2 and 1.2). A column rule is SEPARATOR tall, as reader.rule_pieces asks on newspapers.
ACROSS, DOWN, SEPARATOR = 3.0, 1.5, 4.0
JOIN = 2.0          # pieces of one worn rule up to this many line heights apart are one rule
SIDE = 0.6          # a frame's side shows over this share of its length (worn frames have gaps)
WORN = 0.3          # ... but one side may be worn down to this share
INNER = 0.5         # a rule inside a frame over this share of its width or height makes it a table, not a box
BOX_W, BOX_H = 3.0, 1.2     # line heights: no box is smaller
PAGE = 0.5          # a frame round this share of the page's lines is the page's border, not a box
EDGE = 0.012        # of the picture's width or height: a stroke this near its border is the scan's edge


@dataclass
class Rules:
    v: list = field(default_factory=list)       # free vertical rules: (y0, y1, x at y0, x at y1)
    h: list = field(default_factory=list)       # free horizontal rules: (x0, x1, y at x0, y at x1)
    boxes: list = field(default_factory=list)   # frames with nothing ruled inside: (x0, y0, x1, y1)

    def __bool__(self):
        return bool(self.v or self.h or self.boxes)


def _runs(group, mh):
    """A gathered line's strokes joined over gaps of JOIN line heights: (start, end, place at start, place at end,
    ink length)."""
    out = []
    for s in sorted(group):
        if out and s[0] - out[-1][1] <= JOIN * mh:
            a = out[-1]
            out[-1] = (a[0], max(a[1], s[1]), a[2], s[3] if s[1] >= a[1] else a[3], a[4] + s[1] - s[0])
        else:
            out.append((s[0], s[1], s[2], s[3], s[1] - s[0]))
    return out


def find(g: np.ndarray, quads: list, mh: float) -> Rules:
    """g: the page in grey, upright (a turned page is turned level first). quads: its text lines."""
    mh = max(6.0, float(mh))
    hm, vm = T._strokes(g, mh, ACROSS, DOWN)
    low = []
    for q in quads:          # a line's own long strokes (a kashida, letters on one baseline) are no rule
        q = np.float32(q)
        e = (q[3] - q[0] + q[2] - q[1]) / 2
        if abs(e[1]) < 1.8 * mh:
            low.append([[float(v) for v in p] for p in q])
            cv2.fillConvexPoly(hm, np.round(np.stack([q[0] + 0.15 * e, q[1] + 0.15 * e, q[2] - 0.15 * e, q[3] - 0.15 * e])).astype(np.int32), 0)
    if not hm.any() and not vm.any():
        return Rules()
    H, W = g.shape[:2]
    k = max(3, int(0.7 * mh)) | 1
    n, lab = cv2.connectedComponents(cv2.dilate(hm | vm, np.ones((k, k), np.uint8)))
    hp, vp = T._pieces(hm, True, mh), T._pieces(vm, False, mh)

    def own(s):             # what the painting over left of a line's stroke at the painted band's edge: the edge of a
        x, y = (s[0] + s[1]) / 2, s[4]      # leaning line is drawn a pixel apart by OpenCV and by the browser's code
        for q in low:
            if min(q[0][0], q[3][0]) <= x <= max(q[1][0], q[2][0]):
                yt = q[0][1] + (x - q[0][0]) / max(1e-3, q[1][0] - q[0][0]) * (q[1][1] - q[0][1])
                yb = q[3][1] + (x - q[3][0]) / max(1e-3, q[2][0] - q[3][0]) * (q[2][1] - q[3][1])
                if yt + 0.15 * (yb - yt) - 1 <= y <= yb - 0.15 * (yb - yt) + 1:
                    return True
        return False
    hp = [s for s in hp if not own(s)]
    at = lambda y, x: int(lab[min(H - 1, max(0, int(round(y)))), min(W - 1, max(0, int(round(x))))])
    draw = {}                                   # drawing -> (its horizontal strokes, its vertical strokes)
    for s in hp:                                # not the dark edge of a scan: it runs along the picture's border
        if EDGE * H < s[4] < (1 - EDGE) * H:
            draw.setdefault(at(s[2], s[0] + 1), ([], []))[0].append(s)
    for s in vp:
        if EDGE * W < s[4] < (1 - EDGE) * W:
            draw.setdefault(at(s[0] + 1, s[2]), ([], []))[1].append(s)
    out = Rules()
    mid = [np.float32(q).mean(0) for q in quads]
    place = lambda grp: sum(s[4] * (s[1] - s[0]) for s in grp) / sum(s[1] - s[0] for s in grp)
    cover = lambda grp: sum(s[1] - s[0] for s in grp)
    QA = np.array([(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()) for q in map(np.float32, quads)], float).reshape(-1, 4)

    def letters(s):         # a stroke down that stands inside detected lines for LETTERS of its length: tall letters of
        ys = np.arange(int(s[0]), int(s[1]))[:, None]                                                   # lines set close
        q = QA[(QA[:, 0] <= s[4]) & (s[4] <= QA[:, 2])]
        return int(((q[:, 1] <= ys) & (ys <= q[:, 3])).any(1).sum()) >= LETTERS * len(ys)
    for d, (hs, vs) in sorted(draw.items()):
        hg, vg = T._gather(hs, 0.5 * mh), T._gather(vs, 0.5 * mh)
        if len(hg) >= 2 and len(vg) >= 2:
            x0, x1, y0, y1 = place(vg[0]), place(vg[-1]), place(hg[0]), place(hg[-1])
            w, h = x1 - x0, y1 - y0
            # the four sides, each shown over most of its length between the two it meets; one of them may be worn
            # down to WORN of it (the official gazette's telephone box has half of its right side left)
            def side(grp, a, n):
                c = cover(grp)
                return 2 if c >= SIDE * n and min(s[0] for s in grp) <= a + 0.25 * n and max(s[1] for s in grp) >= a + 0.75 * n \
                    else 1 if c >= WORN * n else 0
            sides = [side(hg[0], x0, w), side(hg[-1], x0, w), side(vg[0], y0, h), side(vg[-1], y0, h)] if w > 0 and h > 0 else [0]
            framed = min(sides) >= 1 and sum(sides) >= 7
            if framed:
                held = sum(x0 <= m[0] <= x1 and y0 <= m[1] <= y1 for m in mid)
                if len(mid) > 1 and held >= PAGE * len(mid):
                    hg, vg = hg[1:-1], vg[1:-1]         # the page's own border, or the paper's edge: what it holds is free
                else:
                    inner = any(cover(s) >= INNER * w for s in hg[1:-1]) or \
                        any(cover([p for p in s if not letters(p)]) >= INNER * h for s in vg[1:-1])
                    if not inner and w >= BOX_W * mh and h >= BOX_H * mh:
                        out.boxes.append((float(x0), float(y0), float(x1), float(y1)))
                    continue                            # with rules inside it is a table or a form: the table finder's
        hr = [r for grp in hg for r in _runs(grp, mh)]
        vr = [r for grp in vg for r in _runs(grp, mh)]
        # a grid: a rule down and a rule across that cross, each going on a line height past the other on both sides.
        # A column rule that hangs from the rule under a masthead only touches it, and so do a frame's sides
        if any(a[0] + mh < (b[2] + b[3]) / 2 < a[1] - mh and b[0] + mh < (a[2] + a[3]) / 2 < b[1] - mh for a in vr for b in hr):
            continue
        out.v += [tuple(map(float, r[:4])) for r in vr if r[1] - r[0] >= SEPARATOR * mh and r[4] >= 0.5 * (r[1] - r[0])]
        out.h += [tuple(map(float, r[:4])) for r in hr if r[1] - r[0] >= ACROSS * mh and r[4] >= 0.5 * (r[1] - r[0])]
    out.v.sort(), out.h.sort(), out.boxes.sort()        # the order must not hang on how the drawings were numbered
    return out


def without(rl: Rules, tables: list) -> Rules:
    """The rules and boxes that are not part of a table the table finder found."""
    if not tables or not rl:
        return rl
    inside = lambda x, y: any(t.box[0] <= x <= t.box[2] and t.box[1] <= y <= t.box[3] for t in tables)
    return Rules([r for r in rl.v if not inside((r[2] + r[3]) / 2, (r[0] + r[1]) / 2)],
                 [r for r in rl.h if not inside((r[0] + r[1]) / 2, (r[2] + r[3]) / 2)],
                 [b for b in rl.boxes if not inside((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)])


def moved(rl: Rules, k: float) -> Rules:
    """The same rules with every coordinate times k (pixels to points)."""
    return Rules([tuple(v * k for v in r) for r in rl.v], [tuple(v * k for v in r) for r in rl.h], [tuple(v * k for v in b) for b in rl.boxes])


def flattened(rl: Rules, low) -> Rules:
    """The rules on the page put flat, as reader.flat_box puts the lines: low(x, y) is how far a place stands too low."""
    up = lambda x, y: y - low(x, y)  # noqa: E731
    return Rules([(up(r[2], r[0]), up(r[3], r[1]), r[2], r[3]) for r in rl.v],
                 [(r[0], r[1], up(r[0], r[2]), up(r[1], r[3])) for r in rl.h],
                 [(b[0], up((b[0] + b[2]) / 2, b[1]), b[2], up((b[0] + b[2]) / 2, b[3])) for b in rl.boxes])


def x_at(r, y: float) -> float:
    """Where a vertical rule stands at height y (it may lean)."""
    return r[2] + (r[3] - r[2]) * min(1.0, max(0.0, (y - r[0]) / max(1e-6, r[1] - r[0])))


def y_at(r, x: float) -> float:
    return r[2] + (r[3] - r[2]) * min(1.0, max(0.0, (x - r[0]) / max(1e-6, r[1] - r[0])))


# Two lines set close whose last letters stand under each other (the lam of «ریال» twice, in the gazette's price box on
# a small copy of the page, 12 px a line) close up into one stroke down, 0.6 of the box's height: it looked like a rule
# inside the frame, and the box was left to the table finder, which finds no table there. 0.8 of that stroke lies inside
# the two lines' boxes; a rule between two cells lies between the lines
LETTERS = 0.7

GUTTER = 0.75       # of a column rule's length has clean paper on both sides


def beside(ink: np.ndarray, r, mh: float, quads: list) -> float:
    """Of the rows where a vertical rule runs through a detected line, the share with no ink on either side of it,
    from 0.1 to 0.25 of a line height away (a generated page sets its text 0.3 from the rule); 1 when it runs through none. A column rule stands in a gutter, also where
    the line finder joined the two columns' lines over it; a scanner's streak or a fold runs through the letters."""
    H, W = ink.shape[:2]
    a, b = max(2, int(0.1 * mh)), max(2, int(0.15 * mh))
    ys = np.arange(max(0, int(r[0])), min(H, int(r[1]) + 1))
    if not len(ys) or not len(quads):
        return 1.0
    # whole arrays: row by row and line by line in Python this took 5.2 s on a page of 3000 x 4200 with 40 rules
    xs = np.rint(r[2] + (r[3] - r[2]) * np.clip((ys - r[0]) / max(1e-6, r[1] - r[0]), 0.0, 1.0)).astype(np.int64)
    Q = np.float32(quads)
    x0, y0, x1, y1 = Q[:, :, 0].min(1).astype(float), Q[:, :, 1].min(1).astype(float), Q[:, :, 0].max(1).astype(float), Q[:, :, 1].max(1).astype(float)
    y0, y1 = y0 + 0.2 * (y1 - y0), y1 - 0.2 * (y1 - y0)
    near = (x0 < xs.max()) & (x1 > xs.min())        # only the lines the rule can run through
    x0, y0, x1, y1 = x0[near], y0[near], x1[near], y1[near]
    use = (xs - a - b >= 0) & (xs + a + 1 + b <= W)
    use &= ((x0 < xs[:, None]) & (xs[:, None] < x1) & (y0 <= ys[:, None]) & (ys[:, None] <= y1)).any(1)
    ys, xs = ys[use], xs[use]
    if not len(ys):
        return 1.0
    k = np.arange(b)
    dirty = ink[ys[:, None], xs[:, None] - a - b + k].any(1) | ink[ys[:, None], xs[:, None] + a + 1 + k].any(1)
    return float((~dirty).mean())


def crossings(q: np.ndarray, rl: Rules, mh: float) -> list[float]:
    """x where free vertical rules cross a detected line: the rule runs past most of the line's height, more than a
    line height inside it from both ends, and goes on above or below it by a line height: a tall letter of a
    headline is a long thin stroke too, but it ends with its line."""
    xl, xr = float(min(q[0, 0], q[3, 0])), float(max(q[1, 0], q[2, 0]))
    cuts = []
    for r in rl.v:
        x = x_at(r, float(q[:, 1].mean()))
        if not xl + mh < x < xr - mh:
            continue
        # the line's top and bottom where the rule stands: a sloping line's upright box is much taller than the line
        yt, yb = (float(a[1] + (x - a[0]) / max(1e-3, b[0] - a[0]) * (b[1] - a[1])) for a, b in ((q[0], q[1]), (q[3], q[2])))
        if min(r[1], yb) - max(r[0], yt) >= 0.6 * (yb - yt) and max(yt - r[0], r[1] - yb) >= mh:
            cuts.append(x_at(r, (yt + yb) / 2))
    out = []
    for x in sorted(cuts):          # two rules closer than a line height: a double rule, cut once
        if not out or x - out[-1] >= mh:
            out.append(x)
    return out


def cut(quads: list, rl: Rules, mh: float) -> list:
    """Each detected line cut where a column rule crosses it (the detector joins the lines of two columns across
    a thin rule, and both columns were then read as one line and typed over each other)."""
    if not rl.v:
        return list(quads)
    from khatkhan.reader import _cut_quad
    out = []
    for q in quads:
        q = np.asarray(q, np.float32)
        c = crossings(q, rl, mh)
        out += _cut_quad(q, c, mh) if c else [q]
    return out


def box_of(rl: Rules, boxes: list, share: float = 0.5) -> list:
    """For each line box (x0, y0, x1, y1), the index of the ruled box its middle lies in (the smallest such), or None.
    A frame round `share` of the page's lines or more is the page's border, not a box."""
    own = []
    for b in boxes:
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hit = [(r[2] - r[0]) * (r[3] - r[1]) for r in rl.boxes]
        hit = [(a, k) for k, (a, r) in enumerate(zip(hit, rl.boxes)) if r[0] <= x <= r[2] and r[1] <= y <= r[3]]
        own.append(min(hit)[1] if hit else None)
    for k in range(len(rl.boxes)):
        if sum(o == k for o in own) >= max(1.0, share * len(boxes)) and len(boxes) > 1:
            own = [None if o == k else o for o in own]
    return own

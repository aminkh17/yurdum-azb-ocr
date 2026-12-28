"""Columns of running text set close together with no rule between them.

A newspaper sets its columns 0.4 to 1 line heights apart, no wider than a word gap in a justified line. The line finder then
joins lines across the gap, and the few joined boxes that are left hide the gap from the reading order, which read such
a page row by row. What tells a gutter from a word gap is not its width but that row after row leaves the same strip
white and begins or ends at it. So the edges of the ink are looked at on all rows together (find), the lines that still run over
such a gutter are cut (cut_at), and the lines are read column by column (regions).

A table's cells and the halves of couplets line up just so. Columns are taken only where the text on both sides fills
its column from edge to edge on most rows (_filled), which cells do not; couplets are told by their rhyme, as elsewhere."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CLEAR = 0.8             # of a gutter's rows respect it, before a line is cut there at a narrower white
GAP = 0.25              # line heights: the narrowest white that parts two pieces of ink
EDGE = 1.5              # ... and how far from a gutter a line may begin or end and still count as standing at it (an indent)
OVER = 3.0              # a line over the gutter weighs as much as this many rows that respect it
ROWS, ROWS_NARROW = 8.0, 12.0   # rows that must respect a gutter; a narrower one than NARROW line heights needs more
NARROW = 0.5
# How far the lines' ends and beginnings at a gutter spread, both sides' median distance from their middle added up: at
# 116 drawn gutters 0.08 line heights (nine in ten under 0.34), at 126 chains of word gaps in 12 held-out books 0.7
# (nine in ten over 0.42), though those ran over up to 27 rows (2026-12-27)
SPREAD = 0.3
WIDTH = 5.0             # line heights: no column is narrower
FILL, FILL_SHARE = 0.8, 0.55    # a column's rows as wide as FILL of its full ones: at least this share of them
# ... and rows that end at one place, within FLUSH_AT line heights: justified text 0.71 or more in 98 of 100 drawn columns (0.56 in one), a
# table's cells 0.44 at most
FLUSH, FLUSH_AT = 0.5, 0.5
# Lines that run over the gutter within BEYOND line heights above its first or below its last row, as a share of its rows (two
# are always allowed: a heading, a caption): columns end where their gutter ends, but a chain of word gaps only stops
# because the next lines of the same text close it. On 16 pages of held-out books cut by mistake 3-9 such lines beside 8-14 rows,
# at drawn gutters 0-4 beside up to 37. Not asked where the line finder itself saw the gap on BROKEN of the rows
BEYOND, BEYOND_SHARE, BROKEN = 6.0, 0.2, 0.5
APART = 1.2
AS_WIDE = 0.6           # a line is cut only at a white this share of the gutter's own: a date line or a footnote has a mere word gap there
LEAN = 0.06
LEANS = [0.0] + [s * k / 200 for k in range(1, 13) for s in (1, -1)]


@dataclass
class Gutter:
    x: float            # at height y
    y: float
    lean: float         # x per y
    top: float
    bottom: float
    rows: float
    wide: float = 0.0   # the white between the columns' edges

    def at(self, y):
        return self.x + self.lean * (y - self.y)


def _height(q) -> float:
    return float(min(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[1] - q[0])))


def _white(ink, q):
    """(is each step along the line white, steps): the middle of the box only, as reader._line_gaps looks at it."""
    w, h = int(np.linalg.norm(q[1] - q[0])), int(np.linalg.norm(q[3] - q[0]))
    if w < 2 or h < 4:
        return None, 0
    m = cv2.getAffineTransform(q[[0, 1, 3]], np.float32([[0, 0], [w, 0], [0, h]]))
    line = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST)[int(0.2 * h):int(0.8 * h)]
    return line.sum(0) <= 255 * 0.05 * h, w


def _runs(mask) -> list[tuple[int, int]]:
    e = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(e[::2].tolist(), e[1::2].tolist()))


def pieces(ink, quads, mh) -> np.ndarray:
    """(y, x0, x1) of each stretch of ink in the body lines, parted at whites of GAP line heights; sorted by y."""
    out = []
    for q in quads:
        if _height(q) > 1.6 * mh:
            continue
        white, w = _white(ink, q)
        if not w:
            continue
        l, r = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2
        a = None
        def put(a, b):
            p, s = l + (r - l) * (a / w), l + (r - l) * (b / w)
            out.append((float(p[1] + s[1]) / 2, float(p[0]), float(s[0])))
        end = None
        for x0, x1 in _runs(~white):
            if a is not None and x0 - end >= GAP * mh:
                put(a, end); a = None
            a = x0 if a is None else a
            end = x1
        if a is not None:
            put(a, end)
    return np.array(sorted(out), np.float64).reshape(-1, 3)


def _ends(y, mh) -> tuple[float, float]:
    """The first and last row of a gutter. A caption or a heading over the columns, or a line under them, may have a word gap
    just there: a row or two at either end that stand apart from the others are not the columns'."""
    r = [float(y[0])]
    for v in y[1:]:
        if v - r[-1] > 0.4 * mh:
            r.append(float(v))
    d = np.diff(r)
    if len(d) < 4:
        return r[0], r[-1]
    far = 1.7 * float(np.median(d))
    a = max([k + 1 for k in range(2) if d[k] > far] or [0])
    z = min([len(r) - 2 - k for k in range(2) if d[len(d) - 1 - k] > far] or [len(r) - 1])
    return r[a], r[z]


def find(ink, quads, mh) -> list[Gutter]:
    """The gutters that many rows together show, before the test of their columns."""
    P = pieces(ink, quads, mh)
    if len(P) < 2 * ROWS:
        return []
    Y, A, B = P.T
    ym, step, m = float(Y[0] + Y[-1]) / 2, 0.2 * mh, 0.1 * mh
    x0, x1 = float(A.min()) + WIDTH * mh, float(B.max()) - WIDTH * mh
    n = int((x1 - x0) / step) + 1 if x1 > x0 else 0
    if n < 1:
        return []
    X = x0 + step * np.arange(n)

    def runs(s, X):
        """For each x: (rows, first piece, last piece) of the stretch that respects a line leaning by s best."""
        d = s * (Y - ym); a, b = (A - d)[:, None], (B - d)[:, None]
        v = 0.5 * ((b <= X + m) & (b >= X - EDGE * mh)).astype(np.float32) + 0.5 * ((a >= X - m) & (a <= X + EDGE * mh)) - OVER * ((a + m < X) & (X < b - m))
        c = np.vstack([np.zeros((1, len(X)), np.float32), np.cumsum(v, 0, dtype=np.float32)])
        least = np.minimum.accumulate(c, 0)
        e = (c - least).argmax(0); k = np.arange(len(X)); best = (c - least)[e, k]
        return [(float(best[i]), int(np.flatnonzero(c[:e[i] + 1, i] == least[e[i], i])[-1]), int(e[i]) - 1) if best[i] >= ROWS else None for i in k]
    cands = [(r[0], s, float(x), r[1], r[2]) for s in LEANS for x, r in zip(X, runs(s, X)) if r]
    cands.sort(key=lambda c: (-c[0], abs(c[1]), c[2]))
    out = []
    for r, s, x, i, j in cands:
        g = Gutter(x, ym, s, float(Y[i]), float(Y[j]), r)
        if any(abs(g.at(y) - o.at(y)) < 0.8 * WIDTH * mh for o in out for y in ((o.top + o.bottom) / 2,)
               if min(g.bottom, o.bottom) > max(g.top, o.top)):
            continue
        g = _fitted(g, i, j, P, ym, mh)
        if g:
            out.append(g)
    return sorted(out, key=lambda g: g.x)


def _fitted(g, i, j, P, ym, mh) -> Gutter | None:
    """The gutter moved and leaned to the edges of the pieces i to j that stand at it; None when it is none."""
    s, x, m = g.lean, g.x, 0.1 * mh
    y = P[i:j + 1, 0] - ym; l, rt = P[i:j + 1, 2] - s * y, P[i:j + 1, 1] - s * y
    on, of = (l <= x + m) & (l >= x - EDGE * mh), (rt >= x - m) & (rt <= x + EDGE * mh)
    # lines on both sides, not one column beside a picture and a few word gaps under it
    if min(on.sum(), of.sum()) < 0.5 * max(ROWS, g.rows):
        return None
    l, yl, rt, yr = l[on], y[on], rt[of], y[of]
    gl, gr = float(np.median(l)), float(np.median(rt))
    nl, nr = np.abs(l - gl) <= 0.5 * mh, np.abs(rt - gr) <= 0.5 * mh
    t, u = np.concatenate([yl[nl], yr[nr]]), np.concatenate([l[nl] - gl, rt[nr] - gr])
    fit = float(np.sum((t - t.mean()) * (u - u.mean())) / max(np.sum((t - t.mean()) ** 2), 1e-6)) if len(t) else 0.0
    # another line than the one that was tried, or one that leans more than a slanted photo makes a column lean
    if abs(fit) * (g.bottom - g.top) > mh or abs(s + fit) > LEAN:
        return None
    l, rt = l - fit * yl, rt - fit * yr
    gl, gr = float(np.median(l)), float(np.median(rt))
    g.x, g.lean, g.wide = (gl + gr) / 2, s + fit, gr - gl
    if gr - gl < (NARROW if g.rows < ROWS_NARROW else GAP) * mh:
        return None
    # word gaps one under the other (a "river") wander, columns begin and end at one place
    if float(np.median(np.abs(l - gl)) + np.median(np.abs(rt - gr))) > SPREAD * mh:
        return None
    g.top, g.bottom = _ends(np.sort(np.concatenate([yl, yr])) + ym, mh)
    return g


def whites(ink, quads, mh) -> list:
    """For each body line (the white stretches along it, its length in the same steps); None for a taller one."""
    out = []
    for q in quads:
        white, w = _white(ink, q) if _height(q) <= 1.6 * mh else (None, 0)
        out.append(([(a, b) for a, b in _runs(white) if b - a >= 0.1 * mh], w) if w else None)
    return out


def cut_at(W, quads, gutters, mh) -> list[list]:
    """Each line as its pieces: cut at every gutter it crosses, at the white nearest to it. No white, no cut. A white much
    narrower than the gutter (AS_WIDE) is a word gap in a date line over the columns or a footnote under them, unless the rows
    right above and below both respect the gutter, as nearly all do: then it is a column's line that runs a little over."""
    L = [((q[0] + q[3]) / 2, (q[1] + q[2]) / 2) for q in quads]
    cuts = [[] for _ in quads]
    for g in gutters:
        rows, narrow = [], []                           # (height, does the line there respect the gutter)
        for n, ((l, r), white) in enumerate(zip(L, W)):
            y = float(l[1] + r[1]) / 2; x = g.at(y)
            if not g.top - 0.6 * mh <= y <= g.bottom + 0.6 * mh:
                continue
            if not l[0] + 0.8 * mh < x < r[0] - 0.8 * mh:
                if min(abs(l[0] - x), abs(r[0] - x)) <= EDGE * mh:
                    rows.append((y, True))
                continue
            near = []
            if white:
                px = white[1] / max(float(r[0] - l[0]), 1.0); t = (x - float(l[0])) * px
                near = [c for c in ((max(0.0, a - t, t - b), a, b) for a, b in white[0]) if c[0] <= 0.5 * mh]
            full = [c for c in near if c[2] - c[1] >= AS_WIDE * g.wide * px]
            rows.append((y, bool(full)))
            if full:
                cuts[n].append(min(full)[1:])
            elif near:
                narrow.append((n, y, min(near)[1:]))
        for n, y, c in narrow:
            ok = sum(k for _, k in rows) >= CLEAR * len(rows)
            for side in (-1, 1):
                d = [((v - y) * side, k) for v, k in rows if 0.5 * mh < (v - y) * side <= 3 * mh]
                ok = ok and bool(d) and all(k for v, k in d if v <= min(d)[0] + 0.5 * mh)
            if ok:
                cuts[n].append(c)
    out = []
    for q, white, cs in zip(quads, W, cuts):
        w = white[1] if white else 1
        at = lambda t: (q[0] + (q[1] - q[0]) * (t / w), q[3] + (q[2] - q[3]) * (t / w))  # noqa: E731
        parts, left = [], (q[0], q[3])
        for a, b in sorted(set(cs)):
            m = min(0.15 * mh, (b - a) / 3)             # a little white at the cut, as the line finder leaves
            t, u = at(a + m)
            parts.append(np.float32([left[0], t, u, left[1]])); left = at(b - m)
        parts.append(np.float32([left[0], q[1], q[2], left[1]]))
        out.append(parts)
    return out


def _ended(g, quads, mh) -> bool:
    """Do the columns end where the gutter does (BEYOND)?"""
    far = max(BEYOND * mh, 5 * (g.bottom - g.top) / max(g.rows - 1, 1))            # five rows, where the lines stand wide apart
    beyond = begin = end = 0
    for q in quads:
        if _height(q) > 1.6 * mh:
            continue
        a, b = float(q[0, 0] + q[3, 0]) / 2, float(q[1, 0] + q[2, 0]) / 2
        y = float(q[:, 1].sum()) / 4; x = g.at(y)
        inside = g.top - 0.6 * mh <= y <= g.bottom + 0.6 * mh
        if a + 0.8 * mh < x < b - 0.8 * mh:
            beyond += not inside and g.top - far < y < g.bottom + far
        elif inside:
            begin += abs(a - x) < EDGE * mh; end += abs(b - x) < EDGE * mh
    return beyond <= max(2, BEYOND_SHARE * g.rows) or (g.rows >= ROWS_NARROW and min(begin, end) >= BROKEN * g.rows)


def _rows(C, mh) -> np.ndarray:
    """(x0, x1, y) of each row of a column's boxes: the line finder breaks a widely set line into its words. Pieces further
    than APART line heights from each other are a table's cells and stay by themselves."""
    out = []
    for b in C[np.argsort(C[:, 1] + C[:, 3], kind="stable")]:
        y = (b[1] + b[3]) / 2
        if out and y - out[-1][2] <= 0.5 * mh and max(b[0], out[-1][0]) - min(b[2], out[-1][1]) <= APART * mh:
            out[-1] = (min(out[-1][0], b[0]), max(out[-1][1], b[2]), y)
        else:
            out.append((b[0], b[2], y))
    return np.array(out, np.float64).reshape(-1, 3)


def _filled(W, quads, gutters, mh) -> tuple[list, list[Gutter]]:
    """(the lines cut, the gutters with running text on both sides: rows that fill their column). A gutter beside a column
    that fails goes, the weakest first (it may be what spoils its neighbours' columns), and the lines are cut anew."""
    gs = sorted(gutters, key=lambda g: g.x)
    while gs:
        cut = [p for ps in cut_at(W, quads, gs, mh) for p in ps]
        C = np.array([(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in cut], np.float64)
        x, y = (C[:, 0] + C[:, 2]) / 2, (C[:, 1] + C[:, 3]) / 2
        bad = set()
        for k, g in enumerate(gs):
            for side in (-1, 1):
                far = [o for o in gs if min(o.bottom, g.bottom) > max(o.top, g.top) and (o.x - g.x) * side > 0]
                o = min(far, key=lambda o: abs(o.x - g.x)) if far else None
                on = (g.top <= y) & (y <= g.bottom) & ((x - g.at(y)) * side > 0)
                if o is not None:
                    on &= (o.at(y) - x) * side > 0
                r = _rows(C[on], mh); w = np.sort(r[:, 1] - r[:, 0])
                # most of them at the gutter: beside the hanging names of a play the next text may be the facing page
                near = np.abs(r[:, 0 if side > 0 else 1] - (g.x + g.lean * (r[:, 2] - g.y))) <= EDGE * mh + g.wide / 2
                if len(w) < ROWS / 2 or near.sum() < 0.5 * len(w):
                    bad.add(k); continue
                full, mid = float(w[int(0.9 * (len(w) - 1))]), (g.top + g.bottom) / 2
                if o is not None:                       # (lines still joined over the gutter are wider than the column)
                    dist = abs(o.at(mid) - g.at(mid))
                    if full < 0.7 * dist:
                        bad.add(k); continue
                    full = min(full, dist)
                left = np.sort(r[:, 0] - g.lean * (r[:, 2] - g.y))
                if full < WIDTH * mh or (w >= FILL * full).sum() < FILL_SHARE * len(w) \
                        or (np.searchsorted(left, left + FLUSH_AT * mh, side="right") - np.arange(len(w))).max() < FLUSH * len(w):
                    bad.add(k)
        if not bad:
            return cut, gs
        gs.pop(min(sorted(bad), key=lambda k: gs[k].rows))
    return quads, []


def split(ink, quads) -> tuple[list, list[Gutter]]:
    """(the lines, cut where they run over a gutter; the gutters between columns of running text)."""
    if len(quads) < ROWS:
        return quads, []
    Q = [np.asarray(q, np.float32) for q in quads]
    mh = max(4.0, sorted(map(_height, Q))[len(Q) // 2])
    gs = [g for g in find(ink, Q, mh) if _ended(g, Q, mh)]
    if not gs:
        return quads, []
    cut, gs = _filled(whites(ink, Q, mh), Q, gs, mh)
    return (cut, gs) if gs else (quads, [])


def regions(ix, B, mh, gutters, couplets, order) -> list[tuple[tuple, list[int]]]:
    """[(frame, its lines in order)] for each part of the page set in such columns: the columns from the right, each from its top.
    A line over all the gutters ends the columns above it. `couplets(right, left)` says whether two columns are the
    halves of couplets: such a part is left alone. `order(lines)` puts the lines of one column in order (a gutter not found
    here may show there)."""
    out, left = [], list(ix)
    gs = sorted(gutters, key=lambda g: g.top)
    yc, xc = (lambda i: (B[i][1] + B[i][3]) / 2), (lambda i: (B[i][0] + B[i][2]) / 2)
    while gs:
        part = [gs.pop(0)]                              # gutters side by side make one part
        more = True
        while more:
            t, b = min(g.top for g in part), max(g.bottom for g in part)
            new = [g for g in gs if min(b, g.bottom) - max(t, g.top) > 0.5 * min(b - t, g.bottom - g.top)]
            part += new; gs = [g for g in gs if g not in new]; more = bool(new)
        part.sort(key=lambda g: -g.x)
        crosses = lambda i, g: B[i][0] + 0.8 * mh < g.at(yc(i)) < B[i][2] - 0.8 * mh
        inside = {i for i in left if t - 0.6 * mh <= yc(i) <= b + 0.6 * mh}
        # and on past the gutters' ends, where only one column goes on, up to a line over a gutter or a white band
        for sign in (1, -1):
            edge = b if sign > 0 else t
            for i in sorted((i for i in left if i not in inside and (yc(i) - edge) * sign > 0), key=lambda i: yc(i) * sign):
                if (yc(i) - edge) * sign > 2.5 * mh or B[i][3] - B[i][1] > 1.6 * mh or any(crosses(i, g) for g in part):
                    break
                inside.add(i); edge = yc(i)
        cols = [[] for _ in range(len(part) + 1)]
        stops = []
        for i in sorted(sorted(inside), key=yc):
            if all(crosses(i, g) for g in part):
                stops.append(i); continue
            # a heading over some of the columns goes with the rightmost of them
            x = B[i][2] - 0.8 * mh if any(crosses(i, g) for g in part) else xc(i)
            cols[sum(x < g.at(yc(i)) for g in part)].append(i)
        # (a part of the page may hold a masthead's few lines beside the end of a gutter)
        if sum(len(c) >= ROWS / 2 for c in cols) < 2 or any(couplets(r, l) for r, l in zip(cols, cols[1:])):
            continue
        seq, lo = [], float("-inf")
        for s in stops + [None]:
            hi = yc(s) if s is not None else float("inf")
            for c in cols:
                c = [i for i in c if lo <= yc(i) < hi]
                seq += order(c) if c else []
            seq += [s] if s is not None else []
            lo = hi
        if len(seq) < 2:
            continue
        out.append(((min(B[i][0] for i in seq), min(B[i][1] for i in seq), max(B[i][2] for i in seq), max(B[i][3] for i in seq)), seq))
        left = [i for i in left if i not in inside]
    return out

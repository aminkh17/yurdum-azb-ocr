"""Tables without a model: where they are, their rows, columns and merged cells, and each text line put in its cell.

    tables = find_tables(img, quads)                   # quads of the line finder, or lines already read
    quads, owner = cut_lines(quads, tables, img)       # owner[i]: (table, cell) of quads[i], or None
    lines, owner = in_table_order(lines, owner, tables)

Two kinds. A ruled table comes from its printed lines: long thin strokes, the patch of paper they span is flattened (a
phone photo leans and curls), the strokes are gathered into row and column lines, and two neighbouring cells with no
stroke between them are one merged cell. An unruled one comes from the gaps between the line boxes: at least three rows
and three columns whose gaps stand above each other.

A false table on a letter, a form, two-column text or verse is worse than a missed one, so everything
doubtful is left alone: an unruled table of two columns (it looks like label and value, or the halves of a couplet),
columns filled to both edges (running text), frames holding paragraphs, and rows of "label: value".

Column 0 is the rightmost. Only numpy and OpenCV's basic calls, so that it can be ported to JavaScript. `mh` below is
the height of the page's median line box, the unit of every distance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

TURNED = True       # tables on turned pages too
DASHES = True       # a cell that holds only «-» gets a line
LABEL = re.compile(r"(^|\D)\s*:(\s|$)|:\s*$")            # a colon after a label, not the one in 10:30


@dataclass
class Cell:
    row: int
    col: int                                    # 0 is the rightmost
    row_span: int
    col_span: int
    box: tuple[float, float, float, float]      # x0, y0, x1, y1 in the source image
    quad: np.ndarray | None = None              # its corners there (tl, tr, br, bl): the page may lean
    dash: bool = False                          # the finder saw one short flat stroke in it and nothing else


@dataclass
class Table:
    box: tuple[float, float, float, float]
    n_rows: int
    n_cols: int
    cells: list[Cell] = field(default_factory=list)
    ruled: bool = True
    quad: np.ndarray | None = None


def _bounds(p):
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _quad_of(l):
    q = getattr(l, "quad", None if hasattr(l, "box") else l)
    if q is None:
        x0, y0, x1, y1 = l.box; q = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return np.float32(q)


def _warp(m, p):
    return cv2.perspectiveTransform(np.float32(p).reshape(-1, 1, 2), m).reshape(np.shape(p))


def _inside(quad, p) -> bool:
    return cv2.pointPolygonTest(np.float32(quad).reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) >= 0


def find_tables(img: np.ndarray, lines: list) -> list[Table]:
    quads = [_quad_of(l) for l in lines]
    if len(quads) < 4:
        return []
    texts = [getattr(l, "text", "") for l in lines]
    Q = np.stack(quads)
    top, side = Q[:, 1] - Q[:, 0], Q[:, 3] - Q[:, 0]
    w, h = np.linalg.norm(top, axis=1), np.linalg.norm(side, axis=1)
    mh = max(6.0, float(np.median(np.minimum(w, h))))
    long = w > 3 * h
    ang = float(np.median(np.arctan2(top[long, 1], top[long, 0]))) if long.sum() >= 3 else 0.0
    if abs(ang) > 0.35:         # a page lying on its side is turned before it is read, not here
        return []
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = g.shape
    c, s = np.cos(ang), np.sin(ang)
    R = np.float64([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    b = _bounds(_warp(R, np.float32([[0, 0], [W, 0], [W, H], [0, H]])))
    R[0, 2], R[1, 2] = -b[0], -b[1]
    if abs(ang) < 0.004:
        R = np.eye(3); flat = g
    else:
        flat = cv2.warpAffine(g, R[:2], (int(b[2] - b[0]) + 1, int(b[3] - b[1]) + 1), borderMode=cv2.BORDER_REPLICATE)
    hm, vm = _strokes(flat, mh, 2.2, 1.2)
    FQ = _warp(R, Q)
    for q in FQ:            # a line's long letters make strokes too: they would tie a table to the text round it
        e = (q[3] - q[0] + q[2] - q[1]) / 2
        if abs(e[1]) < 1.8 * mh:
            cv2.fillConvexPoly(hm, np.round(np.stack([q[0] + 0.15 * e, q[1] + 0.15 * e, q[2] - 0.15 * e, q[3] - 0.15 * e])).astype(np.int32), 0)
    out = _ruled(flat, hm, vm, FQ, mh)
    rest = [i for i in range(len(FQ)) if not any(_inside(t.quad, FQ[i].mean(0)) for t in out)]
    ban = np.zeros_like(flat)
    for p in FQ:
        cv2.fillConvexPoly(ban, np.round(p).astype(np.int32), 1)
    for t in out:
        cv2.fillConvexPoly(ban, np.round(t.quad).astype(np.int32), 1)
    out += _unruled(flat, ban, FQ[rest], [texts[i] for i in rest], hm, mh)
    back = np.linalg.inv(R)
    for t in out:
        for x in [t] + t.cells:
            x.quad = np.clip(_warp(back, x.quad), 0, [W - 1, H - 1]).astype(np.float32); x.box = _bounds(x.quad)
    return sorted(out, key=lambda t: t.box[1])


# ----------------------------------------------------------------------------------------------------------------
# Ruled tables

def _strokes(g, mh, across, down):
    """Masks of the straight horizontal and vertical strokes at least `across` and `down` line heights long. Ink is
    thickened by a pixel each side first, so that a 1-px rule leaning by a few degrees still makes a run."""
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 2 * int(0.5 * mh) + 5, 9)
    out = []
    for n, flat in ((across, True), (down, False)):
        n = max(8, int(n * mh)); gap = max(3, int((0.35 if flat else 0.2) * mh))
        k = lambda a: np.ones((1, a) if flat else (a, 1), np.uint8)
        m = cv2.dilate(ink, np.ones((3, 1) if flat else (1, 3), np.uint8))
        out.append(cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k(gap)), cv2.MORPH_OPEN, k(n)))
    return out


def _pieces(m, flat, mh):
    """(start, end, place at the start, place at the end, mean place) of each thin stroke along its own direction."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        u0, lu, lv = (x, w, h) if flat else (y, h, w)
        if a > lu * (0.35 * mh + 2):        # a bar or a picture, not a rule
            continue
        roi = lab[y:y + h, x:x + w] == k
        roi = roi if flat else roi.T
        e = max(1, min(lu, int(0.3 * mh)))
        v0 = y if flat else x
        ends = [v0 + float(np.nonzero(r)[0].mean()) for r in (roi[:, :e], roi[:, -e:])]
        out.append((u0, u0 + lu, ends[0], ends[1], float(cen[k][1 if flat else 0])))
    return out


def _ruled(g, hm, vm, quads, mh):
    H, W = g.shape
    # strokes that touch, or nearly (a worn rule has gaps), are one drawing
    k = max(3, int(0.7 * mh)) | 1
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(hm | vm, np.ones((k, k), np.uint8)))
    out = []
    for x, y, w, h, _ in st[1:]:
        if w - k < 4 * mh or h - k < 2.2 * mh:
            continue
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        hp, vp = _pieces(hm[y0:y1, x0:x1], True, mh), _pieces(vm[y0:y1, x0:x1], False, mh)
        if len(hp) < 2 or len(vp) < 2:
            continue
        t = _grid(g, quads, (x0, y0, x1, y1), hp, vp, mh)
        if t:
            out.append((len(t.cells), t))
    # a drawing inside another: the one with more cells (a frame or the paper's edge round a table fails _grid's count)
    out.sort(key=lambda t: -len(t[1].cells)); keep = []
    for _, t in out:
        if not any(_inside(o.quad, t.quad.mean(0)) or _inside(t.quad, o.quad.mean(0)) for o in keep):
            keep.append(t)
    return keep


def _lean(p, mid, size):
    """Slope of the strokes as a line over their place: both sides of a photographed table lean, not alike."""
    a = np.float64([(v, (e1 - e0) / max(1, u1 - u0), (u1 - u0) ** 2) for u0, u1, e0, e1, v in p])
    a = a[np.abs(a[:, 1]) < 0.2]
    if not len(a):
        return lambda v: 0.0
    med = np.median(np.repeat(a[:, 1], np.maximum(1, (np.sqrt(a[:, 2]) / 10).astype(int))))
    a = a[np.abs(a[:, 1] - med) < 0.06]
    if not len(a):
        return lambda v: med
    w = np.sqrt(a[:, 2]); d = (a[:, 0] - mid) / size
    if len(a) < 4 or np.ptp(d) < 0.3:
        m = float(np.average(a[:, 1], weights=a[:, 2]))
        return lambda v: m
    k, m = np.linalg.lstsq(np.stack([d, np.ones_like(d)], 1) * w[:, None], a[:, 1] * w, rcond=None)[0]
    return lambda v: float(m + k * (v - mid) / size)


def _gather(p, tol):
    """Strokes standing at one place (within tol) make one line: lists of strokes, in order of place."""
    out = []
    for s in sorted(p, key=lambda s: s[4]):
        if out:
            L = [q[1] - q[0] for q in out[-1]]
            if s[4] - sum(q[4] * l for q, l in zip(out[-1], L)) / sum(L) <= tol:
                out[-1].append(s); continue
        out.append([s])
    return out


def _course(strokes, n, mh):
    """Where a gathered line runs along 0..n: bent like the paper when its strokes cover most of it, else straight."""
    u = np.float64([x for s in strokes for x in (s[0], (s[0] + s[1]) / 2, s[1])])
    v = np.float64([x for s in strokes for x in (s[2], s[4], s[3])])
    w = np.sqrt(np.repeat([s[1] - s[0] for s in strokes], 3))
    t = np.arange(n)
    if np.ptp(u) > 0.6 * n:
        c = np.polyval(np.polyfit(u / n, v, 2, w=w), t / n)
        if np.ptp(c) < 0.8 * mh:
            return c
    return np.full(n, np.average(v, weights=w))


def _seen(m, course, tol):
    """For each step along a line: is there a stroke within tol of its course?"""
    n = len(course); at = np.round(course).astype(int); t = np.arange(n); hit = np.zeros(n, bool)
    for d in range(-tol, tol + 1):
        hit |= m[np.clip(at + d, 0, m.shape[0] - 1), t] > 0
    return hit


def _grid(g, quads, box, hp, vp, mh):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    sh, sv = _lean(hp, h / 2, h), _lean(vp, w / 2, w)
    # corners of the flat table on the page: where its leaning sides meet
    src = []
    for cy in (0.0, float(h)):
        for cx in (0.0, float(w)):
            x, y = cx, cy
            for _ in range(4):
                y = cy + sh(cy) * (x - w / 2); x = cx + sv(cx) * (y - h / 2)
            src.append((x + x0, y + y0))
    m = int(0.6 * mh); fw, fh = w + 2 * m, h + 2 * m
    M = cv2.getPerspectiveTransform(np.float32(src), np.float32([[m, m], [m + w, m], [m, m + h], [m + w, m + h]]))
    f = cv2.warpPerspective(g, M, (fw, fh), borderMode=cv2.BORDER_REPLICATE)
    hm, vm = _strokes(f, mh, 1.5, 0.9)
    q = [_bounds(p) for p in _warp(M, quads)]
    q = [b for b in q if 0 < (b[0] + b[2]) / 2 < fw and 0 < (b[1] + b[3]) / 2 < fh]

    # no row rule runs through the middle of a text line: what does is the line's own long letters
    for X0, Y0, X1, Y1 in q:
        if Y1 - Y0 < 1.8 * mh:
            t = 0.15 * (Y1 - Y0)
            hm[int(max(0, Y0 + t)):int(max(0, Y1 - t)), int(max(0, X0 - 0.3 * mh)):int(X1 + 0.3 * mh)] = 0

    def letter(a, b, x):            # a column rule is taller than the line it passes, a letter is not
        return any(Y0 - 0.2 * mh <= a and b <= Y1 + 0.2 * mh and X0 + 0.1 * mh < x < X1 - 0.1 * mh for X0, Y0, X1, Y1 in q)
    hp = [s for s in _pieces(hm, True, mh) if s[1] - s[0] >= 1.4 * mh]
    vp = [s for s in _pieces(vm, False, mh) if not letter(s[0], s[1], s[4])]
    if not hp or not vp:
        return None
    total = lambda L: sum(s[1] - s[0] for s in L)
    rows = [L for L in _gather(hp, 0.4 * mh) if total(L) >= 2.5 * mh]
    cols = [L for L in _gather(vp, 0.4 * mh) if total(L) >= 1.3 * mh]
    if not rows or not cols:
        return None
    ys, xs = [_course(L, fw, mh) for L in rows], [_course(L, fh, mh) for L in cols]
    # a table without its outer frame still ends where its rules end
    # (where two of them end: one alone may run on as a scratch or a fold)
    def ends(lines):
        a, b = sorted(min(s[0] for s in L) for L in lines), sorted(max(s[1] for s in L) for L in lines)
        return (a[1], b[-2]) if len(lines) > 2 else (a[0], b[-1])
    (T, B), (L_, R_) = ends(cols), ends(rows)
    ys = ([np.full(fw, float(T))] if ys[0].mean() - T > 0.8 * mh else []) + ys + ([np.full(fw, float(B))] if B - ys[-1].mean() > 0.8 * mh else [])
    xs = ([np.full(fh, float(L_))] if xs[0].mean() - L_ > 0.8 * mh else []) + xs + ([np.full(fh, float(R_))] if R_ - xs[-1].mean() > 0.8 * mh else [])
    tol = max(2, int(0.15 * mh))
    for _ in range(12):
        if len(ys) < 3 or len(xs) < 3:
            return None
        hit_h, hit_v = [_seen(hm, c, tol) for c in ys], [_seen(vm.T, c, tol) for c in xs]
        yc, xc = [int(c.mean()) for c in ys], [int(c.mean()) for c in xs]
        e = max(1, int(0.1 * mh))
        share = lambda hit, a, b: float(hit[a + e:max(b - e, a + e + 1)].mean())
        ch = np.array([[share(v, a, b) for a, b in zip(xc, xc[1:])] for v in hit_h])
        cv = np.array([[share(v, a, b) for a, b in zip(yc, yc[1:])] for v in hit_v])
        # a line that never runs from one crossing to the next is a letter's stroke or a speck
        bare = lambda i, j: not any(Y0 + 0.1 * (Y1 - Y0) < yc[i] < Y1 - 0.1 * (Y1 - Y0) and Y1 - Y0 < 1.8 * mh
                                    and min(X1, xc[j + 1]) - max(X0, xc[j]) > 0.5 * (X1 - X0) for X0, Y0, X1, Y1 in q)
        kr = [i for i in range(len(ys)) if i in (0, len(ys) - 1) or any(ch[i, j] >= 0.7 and bare(i, j) for j in range(len(xc) - 1))]
        # ... and so is one that only runs through text: letters standing under each other
        clear = lambda j, i: not any(X0 + 0.15 * mh < xc[j] < X1 - 0.15 * mh and min(Y1, yc[i + 1]) - max(Y0, yc[i]) > 0.4 * min(Y1 - Y0, yc[i + 1] - yc[i])
                                     for X0, Y0, X1, Y1 in q)
        kc = [j for j in range(len(xs)) if j in (0, len(xs) - 1) or any(cv[j, i] >= 0.7 and clear(j, i) for i in range(len(yc) - 1))]
        if len(kr) == len(ys) and len(kc) == len(xs):
            # an outer strip that no inner rule enters and that is not closed itself is text beside the table, taken in
            # by a scratch, the edge of the paper or the rule of a neighbour
            open_r = lambda i, e: not (cv[1:-1, i] >= 0.45).any() and (ch[e] < 0.45).mean() + (cv[[0, -1], i] < 0.45).sum() > 0.5
            open_c = lambda j, e: not (ch[1:-1, j] >= 0.45).any() and (cv[e] < 0.45).mean() + (ch[[0, -1], j] < 0.45).sum() > 0.5
            # ... or much higher than the rows: the rest of the page between the table and the edge of the paper
            hr = np.diff([c.mean() for c in ys])
            tall = lambda i: not (cv[1:-1, i] >= 0.45).any() and len(hr) > 2 and hr[i] > 3 * np.median(hr) and hr[i] > 5 * mh
            # such a gap inside the grid: the paper's edge or a frame round two tables, each found on its own
            if any(tall(i) for i in range(1, len(hr) - 1)):
                return None
            if open_r(0, 0) or tall(0):
                kr = kr[1:]
            elif open_r(-1, -1) or tall(-1):
                kr = kr[:-1]
            elif open_c(0, 0):
                kc = kc[1:]
            elif open_c(-1, -1):
                kc = kc[:-1]
            else:
                break
        ys, xs = [ys[i] for i in kr], [xs[j] for j in kc]
    nr, nc = len(ys) - 1, len(xs) - 1
    # most of the inner rules must be there: the paper's edge with tables inside it is a grid of mostly missing ones
    if (np.concatenate([ch[1:-1].ravel(), cv[1:-1].ravel()]) >= 0.45).mean() < 0.5:
        return None
    col = lambda x: int(np.clip(np.searchsorted(xc, x) - 1, 0, nc - 1)); row = lambda y: int(np.clip(np.searchsorted(yc, y) - 1, 0, nr - 1))
    texts = {}
    for b in q:
        texts.setdefault((row((b[1] + b[3]) / 2), col((b[0] + b[2]) / 2)), []).append(b)
    # a table's lines stop at its rules; a fold or a shadow runs through the lines of a paragraph
    over = sum(any(b[0] + 0.5 * mh < xc[j] < b[2] - 0.5 * mh and cv[j, row((b[1] + b[3]) / 2)] >= 0.45 for j in range(1, nc)) for b in q)
    if over > 0.2 * len(q):
        return None
    # cells with no stroke between them are one, unless the line is there for the other cells and both sides hold text
    # of their own: then a piece of the rule is worn away
    par = list(range(nr * nc))

    def root(i):
        while par[i] != i:
            i = par[i]
        return i
    for r in range(nr):
        for c in range(nc):
            if c + 1 < nc and cv[c + 1][r] < 0.45:
                a, b = texts.get((r, c)), texts.get((r, c + 1)); at = xs[c + 1][min(fh - 1, (yc[r] + yc[r + 1]) // 2)]
                worn = (cv[c + 1] >= 0.45).mean() >= 0.6 and a and b and not any(p[0] + 0.3 * mh < at < p[2] - 0.3 * mh for p in a + b)
                if not worn:
                    par[root(r * nc + c + 1)] = root(r * nc + c)
            if r + 1 < nr and ch[r + 1][c] < 0.45:
                a, b = texts.get((r, c)), texts.get((r + 1, c))
                worn = (ch[r + 1] >= 0.45).mean() >= 0.6 and a and b and min(p[1] for p in b) - max(p[3] for p in a) > 0.4 * mh
                if not worn:
                    par[root((r + 1) * nc + c)] = root(r * nc + c)
    # every merged cell is a rectangle: grow to the bounds until nothing overlaps
    while True:
        bb = {}
        for i in range(nr * nc):
            r, c = divmod(i, nc); k = root(i); z = bb.get(k, (r, c, r, c))
            bb[k] = (min(z[0], r), min(z[1], c), max(z[2], r), max(z[3], c))
        change = False
        for k, (r0, c0, r1, c1) in bb.items():
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    if root(r * nc + c) != root(k):
                        par[root(r * nc + c)] = root(k); change = True
        if not change:
            break
    used_r = sorted({z[0] for z in bb.values()}) + [nr]; used_c = sorted({z[1] for z in bb.values()}) + [nc]
    NR, NC = len(used_r) - 1, len(used_c) - 1
    if NR < 2 or NC < 2 or len(bb) < 4 or max((z[2] - z[0] + 1) * (z[3] - z[1] + 1) for z in bb.values()) > 0.5 * nr * nc:
        return None
    # frames round paragraphs, or a page's columns between rules, are no table
    load, paras = {}, 0
    for (r, c), bs in texts.items():
        load.setdefault(root(r * nc + c), []).extend(bs)
    for k, bs in load.items():
        z = bb[k]; width = xc[z[3] + 1] - xc[z[1]]
        paras += len(bs) >= 4 and width > 6 * mh and np.median([b[2] - b[0] for b in bs]) > 0.7 * width or len(bs) >= 8
    if len(load) < 3 or len(load) < (0.6 if len(bb) < 8 else 0.2) * len(bb) or paras > 0.2 * len(load):
        return None
    back = np.linalg.inv(M)

    def corner(r, c):
        x, y = float(xc[c]), float(yc[r])
        for _ in range(2):
            y = float(ys[r][int(np.clip(x, 0, fw - 1))]); x = float(xs[c][int(np.clip(y, 0, fh - 1))])
        return x, y
    quad = lambda r0, c0, r1, c1: _warp(back, np.float32([corner(r0, c0), corner(r0, c1), corner(r1, c1), corner(r1, c0)]))
    cells = []
    for r0, c0, r1, c1 in bb.values():
        r, r2, c, c2 = used_r.index(r0), used_r.index(r1 + 1), used_c.index(c0), used_c.index(c1 + 1)
        p = quad(r0, c0, r1 + 1, c1 + 1); cells.append(Cell(r, NC - c2, r2 - r, c2 - c, _bounds(p), p))
    cells.sort(key=lambda c: (c.row, c.col))
    p = quad(0, 0, nr, nc)
    a = [float(np.linalg.norm(p[i] - p[(i + 1) % 4])) for i in range(4)]
    if min(a[0], a[2]) < 0.65 * max(a[0], a[2]) or min(a[1], a[3]) < 0.65 * max(a[1], a[3]):       # no photo leans so much
        return None
    return Table(_bounds(p), NR, NC, cells, True, p)


# ----------------------------------------------------------------------------------------------------------------
# Unruled tables

def _unruled(g, ban, quads, texts, hm, mh):
    if len(quads) < 6:
        return []
    Q = np.asarray(quads)
    w = Q[:, 1, 0] - Q[:, 0, 0]
    xm, ym = float(Q[:, :, 0].mean()), float(Q[:, :, 1].mean())
    # what is left of the lean, as a line over the height of the page: a photo's rows are not parallel
    sl = (Q[:, 1, 1] - Q[:, 0, 1] + Q[:, 2, 1] - Q[:, 3, 1]) / 2 / np.maximum(w, 1); ok = (w > 4 * mh) & (np.abs(sl) < 0.15)
    k1 = k0 = 0.0
    cy, cx = Q[:, :, 1].mean(1), Q[:, :, 0].mean(1)
    if ok.sum() >= 5:
        k0 = float(np.median(sl[ok])); ok &= np.abs(sl - k0) < 0.05
        if ok.sum() >= 5 and np.ptp(cy[ok]) > 8 * mh:
            k1, k0 = np.polyfit(cy[ok] - ym, sl[ok], 1, w=np.sqrt(w[ok]))
    lean = lambda y: k0 + k1 * (y - ym)
    yc = cy - lean(cy) * (cx - xm)
    x0, x1 = (Q[:, 0, 0] + Q[:, 3, 0]) / 2, (Q[:, 1, 0] + Q[:, 2, 0]) / 2
    hh = (Q[:, 3, 1] - Q[:, 0, 1] + Q[:, 2, 1] - Q[:, 1, 1]) / 2
    out, parts, used = [], {}, set()

    def split(i):                   # the box as its pieces of text between wide white gaps
        if i not in parts:
            parts[i] = _split(g, Q[i], float(x0[i]), float(x1[i]), mh)
        return parts[i]
    ctx = split, yc, hh, texts, hm, mh, xm, ym, lean, (g, ban)
    for lines in _parallel(hm, mh):
        at = lambda k, x: np.interp(x, lines[k][:2], lines[k][2:4])
        L, Rr = min(l[0] for l in lines), max(l[1] for l in lines); bands = [[] for _ in lines[1:]]
        for i in range(len(Q)):
            k = sum(cy[i] > at(j, cx[i]) for j in range(len(lines)))
            if L - 0.3 * mh < cx[i] < Rr + 0.3 * mh and 0 < k < len(lines):
                bands[k - 1].append(i)
        if not all(bands):
            continue
        level = [float(at(k, xm)) for k in range(len(lines))]
        rows, edges, by_text = [], [level[0]], False
        for k, bd in enumerate(bands):
            tr = _rows(bd, yc, mh); many = [r for r in tr if len(r) >= 2]
            if len(many) >= 2 and len(many) >= 0.7 * len(tr):         # only the heading is ruled off
                for a, b in zip(tr, tr[1:]):
                    rows.append(a); edges.append((np.mean([yc[i] for i in a]) + np.mean([yc[i] for i in b])) / 2)
                rows.append(tr[-1]); by_text = True
            else:
                rows.append(bd)
            edges.append(level[k + 1])
        # a paragraph between two rules is no cell
        if not by_text and sum(len(_rows(bd, yc, mh)) >= 5 for bd in bands) > 0.2 * len(bands):
            continue
        t = _columns(rows, [None, None], edges, *ctx, sure=not by_text)
        if t:
            out.append(t); used.update(i for bd in bands for i in bd)
    rows = _rows([i for i in range(len(Q)) if i not in used], yc, mh)
    if not rows:
        return out
    page = float(x1.max() - x0.min())
    multi = [len(r) >= 2 and max(x1[i] - x0[i] for i in r) < 0.6 * page for r in rows]
    at = [float(np.mean([yc[i] for i in r])) for r in rows]
    runs, cur = [], []
    for k in range(len(rows)):
        far = cur and at[k] - at[cur[-1]] > 4 * mh
        if far or not multi[k] and (not cur or max(x1[i] - x0[i] for i in rows[k]) > 0.4 * page):
            runs.append(cur); cur = []
        if multi[k] or cur:
            cur = cur + [k]
    for run in runs + [cur]:
        while run and not multi[run[-1]]:
            run = run[:-1]
        if len(run) < 3:
            continue
        near = [rows[k] if 0 <= k < len(rows) and abs(at[k] - at[e]) < 2.2 * mh else None for k, e in ((run[0] - 1, run[0]), (run[-1] + 1, run[-1]))]
        t = _columns([rows[k] for k in run], near, None, *ctx)
        if t:
            out.append(t)
    return out


def _rows(ids, yc, mh):
    rows = []
    for i in sorted(ids, key=lambda i: yc[i]):
        if rows and yc[i] - np.mean([yc[j] for j in rows[-1]]) <= 0.5 * mh:
            rows[-1].append(i)
        else:
            rows.append([i])
    return rows


def _parallel(hm, mh):
    """Groups of three or more long rules of one length under each other: a table ruled only between its rows."""
    p = sorted((s for s in _pieces(hm, True, mh) if s[1] - s[0] >= 8 * mh), key=lambda s: s[4]); out = []
    for s in p:
        for g in out:
            t = g[-1]; e = mh + 0.02 * (s[1] - s[0])
            if abs(s[0] - t[0]) < e and abs(s[1] - t[1]) < e and s[4] - t[4] < 25 * mh:
                if s[4] - t[4] > 0.6 * mh:
                    g.append(s)
                break
        else:
            out.append([s])
    return [g for g in out if len(g) >= 3]


def _strays(gb, rows, yc, lo, hi, mh, xm, lean, up):
    """A column of row numbers the line finder passed over: small ink in half the rows, at one place right of every box
    (on the left, photos gave the desk beside the page). Returns, for each row, its (None, x0, x1) pieces."""
    g, ban = gb; H, W = g.shape; found = []
    y0, y1 = int(max(0, min(yc[i] for r in rows for i in r))), int(max(yc[i] for r in rows for i in r)) + 1
    text = g[y0:y1, int(max(0, lo)):int(hi)][ban[y0:y1, int(max(0, lo)):int(hi)] > 0]
    dark = max(20, 0.4 * float(np.median(text) - np.percentile(text, 3))) if len(text) else 20       # as dark as the table's text
    for k, r in enumerate(rows):
        y = float(np.mean([yc[i] for i in r])); a, b = int(max(0, hi - mh)), int(min(W, hi + 3.5 * mh)); h = int(0.5 * mh)
        ym_ = y + lean(y) * ((a + b) / 2 - xm); t = int(max(0, ym_ - h - abs(lean(y)) * (b - a) / 2)); e = int(min(H, ym_ + h + abs(lean(y)) * (b - a) / 2))
        if e - t < 4 or b - a < 4:
            continue
        roi = g[t:e, a:b]
        ink = cv2.adaptiveThreshold(roi, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 2 * int(0.5 * mh) + 5, dark) * (1 - ban[t:e, a:b])
        n, _, st, _ = cv2.connectedComponentsWithStats(ink)
        for x, yy, w, hh, s in st[1:]:
            if 0.2 * mh <= hh <= 1.1 * mh and w <= 1.5 * mh and s >= 0.02 * mh * mh:
                cx, cy = a + x + w / 2, t + yy + hh / 2
                if abs(cy - lean(y) * (cx - xm) - y) < 0.4 * mh:
                    found.append((up(cx, y), k, up(a + x, y), up(a + x + w, y)))
    found.sort(); groups = []
    for f in found:
        if groups and f[0] - groups[-1][-1][0] < 0.8 * mh:
            groups[-1].append(f)
        else:
            groups.append([f])
    out = [[] for _ in rows]
    for c in groups:
        # not the remains of a worn column rule, which are all as thin as the digit one
        if len({k for _, k, *_ in c}) >= max(3, 0.5 * len(rows)) and c[-1][0] - c[0][0] < 2.5 * mh and \
                np.mean([f[3] - f[2] > 0.22 * mh for f in c]) >= 0.5 and c[0][0] > hi and \
                len(c) <= 1.7 * len({k for _, k, *_ in c}) and sum(f[0] > hi for f in found) <= 1.6 * len(c):       # alone there: no texture
            for k in {k for _, k, *_ in c}:
                out[k].append((None, min(f[2] for f in c if f[1] == k), max(f[3] for f in c if f[1] == k)))
    return out


def _split(g, q, x0, x1, mh):
    w, h = int(x1 - x0), int(np.linalg.norm(q[3] - q[0]))
    if w < 3 * mh or h < 4:
        return [(x0, x1)]
    c = cv2.warpPerspective(g, cv2.getPerspectiveTransform(np.float32(q), np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h))
    c = c[int(0.1 * h):max(1, int(0.9 * h))]; paper = np.median(c)
    on = (c < paper - max(12, 0.35 * (paper - np.percentile(c, 2)))).sum(0) > 0
    e = np.flatnonzero(np.diff(np.concatenate([[1], on.astype(int), [1]])))
    out, a = [], x0
    for p, r in zip(e[::2], e[1::2]):
        if r - p >= 0.55 * mh and p > 0.3 * mh and r < w - 0.3 * mh:
            out.append((a, x0 + p)); a = x0 + r
    return out + [(a, x1)]


def _corridors(cnt, allow, narrow):
    """White gaps between columns, in steps: where at most `allow` rows have text. Six rows that
    agree make a narrower gap believable."""
    e = np.flatnonzero(np.diff(np.concatenate([[0], (cnt <= allow).astype(int), [0]])))
    return [(p, q) for p, q in zip(e[::2], e[1::2]) if q - p >= (2 if narrow else 3) and p > 0 and q < len(cnt) - 1]


def _columns(rows, near, edges, split, yc, hh, texts, hm, mh, xm, ym, lean, gb, sure=False):
    """rows: the line boxes of each row; near: the rows just above and below, joined when they fit the columns;
    edges: the heights of the rules between the rows, when rules made them."""
    ids = [i for r in rows for i in r]; mid = float(np.mean([yc[i] for i in ids]))
    step = mh / 5; n = len(rows); allow = 0 if n < 5 else max(1, int(0.12 * n))
    P = [[(i, a, b) for i in r for a, b in split(i)] for r in rows]
    best = None
    pa = np.array([(a, b, yc[i] - mid, k) for k, r in enumerate(P) for i, a, b in r]); wide = max(1.0, float(np.ptp(pa[:, :2])))
    tries = sorted(((abs(h) + abs(f), h / 100, f / 100) for h in range(-8, 9) for f in (-8, -4, 0, 4, 8)))
    for _, shear, fan in tries:                 # the lean of the columns, upright first; a photo's columns also fan out
        a, b = (pa[:, e] - (shear + fan * (pa[:, e] - xm) / wide) * pa[:, 2] for e in (0, 1)); lo, hi = a.min(), b.max()
        on = np.zeros((n, int((hi - lo) / step) + 2), int); k = pa[:, 3].astype(int)
        np.add.at(on, (k, ((a - lo) / step).astype(int)), 1); np.add.at(on, (k, ((b - lo) / step).astype(int) + 1), -1)
        cnt = (np.cumsum(on, 1) > 0).sum(0)
        gaps = _corridors(cnt, allow, sure or n >= 6); score = len(gaps), sum(q - p for p, q in gaps)
        if best is None or score[0] >= best[0][0] and score[1] > (1.15 if score[0] == best[0][0] else 1.0 if not fan else 1.1) * best[0][1]:
            best = score, shear, fan, lo, hi, gaps
    _, shear, fan, lo, hi, gaps = best
    up = lambda x, y: x - (shear + fan * (x - xm) / wide) * (y - mid)
    S = [[(i, up(a, yc[i]), up(b, yc[i])) for i, a, b in r] for r in P]
    least = 1 if sure and n >= 3 else 2                # two columns only between rules
    if len(gaps) < least:
        return None
    more = _strays(gb, rows, yc, lo, hi, mh, xm, lean, up)
    if any(more):
        S = [r + m for r, m in zip(S, more)]
        lo, hi = min(p[1] for r in S for p in r), max(p[2] for r in S for p in r)
        cnt = np.zeros(int((hi - lo) / step) + 2, int)
        for r in S:
            on = np.zeros(len(cnt), bool)
            for _, a, b in r:
                on[int((a - lo) / step):int((b - lo) / step) + 1] = True
            cnt += on
        gaps = _corridors(cnt, allow, sure or n >= 6)
    if len(gaps) < least:
        return None
    cut = [lo - 0.3 * mh] + [lo + (p + q) / 2 * step for p, q in gaps] + [hi + 0.3 * mh]
    nc = len(cut) - 1

    def place(r):
        got = []
        for i, a, b in r:
            c = [k for k in range(nc) if min(b, cut[k + 1]) - max(a, cut[k]) > 0.5 * mh] or [int(np.clip(np.searchsorted(cut, (a + b) / 2) - 1, 0, nc - 1))]
            got.append((i, a, b, c[0], c[-1]))
        return got
    put, rows = [place(r) for r in S], list(rows)
    while nc > 2:                           # a strip that hardly any row uses alone belongs to its neighbour
        use = [sum(any(c0 == c1 == k for *_, c0, c1 in g) for g in put) for k in range(nc)]; k = int(np.argmin(use))
        if use[k] >= 2:
            break
        side = [sum(any(c0 <= min(k, j) and c1 >= max(k, j) for *_, c0, c1 in g) for g in put) if 0 <= j < nc else -1 for j in (k - 1, k + 1)]
        del cut[k if side[0] >= side[1] else k + 1]; nc -= 1
        put = [place(r) for r in S]
    for k, r in enumerate(near):            # a heading whose words stand close comes as one box
        if r:
            p = place([(i, up(a, yc[i]), up(b, yc[i])) for i in r for a, b in split(i)])
            if len({c0 for *_, c0, c1 in p if c0 == c1}) >= max(2, nc - 1) and all(c0 == c1 for *_, c0, c1 in p) and \
                    min(a for _, a, *_ in p) > lo - mh and max(b for _, _, b, *_ in p) < hi + mh:
                put, rows = ([p] + put, [r] + rows) if k == 0 else (put + [p], rows + [r])
    # a line across most columns at either end is text beside the table
    across = lambda g: max(c1 - c0 for *_, c0, c1 in g) >= max(1, nc - 2) and len(g) < 3
    while put and not edges and across(put[0]):
        put, rows = put[1:], rows[1:]
    while put and not edges and across(put[-1]):
        put, rows = put[:-1], rows[:-1]
    n = len(rows)
    if n < 3:
        return None
    col = []                                   # for each column, its rows' left and right ends
    for k in range(nc):
        e = [[(a, b) for _, a, b, c0, c1 in g if c0 == c1 == k] for g in put]
        col.append([(min(a for a, _ in x), max(b for _, b in x)) for x in e if x])
    if min(len(c) for c in col) < 2 or sum(map(len, col)) < 0.55 * n * nc:
        return None
    if not sure and sum(len({c0 for *_, c0, _ in g}) >= 3 for g in put) < max(3, 0.5 * n):
        return None
    # columns of running text: most lines reach both edges of their column
    full = 0
    for c in col:
        l, r = np.percentile([a for a, _ in c], 20), np.percentile([b for _, b in c], 80)
        full += r - l > 5 * mh and np.mean([a < l + 0.5 * mh and b > r - 0.5 * mh for a, b in c]) >= 0.5
    # ... or two columns of long lines, whatever their edges: verse, centred text
    long = sum(np.median([b - a for a, b in c]) > 6 * mh for c in col)
    if full >= 0.5 * nc or (not sure and long >= 2):
        return None
    if sum(any(LABEL.search(texts[i]) for i in r) for r in rows) >= 0.4 * n:     # "label: value"
        return None
    ids = [i for r in rows for i in r]
    Y = [float(np.mean([yc[i] for i in r])) for r in rows]
    half = max(0.5 * mh, float(np.median([hh[i] for i in ids])) / 2)
    # rules between the rows say which text lines belong together; without them every text line is a row
    ext = [int(lo), int(hi)]; H, W = hm.shape; rule = []
    for k in range(n - 1):
        xs = np.arange(max(0, ext[0]), min(W, ext[1])); hit = []
        for y in np.arange(Y[k] + 0.4 * half, Y[k + 1] - 0.4 * half + 1):
            yy = np.round(y + lean(y) * (xs - xm)).astype(int); good = (yy >= 1) & (yy < H - 1)
            hit.append(((hm[np.clip(yy, 0, H - 1), xs] > 0) & good).mean() if len(xs) else 0)
        rule.append(max(hit, default=0) > 0.5)
    group = [0]
    by_rules = not edges and sum(rule) >= 2 and sum(rule) >= 0.35 * (n - 1)
    for k in range(n - 1):
        group.append(group[-1] + (rule[k] if by_rules else 1))
    nr = int(group[-1]) + 1
    if nr < 3:
        return None
    first = [group.index(r) for r in range(nr)]; last = [n - 1 - group[::-1].index(r) for r in range(nr)]
    ycut = [Y[0] - 1.3 * half] + [(Y[last[r]] + Y[first[r + 1]]) / 2 for r in range(nr - 1)] + [Y[-1] + 1.3 * half]

    if edges:
        ycut = list(edges)

    def corner(x, y):
        x = x + (shear + fan * (x - xm) / wide) * (y - mid); return x, y + lean(y) * (x - xm)
    quad = lambda c0, r0, c1, r1: np.float32([corner(cut[c0], ycut[r0]), corner(cut[c1], ycut[r0]), corner(cut[c1], ycut[r1]), corner(cut[c0], ycut[r1])])
    cells = []
    for r in range(nr):
        own = list(range(nc))                       # a heading across columns takes them together
        for k in range(first[r], last[r] + 1):
            for *_, c0, c1 in put[k]:
                for c in range(c0, c1 + 1):
                    own[c] = min(own[c0], own[c])
        for c in range(nc):
            if own[c] == c:
                c1 = c
                while c1 + 1 < nc and own[c1 + 1] == c:
                    c1 += 1
                p = quad(c, r, c1 + 1, r + 1); cells.append(Cell(r, nc - 1 - c1, 1, c1 - c + 1, _bounds(p), p))
    cells.sort(key=lambda c: (c.row, c.col))
    p = quad(0, 0, nc, nr)
    return Table(_bounds(p), nr, nc, cells, False, p)


# ----------------------------------------------------------------------------------------------------------------
# Lines and cells

def cut_lines(quads: list, tables: list[Table], img: np.ndarray | None = None) -> tuple[list, list]:
    """Line quads cut where they cross a cell's border, and for each the (table, cell) indices it lies in, or None. With
    the image, a piece is drawn in to its ink, an empty piece is dropped, and a ruled cell that holds ink but no line
    gets one: the line finder misses single digits and short words in narrow cells."""
    if not tables:
        return list(quads), [None] * len(quads)
    ink = None
    if img is not None:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        ink = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    short = [min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])) for q in quads]
    mh = max(6.0, float(np.median(short))) if short else 12.0
    out, owner = [], []
    for q in quads:
        q = np.float32(q); c = q.mean(0)
        ti = next((i for i, t in enumerate(tables) if _inside(t.quad, c)), None)
        if ti is None:
            out.append(q); owner.append(None); continue
        w, h = float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[3] - q[0]))
        m = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]])); back = np.linalg.inv(m)
        cq = _warp(m, np.stack([k.quad for k in tables[ti].cells]))
        t = tables[ti]; two = h > 1.6 * mh           # only a box over more than one line may be cut between rows
        parts = []
        for ci, (k, p) in enumerate(zip(t.cells, cq)):
            # the table's outer edge is no place to cut: a digit that stands out over it belongs to the cell
            s0 = 0.0 if k.col + k.col_span == t.n_cols else max(0.0, (p[0, 0] + p[3, 0]) / 2)
            s1 = w if k.col == 0 else min(w, (p[1, 0] + p[2, 0]) / 2)
            t0, t1 = (p[0, 1] + p[1, 1]) / 2, (p[2, 1] + p[3, 1]) / 2
            if not two:
                if not t0 <= h / 2 < t1:
                    continue
                t0, t1 = 0.0, h
            t0, t1 = max(0.0, t0), min(h, t1)
            if s1 - s0 > 0 and t1 - t0 > 0:
                parts.append([(s1 - s0) * (t1 - t0), ci, s0, t0, s1, t1])
        if not parts:
            out.append(q); owner.append((ti, int(np.argmin([np.hypot(*(p.mean(0) - [w / 2, h / 2])) for p in cq])))); continue
        best = max(parts)[1]
        if len(parts) == 1 or max(parts)[0] > 0.97 * w * h:
            out.append(q); owner.append((ti, best)); continue
        # between two cells the box is cut in the white beside the border; where ink runs over an unruled border there is
        # no border, and the line stays whole: half a number reads as a sure wrong one
        white = _white(ink, back, w, h) if ink is not None else None
        n0 = len(out)
        for rt in sorted({round(p[3] + p[5]) for p in parts}):
            row = sorted((p for p in parts if round(p[3] + p[5]) == rt), key=lambda p: p[2]); run = [row[0]]
            for p in row[1:]:
                a = run[-1]; gap = _gap(white, p[2], mh, t.ruled) if white is not None else (p[2], p[2])
                if gap is None:                     # joined: the larger part names the cell
                    if p[4] - p[2] > a[4] - a[2]:
                        a[1] = p[1]
                    a[4] = p[4]
                else:
                    a[4], p[2] = gap; run.append(p)
            for _, ci, s0, t0, s1, t1 in run:
                if s1 - s0 < 0.2 * mh or t1 - t0 < 0.55 * min(mh, h):
                    continue
                if two:
                    e = 0.08 * mh; t0, t1 = t0 + e * (t0 > 0), t1 - e * (t1 < h)
                if white is not None:
                    on = np.flatnonzero(~white[int(s0):max(int(s0) + 1, int(np.ceil(s1)))])
                    if len(on) < max(2, 0.08 * mh):
                        continue
                    s0, s1 = (max(s0, s0 + on[0] - 0.25 * mh) if s0 > 0 else s0), (min(s1, int(s0) + on[-1] + 1 + 0.25 * mh) if s1 < w else s1)
                out.append(_warp(back, np.float32([[s0, t0], [s1, t0], [s1, t1], [s0, t1]]))); owner.append((ti, ci))
        if len(out) == n0:
            out.append(q); owner.append((ti, best))
        elif len(out) == n0 + 1:                # nothing but margin was cut away: the reader gets the box it knows
            out[-1] = q
    if ink is not None:
        held = set(owner)
        for q in out:
            cv2.fillConvexPoly(ink, np.round(q).astype(np.int32), 0)        # read already
        for ti, t in enumerate(tables):
            for ci, c in enumerate(t.cells):
                if (ti, ci) not in held:
                    for p in _missed(ink, c, mh):
                        out.append(p); owner.append((ti, ci))
    return out, owner


def _white(ink, back, w, h):
    """For each step along a line box: no ink there (the rules above and below left out)."""
    p = cv2.warpPerspective(ink, np.linalg.inv(back), (int(np.ceil(w)), int(np.ceil(h))), flags=cv2.INTER_NEAREST)
    return p[int(0.15 * h):max(int(0.15 * h) + 1, int(0.88 * h))].sum(0) < 2


def _gap(white, s, mh, ruled):
    """(end of the left piece, start of the right one) for a cut near s, or None when text runs across. Beside a printed
    rule the white on either side of it, or the rule itself when a letter touches it; else a white gap wider than
    those between digits."""
    n = len(white); a, b = int(max(0, s - 0.4 * mh)), int(min(n, s + 0.4 * mh + 1)); e = np.flatnonzero(np.diff(np.concatenate([[0], white[a:b].astype(int), [0]])))
    runs = [(a + i, a + j) for i, j in zip(e[::2], e[1::2])]
    if not ruled:
        runs = [(i, j) for i, j in runs if j - i >= 0.3 * mh]
        if not runs:
            return None
        i, j = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - s)); return (i + j) / 2, (i + j) / 2
    left = [r for r in runs if r[0] < s and r[1] - r[0] >= 2]; right = [r for r in runs if r[1] > s and r[1] - r[0] >= 2]
    if not left and not right:
        return None
    return (min(s, (left[-1][0] + left[-1][1]) / 2) if left else s), (max(s, (right[0][0] + right[0][1]) / 2) if right else s)


def _dash(st, w, h, mh):
    """The stroke of a cell whose only text is a dash, or None: a short flat stroke in the middle of the cell's height,
    with nothing beside it there; specks near the cell's edges (what is left of its rules) do not count."""
    b = [(x, y, x + a, y + c) for x, y, a, c, s in st if s >= max(6, 0.012 * mh * mh)]
    mid = [k for k in b if 0.25 * h < (k[1] + k[3]) / 2 < 0.75 * h and 0.1 * mh < (k[0] + k[2]) / 2 < w - 0.1 * mh]
    if len(mid) != 1:
        return None
    a, c = mid[0][2] - mid[0][0], mid[0][3] - mid[0][1]
    small = all(min(k[2] - k[0], k[3] - k[1]) <= 0.25 * mh and min(k[0], k[1], w - k[2], h - k[3]) < 0.25 * mh for k in b if k is not mid[0])
    return mid[0] if small and 0.15 * mh <= a <= 1.2 * mh and c <= 0.3 * mh and a >= 1.5 * c else None


def _missed(ink, cell, mh):
    """Line quads for the ink of a cell in which the line finder found nothing."""
    quad = cell.quad
    w, h = int(np.linalg.norm(quad[1] - quad[0])), int(np.linalg.norm(quad[3] - quad[0]))
    if w < 0.6 * mh or h < 0.6 * mh:
        return []
    m = cv2.getPerspectiveTransform(np.float32(quad), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    e = max(2, int(0.15 * mh)); p = cv2.warpPerspective(ink, m, (w, h), flags=cv2.INTER_NEAREST)
    n, _, st, _ = cv2.connectedComponentsWithStats(p)
    b = [(x, y, x + a, y + c) for x, y, a, c, s in st[1:] if s >= max(6, 0.012 * mh * mh)
         and x + a / 2 > e and x + a / 2 < w - e and y + c / 2 > e and y + c / 2 < h - e and a < 0.9 * w and c < 1.5 * mh and c >= 0.1 * mh]
    b.sort(key=lambda b: b[1] + b[3]); rows = []
    for k in b:
        if rows and k[1] < rows[-1][3] + 0.15 * mh:
            r = rows[-1]; rows[-1] = (min(r[0], k[0]), min(r[1], k[1]), max(r[2], k[2]), max(r[3], k[3]))
        else:
            rows.append(k)
    out = []
    dash = _dash(st[1:], w, h, mh) if DASHES else None
    if dash:
        x0, y0, x1, y1 = dash; yc = (y0 + y1) / 2                # as tall as a line, or the reader sees a bar and no dash
        cell.dash = True; return [_warp(np.linalg.inv(m), np.float32([[x0 - 0.4 * mh, yc - mh / 2], [x1 + 0.4 * mh, yc - mh / 2],
                                                    [x1 + 0.4 * mh, yc + mh / 2], [x0 - 0.4 * mh, yc + mh / 2]]))]
    for x0, y0, x1, y1 in rows:
        if y1 - y0 < 0.3 * mh or y1 - y0 > 2 * mh:              # a dash or a speck; a picture
            continue
        v = 0.15 * (y1 - y0) + 0.05 * mh
        x0, y0, x1, y1 = max(0, x0 - 0.2 * mh), max(0, y0 - v), min(w, x1 + 0.2 * mh), min(h, y1 + v)
        out.append(_warp(np.linalg.inv(m), np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])))
    return out


def drop_forms(tables: list[Table], lines: list, owner: list) -> tuple[list[Table], list]:
    """The tables without the unruled ones that turn out, once read, to be a form: labels with a colon in two fifths
    of the rows. find_tables does the same when it is given lines already read."""
    bad = set()
    for ti, t in enumerate(tables):
        rows = {t.cells[o[1]].row for l, o in zip(lines, owner) if o and o[0] == ti and LABEL.search(l.text)}
        if not t.ruled and len(rows) >= 0.4 * t.n_rows:
            bad.add(ti)
    if not bad:
        return tables, owner
    new = {ti: k for k, ti in enumerate(i for i in range(len(tables)) if i not in bad)}
    return [t for i, t in enumerate(tables) if i not in bad], [(new[o[0]], o[1]) if o and o[0] in new else None for o in owner]


def in_table_order(lines: list, owner: list, tables: list[Table]) -> tuple[list, list]:
    """Lines in reading order with each table's lines together, row by row from the right, where its first line stood."""
    out, own, done = [], [], set()
    for l, o in zip(lines, owner):
        if o is None:
            out.append(l); own.append(None)
        elif o[0] not in done:
            done.add(o[0])
            mine = [(k[1], (m.box[1] + m.box[3]) / 2, -m.box[2], i) for i, (m, k) in enumerate(zip(lines, owner)) if k is not None and k[0] == o[0]]
            for _, _, _, i in sorted(mine):
                out.append(lines[i]); own.append(owner[i])
    return out, own

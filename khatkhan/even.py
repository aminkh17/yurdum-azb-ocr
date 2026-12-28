"""The typed page as a new sheet: line ends on straight edges, even margins, one sheet size for a book.

    line_ends(page)         the full lines of a column begin and end on the same two edges
    margins(pages)          the text column in the middle of its sheet, nothing glued to an edge

The margins of a photo or a scan come from the camera or the scanner's glass and not from the book: on one photographed page the
text stood 18 points from the left edge and 68 from the right one, and its full lines ended up to 8 points apart.

A column is known by its full lines: three rows or more, near each other, that share both ends. Where no column is known (a
title page, a lone line, a poem) nothing is moved within the sheet, for what stands off the middle may stand there on purpose.
Everything on the page moves as a whole; only the last few points at a line's end are the line's own.

The last step of the layout, after the letter sizes are settled (khatkhan.document.harmonise), and only for a typed page: text
hidden on its scan lies where the scan's words are. browser/even.js does the same.
"""
from __future__ import annotations

FULL = 0.6          # line heights: two rows whose ends differ by no more at either side are full lines of one column
LONG = 5.0          # line heights: a shorter row is no full line of anything
NEAR = 14.0         # line heights between two rows that still say something about each other
ROWS = 3            # full lines that make a column
DRIFT = 1.6         # line heights an edge may wander down the column; more is a shape set on purpose (a title narrowing to a point)
SNAP = 0.45         # line heights: another row's end this near the edge stands on it. A paragraph's indent is 0.7 at least
RULE = 1.5          # the same for a printed rule, whose ends are found less surely on a photo
LEAST = 0.06        # of the least sheet's width: the least margin, but never under 20 points nor over 42
ALIKE = 0.08        # pages of one book whose width and height differ by less get one sheet
JUMP = 0.05         # of the sheet's height: how far a page is moved up or down to bring its running head to the others' height


def _median(v):
    s = sorted(v); n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _overlap(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _text(page) -> list:
    """(row, block) of all running text; a table's cells have edges of their own."""
    return [(r, b) for b in page.blocks if not b.table for r in b.rows if r.pieces]


def _high(rows) -> float:
    return max(1.0, _median([r.box[3] - r.box[1] for r, _ in rows]))


def _along(edge: list, y: float) -> float:
    """The x of an edge, [(y, x)], at the height y."""
    if y <= edge[0][0]:
        return edge[0][1]
    for (a, u), (b, v) in zip(edge, edge[1:]):
        if y <= b:
            return u + (y - a) / max(1e-6, b - a) * (v - u)
    return edge[-1][1]


class Column:
    """Full lines (their boxes) and where the edges run: at(y) -> (left, right) as printed, x0 and x1 as they should be."""

    def __init__(self, left: list, right: list | None = None):
        """left, right: the boxes whose left and whose right ends stand on its edges; the full lines are both."""
        both = [sorted(v, key=lambda b: b[1] + b[3]) for v in (left, right or left)]
        self.n = min(len(v) for v in both)
        self.top, self.foot = min(v[0][1] for v in both), max(v[-1][3] for v in both)
        # the middle one of five neighbours: one line's own end does not bend the edge
        self.l, self.r = ([((v[i][1] + v[i][3]) / 2, _median([b[k] for b in v[max(0, i - 2):i + 3]])) for i in range(len(v))] for v, k in zip(both, (0, 2)))
        self.x0, self.x1 = (_median([b[k] for b in v]) for v, k in zip(both, (0, 2)))

    def at(self, y: float):
        return _along(self.l, y), _along(self.r, y)

    def bend(self) -> float:
        return max(max(x for _, x in v) - min(x for _, x in v) for v in (self.l, self.r))

    def move(self, x: float, y: float) -> float:
        """How far a point of this column stands from where it belongs."""
        a, b = self.at(y)
        t = min(1.0, max(0.0, (x - a) / max(1.0, b - a)))
        return (self.x0 - a) * (1 - t) + (self.x1 - b) * t


def columns(rows: list, mh: float) -> tuple:
    """([Column], for each row the index of the column it is a full line of, or None)."""
    B = [r.box for r, _ in rows]
    n = len(B)
    up = list(range(n))

    def root(i):
        while up[i] != i:
            up[i] = up[up[i]]; i = up[i]
        return i

    def wider(b, p, q):         # a longer line between the two: these only happen to be alike (short lines of a talk)
        return p[1] + p[3] < b[1] + b[3] < q[1] + q[3] and _overlap(b[0], b[2], p[0], p[2]) > 0.7 * (p[2] - p[0]) \
            and (min(p[0], q[0]) - b[0] > DRIFT * mh or b[2] - max(p[2], q[2]) > DRIFT * mh)
    long = sorted((i for i in range(n) if B[i][2] - B[i][0] >= LONG * mh), key=lambda i: B[i][1] + B[i][3])
    for a, i in enumerate(long):
        for c, j in enumerate(long[a + 1:], a + 1):
            if B[j][1] - B[i][3] > NEAR * mh:
                break
            if abs(B[i][0] - B[j][0]) <= FULL * mh and abs(B[i][2] - B[j][2]) <= FULL * mh \
                    and _overlap(B[i][1], B[i][3], B[j][1], B[j][3]) < 0.5 * mh and root(i) != root(j) and not any(wider(B[k], B[i], B[j]) for k in long[a + 1:c]):
                up[root(j)] = root(i)
    sets = {}
    for i in long:
        sets.setdefault(root(i), []).append(i)
    found = [s for s in sets.values() if len(s) >= ROWS]
    # the same column again under a picture or a heading
    done = []
    for s in found:
        c = Column([B[i] for i in s])
        for d in done:
            if abs(d[1].x0 - c.x0) <= FULL * mh and abs(d[1].x1 - c.x1) <= FULL * mh:
                d[0] += s; d[1] = Column([B[i] for i in d[0]]); break
        else:
            done.append([list(s), c])
    done = [(s, c) for s, c in done if c.bend() <= DRIFT * mh]
    if not done:
        done = _by_edges(B, long, mh)
    of = [None] * n
    for k, (s, _) in enumerate(done):
        for i in s:
            of[i] = k
    return [c for _, c in done], of


def _by_edges(B: list, long: list, mh: float) -> list:
    """The column of a page of talk, where hardly a line is full: the longest line, and three or more others at either of
    its ends (first lines of paragraphs share the left edge, last ones the right). Nothing may stand out of it but by a little."""
    if not long:
        return []
    s = max(long, key=lambda i: B[i][2] - B[i][0])
    ends = []
    for k in (0, 2):
        own = [s]
        for way in ([i for i in reversed(long) if B[i][1] < B[s][1]], [i for i in long if B[i][1] > B[s][1]]):
            x = B[s][k]
            for i in way:                       # from line to line, for the edge of a photographed page may lean
                if (x - B[i][k] if k == 0 else B[i][k] - x) > DRIFT * mh:
                    return []
                if abs(B[i][k] - x) <= FULL * mh:
                    own.append(i); x = (x + B[i][k]) / 2
        if len(own) <= ROWS:
            return []
        ends.append(own)
    c = Column([B[i] for i in ends[0]], [B[i] for i in ends[1]])
    return [([i for i in ends[0] if i in ends[1]], c)] if c.bend() <= DRIFT * mh else []


def _home(cols: list, box, mh: float):
    """The column a row, a rule or a small picture belongs to: the nearest one up or down that holds most of its width."""
    best, near = None, None
    for c in cols:
        if _overlap(box[0], box[2], c.x0 - mh, c.x1 + mh) < 0.7 * (box[2] - box[0]):
            continue
        d = (max(0.0, c.top - box[3], box[1] - c.foot), c.x1 - c.x0)
        if best is None or d < near:
            best, near = c, d
    return best


def _numbers(rows, measure):
    """Room for a number set apart (a page number): with too few digits to tell its size it is set in the page's, wider than its
    ink, and grew out of its right end, over the edge of the text. It grows both ways instead."""
    for r, b in rows:
        for p in r.pieces:
            if any(c.isalpha() for c in p.text) or len(r.pieces) == 1 and b.kind not in ("head", "foot"):
                continue
            more = measure(p.text, b.bold) * b.size - (p.box[2] - p.box[0])
            beside = [q for q in r.pieces if q is not p]
            if more > 0 and not any(_overlap(p.box[0] - more, p.box[2] + more, q.box[0], q.box[2]) > 0 for q in beside):
                p.box[0], p.box[2] = p.box[0] - more / 2, p.box[2] + more / 2


def line_ends(page, measure=None) -> int:
    """Puts the ends of the full lines of each column on its two edges, exactly, and takes along what stands in the column: the
    first and last lines of paragraphs, centred lines, small pictures and rules keep their place in it. A row that ends
    clearly short of the edge is not stretched. A rule as wide as the column ends on its edges. Returns how many columns."""
    rows = _text(page)
    if not rows:
        return 0
    mh = _high(rows)
    cols, of = columns(rows, mh)
    if not cols:
        return 0
    if measure:
        _numbers(rows, measure)
    if page.flat:               # a running head and the number at its other end stand on one line, as far as the bend left them off it
        for r, _ in rows:
            y = max(r.pieces, key=lambda p: p.box[2] - p.box[0]).base
            for p in r.pieces:
                d = y - p.base
                if d and abs(d) < mh:
                    p.base, p.box[1], p.box[3] = y, round(p.box[1] + d, 2), round(p.box[3] + d, 2)
            r.box = [r.box[0], min(p.box[1] for p in r.pieces), r.box[2], max(p.box[3] for p in r.pieces)]
    r2 = lambda v: round(v, 2)  # noqa: E731
    for (r, _), k in zip(rows, of):
        c = cols[k] if k is not None else _home(cols, r.box, mh)
        if c is None:
            continue
        y = (r.box[1] + r.box[3]) / 2
        for p in r.pieces:
            p.box[0], p.box[2] = p.box[0] + c.move(p.box[0], y), p.box[2] + c.move(p.box[2], y)
        left, right = min(r.pieces, key=lambda p: p.box[0]), max(r.pieces, key=lambda p: p.box[2])
        dl, dr = c.x0 - left.box[0], c.x1 - right.box[2]
        on = k is not None
        # over the first full line or under the last one nothing hangs out of the column on purpose by less than a line's height
        end = not on and (y < c.top or y > c.foot)
        if end and -mh <= dr < 0 and dl < 0:
            for p in r.pieces if len(r.pieces) == 1 else [right]:
                p.box[0] += dr; p.box[2] += dr
            dr = 0.0
        if end and 0 < dl <= mh and dr > 0:
            for p in r.pieces if len(r.pieces) == 1 else [left]:
                p.box[0] += dl; p.box[2] += dl
            dl = 0.0
        if (on or abs(dl) <= SNAP * mh) and (on or abs(dr) <= SNAP * mh):
            left.box[0], right.box[2] = c.x0, c.x1
        elif abs(dr) <= SNAP * mh:              # a paragraph's last line: it begins on the edge and keeps its length
            for p in r.pieces:
                p.box[0] += dr; p.box[2] += dr
        elif abs(dl) <= SNAP * mh:              # its first line: it ends on the edge and keeps its indent
            left.box[0] = c.x0
        for p in r.pieces:
            p.box[0], p.box[2] = r2(p.box[0]), r2(p.box[2])
        r.box = [min(p.box[0] for p in r.pieces), r.box[1], max(p.box[2] for p in r.pieces), r.box[3]]
    for m, _ in page.marks:
        c = _home(cols, m, mh)
        if c is not None:
            d = c.move((m[0] + m[2]) / 2, (m[1] + m[3]) / 2)
            m[0], m[2] = r2(m[0] + d), r2(m[2] + d)
    _rules(page, cols, mh)
    for b in page.blocks:
        if b.rows and not b.table:
            b.box = [min(r.box[0] for r in b.rows), b.box[1], max(r.box[2] for r in b.rows), b.box[3]]
            # the column a writer measures its indents against
            c = _home(cols, b.box, mh)
            e = [(c.x0, c.x1)] if c is not None else []
            e.append((min(c.x0 for c in cols), max(c.x1 for c in cols)))
            for x0, x1 in e:
                if abs(b.column[0] - x0) <= DRIFT * mh and abs(b.column[1] - x1) <= DRIFT * mh:
                    b.column = [r2(min(x0, b.box[0])), r2(max(x1, b.box[2]))]; break
    return len(cols)


def _rules(page, cols: list, mh: float):
    level = [r for r in page.rules if r[2] - r[0] > r[3] - r[1]]
    up = [r for r in page.rules if r[2] - r[0] <= r[3] - r[1]]
    # a frame's side ends where its uprights stand
    free = [r for r in level if not any(r[0] - 4 < u[0] < r[2] + 4 and u[1] - 4 < (r[1] + r[3]) / 2 < u[3] + 4 for u in up)]
    whole = min(c.x0 for c in cols), max(c.x1 for c in cols)
    left = []
    for r in free:
        c = _home(cols, r, mh)
        y = (r[1] + r[3]) / 2
        if c is not None:
            r[0], r[2] = r[0] + c.move(r[0], y), r[2] + c.move(r[2], y)
        for x0, x1 in ([(c.x0, c.x1)] if c is not None else []) + [whole]:
            if abs(r[0] - x0) <= RULE * mh and abs(r[2] - x1) <= RULE * mh:
                r[0], r[2] = x0, x1; break
        else:
            # a footnote's short rule begins on the edge, and keeps its length
            d = 0.0 if c is None else c.x1 - r[2] if abs(c.x1 - r[2]) <= SNAP * mh else c.x0 - r[0] if abs(c.x0 - r[0]) <= SNAP * mh else 0.0
            r[0] += d; r[2] += d
            left.append(r)
    # two rules over one another that were printed as one ornament stay as they were to each other: the same ends
    for i, r in enumerate(left):
        for q in left[:i]:
            if abs(r[1] - q[1]) < 3 * mh and abs(r[0] - q[0]) <= mh and abs(r[2] - q[2]) <= mh:
                r[0], r[2] = q[0], q[2]; break
    for r in free:
        r[0], r[2] = round(r[0], 2), round(r[2], 2)


# ----------------------------------------------------------------------------------------------------------------
# Margins

def _least(text) -> float:
    """By the width of the text and not of the sheet, which may still grow for it."""
    return min(42.0, max(20.0, LEAST / (1 - 2 * LEAST) * (text[2] - text[0])))


def _shift(page, dx: float, dy: float):
    """Everything on the page, moved as a whole. page.moved says by how much: the way back to the scan."""
    seen = set()

    def box(b):                 # a box can be in two places of the page (a row of one piece)
        if id(b) not in seen:
            seen.add(id(b))
            b[0], b[2] = round(b[0] + dx, 2), round(b[2] + dx, 2)
            b[1], b[3] = round(b[1] + dy, 2), round(b[3] + dy, 2)

    def row(r):
        box(r.box)
        for p in r.pieces:
            box(p.box); p.base = round(p.base + dy, 2)
    for b in page.blocks:
        box(b.box)
        b.column = [round(v + dx, 2) for v in b.column]
        for r in b.rows:
            row(r)
        for c in b.table["cells"] if b.table else []:
            box(c[4])
            for r in c[5]:
                row(r)
    for m, _ in page.marks:
        box(m)
    for r in page.rules:
        box(r)
    for v in page.left:
        box(v[1])
    was = page.moved or [0.0, 0.0]
    page.moved = [round(was[0] + dx, 2), round(was[1] + dy, 2)]


def back(page):
    """The page where its scan had it, but for its line ends: for whoever holds it against the print's own places."""
    if page.moved:
        dx, dy = page.moved
        _shift(page, -dx, -dy)
        page.moved = []


def _place(page, wide: float | None):
    """What margins() needs of a page: dict(col: the text column's x0, x1 or None; text: the box round all that is typed; ...).
    wide: the width of the book's column, by which one full line alone is known for one."""
    rows = _text(page)
    typed = [r.box for r, _ in rows] + [b.box for b in page.blocks if b.table]
    # a picture printed to the edge of the paper stays there, and the page with it
    W, H = page.width, page.height
    fixed = any(b.kind == "image" and (b.box[0] < 0.015 * W or b.box[2] > 0.985 * W)
                and (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) > 0.1 * W * H for b in page.blocks)
    out = dict(col=None, text=None, width=None, fixed=fixed)
    if not typed:
        return out
    out["text"] = [min(b[0] for b in typed), min(b[1] for b in typed), max(b[2] for b in typed), max(b[3] for b in typed)]
    mh = _high(rows) if rows else 12.0
    cols = columns(rows, mh)[0]
    big = max((c.n for c in cols), default=0)
    # a note of a few lines in the margin is no column of the page, but a page's end beside a full one is
    broad = max((c.x1 - c.x0 for c in cols), default=0)
    use = [(c.x0, c.x1) for c in cols if c.n >= 0.25 * big or c.x1 - c.x0 >= 0.6 * broad]
    # nor does a table hang in the air: ruled, and wider than half of the text, it is as good as a column
    x0, _, x1, _ = out["text"]
    use += [(b.box[0], b.box[2]) for b in page.blocks if b.table and b.table["ruled"] and b.box[2] - b.box[0] > 0.6 * (x1 - x0)]
    if not use and wide:
        use = [(r.box[0], r.box[2]) for r, _ in rows if abs(r.box[2] - r.box[0] - wide) <= FULL * mh][:1]
    if use:
        a, b = min(u[0] for u in use), max(u[1] for u in use)
        # a list set in from its chapters' names: two rows or more that stand out a little are the column's edge
        for k, sign in ((0, -1), (2, 1)):
            e = a if k == 0 else b
            v = [r.box[k] for r, q in rows if q.kind not in ("head", "foot") and FULL * mh < sign * (r.box[k] - e) <= 3 * mh
                 and _overlap(r.box[0], r.box[2], a, b) > 0.7 * (r.box[2] - r.box[0])]
            if len(v) >= 2:
                a, b = (_median(v), b) if k == 0 else (a, _median(v))
        if W > 1.15 * H and (b < W / 2 or a > W / 2):       # two facing pages, and nothing known of the other one: they stay where they are
            return out
        out["col"] = [a, b]
        out["width"] = out["col"][1] - out["col"][0]
    return out


def _fit(size: float, a: float, b: float, want: float, before: float, after: float) -> tuple:
    """(sheet size, how far to move what stands at a..b): as near to `want` as leaves `before` and `after` free; the sheet
    grows when there is no room."""
    if before + (b - a) + after > size:
        return before + (b - a) + after, before - a
    return size, min(max(want, before), size - after - (b - a)) - a


def margins(pages: list):
    """Centres each page's text column on its sheet, with a least margin on every side, and gives the pages of one book one
    sheet. A page without a known column keeps its place on the sheet; a sheet too small for it grows on both sides alike."""
    know = [_place(p, None) for p in pages]
    ws = [k["width"] for k in know if k["width"]]
    if len(ws) >= 3:
        wide = _median(ws)
        know = [k if k["col"] else _place(p, wide) for p, k in zip(pages, know)]
    todo = []
    for p, k in zip(pages, know):
        W, H = p.width, p.height
        dx = dy = 0.0
        if k["text"] and not k["fixed"]:
            x0, y0, x1, y1 = k["text"]
            m = _least(k["text"])
            for r in p.rules:           # a rule over the running head is the top of the print
                if r[2] - r[0] > r[3] - r[1] and _overlap(r[0], r[2], x0, x1) > 0:
                    y0, y1 = min(y0, r[1]), max(y1, r[3])
            pics = [b.box for b in p.blocks if b.kind == "image"] + [q for q, _ in p.marks]
            if k["col"]:
                a, b = k["col"]
                # what is typed beside the column (a note) needs half a margin, a stamp or a drawing only the sheet: dirt at the
                # scan's edge, kept as a picture, must not hold the text where it is, so it may come nearer to it
                note = a - x0 > 1.0, x1 - b > 1.0
                before = max([m, a - x0 + m / 2] + [q[2] - q[0] if q[2] <= a and not note[0] else a - q[0] for q in pics])
                after = max([m, x1 - b + m / 2] + [q[2] - q[0] if q[0] >= b and not note[1] else q[2] - b for q in pics])
                # what stands beside the column pushes it off the middle: a somewhat wider sheet brings it back
                if W < b - a + 2 * max(before, after) <= (1 + ALIKE) * W:
                    W = b - a + 2 * max(before, after)
                W, dx = _fit(W, a, b, (W - b + a) / 2, before, after)
            else:
                grow = max(0.0, m - x0, m - (W - x1))
                W, dx = W + 2 * grow, grow
            y0, y1 = min([y0] + [q[1] + m for q in pics]), max([y1] + [q[3] - m for q in pics])
            H, dy = _fit(H, y0, y1, y0, m, m)
        todo.append([W, H, dx, dy])
    _one_sheet(pages, know, todo)
    for p, (W, H, dx, dy) in zip(pages, todo):
        if abs(dx) > 0.005 or abs(dy) > 0.005:
            _shift(p, dx, dy)
        p.width, p.height = round(W, 2), round(H, 2)
        if dx:
            for q in [b.box for b in p.blocks if b.kind == "image"] + [q for q, _ in p.marks]:
                d = max(0.0, -q[0]) or min(0.0, p.width - q[2])
                q[0], q[2] = round(q[0] + d, 2), round(q[2] + d, 2)


def _one_sheet(pages, know, todo):
    """One sheet for the pages that are alike, and their running heads at one height: a book's pages lie on the glass a little
    differently each, and the text jumped as they were turned."""
    if len(pages) < 2:
        return
    w, h = _median([p.width for p in pages]), _median([p.height for p in pages])
    like = [i for i, p in enumerate(pages) if abs(p.width - w) <= ALIKE * w and abs(p.height - h) <= ALIKE * h
            and todo[i][0] <= (1 + 2 * ALIKE) * w and todo[i][1] <= (1 + 2 * ALIKE) * h and not know[i]["fixed"]]
    if len(like) < 2:
        return
    head = {}
    for i in like:
        for kind in ("head", "foot"):
            v = [r.pieces[0].base for b in pages[i].blocks if b.kind == kind for r in b.rows if r.pieces]
            if v and know[i]["text"] and not know[i]["fixed"]:
                head.setdefault(kind, {})[i] = v[0] + todo[i][3]
    W, H = max(todo[i][0] for i in like), max(todo[i][1] for i in like)
    done = set()
    for kind in ("head", "foot"):
        at = head.get(kind, {})
        if len(at) < 3:
            continue
        to = _median(list(at.values()))
        for i, y in at.items():
            if i in done or abs(to - y) > JUMP * h:
                continue
            m = _least(know[i]["text"])
            y0, y1 = know[i]["text"][1] + todo[i][3], know[i]["text"][3] + todo[i][3]
            todo[i][3] += min(max(to - y, m - y0), max(0.0, H - m - y1)); done.add(i)
    for i in like:
        todo[i][2] += (W - todo[i][0]) / 2
        todo[i][0], todo[i][1] = W, H

"""The photographed page put flat: one smooth map between a photo of a page and the sheet as it was printed.

    fl, keep = find(img, quads, core, scale)   # Flat or None; keep: the quads that are not a cut strip of the facing page
    X, Y = fl.to_flat(points)                  # photo -> sheet
    p = fl.to_photo(points)                    # sheet -> photo, the way back
    sheet = fl.warp(img)                       # the picture of the sheet

A line of print is straight and level on paper, the lines are parallel, and the text's margins stand upright. In a photo the
lines slope, fan out and bend towards the fold, and the margins run together. The map undoes exactly that, from what the
line finder has found already; there is no model and nothing is trained:

  - the lines: the middle of each long line, point by point (middles()), is a curve y(x). All of them are one family,
    y = v + P0(x) + P1(x) (v - v0): v is the line's height at the middle of the page, P0 the bend all lines share, P1 how
    they fan out down the page. That is what a page bent like a cylinder round an upright axis looks like to a camera;
  - the margins: the straight line most right (and most left) ends lie on. How fast they run together says how much the page
    is tipped away from the camera, and with it how much its far end is pressed together;
  - P1 again: where the lines stand closer the paper is further away. Its distance along x gives the length of the
    paper there, which is longer than its picture where it drops into the fold.

The camera's focal length is not known; FOCAL is that of an ordinary phone. It only sets the page's height against its width
by a few per cent.

A page whose lines are already straight, level and flush is left alone (LIMIT_*): find() gives None and nothing changes.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

FOCAL = 0.85            # of the photo's long side: a phone's main camera is 0.72-0.8, and most photos are cropped a little
LONG = 5.0              # line heights: a shorter line says nothing about a slope
LINES = 6               # long lines needed at least
DEGREE = 5              # of P0 and P1 in x
STIFF = (0, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2)       # how much each power is held back, by its degree
FIT = 0.22              # the lines must lie on the family within this many line heights, in the middle
LIMIT_BEND = 0.45       # line heights: how far some line's middle is from straight and level (after a plain turn) ...
LIMIT_SIDE = 1.7        # ... or the margins from upright, over the text's height; under both the page is flat already
LIMIT_PHOTO = 0.4       # these shares of the limits do when the paper's edge is seen on three sides: a photo, taken with care
SIDE_TOL = 0.4          # line heights: an end this near the margin stands on it
SIDE_MANY = 0.5         # of the outermost ends lie on a margin: ragged ends (a form, a verse) fall on some slanted line too
CHANCE = 0.01
N = 65                  # steps of the two tables
STRIP = 0.45            # of the text's width: what shows of the facing page is narrower, or it is a page of its own
FREE = 3.0              # line heights of bare paper between two pages whose fold does not show
SLOPE = 0.03            # the strip's lines lean by this much on the sheet: the other page bends its own way (the page's own lines
                        # lean by 0.003, nine in ten by less than 0.02; on 28 generated strips 0.02-0.22, on real ones more)
SCRAP = 0.25            # of the text's width: on a page surely photographed, lines the picture's border cuts are a strip if so narrow
MARGIN = 0.12           # of the text's width: the margin where the paper's edge is not seen
EDGE_DARK, EDGE_LIGHT, EDGE_STEP = 0.74, 1.3, 0.12     # beyond its edge the paper is this much darker or lighter than beside the text,
EDGE_SHARE = 0.6        # ... or steps by EDGE_STEP of its brightness from one place to the next, along this share of the side


def middles(core: np.ndarray, scale, quads: list) -> list:
    """For each line box (tl, tr, br, bl in the photo) the middle of its text, from the detector's text map as
    reader.curve_of takes it: (points n x 2 in the photo, room above the middle, room below it), or None for a line
    too short or without a region of its own. The room is the line's box less its bend, as reader.crop_curved cuts it."""
    out = []
    for q in quads:
        q = np.asarray(q, np.float32)
        w = max(int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3])) / scale[0]), 1)
        h = max(int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])) / scale[1]), 1)
        out.append(None)
        if w < 3 * h or h < 3:
            continue
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        m = cv2.getPerspectiveTransform((q / np.float32(scale)).astype(np.float32), dst)
        seen = cv2.warpPerspective(core, m, (w, h), flags=cv2.INTER_NEAREST)
        n, lab, st, _ = cv2.connectedComponentsWithStats((seen > 0).astype(np.uint8), connectivity=8)
        if n < 2:
            continue
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[k, cv2.CC_STAT_WIDTH] < 0.6 * w:
            continue
        on = lab == k
        cols = np.flatnonzero(on.any(0))
        top = on[:, cols].argmax(0); bot = h - 1 - on[::-1, cols].argmax(0)
        t = float(np.median(bot - top + 1))
        mid = (top + bot + 1) / 2.0
        b = max(3, int(round(1.5 * t)))
        x, y = [], []
        for i in range(int(math.ceil(w / b))):
            s = (cols >= i * b) & (cols < (i + 1) * b)
            if s.sum() >= max(2, b // 2):
                x.append(float(cols[s].mean()) + 0.5); y.append(float(np.median(mid[s])))
        if len(x) < 4:
            continue
        p = cv2.perspectiveTransform(np.float64([list(zip(x, y))]), np.linalg.inv(m))[0] * np.float64(scale)
        out[-1] = (p, float(min(y)) * scale[1], float(h - max(y)) * scale[1])
    return out


def _powers(z: np.ndarray, n: int):
    """z ** 1..n and their derivatives; past the text (|z| > 1) they go on straight."""
    c = np.clip(z, -1, 1)
    P = np.stack([c ** k for k in range(1, n + 1)], -1)
    D = np.stack([k * c ** (k - 1) for k in range(1, n + 1)], -1)
    return P + D * (z - c)[..., None], D


def _side(x: np.ndarray, v: np.ndarray, mh: float, sign: int):
    """(a, b, sure): the margin x = a + b v that most line ends lie on, the outer one of two as good (sign 1: the right
    margin), or None. sure: no chance of ragged ends; only then does a leaning margin make a page a photo."""
    n, span = len(x), float(np.ptp(v))
    if n < 4 or span < 6 * mh:
        return None
    i, j = np.triu_indices(n, 1)
    far = np.abs(v[i] - v[j]) >= 0.25 * span
    i, j = i[far], j[far]
    if not len(i):
        return None
    b = (x[i] - x[j]) / (v[i] - v[j])
    ok = np.abs(b) <= 0.5
    i, b = i[ok], b[ok]
    if not len(i):
        return None
    a = x[i] - b * v[i]
    off = np.abs(x[None, :] - a[:, None] - b[:, None] * v[None, :])
    mid = float(np.median(v))
    # how many ends lie on it, each counted less the further it is off; the outer line wins between two as good
    worth = np.clip(1 - (off / (SIDE_TOL * mh)) ** 2, 0, 1).sum(1) + 0.02 * n * sign * (a + b * mid - float(np.median(x))) / mh / 5
    k = int(np.argmax(worth))
    a, b, on = a[k], b[k], off[k] <= SIDE_TOL * mh
    for _ in range(3):
        if on.sum() < max(4, SIDE_MANY * n) or np.ptp(v[on]) < 0.4 * span:
            return None
        b, a = np.polyfit(v[on], x[on], 1)
        on = np.abs(x - a - b * v) <= SIDE_TOL * mh
    # ragged ends fall on some slanted line by chance, a short verse easily half of them: how likely is that, for ends
    # strewn as widely as these, over every line through two of them?
    k = int(on.sum())
    p = 2 * SIDE_TOL * mh / max(1e-6, float(np.subtract(*np.percentile(x, [90, 10]))))
    sure = k >= 0.8 * n or p < 1 and n * (n - 1) / 2 * sum(
        math.comb(n - 2, j) * p ** j * (1 - p) ** (n - 2 - j) for j in range(k - 2, n - 1)) <= CHANCE
    return float(a), float(b), sure


class Flat:
    """The map. Every number of it is in to_dict(), so a saved page keeps its way back to the photo."""
    KEYS = ("turn", "size", "cx", "hx", "v0", "hv", "p0", "p1", "left", "right", "u", "xs", "v", "ys", "box")

    def __init__(self, **k):
        self.__dict__.update(k)

    def to_dict(self) -> dict:
        r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
        return {k: r(getattr(self, k)) if isinstance(getattr(self, k), (list, tuple, np.ndarray)) else round(float(getattr(self, k)), 6) for k in self.KEYS}

    @staticmethod
    def from_dict(d: dict):
        return Flat(**d)

    # the photo turned level about its middle: only a turn, so that lines run about along x
    def level(self, p, back=False):
        """Points of the photo on the photo turned level (and back): document.level(img, self.turn)."""
        a = math.radians(self.turn) * (1 if back else -1)
        c, s, m = math.cos(a), math.sin(a), np.float64(self.size) / 2
        d = np.asarray(p, np.float64) - m
        return np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]], -1) + m

    def _family(self, x):
        P, _ = _powers((x - self.cx) / self.hx, len(self.p0))
        return P @ np.asarray(self.p0), P @ np.asarray(self.p1)

    def _v(self, x, y):
        a, b = self._family(x)
        return (y - a + b * self.v0 / self.hv) / np.maximum(0.3, 1 + b / self.hv)

    def _sides(self, v):
        l, r = self.left[0] + self.left[1] * v, self.right[0] + self.right[1] * v
        return l, np.maximum(r - l, 0.3 * (self.right[0] - self.left[0] + (self.right[1] - self.left[1]) * self.v0))

    def to_flat(self, p) -> np.ndarray:
        """Points of the photo (n x 2) on the sheet, in the sheet's pixels."""
        q = self.level(p)
        v = self._v(q[..., 0], q[..., 1])
        l, w = self._sides(v)
        return np.stack([_table((q[..., 0] - l) / w, self.u, self.xs) - self.box[0], _table(v, self.v, self.ys) - self.box[1]], -1)

    def to_photo(self, p) -> np.ndarray:
        """Points of the sheet back in the photo."""
        p = np.asarray(p, np.float64)
        u, v = _table(p[..., 0] + self.box[0], self.xs, self.u), _table(p[..., 1] + self.box[1], self.ys, self.v)
        l, w = self._sides(v)
        x = l + u * w
        a, b = self._family(x)
        return self.level(np.stack([x, v + a + b * (v - self.v0) / self.hv], -1), True)

    @property
    def shape(self):
        """(height, width) of the sheet in pixels."""
        return max(1, int(round(self.box[3] - self.box[1]))), max(1, int(round(self.box[2] - self.box[0])))

    def warp(self, img: np.ndarray, fill=None, step: int = 16) -> np.ndarray:
        """The picture of the sheet. The map is worked out every `step` pixels and drawn out between: it is smooth."""
        h, w = self.shape
        gw, gh = w // step + 2, h // step + 2
        X, Y = np.meshgrid(np.arange(gw) * float(step), np.arange(gh) * float(step))
        g = self.to_photo(np.stack([X, Y], -1)).astype(np.float32)
        m = np.float32([[1 / step, 0, 0], [0, 1 / step, 0]])
        big = cv2.warpAffine(g, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if fill is None:                # what the photo does not show is paper: the last row drawn out made stripes of its print
            c = cv2.remap(img, g, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 1 if img.ndim == 2 else img.shape[2])
            fill = tuple(float(v) for v in np.median(c, 0))
        return cv2.remap(img, big, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)

    def line(self, q, mid) -> tuple:
        """The upright box on the sheet of a line with box q in the photo and `mid` from middles()."""
        q = np.asarray(q, np.float64)
        if mid is None:
            f = self.to_flat(np.concatenate([q, (q + np.roll(q, -1, 0)) / 2]))
            return (float((f[0, 0] + f[3, 0]) / 2), float(np.mean(f[[0, 1, 4], 1])),
                    float((f[1, 0] + f[2, 0]) / 2), float(np.mean(f[[2, 3, 6], 1])))
        p, up, down = mid
        t = q[1] - q[0] + q[2] - q[3]; t = t / max(1e-6, float(np.hypot(*t)))      # along the box, and down it
        n = np.array([-t[1], t[0]])
        y = float(np.median(self.to_flat(p)[:, 1]))
        a, b = (float(np.median(self.to_flat(p + n * d)[:, 1])) - y for d in (-up, down))
        # the box's ends lie off a bent line: they are taken at the height of the line's own ends
        l = p[0] - t * max(0.0, float((p[0] - (q[0] + q[3]) / 2) @ t))
        r = p[-1] + t * max(0.0, float(((q[1] + q[2]) / 2 - p[-1]) @ t))
        return float(self.to_flat(l)[0]), y + a, float(self.to_flat(r)[0]), y + b


def _table(x, a, b):
    """np.interp that goes on straight past both ends of a rising table."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    x = np.asarray(x, np.float64)
    y = np.interp(x, a, b)
    y = np.where(x < a[0], b[0] + (x - a[0]) * (b[1] - b[0]) / (a[1] - a[0]), y)
    return np.where(x > a[-1], b[-1] + (x - a[-1]) * (b[-1] - b[-2]) / (a[-1] - a[-2]), y)


def fit(size, quads: list, mids: list, mh: float) -> tuple:
    """(Flat of the lines, how far from flat they are: (bend, sides) in line heights) or (None, why)."""
    from khatkhan.reader import page_angle
    W, H = size
    turn = page_angle(quads)
    f = Flat(turn=turn, size=[W, H])
    use = [i for i, m in enumerate(mids) if m is not None and np.ptp(m[0][:, 0]) >= LONG * mh]
    if len(use) < LINES:
        return None, "few lines"
    P = [f.level(mids[i][0]) for i in use]
    x = np.concatenate([p[:, 0] for p in P]); y = np.concatenate([p[:, 1] for p in P])
    own = np.concatenate([np.full(len(p), k) for k, p in enumerate(P)])
    lo, hi = float(x.min()), float(x.max())
    f.cx, f.hx = (lo + hi) / 2, max(1.0, (hi - lo) / 2)
    m = np.array([np.median(p[:, 1]) for p in P])
    f.v0, f.hv = float((m.min() + m.max()) / 2), max(1.0, float(m.max() - m.min()) / 2)
    if f.hv < 3 * mh:
        return None, "few lines"
    pw, _ = _powers((x - f.cx) / f.hx, DEGREE)
    count = np.bincount(own).astype(float)
    mean = lambda a: np.stack([np.bincount(own, a[:, k]) / np.maximum(1e-9, np.bincount(own, wt)) for k in range(a.shape[1])], 1)  # noqa: E731
    v, wt = m.copy(), np.ones(len(x))
    stiff = np.diag(np.tile([STIFF[min(k, 5)] for k in range(DEGREE)], 2) * 1.0) * len(x)
    for it in range(8):
        eta = (v[own] - f.v0) / f.hv
        A = np.concatenate([pw, pw * eta[:, None]], 1)
        Ac = A - mean(A * wt[:, None])[own]                     # each line's own height taken out
        yc = y - mean((y * wt)[:, None])[own, 0]
        p = np.linalg.solve((Ac * wt[:, None]).T @ Ac + stiff + 1e-9 * np.eye(2 * DEGREE), (Ac * wt[:, None]).T @ yc)
        r = yc - Ac @ p
        v = mean(((y - A @ p) * wt)[:, None])[:, 0]
        s = max(0.03 * mh, float(np.median(np.abs(r))))
        wt = 1 / (1 + (r / (3 * s)) ** 2)
    f.p0, f.p1 = p[:DEGREE], p[DEGREE:]
    if float(np.median(np.abs(r))) > FIT * mh:
        return None, "the lines are no family"
    # the family must open like a page: never crossing, nowhere more than three times as wide
    zs = np.linspace(-1, 1, N)
    b = 1 + _powers(zs, DEGREE)[0] @ f.p1 / f.hv
    if b.min() < 0.45 or b.max() > 2.2:
        return None, "the lines fan out too far"
    bend = max(float(np.abs(q[:, 1] - np.mean(q[:, 1])).max()) for q in P) / mh
    # the margins, from the ends of the long lines at their own heights
    e = [(f.level((quads[i][0] + quads[i][3]) / 2), f.level((quads[i][1] + quads[i][2]) / 2)) for i in use]
    xl, xr = np.array([a[0] for a, _ in e]), np.array([a[0] for _, a in e])
    row = np.abs(v[:, None] - v[None, :]) < 0.5 * mh                # of two lines on a row only the outer one ends at the margin
    ol, orr = ~(row & (xl[None, :] < xl[:, None] - mh)).any(1), ~(row & (xr[None, :] > xr[:, None] + mh)).any(1)
    left, right = _side(xl[ol], v[ol], mh, -1), _side(xr[orr], v[orr], mh, 1)
    seen = (left is not None, right is not None)
    sure = [abs(m[1]) for m in (left, right) if m and m[2]]
    x0, x1 = float(np.percentile([a[0] for a, _ in e], 10)), float(np.percentile([a[0] for _, a in e], 90))
    if left is None:            # one margin shows the lean, the other is taken to lean with it
        b = right[1] if right else 0.0
        left = (x0 - b * f.v0, b)
    if right is None:
        b = left[1] if seen[0] else 0.0
        right = (x1 - b * f.v0, b)
    f.left, f.right = left[:2], right[:2]
    side = max(sure, default=0.0) * 2 * f.hv / mh
    if not all(seen) and bend < LIMIT_PHOTO * LIMIT_BEND:      # one margin alone, over level lines: scraps of the next page in a
        side = 0.0                                              # flat scan made one (1 of 368 flat pages)
    _tables(f)
    f.seen = seen
    f.off = float(np.median(np.abs(r))) / mh
    return f, (bend, side)


def _tables(f: Flat):
    """The two one-way tables of the map: across the page u (0 at the left margin, 1 at the right one) to pixels of the
    sheet, and down it v to pixels. One pixel of the sheet is one of the photo in the middle of the text."""
    W, H = f.size
    F = FOCAL * max(W, H)
    # down: the margins run together as the paper goes away, w ~ 1 / distance, and a step down the page is pressed
    # together by w twice, once more by the slant the camera sees it at
    w = lambda v: (f.right[0] - f.left[0]) + (f.right[1] - f.left[1]) * v  # noqa: E731
    w0 = w(f.v0)
    g = -(f.right[1] - f.left[1]) / w0
    y0 = f.v0 - H / 2
    t = math.atan2(g * F, 1 + g * y0) if g else 0.0
    slant = min(1.0, max(0.6, math.cos(t) - y0 / F * math.sin(t)))
    f.v = np.linspace(f.v0 - 1.6 * f.hv, f.v0 + 1.6 * f.hv, N)
    k = np.clip(w(f.v) / w0, 0.5, 2.0) ** -2 / slant
    f.ys = np.concatenate([[0], np.cumsum((k[1:] + k[:-1]) / 2 * np.diff(f.v))])
    f.ys -= np.interp(f.v0, f.v, f.ys)
    # across: where the lines stand closer (b < 1) the paper is further away, Z = F / b. The paper's own length is
    # the way through both x and Z
    f.u = np.linspace(-0.3, 1.3, N)
    l = f.left[0] + f.left[1] * f.v0
    x = l + f.u * w0
    b = np.clip(1 + f._family(x)[1] / f.hv, 0.45, 2.2)
    X, Z = (x - W / 2) / b, F / b
    f.xs = np.concatenate([[0], np.cumsum(np.maximum(1e-3, np.hypot(np.diff(X), np.diff(Z))))])
    f.xs -= np.interp(0.0, f.u, f.xs)
    f.box = [0.0, 0.0, 1.0, 1.0]


def _look(img: np.ndarray, f: Flat, x, y) -> np.ndarray:
    """The grey of the photo at places x (columns), y (rows) of the sheet; -1 where the photo ends."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    p = f.to_photo(np.stack(np.meshgrid(x, y), -1)).astype(np.float32)
    return cv2.remap(g, p, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) \
        - 1e6 * ((p[..., 0] < 0) | (p[..., 1] < 0) | (p[..., 0] > g.shape[1] - 1) | (p[..., 1] > g.shape[0] - 1))


def _edge(g: np.ndarray, start: int) -> int | None:
    """g: rows across a side, columns outwards from the text, whose first `start` columns are bare paper. The first column
    past the paper, or None: there the paper is much darker or lighter than beside the text (the fold's shadow, a dark
    or a white table), or steps (a table as light as the paper, along the edge's own thin shadow)."""
    out = g < -1e5
    level = np.median(np.where(out, np.nan, g)[:, :start], 1) if not out[:, :start].any() else \
        np.array([np.median(r[:start][~o[:start]]) if (~o[:start]).any() else np.nan for r, o in zip(g, out)])
    ok = np.isfinite(level) & (level > 20)
    if ok.sum() < 8:
        return None
    g, out, level = g[ok] / level[ok, None], out[ok], level[ok]
    step = np.zeros(g.shape, bool)
    ends = cv2.dilate(out.astype(np.uint8), np.ones((1, 7), np.uint8)) > 0          # the photo's border is no paper's edge
    step[:, 2:-2] = np.abs(g[:, 3:-1] + g[:, 4:] - g[:, :-4] - g[:, 1:-3]) / 2 >= EDGE_STEP
    past = ((g < EDGE_DARK) | (g > EDGE_LIGHT) | step & ~ends) & ~out
    # an edge a little aslant on the sheet: a side may cross three columns
    wide = past.copy()
    wide[:, 1:] |= past[:, :-1]; wide[:, :-1] |= past[:, 1:]
    seen = (~out).sum(0)
    share = (wide & ~out).sum(0) / np.maximum(1, seen)
    k = np.flatnonzero((share >= EDGE_SHARE) & (seen >= 0.4 * len(g)))
    k = k[k >= start]
    return int(k[0]) if len(k) else None


def paper(img: np.ndarray, f: Flat, text: tuple, mh: float, folds=(None, None)) -> tuple:
    """[x0, y0, x1, y1] on the sheet of the paper round `text`: each side at the paper's edge where it is seen, else an
    ordinary margin away. folds: where the facing page's strip was cut off, the paper goes no further."""
    x0, y0, x1, y1 = text
    c = max(2.0, mh / 5)
    side = {}
    img = cv2.GaussianBlur(img, (0, 0), max(0.8, c / 3))
    out = np.arange(0, max(0.7 * (x1 - x0), 8 * mh), c)
    ys, xs = np.linspace(y0, y1, 72), np.linspace(x0, x1, 72)
    n = max(3, int(0.6 * mh / c))
    d = 0.35 * mh                                               # clear of the letters' own ends
    for name, g in (("l", _look(img, f, x0 - d - out, ys)), ("r", _look(img, f, x1 + d + out, ys)),
                    ("t", _look(img, f, xs, y0 - d - out).T), ("b", _look(img, f, xs, y1 + d + np.arange(0, 1.6 * (y1 - y0) + 8 * mh, c)).T)):
        k = _edge(g, n)
        side[name] = None if k is None else d + max(0, k - 2) * c
    for name, d in ("l", None if folds[0] is None else x0 - folds[0]), ("r", None if folds[1] is None else folds[1] - x1):
        if d is not None:
            side[name] = max(0.0, min(d, side[name] if side[name] is not None else d))
    m = MARGIN * (x1 - x0)
    return [x0 - (m if side["l"] is None else side["l"]), y0 - (m if side["t"] is None else side["t"]),
            x1 + (m if side["r"] is None else side["r"]), y1 + (m if side["b"] is None else side["b"])], side


def _lean(f: Flat, quads: list, mh: float) -> float:
    """How far from level these lines are on the sheet: the middle one's slope, 0 when fewer than two are long enough."""
    t = []
    for q in quads:
        a, b = f.to_flat(np.array([(q[0] + q[3]) / 2, (q[1] + q[2]) / 2]))
        if b[0] - a[0] > 1.5 * mh:
            t.append(abs(float((b[1] - a[1]) / (b[0] - a[0]))))
    return float(np.median(t)) if len(t) >= 2 else 0.0


def _strip(img, f: Flat, B: np.ndarray, quads: list, mh: float, photo: bool) -> tuple[np.ndarray, list, list]:
    """(which boxes B on the sheet belong to a cut strip of the facing page, [left, right] the x of the photo it was cut
    at or None, the same on the sheet). Such lines stand past the text's margin, most of them run into the picture's border, together they are
    much narrower than the page, and between them and the page lies the fold, or both pages' bare margins, or they lean
    where the page's own lines are level: a fold pressed flat is hardly darker than the paper (0.9 of it), and the two
    texts can stand a line height apart. photo: the page is surely a photographed one."""
    W, H = f.size
    x0, x1 = float(_table(0.0, f.u, f.xs)), float(_table(1.0, f.u, f.xs))
    full = f.right[0] - f.left[0] + (f.right[1] - f.left[1]) * f.v0
    gone, cut, folds = np.zeros(len(B), bool), [None, None], [None, None]
    lo, hi = np.array([q[:, 0].min() for q in quads]), np.array([q[:, 0].max() for q in quads])
    for k, seen in enumerate(f.seen):
        s = B[:, 2] < x0 + 0.3 * mh if k == 0 else B[:, 0] > x1 - 0.3 * mh
        if not seen or not s.any():
            continue
        touch = (lo <= 0.012 * W) if k == 0 else (hi >= W - 1 - 0.012 * W)
        inner = float(np.max(B[s, 2])) if k == 0 else float(np.min(B[s, 0]))
        # in the photo: past the fold the map only goes on straight and says nothing about the other page's width
        wide = float((hi[s] - lo[s]).max()) if s.sum() < 3 else float(np.percentile(hi[s], 95) - np.percentile(lo[s], 5))
        # a note or a number in the page's own margin does not run into the border
        if (touch & s).sum() < 0.5 * s.sum() or wide > STRIP * full:
            continue
        a, b = (inner, x0) if k == 0 else (x1, inner)
        y = np.linspace(B[s, 1].min() - 2 * mh, B[s, 3].max() + 2 * mh, 48)
        c = max(1.5, mh / 8)
        g = _look(cv2.GaussianBlur(img, (0, 0), c / 2), f, np.arange(a - mh, b + mh, c), y)
        g[g < 0] = np.nan
        rows = np.isfinite(g).sum(1) > 0.6 * g.shape[1]
        fold, at = False, (a + b) / 2
        if rows.sum() >= 8 and b - a > 0:
            g = g[rows]
            m = int(mh / c)
            # darker than the paper on both sides of it
            sides = np.minimum(np.nanpercentile(g[:, :2 * m], 90, 1), np.nanpercentile(g[:, -2 * m:], 90, 1))
            g = g[:, m // 2:g.shape[1] - m // 2]
            fold = float((np.nanmin(g, 1) < 0.86 * sides).mean()) >= 0.7
            if fold:                                            # the darkest place, in the middle row
                at = a - mh + (m // 2 + float(np.median(np.nanargmin(g, 1)))) * c
        cutoff = (touch & s).sum()
        if not fold and not (cutoff >= 3 and (b - a >= FREE * mh or _lean(f, [quads[i] for i in np.flatnonzero(s)], mh) >= SLOPE or
                             photo and b - a >= mh and cutoff >= 0.8 * s.sum() and wide <= SCRAP * full)):
            continue
        gone |= s
        folds[k] = at
        cut[k] = float(f.to_photo([[at, _table(f.v0, f.v, f.ys)]])[0, 0])
    return gone, cut, folds


def lay_lines(f: Flat, lines: list, core: np.ndarray, scale, back=None):
    """Sets Line.sheet, the line's upright box on the sheet. back: the 2x3 matrix from the lines' quads to the photo."""
    from khatkhan.reader import move
    qs = [np.asarray(l.quad, np.float64) if back is None else move(l.quad, back).astype(np.float64) for l in lines]
    for l, q, m in zip(lines, qs, middles(core, scale, qs)):
        l.sheet = f.line(q, m)


def lay_rules(f: Flat, rl, uprights: list, height: float, back=None) -> tuple:
    """(khatkhan.rules.Rules, the x of upright column rules) of the reader's page, put on the sheet for the reading order."""
    from khatkhan.reader import move
    from khatkhan.rules import Rules
    to = lambda *p: f.to_flat(np.float64(p) if back is None else move(np.float64(p), back)).tolist()  # noqa: E731
    out = None
    if rl is not None:
        out = Rules()
        for y0, y1, x0, x1 in rl.v:
            a, b = to((x0, y0), (x1, y1)); out.v.append((a[1], b[1], a[0], b[0]))
        for x0, x1, y0, y1 in rl.h:
            a, b = to((x0, y0), (x1, y1)); out.h.append((a[0], b[0], a[1], b[1]))
        for x0, y0, x1, y1 in rl.boxes:
            a, b, c, d = to((x0, y0), (x1, y0), (x1, y1), (x0, y1))
            out.boxes.append(((a[0] + d[0]) / 2, (a[1] + b[1]) / 2, (b[0] + c[0]) / 2, (c[1] + d[1]) / 2))
        out.v.sort(); out.h.sort(); out.boxes.sort()
    return out, [to((x, height / 2))[0][0] for x in uprights]


def flatten(f: Flat, img: np.ndarray, lines: list, tables: list) -> tuple:
    """(picture of the sheet, the lines and the tables with their boxes on it), for khatkhan.document."""
    from dataclasses import replace

    def upright(q):
        p = f.to_flat(np.float64(q))
        b = float((p[0, 0] + p[3, 0]) / 2), float((p[0, 1] + p[1, 1]) / 2), float((p[1, 0] + p[2, 0]) / 2), float((p[2, 1] + p[3, 1]) / 2)
        return dict(box=b, quad=np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]))

    def spots(l, b):        # where its letters were read, on the sheet: the paper is pressed together towards the fold
        s = getattr(l, "spots", None)
        if not s:
            return []
        q, u = np.float64(l.quad), np.array([v for _, v in s])[:, None]
        x = f.to_flat(((q[0] + q[3]) * (1 - u) + (q[1] + q[2]) * u) / 2)[:, 0]
        return [(c, float((v - b[0]) / max(1.0, b[2] - b[0]))) for (c, _), v in zip(s, x)]

    def line(l):
        if getattr(l, "sheet", None) is None:
            u = upright(l.quad)
            return replace(l, **u, spots=spots(l, u["box"]))
        b = l.sheet
        return replace(l, spots=spots(l, b), box=tuple(b), quad=np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]))
    return f.warp(img), [line(l) for l in lines], [replace(t, **upright(t.quad), cells=[replace(c, **upright(c.quad)) for c in t.cells]) for t in tables]


def off_page(pics: list, rules: list, text: list, size, mh: float) -> tuple:
    """(pictures, rules) of a sheet put flat, without what is no print. A finger on the margin and what is left of the
    table reach the sheet's side and keep clear of the text; the paper's own edge, the photo's border and the fold are
    long thin lines too: they run into the sheet's side, or stand upright beside all of the text, one alone (a printed
    frame has two)."""
    W, H = size
    if not text:
        return pics, rules
    x0, y0, x1, y1 = (f(b[k] for b in text) for k, f in enumerate((min, min, max, max)))
    ex, ey = 0.025 * W, 0.025 * H
    side = lambda b: b[0] < ex or b[1] < ey or b[2] > W - ex or b[3] > H - ey  # noqa: E731
    apart = lambda b: b[2] < x0 + mh or b[0] > x1 - mh or b[3] < y0 + mh or b[1] > y1 - mh  # noqa: E731
    pics = [b for b in pics if not (side(b) and apart(b) and min((b[2] - b[0]) / W, (b[3] - b[1]) / H) < 0.2)]
    flat = lambda r: r[2] - r[0] > r[3] - r[1]  # noqa: E731
    rules = [r for r in rules if not (r[0] < ex or r[2] > W - ex if flat(r) else r[1] < ey or r[3] > H - ey)]
    left, right = ([r for r in rules if not flat(r) and t(r)] for t in (lambda r: r[2] < x0 + 0.3 * mh, lambda r: r[0] > x1 - 0.3 * mh))
    if not (left and right):
        rules = [r for r in rules if not any(r is q for q in left + right)]
    return pics, rules


last = None             # (map, how far from flat) of the last page looked at


def find(img: np.ndarray, quads: list, core: np.ndarray, scale) -> tuple:
    """(Flat or None, which quads to keep, (left, right) where the facing page's strip was cut, or None each)."""
    from khatkhan import reader as R
    keep, none = np.ones(len(quads), bool), (None, None)
    if len(quads) < LINES:
        return None, keep, none
    H, W = img.shape[:2]
    Q = [np.asarray(q, np.float64) for q in quads]
    hs = [float(np.linalg.norm(q[3] - q[0])) for q in Q]
    mh = max(4.0, float(np.median(hs)))
    ws = np.array([float(np.linalg.norm(q[1] - q[0])) for q in Q])
    mids = middles(core, scale, quads)
    big = ws >= 0.5 * float(np.percentile(ws, 90))              # the page's lines, not a strip's
    global last
    f, off = last = fit((W, H), [q for q, b in zip(Q, big) if b], [m for m, b in zip(mids, big) if b], mh)
    if f is None:
        return None, keep, none
    B = np.array([f.line(q, m) for q, m in zip(Q, mids)])
    much = max(off[0] / LIMIT_BEND, off[1] / LIMIT_SIDE)
    gone, cut, folds = _strip(img, f, B, Q, mh, much >= 1)
    keep, cut = ~gone, tuple(cut)
    if much < LIMIT_PHOTO:
        return None, keep, cut
    ix = [int(i) for i in np.flatnonzero(keep)]
    if R.newspaper_like([tuple(b) for b in B.tolist()], mh):
        return None, np.ones(len(quads), bool), none            # cut and ordered in its own way (reader.read_page)
    P = [tuple(map(float, (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()))) for q in Q]
    if R.facing_pages(ix, [tuple(b) for b in B.tolist()], mh) is not None or R.shaded_fold(ix, P, mh, R.fold_shades(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)) is not None:
        return None, np.ones(len(quads), bool), none            # two whole pages: each bends its own way
    b = B[keep]
    f.box, f.edges = paper(img, f, (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()), mh, folds)
    if much < 1 and sum(v is not None for v in f.edges.values()) < 3:
        return None, keep, cut
    if much < 1 and keep.all():         # a photo after all: a strip that its border alone shows
        box, f.box = f.box, [0.0, 0.0, 1.0, 1.0]
        gone, cut, folds = _strip(img, f, B, Q, mh, True)
        if gone.any():
            keep, cut, b = ~gone, tuple(cut), B[~gone]
            f.box, f.edges = paper(img, f, (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()), mh, folds)
        else:
            f.box, cut = box, none
    f.box = [float(v) for v in f.box]
    f.mh = mh
    return f, keep, cut

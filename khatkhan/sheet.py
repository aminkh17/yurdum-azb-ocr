"""Where the sheet of paper ends in a phone photo, so that the desk under it is not taken for print.

A photo shows the paper and what it lies on. The layout keeps what is printed but is not text as pictures of the scan,
and the desk's grain, the sheet's own edge and its shadow all looked printed to it. Here the sheet's sides are looked for
from the text outwards: a side is a nearly straight line, outside every line of text, along which the paper is
steadily brighter than what lies beyond it.

A scan with a photograph printed up to its edge has such a line too, on the photograph's side. A sheet on a desk has it all
round, so nothing is cut unless SIDES of the four sides are found.
"""
from __future__ import annotations

import numpy as np

LONG = 480          # the page is looked at in blocks, about this many along its long side
BAND = 6            # blocks compared on either side of a step
STEP = 14.0         # grey levels the paper is brighter than the desk, at least
SHARE = 0.85        # of the side's length along which that holds
CUT = 0.6           # the same for the last side when the three others are clear: a photograph may run off it
SLOPE = 0.16        # a side leans at most this much against the picture's: a slanted photo of a straightened page
BEYOND = 9          # blocks past a side in which the paper must not begin again: past a printed frame it does (a 1909
                    # front page lost the right side of its two frames), past the edge of the sheet it does not. Of 9, 12, 16
                    # and 24 the shortest: a desk has light things on it further out
SIDES = 3
RIM = 4             # blocks inside the sheet's edge that are left out as well: the edge is blurred, and it curls


def _blocks(g: np.ndarray, f: int) -> np.ndarray:
    H, W = g.shape[0] // f * f, g.shape[1] // f * f
    return g[:H, :W].reshape(H // f, f, W // f, f).mean((1, 3))


def _side(s: np.ndarray, x_text: int, spans: list, share: float = SHARE):
    """The left side of the sheet in s: the column where the paper begins, for every row; None if there is no such side.
    x_text: where the text begins; spans: the rows to judge it by, (first, last + 1), the first that shows a side counts."""
    H, W = s.shape
    if x_text < 3:
        return None
    # rows averaged over five, then for every column the mean of BAND blocks from it on less the BAND blocks before it
    p = np.pad(s, ((2, 2), (BAND, BAND)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, p.shape[1])), p]), 0)
    v = (c[5:] - c[:-5]) / 5
    c = np.cumsum(np.hstack([np.zeros((H, 1)), v]), 1)
    x = np.arange(0, x_text + 1)
    d = (c[:, x + 2 * BAND] - 2 * c[:, x + BAND] + c[:, x]) / BAND         # d[row, column]
    d[:, 0] = 0
    # the brightest three blocks side by side in the BEYOND blocks before each column (v is padded by BAND on both sides)
    three = (c[:, 3:] - c[:, :-3]) / 3                                      # three[:, j]: of v[:, j:j + 3]
    far = np.full(d.shape, -np.inf)
    for back in range(3, BEYOND + 1):
        j = x + BAND - back
        ok = j >= 0
        far[:, ok] = np.maximum(far[:, ok], three[:, j[ok]])
    d[(c[:, x + 2 * BAND] - c[:, x + BAND]) / BAND - far < 0.5 * STEP] = 0
    wide = np.pad(d, ((0, 0), (2, 2)))
    wide = np.max([wide[:, k:k + d.shape[1]] for k in range(5)], 0)       # the paper waves by a block or two
    seen = []
    for y0, y1 in spans:
        rows = np.unique(np.linspace(y0, y1 - 1, 60).astype(int))
        lean = int(SLOPE * (y1 - y0))
        t = (rows - y0) / max(1, y1 - 1 - y0)
        for a in range(1, x_text + 1):
            b = np.arange(max(1, a - lean), min(x_text, a + lean) + 1)
            z = wide[rows[:, None], np.floor(a + (b - a)[None, :] * t[:, None] + 0.5).astype(int)]
            for k in np.flatnonzero((z >= STEP).mean(0) >= share):
                seen.append((float(np.minimum(z[:, k], 4 * STEP).mean()), a, int(b[k])))
        if seen:
            break
    else:
        return None
    # the outermost of the clear ones: a photograph on the page has a straight side too, and lies further in
    clear = 0.6 * max(q for q, _, _ in seen)
    out = min(a + b for q, a, b in seen if q >= clear)
    _, a, b = max(v for v in seen if v[0] >= clear and v[1] + v[2] <= out + 6)
    at = np.floor(a + (b - a) * (np.arange(H) - y0) / max(1, y1 - 1 - y0) + 0.5).astype(int)
    out = np.empty(H, int)
    for r in range(H):          # the strongest step near the line, row by row: the wave of the paper
        lo, hi = max(1, at[r] - 4), min(x_text, at[r] + 4)
        out[r] = lo + int(d[r, lo:hi + 1].argmax()) if lo <= hi and d[r, lo:hi + 1].max() >= STEP else min(max(at[r], 0), W)
    return out


def find(g: np.ndarray, boxes: list) -> np.ndarray | None:
    """g: the page in grey. boxes: the lines that were read. A mask, 1 on the paper, or None when no sheet is seen."""
    if not boxes:
        return None
    H, W = g.shape
    f = max(1, int(np.ceil(max(H, W) / LONG)))
    s = _blocks(g, f)
    h, w = s.shape
    if not (h and w):           # a strip so narrow that not one block fits (9,000 x 17 px): a line, not a photographed page
        return None
    # where the text begins and ends; of many lines the outermost tenth may be the desk's grain taken for print
    q = 10 if len(boxes) >= 8 else 0
    e = np.float32(boxes) / f
    x0, y0, x1, y1 = (int(np.percentile(e[:, k], q if k < 2 else 100 - q)) for k in range(4))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1 + 1), min(h, y1 + 1)

    def spans(a, b, n):         # a side is judged over a quarter of the picture at least, however short the text
        need = int(0.25 * n) - (b - a)
        if need <= 0:
            return [(a, b)]
        return [(max(0, a - u), min(n, b + v)) for u, v in ((need // 2, need // 2), (0, need), (need, 0))]
    ys, xs = spans(y0, y1, h), spans(x0, x1, w)
    turned = [(s, x0, ys), (s[:, ::-1], w - x1, ys), (s.T, y0, xs), (s[::-1].T, h - y1, xs)]
    side = [_side(*v) for v in turned]
    if sum(v is not None for v in side) < SIDES:
        return None
    left, right, top, bottom = (_side(*v, share=CUT) if u is None else u for u, v in zip(side, turned))
    X, Y = np.arange(w)[None, :], np.arange(h)[:, None]
    m = np.ones((h, w), bool)
    if left is not None:
        m &= X >= left[:, None] + RIM
    if right is not None:
        m &= X < w - right[:, None] - RIM
    if top is not None:
        m &= Y >= top[None, :] + RIM
    if bottom is not None:
        m &= Y < h - bottom[None, :] - RIM
    out = np.zeros((H, W), np.uint8)
    big = np.repeat(np.repeat(m, f, 0), f, 1)
    out[:big.shape[0], :big.shape[1]] = big
    if right is None:
        out[:, big.shape[1]:] = out[:, big.shape[1] - 1:big.shape[1]]
    if bottom is None:
        out[big.shape[0]:] = out[big.shape[0] - 1:big.shape[0]]
    for b in boxes:                 # never a line that was read
        out[max(0, int(b[1])):int(b[3]) + 1, max(0, int(b[0])):int(b[2]) + 1] = 1
    return out


def on_edge(mask: np.ndarray, r: list, mh: float) -> bool:
    """Is this rule only the edge of the sheet? Most of it runs within a line's height of what was left out."""
    H, W = mask.shape
    p, n = int(mh), 24
    x, y = np.linspace(r[0], r[2], n).astype(int), np.linspace(r[1], r[3], n).astype(int)
    near = [mask[max(0, b - p):b + p + 1, max(0, a - p):a + p + 1] for a, b in zip(x.clip(0, W - 1), y.clip(0, H - 1))]
    return sum(v.min() == 0 for v in near) > 0.5 * n

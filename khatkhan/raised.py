"""A second look for raised footnote numbers. The line cut takes their tops off and the reader leaves them out (k7 reads
1 of 34 on real pages), so small ink standing free above a line is cut out by itself, taller, and read alone."""
from __future__ import annotations

import re

import cv2
import numpy as np

UP, DOWN = 0.45, 0.05       # how much taller than the line the cut is, in line heights
FREE = 0.05                 # other ink allowed in the mark's column: dots, hamza and strokes stand over their letter
CONF = 0.8


def grow(q, up=UP, down=DOWN) -> np.ndarray:
    q = np.float32(q).copy()
    v, w = q[3] - q[0], q[2] - q[1]
    q[0] -= v * up; q[1] -= w * up; q[3] += v * down; q[2] += w * down
    return q


def candidates(img: np.ndarray, quad) -> list[tuple[np.ndarray, float, float]]:
    """(48 px tile, its middle as a share of the line's width from the left, other ink in its column) of every small
    group of ink standing high on the line."""
    from .reader import crop_quad
    c = crop_quad(img, grow(quad))
    h = c.shape[0] / (1 + UP + DOWN)
    if h < 8 or c.shape[1] < 8:
        return []
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
    s = max(1, round(96 / h)) if h < 96 else 1
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    h *= s
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    top = int(UP * h)
    base = top + int(ink[top:].sum(1).argmax())
    _, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    boxes = sorted([int(x), int(y), int(x + w), int(y + b)] for x, y, w, b, _ in st[1:]
                   if .13 * h <= b <= .45 * h and w <= .4 * h and y > .03 * h and y + b <= base - .22 * h)
    groups = []
    for b in boxes:
        p = groups[-1] if groups else None
        if p and b[0] - p[2] < .12 * h and abs(b[3] - p[3]) < .12 * h:
            groups[-1] = [p[0], min(p[1], b[1]), max(p[2], b[2]), max(p[3], b[3])]
        else:
            groups.append(b)
    out, a = [], max(0, top - int(.1 * h))
    for x0, y0, x1, y1 in groups:
        col = ink[a:min(ink.shape[0], base + int(.35 * h)), x0:x1].sum()
        rest = float(col - ink[max(y0, a):y1, x0:x1].sum()) / max(1, int(ink[y0:y1, x0:x1].sum()))
        if rest <= FREE:
            out.append((_tile(g[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4]), (x0 + x1) / 2 / g.shape[1], rest))
    return out


def _tile(t: np.ndarray) -> np.ndarray:
    s = 30 / t.shape[0]
    t = cv2.resize(t, (max(1, round(t.shape[1] * s)), 30), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    c = np.full((48, max(48, t.shape[1] + 24)), int(np.percentile(t, 95)), np.uint8)
    x = (c.shape[1] - t.shape[1]) // 2
    c[9:39, x:x + t.shape[1]] = t
    return cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)


def look(reader, img: np.ndarray, quads: list, conf: float = CONF) -> list[list[tuple[str, float, float]]]:
    """For each line the raised numbers found: (one or two digits, place from the left as a share of the width, score)."""
    tiles, own = [], []
    for i, q in enumerate(quads):
        if q is not None:
            for t, x, _ in candidates(img, q):
                tiles.append(t); own.append((i, x))
    out = [[] for _ in quads]
    if tiles:
        for (i, x), r in zip(own, reader.recognize(tiles)):
            t = r[0].strip()
            if re.fullmatch(r"\d{1,2}", t) and r[1] >= conf:
                out[i].append((t, x, float(r[1])))
    return out

"""A page number the line finder missed, read after all.

    boxes = find(ink, lines, mh, taken)        # small print standing alone in the page's first or last row
    vote(readings)                             # which of its readings is the page's number, if any

A small number beside a running head («۳۰۰», a lone «۵»: digits under half a line high) shows in the finder's map weakly (0.3 at
its best, where a line has 0.99) or not at all, and the finder's limits are there to keep dirt out. So a page whose first or last
row holds no number is looked at a second time there, in its ink. What stands alone is cut three times, narrow to wide, and
taken only if the reader reads the same plain number in all of them; it is always marked as unsure. The small number reader has no
vote: it never saw a number of one or two digits alone on a line, and called «۹» text and «۲۴» 2. Everything else stays what it was: a small picture (khatkhan.document._numbers) or dirt.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

PADS = (0.25, 0.4, 0.6)         # of the digits' height: paper left round them in the cuts
SURE, LEAST = 0.9, 0.5          # the best cut scores SURE at least, the others and every digit LEAST
LONE = 0.85                     # a digit alone, which a scratch can be read as, needs this from all
ALONE = 0.9                     # line heights of white beside it
SIGN = 0.4                      # of a line's height: what is smaller and touches that line is a sign of its own large letters (the
TOUCH = 0.3                     # hamza of a headline's «تأکید» read as «۶»); so near, in heights of the line, is touching
MOST = 3                        # places looked at, at either end of the page
SHORT = 60                      # characters: a longer line is no running head


def number(text: str) -> str | None:
    """The digits, when the text is a page number and nothing else: up to four digits, with brackets, dashes or stars."""
    m = re.fullmatch(r"[\W_]{0,3}(\d{1,4})[\W_]{0,3}", text.strip())
    return m[1] if m and any(int(c) for c in m[1]) else None


def numbered(text: str) -> bool:
    """Does this line of the first or last row hold the page's number already: it is one, or a running head begins or ends with one?"""
    t = text.strip()
    return number(t) is not None or len(t) <= SHORT and re.search(r"^[\W_]*\d|\d[\W_]*$", t) is not None


def find(ink: np.ndarray, lines: list, mh: float, taken) -> list:
    """The boxes of small pieces of print that stand alone in the page's first or last row, or up to three line heights beyond it.
    ink: the page's, not 0 where there is any; lines: [(upright box, text)]; taken(box): is it part of a line that is read already?"""
    H, W = ink.shape
    x0, x1 = min(b[0] for b, _ in lines) - mh, max(b[2] for b, _ in lines) + mh
    mid = lambda v: v[0][1] + v[0][3]  # noqa: E731
    out = []
    for end, (row, _) in ((0, min(lines, key=mid)), (1, max(lines, key=mid))):
        if any(numbered(t) for b, t in lines if min(b[3], row[3]) - max(b[1], row[1]) > 0.3 * min(b[3] - b[1], row[3] - row[1])):
            continue
        s, t = (row[1] - 3 * mh, row[3] + 0.7 * mh) if end == 0 else (row[1] - 0.7 * mh, row[3] + 3 * mh)
        s, t, u, v = max(0, int(s)), min(H, int(t)), max(0, int(x0)), min(W, int(x1))
        if t - s < 3 or v - u < 3:
            continue
        sub = (ink[s:t, u:v] > 0).astype(np.uint8)
        n = max(12, int(1.2 * mh))              # the head's rule is not the number's
        sub &= 1 - cv2.dilate(cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((1, n), np.uint8)), np.ones((3, 1), np.uint8))
        # letters and digits of one piece joined over the gaps between them
        k = max(1, int(0.35 * mh))
        c, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(sub, np.ones((max(1, k // 3), k), np.uint8)), connectivity=8)
        own, m = [], int(ALONE * mh)
        for i in range(1, c):
            x, y, w, h, _ = (int(q) for q in st[i])
            if w > 5 * mh or h > 2 * mh:
                continue
            on = sub[y:y + h, x:x + w] * (lab[y:y + h, x:x + w] == i)
            ys, xs = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
            if not xs.size:
                continue
            x, y, w, h, a = x + int(xs[0]), y + int(ys[0]), int(xs[-1] - xs[0]) + 1, int(ys[-1] - ys[0]) + 1, int(on.sum())
            if not 0.2 * mh <= h <= 1.3 * mh or not 0.08 * mh <= w <= 4 * mh or a > 0.8 * w * h and h < 1.8 * w or a < 0.12 * w * h:
                continue
            if y <= 0 or y + h >= t - s:        # cut by the band: a part of something larger
                continue
            # alone: the white beside it, a speck of dust let pass
            if sub[y:y + h, max(0, x - m):x].sum() + sub[y:y + h, x + w:x + w + m].sum() > 0.02 * mh * mh:
                continue
            q = (u + x, s + y, u + x + w, s + y + h)
            if not taken(q):
                own.append(q)
        out += own if len(own) <= MOST else []          # more is a dirty scan
    return out


def quad(b, pad: float) -> np.ndarray:
    p = pad * (b[3] - b[1])
    return np.float32([[b[0] - p, b[1] - p], [b[2] + p, b[1] - p], [b[2] + p, b[3] + p], [b[0] - p, b[3] + p]])


def sign_of(b, quad: np.ndarray) -> bool:
    """Is the small print at b a sign of this much larger line?"""
    a, z = quad[3] - quad[0], quad[2] - quad[1]
    if b[3] - b[1] >= SIGN * (np.hypot(*a) + np.hypot(*z)) / 2:
        return False
    q = np.float32([quad[0] - TOUCH * a, quad[1] - TOUCH * z, quad[2] + TOUCH * z, quad[3] + TOUCH * a])
    return cv2.pointPolygonTest(q, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), False) >= 0


def slot(boxes: list, b) -> int:
    """Where the number at b goes among the lines, whose order is settled without it (it once turned the halves of a poem's
    lines round): beside the nearest line of its own row, else before the nearest one under it or after the one over it."""
    mid = lambda q: ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)  # noqa: E731
    x, y = mid(b)
    away = lambda q: max(q[0] - b[2], b[0] - q[2], 0.0)  # noqa: E731
    row = [i for i, q in enumerate(boxes) if min(q[3], b[3]) - max(q[1], b[1]) > 0.3 * min(q[3] - q[1], b[3] - b[1])]
    if row:
        i = min(row, key=lambda i: away(boxes[i]))
        return i if x > mid(boxes[i])[0] else i + 1
    i = min(range(len(boxes)), key=lambda i: away(boxes[i]) + abs(mid(boxes[i])[1] - y))
    return i if y < mid(boxes[i])[1] else i + 1


def vote(readings: list) -> int | None:
    """Which of the readings, (text, score, weakest digit) of each cut, is the page's number: they all are the same one, or none is."""
    a = number(readings[0][0])
    if a is None or any(number(t) != a for t, _, _ in readings):
        return None
    v = [s for _, s, _ in readings]
    least = min(v + [d or 0.0 for _, _, d in readings])
    if least < (LONE if len(a) == 1 else LEAST) or max(v) < SURE:
        return None
    return v.index(max(v))

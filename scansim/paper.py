"""The sheet and what printing and life did to it.

The page comes in as a clean render. It is turned into reflectance, R = img / paper white, 1 where the paper is
bare and towards 0 where ink is, so the print can be multiplied onto any paper and stays right for colour and for
pictures. Everything here works on float32 BGR in 0..1.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def noise(g: np.random.Generator, h, w, scale, octaves=3):
    """Smooth noise around 0 with features about `scale` px wide (sums of upsampled white noise)."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = max(scale / (2 ** o), 1.0)
        small = g.standard_normal((int(h / s) + 2, int(w / s) + 2), dtype=np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= 0.5
    return out / tot


def reflectance(img: np.ndarray) -> np.ndarray:
    """img (uint8 BGR, a clean render) -> R in 0..1, divided by its own paper white (the 95th percentile)."""
    a = img.astype(np.float32)
    white = np.percentile(a.reshape(-1, 3), 95, axis=0).clip(1, 255)
    return np.clip(a / white, 0, 1)


def ink_coverage(R: np.ndarray) -> np.ndarray:
    return 1 - R.min(2)


def stroke_width(R: np.ndarray) -> float:
    """Typical stroke width in px: twice the distance from the ink's middle to its edge (75th percentile of the
    distance transform inside ink). Line heights mislead: a box holds ascenders, descenders and margins, and
    erosion or blur sized from it wiped whole pages on the first contact sheet (2026-11-27)."""
    ink = (ink_coverage(R) > 0.5).astype(np.uint8)
    if ink.sum() < 50:
        return 2.0
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    return float(max(1.0, 2 * np.percentile(dt[ink > 0], 75)))


def sheet(rng, g, h, w, kind=None):
    """The paper: colour, fibre, mottle and age. Returns (P, meta) with P h x w x 3 in 0..1."""
    kind = kind or rng.choices(["office", "book", "newsprint", "old", "recycled", "coloured"],
                               [0.38, 0.25, 0.12, 0.1, 0.1, 0.05])[0]
    base = {"office": (0.97, 0.97, 0.97), "book": (0.86, 0.93, 0.96), "newsprint": (0.78, 0.86, 0.88),
            "old": (0.62, 0.78, 0.86), "recycled": (0.84, 0.87, 0.88)}.get(kind)
    if base is None:                                         # pastel form paper: pink, green, blue, yellow
        c = rng.choice([(0.92, 0.9, 0.99), (0.9, 0.98, 0.92), (0.99, 0.95, 0.9), (0.8, 0.97, 0.99)])
        base = c
    base = np.float32(base) * rng.uniform(0.95, 1.03)
    P = np.ones((h, w, 3), np.float32) * base[None, None, :]
    # mottle: the slow cloudiness of the pulp, stronger in cheap paper
    m = {"office": 0.008, "book": 0.015, "newsprint": 0.03, "old": 0.04, "recycled": 0.03}.get(kind, 0.012)
    P *= (1 + rng.uniform(0.5, 1.5) * m * noise(g, h, w, max(h, w) / rng.uniform(8, 30)))[..., None]
    # fibre: fine grain plus a few short dark or light threads
    P *= (1 + rng.uniform(0.003, 0.012) * g.standard_normal((h, w), dtype=np.float32))[..., None]
    if kind in ("newsprint", "recycled", "old") or rng.random() < 0.2:
        n = int(h * w / rng.uniform(4000, 20000))
        f = np.zeros((h, w), np.float32)
        for _ in range(n):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            a, L = rng.uniform(0, math.pi), rng.uniform(3, 25)
            cv2.line(f, (int(x), int(y)), (int(x + L * math.cos(a)), int(y + L * math.sin(a))),
                     rng.uniform(-1, 1), 1, cv2.LINE_AA)
        P *= (1 + 0.05 * cv2.GaussianBlur(f, (0, 0), 0.6))[..., None]
    # age: yellow towards the edges, and foxing (rust-brown spots) on old paper
    if kind in ("old", "book", "newsprint") and rng.random() < 0.6:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.minimum.reduce([xx, yy, w - xx, h - yy]) / (0.15 * min(h, w))
        edge = np.exp(-d).astype(np.float32) * rng.uniform(0.05, 0.25)
        P *= (1 - edge[..., None] * np.float32([0.9, 0.35, 0.1])[None, None, :])
    meta = dict(paper=kind)
    if kind == "old" and rng.random() < 0.7:
        P = foxing(rng, g, P); meta["foxing"] = True
    return np.clip(P, 0, 1), meta


def foxing(rng, g, P):
    h, w = P.shape[:2]
    spots = np.zeros((h, w), np.float32)
    for _ in range(rng.randint(3, 40)):
        r = rng.uniform(1, 0.012 * max(h, w))
        cv2.circle(spots, (rng.randint(0, w - 1), rng.randint(0, h - 1)), int(r), rng.uniform(0.3, 1), -1, cv2.LINE_AA)
    spots = cv2.GaussianBlur(spots, (0, 0), rng.uniform(1, 4)) * (1 + 0.5 * noise(g, h, w, 6, 2))
    return P * (1 - 0.35 * np.clip(spots, 0, 1)[..., None] * np.float32([0.8, 0.45, 0.2])[None, None, :])


def _rethreshold(cov, sigma, t, peak=1.0):
    """Blur the ink and cut it again at t, softly: t < 0.5 fattens strokes, t > 0.5 thins them, by a fraction of
    sigma, so it works on 2 px strokes as on 10 px ones. In units of the page's own darkest ink (peak), so grey
    print is thinned, not erased."""
    b = cv2.GaussianBlur(cov / peak, (0, 0), max(sigma, 0.3))
    return (np.clip((b - t) / 0.12 + 0.5, 0, 1) * peak).astype(np.float32)


def print_ink(rng, g, R, sw, meta):
    """How the press laid the ink down: spread or starved strokes, uneven density, toner gaps, halftone, and
    slight colour (blue-black, brown-black, faded). R in, R out."""
    h, w = R.shape[:2]
    cov = ink_coverage(R)
    orig = cov
    # pictures: mostly mid-grey over an area several strokes wide, where letters are ink or paper with thin
    # anti-aliased edges. The press effects below are for strokes; on the first sheet they turned a book's drawing
    # into black-and-white noise (2026-11-27), so pictures keep their own grey.
    mid = ((cov > 0.15) & (cov < 0.85)).astype(np.float32)
    k = int(max(9, 8 * sw)) | 1
    pic = cv2.GaussianBlur((cv2.blur(mid, (k, k)) > 0.3).astype(np.float32), (0, 0), sw)
    # How hard the print was on the letters, per page: most pages some, a few a lot. On a first look
    # (2026-11-27) some versions "barely change the quality of the text and only change the background or the
    # orientation": spread and thin then worked in whole pixels (a quarter of the stroke), which is 0 on 2-3 px
    # strokes, so they never ran. They now blur the ink and threshold it again, which works at any stroke width.
    sev = rng.random() ** 0.8
    meta.append(f"severity {sev:.2f}")
    inked = cov[cov > 0.05]
    peak = float(np.percentile(inked, 95)) if inked.size > 100 else 1.0
    f = rng.random()
    if f < 0.45:                                             # ink spread: strokes fatten, counters close up
        t = 0.5 - sev * rng.uniform(0.15, 0.35)
        cov = _rethreshold(cov, rng.uniform(0.2, 0.45) * sw, t, peak); meta.append(f"spread {t:.2f}")
    elif f < 0.85:                                           # starved: strokes thin, hairlines and dots break
        # thinning eats a fixed share of a stroke, and a 2 px stroke has none to spare: at full strength it blanked
        # whole lines of small generated text (4 of 40 on the first cache sheet, 2026-11-27)
        t = 0.5 + sev * rng.uniform(0.1, 0.3) * min(1.0, sw / 4)
        cov = _rethreshold(cov, rng.uniform(0.2, 0.4) * sw, t, peak); meta.append(f"thin {t:.2f}")
    if rng.random() < 0.35 * (0.5 + sev):                   # bleed: soft round edges, as ink wicks into the paper
        b = cv2.GaussianBlur(cov, (0, 0), rng.uniform(0.25, 0.6) * sw)
        cov = np.maximum(cov * rng.uniform(0.6, 1.0), np.clip(b * rng.uniform(1.0, 1.6), 0, peak)); meta.append("bleed")
    if rng.random() < 0.3 * (0.5 + sev):                    # worn type: patches where the strokes are eaten away
        patch = np.clip(noise(g, h, w, rng.uniform(3, 12) * sw, 2) * 2 - rng.uniform(0.2, 1.0), 0, 1)
        thin = _rethreshold(cov, 0.3 * sw, 0.5 + 0.3 * sev * min(1.0, sw / 4), peak)
        cov = cov * (1 - patch) + thin * patch; meta.append("worn")
    # density: a slow variation of how black the ink is, like a worn ribbon or an uneven roller
    if rng.random() < 0.6:
        cov *= np.clip(1 + rng.uniform(0.05, 0.2 + 0.4 * sev) * noise(g, h, w, rng.uniform(20, 200)), 0.25, 1.2)
        meta.append("density")
    if rng.random() < 0.15 + 0.3 * sev:                     # toner gaps inside strokes
        holes = (noise(g, h, w, rng.uniform(0.3, 0.8) * sw, 1) > rng.uniform(1.6 - 0.8 * sev, 2.0 - 0.6 * sev)).astype(np.float32)
        cov *= 1 - holes * rng.uniform(0.5, 1); meta.append("dropout")
    if rng.random() < 0.08:                                  # grey print as a halftone screen at an angle
        period = rng.uniform(3, 6); a = math.radians(rng.choice([15, 45, 75]))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = xx * math.cos(a) + yy * math.sin(a), -xx * math.sin(a) + yy * math.cos(a)
        dots = (np.sin(2 * math.pi * u / period) * np.sin(2 * math.pi * v / period) + 1) / 2
        cov = np.where((cov > 0.1) & (cov < 0.85), (dots < cov).astype(np.float32), cov); meta.append("halftone")
    cov = np.clip(cov * (1 - pic) + orig * pic, 0, 1)
    # ink colour: the darkest the ink gets, per channel (BGR)
    ink = rng.choices([(0.06, 0.06, 0.06), (0.25, 0.1, 0.06), (0.05, 0.1, 0.18), (0.3, 0.3, 0.3)],
                      [0.65, 0.12, 0.13, 0.1])[0]
    ink = np.float32(ink) * rng.uniform(0.6, 1.4)
    # keep colour already in the render (pictures, coloured headings) where it is not plain black
    col = R.max(2, keepdims=True) - R.min(2, keepdims=True)
    tint = np.where(col > 0.15, R, 1 - cov[..., None] * (1 - ink[None, None, :]))
    return np.clip(tint, 0, 1)


def show_through(rng, g, P, back: np.ndarray | None, meta):
    """The other side of the sheet seen through it: mirrored, blurred and faint. `back` is another page's R; without
    one the page's own mirror image is shifted, which looks the same to a reader."""
    h, w = P.shape[:2]
    if back is None:
        return P
    b = cv2.resize(back, (w, h))[:, ::-1]
    b = cv2.GaussianBlur(b, (0, 0), rng.uniform(1.0, 3.0))
    a = rng.uniform(0.04, 0.18)
    meta.append(f"show-through {a:.2f}")
    return P * (1 - a * (1 - b))


def stains(rng, g, P, meta):
    """Coffee rings, water marks, a dog-ear's grime: colour multiplied in, a darker rim where the liquid dried."""
    h, w = P.shape[:2]
    for _ in range(rng.choices([1, 2, 3], [0.7, 0.2, 0.1])[0]):
        r = rng.uniform(0.04, 0.2) * min(h, w)
        cx, cy = rng.uniform(-0.1, 1.1) * w, rng.uniform(-0.1, 1.1) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        wob = 1 + 0.15 * noise(g, h, w, r / 2, 2)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (r * wob)
        kind = rng.choice(["coffee", "water", "grime"])
        if kind == "coffee":
            m = np.exp(-((d - 1) / 0.04) ** 2) * 0.8 + (d < 1) * 0.15
            col = np.float32([0.55, 0.75, 0.9])
        elif kind == "water":
            m = np.exp(-((d - 1) / 0.03) ** 2) * 0.5 + (d < 1) * 0.06
            col = np.float32([0.8, 0.85, 0.88])
        else:
            m = np.clip(1.2 - d, 0, 1) * 0.5 * (1 + noise(g, h, w, 8, 2))
            col = np.float32([0.6, 0.65, 0.68])
        m = np.clip(m * rng.uniform(0.3, 1.0), 0, 1)[..., None]
        P = P * (1 - m * (1 - col[None, None, :]))
        meta.append(kind)
    return P


def fold(rng, g, P, meta):
    """A crease across the sheet: a thin bright line beside a dark one (the light catches one side), and a step in
    brightness between the two halves."""
    h, w = P.shape[:2]
    horiz = rng.random() < 0.6
    pos = rng.uniform(0.25, 0.75) * (h if horiz else w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (yy if horiz else xx) - pos - (rng.uniform(-0.02, 0.02) * (xx if horiz else yy))
    wd = rng.uniform(1, 3)
    line = -0.25 * np.exp(-(t / wd) ** 2) + 0.12 * np.exp(-((t - 2 * wd) / wd) ** 2)
    step = np.where(t > 0, rng.uniform(-0.04, 0.04), 0)
    meta.append("fold")
    return P * (1 + line + step)[..., None]


def marks(rng, g, P, boxes, meta):
    """What a reader adds: a highlighter across a line, a pen underline, a pencil tick in the margin, a stamp."""
    h, w = P.shape[:2]
    over = np.zeros((h, w), np.float32)
    col_over = None
    if len(boxes) and rng.random() < 0.5:
        q = boxes[rng.randrange(len(boxes))]
        x0, y0 = q[:, 0].min(), q[:, 1].min(); x1, y1 = q[:, 0].max(), q[:, 1].max()
        kind = rng.choice(["highlight", "underline"])
        if kind == "highlight":
            m = np.zeros((h, w), np.float32)
            cv2.rectangle(m, (int(x0 + rng.uniform(-5, 20)), int(y0 + 0.15 * (y1 - y0))),
                          (int(x1 - rng.uniform(-5, 40)), int(y1 - 0.1 * (y1 - y0))), 1, -1)
            m = cv2.GaussianBlur(m, (0, 0), 1.5) * (0.85 + 0.15 * noise(g, h, w, 4, 1))
            col = rng.choice([np.float32([0.4, 1.0, 1.0]), np.float32([0.6, 1.0, 0.6]), np.float32([1.0, 0.7, 1.0])])
            P = P * (1 - m[..., None] * (1 - col[None, None, :]))
        else:
            y = y1 + rng.uniform(0, 0.15) * (y1 - y0)
            pts = np.int32([[x, y + rng.uniform(-1.5, 1.5)] for x in np.linspace(x0, x1, 12)])
            cv2.polylines(over, [pts], False, 1, max(1, int((y1 - y0) / 18)), cv2.LINE_AA)
            col_over = rng.choice([np.float32([0.6, 0.15, 0.1]), np.float32([0.15, 0.15, 0.6]), np.float32([0.3, 0.3, 0.3])])
        meta.append(kind)
    if rng.random() < 0.15:                                   # a round office stamp
        r = rng.uniform(0.05, 0.1) * min(h, w)
        c = (int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h))
        st = np.zeros((h, w), np.float32)
        cv2.circle(st, c, int(r), 1, max(2, int(r / 15)), cv2.LINE_AA)
        cv2.circle(st, c, int(r * 0.75), 1, max(1, int(r / 25)), cv2.LINE_AA)
        st *= (noise(g, h, w, 2, 1) > -0.6)
        col = rng.choice([np.float32([0.8, 0.3, 0.2]), np.float32([0.3, 0.3, 0.85]), np.float32([0.6, 0.2, 0.6])])
        P = P * (1 - st[..., None] * rng.uniform(0.4, 0.9) * (1 - col[None, None, :]))
        meta.append("stamp")
    if col_over is not None:
        P = P * (1 - over[..., None] * (1 - col_over[None, None, :]))
    return P


def holes(rng, P, meta, bg):
    """Punched holes or a torn corner: there is no paper there, what shows is the scanner lid or the desk."""
    h, w = P.shape[:2]
    m = np.zeros((h, w), np.float32)
    if rng.random() < 0.5:
        side = rng.choice([0, 1])
        x = int(0.04 * w) if side == 0 else int(0.96 * w)
        r = int(0.012 * max(h, w)) + 2
        for y in (0.35, 0.65) if rng.random() < 0.7 else (0.25, 0.5, 0.75):
            cv2.circle(m, (x, int(y * h)), r, 1, -1, cv2.LINE_AA)
        meta.append("punched")
    else:
        s = rng.uniform(0.04, 0.12) * min(h, w)
        cx, cy = rng.choice([(0, 0), (w, 0), (w, h), (0, h)])
        pts = np.int32([[cx, cy], [cx + (s if cx == 0 else -s), cy],
                        [cx, cy + (s if cy == 0 else -s) * rng.uniform(0.6, 1.4)]])
        cv2.fillPoly(m, [pts], 1, cv2.LINE_AA)
        meta.append("corner")
    return P * (1 - m[..., None]) + m[..., None] * np.float32(bg)[None, None, :]

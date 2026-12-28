"""scansim: a clean page in, a convincing scan or phone photo of it out, with its text boxes carried through.

    from scansim import simulate
    out, quads, meta = simulate(page_bgr, quads, seed=7)            # quads: N x 4 x 2, corners clockwise

Nothing here knows about a language or a script: the page is ink on paper, so it works for any writing.

The order is the physical one. The print is laid on a sheet (ink spread or starved, paper colour, fibre, age),
life happens to the sheet (the other side showing through, stains, a fold, a highlighter, holes), the sheet takes a
shape (a book's curl at the spine, a wave), and a machine captures it (flatbed scanner, photocopier, fax, or a phone
at a slant over a desk), and the file is written (size, grey or 1-bit, JPEG, a messenger's recompression).
`meta` lists every step taken, so a sample can be traced and a set described.
"""
from __future__ import annotations

import random

import cv2
import numpy as np

from scansim import capture, geometry, paper

MODES = {"scan": 0.45, "photo": 0.35, "copy": 0.13, "fax": 0.03, "clean": 0.04}


def simulate(img: np.ndarray, quads: np.ndarray | None = None, seed: int | None = None, rng: random.Random | None = None,
             mode: str | None = None, back: np.ndarray | None = None, text_h: float | None = None,
             long_side: int | None = None):
    """img: uint8 BGR, a clean render (or a clean scan). quads: N x 4 x 2 float boxes in img's pixels. back: another
    page (uint8 BGR) to show through from the other side. Returns (uint8 BGR, quads, meta)."""
    rng = rng or random.Random(seed)
    g = np.random.default_rng(rng.randrange(2 ** 31))
    quads = np.zeros((0, 4, 2), np.float32) if quads is None else np.asarray(quads, np.float32)
    h, w = img.shape[:2]
    if text_h is None:
        hs = np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1) if len(quads) else np.array([h / 60])
        text_h = float(np.median(hs))
    mode = mode or rng.choices(list(MODES), list(MODES.values()))[0]
    meta = dict(mode=mode, print=[], life=[], shape=[], capture=[], file=[])
    if mode == "clean":
        return img.copy(), quads.copy(), meta

    # the print on the sheet
    R = paper.reflectance(img)
    sw = paper.stroke_width(R)
    meta["stroke"] = round(sw, 1)
    R = paper.print_ink(rng, g, R, sw, meta["print"])
    P, pm = paper.sheet(rng, g, h, w)
    meta.update(pm)
    page = P * R
    # life
    if rng.random() < 0.25:
        b = paper.reflectance(back) if back is not None else np.roll(R, (rng.randint(-h // 8, h // 8), rng.randint(-w // 8, w // 8)), (0, 1))
        page = paper.show_through(rng, g, page, b, meta["life"])
    if rng.random() < 0.1:
        page = paper.stains(rng, g, page, meta["life"])
    if rng.random() < 0.1:
        page = paper.fold(rng, g, page, meta["life"])
    if rng.random() < 0.12:
        page = paper.marks(rng, g, page, quads, meta["life"])
    lid = np.float32([rng.uniform(0.85, 1.0)] * 3) if rng.random() < 0.7 else np.float32([0.08] * 3)
    if rng.random() < 0.04:
        page = paper.holes(rng, page, meta["life"], lid)

    # the shape of the sheet, and the capture
    warps: list[geometry.Warp] = []
    mask = np.ones((h, w), np.float32)
    if mode in ("scan", "photo", "copy") and rng.random() < 0.2:
        c = geometry.BookCurl(w, h, rng)
        page = page * c.shade(w, h)[..., None]
        warps.append(c); meta["shape"].append(f"book {c.side}")
    if mode == "photo" and rng.random() < 0.6:
        warps.append(geometry.Wave(w, h, rng)); meta["shape"].append("wave")
    if mode == "photo":
        warps.append(geometry.slant(w, h, rng, rng.uniform(0.0, 0.1), rng.uniform(0.02, 0.12)))
        warps.append(geometry.rotation(*warps[-1].size, rng.gauss(0, 3)))
    else:
        warps.append(geometry.rotation(w, h, rng.gauss(0, 0.7)))
    for wp in warps:
        page = wp.apply(page, tuple(float(v) for v in lid))
        mask = wp.apply(mask, 0.0)
    quads = geometry.warp_quads(warps, quads)
    H, W = page.shape[:2]
    if mode == "photo":
        bg = capture.background(rng, g, H, W)
        page = page * mask[..., None] + bg * (1 - mask[..., None])
        page = capture.phone(rng, g, page, meta["capture"], sw)
    elif mode == "scan":
        page = capture.scanner(rng, g, page, meta["capture"])
    elif mode == "copy":
        page = capture.copier(rng, g, page, meta["capture"])
    elif mode == "fax":
        page = capture.fax(rng, g, page, meta["capture"])

    # the file
    long_side = long_side or rng.choice([rng.randint(700, 1200), rng.randint(1200, 1800), rng.randint(1700, 2600)])
    s = min(1.0, long_side / max(H, W))
    if s < 1:
        page = cv2.resize(page, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)
        quads = quads * s
    out = np.clip(page * 255 + g.uniform(-0.5, 0.5, page.shape), 0, 255).astype(np.uint8)
    if mode in ("scan", "copy") and rng.random() < 0.4:
        out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR); meta["file"].append("grey")
        if rng.random() < 0.2:                                 # a 1-bit scan: the driver's own threshold
            gr = out[..., 0]
            bw = cv2.adaptiveThreshold(gr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                       (int(max(15, text_h * s * 2)) | 1), rng.uniform(5, 20))
            out = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR); meta["file"].append("1-bit")
    if mode != "fax" and rng.random() < 0.75:
        q = rng.randint(35, 95)
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        meta["file"].append(f"jpeg {q}")
    if mode == "photo" and rng.random() < 0.3:                 # sent through a messenger: shrunk and compressed again
        m = 1280 / max(out.shape[:2])
        if m < 1:
            out = cv2.resize(out, (int(out.shape[1] * m), int(out.shape[0] * m)), interpolation=cv2.INTER_AREA)
            quads = quads * m
        q = rng.randint(60, 85)
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        meta["file"].append(f"messenger {q}")
    return out, quads.astype(np.float32), meta

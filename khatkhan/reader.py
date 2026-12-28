"""Read a page or a line: PP-OCRv5 mobile detector, then the Khatkhan recogniser, in NumPy and ONNX Runtime on the CPU.

    r = Reader(model_dir)                  # rec.onnx + rec.dict.txt, or a stock folder (inference.onnx + .yml)
    lines = r.read_page(bgr)               # [Line(box, text, conf, weakest_digit)], reading order
    line = r.read_line(bgr)                # one line crop

Detection and recognition follow PaddleOCR's published inference (Apache 2.0): DBPostProcess with thresh 0.3,
box_thresh 0.6, unclip 1.5 from the detector's inference.yml, the box scored over the contour itself
(`box_score_slow`), recognition at height 48 normalised (x/255 - 0.5)/0.5, greedy CTC. What Khatkhan adds:

  - the long side at 2,048 px for detection, not PaddleOCR's 960: small print on a phone photo is lost at 960
    (on MDPBench's Arabic photos the same reader found 47.7 % of the words at 960 and 58.4 % at 2,048, 2026-11-16);
  - each line keeps its weakest digit's score beside the mean, because one wrong digit barely moves the mean (the
    rule "no number wrong without a flag" is checked on that score);
  - a line longer than 30:1 is read again in two halves at a word gap (squeezed into 1,600 px the letters run
    together: a 44:1 footer line read as `o` at 0.55 and at 0.99 in two halves);
  - the reading is put in logical order (khatkhan.bidi.reading), and Arabic ي ى ك become Persian ی ک: Khatkhan reads
    Persian and Dari pages, where those letters are never right (they were 22 % of the joint reader's wrong words on
    synthetic Persian letters);
  - each line lists its unsure words: Persian words not in the word list beside the model (khatkhan/lexicon.py), since
    the reader's own scores do not see most of its confident misreads;
  - a number is doubted, its line's weakest digit set to NUM_DOUBT, where the reader is sure but the number shows a known
    way of being wrong: a percentage a left-out decimal point makes (odd_percent) and, on a line image handed in
    alone, a number running into the image's edge (cut_number). The text is never changed;
  - from k2 on the reader can answer "unreadable" (alphabet.UNK, shown as �) for another script or a marked Latin
    letter; such a line is never sure (score capped at UNK_CONF) and the � runs are listed as unsure.
"""
from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from khatkhan import alphabet, bidi, models, pagenum, paths

DET_THRESH, DET_BOX_THRESH, DET_UNCLIP = 0.3, 0.6, 1.5
NUM_SEPS = set(".,:/-٫٬،")
NUM_DOUBT = 0.5    # a line's weakest-digit score when a number check below doubts one of its numbers: under any digit gate
# a percentage over 100 or starting with 0 (odd_percent), read just before «درصد» or beside a percent sign: most often a
# decimal point the reader left out or read as ۰ («۱.۵۶ درصد» read «۱۵۶ در صد», «۵.۵ درصد» read «۵۰۵ درصد», every digit
# scored 0.99 and over). On fa_printed and the generated pages it doubted 13 lines, 8 of them shown sure before: 6 of
# those were such numbers, 2 were right («۱۷۳ درصدی», «۵۰۰ درصد»); none on PersianML or the held-out books (2026-12-19)
PERCENT = re.compile(r"(?<![\d.,/:٫٬\-])(\d{2,})(?![\d.,/:٫٬])\s*(?:درصد|در صد(?!\s?هزار)|٪|%)"
                     r"|(?:٪|%)\s*(\d{2,})(?![\d.,/:٫٬])")
# a thousands sign with a space after it and then exactly three digits: one number read in pieces («46٬112٬ 700»), each of
# them looking like a number of its own. Never joined: the picture may hold something else there. Not with «،», which
# stands between the numbers of a list. Seen on 2 lines of 160 generated pages (k6), on none of 6,769 others
# Inside a Persian sentence the two pieces change places («۷۰۰ ۴۶٬۱۱۲٬»), hence the second form. The third: a long number
# read with a space in it, its pieces most often swapped too («۴۸۵۶۷۹۰۱۰۶» read «۰۱۰۶ ۴۸۵۶۷۹»). Two runs of three digits
# or more beside each other, one of them of five or more: phone and account numbers printed in groups of three and four
# are left alone. On 6,000 generated numbers it doubts 9 lines with k6 and 7 with k5c, 3 and 5 of them shown sure before
# and every one wrong; 2 more sure lines on the pages of the five levels, none on the open test set
SPLIT = re.compile(r"(?<![\d.,/:٫٬])\d{1,3}(?:[,٬]\d{3})*[,٬] \d{3}(?![\d/:])"
                   r"|(?<![\d.,/:٫٬])\d{3} \d{1,3}(?:[,٬]\d{3})*[,٬](?!\d)"
                   r"|(?<![\d.,/:٫٬\-])(?:\d{5,} \d{3,}|\d{3,} \d{5,})(?![\d.,/:٫٬\-])")
# «°» between a number's digits, exactly three behind it: a thousands sign drawn high («٬» in some fonts), read as a
# degree sign by k7 (40 of 6,000 generated numbers in the held-out fonts, one on 80 photographed pages; k6 never).
# No degree is followed by three digits; read as one it also turned the number round («۷۲٬۶۱۰» came out
# «۶۱۰°۷۲»). In visual order; the sign is put right and the number flagged.
DEGREE = re.compile(r"(?<=\d)°(?=\d{3}(?!\d))")
UNK_CONF = 0.5     # line score cap when the reader emits alphabet.UNK (k2 on): below any flag threshold
# ... or when UNK reaches this probability in any frame without winning. k3 dropped the ṣ of «ṣabr» with UNK at 0.43
# against blank (line 0.98, the one unflagged line among 276 of other scripts); at 0.2, 1 more of 1,593 sure Reza2kn
# lines is flagged, and it was wrong (2026-11-27).
UNK_SEEN = 0.2
# a page whose Nastaliq readings hold more than this share of characters in words outside the word list, over at least
# GIBBERISH_WORDS words, is not printed Nastaliq: those lines keep their pictures (Reader.read_nastaliq)
GIBBERISH, GIBBERISH_WORDS = 0.45, 12
GIBBERISH_CHUNK, GIBBERISH_SURE = 8, 36     # lines read at a time, and the words after which such a page stops being read


def gibberish(unknown) -> bool:
    """unknown: (characters in words outside the word list, characters, words) of a page's Nastaliq readings."""
    return unknown[2] >= GIBBERISH_WORDS and unknown[0] > GIBBERISH * unknown[1]


NASTALIQ_WORDS = True   # the Persian word model on the Nastaliq reader's readings: dev 6.9 -> 5.7 % CER (2026-12-19)
NASTALIQ_CONF = 0.5     # line score cap for a Nastaliq line: under every flag threshold, so it is never shown sure
DET_LIMIT_SIDE = 2048
DET_MIN_SIDE = 3
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
REC_H = 48
REC_MAX_W = 1600
REC_BATCH = 6
LONG_SOFT, LONG_HARD, LONG_OK = 30.0, 42.0, 0.9
_DIGITS = {ord(c): str(i % 10) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩")}
FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک"})


def providers() -> list[str]:
    """CPU unless KHATKHAN_GPU is set: Khatkhan is made for a CPU; a rented GPU only speeds up bulk reading (matching book
    scans to their text, generator/realbooks.py), where the models took most of the 4.7 s a page on a desktop computer."""
    import os
    if not os.environ.get("KHATKHAN_GPU"):
        return ["CPUExecutionProvider"]
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()      # the CUDA and cuDNN libraries that came with torch's wheels
    # every line width is a new input shape; cuDNN's default exhaustive search re-tunes each one (2.3 s a page)
    return [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]


@dataclass
class Line:
    box: tuple[float, float, float, float]     # x0, y0, x1, y1 in the source image
    text: str
    conf: float                                # mean score of the emitted characters
    weakest_digit: float | None                # lowest digit score, None without digits
    quad: np.ndarray | None = None
    unsure: list = field(default_factory=list)  # (start, end) spans in text of words not in the word list
    notes: list = field(default_factory=list)   # (position in text, marker): raised footnote markers taken out
    fixed: list = field(default_factory=list)   # the unsure spans whose word the word model put in
    nastaliq: bool = False                      # written in Nastaliq (khatkhan/script.py): unsure as a whole, and kept as
                                                # a picture unless the Nastaliq reader read it (nread)
    nread: float | None = None                  # the Nastaliq reader's own score for the line, None when it did not read
                                                # it; capped at NASTALIQ_CONF on a page of non-words (GIBBERISH)
    bent: bool = False                          # cut along its curve (crop_curved), not as a straight box
    edition: str = ""                           # the ک/گ chooser's proposed text (khatkhan/kafgaf.py), "" when none; the
                                                # text itself stays as printed, and the changed words are in `unsure`
    proposed: list = field(default_factory=list)  # (start, end) spans of the words the edition changed
    raised: list = field(default_factory=list)  # (position in text, number, doubtful): raised footnote numbers the number reader saw
                                                # there (khatkhan/numbers.py); the text does not hold them
    won: bool = False                           # a page number the line finder missed, read in a second look (khatkhan/pagenum.py)
    sheet: tuple | None = None                  # its upright box on the sheet put flat (Reader.flat), None on a page that is flat
    spots: list = field(default_factory=list, repr=False)   # (character, its middle as a share of the line's width), left to
                                                # right, as first read: where the letters are, and so what ink is none (khatkhan.document)


# --------------------------------------------------------------------------------------------------------------
# Detection

def det_preprocess(img: np.ndarray, limit: int = DET_LIMIT_SIDE, min_long: int = 0):
    """min_long: enlarge a page whose long side is shorter, so small text is not merged into blocks."""
    h, w = img.shape[:2]
    r = min(limit / max(h, w), max(1.0, min_long / max(h, w)))
    rh, rw = max(int(round(h * r / 32)) * 32, 32), max(int(round(w * r / 32)) * 32, 32)
    x = cv2.resize(img, (rw, rh)).astype(np.float32)[:, :, ::-1] / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x), w / rw, h / rh


# The browser page's strips (browser/khatkhan.js DET_STRIP, the same pair): about 512 rows of the detector's input, each run
# with 128 rows more above and below. The tests that hold the browser's code against Python read with it.
DET_STRIP = (512, 128)


def strip_bounds(rh: int, strip: int, over: int) -> list[tuple[int, int, int, int]]:
    """Detection in strips: (a, b, y0, y1) for each strip of an input rh rows high: the strip runs on rows
    a..b and its rows y0..y1 are kept. The page is cut into n = ceil(rh / strip) strips of equal height, rounded to the
    detector's step of 32 rows, each run with `over` rows more above and below (the kept rows' context)."""
    n = -(-rh // strip)
    step = -(-rh // n // 32) * 32
    out = []
    for y0 in range(0, rh, step):
        y1 = min(rh, y0 + step)
        out.append((max(0, y0 - over), min(rh, y1 + over), y0, y1))
    return out


def det_run(sess, x: np.ndarray, strip: tuple[int, int] | None = None) -> np.ndarray:
    """The detector's probability map of the input x (1, 3, rh, rw); strip: (S, O), run in strips (strip_bounds)."""
    name = sess.get_inputs()[0].name
    if not strip or x.shape[2] <= strip[0]:
        return sess.run(None, {name: x})[0][0, 0]
    prob = np.empty(x.shape[2:], np.float32)
    for a, b, y0, y1 in strip_bounds(x.shape[2], *strip):
        prob[y0:y1] = sess.run(None, {name: np.ascontiguousarray(x[:, :, a:b])})[0][0, 0][y0 - a:y1 - a]
    return prob


def remove_rules(img: np.ndarray) -> np.ndarray:
    """The page with long straight ruled lines painted over in the paper's colour, for the detector only. A table's
    thin column rules join the words stacked beside them into one region, and the column is then read as one line
    (PersianML image_072, 2026-11-26), though the detector's word map keeps every word apart. Off by default: on the
    75 printed PersianML pages it gained words on 23 and lost on 36 (+49 to -55 words a page; overall 59.5 -> 59.1 %),
    though numbers read right rose 692 -> 736. Tables need a layout step that knows cells, not an eraser."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    h, w = g.shape
    hl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 25), 1)))
    vl = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 25))))
    mask = cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((3, 3), np.uint8))
    if not mask.any():
        return img
    out = img.copy()
    out[mask > 0] = np.median(img.reshape(-1, 3), 0).astype(np.uint8)
    return out


def _score(prob: np.ndarray, poly: np.ndarray) -> float:
    h, w = prob.shape
    x0, x1 = int(np.clip(np.floor(poly[:, 0].min()), 0, w - 1)), int(np.clip(np.ceil(poly[:, 0].max()), 0, w - 1))
    y0, y1 = int(np.clip(np.floor(poly[:, 1].min()), 0, h - 1)), int(np.clip(np.ceil(poly[:, 1].max()), 0, h - 1))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(mask, [(poly - [x0, y0]).astype(np.int32)], 1)
    return float(cv2.mean(prob[y0:y1 + 1, x0:x1 + 1], mask)[0])


def _quad(contour: np.ndarray):
    rect = cv2.minAreaRect(contour)
    pts = sorted(cv2.boxPoints(rect).tolist(), key=lambda p: p[0])
    left, right = sorted(pts[:2], key=lambda p: p[1]), sorted(pts[2:], key=lambda p: p[1])
    return np.array([left[0], right[0], right[1], left[1]], np.float32), min(rect[1])


def _unclip(quad: np.ndarray, ratio: float):
    import pyclipper
    from shapely.geometry import Polygon
    poly = Polygon(quad)
    if poly.length == 0:
        return None
    off = pyclipper.PyclipperOffset()
    off.AddPath(quad.astype(np.int64).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    out = off.Execute(poly.area * ratio / poly.length)
    return np.array(out[0], np.float32) if out else None


def _same_row(a, b, share: float) -> bool:
    """Two (x0, y0, x1, y1) boxes on one text row: they share `share` of the shorter one's height."""
    h = min(a[3] - a[1], b[3] - b[1])
    return h > 0 and min(a[3], b[3]) - max(a[1], b[1]) >= share * h


def _bounds(q):
    return q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()


def trim_row_overlaps(quads: list, cores: list) -> None:
    """The unclip pad grows with a region's height, so in big type a padded box reaches over the word gap into its
    neighbour, and the letter there is read twice (a headline «... قالی ن» + «نفیس», 2026-12-14). A padded
    box that reaches into its row neighbour's region stops at the middle of the gap between the two. Only then: a pad
    that merely meets the other pad is left alone, since moving it changes the margin the reader sees (cutting every
    pad at the middle changed 118 of 9,843 newspaper lines, better and worse alike, for no gain). With k5c this way:
    PersianML words 65.3 % before and after, newspapers 80.7 -> 80.8 % of words found (60 lines changed), held-out
    books 2.5 % characters wrong before and after. Joining same-row pieces a word gap apart into one line as well
    cost a little (PersianML 65.2 %, CER 20.49 -> 20.58 %), so it was left out. In place."""
    cb = [_bounds(c) for c in cores]
    for i in range(len(quads)):
        for j in range(len(quads)):
            if i == j or not _same_row(cb[i], cb[j], 0.5) or cb[i][2] > cb[j][0]:
                continue
            mid = (cb[i][2] + cb[j][0]) / 2     # i is left of j, with a gap between what the detector saw
            if quads[i][1:3, 0].max() > cb[j][0]:       # i's right edge (points tr, br) covers j's ink
                quads[i][1:3, 0] = np.minimum(quads[i][1:3, 0], mid)
            if quads[j][[0, 3], 0].min() < cb[i][2]:    # j's left edge (points tl, bl) covers i's ink
                quads[j][[0, 3], 0] = np.maximum(quads[j][[0, 3], 0], mid)


def db_postprocess(prob, sx, sy, shape, thresh=DET_THRESH, box_thresh=DET_BOX_THRESH, unclip=DET_UNCLIP,
                   trim: bool = True):
    contours, _ = cv2.findContours((prob > thresh).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    H, W = shape
    cores = []
    # every region is looked at: the first 1,000 that PaddleOCR keeps were, in findContours' order, the bottom of the
    # page, so a page with many specks lost its top lines (genbend columns-7: 58 boxes, 90 without the cap; found by the
    # browser port, 2026-12-18). A region too thin to be a line is passed over before its rectangle is fitted.
    for c in contours:
        _, _, bw, bh = cv2.boundingRect(c)
        if min(bw, bh) - 1 < DET_MIN_SIDE:          # its fitted rectangle can be no wider than its extent
            continue
        q, short = _quad(c)
        if short < DET_MIN_SIDE or _score(prob, c.reshape(-1, 2).astype(np.float32)) < box_thresh:
            continue
        cores.append(c.reshape(-1, 2))
    quads, kept = [], []
    for c in cores:
        q, _ = _quad(c.reshape(-1, 1, 2).astype(np.float32))
        g = _unclip(q, unclip)
        if g is None or len(g) < 4:
            continue
        q, short = _quad(g.reshape(-1, 1, 2))
        if short < DET_MIN_SIDE + 2:
            continue
        quads.append(q); kept.append(c.astype(np.float32))
    if trim:
        trim_row_overlaps(quads, kept)
    for q in quads:
        q[:, 0] = np.clip(q[:, 0] * sx, 0, W - 1)
        q[:, 1] = np.clip(q[:, 1] * sy, 0, H - 1)
    return quads


def crop_quad(img: np.ndarray, q: np.ndarray) -> np.ndarray:
    w = max(int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3]))), 1)
    h = max(int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))), 1)
    m = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    crop = cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if h / w >= 1.5:      # a tall strip is nearly always a line boxed sideways
        crop = np.rot90(crop)
    return np.ascontiguousarray(crop)


BEND = 0.5          # a line bends when its middle leaves a straight line by this share of its core's height
BEND_MIN_PX = 2.0   # ... and by at least this many pixels of the crop
SMOOTH = 0.25       # ... and a cubic through its middle misses no point by more than this share of the core's height


def curve_of(core: np.ndarray, w: int, h: int):
    """(the middle of a line, y at each x of its crop; how far that middle leaves a straight line, px; how far its
    bins leave a smooth cubic, px; the core's height, px), from the detector's core region seen in the crop (`core`,
    h x w, non-zero inside), or None when there is too little of it. The core is the detector's own shrunk text
    region: unlike the ink it holds no neighbouring line's descenders and is one piece per line, so its largest piece
    is the line."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((core > 0).astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_WIDTH] < 0.6 * w:          # not this line's own region: leave the line as it was cut
        return None
    m = lab == k
    cols = np.flatnonzero(m.any(0))
    top = m[:, cols].argmax(0)
    bot = h - 1 - m[::-1, cols].argmax(0)
    t = float(np.median(bot - top + 1))             # the core's height: about the letters' middle band
    mid = (top + bot) / 2.0
    # the middle in bins of about 1.5 core heights, a median each, so one tall letter or a gap moves nothing
    b = max(4, int(round(1.5 * t)))
    bx, by = [], []
    for i in range(int(math.ceil(w / b))):
        s = (cols >= i * b) & (cols < (i + 1) * b)
        if s.sum() >= max(2, b // 3):
            bx.append(i * b + (b - 1) / 2.0); by.append(float(np.median(mid[s])))
    if len(bx) < 4:
        return None
    bx, by = np.array(bx), np.array(by)
    by = np.concatenate([by[:1], (by[:-2] + 2 * by[1:-1] + by[2:]) / 4, by[-1:]])     # [1 2 1], ends kept
    a, c0 = np.polyfit(bx, by, 1)
    dev = float(np.abs(by - (a * bx + c0)).max())
    # a cubic through the bins: a page bends smoothly, while a middle that jumps is two lines in one box
    u = (bx - bx.mean()) / max(float(np.ptp(bx)), 1.0)
    p = np.polyfit(u, by, 3)
    rough = float(np.abs(by - np.polyval(p, u)).max())
    x = np.arange(w, dtype=np.float64)
    c = np.polyval(p, np.clip((x - bx.mean()) / max(float(np.ptp(bx)), 1.0), u[0], u[-1]))
    return c, dev, rough, t


def line_curve(core: np.ndarray, w: int, h: int):
    """The middle of a bent line, y at each x of its crop (curve_of), or None when the line does not bend: when its
    middle stays within BEND core heights (and BEND_MIN_PX) of a straight line, or does not bend smoothly."""
    r = curve_of(core, w, h)
    if r is None:
        return None
    c, dev, rough, t = r
    if dev < max(BEND * t, BEND_MIN_PX) or rough > SMOOTH * t:
        return None
    return c


def crop_curved(img: np.ndarray, q: np.ndarray, core: np.ndarray, scale) -> tuple[np.ndarray, bool]:
    """crop_quad, but a line that bends (line_curve) is cut along its curve: each column of the output is sampled
    across the line, along the curve's normal, so a bent line comes out level and its letters upright. A line that
    does not bend is crop_quad's very pixels. `core`: the detector's text map (prob > thresh) at its own size,
    `scale`: (sx, sy) from that size to the picture's. Returns (crop, whether it was cut along a curve)."""
    q = q.astype(np.float32)
    w = max(int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3]))), 1)
    h = max(int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))), 1)
    if h / w >= 1.5 or w < 8 or h < 4:
        return crop_quad(img, q), False
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    qc = (q / np.float32(scale)).astype(np.float32)
    seen = cv2.warpPerspective(core, cv2.getPerspectiveTransform(qc, dst), (w, h), flags=cv2.INTER_NEAREST)
    c = line_curve(seen, w, h)
    if c is None:
        return crop_quad(img, q), False
    top = float(c.min())
    H = max(int(round(h - (c.max() - top))), 4)     # the margins a straight line's box would have had
    d = np.gradient(c)
    L = np.sqrt(1 + d * d)
    y = np.arange(H, dtype=np.float64)[:, None] - top        # offset from the middle line, output rows
    xs = np.arange(w, dtype=np.float64)[None, :]
    sx_ = xs - y * d / L                            # along the normal (-c', 1) / |.|
    sy_ = c[None, :] + y / L
    back = cv2.getPerspectiveTransform(dst, q)       # crop -> picture
    p = np.stack([sx_.ravel(), sy_.ravel(), np.ones(sx_.size)])
    p = back.astype(np.float64) @ p
    mx = (p[0] / p[2]).reshape(H, w).astype(np.float32)
    my = (p[1] / p[2]).reshape(H, w).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), True


def ink_crop(img: np.ndarray) -> np.ndarray:
    """A line image cut to its ink with a quarter line height of margin. The detector hands the reader a tight box;
    line sets often do not (Reza2kn's lines are 48 x 640 canvases with 12-px text in one corner and salt noise, and
    read whole they measured the canvas, not the reader: 55.7 % CER against 0.04 % on clean lines)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 4]
    if not keep:
        return img
    x0, y0 = min(st[i, 0] for i in keep), min(st[i, 1] for i in keep)
    x1, y1 = max(st[i, 0] + st[i, 2] for i in keep), max(st[i, 1] + st[i, 3] for i in keep)
    pad = max(2, (y1 - y0) // 4)
    return img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]


# --------------------------------------------------------------------------------------------------------------
# Recognition

def rec_preprocess(crop: np.ndarray, width: int, stretch: float = 1.0) -> np.ndarray:
    """The crop at height 48, `stretch` times as wide as its aspect says (a reader trained on widened lines, rec.json),
    left-aligned in a batch `width` wide."""
    h, w = crop.shape[:2]
    tw = min(max(int(math.ceil(REC_H * stretch * w / max(h, 1))), 1), width)
    x = cv2.resize(crop, (tw, REC_H)).astype(np.float32)[:, :, ::-1] / 255.0
    out = np.zeros((3, REC_H, width), np.float32)
    out[:, :, :tw] = ((x - 0.5) / 0.5).transpose(2, 0, 1)
    return out


class Reading(tuple):
    """(visual text, score, weakest digit, spans the word model put in), and in .spots where each character was read."""
    spots: list = []


def ctc_decode(probs: np.ndarray, table: list[str]):
    """Greedy CTC: (text in visual order, mean score of emitted characters, weakest emitted digit or None)."""
    idx, conf = probs.argmax(1), probs.max(1)
    chars, scores, prev = [], [], -1
    for t, i in enumerate(idx):
        if i != prev and i != 0:
            chars.append(table[i]); scores.append(conf[t])
        prev = i
    # the digit check covers a separator between two digits too: a thousands sign read as ':' turned ۲٬۶۰۰٬۰۰۰ into
    # a sure ۲۶۰:۰۰۰ on PersianML (2026-11-27), the digits themselves all above 0.99
    digits = [float(scores[k]) for k, c in enumerate(chars) if c.isdecimal() or (
        c in NUM_SEPS and 0 < k < len(chars) - 1 and chars[k - 1].isdecimal() and chars[k + 1].isdecimal())]
    mean = float(np.mean(scores)) if scores else 0.0
    unk = table.index(alphabet.UNK) if alphabet.UNK in table else None
    if alphabet.UNK in chars or (unk is not None and probs[:, unk].max() >= UNK_SEEN):
        mean = min(mean, UNK_CONF)     # the reader saw something it cannot read: never a sure line, whatever the scores
    return "".join(chars), mean, min(digits) if digits else None


SIGNS = "±٪"             # signs some training fonts list but draw as nothing
SIGN_INK = 0.04         # ink a sign must stand on, in squares of the core height


def drop_bare_signs(probs: np.ndarray, crop: np.ndarray, table: list[str], width: int, px: float) -> bool:
    """Take a sign read where nothing is printed out of `probs`, in place, before anything is decoded from them.
    30 training fonts list «±» and draw nothing for it, so k6, the first reader with many such lines, writes «±» in
    wide gaps: on 87 of 4,000 generated lines with a wide gap after the label. The ink within 0.3 of the core height of the sign's place
    was at most 0.019 there and at least 0.056 under 739 printed «±» (held-out fonts, 10-30 px).
    True when a sign was taken out: a thin wide typewriter «±» in large print has as little ink there, and what the
    reader puts in its place is a guess, so the caller doubts the line's digits."""
    idx, dropped = probs.argmax(1), False
    for s in SIGNS:
        i = table.index(s) if s in table else -1
        hit = np.flatnonzero(idx == i) if i > 0 else ()
        if not len(hit):
            continue
        g = cv2.cvtColor(cv2.resize(crop, (width, REC_H)), cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        rows = m.sum(1)
        core = max(1, int((rows >= 0.25 * max(1, rows.max())).sum()))
        for run in np.split(hit, np.flatnonzero(np.diff(hit) > 1) + 1):
            c = ((run[0] + run[-1]) / 2 + 0.5) * px
            if int(m[:, max(0, int(c - 0.3 * core)):int(c + 0.3 * core) + 1].sum()) < SIGN_INK * core * core:
                probs[run, i], dropped = 0, True
    return dropped


def odd_percent(number: str) -> bool:
    """A percentage as a decimal point left out makes it: over 100, or two digits or more starting with 0 («۰.۶»
    read «۰۰۶»)."""
    v = number.translate(_DIGITS)
    return int(v) > 100 or v[0] == "0"


def cut_number(crop: np.ndarray, visual: str) -> bool:
    """Does the reading start or end with a digit (in visual order) while ink runs into that edge of the line image?
    Then the number may go on beyond the picture, cut through: «۱۹۶۵» whose ۱ touched the left border of a Reza2kn
    line was read «۹۶۵», sure (0.998), and padding the line and reading it again gave the same (2026-12-19). Only for
    a line handed in alone (read_line): the detector's boxes on a page are tight, and their digits touch the border
    without being cut (on the 100 PersianML pages the test flagged 106 lines, 27 more numbers read right). On the
    6,669 fa_printed lines it doubted 26 lines, 4 of them shown sure before, 2 of those wrong (2026-12-19)."""
    v = visual.strip()
    left, right = v[:1].isdecimal(), v[-1:].isdecimal()
    if not (left or right):
        return False
    g = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rim = max(1, g.shape[0] // 24)                    # 2 px on a 48 px line
    return bool((left and ink[:, :rim].sum() >= 2) or (right and ink[:, -rim:].sum() >= 2))


def space_gaps(crop: np.ndarray, text: str, frames: list[int], px: float, width: int) -> dict[int, float]:
    """For each space or half-space of a greedy visual reading (its index in `text`): the widest run of blank columns
    between the letters on either side, in core heights (the height of the rows holding most ink), measured on the
    line as the reader saw it (height REC_H, `width` px wide, `px` px a frame). A word gap and a letter gap after a
    non-joining letter differ here, not in the reader's scores: the reader writes a space with 0.99 in both;
    and a space set as wide as the line's others is no half-space, whatever the word list prefers."""
    return seen_gaps(cv2.cvtColor(cv2.resize(crop, (width, REC_H)), cv2.COLOR_BGR2GRAY), text, frames, px)


def seen_gaps(g: np.ndarray, text: str, frames: list[int], px: float) -> dict[int, float]:
    """space_gaps on the grey line as the reader saw it."""
    width, seps = g.shape[1], " " + alphabet.ZWNJ
    _, m = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rows = m.sum(1)
    core = max(1, int((rows >= 0.25 * max(1, rows.max())).sum()))
    blank = m.sum(0) == 0
    out = {}
    for k, c in enumerate(text):
        if c not in seps or k == 0 or k == len(text) - 1 or text[k - 1] == " " or text[k + 1] == " ":
            continue
        a, b = int((frames[k - 1] + 0.5) * px), int((frames[k + 1] + 0.5) * px)
        run = best = 0
        for x in range(max(0, a), min(width, b)):
            run = run + 1 if blank[x] else 0
            best = max(best, run)
        out[k] = best / core
    return out


NOTE_OPEN, NOTE_CLOSE = "\u207d", "\u207e"     # superscript brackets: neutral to bidi, never printed in Persian text
_NOTE = re.compile("[\u207d\u207e]([^\u207d\u207e]+)[\u207d\u207e]")


def raised_runs(crop: np.ndarray, probs: np.ndarray, table: list[str], bw: int, stretch: float = 1.0) -> list[bool]:
    """For each run of digits the greedy reading emits, in visual order: is it a raised footnote marker?

    A marker is a small digit set above the line (به۲۲, حیوانات(۱)); a number in the text sits on the baseline.
    The baseline is the row the most ink lies on; the ink components centred under the run's frames are the run's,
    and the run is raised when their median bottom is above the baseline by over 15 % of the line's height (baseline
    to the top of tall letters). On a Chahar Maqala page (letterpress, 2026-11-27) this split all 8 markers in the
    text from 13 numbers in the footnotes, page and line numbers; on four Shahnameh couplets photographed with a
    phone it found 10 of 12 markers, the misses sitting next to a full stop or bracket."""
    h, w = crop.shape[:2]
    tw = min(max(int(math.ceil(REC_H * stretch * w / max(h, 1))), 1), bw)
    stride = bw / probs.shape[0]
    idx = probs.argmax(1)
    em = [(t, table[i]) for t, i in enumerate(idx) if i != 0 and (t == 0 or i != idx[t - 1])]
    g = cv2.cvtColor(cv2.resize(crop, (tw, REC_H)), cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    base = int(ink.sum(1).argmax())
    n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    comps = [st[i] for i in range(1, n) if st[i, 4] >= 3]
    tops = sorted(c[1] for c in comps)
    tall = base - (tops[len(tops) // 10] if tops else 0)
    out, k = [], 0
    while k < len(em):
        if not em[k][1].isdecimal():
            k += 1; continue
        j = k
        while j + 1 < len(em) and em[j + 1][1].isdecimal():
            j += 1
        x0, x1 = (em[k][0] - 0.5) * stride, (em[j][0] + 1.5) * stride
        mine = [c for c in comps if x0 <= c[0] + c[2] / 2 <= x1]
        out.append(bool(mine) and float(np.median([c[1] + c[3] for c in mine])) < base - max(2.0, 0.15 * tall))
        k = j + 1
    return out


def foot(crop: np.ndarray, x: float) -> float | None:
    """How far over the line the ink at `x` (a share of the width) stands, as a share of the tall letters: as raised_runs
    reckons it. None: no ink there."""
    g = cv2.cvtColor(cv2.resize(crop, (max(1, math.ceil(REC_H * crop.shape[1] / max(crop.shape[0], 1))), REC_H)), cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    base = int(ink.sum(1).argmax())
    n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    comps = [st[i] for i in range(1, n) if st[i, 4] >= 3]
    mine = [c[1] + c[3] for c in comps if abs(c[0] + c[2] / 2 - x * g.shape[1]) <= 8]
    if not mine:
        return None
    tops = sorted(c[1] for c in comps)
    return (base - float(np.median(mine))) / max(1, base - tops[len(tops) // 10])


def mark_notes(visual: str, raised: list[bool]) -> str:
    """Wrap the raised digit runs of a visual-order reading in NOTE brackets, a bracket pair round the run with
    them ((۲) set raised). Left alone when the runs do not line up with the reading's (the word model never
    changes digits, so they do unless a run was split)."""
    runs = list(re.finditer(r"\d+", visual))
    if len(runs) != len(raised) or not any(raised):
        return visual
    out, k = [], 0
    for m, up in zip(runs, raised):
        a, b = m.span()
        if not up:
            continue
        if a > 0 and b < len(visual) and visual[a - 1] in "()" and visual[b] in "()":
            a, b = a - 1, b + 1
        out.append(visual[k:a]); out.append(NOTE_OPEN + visual[a:b].strip("()") + NOTE_CLOSE); k = b
    out.append(visual[k:])
    return "".join(out)


def take_notes(text: str) -> tuple[str, list]:
    """The reading-order text without its NOTE-bracketed markers, and (position, marker) for each."""
    notes, out, k = [], [], 0
    for m in _NOTE.finditer(text):
        out.append(text[k:m.start()]); k = m.end()
        notes.append((len("".join(out).rstrip()), m.group(1)))
    out.append(text[k:])
    clean = re.sub(r" {2,}", " ", "".join(out)).strip()
    return clean, notes


def words_put_in(visual: str, spans: list) -> set[tuple[str, int]]:
    """The words of a visual reading that overlap `spans` (put in by the word model), as (word, how many times it
    stood to the right before it). A right-to-left line reads its Persian words from the right, so the same count
    finds the very word again in the logical text, whatever the reordering did to the numbers and Latin around it."""
    from khatkhan.lexicon import _WORD, norm
    out, seen = set(), {}
    for m in reversed(list(_WORD.finditer(visual))):
        w = norm(m.group()[::-1]); n = seen.get(w, 0); seen[w] = n + 1
        if any(a < m.end() and m.start() < b for a, b in spans):
            out.add((w, n))
    return out


def spans_put_in(text: str, put: set, visual: bool = False) -> list[tuple[int, int]]:
    """Where the words of words_put_in stand in a logical (or, with visual, another visual) text."""
    from khatkhan.lexicon import _WORD, norm
    out, seen = [], {}
    ms = list(_WORD.finditer(text))
    for m in (reversed(ms) if visual else ms):
        w = norm(m.group()[::-1] if visual else m.group()); n = seen.get(w, 0); seen[w] = n + 1
        if (w, n) in put:
            out.append(m.span())
    return sorted(out)


def word_gap(crop: np.ndarray) -> int | None:
    """A blank column run in the middle half at least a fifth of the line height wide: splitting at any blank column
    cut inside words, and once inside a number (2020 read as 20 20)."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    blank = (g < np.median(g) - 40).sum(0) == 0
    ink = np.flatnonzero(~blank)
    if ink.size == 0:
        return None
    first, last = ink[0], ink[-1]
    best, x, hi = None, w // 4, 3 * w // 4
    while x < hi:
        if not blank[x]:
            x += 1; continue
        y = x
        while y < hi and blank[y]:
            y += 1
        if y - x >= max(3, h // 5) and x > first and y <= last:
            mid = (x + y) // 2
            if best is None or abs(mid - w // 2) < abs(best - w // 2):
                best = mid
        x = y
    return best


# A line set narrow holds nearly as many characters as the reader has steps (one every 8 px at height 48), and letters
# get lost («ایران» read «اران»): a line on which DENSE of the steps or more name a character, with hardly a blank step
# left between them, is read again drawn DENSE_WIDE times as wide, and that second reading stands.
# Chosen on no test set (2026-12-24): 1,155 generated lines in the training fonts, each squeezed to 1, 0.85, 0.7
# or 0.6 of its width, 9.9 -> 4.9 wrong characters in 100 (317 lines better, 9 worse; half of them read twice); 464 real
# book lines squeezed to 0.8 and 0.65, 6.8 -> 4.8 (112 better, 12 worse); 905 book lines as printed 3.05 -> 3.05 (1.4 %
# read twice). On less dense real lines the wider reading is the worse one (3.05 -> 3.91 with every line widened), and
# 1.5 times as wide costs more there than it gains (6.23). Characters emitted a step tell less than blank steps do:
# a line that lost its letters shows few characters, but no blanks.
DENSE, DENSE_WIDE = 0.85, 1.25


def density(idx: np.ndarray, steps: float) -> float:
    """The share of the reader's steps across the line that name a character (not the blank). idx: each step's winner."""
    return int((idx != 0).sum()) / max(steps, 1.0)


def number_marks(visual: str) -> str:
    """The digits of a reading by value, with the signs standing between two digits: what its numbers are."""
    return "".join(str(int(c)) if c.isdecimal() else c for k, c in enumerate(visual) if c.isdecimal() or (
        c in NUM_SEPS and 0 < k < len(visual) - 1 and visual[k - 1].isdecimal() and visual[k + 1].isdecimal()))


def second_reading(first: tuple, wide: tuple) -> tuple:
    """A dense line's reading: the second, wider one. Where the two differ in their numbers, neither number is known:
    the line's weakest digit becomes NUM_DOUBT so that it is flagged, never one number silently put for the other."""
    if number_marks(first[0]) != number_marks(wide[0]):
        best = Reading(wide[:2] + (NUM_DOUBT if wide[2] is None else min(wide[2], NUM_DOUBT),) + wide[3:])
        best.spots = getattr(wide, "spots", [])
        return best
    return wide


class Reader:
    def __init__(self, model_dir: Path | str | None = None, det: Path | str | None = None, fold: bool = True,
                 det_min_long: int = 0, lexicon: Path | str | None = None, det_rules: bool = False,
                 words: Path | str | None = None, threads: int = 0,
                 notes: bool = False, split_rules: bool | None = None, det_trim: bool = True,
                 columns: bool = True, level: bool = True, tables: bool = False, nastaliq: bool | None = None,
                 edge: bool = True, curved: bool = True, kafgaf: bool = True, checks: bool = True,
                 nastaliq_model: Path | str | None = None, det_strip: tuple[int, int] | None = None,
                 ruled: bool = True, shade: bool = True, dense: bool = True, numbers: Path | str | bool | None = None, sheet: bool = True, page_numbers: bool = True):
        import onnxruntime as ort
        # a number in the first or last row that the line finder missed (khatkhan/pagenum.py)
        self.page_numbers = page_numbers
        # the fold of an open book looked for in the picture too (fold_shades), where the lines alone do not
        # show two facing pages
        self.shade = shade
        # detection in strips of about S rows of the detector's input, each run with O rows more above and below (for
        # the browser's memory). None: the whole page in one run, as before
        self.det_strip = det_strip
        # cut a bent line along its curve (crop_curved). On by default: on pages bent on purpose the bent
        # lines lost 21 % of their characters instead of 51 % (pages not tuned on), while on PersianML, fa_printed and
        # the held-out books bench.score and bench.heldout read the same or better (2026-12-18)
        self.curved = curved
        # the number checks (cut_number, PERCENT): a number they doubt makes its line's weakest digit NUM_DOUBT
        self.checks = checks
        self._core = None                          # (detector's text map, (sx, sy), page shape) of the last page searched
        self.split_rules = split_rules
        # leave out a strip of the facing page at the left or right border (edge_cuts); after read_page, `edges` holds
        # the (left, right) cuts in the picture's x, None where there was none
        self.edge = edge
        self.edges = (None, None)
        # a photographed page put flat (khatkhan/flat.py): after read_page, `flat` holds the map from the photo to
        # the sheet, None for a page that is flat already; the lines are ordered on the sheet (Line.sheet), and a cut strip
        # of the facing page that edge_cuts did not see is left out and told in `edges`
        self.sheet = sheet
        self.flat = None
        self.columns = columns
        # printed rules (khatkhan/rules.py): a line is cut where a column rule crosses it, a ruled box
        # is read as one block, and a rule across the columns ends a section. Not on dense pages, which have their
        # own cuts (split_at_rules). After read_page, `rules` holds what was found, in the turned-level page's coordinates
        self.ruled = ruled
        self.rules = None
        self.level = level                         # order the lines as they would stand on the page turned straight
        d = Path(model_dir) if model_dir else models.folder()
        if (d / "inference.yml").exists():
            onnx_path, chars = d / "inference.onnx", alphabet.stock_chars(d)
        else:
            onnx_path, chars = d / "rec.onnx", (d / "rec.dict.txt").read_text(encoding="utf-8").split("\n")
        self.table = ["<blank>"] + chars + [" "]
        # rec.json, when the folder has one (train/export.py): the reader was trained on lines drawn `stretch` times
        # as wide as they are, so each line is widened the same way here. Its step width (pool) needs nothing: the
        # code below takes the steps the model returns, not W/8 (the Nastaliq reader steps every 4 px).
        meta = json.loads((d / "rec.json").read_text()) if (d / "rec.json").exists() else {}
        self.stretch = float(meta.get("stretch", 1.0))
        self.dense = DENSE if dense else 0         # 0: no second reading of dense lines (recognize)
        self.read_lines = self.read_twice = 0      # lines read, and those of them read twice
        # the small number reader (khatkhan/numbers.py): a second reading of each page's numbers, and its raised footnote
        # numbers into Line.raised. None: when the model's folder has one; False: never
        second = d / "numbers.onnx" if numbers is None or numbers is True else numbers
        self.numbers = None
        if second and (numbers is not None or Path(second).exists()):
            from khatkhan.numbers import Numbers
            self.numbers = Numbers(second, threads or 4)
        # take raised footnote markers out of the text into Line.notes: for books. Off by default: on PersianML's
        # everyday pages it took 35 more numbers out of the text than it should ("بلاک 9" -> "بلاک", digits in
        # boxes and small print read as raised) for 0.1 points of word accuracy lost (k3n against k3g, 2026-11-27)
        self.notes = notes
        opts = ort.SessionOptions(); opts.log_severity_level = 3
        opts.intra_op_num_threads = threads        # 0: one per core; 1 when many processes read side by side
        self.rec = ort.InferenceSession(str(onnx_path), opts, providers=providers())
        # PP-OCRv6 small (Apache-2.0, 9.9 MB, PaddlePaddle/PP-OCRv6_small_det_onnx): on the 75 printed PersianML pages
        # it found the lines for 64.0 % of words read right with k1, against 59.5 % with PP-OCRv5 mobile (2026-11-27)
        # A release folder carries its own detector in det/; otherwise the one in KHATKHAN_DATA.
        own = d / "det" / "inference.onnx"
        self.det_path = Path(det) if det else own if own.exists() else \
            paths.sub("models", "det", "PP-OCRv6_small_det", "inference.onnx")
        self._det = None
        from khatkhan.lexicon import Lexicon
        lx = Path(lexicon) if lexicon else d / "lexicon.txt.gz"
        self.lexicon = Lexicon(lx) if lx.exists() else None
        self.fold = fold
        self.det_min_long = det_min_long
        self.det_rules = det_rules
        self.det_trim = det_trim
        # the Persian word model (khatkhan/words.py): a replaced word stays flagged
        # On by default when the folder has the counts: words right 72.7 -> 77.3 % on 5,169 Reza2kn lines it was not
        # tuned on, 65.9 -> 69.6 % on the printed PersianML pages, 67.2 -> 72.2 % on the official ones (2026-11-27).
        self.words = None
        wp = Path(words) if words else d / "words.tsv.gz"
        if wp.exists():
            from khatkhan.words import Words
            self.words = Words(wp, self.table)
        # Virastar (khatkhan/virastar.py), when the folder has its counts: chooses among the image's spellings by word
        # context, in place of the word model; a changed word stays flagged. Words right with k5b on the Sur-e
        # Esrafil test 81.8 -> 83.1 %, on held-out Reza2kn lines 80.3 -> 81.7 % (2026-12-08)
        self.virastar = None
        vp = d / "ngrams.npz"
        if self.words is not None and vp.exists():
            from khatkhan.virastar import Ngrams
            self.virastar = Ngrams(vp)
        # the ک/گ chooser (khatkhan/kafgaf.py): proposes گ where old print set it without its stroke, in
        # Line.edition, every changed word flagged; Line.text stays as printed (decided 2026-12-08). On by default and
        # shown in the outputs (decided 2026-12-18); quietly off without a word list.
        # With Virastar's counts it also takes their veto.
        self.kafgaf = None
        if kafgaf and wp.exists():
            from khatkhan.kafgaf import KafGaf
            self.kafgaf = KafGaf(self.words.count if self.words is not None else wp, self.virastar)
        # tables found from their rules or their gaps and read cell by cell (khatkhan/tables.py, no model). After read_page,
        # `tables` holds the page's tables and `cell_of` the (table, cell) of each line it returned, or None.
        self.find_tables = tables
        self.tables, self.cell_of = [], []
        # Nastaliq lines found and kept out of the typed text (khatkhan/script.py): k5c reads them badly yet sure. On by
        # default when the finder's weights are there: it lost nothing on bench.score (PersianML, fa_printed) or
        # bench.heldout (2026-12-18). nastaliq=True insists on it, False turns it off.
        from khatkhan.script import finder_path
        self._finder_path = finder_path(d)
        if nastaliq and not self._finder_path.exists():
            raise FileNotFoundError(f"no Nastaliq finder at {self._finder_path}")
        self.nastaliq = self._finder_path.exists() if nastaliq is None else nastaliq
        self._finder = None
        # the Nastaliq reader: a second reader file (rec.onnx, rec.dict.txt, rec.json: a step every 4 px,
        # lines widened 1.5 times) that reads the lines the finder marks, in place of keeping them only as pictures.
        # Off unless its folder is given. Such a line stays unsure as a whole (Line.nastaliq), and document.keep_readable
        # keeps the picture when the Nastaliq reader's own score says the reading is hopeless (2026-12-19).
        self._nr = None
        if nastaliq_model:
            if not self.nastaliq:
                raise ValueError("the Nastaliq reader needs the Nastaliq finder")
            self._nr = Reader(nastaliq_model, det=self.det_path, fold=fold, threads=threads, nastaliq=False, edge=False,
                              columns=False, level=False, kafgaf=False, checks=checks)
            self._nr.dense = 0                     # it steps every 4 px: no line is dense for it
            if self._nr.table != self.table:
                raise ValueError(f"{nastaliq_model}: its letter list is not the main reader's")
            # the word model of the main folder reads the same letter list (NASTALIQ_WORDS)
            self._nr.lexicon = self.lexicon
            self._nr.words = self.words if NASTALIQ_WORDS else None
            self._nr.virastar = None
        n = self.rec.get_outputs()[0].shape[-1]
        if isinstance(n, int) and n != len(self.table):
            raise ValueError(f"{onnx_path}: {n} classes, but its letter list makes {len(self.table)}")

    def detect(self, img: np.ndarray) -> list[np.ndarray]:
        import onnxruntime as ort
        if self._det is None:
            opts = ort.SessionOptions(); opts.log_severity_level = 3
            self._det = ort.InferenceSession(str(self.det_path), opts, providers=providers())
            # a detector from a stock folder brings its own thresholds (PP-OCRv6: 0.2 / 0.45 / 1.4)
            y = self.det_path.parent / "inference.yml"
            self._det_pp = {}
            if self.det_path.name == "inference.onnx" and y.exists():
                import yaml
                pp = yaml.safe_load(open(y, encoding="utf-8"))["PostProcess"]
                self._det_pp = dict(thresh=pp["thresh"], box_thresh=pp["box_thresh"], unclip=pp["unclip_ratio"])
        x, sx, sy = det_preprocess(remove_rules(img) if self.det_rules else img, min_long=self.det_min_long)
        prob = det_run(self._det, x, self.det_strip)
        if self.curved:
            self._core = ((prob > self._det_pp.get("thresh", DET_THRESH)).astype(np.uint8), (sx, sy), img.shape[:2])
        return db_postprocess(prob, sx, sy, img.shape[:2], **self._det_pp, trim=self.det_trim)

    def recognize(self, crops: list[np.ndarray]) -> list[tuple]:
        """(visual-order reading, score, weakest digit, spans the word model put in). A line set densely (`density`
        of its first reading at DENSE or over) is read a second time, drawn DENSE_WIDE times as wide."""
        out, dense = self._recognize(crops, self.stretch)
        again = [i for i, d in enumerate(dense) if d >= self.dense] if self.dense else []
        self.read_lines += len(crops); self.read_twice += len(again)
        if again:
            wide, _ = self._recognize([crops[i] for i in again], self.stretch * DENSE_WIDE)
            for i, w in zip(again, wide):
                out[i] = second_reading(out[i], w)
        return out

    def _recognize(self, crops: list[np.ndarray], stretch: float) -> tuple[list[tuple], list[float]]:
        """The readings as `recognize` gives them, each line drawn `stretch` times as wide, and each line's `density`;
        batched by aspect so padding stays small."""
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / max(crops[i].shape[0], 1))
        out: list = [("", 0.0, None, [])] * len(crops)
        dense = [0.0] * len(crops)
        name = self.rec.get_inputs()[0].name
        for s in range(0, len(order), REC_BATCH):
            chunk = order[s:s + REC_BATCH]
            widest = max(crops[i].shape[1] / max(crops[i].shape[0], 1) for i in chunk)
            bw = int(np.clip(math.ceil(REC_H * stretch * widest / 8) * 8, 16, round(REC_MAX_W * stretch)))
            probs = self.rec.run(None, {name: np.stack([rec_preprocess(crops[i], bw, stretch) for i in chunk])})[0]
            for k, i in enumerate(chunk):
                tw = min(max(int(math.ceil(REC_H * stretch * crops[i].shape[1] / max(crops[i].shape[0], 1))), 1), bw)
                dropped = drop_bare_signs(probs[k], crops[i], self.table, tw, bw / probs.shape[1])
                dense[i] = density(probs[k].argmax(1), tw / (bw / probs.shape[1]))
                out[i] = ctc_decode(probs[k], self.table) + ([],)
                if dropped and self.checks and out[i][2] is not None:
                    out[i] = out[i][:2] + (min(out[i][2], NUM_DOUBT),) + out[i][3:]
                if self.words is not None and out[i][0]:
                    idx = probs[k].argmax(1)
                    frames = [t for t in range(len(idx)) if idx[t] != 0 and (t == 0 or idx[t] != idx[t - 1])]
                    if self.virastar is not None:
                        from khatkhan.virastar import choose
                        text, changed = choose(self.virastar, self.words, probs[k], out[i][0], want_visual=True)
                    else:
                        gaps = (lambda c=crops[i], t=out[i][0], f=frames, px=bw / probs.shape[1], w=tw:
                                space_gaps(c, t, f, px, w))
                        text, changed = self.words.fix(probs[k], out[i][0], frames, gaps)
                    out[i] = (text,) + tuple(out[i][1:3]) + (changed,)
                if self.notes and out[i][0]:
                    up = raised_runs(crops[i], probs[k], self.table, bw, stretch)
                    t = mark_notes(out[i][0], up)
                    if t != out[i][0] and out[i][3]:    # the brackets moved the letters: find the same words again
                        put = words_put_in(out[i][0], out[i][3])
                        out[i] = (t,) + tuple(out[i][1:3]) + (spans_put_in(t, put, visual=True),)
                    else:
                        out[i] = (t,) + tuple(out[i][1:])
                out[i] = Reading(out[i])
                out[i].spots = self._spots(probs[k], bw, tw)
        return out, dense

    def _spots(self, probs: np.ndarray, bw: int, tw: int) -> list[tuple[str, float]]:
        idx = probs.argmax(1)
        return [(self.table[i], float((t + 0.5) * bw / len(idx) / tw)) for t, i in enumerate(idx) if i and (t == 0 or i != idx[t - 1])]

    def read_long(self, crop, first=None, depth=0):
        first = first or self.recognize([crop])[0]
        aspect = crop.shape[1] / max(crop.shape[0], 1)
        if depth > 2 or aspect <= LONG_SOFT or (aspect <= LONG_HARD and first[1] >= LONG_OK):
            return first
        x = word_gap(crop)
        if x is None:
            return first
        a, b = self.read_long(crop[:, :x], depth=depth + 1), self.read_long(crop[:, x:], depth=depth + 1)
        ds = [v for v in (a[2], b[2]) if v is not None]
        left, right = a[0].strip(), b[0].strip()        # the spans move with the text
        sa = -(len(a[0]) - len(a[0].lstrip()))
        sb = (len(left) + 1 if left else 0) - (len(b[0]) - len(b[0].lstrip()))
        put = [(s + sa, e + sa) for s, e in a[3]] + [(s + sb, e + sb) for s, e in b[3]]
        joined = Reading(((left + " " + right).strip(), min(a[1], b[1]), min(ds) if ds else None, put))
        w = crop.shape[1]
        joined.spots = [(c, at * x / w) for c, at in getattr(a, "spots", [])] + [(c, (x + at * (w - x)) / w) for c, at in getattr(b, "spots", [])]
        return joined if joined[1] > first[1] else first

    def _unsure(self, text: str, fixed: list) -> list:
        """fixed: the spans of words the word model put in place of the reading; never shown as sure. Only those very
        words: one set for the whole Reader flagged every copy of a word once fixed (46 of 175 words on a newspaper
        clipping, 2026-12-14)."""
        spans = (self.lexicon.unsure(text) if self.lexicon else []) + list(fixed)
        spans += [m.span() for m in re.finditer(alphabet.UNK + "+", text)]
        return sorted(set(spans))

    def _line(self, box, visual, conf, digit, put, quad=None) -> Line:
        if self.checks and DEGREE.search(visual):
            visual = DEGREE.sub("٬", visual)
            digit = NUM_DOUBT if digit is None else min(digit, NUM_DOUBT)
        t, notes = take_notes(self._finish(visual))
        fixed = spans_put_in(t, words_put_in(visual, put)) if put else []
        if self.checks and digit is not None and (SPLIT.search(t) or any(odd_percent(m.group(1) or m.group(2)) for m in PERCENT.finditer(t))):
            digit = min(digit, NUM_DOUBT)
        l = Line(box, t, conf, digit, quad, self._unsure(t, fixed), notes, fixed)
        if self.kafgaf is not None:
            ed, sp = self.kafgaf.propose(t)
            if sp:
                l.edition, l.proposed, l.unsure = ed, sp, sorted(set(l.unsure) | set(sp))
        return l

    def _finish(self, visual: str) -> str:
        t = bidi.reading(visual)
        return t.translate(FOLD) if self.fold else t

    def read_line(self, img: np.ndarray, tight: bool = False) -> Line:
        crop = img if tight else ink_crop(img)
        first = self.read_long(crop)
        if self.checks and first[2] is not None and cut_number(crop, first[0]):
            first = first[:2] + (min(first[2], NUM_DOUBT),) + first[3:]
        l = self._line((0.0, 0.0, float(crop.shape[1]), float(crop.shape[0])), *first)
        if self.nastaliq:
            self.mark_nastaliq([l], [crop])
        return l

    def mark_nastaliq(self, lines: list, crops: list):
        """Mark the Nastaliq lines among a page's lines (their crops as read): Line.nastaliq, and the score capped at
        NASTALIQ_CONF so that every later step shows the line as unsure; with the Nastaliq reader, read them again."""
        from khatkhan import script
        if self._finder is None:
            self._finder = script.Finder(self._finder_path)
        if not lines:
            return
        pa = np.array([self._finder.judge(c) for c in crops], np.float32).reshape(-1, 2)
        for l, f in zip(lines, script.vote(pa[:, 0], pa[:, 1], [l.text for l in lines], [l.conf for l in lines])):
            if f:
                l.nastaliq, l.conf = True, min(l.conf, NASTALIQ_CONF)
        if self._nr is not None:
            self.read_nastaliq(lines, crops)

    def read_nastaliq(self, lines: list, crops: list):
        """Read the lines marked Nastaliq again with the Nastaliq reader, in place: its text, every word unsure, its
        score in nread and the line's score still capped at NASTALIQ_CONF."""
        which = [k for k, l in enumerate(lines) if l.nastaliq]
        if not which:
            return
        unknown = [0, 0, 0]         # characters in words not in the word list, characters, words
        done = []
        for k, first in self._nastaliq_readings(which, crops, unknown):
            done.append(k)
            old = lines[k]
            l = self._line(old.box, *first, quad=old.quad)
            # the same Line changed in place: read_page keys its table cells by the object
            for f in ("text", "weakest_digit", "notes", "fixed", "edition", "proposed"):
                setattr(old, f, getattr(l, f))
            old.spots = getattr(first, "spots", [])
            old.nread, old.conf = float(l.conf), min(l.conf, NASTALIQ_CONF)
            old.unsure = sorted(set(l.unsure) | {m.span() for m in re.finditer(r"\S+", l.text)})
            if self.lexicon is not None:
                ws = l.text.split()
                unknown[0] += sum(b - a for a, b in self.lexicon.unsure(l.text))
                unknown[1] += sum(map(len, ws)); unknown[2] += len(ws)
        # Lithographed handwriting (a newspaper of 1907) is Nastaliq to the finder, and the Nastaliq reader reads it with
        # scores like print's (median 0.82) but mostly into non-words. Taken together, a page's Nastaliq readings say
        # which it is: on the dev pages (IranNastaliq 2.001, Gulzar) the share of characters in words outside the word
        # list was at most 0.24 a page and 0.39 over any 4 lines (260 pieces); mixed dev pages at most 0.28
        if gibberish(unknown):
            for k in done:
                lines[k].nread = min(lines[k].nread, NASTALIQ_CONF)

    def _nastaliq_readings(self, which, crops, unknown):
        """(line, first reading) for the lines in `which`, GIBBERISH_CHUNK at a time; it stops early once the readings so
        far are mostly non-words over GIBBERISH_SURE words: the rest keep the first reader's text and stay pictures (a
        lithographed page took 1.6 times as long when every line was read twice)."""
        for s in range(0, len(which), GIBBERISH_CHUNK):
            if unknown[2] >= GIBBERISH_SURE and gibberish(unknown):
                return
            part = which[s:s + GIBBERISH_CHUNK]
            for k, first in zip(part, self._nr.recognize([crops[k] for k in part])):
                yield k, self._nr.read_long(crops[k], first)

    def second_numbers(self, img: np.ndarray, lines: list, crops: list, back=None):
        """The number reader's word on each line's numbers (Line.weakest_digit) and its raised ones (Line.raised), in place.
        Nastaliq lines are left out: it has never seen one."""
        from khatkhan import numbers as N
        from khatkhan.document import DIGIT_CONF
        some = [k for k, l in enumerate(lines) if not l.nastaliq]
        got = self.numbers.read([crop_quad(img, N.taller(lines[k].quad if back is None else move(lines[k].quad, back))) for k in some])
        for k, (tokens, low, notes) in zip(some, got):
            l = lines[k]
            if l.weakest_digit is None and (gone := N.lost(l.text, tokens, low)):
                l.unsure = sorted({*map(tuple, l.unsure), *gone})
            l.weakest_digit = N.weigh(bidi.reading(l.text), l.weakest_digit, tokens, low, DIGIT_CONF, NUM_DOUBT)
            if any(s >= N.BOTH for _, _, s in notes) or re.search(r"[^\W\d_][»)\]]?\(?\d{1,3}\)?(?!\d)", l.text):
                new, l.raised, cuts = N.marks(notes, self.places(crops[k]), l.text, lambda x: foot(crops[k], x))
                if cuts:
                    if not l.edition:           # the edition is a text of its own: such a line keeps its digits
                        l.text = new
                        l.fixed, l.notes = N.shifted(l.fixed, cuts), []
                        l.unsure = self._unsure(new, l.fixed)       # «شد۴» was doubted for its digit; «شد» is a word
                        if not any(c.isdecimal() for c in new):
                            l.weakest_digit = None
                    else:
                        l.raised = []
        N.repeated(lines)

    def _missed_numbers(self, img, ink, lines: list, back) -> list:
        """[(Line, the lines it stands for)]: page numbers the line finder missed, or cut so close that nothing could be
        read in them («۵» alone: «ه» at 0.15); khatkhan/pagenum.py. ink and lines are those of the page turned
        straight; back: from there to the picture."""
        if not self.page_numbers or len(lines) < 4 or ink is None:
            return []

        hs = sorted(l.box[3] - l.box[1] for l in lines)
        out, mh = [], max(4.0, hs[len(hs) // 2])
        vain = [l for l in lines if l.conf < 0.6 and l.box[2] - l.box[0] < 3 * mh]
        lines = [l for l in lines if not any(l is v for v in vain)]
        if len(lines) < 4:
            return []

        def taken(b):           # in a read line's own quadrangle, and print in the finder's map: one of the two alone says little
            # (a bent line's quadrangle holds what stands over it, and the map has the places that were too weak for a line)
            x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if any(not l.bent and pagenum.sign_of(b, np.float64(l.quad)) for l in lines):       # (a bent line's quadrangle is no measure of its type)
                return True
            if not any(cv2.pointPolygonTest(np.float32(l.quad), (x, y), False) >= 0 for l in lines):
                return False
            if self._core is None or self._core[2] != img.shape[:2]:
                return True
            q = np.float32([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
            x0, y0, x1, y1 = _bounds((q if back is None else move(q, back)) / np.float32(self._core[1]))
            c = self._core[0][max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
            return c.size == 0 or float(c.mean()) >= 0.2
        for b in pagenum.find(ink, [(l.box, l.text) for l in lines], mh, taken):
            quads = [pagenum.quad(b, p) for p in pagenum.PADS]
            got = self.recognize([crop_quad(img, q if back is None else move(q, back)) for q in quads])
            ls = [self._line(tuple(map(float, _bounds(q))), *g, quad=q) for q, g in zip(quads, got)]
            k = pagenum.vote([(l.text, l.conf, l.weakest_digit) for l in ls])
            if k is not None:
                l = ls[k]
                l.won = True
                # never shown as sure: of «۲۴۹» with its 9 in shadow all that is seen reads «۲۴»
                l.unsure, l.weakest_digit, l.spots = [(0, len(l.text))], min(l.weakest_digit, NUM_DOUBT), getattr(got[k], "spots", [])
                out.append((l, [o for o in vain if b[0] < (o.box[0] + o.box[2]) / 2 < b[2] and b[1] < (o.box[1] + o.box[3]) / 2 < b[3]]))
        return out

    def places(self, crop: np.ndarray) -> list[tuple[str, float]]:
        """(character, its middle as a share of the width) as the reader emits them, left to right."""
        w = max(1, math.ceil(REC_H * self.stretch * crop.shape[1] / max(crop.shape[0], 1))); bw = max(16, -(-w // 8) * 8)
        idx = self.rec.run(None, {self.rec.get_inputs()[0].name: rec_preprocess(crop, bw, self.stretch)[None]})[0][0].argmax(1)
        return [(self.table[i], (t + 0.5) * bw / len(idx) / w) for t, i in enumerate(idx) if i and (t == 0 or i != idx[t - 1])]

    def read_page(self, img: np.ndarray) -> list[Line]:
        quads = self.detect(img)
        # a photographed page: its map, and the facing page's strip as the lines on the sheet show it (khatkhan/flat.py). It
        # looks first, at the whole strip; edge_cuts sees upright strips only, and what it left of a slanted one was typed
        self.flat, strip = None, (None, None)
        if self.sheet and self._core is not None and self._core[2] == img.shape[:2]:
            from khatkhan import flat as FL
            self.flat, keep, strip = FL.find(img, quads, *self._core[:2])
            drop = {id(q) for q, k in zip(quads, keep) if not k}
        self.edges = edge_cuts(quads, img) if self.edge and (self.flat is None or strip == (None, None)) else (None, None)
        if self.edges != (None, None):
            left, right = self.edges
            mid = lambda q: (q[:, 0].min() + q[:, 0].max()) / 2
            quads = [q for q in quads if (left is None or mid(q) > left) and (right is None or mid(q) < right)]
            if self.flat is not None:
                self.flat, _, _ = FL.find(img, quads, *self._core[:2])
        if strip != (None, None):
            quads = [q for q in quads if id(q) not in drop]
            self.edges = tuple(a if b is None else b for a, b in zip(self.edges, strip))
        # A turned page is put straight for everything that looks at positions: the boxes and the ink are turned, the
        # page is not searched again and the lines are still cut from the picture as given, each along its own box
        turn = page_angle(quads) if self.level else 0.0
        back, size = None, (img.shape[1], img.shape[0])
        if abs(turn) >= MIN_TURN:
            m, size = turn_matrix(img.shape, turn)
            back = cv2.invertAffineTransform(m)
            quads = [move(q, m) for q in quads]
        # None: only on dense pages (newspapers), where lines of neighbouring columns get joined
        boxes = [_Box(np.asarray(q)) for q in quads]
        hs = sorted(b.box[3] - b.box[1] for b in boxes) or [0]
        mh = max(4.0, hs[len(hs) // 2])
        dense = len(quads) >= 4 and (self.split_rules or (self.split_rules is None and newspaper_like([b.box for b in boxes], mh)))
        ink = page_ink(img) if len(quads) >= 4 else None             # with fewer lines nothing below looks at it
        if back is not None and ink is not None:
            ink = cv2.warpAffine(ink, m, size, flags=cv2.INTER_NEAREST)
        if dense:
            quads = split_at_rules(quads, rule_pieces(ink, mh), mh, ink)
            quads = cut_at_neighbours(ink, quads, mh)
        def upright():          # the page in grey, put straight
            f = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            return f if back is None else cv2.warpAffine(f, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = rl = self.rules = None
        if self.ruled and not dense and len(quads) >= 4:
            from khatkhan import rules as RU
            g = upright()
            rl = RU.find(g, quads, mh)
            # a scanner's streak down the whole page is a long thin stroke too, and cut every line it ran through (a
            # generated gazette page: 60 lines became 85); a column rule has clean paper on both sides (0.95-1.0 of
            # its length on the pages looked at, the streak 0.2)
            rl.v = [r for r in rl.v if RU.beside(ink, r, mh, quads) >= RU.GUTTER]
        # tables are looked for on the page put straight, and moved back with the lines at the end. Until 2026-12-23 a
        # turned page was not searched at all: most phone photos of a table came out as loose lines
        self.tables, self.cell_of, owner = [], [], [None] * len(quads)
        if self.find_tables:
            from khatkhan import tables as T
            if back is None or T.TURNED:
                if g is None:
                    g = upright()
                self.tables = T.find_tables(g, quads)
                quads, owner = T.cut_lines(quads, self.tables, g)
        if rl:
            rl = self.rules = RU.without(rl, self.tables)
            free = [n for n, o in enumerate(owner) if o is None]
            cut = RU.cut([quads[n] for n in free], rl, mh)
            if len(cut) != len(free):
                quads = [q for q, o in zip(quads, owner) if o is not None] + cut
                owner = [o for o in owner if o is not None] + [None] * len(cut)
        if not dense and self.columns and len(quads) >= 4:
            # a table's aligned gaps look like a gutter: its lines were cut at its cells already
            free = [n for n, o in enumerate(owner) if o is None]
            cut = cut_joined_columns(ink, [quads[n] for n in free], weak=self.ruled)
            if len(cut) != len(free):
                quads = [q for q, o in zip(quads, owner) if o is not None] + cut
                owner = [o for o in owner if o is not None] + [None] * len(cut)
        # columns set close together (khatkhan/columns.py): the gutters that many rows show together, and the
        # lines still joined over them cut
        close = []
        if self.columns and len(quads) >= 4:
            from khatkhan import columns as CO
            free = [n for n, o in enumerate(owner) if o is None]
            cut, close = CO.split(ink, [quads[n] for n in free])
            if len(cut) != len(free):
                quads = [q for q, o in zip(quads, owner) if o is not None] + cut
                owner = [o for o in owner if o is not None] + [None] * len(cut)
        # the text map only if it came from a picture of this size (a caller may hand in boxes of its own)
        if self.curved and self._core is not None and self._core[2] == img.shape[:2]:
            cut = [crop_curved(img, q if back is None else move(q, back), *self._core[:2]) for q in quads]
            crops, bent = [c for c, _ in cut], [b for _, b in cut]
        else:
            crops = [crop_quad(img, q if back is None else move(q, back)) for q in quads]
            bent = [False] * len(quads)
        out, cell, kept = [], {}, []
        for q, c, o, b, first in zip(quads, crops, owner, bent, self.recognize(crops) if crops else []):
            got = self.read_long(c, first)
            l = self._line(tuple(map(float, _bounds(q))), *got, quad=q)
            l.spots = getattr(got, "spots", [])
            l.bent = b
            # a lone dash was read as «۰» on 4 of the first 14 (2026-12-23); its shape says what it is, so the text
            # is a dash, and marked as unsure
            if o and self.tables[o[0]].cells[o[1]].dash and not set(l.text.strip()) <= set("-–—ـ"):
                l.text, l.unsure, l.weakest_digit, l.notes, l.fixed = "-", [(0, 1)], None, [], []
            if l.text.strip():
                out.append(l); cell[id(l)] = o; kept.append(c)
        if self.nastaliq:
            self.mark_nastaliq(out, kept)
        if self.numbers is not None:
            self.second_numbers(img, out, kept, back)
        won = self._missed_numbers(img, ink, [l for l in out if cell[id(l)] is None], back)
        if won and self.flat is not None:
            # on the sheet put flat the facing page's number stands beside the paper: not this page's
            FL.lay_lines(self.flat, [l for l, _ in won], *self._core[:2], back)
            won = [(l, v) for l, v in won if -mh < (l.sheet[0] + l.sheet[2]) / 2 < self.flat.shape[1] + mh]
        out = [q for q in out if not any(q is o for _, vain in won for o in vain)]
        rules = vertical_rules(ink, out)
        if self.columns:
            low = keystone([l.quad for l in out], mh) if self.level and self.flat is None else None
            flat, frl = {id(l): l.box if low is None else flat_box(l.quad, low) for l in out}, rl
            if low is not None and rl:
                from khatkhan import rules as RU
                frl = RU.flattened(rl, low)
            # (a keystone moves the boxes up and down only, so the picture's x is the boxes' x)
            shades = fold_shades(g if g is not None else upright()) if self.shade and not dense and len(out) >= 2 and self.flat is None else None
            if self.flat is not None:
                FL.lay_lines(self.flat, out, *self._core[:2], back)
                flat = {id(l): l.sheet for l in out}
                frl, rules = FL.lay_rules(self.flat, rl, rules, size[1], back)
                size = self.flat.shape[::-1]
            out = reading_order(out, box=lambda l: flat[id(l)], rules=rules, width=size[0], text=lambda l: l.text, ruled=frl,
                                shades=shades, close=close)
        else:
            out = reading_order(out, rules=rules, narrow=False)
        if self.tables:
            self.tables, own = T.drop_forms(self.tables, out, [cell[id(l)] for l in out])
            out, self.cell_of = T.in_table_order(out, own, self.tables)
        else:
            self.cell_of = [None] * len(out)
        for l, _ in won:
            i = pagenum.slot([q.sheet or q.box for q in out], l.sheet or l.box)
            out.insert(i, l); self.cell_of.insert(i, None)
        if back is not None:
            h, w = img.shape[:2]
            for l in out:                                       # back to where the line stands in the picture
                l.quad = np.clip(move(l.quad, back), 0, [w - 1, h - 1]).astype(np.float32)
                l.box = tuple(map(float, _bounds(l.quad)))
            for t in self.tables:
                for c in [t, *t.cells]:
                    c.quad = np.float32(move(c.quad, back)); c.box = tuple(map(float, _bounds(c.quad)))
        return out


MIN_TURN = 0.5       # degrees: below this a line of a page's width rises by less than its own height

# The facing page's edge. A scan or photo of a bound page often shows a strip of the next page at the left
# or right border; its lines run into the border and were read as junk (a newspaper of 1978: 12-100 lines a page; Sur-e
# Esrafil 1909: 8-16). Such a strip is told by its lines alone: at least EDGE_TOUCH of them clipped at the border, down
# EDGE_SPAN of the page's height, and beginning, at the median, within EDGE_STRIP of the page's width from the border.
# Their inner ends are the facing page's margin, straight even where the page curls, so the cut goes EDGE_GAP line
# heights inside that margin and every line whose middle lies beyond it is dropped. A free gap between the strip and
# the page's own lines was asked for first, but on a curled photo the page's tilted lines reach the strip.
# A real column clipped by a tight crop looks the same in its lines, so two more things are asked: the strip is narrow
# (the facing page's edge was 2-6 % of the width on every test page), and between the page and the strip the paper
# darkens, the shadow of the fold or the dark gap of the binding, over EDGE_SHADOW line heights at least. The shadow
# ran 0.5-5.5 line heights at under 0.9 of the paper's brightness on the 8 strips of the tuning pages; on a PersianML
# timetable cut through its first column only the 1-px rule was dark (0.07 line heights), and that column was kept.
# A bound volume photographed lying flat has no shadow: in a magazine of 1952 the fold is a hairline, the paper's median within 2 %
# across it, and its facing pages (55 and 79 clipped boxes) were kept. So a strip of at least EDGE_MANY clipped boxes
# passes without the shadow when bare paper of EDGE_FREE line heights lies between its margin and the page's own lines
# (both pages' margins; no page lines at all is no proof): 3.5-7.9 on the 1952 strips, 6.4-8.5 on the 1978 ones,
# 3.7-4.0 on Sur-e Esrafil's, where the 1978 newspaper's column gutters are 0.2-0.4. Real strips had 9-101 boxes, the timetable
# 6. Curled photos of a 1967 newspaper have no free gap (0.2-1.3) and pass on the shadow, as before.
EDGE_TOUCH, EDGE_SPAN, EDGE_STRIP, EDGE_GAP, EDGE_SHADOW = 5, 0.3, 0.15, 0.5, 0.3
EDGE_MANY, EDGE_FREE = 20, 3.0


def edge_cuts(quads, img: np.ndarray) -> tuple[float | None, float | None]:
    """(left, right): the x beyond which a strip of another page lies, at each side of the picture, or None."""
    h, w = img.shape[:2]
    if len(quads) < EDGE_TOUCH:
        return None, None
    Q = [np.asarray(q, np.float32) for q in quads]
    x0 = np.array([q[:, 0].min() for q in Q]); x1 = np.array([q[:, 0].max() for q in Q])
    y0 = np.array([q[:, 1].min() for q in Q]); y1 = np.array([q[:, 1].max() for q in Q])
    mh = max(4.0, float(np.median(y1 - y0)))
    tol = max(2.0, 0.002 * w)
    out = []
    for touch, inner, sign in ((x0 <= tol, x1, -1), (x1 >= w - 1 - tol, x0, 1)):
        cut = None
        top, bottom = (int(y0[touch].min()), int(y1[touch].max()) + 1) if touch.any() else (0, 0)
        if touch.sum() >= EDGE_TOUCH and bottom - top >= EDGE_SPAN * h:
            m = float(np.median(inner[touch]))         # where the strip's lines begin: the facing page's margin
            if (w - 1 - m if sign > 0 else m) <= EDGE_STRIP * w:
                # the shadow is looked for from 5 line heights inside the page up to the strip's margin
                a, b = sorted((int(m - sign * 5 * mh), int(m)))
                if _shadow(img, max(a, 0), min(b, w), top, bottom) >= EDGE_SHADOW * mh or \
                        touch.sum() >= EDGE_MANY and _free(x0, x1, y0, y1, touch, top, bottom, m, sign) >= EDGE_FREE * mh:
                    cut = m - sign * EDGE_GAP * mh
        out.append(cut)
    return out[0], out[1]


def _free(x0, x1, y0, y1, touch, top, bottom, m, sign) -> float:
    """Bare paper from the strip's margin m to the page's own lines beside the strip (5 % of them may be junk)."""
    beside = ~touch & (y1 > top) & (y0 < bottom)
    if sign < 0:
        s = x0[beside & (x0 > m)]
        return float(np.percentile(s, 5) - m) if len(s) else 0.0
    e = x1[beside & (x1 < m)]
    return float(m - np.percentile(e, 95)) if len(e) else 0.0


def _shadow(img, a, b, top, bottom) -> int:
    """The widest run of columns between x a and b whose median over rows top-bottom is under 0.9 of the paper."""
    band = img[top:bottom:2, a:b]
    if band.ndim == 3:
        band = band.mean(2)
    if band.size == 0:
        return 0
    col = np.median(band, 0)
    dark = col <= 0.9 * np.percentile(band, 90)
    best = run = 0
    for d in dark:
        run = run + 1 if d else 0
        best = max(best, run)
    return best
    y0 = min(q[:, 1].min() for q, t in zip(Q, touch) if t); y1 = max(q[:, 1].max() for q, t in zip(Q, touch) if t)
    inner = float(np.median(x0[touch]))             # where the strip's lines begin; a long real line touching is an outlier
    lo = w - EDGE_STRIP * w
    if y1 - y0 < EDGE_SPAN * h or inner < lo:
        return None
    # ink of the other lines over the strip's height, column by column, at a quarter of the size
    f = 4
    m = np.zeros((int(math.ceil(h / f)) + 1, int(math.ceil(w / f)) + 1), np.uint8)
    for q, t in zip(Q, touch):
        if not t:
            cv2.fillPoly(m, [np.round(q / f).astype(np.int32)], 1)
    cols = m[int(y0 / f):int(y1 / f) + 1].sum(0)
    free = cols <= max(1, 0.01 * (y1 - y0) / f)     # a speck or two of a junk box does not close the gap
    g = max(2, int(EDGE_GAP * mh / f))
    a, run = int(inner / f) - 1, 0
    for x in range(a, int(lo / f) - 1, -1):
        run = run + 1 if free[x] else 0
        if run >= g:
            end = x
            while end > lo / f and free[end - 1]:
                end -= 1
            cut = f * (end + x + run - 1) / 2       # the middle of the free run
            return cut if right else w - 1 - cut
    return None


def page_angle(quads) -> float:
    """How far the page is turned, in degrees: the slope of its text lines, positive when they run down to the right
    (y grows downwards). The median over the line boxes, each counted by its length, so one long line says more than
    a page number; 0 when there are too few lines to tell or they do not agree."""
    a, w = [], []
    for q in quads:
        q = np.asarray(q, np.float32)
        d = (q[1] - q[0] + q[2] - q[3]) / 2                     # along the line: the quad runs tl, tr, br, bl
        long, high = float(np.hypot(*d)), float(np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        if long >= 5 * high and abs(d[0]) > abs(d[1]):          # a short box's own angle is mostly noise
            a.append(float(np.degrees(np.arctan2(d[1], d[0])))); w.append(long)
    if len(a) < 3:
        return 0.0
    a, w = np.array(a), np.array(w)
    o = np.argsort(a)
    mid = float(a[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])
    return mid if w[np.abs(a - mid) <= 3].sum() >= 0.5 * w.sum() else 0.0


def keystone(quads, mh: float):
    """How far each place of a page stands too low because the lines do not run parallel: a photo taken at an angle, or a
    page that bows. page_angle turns the page as a whole; what is left makes the lines slope down on one side of the page
    and up on the other, and two half-lines of a couplet, or a form's label and its value, no longer stand level.
    None when it moves no line by KEYSTONE line heights, else a function (x, y) -> pixels too low. The slope is fitted to
    the long lines' own slopes, as a + b y + c x, leaving out those that do not fit."""
    Q = [np.asarray(q, np.float64) for q in quads]
    s = [((q[1, 1] - q[0, 1]) + (q[2, 1] - q[3, 1])) / 2 / max(q[1, 0] - q[0, 0], 1e-6) for q in Q]
    use = [i for i, q in enumerate(Q) if q[1, 0] - q[0, 0] >= 4 * mh]          # a short box's own slope is mostly noise
    if len(use) < 6:
        return None
    s, w = np.array([s[i] for i in use]), np.array([Q[i][1, 0] - Q[i][0, 0] for i in use])
    C = np.array([q.mean(0) for q in Q]); c = C[use]
    mx, my = c.mean(0)
    size = max(float(np.ptp(c[:, 0])), float(np.ptp(c[:, 1])), 1.0)
    A, keep = np.c_[np.ones(len(use)), (c[:, 1] - my) / size, (c[:, 0] - mx) / size], np.ones(len(use), bool)
    for _ in range(4):
        N = (A[keep] * w[keep, None]).T @ A[keep] + np.diag([1e-9, 1e-9, KEY_BEND]) * w.sum()
        p = np.linalg.solve(N, (A[keep] * w[keep, None]).T @ s[keep])
        off = np.abs(s - A @ p)
        keep = off <= max(3 * float(np.median(off[keep])), 0.004)
        if keep.sum() < 6:
            return None
    low = lambda x, y: (p[0] + p[1] * (y - my) / size) * (x - mx) + p[2] * (x - mx) ** 2 / 2 / size  # noqa: E731
    return low if max(abs(low(x, y)) for x, y in C) >= KEYSTONE * mh else None


# Under this nothing changes: rows are told apart at half a line height (_rows)
KEYSTONE = 0.25
# Holds c, the bend across the page, near nothing unless long lines stand at several places across it: on a photo of a
# table all of them stood at one side and c came out as 0.58, where the page's real slopes are under 0.1
KEY_BEND = 0.02


def flat_box(q, low) -> tuple:
    """A line's upright box on the page put flat by keystone(): as high as the line itself, not as its slope makes it."""
    q = np.asarray(q, np.float64)
    x, y = q.mean(0)
    h = (np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2
    y -= low(x, y)
    return float(q[:, 0].min()), float(y - h / 2), float(q[:, 0].max()), float(y + h / 2)


def turn_matrix(shape, degrees: float) -> tuple[np.ndarray, tuple[int, int]]:
    """(2x3 matrix, (width, height)): turns a page whose lines slope by `degrees` level, on a sheet that holds it all."""
    h, w = shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    W, H = int(np.ceil(w * c + h * s)), int(np.ceil(w * s + h * c))
    m[:, 2] += (W - w) / 2, (H - h) / 2
    return m, (W, H)


def move(q: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Points (n x 2) through a 2x3 matrix."""
    return (np.asarray(q, np.float64) @ m[:, :2].T + m[:, 2]).astype(np.float32)


def straighten(img: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    """(the page turned so that lines sloping by `degrees`, as page_angle gives, run level; the 2x3 matrix that takes a
    point of `img` there: move(quad, matrix)). Below MIN_TURN the page comes back as it is."""
    if abs(degrees) < MIN_TURN:
        return img, np.float64([[1, 0, 0], [0, 1, 0]])
    m, size = turn_matrix(img.shape, degrees)
    return cv2.warpAffine(img, m, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), m


def page_ink(img: np.ndarray) -> np.ndarray:
    """The page's ink as 255 on 0, by a local threshold: shadows and yellow paper drop out."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)


def rule_pieces(ink: np.ndarray, mh: float) -> list[tuple[float, float, float]]:
    """(x, y0, y1) of every thin vertical stroke at least 4 line heights tall: column rules, kept with their height,
    so a line is cut only where a rule actually runs beside it (a headline above the rule is not)."""
    tall = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(4 * mh)))))
    n, _, st, _ = cv2.connectedComponentsWithStats(tall)
    return [(st[k, 0] + st[k, 2] / 2, float(st[k, 1]), float(st[k, 1] + st[k, 3])) for k in range(1, n)
            if st[k, cv2.CC_STAT_AREA] / st[k, 3] <= 0.5 * mh]


def white_runs(ink: np.ndarray, q: np.ndarray, mh: float) -> list[tuple[float, float]]:
    """(x0, x1) of white runs inside a detected line at least half a line height wide, away from its ends."""
    H, W = ink.shape
    x0, x1 = int(max(0, q[:, 0].min())), int(min(W, q[:, 0].max()))
    y0, y1 = int(max(0, q[:, 1].min())), int(min(H, q[:, 1].max()))
    if x1 - x0 < 6 * mh or y1 <= y0:
        return []
    white = ink[y0:y1, x0:x1].sum(0) / 255 <= max(1, 0.06 * (y1 - y0))      # a speck of dust is not ink
    out, k, n = [], 0, len(white)
    while k < n:
        if not white[k]:
            k += 1; continue
        e = k
        while e < n and white[e]:
            e += 1
        if e - k >= 0.5 * mh and k > mh and e < n - mh:
            out.append((x0 + k, x0 + e))
        k = e
    return out


def gutter_cuts(ink: np.ndarray, quads: list, mh: float) -> list[list[float]]:
    """For each detected line, the x of white column gutters to cut it at: a white run at least half a line height
    wide that the line just above or just below repeats (overlapping by half its width). Justified columns leave
    gutters that line up; word gaps do not, and a word sometimes runs into the gutter, so one neighbour agreeing
    is enough. (A front page of 1978: three columns 0.6 line heights apart, no printed rule, read as one line.)"""
    # body lines only: a headline's word gaps are wider than a body gutter (two pages of 1978: lines 3.7-10 body
    # heights tall were cut between words, headlines 5.2 -> 6.0 % characters wrong)
    tall = [float(np.ptp(np.asarray(q)[:, 1])) > 1.5 * mh for q in quads]
    runs = [[] if t else white_runs(ink, np.asarray(q), mh) for q, t in zip(quads, tall)]
    ys = [(float(np.asarray(q)[:, 1].min()), float(np.asarray(q)[:, 1].max())) for q in quads]
    cuts = []
    for i, ri in enumerate(runs):
        c = []
        for a, b in ri:
            for j, rj in enumerate(runs):
                if j == i or not rj:
                    continue
                gap = max(ys[j][0] - ys[i][1], ys[i][0] - ys[j][1])
                if gap > 0.8 * mh:          # only the next line up or down
                    continue
                if any(min(b, d) - max(a, c0) >= 0.5 * min(b - a, d - c0) for c0, d in rj):
                    c.append((a + b) / 2); break
        cuts.append(c)
    return cuts


def split_at_rules(quads: list, pieces: list, mh: float, ink: np.ndarray | None = None) -> list:
    """Cut each detected line where it crosses a printed column rule. The detector joins lines of neighbouring
    newspaper columns across a narrow gutter, so one "line" read three articles at once (a front page of 1978: a box
    from x 3293 to 4744 px across three columns); the rule between them is found by vertical_rules. A piece
    narrower than a line height is dropped as the rule itself or a sliver."""
    if not pieces and ink is None:
        return quads
    gc = gutter_cuts(ink, quads, mh) if ink is not None else None
    out = []
    for qi, q in enumerate(quads):
        q = np.asarray(q, np.float32)
        xl, xr = float(min(q[0, 0], q[3, 0])), float(max(q[1, 0], q[2, 0]))
        yt, yb = float(q[:, 1].min()), float(q[:, 1].max())
        # a rule beside the line: inside it by more than a line height, and running past most of its height
        cuts = sorted({round(x) for x, y0, y1 in pieces if xl + mh < x < xr - mh
                       and min(y1, yb) - max(y0, yt) >= 0.6 * (yb - yt)})
        if gc is not None:
            cuts = sorted(set(cuts) | {round(x) for x in gc[qi]})
        out += _cut_quad(q, cuts, mh)
    return out


def _cut_quad(q: np.ndarray, cuts, mh: float) -> list:
    """A detected line cut at the given x into pieces, a piece narrower than a line height dropped (a rule, a sliver)."""
    if not cuts:
        return [q]
    xl, xr = float(min(q[0, 0], q[3, 0])), float(max(q[1, 0], q[2, 0]))

    def at(x):      # points on the top and bottom edges at x (the quad runs tl, tr, br, bl)
        pts = []
        for a, b in ((q[0], q[1]), (q[3], q[2])):
            t = (x - a[0]) / max(1e-3, b[0] - a[0])
            pts.append(a + t * (b - a))
        return pts
    out = []
    xs = [xl] + sorted(cuts) + [xr]
    for x0, x1 in zip(xs, xs[1:]):
        if x1 - x0 < mh:
            continue
        (t0, b0), (t1, b1) = at(x0 + 0.15 * mh if x0 != xl else x0), at(x1 - 0.15 * mh if x1 != xr else x1)
        if x0 == xl:
            t0, b0 = q[0], q[3]
        if x1 == xr:
            t1, b1 = q[1], q[2]
        out.append(np.float32([t0, t1, b1, b0]))
    return out


def cut_at_neighbours(ink: np.ndarray, quads: list, mh: float) -> list:
    """Cut a line where the column gutter its neighbours show runs through it. On a dense page the gutter between two
    columns can be narrower than half a line height (a newspaper of 1978: 0.2-0.4), too narrow for gutter_cuts,
    which looks for the white gap itself and would cut word gaps as narrow. Here the evidence is the neighbours: within
    NEIGHBOUR_ROWS line heights above and below a long line, lines end at about the same x and others begin at most
    NEIGHBOUR_GAP line heights to its right, on both sides of it: the edges of two columns. The long line is cut there,
    at the white column of its ink nearest to the gutter's middle. No white column, no cut (a word set across the
    gutter, a headline over two columns that happens to have no gap there). Neighbours' baselines need not be level:
    two columns of one page often stand half a line apart."""
    if len(quads) < 4:
        return quads
    B = [_bounds(np.asarray(q)) for q in quads]
    yc = np.array([(b[1] + b[3]) / 2 for b in B])
    body = [i for i, b in enumerate(B) if b[3] - b[1] <= 1.6 * mh]
    H, W = ink.shape
    out = []
    for i, q in enumerate(quads):
        b = B[i]
        if b[3] - b[1] > 1.6 * mh or b[2] - b[0] < 2 * COLUMN_WIDTH * mh:
            out.append(q); continue
        near = [j for j in body if j != i and 0.5 * mh < abs(yc[j] - yc[i]) <= NEIGHBOUR_ROWS * mh]
        # (x, above or below) of the neighbours' ends and beginnings
        ends = sorted((B[j][2], yc[j] < yc[i]) for j in near if b[0] + 2 * mh < B[j][2] < b[2] - 2 * mh)
        begins = [(B[j][0], yc[j] < yc[i]) for j in near]
        # a line of the columns' own type may stand at a column's top or foot, with the gutter on one side only
        own = bool(near) and b[3] - b[1] <= OWN_TYPE * float(np.median([B[j][3] - B[j][1] for j in near]))
        cands, grp = [], []
        for x, up in ends + [(float("inf"), None)]:
            if grp and x - grp[-1][0] > 0.5 * mh:
                e = float(np.median([v for v, _ in grp]))
                nb = [(v, u) for v, u in begins if e - 0.1 * mh <= v <= e + NEIGHBOUR_GAP * mh]
                # the gutter above the line and below it, unless it is set in the columns' type: a headline over the
                # columns has them below only, and a gap between its words over a gutter was cut (on a 1978 page, its
                # box 1.2 times as tall as the lines under it, 15 characters lost)
                if len(grp) >= 2 and len(nb) >= 2 and (own or len({u for _, u in grp}) == 2 and len({u for _, u in nb}) == 2):
                    cands.append((e + float(np.median([v for v, _ in nb]))) / 2)
                grp = []
            grp.append((x, up))
        cuts = []
        y0, y1 = int(max(0, b[1] + 0.2 * (b[3] - b[1]))), int(min(H, b[3] - 0.2 * (b[3] - b[1])))
        for x in cands:
            a0, a1 = int(max(0, x - 0.5 * mh)), int(min(W, x + 0.5 * mh))
            if a1 <= a0 or y1 <= y0:
                continue
            col = ink[y0:y1, a0:a1].sum(0) / 255
            white = np.flatnonzero(col <= max(1, 0.05 * (y1 - y0)))
            if len(white):
                cuts.append(a0 + float(white[np.argmin(np.abs(a0 + white - x))]))
        out += _cut_quad(np.asarray(q, np.float32), cuts, mh) if cuts else [q]
    return out


NEIGHBOUR_GAP, NEIGHBOUR_ROWS, OWN_TYPE = 1.0, 3, 1.15


GUTTER_ROWS = 4       # lines in a row that must show the same white gap before it counts as a gutter


def cut_joined_columns(ink: np.ndarray, quads: list, weak: bool = False) -> list:
    """Cut the lines the detector joined across the gutter of two columns. Where the gutter is about a line height
    wide, the detector often takes both columns' lines as one box (on 9 of the trial's 20 generated two-column pages,
    2026-12-17), and then no ordering of the boxes can read the columns apart.

    A gutter is a white gap that at least GUTTER_ROWS lines in a row show at the same x, inside a line or between two
    boxes of one row, with hardly a line running over it. Word gaps do not line up like that. Each line is looked at
    along its own box, so a slightly turned line's gap stays where it is.

    `weak`: a line whose word gaps are as wide as the gutter (widely set or worn print: more than six gaps alike, which
    _line_gaps leaves alone as a table's row) is cut too where the lines above and below it show the gutter. Such a gap
    does not count towards GUTTER_ROWS; it only goes with a gutter that the others make (generated
    columns-16, its first two rows stayed joined above nine rows cut right, the second row's gaps all 0.6-1.0 line
    heights)."""
    if not quads:                                         # every line in a table (PersianML image_066, image_088)
        return []
    B = [_bounds(np.asarray(q)) for q in quads]
    hs = [float(min(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[1] - q[0]))) for q in map(np.asarray, quads)]
    mh = max(4.0, sorted(hs)[len(hs) // 2])               # across the line: an upright box grows with the turn
    body = [i for i, h in enumerate(hs) if h <= 1.6 * mh]
    gaps = []                                             # (y, x0, x1, line it is inside of or None)
    for i in body:
        b = B[i]
        if b[2] - b[0] >= 2 * COLUMN_WIDTH * mh:
            q = np.asarray(quads[i], np.float32)
            for t0, t1, sure in _line_gaps(ink, q, mh, True):
                if not sure and not weak:
                    continue
                a, z = ((1 - t) * (q[0] + q[3]) / 2 + t * (q[1] + q[2]) / 2 for t in (t0, t1))
                gaps.append((float(a[1] + z[1]) / 2, float(a[0]), float(z[0]), i, sure))
    if not gaps:
        return quads
    for i in body:
        right = [B[j][0] for j in body if j != i and B[j][0] > B[i][2] - 0.5 * mh and _same_row(B[i], B[j], 0.5)]
        if right and min(right) - B[i][2] <= 3 * mh:
            a, z = B[i][2] - 0.15 * mh, min(right) + 0.15 * mh
            if z > a:
                gaps.append(((B[i][1] + B[i][3]) / 2, a, z, None, True))
    gaps.sort()
    group = list(range(len(gaps)))

    def root(k):
        while group[k] != k:
            k = group[k]
        return k
    for k, (y, a, z, *_) in enumerate(gaps):              # a gap goes with the one right under it
        for m in range(k + 1, len(gaps)):
            y2, a2, z2, *_ = gaps[m]
            if y2 - y > 2.2 * mh:
                break
            if y2 - y > 0.4 * mh and min(z, z2) - max(a, a2) >= 0.5 * min(z - a, z2 - a2):
                group[root(m)] = root(k)
    cuts = {}
    for r in {root(k) for k in range(len(gaps))}:
        g = [gaps[k] for k in range(len(gaps)) if root(k) == r]
        ys = []
        for v in g:
            if v[4] and (not ys or v[0] - ys[-1] > 0.4 * mh):
                ys.append(v[0])
        if len(ys) < GUTTER_ROWS:
            continue
        # a straight line through the gaps' middles: the gutter. A chain of word gaps wanders.
        Y, X = np.array([v[0] for v in g]), np.array([(v[1] + v[2]) / 2 for v in g])
        slope = float(np.sum((Y - Y.mean()) * (X - X.mean())) / max(np.sum((Y - Y.mean()) ** 2), 1e-6))
        at = lambda y: X.mean() + slope * (y - Y.mean())
        if abs(slope) > 0.15:
            continue
        own = {v[3] for v in g}
        over = [i for i in body if i not in own and ys[0] <= (B[i][1] + B[i][3]) / 2 <= ys[-1]
                and B[i][0] + mh < at((B[i][1] + B[i][3]) / 2) < B[i][2] - mh]
        on = [v for v in g if v[1] - 0.3 * mh <= at(v[0]) <= v[2] + 0.3 * mh]
        if len(over) > 0.2 * len(ys) or len(on) < 0.8 * len(g):
            continue
        for v in on:
            if v[3] is not None and B[v[3]][0] + COLUMN_WIDTH * mh < at(v[0]) < B[v[3]][2] - COLUMN_WIDTH * mh:
                cuts.setdefault(v[3], []).append((v[1], v[2]))
    out = []
    for i, q in enumerate(quads):
        if i not in cuts:
            out.append(q); continue
        q = np.asarray(q, np.float32)
        x0, x1 = (q[0, 0] + q[3, 0]) / 2, (q[1, 0] + q[2, 0]) / 2
        at = lambda x: ((lambda t: (q[0] + t * (q[1] - q[0]), q[3] + t * (q[2] - q[3])))((x - x0) / (x1 - x0)))
        left = (q[0], q[3])
        for a, z in sorted(cuts[i]):
            m = min(0.15 * mh, (z - a) / 3)               # a little white at the cut, as the detector leaves
            t, b = at(a + m)
            out.append(np.float32([left[0], t, b, left[1]])); left = at(z - m)
        out.append(np.float32([left[0], q[1], q[2], left[1]]))
    return out


COLUMN_WIDTH = 5      # line heights: no column is narrower


def _line_gaps(ink: np.ndarray, q: np.ndarray, mh: float, weak: bool = False) -> list[tuple]:
    """White gaps at least half a line height wide inside a line, as shares of its length. Only the middle of the box is
    looked at: its top and bottom hold the dots and tails of the lines next to it."""
    w, h = int(np.linalg.norm(q[1] - q[0])), int(np.linalg.norm(q[3] - q[0]))
    if w < 2 or h < 4:
        return []
    m = cv2.getAffineTransform(q[[0, 1, 3]], np.float32([[0, 0], [w, 0], [0, h]]))
    line = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST)[int(0.2 * h):int(0.8 * h)]
    white = np.concatenate([[0], (line.sum(0) <= 255 * 0.05 * h).astype(np.int8), [0]])
    e = np.flatnonzero(np.diff(white))
    side = COLUMN_WIDTH * mh
    gaps = [(a, z) for a, z in zip(e[::2], e[1::2]) if a > 0 and z < w]
    # More than six gaps about as wide: a table's row, whose cells line up like a gutter. Cut there, PersianML's image_065 showed
    # four more wrong numbers as sure («۳۶۰۳۳۰» for two cells), so such a line stays whole
    # ... but it is kept apart as a weak gap (`weak`: a third value, False), for the lines of a gutter that others show
    alike = lambda g: sum(z - a >= 0.8 * (g[1] - g[0]) for a, z in gaps)
    wide = [(a, z) for a, z in gaps if z - a >= 0.5 * mh and a > side and z < w - side]
    if weak:
        return [(a / w, z / w, alike((a, z)) <= 6) for a, z in wide]
    return [(a / w, z / w) for a, z in wide if alike((a, z)) <= 6]


class _Box:
    def __init__(self, q):
        self.box = (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))


def vertical_rules(ink: np.ndarray, lines: list) -> list[float]:
    """In the page's ink (page_ink): x of the printed vertical rules between columns: strokes thinner than half a line height whose pieces add up
    to a quarter of the page height. Sur-e Esrafil prints one between its two columns; a book of verse has none between the
    halves of a couplet, whose gap (1.6-1.8 line heights on the Shahnameh pages) is no wider than a newspaper's."""
    if len(lines) < 6:
        return []
    hs = sorted(l.box[3] - l.box[1] for l in lines)
    mh = max(4.0, hs[len(hs) // 2])
    H = ink.shape[0]
    # pieces at least H/40 high, added up by x: a worn rule comes in pieces (Sur-e Esrafil p. 142: 557 px at most of a
    # 3,927 px page with an H/10 kernel, about 3,300 px in all with H/40)
    tall = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(H / 40)))))
    n, _, st, _ = cv2.connectedComponentsWithStats(tall)
    # thin by its ink, not its box: a rule printed slightly aslant is 8 px thick but drifts 22 px over the page, and
    # its 30 px box failed the half-line-height test (Sur-e Esrafil p. 46; 65 of 284 pages had their columns read
    # across, line by line, 2026-11-29)
    pieces = sorted((st[k, 0] + st[k, 2] / 2, st[k, 3]) for k in range(1, n)
                    if st[k, cv2.CC_STAT_AREA] / st[k, 3] <= 0.5 * mh)
    rules, cx, tot, m = [], None, 0, 0
    for x, h in pieces + [(float("inf"), 0)]:
        if cx is not None and x - cx > 0.5 * mh:
            if tot >= H / 4:
                rules.append(float(cx))
            cx, tot, m = None, 0, 0
        cx = x if cx is None else (cx * m + x) / (m + 1)
        tot += h; m += 1
    return rules


def reading_order(lines: list, box=lambda l: l.box, rules: list[float] | None = None, width: float | None = None,
                  text=None, narrow: bool = True, ruled=None, shades=None, close=None) -> list:
    """Lines in reading order: text columns whole, right to left, and rows top to bottom inside a column.

    Rows across the whole page interleave the columns of a newspaper or a two-column book: Sur-e Esrafil (1907)
    came out right line, left line, right line... Here the gaps between columns (gutters) are found among the
    narrower lines (a gap at least 3 line heights wide, or one holding a printed vertical rule: the halves of a
    couplet stand 1.6-1.8 line heights apart, as close as a newspaper's columns; three or more columns need
    neither), and a line that crosses a gutter (a headline, a running head, a full-width footnote) cuts the
    page into bands, read in turn. Columns are taken only when each looks like running text (at least a fifth of
    the width, three lines, lines filling most of the column), so a form's labels and values, or a table's cells,
    are still read row by row. `box` gives (x0, y0, x1, y1) for a line, so the scorer can use the same order.

    Two columns with a narrow gutter and no rule look like the halves of couplets, so they are told apart by the lines
    themselves (_couplets; `text` gives a line's text, without it such a page is read as couplets). `width` is the
    page's: scraps of the neighbouring page at its edges are read last, or they pass for a column of their own (Sur-e
    Esrafil 1909, pages 1, 2, 4 and 6: the two real columns were then read across). `narrow` False: without all this,
    as before 2026-12-17.

    `ruled` (khatkhan.rules.Rules, in the boxes' coordinates): the lines inside a ruled box are one block, placed among
    the others by the box's frame and read on their own (the official gazette's price box stood level with its
    telephone box and the emblem, and all three were read as rows); a rule across the columns, or the end of a column
    rule at a white band, ends a section of columns (_rule_cuts).

    `shades` (fold_shades of the picture, in the boxes' coordinates): where the lines alone do not show two facing
    pages, a dark line or shade down the middle that runs on past the text does (shaded_fold).

    `close` (khatkhan.columns.Gutter, in the boxes' coordinates): the gutters of columns set close together, found in the
    page's ink. Where the tests below find no columns and the lines would be read as rows, the ones beside such a gutter
    are read column by column (_close_or_rows)."""
    if not lines:
        return []
    B = [tuple(map(float, box(l))) for l in lines]
    hs = sorted(max(1.0, b[3] - b[1]) for b in B)
    mh = hs[len(hs) // 2]
    if newspaper_like(B, mh):
        if close:       # only a page that is nearly all one set of columns with no headline in it: elsewhere the blocks know more
            from khatkhan.columns import regions
            ix = list(range(len(lines))); got = regions(ix, B, mh, close, lambda r, l: False, lambda c: _order(c, B, mh, 1, rules or [], narrow=narrow))
            if len(got) == 1 and len(got[0][1]) >= CLOSE_SHARE * len(ix) and all(B[i][3] - B[i][1] <= 1.6 * mh for i in got[0][1]):
                k = len(B); B = B + [got[0][0]]
                return [lines[j] for i in _rows([i for i in ix if i not in set(got[0][1])] + [k], B, mh) for j in (got[0][1] if i == k else [i])]
        return [lines[i] for i in _dense_order(list(range(len(lines))), B, mh)]
    ix, scraps = list(range(len(lines))), []
    if narrow:
        edge = lambda b: b[2] - b[0] < 3 * mh and (b[0] < 0.5 * mh or (width is not None and b[2] > width - 0.5 * mh))
        page = [b for b in B if not edge(b)]        # a page cropped tight has its own labels at the edge, under other lines
        scraps = [i for i in ix if edge(B[i]) and not any(min(b[2], B[i][2]) > max(b[0], B[i][0]) for b in page)]
        ix = [i for i in ix if i not in set(scraps)]
    T = [text(l) for l in lines] if text else None
    # the fold is looked for among the lines themselves, before a frame stands in for its lines: where each of two facing
    # pages has a printed frame round its text, the frames left too few "lines" to see two pages by, and the left
    # page's running head was read before the right page's text
    fold = facing_pages(ix, B, mh, T) if narrow else None
    if fold is None and narrow and shades:
        fold = shaded_fold(ix, B, mh, shades)
    held = {}               # stand-in line -> the lines of its box
    done = {}               # stand-in line -> the lines of a band between two rules, in order already
    if ruled and ruled.boxes:
        from khatkhan.rules import box_of
        by = {}             # box -> its lines; kept apart from `held`: a box's number can be a stand-in's number too (a
        for i, k in enumerate(box_of(ruled, B)):        # form of 9 lines with 10 ruled fields failed with IndexError)
            if k is not None and i not in set(scraps):
                by.setdefault(k, []).append(i)
        inside = {i for g in by.values() for i in g}
        ix = [i for i in ix if i not in inside]
        for k in sorted(by):                        # the box stands in for its lines: one more "line", as big as its frame
            ix.append(len(B)); held[len(B)] = by[k]
            B = B + [tuple(map(float, ruled.boxes[k]))]
            T = T + [""] if T else T
    for frame, order in ruled_bands(ix, B, mh, ruled) if ruled and narrow else []:
        ix = [i for i in ix if i not in set(order)] + [len(B)]; done[len(B)] = order
        B = B + [frame]; T = T + [""] if T else T
    if fold is None:
        seq = _order(ix, B, mh, 0, rules or [], T, narrow, rl=ruled or None, close=close)
    else:
        right = [i for i in ix if (B[i][0] + B[i][2]) / 2 > fold]
        seq = [j for s in (right, [i for i in ix if i not in set(right)]) for j in _order(s, B, mh, 0, rules or [], T, narrow, rl=ruled or None, close=close)]
    seq = seq + _rows(scraps, B, mh)
    out = []
    for i in seq:
        for j in done.get(i, [i]):      # (a box may stand inside a band)
            out += _order(held[j], B, mh, 1, rules or [], T, narrow, part=True) if j in held else [j]
    return [lines[i] for i in out]


def ruled_bands(ix, B, mh, rl):
    """[(frame, its lines in order)] for each strip along a printed rule that holds three blocks or more side by side,
    each read on its own from the right: Sur-e Esrafil prints its address, a notice and its prices so under the
    masthead. Their lines may well stand level, as a table's rows do; what a table does not have is a
    column of justified text, FULL_LINES lines or more that fill its width from edge to edge. Halves of couplets do, so
    a strip with a second column about as wide is left alone."""
    if len(ix) < 9 or not rl.h:
        return []
    x0, x1 = min(B[i][0] for i in ix), max(B[i][2] for i in ix)
    # a strip ends at a rule or at a white band (YCUT), and one of its two ends is a rule: a masthead's thick bar is no
    # stroke to the rule finder
    ends, bottom = [((r[2] + r[3]) / 2, True) for r in rl.h if min(r[1], x1) - max(r[0], x0) >= RULE_ACROSS * (x1 - x0)], None
    for i in sorted(ix, key=lambda i: B[i][1]):
        if bottom is None or B[i][1] - bottom >= YCUT * mh:
            ends.append((B[i][1] if bottom is None else (bottom + B[i][1]) / 2, False))
        bottom = B[i][3] if bottom is None else max(bottom, B[i][3])
    ends.sort(); out = []
    for (top, a), (end, b) in zip(ends, ends[1:] + [(bottom, False)]):
        band = [i for i in ix if top < (B[i][1] + B[i][3]) / 2 < end]
        if len(band) < 9 or not (a or b):
            continue
        # the justified column: the edges most lines share, both of them. The line finder may join a line of it to a word
        # of the block beside it, so the other lines are placed by their middles
        same = lambda i, j: abs(B[i][0] - B[j][0]) < 0.5 * mh and abs(B[i][2] - B[j][2]) < 0.5 * mh  # noqa: E731
        wide = [i for i in band if B[i][2] - B[i][0] >= FULL_WIDTH * mh]
        full = max(([j for j in wide if same(i, j)] for i in wide), key=len, default=[])
        if len(full) < FULL_LINES:
            continue
        l, r = min(B[i][0] for i in full), max(B[i][2] for i in full)
        if any(B[i][0] < l - mh and B[i][2] > r + mh for i in band):          # a line across all of them: no blocks
            continue
        xc = lambda i: (B[i][0] + B[i][2]) / 2  # noqa: E731
        blocks = [[i for i in band if xc(i) > r], [i for i in band if l <= xc(i) <= r], [i for i in band if xc(i) < l]]
        # a table's remarks can be equally wide by chance on a few rows
        if len(full) < FULL_SHARE * len(blocks[1]):
            continue
        # a second column as wide: halves of couplets, or columns _order knows
        if min(map(len, blocks)) < 3 or any(l > B[i][2] or B[i][0] > r for i in wide if B[i][2] - B[i][0] > 0.7 * (r - l)):
            continue
        out.append(((min(B[i][0] for i in band), min(B[i][1] for i in band), max(B[i][2] for i in band), max(B[i][3] for i in band)),
                    [i for b in blocks for i in _rows(b, B, mh)]))
    return out


# Set on two sets of 24 generated pages: bands of three blocks had 3-7 such lines, 0.43-1.0 of their middle block; table rows
# taken for one 3, 4 and 8 lines, 0.33, 0.5 and 0.18 (2026-12-23)
FULL_LINES, FULL_WIDTH, FULL_SHARE = 4, 8.0, 0.55


def facing_pages(ix, B, mh, T=None):
    """Where the fold of an open book lies, or None: a picture of two facing pages is read page by page, the right one
    first. Taken for facing pages when the text is wider than it is high (FACING), a white strip at least
    FOLD_GAP line heights wide near its middle is crossed by next to no line and is the widest one there is, and at least
    one side is running text: 8 rows or more that fill most of the side. A short page beside it (a chapter's end) or a
    poem is what the column test of _order takes for a form, so the two pages were read across, row by row."""
    if len(ix) < 10:
        return None
    x0, x1 = min(B[i][0] for i in ix), max(B[i][2] for i in ix)
    y0, y1 = min(B[i][1] for i in ix), max(B[i][3] for i in ix)
    if x1 - x0 < FACING * (y1 - y0):
        return None
    # white strips: between the ends of lines, crossed by at most 3 % of them
    few, ends = 0.03 * len(ix), sorted([(B[i][0], 1) for i in ix] + [(B[i][2], -1) for i in ix])
    strips, n, a = [], 0, None
    for x, d in ends:
        n += d
        if n <= few and a is None:
            a = x
        elif n > few and a is not None:
            strips.append((a, x)); a = None
    strips = [s for s in strips if s[0] > x0 and s[1] - s[0] >= FOLD_GAP * mh]
    if not strips:
        return None
    a, b = max(strips, key=lambda s: s[1] - s[0])
    fold = (a + b) / 2
    if not 0.35 <= (fold - x0) / (x1 - x0) <= 0.65:
        return None
    side = [[i for i in ix if (B[i][0] + B[i][2]) / 2 > fold], [i for i in ix if (B[i][0] + B[i][2]) / 2 <= fold]]
    if not all(side):
        return None
    # one page of couplets, its half-lines set wide apart, is no spread; a spread of couplets has two pieces a row on a side
    single = all(len(_row_widths(s, B, mh, None, True)) >= 0.7 * len(s) for s in side)
    # do the rows of one side go on into the other? A form's labels and values, a table's cells and the halves of
    # couplets stand level row by row; of two pages one is often shorter, or set on other lines
    unpaired = b - a >= UNPAIRED_GAP * mh and len(_level_pairs(side[0], side[1], B, mh)) < UNPAIRED * max(map(len, side))
    if single and not unpaired and _couplets(side[0], side[1], B, mh, T):
        return None
    for s in side:
        w = max(B[i][2] for i in s) - min(B[i][0] for i in s)
        rows = _row_widths(s, B, mh, T, not single)
        if len(rows) >= 8 and w >= 8 * mh and rows[len(rows) // 2] >= FILLS * w:
            return fold
    # neither side is running text (a poem, a title page, a chapter's last lines)
    return fold if unpaired else None


def shaded_fold(ix, B, mh, shades):
    """Where the fold lies by the picture, or None: a dark line or shade (fold_shades) near the middle of the text,
    crossed by next to no line, with lines on both sides, that runs on at least FOLD_PAST line heights past the text
    above and below. The fold of an open book runs from the top of the pages to their bottom; a rule between two
    columns, a table's line or a form's ends with the text beside it."""
    if len(ix) < 2:
        return None
    x0, x1 = min(B[i][0] for i in ix), max(B[i][2] for i in ix)
    y0, y1 = min(B[i][1] for i in ix), max(B[i][3] for i in ix)
    for x, top, bottom in sorted(shades, key=lambda s: abs(s[0] - (x0 + x1) / 2)):
        if not 0.35 <= (x - x0) / max(x1 - x0, 1.0) <= 0.65 or top > y0 - FOLD_PAST * mh or bottom < y1 + FOLD_PAST * mh:
            continue
        if sum(B[i][0] + 0.5 * mh < x < B[i][2] - 0.5 * mh for i in ix) > 0.03 * len(ix):
            continue
        mid = [(B[i][0] + B[i][2]) / 2 > x for i in ix]
        if any(mid) and not all(mid):
            return x
    return None


FOLD_PAST = 1.0


# Set on half of the books of 178 spreads made of neighbouring pages of training books: 52 of 103 mixed before, 34 after;
# the other half 33 and 12 of 75. No change for the worse on 72 generated landscape pages and 160 phone photos (2026-12-23)
FACING, FOLD_GAP, FILLS = 1.1, 2.5, 0.7
UNPAIRED, UNPAIRED_GAP = 0.3, 2.5


def paper_profile(g: np.ndarray, x0: int, x1: int) -> np.ndarray:
    """The paper's brightness along x in FOLD_BANDS strips down the picture, columns x0-x1: in each strip a column's value
    is the third quartile of at most FOLD_ROWS of its pixels, so the text's ink drops out and what stays is the paper,
    its shade, and whatever is printed down the whole strip (a rule)."""
    H = g.shape[0]
    P = np.zeros((FOLD_BANDS, x1 - x0))
    for k in range(FOLD_BANDS):
        a, b = H * k // FOLD_BANDS, H * (k + 1) // FOLD_BANDS
        band = g[a:b:max(1, -(-(b - a) // FOLD_ROWS)), x0:x1]
        P[k] = np.sort(band, 0)[(3 * (band.shape[0] - 1)) // 4]
    return P


def fold_shades(g: np.ndarray) -> list[tuple[float, float, float]]:
    """(x, top, bottom) of each dark line or shade that runs down the middle part of the grey picture g as the fold of an
    open book does: darker than the paper FOLD_FLANK of the width away on both sides, in strip after strip. A column
    rule or a table's line looks the same here (on two books scanned open the fold is a line 2-4 px wide, with little
    shade beside it), so the caller asks more: that it runs on past the text, above and below, which a rule between
    columns does not."""
    H, W = g.shape[:2]
    if W < 300 or H < 2 * FOLD_BANDS:
        return []
    r = max(6, round(FOLD_FLANK * W))
    off = int(0.3 * W) - 2 * r
    return _fold_shades(paper_profile(g, off, int(0.7 * W) + 1 + 2 * r), off, H, W)


def _fold_shades(P: np.ndarray, off: int, H: int, W: int) -> list[tuple[float, float, float]]:
    """fold_shades from the strips of paper brightness P, whose first column is the picture's column `off`."""
    r, lean = max(6, round(FOLD_FLANK * W)), max(1, round(FOLD_LEAN * W))
    a, b = int(0.3 * W), int(0.7 * W) + 1
    P = P[:, a - 2 * r - off:b + 2 * r - off].astype(np.float64)
    C = P + 1.0
    S = np.concatenate([np.zeros((len(C), 1)), np.cumsum(C, 1)], 1)             # whole numbers: exact, as in the browser
    n = b - a
    x = np.arange(n) + 2 * r                                             # in C's columns
    side = np.minimum(S[:, x - r + 1] - S[:, x - 2 * r + 1], S[:, x + 2 * r] - S[:, x + r]) / r
    raw = 1 - C[:, x] / side
    dip = cv2.dilate(raw, np.ones((1, 2 * lean + 1), np.uint8))          # the fold may lean a little: the darkest nearby
    dark = dip >= FOLD_DEPTH                                             # strips x columns
    # the longest run of strips, one missing strip allowed inside it
    best, top = np.zeros(n, np.int32), np.zeros(n, np.int32)
    run, start, gap = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
    for k in range(len(dark)):
        d = dark[k]
        ok = d | ((gap == 0) & (run > 0))
        gap = np.where(d, 0, gap + 1)
        start = np.where(ok & (run == 0), k, start)
        run = np.where(ok, run + 1, 0)
        full = np.where(d, run, 0)                                      # a run ends on a dark strip
        new = full > best
        best, top = np.where(new, full, best), np.where(new, start, top)
    out, k = [], 0
    while k < n:
        if best[k] < FOLD_LONG * FOLD_BANDS:
            k += 1; continue
        e = k
        while e + 1 < n and best[e + 1] >= FOLD_LONG * FOLD_BANDS:
            e += 1
        # one place for the stretch of columns: the longest run, and of those the darkest column itself
        m = max(range(k, e + 1), key=lambda c: (int(best[c]), float(raw[top[c]:top[c] + best[c], c].sum())))
        out.append((float(a + m), H * int(top[m]) / FOLD_BANDS, H * int(top[m] + best[m]) / FOLD_BANDS))
        k = e + 1
    return out


# Strips down the picture and pixels looked at in each; the flanks a shade is darker than, and how far it may lean, as
# shares of the picture's width; how much darker, and the share of the picture's height the shade runs down at least
FOLD_BANDS, FOLD_ROWS, FOLD_FLANK, FOLD_LEAN, FOLD_DEPTH, FOLD_LONG = 32, 24, 0.03, 0.004, 0.05, 0.5


def _level_pairs(right, left, B, mh) -> list[tuple[int, int]]:
    """Each line of the right column with the line of the left one that stands level with it, where there is one."""
    yc = lambda i: (B[i][1] + B[i][3]) / 2
    near = [(i, min(left, key=lambda j: abs(yc(j) - yc(i)))) for i in sorted(right, key=yc)] if left else []
    return [(i, j) for i, j in near if abs(yc(j) - yc(i)) <= 0.4 * mh]


def _level(right, left, B, mh) -> bool:
    return len(_level_pairs(right, left, B, mh)) >= 0.6 * min(len(right), len(left))


def _couplets(right, left, B, mh, T) -> bool:
    """Are two columns of lines the halves of couplets? Their lines then stand level in pairs, and the halves rhyme:
    the two of a couplet with each other (a masnavi) or the left ones down the page (a ghazal, a qasida). Prose in two
    columns is often level too, but its line ends do not rhyme. Without texts, level lines are taken as couplets."""
    if not right or not left or not _level(right, left, B, mh):
        return False
    if T is None:
        return True
    pairs = _level_pairs(right, left, B, mh)
    size = sorted(sum(c.isalpha() for c in T[i]) for p in pairs for i in p)
    if size[len(size) // 2] > HALF_LINE:
        return False
    end = lambda i: "".join(c for c in T[i] if c.isalpha())[-2:]
    r, l = [end(i) for i, _ in pairs], [end(j) for _, j in pairs]
    n = sum(bool(l[k]) and (l[k] == r[k] or l[k] in l[max(0, k - 1):k] + l[k + 1:k + 2]) for k in range(len(pairs)))
    if n >= RHYME * len(pairs):
        return True
    # a qasida may rhyme on one letter only, the same in every left half
    last = [t[-1:] for t in l if t]
    return len(pairs) >= ONE_LETTER_ROWS and max(map(last.count, last), default=0) >= ONE_LETTER * len(pairs)


# Share of level pairs that rhyme, and letters in a half-line (2026-12-17): 40 pages of four scanned books of verse
# 0.50-1.00 (two 0.41 and 0.43), all but one with 17-26 letters; Sur-e Esrafil's prose in two columns 0.00-0.11.
# Prose the reader cannot read gives the same letters over and over and so "rhymes" (0.56-0.79 on three photo pages);
# there the length tells.
RHYME, HALF_LINE = 0.35, 32
ONE_LETTER, ONE_LETTER_ROWS = 0.7, 8


CLOSE_SHARE = 0.9     # of a dense page's lines, before it is read as one set of close columns
DENSE_LINES = 150     # a page this dense is a newspaper or a magazine; books stay near 30 lines, forms fewer


def newspaper_like(B, mh) -> bool:
    """A dense page of running text: 150 lines or more, median line at least 6 line heights long and half the lines
    that long. Newspaper pages of 1978: 7.3-7.4 and 62-64 %; PersianML's three dense pages (a table, lists) 3.1-5.5 and
    26-43 %, whose page order the newspaper path lowered (16.0 -> 7.8 and 48.3 -> 40.7 %)."""
    if len(B) < DENSE_LINES:
        return False
    w = sorted((b[2] - b[0]) / mh for b in B)
    return w[len(w) // 2] >= 6 and sum(x >= 6 for x in w) >= 0.5 * len(w)


def _blocks(ix, B, mh):
    """Chain lines into column blocks, top to bottom: a line joins the block of the nearest line above it that ends
    at most 0.9 line heights above it and lines up with it: both edges within 0.6 line heights (justified columns),
    or one edge with one line lying within the other (a paragraph's short last line, an indented first line)."""
    blocks, tail = [], {}         # tail: block index -> its last line
    for i in sorted(ix, key=lambda i: B[i][1]):
        best, bd = None, None
        for k, j in tail.items():
            d = B[i][1] - B[j][3]
            l_ok, r_ok = abs(B[i][0] - B[j][0]) <= 0.6 * mh, abs(B[i][2] - B[j][2]) <= 0.6 * mh
            ov = min(B[i][2], B[j][2]) - max(B[i][0], B[j][0])
            inside = ov >= min(B[i][2] - B[i][0], B[j][2] - B[j][0]) - 0.6 * mh
            # both edges, or one edge and one line within the other: a paragraph's short last line, an indented first
            if -0.5 * mh <= d <= 0.9 * mh and ((l_ok and r_ok) or ((l_ok or r_ok) and inside)):
                if bd is None or d < bd:
                    best, bd = k, d
        if best is None:
            blocks.append([i]); tail[len(blocks) - 1] = i
        else:
            blocks[best].append(i); tail[best] = i
    return blocks


def _merge_interleaved(bl, B, mh):
    """Join blocks that stand in the same place: one column's lines split into two chains that interleave, every other
    line in each. Lines of one column cannot overlap two by two, so such blocks are one, read by the lines' middles.
    Two ways a column splits so: a curled or tilted line's upright box is two or three lines tall and overlaps its
    neighbours by more than _blocks allows (two pages of 1967: boxes 120-160 px for 60 px lines); a column of
    smaller type set ragged, whose lines line up at neither edge (a page of 1978). Merged: their boxes overlap across at
    least MERGE_X of the narrower's width and MERGE_Y of the shorter's height."""
    rect = lambda b: (min(B[i][0] for i in b), min(B[i][1] for i in b), max(B[i][2] for i in b), max(B[i][3] for i in b))
    bl = [list(b) for b in bl]
    changed = True
    while changed:
        changed = False
        R = [rect(b) for b in bl]
        for a in range(len(bl)):
            for b in range(a + 1, len(bl)):
                ra, rb = R[a], R[b]
                ox = min(ra[2], rb[2]) - max(ra[0], rb[0])
                oy = min(ra[3], rb[3]) - max(ra[1], rb[1])
                if ox >= MERGE_X * min(ra[2] - ra[0], rb[2] - rb[0]) and oy >= MERGE_Y * min(ra[3] - ra[1], rb[3] - rb[1]) \
                        and oy > 0.5 * mh and not _side_by_side(bl[a], bl[b], B, mh):
                    bl[a] = sorted(bl[a] + bl[b], key=lambda i: B[i][1] + B[i][3])
                    del bl[b]
                    changed = True
                    break
            if changed:
                break
    return bl


MERGE_X, MERGE_Y = 0.6, 0.5


def _side_by_side(a, b, B, mh) -> bool:
    """Does a line of one block stand level with a line of the other, beside it? Then they are two columns (each
    chained through a line the detector joined across the gutter), not one column split in two."""
    yc = lambda i: (B[i][1] + B[i][3]) / 2
    return any(abs(yc(i) - yc(j)) <= 0.5 * mh and min(B[i][2], B[j][2]) - max(B[i][0], B[j][0]) <= 0
               for i in a for j in b)


def _dense_order(ix, B, mh):
    """Reading order for a dense page (newspaper): column blocks, ordered by Breuel's rules for right-to-left
    text: A before B if they share x and A is above, or A lies wholly right of B and no third block between them
    in height shares x with both. Topological sort, the highest and then rightmost first among the free.
    A newspaper of 1978 was read row by row across its 7-8 columns before: 15-22 % of line ends ran on to the right line."""
    bl = _merge_interleaved(_blocks(ix, B, mh), B, mh)
    R = [(min(B[i][0] for i in b), min(B[i][1] for i in b), max(B[i][2] for i in b), max(B[i][3] for i in b)) for b in bl]
    n = len(bl)
    xo = lambda a, b: min(R[a][2], R[b][2]) - max(R[a][0], R[b][0]) > 0.2 * mh
    before = [set() for _ in range(n)]       # before[b]: blocks that must come before b
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            if xo(a, b):
                if (R[a][1] + R[a][3]) / 2 < (R[b][1] + R[b][3]) / 2:
                    before[b].add(a)
            elif R[a][0] >= R[b][2] - 0.2 * mh:         # a wholly right of b
                lo, hi = min(R[a][1], R[b][1]), max(R[a][3], R[b][3])
                if not any(c != a and c != b and xo(c, a) and xo(c, b) and lo < (R[c][1] + R[c][3]) / 2 < hi
                           for c in range(n)):
                    before[b].add(a)
    done, out = set(), []
    while len(done) < n:
        free = [b for b in range(n) if b not in done and before[b] <= done]
        if not free:      # a cycle: take the highest left
            free = [b for b in range(n) if b not in done]
        b = min(free, key=lambda b: (R[b][1] // (2 * mh), -R[b][2]))
        done.add(b); out += bl[b]
    return out


def _rows(ix, B, mh):
    """Rows top to bottom (centres within half a median line height), right to left inside a row."""
    rows, cur = [], []
    for i in sorted(ix, key=lambda i: (B[i][1] + B[i][3]) / 2):
        yc = (B[i][1] + B[i][3]) / 2
        if cur and abs(yc - cur[-1][0]) > 0.5 * mh:
            rows.append(cur); cur = []
        cur.append((yc, i))
    if cur:
        rows.append(cur)
    return [i for row in rows for _, i in sorted(row, key=lambda p: -(B[p[1]][0] + B[p[1]][2]))]


# x per y: how far a gutter leans on a page a little aslant (a 4 px gutter closes over 400 px at 0.01)
LEANS = tuple(s * k / 200 for k in range(1, 9) for s in (1, -1))


def _row_widths(ix, B, mh, T, whole) -> list[float]:
    """How much of its column each row fills, sorted. A row of two pieces counts as one if `whole`, or if the pieces are
    the halves of couplets: a page of couplets beside another (an open book of verse) is as much a column as a page of
    prose, though each half-line is short."""
    rows, cur = [], []
    for i in sorted(ix, key=lambda i: B[i][1] + B[i][3]):
        if cur and B[i][1] + B[i][3] - B[cur[0]][1] - B[cur[0]][3] > mh:
            rows.append(cur); cur = []
        cur.append(i)
    rows = [sorted(r, key=lambda i: -B[i][0]) for r in rows + [cur] if r]
    two = [r for r in rows if len(r) == 2]
    whole = whole or (len(two) >= 3 and _couplets([r[0] for r in two], [r[1] for r in two], B, mh, T))
    w = [[B[i][2] - B[i][0] for i in r] for r in rows]
    return sorted(x for r in w for x in ([sum(r)] if whole and len(r) == 2 else r))


def _rule_cuts(ix, B, mh, gutters, rl) -> list[float]:
    """y where printed rules end a section of columns: a horizontal rule that runs across a gutter, and the end of a
    column rule where a white band crosses all the columns that is taller than the usual white between two rows of one
    of the two columns beside the rule (RULE_END line heights more). The usual white is taken inside a column: on a scan
    whose two columns do not stand row beside row the only bands across both are the ones between the sections, and
    the band's own usual height said nothing (a generated page of three sections stayed two columns read whole, 32 %
    of its words in order). Two sections of two columns only 0.7 line heights apart cannot be told from a paragraph's end
    by the white alone, but the first one's column rule stops there and the next one's starts. Only a gap
    of the rule that lies in the white itself counts (RULE_ROW: it may reach a text row past it on either side): where
    the rule is missing beside a few rows of text it is worn; a rule that stops while the text goes on for long
    (RULE_GONE) has ended."""
    yc = [(B[i][1] + B[i][3]) / 2 for i in ix]
    out = []
    for r in rl.h:
        y = (r[2] + r[3]) / 2
        if any(r[0] < gl - mh and r[1] > gr + mh for gl, gr in gutters) and min(yc) < y < max(yc):
            out.append(y)
    s = sorted(ix, key=lambda i: B[i][1])
    bands, bottom = [], B[s[0]][3]
    for i in s[1:]:
        if B[i][1] > bottom:
            bands.append((bottom, B[i][1]))
        bottom = max(bottom, B[i][3])
    mid = lambda r: (r[2] + r[3]) / 2
    for gl, gr in gutters:
        own = [r for r in rl.v if gl - 0.5 * mh <= mid(r) <= gr + 0.5 * mh]
        if not own:
            continue
        # the columns right and left of this gutter, each up to the next gutter
        lo = max([g[1] for g in gutters if g[1] <= gl] or [float("-inf")])
        hi = min([g[0] for g in gutters if g[0] >= gr] or [float("inf")])
        xc = lambda i: (B[i][0] + B[i][2]) / 2
        hs = []
        for side in ([i for i in s if lo < xc(i) < gl], [i for i in s if gr < xc(i) < hi]):
            hs += [max(0.0, B[j][1] - B[i][3]) for i, j in zip(side, side[1:])]
        if len(hs) < 3:
            continue
        hs.sort()
        usual = hs[len(hs) // 2]
        for a, b in bands:
            if b - a < usual + RULE_END * mh:
                continue
            # the rule stops in this band, or at most a text row before it, and starts again in it, or at most a row
            # after it. A rule missing beside more rows than that is worn, not ended (two whole columns with a taller
            # white after row 14 and no rule left beside rows 15-18 were read as two sections)
            if any(a - RULE_ROW * mh <= r[1] <= b + 0.5 * mh and a - 0.5 * mh <= q[0] <= b + RULE_ROW * mh and q[0] > r[1]
                   for r in own for q in own if q is not r):
                out.append((a + b) / 2)
                continue
            # or it stops here and the text goes on without it for long: at least RULE_GONE line heights and half of
            # what the rule had run so far. The generator's stacked sections have a rule beside one section and none
            # beside the next (columns-0: without this 54 % of its words in order fell to 32 %); four rows
            # left bare under fourteen ruled ones are a worn rule
            two = [i for i in s if lo < xc(i) < hi]
            for r in own:
                if a - RULE_ROW * mh <= r[1] <= b + 0.5 * mh:           # its lower end, the text below
                    on = min([q[0] for q in own if q[0] > r[1]] + [max([B[i][3] for i in two if B[i][1] >= b] or [b])])
                    ran = sum(q[1] - q[0] for q in own if q[1] <= r[1])
                elif a - 0.5 * mh <= r[0] <= b + RULE_ROW * mh:         # its upper end, the text above
                    on = max([q[1] for q in own if q[1] < r[0]] + [min([B[i][1] for i in two if B[i][3] <= a] or [a])])
                    ran = sum(q[1] - q[0] for q in own if q[0] >= r[0])
                else:
                    continue
                if abs(on - (a + b) / 2) - (b - a) / 2 >= max(RULE_GONE * mh, 0.5 * ran):
                    out.append((a + b) / 2)
                    break
    return out


RULE_END, RULE_ROW, RULE_GONE = 0.25, 1.5, 4.0


def _white_cuts(columns, B, mh) -> list[float]:
    """y where a section of columns ends with no rule and little white: every column has a taller white
    between two of its rows at the same height, and no column has one anywhere else. A paragraph's end leaves such a
    white too, but paragraphs end at different heights in different columns: where even one white of one column has no
    partner in the others, nothing is cut. The white is measured from row middle to row middle (SECTION line heights
    more than the column's usual step), which a line without tall letters does not change as it changes the gap."""
    tall = []
    for m in columns:
        rows = []
        for i in sorted(m, key=lambda i: B[i][1] + B[i][3]):
            y = (B[i][1] + B[i][3]) / 2
            if rows and y - rows[-1][0] <= 0.5 * mh:
                rows[-1] = (rows[-1][0], rows[-1][1], max(rows[-1][2], B[i][3]))
            else:
                rows.append((y, B[i][1], B[i][3]))
        if len(rows) < 2 * SECTION_ROWS:
            return []
        step = sorted(b[0] - a[0] for a, b in zip(rows, rows[1:]))
        usual = step[len(step) // 2]
        tall.append([(a[2], b[1]) for k, (a, b) in enumerate(zip(rows, rows[1:]))
                     if b[0] - a[0] >= usual + SECTION * mh and SECTION_ROWS <= k + 1 <= len(rows) - SECTION_ROWS])
        # a taller white among a column's first or last rows (a heading, a signature) is no section's end, and no partner
        if any(b[0] - a[0] >= usual + SECTION * mh and not SECTION_ROWS <= k + 1 <= len(rows) - SECTION_ROWS
               for k, (a, b) in enumerate(zip(rows, rows[1:]))):
            return []
    if not tall or not tall[0]:
        return []
    out = []
    for a, b in tall[0]:
        lo, hi = a, b
        for t in tall[1:]:
            near = [w for w in t if min(w[1], hi) - max(w[0], lo) > -0.25 * mh]
            if len(near) != 1:
                return []
            lo, hi = max(lo, near[0][0]), min(hi, near[0][1])
        out.append((lo + hi) / 2)
    if any(len(t) != len(out) for t in tall):
        return []
    return out


SECTION, SECTION_ROWS = 0.35, 3


def _close_or_rows(ix, B, mh, rules, T, narrow, rl, close):
    """Rows; but the lines beside the gutters of `close` (khatkhan/columns.py) column by column, in their place among the rows."""
    if close and narrow:
        from khatkhan.columns import regions
        x0, x1 = min(B[i][0] for i in ix), max(B[i][2] for i in ix)
        got = regions(ix, B, mh, [g for g in close if x0 < g.x < x1], lambda r, l: _couplets(r, l, B, mh, T),
                      lambda c: _order(c, B, mh, 1, rules, T, narrow, rl=rl))
        if got:
            own = {i for _, seq in got for i in seq}; k = len(B); B = B + [frame for frame, _ in got]
            return [j for i in _rows([i for i in ix if i not in own] + list(range(k, len(B))), B, mh) for j in (got[i - k][1] if i >= k else [i])]
    return _rows(ix, B, mh)


def _ycut(ix, B, mh, depth, rules, T, narrow, rl=None, head=False, close=None):
    """Rows, unless a white band across the page (YCUT line heights at least) parts it: then each part is ordered on its
    own. Rows of the parts are the rows of the whole, so only a part that shows columns reads differently: a
    newspaper page of 1967 has headlines and pictures' titles over most of its width above two text columns, which hid the
    gutters, and its columns were read across line by line."""
    s = sorted(ix, key=lambda i: B[i][1])
    best, at, bottom = 0.0, None, B[s[0]][3]
    for k in range(1, len(s)):
        g = B[s[k]][1] - bottom
        if g > best:
            best, at = g, k
        bottom = max(bottom, B[s[k]][3])
    if at is None or best < YCUT * mh:
        # no white band, but a printed rule across most of the width: a masthead above it, the columns below
        if rl and rl.h:
            x0, x1 = min(B[i][0] for i in ix), max(B[i][2] for i in ix)
            yc = lambda i: (B[i][1] + B[i][3]) / 2
            for r in sorted(rl.h, key=lambda r: r[2] + r[3]):
                y = (r[2] + r[3]) / 2
                up, down = [i for i in s if yc(i) < y], [i for i in s if yc(i) >= y]
                if up and down and min(r[1], x1) - max(r[0], x0) >= RULE_ACROSS * (x1 - x0):
                    return _order(up, B, mh, depth + 1, rules, T, narrow, part=True, rl=rl, close=close) + \
                        _order(down, B, mh, depth + 1, rules, T, narrow, part=True, rl=rl, close=close)
        # nor a rule: a masthead's lines may still stand over the gutter of the columns right under it (a title, a
        # date row: 4 lines over the gutter of two columns of 21 rows are more than a tenth, and the columns were read
        # across, row by row). The page is tried without its top rows, one more at a time, until what is left shows
        # columns. `head`: only where no gutter was seen at all; lines taken for couplets, a form or a table stay rows (the
        # same test on fewer lines may say otherwise: a page of verse came out as two columns under its first rows)
        if head and narrow and depth == 0 and len(s) >= 2 * YCUT_LINES + 1:
            yc = lambda i: (B[i][1] + B[i][3]) / 2  # noqa: E731
            t = sorted(s, key=yc)
            for k in range(1, len(t) - 2 * YCUT_LINES + 1):
                if yc(t[k]) - yc(t[k - 1]) <= 0.5 * mh:         # inside a row
                    continue
                if k > HEAD_LINES:
                    break
                o = _order(t[k:], B, mh, depth + 1, rules, T, narrow, part=True, rl=rl, probe=True)
                if o is not None:
                    return _rows(t[:k], B, mh) + o
        return _close_or_rows(ix, B, mh, rules, T, narrow, rl, close)
    return _order(s[:at], B, mh, depth + 1, rules, T, narrow, part=True, rl=rl, close=close) + \
        _order(s[at:], B, mh, depth + 1, rules, T, narrow, part=True, rl=rl, close=close)


# On (decided 2026-12-19: most people bring modern scans and photos, where two columns under a full-width title are
# common). It reads a front page of 1967 right (line ends 61.8 -> 98.2 %) and PersianML image_026's two columns right
# column first, which lowers bench.score's PersianML page order 51.3 -> 51.1 % (Kendall's tau 0.729 -> 0.728) only
# because that page's truth is typed straight across both columns; no text changes anywhere.
BANDS = True

# A part's columns must be running text: YCUT_LINES lines each at least, and lines COLUMN_WIDTH line heights long at the
# median. A part is narrower than the page, so the fifth-of-the-width test lets more through: PersianML's image_051, a
# letter, had its date and number (3 lines) taken as a column beside the letterhead, and a generated table of names and
# values (table-17, short cells, 7-10 rows) was read label column first, then value column.
YCUT, YCUT_LINES = 1.5, 6
HEAD_LINES = 12         # a masthead has no more lines than this
RULE_ACROSS = 0.6       # of the lines' width: a printed rule this long parts a page as a white band does


def _order(ix, B, mh, depth, rules, T=None, narrow=False, lean=0.0, part=False, rl=None, probe=False, close=None):
    """`lean`: boxes were moved sideways by that much per pixel of height, to stand a leaning gutter upright; then None
    is the answer when the page shows no columns. `probe`: None too when these lines show no columns as they stand."""
    rows = (lambda head=False: None) if lean or probe else \
        (lambda head=False: _ycut(ix, B, mh, depth, rules, T, narrow, rl, head, close) if BANDS else _rows(ix, B, mh))
    if len(ix) < 6 or depth > 3:
        return None if lean or probe else _rows(ix, B, mh)
    x0, x1 = min(B[i][0] for i in ix), max(B[i][2] for i in ix)
    W = x1 - x0
    short = [i for i in ix if B[i][2] - B[i][0] < 0.6 * W]
    if len(short) < 6:
        return rows()
    # x-coverage of the narrower lines, in bins of a fifth of a line height; a gutter is a run of bins at least 0.3
    # line heights wide that at most a tenth of the busiest bin's lines cross. Not "no line at all": Sur-e
    # Esrafil's centred running head sits right over the gutter, and so do short centred headings.
    step = max(1.0, mh / (10 if narrow else 5))
    nb = int(W / step) + 1
    pad = 0.25 * mh if narrow else 0.0       # the detector's margin around a line, which hides a narrow gutter
    cnt = [0] * (nb + 1)                     # +1 where a line begins, -1 after it ends, then summed up
    for i in short:
        k0, k1 = int((B[i][0] + pad - x0) / step), min(nb, int((B[i][2] - pad - x0) / step) + 1)
        if k1 > k0:
            cnt[k0] += 1; cnt[k1] -= 1
    cnt = list(itertools.accumulate(cnt))[:nb]
    low = 0.1 * max(cnt)
    runs, gaps, a, k = [], [], None, 0      # coverage runs, and the gaps of at least 0.3 line heights between them
    while k < nb:
        if cnt[k] > low:
            a = k if a is None else a
            k += 1
            continue
        e = k
        while e < nb and cnt[e] <= low:
            e += 1
        if a is not None and e < nb and (e - k) * step >= (0.2 if narrow else 0.3) * mh:
            gl, gr = x0 + k * step, x0 + e * step
            runs.append((x0 + a * step, gl)); a = None
            gaps.append((e - k) * step >= 3 * mh or any(gl - 0.5 * mh <= x <= gr + 0.5 * mh for x in rules))
        k = e
    if a is not None:
        runs.append((x0 + a * step, x1))
    if narrow and not lean and depth == 0 and len(runs) < 2:
        mid = (min(b[1] for b in B) + max(b[3] for b in B)) / 2
        for v in LEANS:
            d = [v * ((b[1] + b[3]) / 2 - mid) for b in B]
            o = _order(ix, [(b[0] + e, b[1], b[2] + e, b[3]) for b, e in zip(B, d)], mh, 0, rules, T, True, v)
            if o is not None:
                return o
    # A printed rule in the middle of the page splits it even when no gap shows: Sur-e Esrafil's front pages have a
    # band of three boxes under the masthead that runs across the gutter, so the narrow lines cover it everywhere
    # (and their columns were read across, line by line); the band's lines cross the rule and become rows.
    mids = [r for r in rules if x0 + 0.25 * W < r < x1 - 0.25 * W]
    # (a streak of a photocopier beside a gutter that does show is no rule: only a page without any gap is split so)
    ruled = bool(mids) and not lean and not (narrow and len(runs) == 2) and not (len(runs) >= 3 or (len(runs) == 2 and gaps and gaps[0]))
    if ruled:
        runs, gaps = [(x0, mids[0] - 0.25 * mh), (mids[0] + 0.25 * mh, x1)], [True]
    # Two columns need a wide gap or a printed rule (else they may be the halves of couplets); three or more are
    # text columns whatever their gaps (a generated three-column page stands 1.7 line heights apart, unruled).
    if len(runs) >= 3:
        cols = runs
    else:
        cols = runs if gaps and (gaps[0] or narrow) else []
    unsure = narrow and len(cols) == 2 and not gaps[0]         # two columns, or the halves of couplets
    if len(cols) < 2:
        return rows(not runs[1:])
    gutters = [(cols[k][1], cols[k + 1][0]) for k in range(len(cols) - 1)]
    span = [i for i in ix if any(B[i][0] < gl - 0.5 * mh and B[i][2] > gr + 0.5 * mh for gl, gr in gutters)]
    sset = set(span)
    member = {k: [] for k in range(len(cols))}
    for i in ix:
        if i not in sset:
            c = (B[i][0] + B[i][2]) / 2
            member[min(range(len(cols)), key=lambda k: 0 if cols[k][0] <= c <= cols[k][1]
                       else min(abs(c - cols[k][0]), abs(c - cols[k][1])))].append(i)
    pieces = narrow and not unsure and len(cols) == 2    # rows may come in pieces: an exam's answers, couplets
    apart = pieces and not _level(member[1], member[0], B, mh)       # a table's rows run level through both columns
    for k, (a, b) in enumerate(cols):                    # running text, not a form's or table's cells
        w = b - a
        ws = sorted(B[i][2] - B[i][0] for i in member[k]) if not pieces else _row_widths(member[k], B, mh, T, apart)
        # a rule-split column may hold a band's short boxes and masthead scraps (Sur-e Esrafil's front pages: median
        # 363-382 px of a 678-702 px column), so it needs lines filling only 40 % of it
        if w < 0.2 * W or len(ws) < 3 or ws[len(ws) // 2] < (0.4 if ruled else 0.6) * w:
            return rows()
        if part and (len(ws) < YCUT_LINES or ws[len(ws) // 2] < COLUMN_WIDTH * mh):
            return rows()
        if unsure and (len(ws) < 4 or w < COLUMN_WIDTH * mh or ws[len(ws) // 2] < 0.75 * w):
            return rows()
    # also with a rule between them: some books print one between the halves (Nezam Qari's Divan-e Albase, p. 129). Then
    # each half must fill its column, or it is the spine of an open book with couplets on both pages
    fills = lambda k: np.median([B[i][2] - B[i][0] for i in member[k]]) >= 0.6 * (cols[k][1] - cols[k][0])
    # and whatever the gap: a screen page of the Shahnameh (PersianML image_069) sets its couplets' halves 4 line heights
    # apart; poems set 3-7 letter sizes apart were read down the right halves, then the left (15 of 20 clean pages)
    if unsure or (narrow and T and len(cols) == 2 and fills(0) and fills(1)):
        if _couplets(member[1], member[0], B, mh, T):
            return rows()
    if len(span) > 0.5 * len(ix):
        return rows()
    yc = lambda i: (B[i][1] + B[i][3]) / 2
    groups, cur = [], []                     # gutter-crossing lines at one height are one row, read right to left
    for i in sorted(span, key=yc):
        if cur and yc(i) - yc(cur[-1]) > 0.5 * mh:
            groups.append(cur); cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    # A white band across the whole width (YCUT line heights, as in _ycut) ends the columns above it, as a crossing row
    # does: a page of two sections of two columns, one under the other, was read down the right column through both
    # sections, then the left (generated pages of columns, 25 of 356 lines out of order on 10 pages)
    cuts = []
    if BANDS:
        s = sorted(ix, key=lambda i: B[i][1])
        bottom = B[s[0]][3]
        for i in s[1:]:
            if B[i][1] - bottom >= YCUT * mh:
                cuts.append((bottom + B[i][1]) / 2)
            bottom = max(bottom, B[i][3])
    if rl:
        cuts += _rule_cuts(ix, B, mh, gutters, rl)
    stops = sorted([(min(yc(i) for i in g), g) for g in groups] + [(y, None) for y in cuts], key=lambda e: e[0])
    mid = lambda r: (r[2] + r[3]) / 2  # noqa: E731
    if narrow and not (rl and any(gl - 0.5 * mh <= mid(r) <= gr + 0.5 * mh for r in rl.v for gl, gr in gutters)):
        # between two such stops the columns may still be two sections, one close under the other (_white_cuts). Not
        # beside a printed column rule: there the rule says where a section ends (_rule_cuts), and where it is worn
        more, lo = [], float("-inf")
        for at, g in stops + [(float("inf"), None)]:
            hi = at - 0.5 * mh if g else at
            more += _white_cuts([[i for i in member[k] if lo <= yc(i) < hi] for k in member], B, mh)
            lo = max(yc(i) for i in g) + 0.5 * mh if g else hi
        stops = sorted(stops + [(y, None) for y in more], key=lambda e: e[0])
    # a band ends half a line above a crossing row, and column lines at the row's height join the row: Sur-e
    # Esrafil's page number sits 8 px above its centred title, and came out before it, ahead of the issue number
    out, lo, used = [], float("-inf"), set()
    for at, g in stops + [(float("inf"), None)]:
        hi = at - 0.5 * mh if g else at
        for k in sorted(member, key=lambda k: -cols[k][1]):      # right to left
            band = [i for i in member[k] if lo <= yc(i) < hi and i not in used]
            used.update(band)
            out += _order(band, B, mh, depth + 1, rules, T, narrow, rl=rl, close=close)
        if g:
            top = max(yc(i) for i in g) + 0.5 * mh
            row = g + [i for k in member for i in member[k] if hi <= yc(i) < top and i not in used]
            used.update(row)
            out += sorted(row, key=lambda i: -(B[i][0] + B[i][2]))
            lo = top
        else:
            lo = hi
    return out

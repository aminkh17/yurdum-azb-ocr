"""Is a line Nastaliq? A tiny net over the line's ink, in ONNX Runtime on the CPU, about a millisecond a line or less.

    from khatkhan.script import Finder
    f = Finder(path)                              # nastaliq.onnx, 50 KB: in a release folder, or finder_path()
    p = f.line(crop)                              # chance that one line crop (BGR, as the reader cuts it) is Nastaliq
    flags = f.page(crops)                         # one bool a line, after the page's vote

Why: k5c reads Nastaliq very badly (IranNastaliq 95 % of words wrong) yet types 10-19 % of such lines as if it were
sure. Until a reader of its own exists, a Nastaliq line is kept as a picture of the scan and never typed.

The net sees the line as the reader cuts it, made ink 1.0 on paper 0.0 by Otsu's threshold, cut to its ink and
scaled to 32 px high, at most the middle 512 px of it (16 line heights: plenty to see the script). Four 3x3
convolutions (8, 16, 24, 32 channels, three 2x2 poolings), then the mean and the maximum over the line, one weight
each: 12,000 weights. Trained by bench/nastaliq.py on the CPU (10 minutes) on 48,000 generated lines, half Nastaliq
(IranNastaliq 2.001, Noto Nastaliq Urdu) and half in 166 other fonts, with the generator's sizes, print damage and
phone optics, and each line made a little wider or narrower, bolder or thinner, softer and paler as it is learnt:
without that the net learnt its fonts by heart and raised twice the false alarms on pages (2026-12-18).
Rules over the same picture (which way the edges lean, how the ink sits on the height, the lean of joined letter
groups) were tried first: a logistic model over 36 such numbers found 93 % of the Nastaliq lines of unseen fonts at
30 false alarms per 1,000 other lines, the first net 98 % at 16.

On whole pages (vote()): a scrap of one or two letters is not judged alone, a line read as a number never counts,
and on a page where most lines are Nastaliq the rest need less.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

H = 32
MAXW = 512


def ink(crop: np.ndarray) -> np.ndarray | None:
    """The line as ink 1.0 on paper 0.0, cut to its ink and scaled to H px high; None for an empty crop."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if g.shape[0] < 4 or g.shape[1] < 4:
        return None
    if g.shape[0] > 2 * H:                        # bring it near H first: the threshold and the cut then cost little
        s = 2 * H / g.shape[0]
        g = cv2.resize(g, (max(4, int(g.shape[1] * s)), 2 * H), interpolation=cv2.INTER_AREA)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if m.mean() > 127:                            # light letters on a dark ground
        m = 255 - m
    ys, xs = np.nonzero(m)
    if len(xs) < 8:
        return None
    # the ink box without the outer 1 % of the ink above and below: a neighbour line's clipped letters are not the line
    y0, y1 = np.percentile(ys, [1, 99]).astype(int)
    x0, x1 = xs.min(), xs.max()
    if y1 - y0 < 3:
        return None
    m = m[y0:y1 + 1, x0:x1 + 1]
    w = max(4, int(round(m.shape[1] * H / m.shape[0])))
    return cv2.resize(m, (min(w, 40 * H), H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def window(a: np.ndarray) -> np.ndarray:
    """The middle MAXW px of a long line, its width rounded up to a multiple of 8 with paper."""
    if a.shape[1] > MAXW:
        o = (a.shape[1] - MAXW) // 2
        a = a[:, o:o + MAXW]
    W = max(16, -(-a.shape[1] // 8) * 8)
    x = np.zeros((1, 1, H, W), np.float32)
    x[0, 0, :, :a.shape[1]] = a
    return x


def finder_path(model_dir: Path | str | None = None) -> Path:
    """The finder's weights: nastaliq.onnx in the reader's own folder (a release carries it), else
    KHATKHAN_DATA/models/nastaliq-finder/nastaliq.onnx."""
    import os
    if model_dir is not None and ((Path(model_dir) / "nastaliq.onnx").exists() or not os.environ.get("KHATKHAN_DATA")):
        return Path(model_dir) / "nastaliq.onnx"         # an installed Khatkhan has no KHATKHAN_DATA: there or nowhere
    from khatkhan import paths
    return paths.sub("models", "nastaliq-finder", "nastaliq.onnx")


class Finder:
    # Chosen on the tuning halves (bench/nastaliq.py grid): with v0, a bar of 0.8 or 0.7 found 1-3 more of 269
    # Nastaliq lines for 2-3 times the false alarms on PersianML and the generated pages, and so did a lower bar for
    # lines the reader is unsure of
    LINE = 0.9          # a line alone is Nastaliq from this chance on
    PAGE = 0.5          # ... and from this one on a page where most lines are
    MOST = 0.5          # "most": this share of the page's lines (of those the net could judge)
    UNSURE = 0.9        # the bar for a line the reader scored under SURE (the same: a lower one did not pay)
    SURE = 0.9          # as khatkhan/document.py LINE_CONF

    def __init__(self, model: Path | str | None = None, threads: int = 1):
        import onnxruntime as ort
        p = Path(model) if model else finder_path()
        opts = ort.SessionOptions(); opts.log_severity_level = 3
        opts.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])

    def line(self, crop: np.ndarray) -> float:
        return self.judge(crop)[0]

    def judge(self, crop: np.ndarray) -> tuple[float, float]:
        """(chance the line is Nastaliq, its ink's width over its height)."""
        a = ink(crop)
        if a is None:
            return 0.0, 0.0
        z = float(self.net.run(None, {"x": window(a)})[0][0])
        return float(1 / (1 + np.exp(-z))), a.shape[1] / H

    def page(self, crops: list, texts: list | None = None) -> list[bool]:
        """texts: what the reader made of each line, if read already (see vote)."""
        pa = np.array([self.judge(c) for c in crops], np.float32).reshape(-1, 2)
        return vote(pa[:, 0], pa[:, 1], texts).tolist()


SHORT = 2.0         # ink width over height under which a line alone is not judged: one or two letters, a bullet


def numeric(text: str) -> bool:
    """Read as fewer than three letters (numbers, dates, signs): every font draws digits alike, and the finder learnt
    Nastaliq from lines of Persian letters only (blurred table numbers in phone photos came out at 0.9-1.0 with v1).
    A form's label beside its number («تلفن: ۸۵۲۵۰» in Nastaliq) still counts as letters."""
    return sum(c.isalpha() for c in text) < 3


def vote(p: np.ndarray, aspect: np.ndarray, texts: list | None = None, conf: list | None = None,
         line: float | None = None, unsure: float | None = None) -> np.ndarray:
    """Nastaliq or not for each of a page's lines from their chances, ink shapes and readings. A scrap shorter than
    SHORT says nothing about its script (a newspaper's crossword letters, bullets and arrows came out at 0.9-1.0 with
    v0): it is Nastaliq only on a page where most of the lines long enough to judge are. A line read as mostly digits
    never is."""
    if len(p) == 0:
        return np.zeros(0, bool)
    p = np.asarray(p, np.float32)
    line = Finder.LINE if line is None else line
    unsure = Finder.UNSURE if unsure is None else unsure
    if texts is not None:
        p = np.where([numeric(t) for t in texts], 0.0, p)
    # a line the reader itself is unsure of needs less: sending it to the pictures costs little, as it would be shown
    # as unsure anyway
    bar = np.full(len(p), line, np.float32)
    if conf is not None:
        bar = np.where(np.asarray(conf) < Finder.SURE, np.minimum(bar, unsure), bar)
    long = np.asarray(aspect) >= SHORT
    most = long.sum() >= 3 and (p[long] >= bar[long]).mean() >= Finder.MOST
    if most:
        return p >= Finder.PAGE
    return long & (p >= bar)

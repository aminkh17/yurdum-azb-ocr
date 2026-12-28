"""What several benchmarks share: the readings' files, the line finder with its reader, and drawn lines of made-up text.

Used by bench/nreader.py, bench/nconvert.py and bench/nastaliq.py. Moved here unchanged: the lines drawn, the boxes found and the
scores are the same as before (2026-12-28).
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np

from khatkhan import paths
from khatkhan.reader import Reader

THREADS = 4
KHATKHAN = "khatkhan-k5c"
BIG = 44             # the ink height, in px, lines are drawn at before they are brought down


# ----------------------------------------------------------------------------------------------------------------
# Files and the reader

def rows(f: Path) -> list[dict]:
    return [json.loads(l) for l in open(f, encoding="utf-8")] if f.exists() else []


def session(path, threads=THREADS):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.log_severity_level = 3
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


class _Timed:
    """Counts the milliseconds spent in recognize and the lines read since the last reset."""
    def reset(self):
        self.rec_ms, self.n_lines = 0.0, 0

    def recognize(self, crops):
        t0 = time.perf_counter()
        out = super().recognize(crops)
        self.rec_ms += 1000 * (time.perf_counter() - t0); self.n_lines += len(crops)
        return out


class _Base(Reader):
    """khatkhan.reader.Reader with the same thread count for the line finder as for the reader (Reader gives the line
    finder every core)."""
    def __init__(self, words: bool, threads: int):
        super().__init__(paths.sub("models", KHATKHAN), threads=threads)
        if not words:
            self.words = None
        self.detect(np.full((64, 64, 3), 255, np.uint8))         # sets the detector's own thresholds
        self._det = session(self.det_path, threads)


class TimedKhatkhan(_Timed, _Base):
    pass


def warm(r):
    """Five readings of one small line, so that the first measured line is not the slow one."""
    r.reset()
    img = np.full((48, 400, 3), 255, np.uint8); cv2.putText(img, "123", (40, 40), 0, 1, (0, 0, 0), 2)
    for _ in range(5):
        r.recognize([img])
    r.reset()
    return r


def reader(variant: str = "k5c", threads: int = THREADS):
    """k5c: khatkhan-k5c without the word model; k5c+words: with it."""
    return warm(TimedKhatkhan(variant.endswith("+words"), threads))


def pct(v, q):
    return float(np.percentile(np.asarray(v, float), q)) if len(v) else float("nan")


# ----------------------------------------------------------------------------------------------------------------
# Drawn lines

def drawable(font) -> set[str]:
    """Characters a font can show: a first set had empty boxes where a font lacked the en dash or ۀ."""
    c = font.cmap
    return c | ({"ی"} if "ي" in c else set()) | ({"ک"} if "ك" in c else set()) | {"\u200c", " "}


def texts():
    """next(ok): the next text whose characters are all in ok."""
    from generator.generate import wiki
    from generator.text import digits, wiki_sentences
    known = set(wiki())
    rng = random.Random(20261215)
    plain, num = [], []
    for s in wiki_sentences(paths.sub("text", "wiki", "fa-00001.parquet"), 200000, random.Random(99)):
        if s in known or re.search(r"[A-Za-zً-ْ]", s):
            continue
        w = s.split()
        if len(w) < 5:
            continue
        k = rng.randint(0, len(w) - 5)
        t = " ".join(w[k:k + rng.randint(5, 9)])
        (num if re.search(r"\d", t) else plain).append(t)
    R = rng.randint

    def field():
        sep = rng.choice(["٬", ",", "."])
        v = rng.choice([
            f"تاریخ: {R(1380, 1405)}/{R(1, 12):02d}/{R(1, 30):02d}", f"شماره نامه: {R(10, 999)}/{R(1000, 99999)}",
            f"مبلغ: {R(1, 999)}{sep}{R(0, 999):03d}{sep}000 ریال", f"تلفن: 0{R(21, 87)}-{R(10000000, 99999999)}",
            f"کد ملی: {R(10**9, 10**10 - 1)}", f"کد پستی: {R(10**9, 10**10 - 1)}", f"ساعت {R(1, 23)}:{R(0, 59):02d} الی {R(1, 23)}:30",
            f"تعداد {R(2, 900)} عدد به ارزش {R(100, 9999)}000 تومان", f"شماره پرونده {R(1000, 9999)}{R(100, 999)} مورخ {R(1380, 1405)}/{R(1, 12)}/{R(1, 30)}"])
        return digits(v, rng.choice(["fa"] * 4 + ["en"]))

    def take(i, ok):
        while True:
            t = field() if i % 5 == 4 else num.pop() if i % 2 else plain.pop()
            if set(t) <= ok:
                return t
    return take


def draw(font, lines, seed):
    """A page of lines at ink height BIG on average: (image, per line ink box)."""
    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    ft0 = font.get(64, 400 if font.variable else None)
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    ar = not {"ی", "ک"} <= font.cmap           # old Mac faces have the Arabic ي ك only; the scorer folds them
    shown = [t.replace("ی", "ي").replace("ک", "ك") if ar else t for t in lines]
    hs = [(lambda b: b[3] - b[1])(d.textbbox((0, 0), t, font=ft0, direction="rtl", anchor="rs")) for t in shown]
    size = max(8, round(64 * BIG / float(np.median(hs))))
    ft = font.get(size, 400 if font.variable else None)
    bbs = [d.textbbox((0, 0), t, font=ft, direction="rtl", anchor="rs") for t in shown]
    W = int(max(b[2] - b[0] for b in bbs)) + 6 * BIG
    lead = int(max(b[3] - b[1] for b in bbs) + 0.9 * BIG)
    H = lead * len(lines) + 5 * BIG
    im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
    boxes, y = [], int(2.5 * BIG)
    for t, b in zip(shown, bbs):
        x, base = W - 3 * BIG - int(rng.uniform(0, 1) * 0.1 * BIG), int(y - b[1])
        d.text((x, base), t, font=ft, fill=(15, 15, 15), direction="rtl", anchor="rs")
        boxes.append((x + b[0], base + b[1], x + b[2], base + b[3])); y += lead
    return np.asarray(im)[:, :, ::-1].copy(), boxes


def _quad(b):
    return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]


def pick(found, truth):
    """The detected quad that holds a truth line whole and little else, or None."""
    tx0, ty0 = truth.min(0); tx1, ty1 = truth.max(0); h = ty1 - ty0
    for q in found:
        x0, y0 = q.min(0); x1, y1 = q.max(0)
        if abs(x0 - tx0) <= 0.8 * h and abs(x1 - tx1) <= 0.8 * h and (y1 - y0) <= 2.0 * h \
                and min(y1, ty1) - max(y0, ty0) >= 0.7 * h:
            return q
    return None


def unseen_faces(out: Path):
    """The "unseen display" faces. Oi and Blaka are OFL; the four macOS faces are cut out of the system's own files and
    stay in KHATKHAN_DATA."""
    import urllib.request
    from fontTools.ttLib import TTFont
    out.mkdir(parents=True, exist_ok=True)
    for n in ("Oi", "Blaka"):
        f = out / f"{n}-Regular.ttf"
        if not f.exists():
            f.write_bytes(urllib.request.urlopen(f"https://github.com/google/fonts/raw/main/ofl/{n.lower()}/{n}-Regular.ttf").read())
    for n, src, k in (("DiwanKufi", "Diwan Kufi.ttc", 0), ("Farah", "Farah.ttc", 0), ("Sana", "Sana.ttc", 0), ("Muna-Black", "Muna.ttc", 4)):
        if not (out / f"{n}.ttf").exists():
            TTFont(f"/System/Library/Fonts/Supplemental/{src}", fontNumber=k).save(out / f"{n}.ttf")

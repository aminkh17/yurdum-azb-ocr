"""Training lines for the Nastaliq reader: printed Nastaliq, with some ordinary lines among them.

    python -m generator.nastaliq sheet OUT [--stretch 1.5]   # a contact sheet of the stream to look at
    python -m generator.nastaliq speed                       # lines a second on one core

`Nastaliq(seed, stretch).at(i)` is line i of a seeded stream, like generator.generate.Generator, which it wraps:
  - P_PLAIN (15 %) of lines are the ordinary generator's own line i (its fonts, forms, sizes and damage), so the
    reader does not fall apart when the script finder sends it an ordinary line;
  - the rest are drawn by render.line, with its page, print, crop and camera damage, in one of the Nastaliq faces
    below; the text is a half-line of verse (P_VERSE) or the ordinary stream's Wikipedia and form lines.
Printed Nastaliq is in practice the computer font IranNastaliq, so it is drawn most; two Urdu
faces are there for variety only: Nastaliq as Urdu is set looks so unlike the Iranian cut that it teaches little about it.

Fonts: none of them is committed. IranNastaliq's own licence text says "all rights reserved" (unclear: train and test
only, never committed nor pages drawn with it); Noto Nastaliq Urdu is OFL.

No Latin letters in Nastaliq lines: IranNastaliq draws them, but printed Nastaliq (verse, titles, names) hardly ever
holds them, and the ordinary lines keep the reader from forgetting them.

Verse: half-lines (misra) of the Ganjoor books in KHATKHAN_DATA/ganjoor, every one through the evaluation filter
(generator.lines.Exclude). Poems whose Ganjoor id ends in 0 are kept for the dev and test lines (bench/nreader.py)
and never drawn here.

Sizes: the ink box of a Nastaliq line is about twice as tall as its letter bodies (the slope of each word and the
long tails), so the ordinary 6-10 px band would leave letters 3-5 px high: nothing a label could be read from. Ink
heights here are 12-64 px (`heights`).

stretch: every line, Nastaliq or not, ends `stretch` times as wide as the 48-px crop (runs B and D); the reader
reads with the same stretch (rec.json, khatkhan/reader.py).
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from pathlib import Path

import cv2

from generator import fonts as FT
from generator import render
from generator.generate import MAX_ASPECT, Generator
from generator.text import clean
from khatkhan import bidi, paths

P_PLAIN = 0.15
P_VERSE = 0.45
# (path, weight among the Nastaliq lines). macOS's DecoType Nastaleeq Urdu was meant for variety, but through
# libraqm it leaves Persian letters unjoined («ناحی ه», «بپ رداخت», 2026-12-18): wrong shapes under right labels, so
# it is left out. Held out: IranNastaliq 1.001 (fonts/test-nastaliq, the test). Gulzar (fonts/dev-nastaliq, the dev
# set) is never drawn as a Nastaliq line, but it is also in fonts/train, so about 0.2 % of all lines (the ordinary
# ones) have been in it since k5c: a little seen, not unseen (found 2026-12-22). IranNastaliq 3.09 (bought by the author) is in fonts/nastaliq-train, outside fonts/train, so the
# ordinary stream does not draw it: run F asks only what a second Iranian face does for the Nastaliq reader,
# whose error on the unseen 1.001 was 4-5 times that on the trained 2.001 (run E, 11.3 against 2.3 %).
FONTS = (
    (("fonts", "train", "IranNastaliq.ttf"), 0.40),               # version 2.001
    (("fonts", "nastaliq-train", "IranNastaliq-v3.ttf"), 0.40),   # version 3.09
    (("fonts", "train", "NotoNastaliqUrdu[wght].ttf"), 0.20),
)
# the control of run F: run E's faces, as many more steps, so that what the steps bring is not credited to 3.09
if os.environ.get("KHATKHAN_NASTALIQ_FACES") == "E":
    FONTS = ((("fonts", "train", "IranNastaliq.ttf"), 0.80), (("fonts", "train", "NotoNastaliqUrdu[wght].ttf"), 0.20))
LATIN = re.compile(r"[A-Za-z]")
HELD = 0          # Ganjoor poem ids ending in this digit: dev and test text only


def font_list():
    out = []
    for p, w in FONTS:
        path = Path(p) if isinstance(p, str) else paths.sub(*p)
        # a missing face would silently shift the shares and make the run a different one
        assert path.exists(), f"missing Nastaliq font {path}"
        out.append((FT.Font(path), w))
    return out


def heights(rng):
    f = rng.random()
    if f < 0.30:
        return rng.uniform(12, 20), "12-20"
    if f < 0.75:
        return rng.uniform(20, 36), "20-36"
    return rng.uniform(36, 64), "36-64"


def verses(held: bool = False, ok=None) -> list[str]:
    """Half-lines of verse from the Ganjoor books on this machine, cleaned, through the evaluation filter. held: only
    the poems kept for dev and test (id ending in HELD), else only the others."""
    from generator.lines import Exclude
    ex = Exclude.load()
    out = []
    for f in sorted(paths.sub("ganjoor").glob("*/poems.jsonl")):
        for l in open(f, encoding="utf-8"):
            p = json.loads(l)
            if (p["id"] % 10 == HELD) != held:
                continue
            for v in p.get("verses", []):
                t = clean(v[-1])
                if 2 <= len(t.split()) <= 12 and len(t) <= 70 and (ok is None or set(t) <= ok) and not ex.bad(t):
                    out.append(t)
    return sorted(set(out))


class Nastaliq:
    def __init__(self, seed: int, stretch: float = 1.0, p_plain: float = P_PLAIN):
        self.seed, self.stretch, self.p_plain = seed, stretch, p_plain
        self.base = Generator(seed)
        fl = font_list()
        self.fonts, self.weights = [f for f, _ in fl], [w for _, w in fl]
        ok = set(self.base.chars) | {" "}
        self.verse = verses(False, ok)

    def widen(self, im):
        if self.stretch == 1.0:
            return im
        return cv2.resize(im, (max(1, round(im.shape[1] * self.stretch)), im.shape[0]), interpolation=cv2.INTER_LINEAR)

    def at(self, i: int):
        """(crop at height 48, widened by stretch; visual label; meta) for line i."""
        rng = random.Random(self.seed * 1_000_033 + i)
        if rng.random() < self.p_plain:
            im, vis, meta = self.base.at(i)
            return self.widen(im), vis, dict(meta, nastaliq=False)
        lines = self.base.lines
        lines.rng = random.Random(rng.random())
        while True:
            if rng.random() < P_VERSE:
                t, extras = rng.choice(self.verse), {}
            else:
                _, t, extras = next(lines)
                if LATIN.search(t):
                    continue
            font = rng.choices(self.fonts, self.weights)[0]
            r = render.line(rng, "fa", t, extras, [font], lambda: next(lines)[1], self.base.pad, None, heights)
            if r is not None and r[0].shape[1] / r[0].shape[0] <= MAX_ASPECT:
                im, vis, meta = r
                return self.widen(im), vis, dict(meta, nastaliq=True)


def sheet(out: Path, n: int = 40, stretch: float = 1.0):
    import numpy as np
    g = Nastaliq(7, stretch)
    rows = []
    for i in range(n):
        im, vis, meta = g.at(i)
        im = im[:, :1400]
        c = np.full((62, 1400, 3), 255, np.uint8); c[:48, 1400 - im.shape[1]:] = im
        cv2.putText(c, f"{meta['font'][:24]} {meta.get('height', '')} {'+'.join(meta['print'] + meta['photo'])[:60]}",
                    (4, 59), 0, 0.35, (150, 0, 0), 1)
        rows.append(c)
        print(i, meta["font"], bidi.to_logical(vis) if hasattr(bidi, "to_logical") else vis)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "nastaliq-sheet.png"), np.vstack(rows))


def speed(n: int = 300):
    g = Nastaliq(3)
    t0 = time.perf_counter()
    for i in range(n):
        g.at(i)
    print(f"{n / (time.perf_counter() - t0):.1f} lines a second on one core")


if __name__ == "__main__":
    if sys.argv[1] == "sheet":
        st = float(sys.argv[sys.argv.index("--stretch") + 1]) if "--stretch" in sys.argv else 1.0
        sheet(Path(sys.argv[2]), stretch=st)
    elif sys.argv[1] == "speed":
        speed()

"""The fonts lines are drawn in, split into train and test folders.

    python -m generator.fonts        # which files in fonts/train are drawn with, and why not the others

Any font file put into KHATKHAN_DATA/fonts/train (.ttf or .otf) is drawn with, your own too: training teaches the reader a
typeface and does not pass the font on.

    load("train") reads KHATKHAN_DATA/fonts/train only; the held-out test fonts (official-letter look-alikes no
    training line ever saw, generator/fetch.py) are in fonts/test and only load("test") reads them.

A font is used when it has every Persian letter and digit (NEED_FA) and a weight of at least 300; each line is then
drawn in a font that has all of that line's characters (pick).

**Ring and dot zero.** 15 of the 61 training fonts draw the Persian zero ۰ as a ring (a hole inside), the rest as a
dot. A line holding ۰ draws a ring-zero font three times as often as its share, because the joint reader read a
form's ring zero as the Arabic five ٥; and a line holding an Arabic-Indic digit is never drawn in a ring-zero font
(the ring would be both ۰ and ٥ in one line, two labels for one shape).
"""
from __future__ import annotations

import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from khatkhan import paths

NEED_FA = set("ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیآأئؤء۰۱۲۳۴۵۶۷۸۹،؛؟")
NEED_LAT = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789@.:/-")
# Display faces: kept for variety (headings, letterheads) but drawn a quarter as often.
RARE = ("Lalezar", "Lemonada", "PlaypenSans", "Changa", "ReemKufi", "Kufam", "BalooBhaijaan", "Mirza", "Lateef",
        # display and hand faces of the IR set, Nastaliq, and Mac's Kufi and decorative faces: seen in titles and
        # signs, seldom in running text
        "IRAban", "IRAmir", "IRArshia", "IRDastNevis", "IRDavat", "IREntezar", "IRFarnaz", "IRJadid", "IRKamran",
        "IRKhorasan", "IRMaryam", "IRMashhad", "IRMehr", "IRMomtaz", "IRNarges", "IRShiraz", "IRTabassom",
        "IRTehran", "IRZeytoon", "IRElham", "IRPooya", "IRSina", "IRFerdosi", "IranNastaliq", "BMorvarid",
        "KufiStandardGK", "Nadeem", "Baghdad", "DecoTypeNaskh", "CourierNew")
WEIGHTS = {"Thin": 100, "ExtraLight": 200, "Light": 300, "Regular": 400, "Medium": 500, "SemiBold": 600,
           "Bold": 700, "ExtraBold": 800, "Black": 900}
RING_BOOST = 3.0
MIN_WEIGHT = 300
AR_DIGITS = set("٠١٢٣٤٥٦٧٨٩")


class Font:
    def __init__(self, path):
        from fontTools.ttLib import TTFont
        f = TTFont(path, lazy=True)
        cm = f.getBestCmap()
        self.cmap = set(chr(c) for c in cm)
        if "glyf" in f:
            # A character the font lists but draws as nothing is not in the font: 30 of the 169 training fonts do that
            # with «±» and 10 with «٪», and k6 learned from them to read «±» in a wide gap. An empty glyph
            # alone does not say so: some fonts build a letter from parts while shaping, so it is drawn to be sure.
            loca, order = f["loca"], f.getReverseGlyphMap()
            empty = [chr(c) for c, g in cm.items() if loca[order[g]] == loca[order[g] + 1] and not chr(c).isspace()
                     and unicodedata.category(chr(c))[0] in "LNPS"]
            if empty:
                ft = ImageFont.truetype(str(path), 40, layout_engine=ImageFont.Layout.RAQM)
                self.cmap -= {c for c in empty if ft.getmask(c).getbbox() is None}
        if {"–", "-"} <= self.cmap:
            # the IR fonts draw the en dash as a low bar shorter than their hyphen: it looks like a full stop
            ft = ImageFont.truetype(str(path), 80, layout_engine=ImageFont.Layout.RAQM)
            w = [b[2] - b[0] if (b := ft.getmask(c).getbbox()) else 0 for c in "–-"]
            if w[0] < w[1]:
                self.cmap.discard("–")
        self.path, self.name = str(path), path.stem
        self.variable = "fvar" in f
        self.axes = {a.axisTag: (a.minValue, a.defaultValue, a.maxValue) for a in f["fvar"].axes} if self.variable else {}
        f.close()
        self.weight = next((w for k, w in WEIGHTS.items() if self.name.endswith("-" + k)), 400)
        self.cache = {}
        self._ring, self._same, self._sign = None, {}, {}

    def get(self, size, wght=None):
        key = (size, wght)
        if key not in self.cache:
            ft = ImageFont.truetype(self.path, size, layout_engine=ImageFont.Layout.RAQM)
            if self.variable and wght is not None and "wght" in self.axes:
                lo, _, hi = self.axes["wght"]
                vals = []
                for a in ft.get_variation_axes():
                    tag = a.get("name", b"")
                    tag = tag.decode(errors="ignore") if isinstance(tag, bytes) else tag
                    vals.append(min(max(wght, lo), hi) if tag.lower().startswith(("weight", "wght")) else a["default"])
                ft.set_variation_by_axes(vals)
            self.cache[key] = ft
        return self.cache[key]

    @property
    def ring_zero(self) -> bool:
        """Whether ۰ is drawn with a hole inside: more than two connected regions of paper around it."""
        if self._ring is None:
            self._ring = False
            if "۰" in self.cmap:
                im = Image.new("L", (160, 160), 0)
                ImageDraw.Draw(im).text((40, 120), "۰", font=self.get(80), fill=255, anchor="ls")
                self._ring = cv2.connectedComponents((np.asarray(im) <= 128).astype(np.uint8))[0] > 2
        return self._ring


    def same(self, a: str, b: str) -> bool:
        """Whether two characters are drawn alike and in the same place."""
        if (a, b) not in self._same:
            def bm(t):
                im = Image.new("L", (160, 160), 0)
                ImageDraw.Draw(im).text((40, 110), t, font=self.get(80), fill=255, anchor="ls")
                return np.asarray(im) > 128
            x, y = (bm(a), bm(b)) if {a, b} <= self.cmap else (np.zeros(1, bool), np.zeros(1, bool))
            self._same[a, b] = bool(x.any() and (x & y).sum() > 0.95 * (x | y).sum())
        return self._same[a, b]

    def number_sign(self, s: str) -> bool:
        """Whether «٬» or «٫» between two Persian digits looks like itself and not like the font's comma: the thousands sign
        stands clearly higher than the comma, the decimal sign is a longer stroke or hangs lower. Many fonts draw one or
        both as a comma on the line, some only between digits (Estedad, Sahel, Shabnam, Tanha): of 149 training fonts 103
        may draw «٬» and 101 «٫» (2026-12-24, k7 preparation)."""
        if s not in self._sign:
            def box(c):
                im = Image.new("L", (400, 200), 0)
                ImageDraw.Draw(im).text((80, 120), f"۷{c}۷", font=self.get(80), fill=255, anchor="ls")
                n, _, st, _ = cv2.connectedComponentsWithStats((np.asarray(im) > 128).astype(np.uint8))
                if n != 4:                # the piece between the two digits; joined or in parts, nothing can be said
                    return None
                _, y, _, h, _ = sorted(st[1:].tolist(), key=lambda r: r[0] + r[2] / 2)[1]
                return y, h
            x, c = (box(s), box(",")) if {s, ",", "۷"} <= self.cmap else (None, None)
            self._sign[s] = x is not None and c is not None and (
                x[0] + x[1] / 2 < c[0] + c[1] / 2 - 8 if s == "٬" else x[1] >= 1.25 * c[1] or x[0] + x[1] >= c[0] + c[1] + 6)
        return self._sign[s]

    @property
    def latin_digits(self) -> bool:
        """Whether ۰-۹ are drawn as Latin digits (Zain; its «،» and «٪» are Latin too)."""
        return self.name.startswith("Zain")

    @property
    def persian_ascii(self) -> bool:
        """Whether 0-9 are drawn as Persian digits. The old B-fonts do (Lotus, Nazanin, Zar, Titr, Traffic, Yekan,
        Morvarid as fetched 2026-11-27): a line with Latin digits drawn in one would show ۱۲۳ under the label 123.
        Their «%» is a «٪» too."""
        return not self.latin_digits and all(self.same(a, b) for a, b in ("1۱", "2۲", "3۳", "7۷", "8۸"))


def folder(split: str):
    return paths.sub("fonts", {"train": "train", "test": "test", "foreign": "foreign"}[split])


def files(split: str) -> list:
    """The .ttf files, then the .otf files, each by name."""
    return [p for end in ("ttf", "otf") for p in sorted(folder(split).glob(f"*.{end}"))]


def load_foreign() -> list[Font]:
    """Fonts for other scripts (generator/fetch.py FOREIGN): no Persian needed, they draw only the unreadable words."""
    return [Font(p) for p in sorted(folder("foreign").glob("*.ttf"))]


def load(split: str) -> list[Font]:
    from PIL import features
    if not features.check("raqm"):
        raise SystemExit("Pillow has no libraqm: on macOS `brew install fribidi` and run with DYLD_LIBRARY_PATH=/opt/homebrew/lib")
    fonts = [f for f in (Font(p) for p in files(split)) if NEED_FA <= f.cmap and f.weight >= MIN_WEIGHT]
    assert fonts, f"no fonts in {folder(split)}: run python -m generator.fetch"
    return fonts


def report(split: str = "train"):
    """Which font files the generator will draw with, and why not the others."""
    n = 0
    for p in files(split):
        try:
            f = Font(p)
        except Exception as e:  # noqa: BLE001  (whatever a broken file makes fontTools or Pillow say)
            print(f"no    {p.name}: cannot be opened, take it out of the folder ({e})"); continue
        gone = sorted(NEED_FA - f.cmap)
        why = f"lacks {' '.join(gone)}" if gone else f"too thin (weight {f.weight})" if f.weight < MIN_WEIGHT else ""
        n += not why
        print(f"no    {p.name}: {why}" if why else f"yes   {p.name}" + ("  (drawn a quarter as often)" if f.name.startswith(RARE) else ""))
    print(f"{n} of {len(files(split))} files in {folder(split)} are drawn with")


# ۴ ۶ ۷ in their Urdu shapes, and a ۵ drawn as a plain ring, which is another font's ۰
URDU = ("Gulzar", "NotoNastaliqUrdu", "BalooBhaijaan2", "NotoNaskhArabicUI")
RING_FIVE = ("IRDavat", "IRShiraz", "IRTehran", "KufiStandardGK", "ReemKufi")
# characters some fonts draw like another one, which the reader would then learn to mistake for it: (written, looks like).
# 33 fonts draw the Arabic ٤٥٦ as ۴۵۶, 12 draw «٫» as «,» or «٬»
LOOKS = [("٤", "۴"), ("٥", "۵"), ("٦", "۶"), ("٫", ","), ("٫", "٬"), ("%", "٪"), ("٪", "%")]
# The signs inside numbers, by shape and not by place (Font.number_sign): a comma on the line between Persian digits was
# labelled «٬», «٫» or «,» depending on the font, so the reader could only guess which, and a guessed «٫» makes a thousands
# number a decimal one. k6 on clean 40 px print in the held-out fonts read the sign of «۷,۷۳۴,۶۱۲» wrong on 82 of 150
# lines after a label, 51 of them with a «٫» (2026-12-24). With this a comma on the line is always «,».


def shows(f, need: set) -> bool:
    """Does the font draw these characters as what they are? What it draws as something else would be a wrong label;
    found by an audit of 6,000 training lines on 2026-12-24, some 2.5 % of them."""
    if not need <= f.cmap or AR_DIGITS & need and f.ring_zero:
        return False
    if set("0123456789%") & need and f.persian_ascii or set("۰۱۲۳۴۵۶۷۸۹٫٬،٪") & need | AR_DIGITS & need and f.latin_digits:
        return False
    if set("۴۶۷") & need and f.name.startswith(URDU) or "۵" in need and f.name.startswith(RING_FIVE):
        return False
    return not any(a in need and f.same(a, b) for a, b in LOOKS) and all(f.number_sign(s) for s in "٬٫" if s in need)


def pick(rng, fonts, text):
    need = set(text) - {" ", "‌"}
    ok = [f for f in fonts if shows(f, need)]
    if not ok:
        return None
    w = [0.25 if f.name.startswith(RARE) else 1.0 for f in ok]
    if "۰" in text:
        w = [x * (RING_BOOST if f.ring_zero else 1.0) for x, f in zip(w, ok)]
    return rng.choices(ok, weights=w)[0]


if __name__ == "__main__":
    report()

"""Whole generated pages with every text line's box, to fine-tune the line finder (PP-OCRv6 small det).

    python -m generator.pages sample OUT N [--seed S]     # N pages as OUT/img/*.jpg and OUT/boxes.jsonl, and a sheet

Why: on PersianML's printed pages a third of the words k3 gets wrong are words the line finder never found
(2026-11-27): dense newspaper columns run together, tables read as tall blocks, tiny print and big headings missed.
The stock detector learnt mostly Chinese and English pages.

A page is a stack of blocks on paper, right to left: headings, paragraphs in one to three columns (with tight word
spacing sometimes, as in justified newspaper print), numbered lists, form rows (label, leader, value), tables with or
without rules, pictures with and without captions, rules, page numbers. Every piece of text a line finder should
return as one box is drawn as one segment, and its box is the union of its words' ink boxes: a prose line, a heading,
a table cell, a form row's label and its value (apart when the gap between them is wide). Then print damage, and
either a scan (a small rotation) or a phone photo (perspective, a background round the page, uneven light), and the
page is brought to 500-2000 px on its long side (PersianML's web JPEGs are 500-800 px wide). The boxes go through the
same transforms, as four-corner quads.

Text order inside a line does not matter here (only where the ink is), so words are drawn one by one right to left.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from generator import fields as F
from generator import fonts as FT
from generator import render
from generator.generate import Generator, wiki
from generator.lines import digits as to_digits


def _rtl_box(d, xr, base, word, ft):
    """Ink box of a word drawn with its right edge at xr on baseline base."""
    return d.textbbox((xr, base), word, font=ft, direction="rtl", anchor="rs")


_ARABIC, _LTR = re.compile("[\u0600-\u06ef\u06fa-\u06ff]"), re.compile("[A-Za-z0-9۰-۹]")


def printed_order(text: str) -> str:
    """The text a line of these pages shows. Page.segment draws a line word by word from the right,
    which is right for Persian words and for lone numbers, but a run that starts with a Latin word (an IBAN in groups,
    an ISBN, an English phrase) runs left to right in print, so drawn that way it stands reversed on the page: the
    truth takes it as it stands. (Found on the first reading, 2026-12-23: 2 of Khatkhan's 10 wrong numbers without a flag
    on the clean pages were groups of such a run, read as printed.) European digits after a Latin word follow it
    (UAX #9, W7)."""
    w, out, i = text.split(), [], 0
    while i < len(w):
        j = i + 1
        if re.search("[A-Za-z]", w[i]) and not _ARABIC.search(w[i]):
            while j < len(w) and _LTR.search(w[j]) and not _ARABIC.search(w[j]):
                j += 1
        out += reversed(w[i:j]); i = j
    return " ".join(out)


class Page:
    def __init__(self, rng, gen: Generator, sentences: list[str]):
        self.rng, self.gen, self.sent = rng, gen, sentences
        self.W = rng.randint(1100, 2300)
        self.H = int(self.W * rng.uniform(1.25, 1.5))
        self.bg = render.paper(rng) if rng.random() < 0.5 else (rng.randint(238, 255),) * 3
        self.fg = render.ink(rng, self.bg) if rng.random() < 0.3 else (rng.randint(0, 40),) * 3
        self.img = Image.new("RGB", (self.W, self.H), self.bg)
        self.d = ImageDraw.Draw(self.img)
        self.boxes: list[tuple[float, float, float, float]] = []
        self.texts: list[str] = []         # the words drawn in each box, logical order (for reader training)
        fonts = gen.fonts
        self.body_font = self._font("این متن فارسی است ۱۲۳۴۵۶۷۸۹۰")
        self.body = rng.choice([rng.randint(12, 20), rng.randint(18, 34), rng.randint(26, 44)]) * self.W // 1600
        self.body = max(self.body, 9)
        self.mx = int(self.W * rng.uniform(0.04, 0.1))
        self.y = int(self.H * rng.uniform(0.03, 0.08))
        self.fonts = fonts

    def _font(self, text):
        f = FT.pick(self.rng, self.gen.fonts, text)
        return f or self.gen.fonts[0]

    def ft(self, size, bold=False, font=None):
        f = font or self.body_font
        w = (700 if bold else 400) if f.variable else None
        return f.get(max(int(size), 6), w)

    # ---------------------------------------------------------------- drawing
    def segment(self, xr, base, words, ft, gap, fill=None, record=True, font=None):
        """Draw words right to left from xr; returns (left x, ink box) and records the box."""
        f = font or self.body_font
        x, box, drawn = xr, None, []
        for w in words:
            if not w or not (set(w) - {"‌"}) <= f.cmap | {" "}:
                continue
            b = _rtl_box(self.d, x, base, w, ft)
            if b[2] <= b[0]:
                continue
            if b[0] < self.mx / 3:     # a word that would run off the page is not drawn: the line ends there
                break
            self.d.text((x, base), w, font=ft, fill=fill or self.fg, direction="rtl", anchor="rs")
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
            drawn.append(w)
            x = b[0] - gap
        if box and record:
            self.boxes.append(box); self.texts.append(" ".join(drawn))
        return x, box

    def words_fit(self, words, ft, width, gap):
        """How many of words fit on one line of the given width."""
        tot, n = 0, 0
        for w in words:
            lw = ft.getlength(w, direction="rtl")
            if n and tot + gap + lw > width:
                break
            tot += (gap if n else 0) + lw; n += 1
        return max(n, 1)

    def room(self, h):
        return self.y + h < self.H * 0.95

    # ---------------------------------------------------------------- blocks
    def heading(self):
        rng = self.rng
        # newspaper headlines run to 6x the body text and heavier (PersianML image_031): d1 at 1.4-3.2x missed them
        size = self.body * (rng.uniform(1.4, 3.2) if rng.random() < 0.6 else rng.uniform(3.2, 6.0))
        font = self._font(" ".join(self.sent[0].split()[:3])) if rng.random() < 0.4 else self.body_font
        ft = self.ft(size, bold=rng.random() < 0.7, font=font)
        words = rng.choice(self.sent).split()[: rng.randint(2, 8)]
        if not self.room(size * 1.8):
            return False
        width = sum(ft.getlength(w, direction="rtl") for w in words) + size * 0.3 * len(words)
        xr = self.W - self.mx if rng.random() < 0.6 else int((self.W + min(width, self.W - 2 * self.mx)) / 2)
        self.y += int(size * 1.2)
        self.segment(xr, self.y, words, ft, size * 0.3, font=font)
        self.y += int(size * rng.uniform(0.4, 0.9))
        return True

    def prose(self, cols=None):
        rng = self.rng
        cols = cols or rng.choices([1, 2, 3], [5, 3, 2])[0]
        gutter = int(self.body * rng.uniform(1.0, 3.0))
        cw = (self.W - 2 * self.mx - gutter * (cols - 1)) / cols
        ft = self.ft(self.body)
        tight = rng.random() < 0.25
        gap = self.body * (rng.uniform(0.05, 0.18) if tight else rng.uniform(0.22, 0.4))
        lead = self.body * rng.uniform(1.25, 1.9)
        n_lines = rng.randint(3, 25)
        n_lines = min(n_lines, int((self.H * 0.95 - self.y) / lead) - 1)
        if n_lines < 2:
            return False
        rule = rng.random() < 0.3 and cols > 1
        y0 = self.y
        for c in range(cols):
            xr = self.W - self.mx - c * (cw + gutter)
            words = " ".join(rng.choice(self.sent) for _ in range(12)).split()
            if rng.random() < 0.1:     # digits inside prose
                words.insert(rng.randint(0, 10), to_digits(str(F.num(rng, 1, 99999)), F.digit_kind(rng)))
            y = y0
            for k in range(n_lines):
                y += lead
                n = self.words_fit(words, ft, cw, gap)
                line, words = words[:n], words[n:]
                if not line:
                    break
                last = k == n_lines - 1 and rng.random() < 0.6
                g = gap
                if not last and len(line) > 1:     # justified: spread the words over the column
                    lw = sum(ft.getlength(w, direction="rtl") for w in line)
                    g = max(gap, min((cw - lw) / (len(line) - 1), self.body * 1.2))
                if last:
                    line = line[: max(1, len(line) // rng.randint(1, 3))]
                self.segment(xr, y, line, ft, g)
            if rule and c < cols - 1:
                xl = xr - cw - gutter / 2
                self.d.line([(xl, y0 + lead * 0.3), (xl, y0 + lead * (n_lines + 0.3))], fill=self.fg, width=1)
        self.y = int(y0 + lead * (n_lines + rng.uniform(0.5, 1.5)))
        return True

    def numbered(self):
        rng = self.rng
        ft = self.ft(self.body)
        lead = self.body * rng.uniform(1.3, 1.9)
        n = rng.randint(3, 10)
        if not self.room(lead * (n + 1)):
            return False
        start = rng.randint(1, 5)
        mark = rng.choice(["- ", "– ", ") ", ". ", "-"])
        kind = F.digit_kind(rng)
        for i in range(n):
            self.y += int(lead)
            words = rng.choice(self.sent).split()[: rng.randint(3, 12)]
            num = to_digits(str(start + i), kind) + mark.strip()
            together = rng.random() < 0.7
            x, _ = self.segment(self.W - self.mx, self.y, ([num] if together else []) + words, ft, self.body * 0.3,
                                record=together)
            if not together:     # the number set apart, a box of its own
                self.segment(self.W - self.mx + self.body * 1.5, self.y, [num], ft, 0)
        self.y += int(lead * 0.8)
        return True

    def form(self):
        rng = self.rng
        ft = self.ft(self.body)
        lead = self.body * rng.uniform(1.6, 2.6)
        n = rng.randint(3, 12)
        if not self.room(lead * (n + 1)):
            return False
        two = rng.random() < 0.4
        for i in range(n):
            self.y += int(lead)
            for half in range(2 if two else 1):
                xr = self.W - self.mx - half * (self.W - 2 * self.mx) / 2
                _, t, _ = next(self.gen.lines)
                parts = t.split(":", 1) if ":" in t else [rng.choice(F.LABELS), t]
                label = parts[0].split() + [":"] if rng.random() < 0.8 else parts[0].split()
                val = parts[1].split() if len(parts) > 1 else []
                lx, lb = self.segment(xr, self.y, label, ft, self.body * 0.3)
                if not lb:
                    continue
                if rng.random() < 0.4:     # a leader to fill in, no text
                    ln = self.body * rng.uniform(3, 10)
                    self.d.line([(lx - ln, self.y + 2), (lx, self.y + 2)], fill=self.fg, width=1)
                    if rng.random() < 0.5:
                        continue
                    lx -= self.body * rng.uniform(0.5, 2)
                if val:
                    self.segment(lx - self.body * rng.uniform(0.6, 3), self.y, val, ft, self.body * 0.3)
        self.y += int(lead * 0.7)
        return True

    def table(self):
        rng = self.rng
        size = self.body * rng.uniform(0.75, 1.0)
        ft = self.ft(size)
        rows, cols = rng.randint(3, 14), rng.randint(2, 7)
        rh = size * rng.uniform(1.6, 2.4)
        if not self.room(rh * (rows + 1)):
            return False
        kind = F.digit_kind(rng)

        def cell(c):
            f = rng.random()
            if c == 0 or f < 0.35:
                return rng.choice(self.sent).split()[: rng.randint(1, 3)]
            if f < 0.6:
                return [to_digits(F.money(rng, rng.choice(F.CURR)).split()[0], kind)]
            if f < 0.75:
                return [to_digits(f"{rng.randint(1300, 1405)}/{rng.randint(1, 12):02d}/{rng.randint(1, 30):02d}", kind)]
            if f < 0.85:
                return [to_digits(str(rng.randint(0, 999)), kind)]
            return [] if rng.random() < 0.5 else ["-"]
        content = [[cell(c) for c in range(cols)] for _ in range(rows)]
        widths = []
        for c in range(cols):
            w = max((sum(ft.getlength(x, direction="rtl") for x in content[r][c]) + size * 0.3 * len(content[r][c])
                     for r in range(rows)), default=size)
            widths.append(w + size * rng.uniform(1.0, 2.5))
        total = sum(widths)
        if total > self.W - 2 * self.mx:
            k = (self.W - 2 * self.mx) / total
            if k < 0.6:
                return False
            widths = [w * k for w in widths]; total = sum(widths)
        ruled = rng.random() < 0.6
        xr0 = self.W - self.mx if rng.random() < 0.6 else (self.W + total) / 2
        y0 = self.y
        head_shade = rng.random() < 0.4
        for r in range(rows):
            top = y0 + r * rh
            if r == 0 and head_shade:
                self.d.rectangle([xr0 - total, top, xr0, top + rh], fill=tuple(max(0, v - 35) for v in self.bg))
            xr = xr0
            for c in range(cols):
                words = content[r][c]
                pad = size * 0.4
                align = rng.random()
                tw = sum(ft.getlength(x, direction="rtl") for x in words) + size * 0.3 * (len(words) - 1)
                x = xr - pad if align < 0.6 else xr - (widths[c] - tw) / 2
                self.segment(x, top + rh * 0.68, words, ft, size * 0.3)
                xr -= widths[c]
            if ruled:
                self.d.line([(xr0 - total, top), (xr0, top)], fill=self.fg, width=1)
        if ruled:
            yb = y0 + rows * rh
            self.d.line([(xr0 - total, yb), (xr0, yb)], fill=self.fg, width=1)
            x = xr0
            for w in [0] + widths:
                x -= w
                self.d.line([(x, y0), (x, yb)], fill=self.fg, width=1)
        self.y = int(y0 + rows * rh + size * rng.uniform(0.8, 2))
        return True

    def picture(self):
        """A photo or logo without text, sometimes with a caption: a place the finder must leave alone."""
        rng = self.rng
        w = int((self.W - 2 * self.mx) * rng.uniform(0.25, 0.9)); h = int(w * rng.uniform(0.4, 0.9))
        if not self.room(h + self.body * 3):
            return False
        g = np.random.default_rng(rng.randint(0, 2 ** 31))
        lo = cv2.resize(g.uniform(0, 255, (rng.randint(2, 8), rng.randint(2, 8), 3)).astype(np.float32), (w, h))
        hi = g.normal(0, rng.uniform(5, 40), (h, w, 3))
        pic = np.clip(lo + hi, 0, 255).astype(np.uint8)
        for _ in range(rng.randint(0, 6)):
            cv2.circle(pic, (rng.randint(0, w), rng.randint(0, h)), rng.randint(5, max(6, h // 3)),
                       tuple(int(v) for v in g.integers(0, 255, 3)), -1)
        xr = self.W - self.mx if rng.random() < 0.5 else (self.W + w) // 2
        self.img.paste(Image.fromarray(pic), (int(xr - w), int(self.y)))
        self.y += h
        if rng.random() < 0.6:
            size = self.body * 0.8
            self.y += int(size * 1.4)
            self.segment(xr, self.y, rng.choice(self.sent).split()[: rng.randint(3, 10)], self.ft(size), size * 0.3)
        self.y += int(self.body * 1.2)
        return True

    def rule(self):
        self.y += int(self.body * 0.6)
        self.d.line([(self.mx, self.y), (self.W - self.mx, self.y)], fill=self.fg, width=self.rng.randint(1, 3))
        self.y += int(self.body * 0.6)
        return True

    def page_number(self):
        ft = self.ft(self.body * 0.85)
        n = to_digits(str(self.rng.randint(1, 400)), F.digit_kind(self.rng))
        self.segment(self.W / 2 + self.body, self.H - self.body * 1.5, [n], ft, 0)

    def build(self):
        rng = self.rng
        style = rng.choices(["book", "news", "form", "table", "mixed"], [3, 3, 2, 2, 3])[0]
        weights = dict(book=dict(prose=8, heading=2, numbered=1, rule=0.3, picture=0.3),
                       news=dict(prose=8, heading=4, picture=2, rule=1),
                       form=dict(form=6, heading=2, prose=1, table=1, rule=1),
                       table=dict(table=6, heading=2, prose=1, form=1),
                       mixed=dict(prose=3, heading=2, form=2, table=2, numbered=2, picture=1, rule=1))[style]
        if style == "news":
            self.heading()
        fails = 0
        while self.y < self.H * 0.9 and fails < 6:
            b = rng.choices(list(weights), list(weights.values()))[0]
            ok = getattr(self, b)(3 if style == "news" and rng.random() < 0.5 else None) if b == "prose" else getattr(self, b)()
            fails = 0 if ok else fails + 1
        if rng.random() < 0.6:
            self.page_number()
        return self


def finish(rng, page: Page):
    """Print damage, then scan or photo, then the final size. Returns (BGR image, quads Nx4x2)."""
    meta = dict(print=[], photo=[])
    a = cv2.cvtColor(np.asarray(page.img), cv2.COLOR_RGB2BGR)
    a = render.print_damage(rng, a, page.body, page.fg, page.bg, meta)
    # Boxes with the stock detector's margins, not the bare ink: matched to the ink boxes of 780 generated lines it
    # leaves (medians, share of ink height) 0.18 above, 0.07 below, 0.16 each side, and the reader learnt its crops
    # from that detector. d1 trained on bare ink boxes drew tight boxes and lost words (65.9 -> 53.7 %, 2026-11-27).
    def padded(b):
        h = b[3] - b[1]
        return (b[0] - 0.16 * h, b[1] - 0.18 * h, b[2] + 0.16 * h, b[3] + 0.07 * h)
    boxes = [padded(b) for b in page.boxes]
    quads = np.float32([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in boxes]).reshape(-1, 4, 2)
    h, w = a.shape[:2]
    photo = rng.random() < 0.4
    if photo:
        # the page on a desk, seen at a slant: corners pulled in by up to 8 % and a border of background round it
        bd = int(0.08 * max(h, w))
        bgc = tuple(rng.randint(30, 200) for _ in range(3))
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        j = lambda: rng.uniform(0, 0.08)
        dst = np.float32([[bd + j() * w, bd + j() * h], [bd + w - j() * w, bd + j() * h],
                          [bd + w - j() * w, bd + h - j() * h], [bd + j() * w, bd + h - j() * h]])
        m = cv2.getPerspectiveTransform(src, dst)
        a = cv2.warpPerspective(a, m, (w + 2 * bd, h + 2 * bd), flags=cv2.INTER_LINEAR, borderValue=bgc)
    else:
        ang = rng.gauss(0, 0.8)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        m = np.vstack([m, [0, 0, 1]]).astype(np.float32)
        a = cv2.warpPerspective(a, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=tuple(int(v) for v in page.bg[::-1]))
    if len(quads):
        quads = cv2.perspectiveTransform(quads.reshape(-1, 1, 2), m).reshape(-1, 4, 2)
    # final size: long side 500-2000, a third of pages small like web JPEGs
    long = rng.choice([rng.randint(500, 900), rng.randint(900, 1500), rng.randint(1300, 2000)])
    s = min(1.0, long / max(a.shape[:2]))
    if s < 1:
        a = cv2.resize(a, (int(a.shape[1] * s), int(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
        quads = quads * s
    if photo:
        a = render.camera(rng, a, 1, 1, meta)
    elif rng.random() < 0.5:
        q = rng.randint(40, 95)
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return a, quads


class Pages:
    def __init__(self, seed: int, split: str = "train"):
        self.seed = seed
        self.gen = Generator(seed, split)
        self.sent = [s for s in wiki() if len(s.split()) >= 4]

    def at(self, i: int):
        rng = random.Random(self.seed * 7_000_003 + i)
        self.gen.lines.rng = random.Random(rng.random())
        p = Page(rng, self.gen, self.sent).build()
        img, quads = finish(rng, p)
        # boxes too small to matter for the finder (under 3 px high after scaling) are dropped from the labels and
        # marked to ignore, so the loss neither asks for them nor punishes finding them
        h = np.linalg.norm(quads[:, 3] - quads[:, 0], axis=1) if len(quads) else np.zeros(0)
        return img, quads, h < 3


def sample(out: Path, n: int, seed: int):
    out.mkdir(parents=True, exist_ok=True); (out / "img").mkdir(exist_ok=True)
    P = Pages(seed, "test")
    with open(out / "boxes.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            img, quads, ign = P.at(i)
            cv2.imwrite(str(out / "img" / f"{i:05d}.jpg"), img)
            f.write(json.dumps(dict(i=i, quads=quads.round(1).tolist(), ignore=ign.tolist())) + "\n")
            vis = img.copy()
            for q, g in zip(quads, ign):
                cv2.polylines(vis, [q.astype(np.int32)], True, (0, 0, 255) if g else (0, 160, 0), 1)
            cv2.imwrite(str(out / "img" / f"{i:05d}_boxes.jpg"), vis)
    print("pages", n)


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        sample(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1)

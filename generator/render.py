"""Draw one line the way the detector would hand it to the reader: (crop HxWx3 BGR at height 48, visual label, meta).

    line(rng, lang, text, extras, fonts, others, pad) -> a line of text, or None
    comb(rng, fonts, labels, pad)                    -> a number printed one digit per box, or None

A line is drawn with Pillow and libraqm (HarfBuzz shaping, FriBidi order), paragraph direction right to left, then:
  - **On the page.** Neighbour lines above and below (a detector crop often clips their ascenders and descenders),
    table rules beside or under it, paper and ink colours from white office paper to grey cell shading and beige
    low-contrast print. 8 % of lines are drawn with Arabic ي ك, as typed on an Arabic keyboard; the label keeps the
    Persian letters, since the glyphs are the same in the middle of a word.
  - **Fill-in leaders** after a form label (dots, a rule, dashes), inside the detector's box, never in the label.
  - **Print.** At print resolution: toner that spreads or breaks (ink grown or eroded by a pixel), speckle and
    dropouts, a halftone screen on grey print, paper grain and fibre.
  - **The crop.** A small rotation and corner jitter (a detector's quad is rarely exact), cut with the margins the
    PP-OCRv5 detector leaves around Persian lines (generator/pad.py measured them).
  - **The camera.** The ink box ends 6-60 px high, a third of lines 6-10 px (web JPEGs of printed pages are that
    small: PersianML's are 500-800 px wide), by area or bilinear downscale; defocus, the phone's sharpening halo,
    sensor noise, uneven light, JPEG at 30-95. Small lines get the optics seldom and lightly (see camera()).
  - resized to height 48, bilinear, aspect kept, as the reader does.
Each step is drawn with its own probability and named in meta, so a contact sheet can show what a line went
through. Labels are the logical text in visual order (khatkhan.bidi.to_visual): what CTC reading left to right must
emit.
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from generator import fields as F
from generator import fonts as FT
from generator import foreign as FG
from generator.text import digits
from khatkhan import bidi

REC_H = 48


def paper(rng):
    f = rng.random()
    if f < 0.55:
        c = rng.randint(235, 255); return (c, c, c)
    if f < 0.75:   # warm paper, beige box, photo white balance
        b = rng.randint(220, 250); return (b, b - rng.randint(0, 12), b - rng.randint(5, 30))
    if f < 0.9:    # grey table shading
        c = rng.randint(195, 225); return (c, c, c)
    c = rng.randint(170, 240); return (c, c - rng.randint(0, 10), c - rng.randint(0, 20))


def ink(rng, bg):
    f = rng.random()
    if f < 0.7:
        c = rng.randint(0, 50); return (c, c, c)
    if f < 0.85:   # low-contrast grey print
        c = rng.randint(70, min(150, max(bg) - 60)); return (c, c, c)
    return rng.choice([(20, 30, 110), (110, 20, 20), (30, 70, 30), (60, 60, 90)])


def draw_text(d, xy, text, font, fill, bold_fake):
    d.text(xy, text, font=font, fill=fill, direction="rtl", anchor="ls", stroke_width=1 if bold_fake else 0, stroke_fill=fill)


def default_pad(rng, th):
    """Margins around the ink box as fractions of the ink height, when no measured padding is given."""
    return (th * rng.uniform(0.05, 0.35), th * rng.uniform(0.05, 0.35),
            th * rng.uniform(0.1, 0.6), th * rng.uniform(0.1, 0.6))


def target_height(rng):
    # Shares follow real pages. The 4,271 lines found on PersianML's printed pages (read at most 2,560 px) have boxes
    # of 12.8/18.7/23.6/29.6/54.6 px at the 5/25/50/75/95th percentile, text about 1.4 times smaller: some 6 % under
    # 10 px, 40 % 10-16, 45 % 16-30, 10 % above. Until k1 a third of training lines were 6-10 px; k1 read those
    # 15.9 % wrong against 0.7-1.1 % from 16 px up (2,000 unseen lines, 2026-11-26), so the small ones mostly taught
    # guessing. A little more small and large than the pages show, for phones held far or close.
    f = rng.random()
    if f < 0.08:
        return rng.uniform(6, 10), "6-10"
    if f < 0.40:
        return rng.uniform(10, 16), "10-16"
    if f < 0.82:
        return rng.uniform(16, 30), "16-30"
    return rng.uniform(30, 60), "30-60"


def draw_leader(d, x_right, y, length, kind, fg, size):
    """Dots, a rule or dashes running left from x_right on the baseline: a form's space to fill in."""
    if kind == "rule":
        d.line([(x_right - length, y), (x_right, y)], fill=fg, width=max(1, size // 18))
        return
    step = max(3, int(size * (0.28 if kind == "dots" else 0.6)))
    r = max(1, size // 22)
    x = x_right
    while x > x_right - length:
        if kind == "dots":
            d.ellipse([x - r, y - r, x + r, y + r], fill=fg)
        else:
            d.line([(x - step * 0.5, y), (x, y)], fill=fg, width=max(1, size // 20))
        x -= step


def print_damage(rng, a, size, fg, bg, meta):
    g = np.random.default_rng(rng.randint(0, 2 ** 31))
    paper_c = np.array(bg, np.float32)[::-1]             # BGR
    hw = a.shape[:2]
    # The ink mask of the clean line, made only when a step needs it and in integers (the paper colour is whole
    # numbers, so it is the same mask): made on every line in float32 it was 58 % of the generator's time, 2026-11-26.
    clean, mask = a, None

    def inked():
        nonlocal mask
        if mask is None:
            diff = cv2.absdiff(clean, np.full_like(clean, np.array(bg[::-1], np.uint8)))
            mask = (diff.astype(np.int16).sum(2) > 60).astype(np.uint8)
        return mask

    if rng.random() < 0.25:
        k = np.ones((2, 2), np.uint8)
        if rng.random() < 0.5:
            ink2 = cv2.dilate(inked(), k); meta["print"].append("spread")
        else:
            ink2 = cv2.erode(inked(), k) if size > 30 else None; meta["print"].append("thin")
        if ink2 is not None:
            a = np.where(ink2[..., None] > 0, np.array(fg[::-1], np.float32), paper_c).astype(np.uint8)
    if rng.random() < 0.2:                             # toner dropouts inside strokes
        a[(g.random(hw) < rng.uniform(0.02, 0.12)) & (inked() > 0)] = paper_c.astype(np.uint8)
        meta["print"].append("dropout")
    if rng.random() < 0.2:                             # speckle on the paper
        a[g.random(hw) < rng.uniform(0.0005, 0.004)] = np.array(fg[::-1], np.uint8)
        meta["print"].append("speckle")
    if max(fg) > 60 and rng.random() < 0.5:            # grey print as a halftone screen
        period = max(2, size // 10)
        yy, xx = np.mgrid[0:hw[0], 0:hw[1]]
        screen = ((xx % period) < period / 2) ^ ((yy % period) < period / 2)
        a = np.where((inked() > 0)[..., None] & screen[..., None], paper_c.astype(np.uint8), a); meta["print"].append("halftone")
    if rng.random() < 0.35:                            # paper grain and fibre, low and high frequency
        lo = cv2.resize(g.normal(0, 1, (hw[0] // 16 + 2, hw[1] // 16 + 2)).astype(np.float32), (hw[1], hw[0]))
        hi = g.normal(0, 1, hw).astype(np.float32)
        a = np.clip(a.astype(np.float32) + (lo * rng.uniform(2, 7) + hi * rng.uniform(1, 4))[..., None], 0, 255).astype(np.uint8)
        meta["print"].append("paper")
    return a


def camera(rng, im, th, target, meta):
    """The phone: uneven light, defocus, resolution, blur, sharpening halo, noise, JPEG."""
    im = im.astype(np.float32)
    h, w = im.shape[:2]
    if rng.random() < 0.35:
        gr = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(0.85, 1.05), w, dtype=np.float32)
        im *= (gr[::-1] if rng.random() < 0.5 else gr)[None, :, None]; meta["photo"].append("light")
    if rng.random() < 0.25:
        im *= np.float32([rng.uniform(0.85, 1.0), rng.uniform(0.92, 1.0), 1.0])[None, None, :]
    im = np.clip(im, 0, 255).astype(np.uint8)
    # At 6-10 px the downscale alone already takes most of the detail: on the first contact sheet (2026-11-23) a
    # third of those lines, defocused and blurred on top, could not be read by eye, and a label nobody can read off
    # the pixels teaches guessing. Small lines get the optics seldom and lightly.
    small = target < 10
    if rng.random() < (0.1 if small else 0.3):         # defocus before the sensor samples it
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.4, 0.7 if small else 1.2) * th / max(target, 1) * 0.5)
        meta["photo"].append("defocus")
    s = min(1.0, target / th)
    if s < 0.98:
        im = cv2.resize(im, (max(int(w * s), 1), max(int(h * s), 1)), interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
    if rng.random() < (0.1 if small else 0.3):
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.3, 0.5 if small else 0.9)); meta["photo"].append("blur")
    if rng.random() < 0.3:                             # the phone's sharpening: a light halo round each stroke
        bl = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.8, 1.6))
        im = cv2.addWeighted(im, 1 + rng.uniform(0.4, 1.2), bl, -rng.uniform(0.4, 1.2), 0); meta["photo"].append("sharpen")
    if rng.random() < 0.4:
        sig = rng.uniform(2, 6 if small else 10)
        im = np.clip(im.astype(np.float32) + np.random.default_rng(rng.randint(0, 2 ** 31)).normal(0, sig, im.shape), 0, 255).astype(np.uint8)
        meta["photo"].append("noise")
    if rng.random() < 0.65:
        q = rng.randint(50 if small else 30, 95)
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR); meta["photo"].append("jpeg")
    return im


def _cut(rng, a, box, th, pad_model, angle_sd=0.8, jitter_th=None, more=(0.0, 0.0)):
    """The detector-like crop: margins, a small rotation, corner jitter, perspective warp. more: how much taller the
    cut is at the top and at the bottom, as shares of its own height (khatkhan/raised.py, the number reader's cut)."""
    bx0, by0, bx1, by1 = box
    pt, pb, pl, pr = (pad_model or default_pad)(rng, th)
    if more != (0.0, 0.0):
        h = by1 - by0 + pt + pb
        pt, pb = pt + more[0] * h, pb + more[1] * h
    quad = np.float32([[bx0 - pl, by0 - pt], [bx1 + pr, by0 - pt], [bx1 + pr, by1 + pb], [bx0 - pl, by1 + pb]])
    if angle_sd:
        ang = math.radians(rng.gauss(0, angle_sd)); c = quad.mean(0)
        rm = np.float32([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        quad = (quad - c) @ rm.T + c
    quad += np.float32([rng.gauss(0, 0.04 * (jitter_th or th)) for _ in range(8)]).reshape(4, 2)
    cw, ch = int(round(np.linalg.norm(quad[1] - quad[0]))), int(round(np.linalg.norm(quad[3] - quad[0])))
    if cw < 4 or ch < 4:
        return None
    m = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]))
    return cv2.warpPerspective(a, m, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _to48(crop, high=REC_H):
    h, w = crop.shape[:2]
    return cv2.resize(crop, (max(int(math.ceil(high * w / h)), 1), high))


P_FOREIGN = 0.04
P_TIGHT = 0.15     # lines with tight word spacing (see line())   # lines with words of another script beside the Persian (generator/foreign.py)
P_NOTE = 0.06      # lines that get a raised note number, where a word can carry one (see line())
# Of those, the share whose cut takes part of the number's top off. The line finder boxes the words, not what stands over
# them: on 510 real marks the cut kept 75 % of the height (median), while a drawn one was always whole, and k7 read 330 of
# 400 drawn and 1 of 34 real ones. 0 keeps the old lines; train.train --note-cut sets it.
NOTE_CUT = 0.0


def _note(rng, words, font, size, wght, tight):
    """(words, which one carries the number, its parts from right to left as (text, font, box, raised by px, gap before)), or None where the
    line would not read right to left word by word with it."""
    ok = [i for i, w in enumerate(words) if re.fullmatch(r"[«(]?[آ-ی‌ٔأؤئ]{2,}[»)]?[.،؛:؟!]?", w)]
    if not ok:
        return None
    i = rng.choice(ok); w = words[i]
    kind = "0123456789" if re.search(r"[0-9]", " ".join(words)) else "۰۱۲۳۴۵۶۷۸۹"
    n = str(rng.randint(1, 9) if rng.random() < 0.7 else rng.randint(10, 99)).translate(str.maketrans("0123456789", kind))
    if rng.random() < 0.25:
        n = f"({n})"
    if not FT.shows(font, set(n)):
        return None
    a, z = (w[:-1], w[-1]) if w[-1] in ".،؛:" and rng.random() < 0.5 else (w, "")
    new = words[:i] + [a + n + z] + words[i + 1:]
    if " ".join(bidi.to_visual(x) for x in reversed(new)) != bidi.to_visual(" ".join(new)):
        return None
    ft, small = font.get(size, wght), font.get(max(10, round(size * rng.uniform(0.5, 0.7))), wght)
    dd, parts = ImageDraw.Draw(Image.new("L", (1, 1))), []
    for s, f, up in ((a, ft, 0), (n, small, round(size * rng.uniform(0.25, 0.42))), (z, ft, 0)):
        if s:
            parts.append((s, f, dd.textbbox((0, 0), s, font=f, direction="rtl", anchor="ls"), up, round(size * rng.uniform(0.02, 0.08)) if parts else 0))
    return new, i, parts


def line(rng, lang, text, extras, fonts, others, pad_model=None, foreign=None, heights=target_height, raised=False,
         tall=None):
    """foreign: (fonts for other scripts, Latin words) to draw unreadable words beside some lines, or None.
    heights: rng -> (ink height in px, band name); generator/nastaliq.py gives Nastaliq its own.
    tall: (more at the top, more at the bottom, crop height), for the number reader (train/numbers.py), or None."""
    font = FT.pick(rng, fonts, text)
    if font is None:
        return None
    meta = dict(lang=lang, font=font.name, ring_zero=bool(font.ring_zero), print=[], photo=[])
    shown = text
    if rng.random() < 0.08:                            # typed on an Arabic keyboard; the label stays Persian
        shown = shown.replace("ی", "ي").replace("ک", "ك")
        if set(shown) - {" ", "‌"} <= font.cmap:
            meta["print"].append("arabic-keyboard")
        else:
            shown = text
    size = rng.randint(28, 64)
    bold = rng.random() < 0.25
    wght = (rng.choice([700, 800]) if bold else rng.choice([400, 400, 500, 300])) if font.variable else None
    ft = font.get(size, wght)
    bold_fake = bold and not font.variable and font.weight < 600 and rng.random() < 0.5
    bg = paper(rng); fg = ink(rng, bg)
    asc, desc = ft.getmetrics()
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), shown, font=ft, direction="rtl", anchor="ls")
    # Tight word spacing, as in justified newspaper columns and dense print: words drawn one by one with a gap of
    # 0.02-0.18 em instead of the font's space (about 0.25-0.3 em). k2 + PP-OCRv6 lost 1,437 of 18,550 words on the
    # printed PersianML pages inside tokens that run two or more words together (image_009, a 1979 newspaper:
    # «شبکه‌ترورآیت‌الله»; 2026-11-27). Only lines whose words stand plainly right to left: not with Latin letters, nor
    # with a code or a sign that turns inside the sentence («تعداد: ۱-۶۹۴۹۷۷-۰۰۴», drawn word by word, came out the other
    # way round than its label). And never less than the font's own space between two groups of digits: «738 899 0755»
    # was printed «7388990755» under a label with spaces. Until 2026-12-24 each was so on 0.6 % of the lines.
    tight = None
    words = shown.split(" ")
    if len(words) >= 2 and not re.search(r"[A-Za-z]", shown) and rng.random() < P_TIGHT and \
            " ".join(bidi.to_visual(w) for w in reversed(words)) == bidi.to_visual(shown):
        dd = ImageDraw.Draw(Image.new("L", (1, 1)))
        boxes = [dd.textbbox((0, 0), w, font=ft, direction="rtl", anchor="ls") for w in words]
        if all(b[2] > b[0] for b in boxes):
            gaps = [int(size * rng.uniform(0.02, 0.18)) for _ in words[1:]]
            gaps = [max(g, math.ceil(ft.getlength(" "))) if a[-1:].isdigit() and b[:1].isdigit() else g
                    for g, a, b in zip(gaps, words, words[1:])]
            tight = (words, boxes, gaps)
            x0, x1 = 0, sum(b[2] - b[0] for b in boxes) + sum(gaps)
            y0, y1 = min(b[1] for b in boxes), max(b[3] for b in boxes)
            meta["print"].append("tight")
    # A raised note number after a word («است.۲», «شده(۳)»), in its own smaller size above the line, the label having it as
    # plain digits: khatkhan.reader.raised_runs tells them from the numbers on the line. The stream drew none and the real
    # labels often leave them out, and k6 lost 2 of 6 on a journal page (2026-12-24).
    note, y_words = None, y0
    if raised and not extras.get("leader") and not re.search(r"[A-Za-z]", shown) and rng.random() < P_NOTE:
        note = _note(rng, words, font, size, wght, tight)
        if note:
            words, note_at, parts = note
            dd = ImageDraw.Draw(Image.new("L", (1, 1)))
            boxes = [dd.textbbox((0, 0), w, font=ft, direction="rtl", anchor="ls") for w in words]
            boxes[note_at] = (0, min(p[2][1] - p[3] for p in parts), sum(p[2][2] - p[2][0] + p[4] for p in parts), max(p[2][3] - p[3] for p in parts))
            gaps = tight[2] if tight else [math.ceil(ft.getlength(" "))] * (len(words) - 1)
            text = " ".join(w if i != note_at else "".join(p[0] for p in parts).replace("ي", "ی").replace("ك", "ک") for i, w in enumerate(text.split(" ")))
            tight = (words, boxes, gaps)
            x0, x1 = 0, sum(b[2] - b[0] for b in boxes) + sum(gaps)
            y0, y1 = min(b[1] for b in boxes), max(b[3] for b in boxes)
            y_words = min(p[2][1] for p in parts if not p[3])
            y_words = min([y_words] + [b[1] for i, b in enumerate(boxes) if i != note_at])
            meta["print"].append("note"); meta["note_word"] = bidi.to_visual(text.split(" ")[note_at])
    tw = x1 - x0
    if tw <= 0:
        return None
    lead = int(size * rng.uniform(2, 6)) if extras.get("leader") else 0
    pitch = int((asc + desc) * rng.uniform(1.15, 1.7))
    fp = None
    if foreign and foreign[0] and not lead and rng.random() < P_FOREIGN:
        fp = FG.phrase(rng, *foreign)
    fw = 0
    if fp:
        f_drawn, f_label, f_font, f_name = fp
        f_ft = f_font.get(int(size * rng.uniform(0.7, 1.0)), rng.choice([400, 400, 700]) if f_font.variable else None)
        fx0, fy0, fx1, fy1 = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), f_drawn, font=f_ft, anchor="ls")
        f_gap = int(size * rng.uniform(0.3, 1.0)); f_left = rng.random() < 0.5
        fw = fx1 - fx0 + f_gap
        meta["print"].append("foreign:" + f_name)
    W, H = tw + lead + 4 * size + fw, 3 * pitch + 2 * size
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    base_y = H // 2 + asc // 3
    x = 2 * size + lead - x0 + (fw if fp and f_left else 0)
    if tight:
        cur = x + x1
        for i, (w, b, g) in enumerate(zip(tight[0], tight[1], tight[2] + [0])):
            p = cur - b[2]
            if note and i == note_at:
                q = cur
                for s, f, bb, up, sp in parts:
                    q -= sp + bb[2] - bb[0]
                    draw_text(d, (q - bb[0], base_y - up), s, f, fg, bold_fake)
                cur = p + b[0] - g
                continue
            draw_text(d, (p, base_y), w, ft, fg, bold_fake)
            cur = p + b[0] - g
    else:
        draw_text(d, (x, base_y), shown, ft, fg, bold_fake)
    bx_l = bx_r = 0
    if fp:     # another script on the same baseline: it is in the crop, its label is UNK (generator/foreign.py)
        fxa = (x + x0 - fw) if f_left else (x + x1 + f_gap)
        d.text((fxa - fx0, base_y), f_drawn, font=f_ft, fill=fg, anchor="ls")
        bx_l, bx_r = (fw, 0) if f_left else (0, fw)
        y0, y1 = min(y0, fy0), max(y1, fy1)
    # An empty checkbox beside the words, with nothing for it in the label: k1 read two empty boxes on a PersianML
    # form as a sure ۲ (2026-11-26). Forms put the box before the option, on the right; sometimes after it.
    if not fp and rng.random() < 0.05:
        bs = int(size * rng.uniform(0.45, 0.75)); gap = int(size * rng.uniform(0.25, 0.7))
        top = base_y - int(bs * rng.uniform(0.85, 1.0))
        bw_ = rng.choice([1, 1, 2, max(1, size // 20)])
        if lead or rng.random() < 0.75:
            xa = x + x1 + gap; bx_r = gap + bs
        else:
            xa = x + x0 - gap - bs; bx_l = gap + bs
        d.rectangle([xa, top, xa + bs, top + bs], outline=fg, width=bw_)
        meta["print"].append("checkbox")
    if lead:
        draw_leader(d, x + x0 - int(size * 0.3), base_y + (0 if extras["leader"] != "dots" else -size // 12),
                    lead - int(size * 0.3), extras["leader"], fg, size)
        meta["leader"] = extras["leader"]
    for dy in (-pitch, pitch):                         # neighbour lines, partly in frame
        if rng.random() < 0.45:
            o = others()
            if set(o) - {" ", "‌"} <= font.cmap:
                draw_text(d, (x + rng.randint(-tw // 3, tw // 3), base_y + dy), o, ft, fg, bold_fake)
    if rng.random() < 0.3:                             # table rules
        rc = tuple(max(0, c - rng.randint(60, 140)) for c in bg); lw = rng.choice([1, 1, 2, 3])
        m = int(size * rng.uniform(0.15, 0.8))
        if rng.random() < 0.6:
            d.line([(x + x0 - lead - m, 0), (x + x0 - lead - m, H)], fill=rc, width=lw)
        if rng.random() < 0.6:
            d.line([(x + x1 + m, 0), (x + x1 + m, H)], fill=rc, width=lw)
        if rng.random() < 0.5:
            yy = base_y + desc + int(size * rng.uniform(0.1, 0.5)); d.line([(0, yy), (W, yy)], fill=rc, width=lw)
    a = print_damage(rng, np.asarray(img)[:, :, ::-1].copy(), size, fg, bg, meta)
    if note and y0 < y_words and NOTE_CUT and rng.random() < NOTE_CUT:
        y0 = y_words + int((y0 - y_words) * rng.uniform(0, 0.8))
    box = (x + x0 - lead - bx_l, base_y + y0, x + x1 + bx_r, base_y + y1)
    th = max(box[3] - box[1], 1)
    crop = _cut(rng, a, box, th, pad_model, more=tall[:2] if tall else (0.0, 0.0))
    if crop is None:
        return None
    target, band = heights(rng)
    if note and target < 14:           # a raised digit of 5 px cannot be read: its label would teach guessing
        return None
    meta["height"] = band; meta["height_px"] = round(min(target, th), 1)
    vis = bidi.to_visual(text)
    if fp:
        vis = f_label + " " + vis if f_left else vis + " " + f_label
    return _to48(camera(rng, crop, th, target, meta), tall[2] if tall else REC_H), vis, meta


# --------------------------------------------------------------------------------------------------------------
# Comb-box digit fields. Iranian and Afghan forms print a number one digit per box (national code, ID number, phone).
# Read by a reader that had never seen them, a form lost every such field: the box rules came out as ٪ or ۱, and the
# digits as space-separated groups, which the right-to-left decode then put in reverse group order. The label here
# is the digits as one run, nothing for the rules and no spaces, so the reader learns to see through the boxes and a
# comb number stays one left-to-right run after the decode.

def _comb_optics(rng, im, th):
    """The optics comb fields were trained with since the first comb run: lighter than camera(), never 6-10 px."""
    im = im.astype(np.float32)
    h, w = im.shape[:2]
    if rng.random() < 0.35:
        g = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(0.85, 1.05), w, dtype=np.float32)
        im *= (g[::-1] if rng.random() < 0.5 else g)[None, :, None]
    if rng.random() < 0.3:
        im *= np.float32([rng.uniform(0.85, 1.0), rng.uniform(0.92, 1.0), 1.0])[None, None, :]
    im = np.clip(im, 0, 255).astype(np.uint8)
    f = rng.random()
    target = rng.uniform(14, 24) if f < 0.35 else (rng.uniform(24, 40) if f < 0.75 else rng.uniform(40, 70))
    s = min(1.0, target / th)
    if s < 0.98:
        im = cv2.resize(im, (max(int(w * s), 1), max(int(h * s), 1)), interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
    if rng.random() < 0.4:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.3, 1.3))
    if rng.random() < 0.08:   # hand shake
        n = rng.randint(2, 4); ker = np.zeros((n, n), np.float32); ker[n // 2, :] = 1 / n
        im = cv2.filter2D(im, -1, ker)
    if rng.random() < 0.4:
        im = np.clip(im.astype(np.float32) + np.random.default_rng(rng.randint(0, 2 ** 31)).normal(0, rng.uniform(2, 12), im.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 95)])[1], cv2.IMREAD_COLOR)
    return im


def comb(rng, fonts, labels, pad_model=None):
    kind = F.digit_kind(rng)
    n = rng.randint(3, 20)
    num = (("0" if rng.random() < 0.3 else "") + "".join(str(rng.randint(0, 9)) for _ in range(n)))[:n]
    filled = n if rng.random() < 0.75 else rng.randint(1, n)
    digs = digits(num[:filled], kind)
    at_right = rng.random() < 0.5            # filled boxes at the right end (right-to-left habit) or the left
    label = rng.choice(labels) + rng.choice([":", " :", ""]) if rng.random() < 0.3 else None
    need = set(digs) | (set(label) - {" ", "‌"} if label else set())
    ok = [f for f in fonts if FT.shows(f, need)]
    if not ok:
        return None
    font = rng.choice(ok)
    bs = rng.randint(26, 64)                                  # box height in px
    bw = int(bs * rng.uniform(0.75, 1.25))
    gap = 0 if rng.random() < 0.7 else rng.randint(2, max(3, bs // 5))
    ft = font.get(int(bs * rng.uniform(0.5, 0.8)), 700 if (font.variable and rng.random() < 0.4) else (400 if font.variable else None))
    bg = paper(rng); fg = ink(rng, bg)
    rc = fg if rng.random() < 0.5 else tuple(max(0, c - rng.randint(60, 160)) for c in bg)
    lw = rng.choice([1, 1, 2, 2, 3])
    lab_w = 0
    if label:
        lx0, _, lx1, _ = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), label, font=ft, direction="rtl", anchor="ls")
        lab_w = lx1 - lx0
    W, H = n * (bw + gap) + lab_w + 3 * bs, 3 * bs
    img = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(img)
    x0 = y0 = bs
    cells = list(range(n))
    fill_at = cells[n - filled:] if at_right else cells[:filled]
    for i in cells:
        xa = x0 + i * (bw + gap)
        d.rectangle([xa, y0, xa + bw, y0 + bs], outline=rc, width=lw)
    for j, i in enumerate(fill_at):
        xa = x0 + i * (bw + gap)
        bb = d.textbbox((0, 0), digs[j], font=ft, anchor="ls")
        cx = xa + (bw - (bb[2] - bb[0])) / 2 - bb[0] + rng.uniform(-0.08, 0.08) * bw
        cy = y0 + (bs + (bb[3] - bb[1])) / 2 - bb[3] + rng.uniform(-0.08, 0.08) * bs
        d.text((cx, cy), digs[j], font=ft, fill=fg, anchor="ls")
    right = x0 + n * (bw + gap) - gap
    if label:
        d.text((right + int(bs * rng.uniform(0.3, 0.8)) + lab_w, y0 + bs * 0.72), label, font=ft, fill=fg, direction="rtl", anchor="rs")
        right += int(bs * 0.8) + lab_w
    a = np.asarray(img)[:, :, ::-1].copy()
    crop = _cut(rng, a, (x0, y0, right, y0 + bs), bs * 0.6, pad_model, angle_sd=0, jitter_th=bs)
    if crop is None:
        return None
    crop = _to48(_comb_optics(rng, crop, bs * 0.6))
    text = (label + " " + digs) if label else digs
    return crop, bidi.to_visual(text), dict(lang="comb", font=font.name, ring_zero=bool(font.ring_zero), print=[], photo=[], height="comb")

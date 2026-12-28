"""A typed PDF from document.Page: real letters where the scan had them, that other programs can copy.

    Face(path, wght)                     a font file that shapes and measures Persian
    write(out, pages, faces, scans)      pages -> PDF; with scans, the scan stays visible and the text lies hidden on it

Why Persian text copied out of most PDFs is broken, and what is done here about it: fonts draw ب as a tooth and a dot,
and the PDF's letter table (ToUnicode) has to say what each drawn shape means, but the same tooth also serves پ ت ن. So
every drawn letter gets a glyph of its own here: the outlines HarfBuzz placed for one letter (or one ligature) are merged
into one glyph of a small new font, whose entry in the letter table is exactly the characters it stands for. The font
holds only what the document uses.
"""
from __future__ import annotations

import re

import unicodedata
import zlib
from functools import lru_cache
from pathlib import Path

from khatkhan import bidi


class Face:
    def __init__(self, path: Path | str, wght: float | None = None):
        import uharfbuzz as hb
        self.path, self.wght = str(path), wght
        self.hbface = hb.Face(hb.Blob.from_file_path(self.path))
        self.font = hb.Font(self.hbface)
        if wght:
            self.font.set_variations({"wght": wght})
        self.upem = self.hbface.upem
        # the name an editor looks for when a word is changed: the embedded font holds only the letters already used
        from fontTools.ttLib import TTFont
        nm = TTFont(self.path, lazy=True, fontNumber=0)["name"]
        self.family = "".join(c for c in nm.getDebugName(16) or nm.getDebugName(1) or "" if c.isascii() and (c.isalnum() or c in " -")).strip() or "Khatkhan"
        self.psname = "".join(c for c in self.family if c.isascii() and c.isalnum()) + ("-Bold" if (wght or 400) >= 600 else "-Regular")
        ext = self.font.get_font_extents("ltr")
        self.ascent, self.descent = ext.ascender / self.upem, -ext.descender / self.upem

    @lru_cache(maxsize=4096)
    def has(self, ch: str) -> bool:
        return bool(self.font.get_nominal_glyph(ord(ch)))

    @lru_cache(maxsize=8192)
    def ink(self, glyph: int) -> tuple:
        """Left, bottom, right, top of a glyph's outline, in font units."""
        e = self.font.get_glyph_extents(glyph)
        return (e.x_bearing, e.y_bearing + e.height, e.x_bearing + e.width, e.y_bearing) if e else (0, 0, 0, 0)

    def shape(self, text: str, rtl: bool) -> list:
        """[(first character, end character, advance, [(glyph, dx, dy)])] left to right, one entry per letter or
        ligature, in font units."""
        import uharfbuzz as hb
        buf = hb.Buffer()
        buf.add_codepoints([ord(c) for c in text])
        buf.direction = "rtl" if rtl else "ltr"
        buf.script = "Arab" if rtl else "Latn"
        buf.language = "fa" if rtl else "en"
        hb.shape(self.font, buf)
        out = []
        for i, p in zip(buf.glyph_infos, buf.glyph_positions):
            if out and out[-1][0] == i.cluster:
                o = out[-1]
                o[3].append((i.codepoint, o[2] + p.x_offset, p.y_offset)); o[2] += p.x_advance
            else:
                out.append([i.cluster, 0, p.x_advance, [(i.codepoint, p.x_offset, p.y_offset)]])
        starts = sorted(o[0] for o in out) + [len(text)]
        for o in out:
            o[1] = starts[starts.index(o[0]) + 1]
        return out


# Footnote numbers (khatkhan.numbers.raised_in): no face here has all of ⁰-⁹ and none has them in Persian shapes, so the face's
# own digit is drawn at SMALL of its size, standing RISE of an em over the baseline, as Word raises them.
_UP = re.compile("[⁰¹²³⁴-⁹]+")
SMALL, RISE = 0.6, 0.38


def _lay_raised(text: str, faces: list) -> list:
    """`lay` for a line with raised numbers: the rest is laid as if they were not there, so it stands as it always did,
    and each number goes beside the letter it follows, on the side the line reads to. One entry, so one code, a number:
    it copies as «¹²» whichever way the program that copies runs."""
    rest, back, ups = "", [], []
    k = 0
    for m in _UP.finditer(text):
        rest += text[k:m.start()]; back += range(k, m.start()); ups.append((len(rest), m)); k = m.end()
    rest += text[k:]; back += range(k, len(text))
    ls = [(back[a], back[b - 1] + 1, f, adv, gl) for a, b, f, adv, gl in lay(rest, faces)]
    rtl = any(bidi._rtl(c) for c in rest)
    lv = bidi.levels(rest) if rtl else [0] * len(rest)
    for at, m in ups:
        latin = not rtl or at > 0 and re.match(r"[A-Za-z0-9]", rest[at - 1])
        t = "".join(chr((0x30 if latin else 0x6F0) + int(unicodedata.normalize("NFKC", c))) for c in m.group())
        f = next((i for i, q in enumerate(faces) if q.has(t[0])), 0)
        x, gl, u = 0, [], faces[f].upem
        for _, _, adv, g in faces[f].shape(t, False):
            gl += [(c, round(x + SMALL * gx), round(RISE * u + SMALL * gy), SMALL) for c, gx, gy in g]; x += SMALL * adv
        i = next((i for i, l in enumerate(ls) if at and l[0] <= back[at - 1] < l[1]), None)
        if i is None:
            i = len(ls) if rtl else 0
        elif not latin:
            # to the left of what it follows: of the whole number, when that is a number (its digits run rightward)
            a = at - 1
            while a > 0 and lv[a] % 2 == 0 and lv[a - 1] == lv[a]:
                a -= 1
            i = next(i for i, l in enumerate(ls) if l[0] <= back[a] < l[1])
        else:
            i += 1
        ls.insert(i, (m.start(), m.end(), f, x / u, tuple(gl)))
    return ls


def lay(text: str, faces: list) -> list:
    """The letters of one line, left to right as printed: [(start, end, face index, advance, glyphs)], sizes per em."""
    if not text:
        return []
    if _UP.search(text):
        return _lay_raised(text, faces)
    rtl = any(bidi._rtl(c) for c in text)
    lv = bidi.levels(text) if rtl else [0] * len(text)      # as bidi.reading: a line without Persian letters stays
    fi, last = [], 0
    for c in text:
        if not faces[last].has(c) or last:
            last = next((i for i, f in enumerate(faces) if f.has(c)), 0)
        fi.append(last)
    runs, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and lv[j] == lv[i] and fi[j] == fi[i]:
            j += 1
        runs.append((i, j, lv[i], fi[i])); i = j
    # rule L2 of the bidi algorithm, on runs: reverse every stretch at or above each level, highest first
    for k in range(max(lv), 0, -1):
        i = 0
        while i < len(runs):
            if runs[i][2] < k:
                i += 1; continue
            j = i
            while j < len(runs) and runs[j][2] >= k:
                j += 1
            runs[i:j] = runs[i:j][::-1]; i = j
    out = []
    for a, b, l, f in runs:
        u = faces[f].upem
        for s, e, adv, gl in faces[f].shape(text[a:b], l % 2 == 1):
            out.append((a + s, a + e, f, adv / u, tuple((g, x, y) for g, x, y in gl)))
    return out


def measurer(regular: list, bold: list):
    @lru_cache(maxsize=None)
    def measure(text: str, heavy: bool = False) -> float:
        return sum(l[3] for l in lay(text, bold if heavy else regular))
    return measure


class _Subset:
    """The letters of one face used so far; each (glyphs, characters) pair is one code."""
    def __init__(self, face: Face, name: str):
        self.face, self.name, self.code = face, name, {}

    def add(self, glyphs, chars: str, adv: float) -> int:
        key = (glyphs, chars)
        if key not in self.code:
            self.code[key] = (len(self.code) + 1, adv)
        return self.code[key][0]

    def font_file(self) -> bytes:
        import io
        from fontTools.fontBuilder import FontBuilder
        from fontTools.pens.cu2quPen import Cu2QuPen
        from fontTools.pens.transformPen import TransformPen
        from fontTools.pens.ttGlyphPen import TTGlyphPen
        from fontTools.ttLib import TTFont
        src = TTFont(self.face.path, fontNumber=0)
        loc = {"wght": self.face.wght} if self.face.wght and "fvar" in src else None
        gs, order = src.getGlyphSet(location=loc), src.getGlyphOrder()
        names, glyphs, hm = [".notdef"], {".notdef": TTGlyphPen(None).glyph()}, {".notdef": (self.face.upem // 2, 0)}
        for (gl, _), (c, adv) in self.code.items():
            pen = TTGlyphPen(None)
            q = pen if "glyf" in src else Cu2QuPen(pen, 1.0, reverse_direction=True)
            for g, x, y, *s in gl:
                z = s[0] if s else 1            # a raised number's digits are drawn smaller
                gs[order[g]].draw(_Flat(TransformPen(q, (z, 0, 0, z, x, y)), gs))
            n = f"g{c}"
            names.append(n); glyphs[n] = pen.glyph(); hm[n] = (max(0, round(adv * self.face.upem)), 0)
        fb = FontBuilder(self.face.upem, isTTF=True)
        fb.setupGlyphOrder(names); fb.setupCharacterMap({}); fb.setupGlyf(glyphs)
        hm = {n: (a, getattr(fb.font["glyf"][n], "xMin", 0) or 0) for n, (a, _) in hm.items()}
        fb.setupHorizontalMetrics(hm)
        fb.setupHorizontalHeader(ascent=round(self.face.ascent * self.face.upem), descent=-round(self.face.descent * self.face.upem))
        fb.setupNameTable(dict(familyName=self.face.family, styleName=self.face.psname.split("-")[1], psName=self.face.psname))
        fb.setupOS2(); fb.setupPost()
        f = io.BytesIO(); fb.save(f)
        return f.getvalue()

    def to_unicode(self) -> bytes:
        rows = [f"<{c:04X}> <{t.encode('utf-16-be').hex().upper()}>" for (_, t), (c, _) in self.code.items() if t]
        out = ["/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
               "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
               "/CMapName /Adobe-Identity-UCS def /CMapType 2 def", "1 begincodespacerange <0000> <FFFF> endcodespacerange"]
        for i in range(0, len(rows), 100):
            out += [f"{len(rows[i:i + 100])} beginbfchar"] + rows[i:i + 100] + ["endbfchar"]
        return "\n".join(out + ["endcmap CMapName currentdict /CMap defineresource pop end end"]).encode()


class _Flat:
    """Draws components through the glyph set, so a glyph built from others comes out as outlines."""
    def __init__(self, pen, gs):
        self.pen, self.gs = pen, gs

    def __getattr__(self, k):
        return getattr(self.pen, k)

    def addComponent(self, name, t, **_):
        from fontTools.pens.transformPen import TransformPen
        self.gs[name].draw(_Flat(TransformPen(self.pen, t), self.gs))


class _File:
    """Objects go to disk as they come: a searchable book of 300 pages holds as many scans. The file gets its name only
    when it is whole."""
    def __init__(self, path):
        self.path, self.part = Path(path), Path(str(path) + ".part")
        self.at: list[int] = []
        self.out = open(self.part, "wb")
        self.out.write(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")

    def __enter__(self):
        return self

    def __exit__(self, *e):
        self.out.close()
        self.part.unlink(missing_ok=True)           # already renamed if all went well

    def add(self, body: bytes | str) -> int:
        self.at.append(self.out.tell())
        self.out.write(f"{len(self.at)} 0 obj\n".encode())
        self.out.write(body.encode("latin-1") if isinstance(body, str) else body)
        self.out.write(b"\nendobj\n")
        return len(self.at)

    def stream(self, data: bytes, extra: str = "", pack: bool = True) -> int:
        if pack:
            data = zlib.compress(data, 9); extra += " /Filter /FlateDecode"
        return self.add(f"<< /Length {len(data)}{' ' + extra.strip() if extra else ''} >>\nstream\n".encode() + data + b"\nendstream")

    def save(self, root: int, info: int):
        x, n = self.out.tell(), len(self.at) + 1
        self.out.write(f"xref\n0 {n}\n0000000000 65535 f \n".encode() + b"".join(f"{a:010d} 00000 n \n".encode() for a in self.at))
        self.out.write(f"trailer\n<< /Size {n} /Root {root} 0 R /Info {info} 0 R >>\nstartxref\n{x}\n%%EOF\n".encode())
        self.out.close()
        self.part.replace(self.path)


def _jpeg(f: _File, data: bytes) -> tuple[int, int, int]:
    import cv2
    import numpy as np
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    h, w = im.shape[:2]
    cs = "/DeviceGray" if im.ndim == 2 else "/DeviceRGB"
    return f.stream(data, f"/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace {cs} /BitsPerComponent 8 "
                          "/Filter /DCTDecode", pack=False), w, h


# A Persian number is written as one glyph that stands for the whole number (2026-12-23). Tried on the 12 tune
# articles, numbers silently wrong of 98: pypdf 72 -> 2, PDFium 5 -> 5, khatkhan.pdftext 0 -> 0. With «x» and «-» between
# two numbers taken into the glyph as well, pypdf reached 0 but pdftext's own reading fell to 3 wrong: not done.
NUMBER_GLYPHS = True
_NUM_RUN = re.compile("[۰-۹٠-٩]+(?:[٫٬.,/:][۰-۹٠-٩]+)*")


def _number_run(text: str, ls: list, j: int) -> int:
    """The end (in ls) of a Persian number that begins at ls[j]: digits, with the signs that stand inside a number, laid
    one after the other in one face and in the text's own order. j itself if none begins there."""
    a = ls[j][0]
    if j and ls[j - 1][1] == a and text[a - 1] in "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬.,/:":
        return j                                        # inside a number that could not be taken whole
    m = _NUM_RUN.match(text, a)
    if not m or m.end() - a < 2:
        return j
    k = j
    while k < len(ls) and ls[k][2] == ls[j][2] and ls[k][0] == (ls[k - 1][1] if k > j else a) and ls[k][1] <= m.end():
        k += 1
    return k if k > j and ls[k - 1][1] == m.end() else j


# Between two pieces on one line (a table's cells, the pieces of a row) stands a glyph without ink and without width
# that means a space, and the line is one text object from left to right (why is said where it is written).
# None: each piece a text object of its own and nothing between them, as before.
CELL_GAP = (" ", 0.0)
COUNT = {"one object": 0, "as before": 0}      # lines of several pieces written the new way and kept the old way
LEAD = 100      # the one before a line's first piece stands this far left of it, in thousandths of the letter size


def _lines(pieces: list, size: float) -> list:
    """A table's pieces as printed lines, each from left to right; the lines in the order their first piece came."""
    out = []
    for p in pieces:
        for line in out:
            if abs(line[0].base - p.base) < 0.5 * size:
                line.append(p); break
        else:
            out.append([p])
    return [sorted(line, key=lambda p: p.box[0]) for line in out]


def write(out, pages: list, regular: list, bold: list, pictures=None, scans=None, mark: bool = True, title: str = ""):
    """regular, bold: faces in order of preference (a letter the first lacks is taken from the next). pictures(name) and
    scans(page number) return JPEG bytes."""
    with _File(out) as f:
        _write(f, pages, regular, bold, pictures, scans, mark, title)


def _write(f: _File, pages, regular, bold, pictures, scans, mark, title):
    subs, res = {}, {}
    def sub(face):
        if id(face) not in subs:
            subs[id(face)] = _Subset(face, f"Khatkhan{len(subs) + 1}")
        return subs[id(face)]
    contents, sizes = [], []
    for n, pg in enumerate(pages):
        H, ops, xo = pg.height, [], {}
        # A photographed page was laid out on the sheet put flat (khatkhan/flat.py). Its scan is the photo, only turned level, and
        # each word is hidden where it stands there, by the map's way back. Level letters, each word lifted to its height by
        # a text rise inside one text object a line: on 32 generated photos the letters' feet lie 0.12 line heights off
        # (90 %; 0.32 with the lines straight), and copied lines are wrong by 8.2 % in PDFium and 3.8 % in pypdf (7.5 and 8.6
        # with the lines straight). A matrix of its own for each word gave 10.8 and 23.6; one sloping string a line 33.0
        # and 7.0, since PDFium takes the boxes round two sloping lines for one line; the photo not turned 13.2 and 4.5.
        way, wide = None, pg.width
        if scans and pg.flat:
            import numpy as np

            from khatkhan.flat import Flat
            fl = Flat.from_dict(pg.flat)
            k = pg.width / fl.shape[1]
            wide, H = round(fl.size[0] * k, 2), round(fl.size[1] * k, 2)
            way = lambda x, y, fl=fl, k=k: k * fl.level(fl.to_photo(np.stack(np.broadcast_arrays(np.float64(x), y), -1) / k))  # noqa: E731
        sizes.append((wide, H))

        def image(data, box):
            o, _, _ = _jpeg(f, data)
            name = f"I{len(xo) + 1}"; xo[name] = o
            ops.append(f"q {box[2] - box[0]:.2f} 0 0 {box[3] - box[1]:.2f} {box[0]:.2f} {H - box[3]:.2f} cm /{name} Do Q")
        if scans:
            image(scans(n), [0, 0, wide, H])

        rgb = lambda c: " ".join(f"{v / 255:.3f}" for v in c)  # noqa: E731
        if pg.ground and not scans:
            ops.append(f"q {rgb(pg.ground)} rg 0 0 {pg.width:.2f} {H:.2f} re f Q")

        def under(p, size, heavy):
            """One piece: (what is drawn under its letters: [(operators, box)], where its letters go for `strings`). The
            first is a coloured strip and the marks of unsure words; the second is None for a piece without letters."""
            faces = bold if heavy else regular
            below = []
            ls = lay(p.text, faces)
            if not ls:
                return below, None
            x0, _, x1, _ = p.box
            nat = size * sum(l[3] for l in ls)
            gaps = [i for i, l in enumerate(ls) if p.text[l[0]:l[1]] == " "]
            extra, sx = (x1 - x0) - nat, 1.0
            add = extra / len(gaps) if gaps else 0.0
            if not gaps or not -0.04 * size <= add <= 0.8 * size or scans:      # stretch the letters, the rest by spaces
                want = (x1 - x0) / max(nat, 0.1)
                sx = want if scans else min(1.15, max(0.75, want))
                add = (x1 - x0 - nat * sx) / len(gaps) if gaps else 0.0
                add = min(0.8 * size, max(-0.04 * size, add))
            xs, x = [], 0.0
            for i, l in enumerate(ls):
                xs.append(x)
                x += l[3] * size * sx + (add if p.text[l[0]:l[1]] == " " else 0.0)
            shift = x1 - x if any(bidi._rtl(c) for c in p.text) else x0
            if p.ground and not scans:
                d = 0.12 * size
                r = (x0 - d, H - p.box[3] - d, x1 - x0 + 2 * d, p.box[3] - p.box[1] + 2 * d)
                below.append((f"q {rgb(p.ground)} rg {r[0]:.2f} {r[1]:.2f} {r[2]:.2f} {r[3]:.2f} re f Q", (r[0], r[1], r[0] + r[2], r[1] + r[3])))
            if mark and not scans:
                # a character no font here has comes out blank or as a box
                none = [(i, i + 1) for i, c in enumerate(p.text) if not c.isspace() and not _UP.match(c) and not any(q.has(c) for q in faces)]
                for a, b in [*p.unsure, *none]:
                    hit = [i for i, l in enumerate(ls) if l[0] < b and l[1] > a]
                    if hit:
                        l0, l1 = xs[hit[0]] + shift, xs[hit[-1]] + ls[hit[-1]][3] * size * sx + shift
                        r = (l0, H - p.base - 0.35 * size, l1 - l0, 1.25 * size)
                        below.append((f"q 1 0.93 0.55 rg {r[0]:.2f} {r[1]:.2f} {r[2]:.2f} {r[3]:.2f} re f Q", (r[0], r[1], r[0] + r[2], r[1] + r[3])))
            # where the ink of the letters is, a point added on every side: a letter can stand a little off the place
            # reckoned here (its code's width is the one of its first use), and with half a point five dots of one
            # letter beside a frame were still drawn otherwise
            ink = [1e9, 1e9, -1e9, -1e9]
            for l, at in zip(ls, xs):
                u = faces[l[2]].upem
                for g, gx, gy, *z in l[4]:
                    e = [v * (z[0] if z else 1) for v in faces[l[2]].ink(g)]
                    if e[2] > e[0]:
                        ink = [min(ink[0], shift + at + (gx + e[0]) / u * size * sx), min(ink[1], H - p.base + (gy + e[1]) / u * size),
                               max(ink[2], shift + at + (gx + e[2]) / u * size * sx), max(ink[3], H - p.base + (gy + e[3]) / u * size)]
            ink = (ink[0] - 1.0, ink[1] - 1.0, ink[2] + 1.0, ink[3] + 1.0)
            # The strings are made here, in the order the pieces always came, and written later: a letter gets its
            # code, and the code its width, where it is first used, and Vazirmatn gives one letter other widths
            # beside other letters. With the codes handed out in another order every later letter moved a little
            # (the same blocks written in the reverse order: 62,761 dots of one page drawn otherwise by PDFium).
            runs, i = [], 0
            while i < len(ls):
                fi, st, pen, arr, j = ls[i][2], sub(faces[ls[i][2]]), xs[i], "", i
                while j < len(ls) and ls[j][2] == fi and not (way and j > i and p.text[ls[j - 1][0]:ls[j - 1][1]] == " "):
                    a, b, _, adv, gl = ls[j]
                    d = 1000 * (xs[j] - pen) / (size * sx)          # a space's extra width, as an adjustment
                    arr += f"{-d:.0f} " if abs(d) >= 1 else ""
                    t = p.text[a:b]
                    k = _number_run(p.text, ls, j) if NUMBER_GLYPHS else j
                    if k > j + 1:
                        # A Persian number as one glyph that stands for the whole number: pypdf takes ۰-۹ for letters
                        # that run from the right and turned every number round («۱۹۵۶» came out «۶۵۹۱», 100 of 169
                        # numbers silently wrong); a code that stands for several characters it leaves as it is
                        u, off, g = faces[fi].upem, 0.0, []
                        for m in range(j, k):
                            g += [(c, gx + round(off * u), gy) for c, gx, gy in ls[m][4]]; off += ls[m][3]
                        arr += f"<{st.add(tuple(g), p.text[a:ls[k - 1][1]], off):04X}>"
                        pen = xs[j] + round(1000 * off) / 1000 * size * sx
                        j = k
                        continue
                    if len(t) > 1 and all(bidi._rtl(c) for c in t):
                        # a Persian ligature (Vazirmatn's لا) becomes one glyph a letter, the shape drawn in the last:
                        # with «لا» on one glyph PDFium, Chrome's reader, copied it back as «ال» («سلاح» -> «سالح»;
                        # pypdf was right). Left to right as drawn: the word's last letter first, each adv / n wide.
                        n, u = len(t), faces[fi].upem
                        for k in range(n):
                            g = tuple((c, gx - round((n - 1) * adv / n * u), gy) for c, gx, gy in gl) if k == n - 1 else ()
                            arr += f"<{st.add(g, t[n - 1 - k], adv / n):04X}>"
                    else:
                        arr += f"<{st.add(gl, t, adv):04X}>"
                    pen = xs[j] + round(1000 * adv) / 1000 * size * sx
                    j += 1
                runs.append((st, xs[i] + shift, arr, pen, pen + shift))
                i = j
            return below, (p, runs, x, sx, ink)

        def strings(laid, size):
            """The pieces of one printed line, from left to right, as one text object."""
            if not laid:
                return
            # One string a line, left to right as printed. Of four ways tried on five book pages (2026-12-17) it copies
            # best: Apple's PDFKit 100 % of words and lines right, pypdf 97 %, PDFium (Chrome) 93 %, most of its
            # misses being brackets and quotes it does not mirror. Word by word in reading order gave PDFKit 9 % of
            # lines, and an ActualText on each line or word broke PDFium (11 % of words).
            #
            # A line of several pieces (a table's cells, a row with wide gaps) is one text object too, its pieces from
            # left to right, and after each piece comes a glyph without ink and without width that means a
            # space. Each piece was a text object of its own, the right one first: pypdf gave three cells as
            # «47,9356261371/01/08» and pdf.js's own text glued every cell (0 of 327 number cells apart on 12 table
            # pages, PDFium 293). What each needs:
            #   pdf.js makes a space only from a jump forward, never from a space glyph alone: the left piece comes first;
            #   pypdf turns a line into reading order only inside one text object and one font setting: the font is set
            #     once, not again for each piece;
            #   PDFium drops a text object that holds only a space: the glyph ends its piece's own string. And it takes
            #     two text objects for one line when they stand less apart in height than half the width of the last
            #     letter of the one or the first of the other, and a number is one wide glyph here («۷۰۱۵۱۶٫۰» at the
            #     left end went up into the line above): so the line also begins with the glyph, set LEAD to the left
            #     of the first letter (at the same place khatkhan.pdftext put it after that letter), and ends with it.
            ops.append("BT" + (" 3 Tr" if scans else ""))
            font = None
            for n, (p, runs, x, sx, _) in enumerate(laid):
                if p.color and not scans:
                    ops.append(f"{rgb(p.color)} rg")
                for i, (st, at, arr, pen, end) in enumerate(runs):
                    if CELL_GAP and len(laid) > 1:
                        gap = f"<{st.add((), CELL_GAP[0], CELL_GAP[1]):04X}>"
                        if i == 0 and n == 0:
                            arr = f"{LEAD} {gap} {-LEAD} " + arr      # back, the glyph, forward again: the letters stay
                        if i == len(runs) - 1:
                            d = 1000 * (x - pen) / (size * sx)          # to the piece's right end
                            arr += (f"{-d:.0f} " if abs(d) >= 1 else "") + gap
                    tf = f"/{st.name} {size:.2f} Tf "
                    if way:
                        o, mid = way(at, p.base), way((at + end) / 2, p.base)
                        if i == 0:
                            z, u = way(runs[-1][4], p.base), way(at, p.base - size)
                            wx, tall = (z[0] - o[0]) / max(runs[-1][4] - at, 0.1), (o[1] - u[1]) / size
                            foot, was = (o[1] + z[1]) / 2, o[0]
                            ops.append(f"{tf if tf != font else ''}{sx * wx:.4f} 0 0 {tall:.4f} {o[0]:.2f} {H - foot:.2f} Tm")
                            font = tf
                        jump = 1000 * (o[0] - was) / (size * sx * wx)
                        ops.append(f"{tf if tf != font else ''}{(foot - mid[1]) / tall:.2f} Ts [{-jump:.0f} {arr}] TJ")
                        was = o[0] + (end - at) * wx
                    else:
                        ops.append(f"{tf if tf != font else ''}{sx:.4f} 0 0 1 {at:.2f} {H - p.base:.2f} Tm [{arr}] TJ")
                    font = tf
                if p.color and not scans:
                    ops.append("0 g")
            ops.append("ET")

        def flow(seq, lines, size, heavy):
            """seq: frames (operators, box) and pieces in the order they were always drawn; lines: the pieces of each
            printed line from left to right. A line of several pieces is written as one text object after everything
            else of seq, so that its pieces can stand in it from left to right; but its letters were drawn before the
            frames and marks of the pieces after it, and where one of those reaches into a piece's ink the drawing
            would change (a frame over a letter became the letter over the frame: 17 dots of one page). Such a line,
            and every line of one piece, is written as it always was: each piece a text object at its own place."""
            evs = []
            for it in seq:
                if isinstance(it, tuple):
                    evs.append(("frame", *it))
                    continue
                below, laid = under(it, size, heavy)
                evs += [("under", o, r) for o, r in below]
                if laid:
                    evs.append(("piece", laid, id(it)))
            late, own = [], {}                          # what is drawn after each piece; the piece's laid letters
            touched = set()
            for ev in reversed(evs):
                if ev[0] == "piece":
                    own[ev[2]] = ev[1]
                    ink = ev[1][4]
                    for kind, r in late:
                        if ink[0] < r[2] and r[0] < ink[2] and ink[1] < r[3] and r[1] < ink[3] and not (
                                kind == "frame" and ink[0] > r[0] + 0.3 and ink[1] > r[1] + 0.3 and ink[2] < r[2] - 0.3 and ink[3] < r[3] - 0.3):
                            touched.add(ev[2]); break
                else:
                    late.append((ev[0], (ev[2][0] - 0.3, ev[2][1] - 0.3, ev[2][2] + 0.3, ev[2][3] + 0.3) if ev[0] == "frame" else ev[2]))
            after = [[own[id(p)] for p in line if id(p) in own] for line in lines if CELL_GAP]
            after = [line for line in after if len(line) > 1 and not any(id(l[0]) in touched for l in line)]
            later = {id(l[0]) for line in after for l in line}
            COUNT["one object"] += len(after)
            COUNT["as before"] += sum(1 for line in lines if sum(id(p) in own for p in line) > 1) - len(after) if CELL_GAP else 0
            for ev in evs:
                if ev[0] != "piece":
                    ops.append(ev[1])
                elif ev[2] not in later:
                    strings([ev[1]], size)
            for line in after:
                strings(line, size)

        def rows(rs, size, heavy):
            for r in rs:
                flow(r.pieces, [sorted(r.pieces, key=lambda p: p.box[0])], size, heavy)
        for r in pg.rules if not scans else []:
            w = max(0.4, min(r[2] - r[0], r[3] - r[1], 2.0))
            x, y = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            a = (r[0], y, r[2], y) if r[2] - r[0] > r[3] - r[1] else (x, r[1], x, r[3])
            ops.append(f"{w:.2f} w {a[0]:.2f} {H - a[1]:.2f} m {a[2]:.2f} {H - a[3]:.2f} l S")
        if pictures and not scans:
            for box, name in pg.marks:
                image(pictures(name), box)
        # every picture before any type: a picture's box can reach over a line (an unread line between two read ones on
        # a bent page), and drawn in the blocks' order it hid the line set before it
        for b in pg.blocks if pictures and not scans else []:
            if b.kind == "image":
                image(pictures(b.image), b.box)
        for b in pg.blocks:
            if b.kind == "image":
                pass
            elif b.table:
                seq = []
                for c in b.table["cells"]:
                    if b.table["ruled"] and not scans:
                        x0, y0, x1, y1 = c[4]
                        seq.append((f"0.6 w {x0:.2f} {H - y1:.2f} {x1 - x0:.2f} {y1 - y0:.2f} re S", (x0, H - y1, x1, H - y0)))
                    seq += [p for r in c[5] for p in r.pieces]
                flow(seq, _lines([p for p in seq if not isinstance(p, tuple)], b.size), b.size, b.bold)
            else:
                rows(b.rows, b.size, b.bold)
        contents.append((f.stream("\n".join(ops).encode()), xo))
    for s in subs.values():
        data = s.font_file()
        ff = f.stream(data, f"/Length1 {len(data)}")
        a, d = round(1000 * s.face.ascent), round(1000 * s.face.descent)
        tag = "PRSNT" + chr(65 + len(res) % 26)         # six letters and a plus: the mark of a subset
        base = f"{tag}+{s.face.psname}"
        desc = f.add(f"<< /Type /FontDescriptor /FontName /{base} /FontFamily ({s.face.family}) /Flags 4 /FontBBox [-500 {-d} 2000 {a}] /ItalicAngle 0 "
                     f"/Ascent {a} /Descent {-d} /CapHeight 700 /StemV 80 /FontFile2 {ff} 0 R >>")
        ws = " ".join(f"{1000 * adv:.0f}" for _, adv in s.code.values())
        cid = f.add(f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{base} /CIDSystemInfo << /Registry (Adobe) /Ordering "
                    f"(Identity) /Supplement 0 >> /FontDescriptor {desc} 0 R /DW 500 /W [1 [{ws}]] /CIDToGIDMap /Identity >>")
        tu = f.stream(s.to_unicode())
        res[s.name] = f.add(f"<< /Type /Font /Subtype /Type0 /BaseFont /{base} /Encoding /Identity-H "
                            f"/DescendantFonts [{cid} 0 R] /ToUnicode {tu} 0 R >>")
    fonts = " ".join(f"/{k} {v} 0 R" for k, v in res.items())
    tree = len(f.at) + len(pages) + 1
    kids = [f.add(f"<< /Type /Page /Parent {tree} 0 R /MediaBox [0 0 {w:.2f} {h:.2f}] /Contents {c} 0 R /Resources "
                  f"<< /Font << {fonts} >> /XObject << {' '.join(f'/{k} {v} 0 R' for k, v in xo.items())} >> >> >>")
            for (w, h), (c, xo) in zip(sizes, contents)]
    f.add(f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(f'{k} 0 R' for k in kids)}] >>")
    root = f.add(f"<< /Type /Catalog /Pages {tree} 0 R /Lang (fa) /ViewerPreferences << /Direction /R2L >> >>")
    info = f.add(f"<< /Title <FEFF{title.encode('utf-16-be').hex().upper()}> /Producer (Khatkhan) >>")
    f.save(root, info)


# ----------------------------------------------------------------------------------------------------------------
# Reading the scan

class Scan:
    """The pages of a PDF or of pictures, one at a time: image(i) -> (BGR, width in points or None)."""
    def __init__(self, paths: list, long_side: int = 2600):
        self.items, self.long = [], long_side
        for p in paths:
            if str(p).lower().endswith(".pdf"):
                import pypdfium2 as pdfium
                doc = pdfium.PdfDocument(str(p))
                self.items += [(doc, i) for i in range(len(doc))]
            else:
                self.items.append((None, str(p)))

    def __len__(self):
        return len(self.items)

    def image(self, i: int):
        import cv2
        import numpy as np
        doc, at = self.items[i]
        if doc is None:
            im = cv2.imdecode(np.fromfile(at, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise ValueError(f"cannot read the image {at}")
            return im, None
        pg = doc[at]
        w, h = pg.get_size()
        im = pg.render(scale=self.long / max(w, h)).to_numpy()
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 or im.shape[2] == 1 else im[:, :, :3]
        return np.ascontiguousarray(im), w

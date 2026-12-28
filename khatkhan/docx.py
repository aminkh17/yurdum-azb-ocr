"""A Word file from document.Page: paragraphs that flow, right to left, on pages laid out as the scan's were.

    write(out, pages, font, pictures)

Written as plain XML in a zip (no library), so the browser version can be the same code. What Word needs to treat
Persian as Persian, and most converters leave out: `w:bidi` on every paragraph and section (columns then run from the
right), `w:rtl` on every run that is not Latin, and the letter size and font given again for complex scripts (`w:szCs`,
`w:cs`). In a right-to-left paragraph Word's "left" means the side a line starts on, so a right-aligned paragraph is
`start` here and a left-aligned one is `end`.

Each scanned page is one section with its own paper size and margins; a stretch of columns is a section of its own on
the same page. Line pitch is exact and the space before a paragraph is the space in the scan, so a page of the copy ends
where the page of the scan did as long as nothing is edited.
"""
from __future__ import annotations

import re
import unicodedata
import zipfile
from xml.sax.saxutils import escape

from khatkhan.document import Block, _overlap, _same_row, _union

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
NS = (W + ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
      ' xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"'
      ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
      ' xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
OFF = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
BASE = 0.78         # share of an exact line that stands above the baseline in Word
_LATIN = re.compile(r"[A-Za-zÀ-ɏ](?:[^֐-ࣿיִ-ﻼ]*[A-Za-z0-9À-ɏ])?")
_BREAK = re.compile(r"(?<=[^\W\d_])\s?[-–ـ]$")
_UP = re.compile("[⁰¹²³⁴-⁹]+")          # footnote numbers (khatkhan.numbers.raised_in)
_BAD = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


def tw(pt: float) -> int:
    """Points to twips."""
    return int(round(20 * pt))


def runs(text: str, spans: list, size: float, bold: bool, mark: bool) -> str:
    """Text as runs: Latin stretches left to right, the rest right to left, unsure spans highlighted."""
    text = _BAD.sub("", text)
    cut = {0, len(text)} | {v for m in _LATIN.finditer(text) for v in m.span()}
    notes = [m.span() for m in _UP.finditer(text)]
    cut |= {v for s in notes for v in s}
    if mark:
        cut |= {min(v, len(text)) for s in spans for v in s}
    cut, out = sorted(cut), []
    latin = [m.span() for m in _LATIN.finditer(text)]
    for a, b in zip(cut, cut[1:]):
        ltr = any(s <= a and b <= e for s, e in latin)
        hl = mark and any(s <= a and b <= e for s, e in spans)
        t, up = text[a:b], any(s <= a and b <= e for s, e in notes)
        if up:      # Word's own raised digits, as in a book; the mark before them keeps ۴ out of the number before it
            persian = not ltr and not re.search(r"[A-Za-z0-9]$", text[:a])
            t = "".join(chr((0x6F0 if persian else 0x30) + int(unicodedata.normalize("NFKC", c))) for c in t)
            t = "\u200f" * (persian and text[:a][-1:].isdigit()) + t
        pr = (("<w:b/><w:bCs/>" if bold else "") + f'<w:sz w:val="{int(2 * size)}"/><w:szCs w:val="{int(2 * size)}"/>'
              + ('<w:highlight w:val="yellow"/>' if hl else "") + ('<w:vertAlign w:val="superscript"/>' if up else "")
              + ("" if ltr else "<w:rtl/>"))
        out.append(f'<w:r><w:rPr>{pr}</w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r>')
    return "".join(out)


def para(content: str, jc: str = "start", before: float = 0, pitch: float = 0, ind: float = 0, first: float = 0, end: float = 0,
         style: str = "", tabs=(), border: str = "", extra: str = "", keep: bool = False) -> str:
    jc = {"start": "left", "end": "right"}.get(jc, jc)      # "left" is the start side in a bidi paragraph
    p = (f'<w:pStyle w:val="{style}"/>' if style else "") + ("<w:keepNext/>" if keep else "")
    p += f"<w:pBdr>{border}</w:pBdr>" if border else ""
    p += "<w:tabs>" + "".join(f'<w:tab w:val="left" w:pos="{t}"/>' for t in tabs) + "</w:tabs>" if tabs else ""
    p += "<w:bidi/>"
    p += f'<w:spacing w:before="{max(0, tw(before))}" w:after="0"' + (f' w:line="{tw(pitch)}" w:lineRule="exact"' if pitch else "") + "/>"
    if ind or first or end:
        p += f'<w:ind w:left="{tw(ind)}" w:right="{tw(end)}"'
        p += (f' w:firstLine="{tw(first)}"' if first > 0 else f' w:hanging="{tw(-first)}"' if first < 0 else "") + "/>"
    return f'<w:p><w:pPr>{p}<w:jc w:val="{jc}"/>{extra}</w:pPr>{content}</w:p>'


def joined(rows: list) -> tuple[str, list]:
    """The rows of a paragraph as one text. A hyphen at the end of a printed line (old books break «کرده-اند» there) is
    a break that is gone once the text flows: a half-space takes its place."""
    text, spans = "", []
    for r in rows:
        for i, p in enumerate(r.pieces):
            if text and i == 0 and (m := _BREAK.search(text)) and re.match(r"[^\W\d_]", p.text):
                text = text[:m.start()] + "\u200c"
                spans = [(a, min(b, len(text))) for a, b in spans if a < len(text)]
            elif text:
                text += " "
            spans += [(a + len(text), b + len(text)) for a, b in p.unsure]
            text += p.text
    return text, spans


def bands(blocks: list) -> list:
    """Blocks in reading order as [[column, column...], ...]: blocks that stand side by side become columns."""
    n = len(blocks)
    beside = [any(i != j and _overlap(a.box[1], a.box[3], b.box[1], b.box[3]) > 2 and _overlap(a.box[0], a.box[2], b.box[0], b.box[2]) < 0
                  for j, b in enumerate(blocks)) for i, a in enumerate(blocks)]
    out, i = [], 0
    while i < n:
        if not beside[i]:
            if out and len(out[-1]) == 1:
                out[-1][0].append(blocks[i])
            else:
                out.append([[blocks[i]]])
            i += 1; continue
        cols, j = [[blocks[i]]], i + 1
        y1 = max(b.box[3] for b in blocks if _overlap(b.box[1], b.box[3], blocks[i].box[1], blocks[i].box[3]) > 2)
        while j < n:
            b, last = blocks[j], cols[-1][-1]
            if b.box[2] <= last.box[0] + 2 and b.box[1] < last.box[3]:      # up again and to the left: the next column
                cols.append([b])
            elif _overlap(b.box[0], b.box[2], *_span(cols[-1])) > 0 and b.box[1] >= last.box[1] and (beside[j] or b.box[1] < y1) \
                    and not any(_overlap(b.box[0], b.box[2], *_span(c)) > 4 for c in cols[:-1]):
                cols[-1].append(b)
            else:
                break
            y1 = max(y1, b.box[3]); j += 1
        out.append(cols); i = j
    return out


def _span(col):
    u = _union([b.box for b in col])
    return u[0], u[2]


class _Doc:
    def __init__(self, font, pictures, mark):
        self.font, self.pictures, self.mark = font, pictures, mark
        self.parts, self.rels, self.n_pic = {}, [], 0

    def rel(self, kind, target):
        self.rels.append((f"rId{len(self.rels) + 1}", kind, target))
        return self.rels[-1][0]

    def picture(self, name, w, h, text=""):
        self.n_pic += 1; k = self.n_pic
        data = self.pictures(name)
        self.parts[f"word/media/image{k}.jpg"] = data
        r = self.rel("image", f"media/image{k}.jpg")
        cx, cy = int(w * 12700), int(h * 12700)
        return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
                f'<wp:docPr id="{k}" name="Picture {k}" descr="{escape(_BAD.sub("", text), {chr(34): "&quot;"})}"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{k}" name="image{k}.jpg"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{r}"/>'
                f'<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
                f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')

    def block(self, b: Block, x0, x1, y, pitch, levels, rules):
        """XML of a block in a column from x0 to x1 whose last line box ended at y; returns (xml, new y)."""
        size = int(2 * b.size) / 2 if b.size else 12.0
        if b.kind == "image":
            w, h = min(b.box[2] - b.box[0], x1 - x0), b.box[3] - b.box[1]
            h *= w / max(1.0, b.box[2] - b.box[0])
            c = (b.box[0] + b.box[2]) / 2 - (x0 + x1) / 2
            jc = "center" if abs(c) < 0.1 * (x1 - x0) else "start" if c > 0 else "end"
            return para(self.picture(b.image, w, h, b.text), jc, before=b.box[1] - y), b.box[3]
        if b.table:
            return self.table(b, x1, size, pitch, b.box[1] - y), b.box[3]
        p = b.pitch or max(1.25 * size, min(pitch, 1.9 * size))
        top, bottom = b.rows[0].base - BASE * p, b.rows[-1].base + (1 - BASE) * p
        border = ""
        for r in rules:
            if r[2] - r[0] > 0.2 * (x1 - x0) and -2 < r[1] - b.rows[-1].box[3] < 1.5 * p and _overlap(r[0], r[2], x0, x1) > 0.5 * (r[2] - r[0]):
                border = '<w:bottom w:val="single" w:sz="4" w:space="4" w:color="auto"/>'
        kw = dict(before=top - y, pitch=p, border=border, style=f"Heading{levels[size]}" if b.kind == "heading" else "",
                  keep=b.kind == "heading")
        if len(b.rows) == 1 and len(b.rows[0].pieces) > 1:          # label ... value: tabs at the places printed
            ps = b.rows[0].pieces
            first = max(0.0, x1 - ps[0].box[2])
            body = runs(ps[0].text, ps[0].unsure, size, b.bold, self.mark)
            for q in ps[1:]:
                body += "<w:r><w:tab/></w:r>" + runs(q.text, q.unsure, size, b.bold, self.mark)
            return para(body, "start", ind=first, tabs=[tw(x1 - q.box[2]) for q in ps[1:]], **kw), bottom
        text, spans = joined(b.rows)
        body = runs(text, spans, size, b.bold, self.mark)
        if b.align == "center":
            return para(body, "center", **kw), bottom
        if b.align == "left":
            return para(body, "end", **kw), bottom
        rest = [r.box for r in (b.rows[1:] or b.rows)]
        ind = max(0.0, x1 - sorted(v[2] for v in rest)[len(rest) // 2]) if len(b.rows) > 1 else max(0.0, x1 - b.rows[0].box[2])
        ind = ind if ind > 0.7 * size else 0.0
        end = max(0.0, min(v[0] for v in (r.box for r in b.rows)) - x0) if len(b.rows) > 2 else 0.0
        return para(body, "both" if b.align == "both" else "start", ind=ind, first=b.indent if len(b.rows) > 1 else 0.0,
                    end=end if end > 1.5 * size else 0.0, **kw), bottom

    def table(self, b, x1, size, pitch, before):
        t = b.table
        n, m = t["n_rows"], t["n_cols"]
        right, left = [None] * m, [None] * m        # column edges from the cells that span one column
        for r, c, rs, cs, box, _ in t["cells"]:
            right[c] = max(box[2], right[c] or 0); e = c + cs - 1
            left[e] = min(box[0], left[e] if left[e] is not None else 1e9)
        edge = [b.box[2]] + [None] * (m - 1) + [b.box[0]]
        for c in range(1, m):
            v = [x for x in (left[c - 1], right[c]) if x is not None]
            edge[c] = sum(v) / len(v) if v else edge[c - 1]
        for c in range(1, m + 1):
            edge[c] = min(edge[c], edge[c - 1] - 4)
        width = [edge[c] - edge[c + 1] for c in range(m)]
        grid = [[None] * m for _ in range(n)]
        for cell in t["cells"]:
            for i in range(cell[0], min(n, cell[0] + cell[2])):
                for j in range(cell[1], min(m, cell[1] + cell[3])):
                    grid[i][j] = cell
        line = "single" if t["ruled"] else "nil"
        bd = "".join(f'<w:{s} w:val="{line}" w:sz="4" w:space="0" w:color="auto"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
        x = para("", before=max(0, before - 1), pitch=1) if before > 1 else ""
        x += (f'<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="{tw(sum(width))}" w:type="dxa"/><w:tblInd w:w="{max(0, tw(x1 - b.box[2]))}" w:type="dxa"/>'
              f'<w:tblBorders>{bd}</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/>'
              f'</w:tblCellMar></w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{tw(w)}"/>' for w in width) + "</w:tblGrid>")
        for i in range(n):
            tops = [c[4] for c in t["cells"] if c[0] == i and c[2] == 1]
            h = max((v[3] - v[1] for v in tops), default=1.4 * size)
            x += f'<w:tr><w:trPr><w:trHeight w:val="{tw(h)}" w:hRule="atLeast"/></w:trPr>'
            j = 0
            while j < m:
                c = grid[i][j]
                span = c[3] if c else 1
                pr = f'<w:tcW w:w="{tw(sum(width[j:j + span]))}" w:type="dxa"/>' + (f'<w:gridSpan w:val="{span}"/>' if span > 1 else "")
                if c and c[2] > 1:
                    pr += '<w:vMerge w:val="restart"/>' if c[0] == i else "<w:vMerge/>"
                body = ""
                if c and c[0] == i:
                    for r in c[5]:
                        text, spans = joined([r])
                        sl, sr = r.box[0] - c[4][0], c[4][2] - r.box[2]
                        jc = "center" if abs(sl - sr) < max(size, 0.25 * (sl + sr)) else "start" if sr < sl else "end"
                        body += para(runs(text, spans, size, b.bold, self.mark), jc, pitch=1.35 * size)
                x += f'<w:tc><w:tcPr>{pr}<w:vAlign w:val="center"/></w:tcPr>{body or para("", pitch=1.2 * size)}</w:tc>'
                j += span
            x += "</w:tr>"
        return x + "</w:tbl>"

    def edge(self, kind, blocks, size, width):
        """A header or footer part holding the running head or page number; an empty one stops Word from repeating
        the previous page's."""
        key = "header" if kind == "head" else "footer"
        body = ""
        for group in _levels(blocks):
            if len(group) == 1:
                b = group[0]; c = (b.box[0] + b.box[2]) / 2 / width
                text, spans = joined(b.rows)
                body += para(runs(text, spans, b.size or size, b.bold, self.mark), "center" if abs(c - 0.5) < 0.12 else "start" if c > 0.5 else "end")
            else:
                group.sort(key=lambda b: -b.box[2]); x1 = group[0].box[2]
                ps = [p for b in group for r in b.rows for p in r.pieces]
                s = group[0].size or size
                body += para(runs(ps[0].text, ps[0].unsure, s, False, self.mark) + "".join(
                    "<w:r><w:tab/></w:r>" + runs(p.text, p.unsure, s, False, self.mark) for p in ps[1:]), tabs=[tw(x1 - p.box[2]) for p in ps[1:]])
        name = f"{key}{1 + sum(1 for p in self.parts if p.startswith('word/' + key))}.xml" if body else f"{key}0.xml"
        if f"word/{name}" not in self.parts:
            tag = "hdr" if kind == "head" else "ftr"
            self.parts[f"word/{name}"] = (HEAD + f"<w:{tag} {NS}>{body or para('', pitch=1)}</w:{tag}>").encode()
            self.rel(key, name)
        rid = next(r for r, k, t in self.rels if t == name)
        return f'<w:{key}Reference w:type="default" r:id="{rid}"/>'


def _levels(blocks):
    out = []
    for b in sorted(blocks, key=lambda b: b.box[1]):
        if out and _same_row(out[-1][0].box, b.box):
            out[-1].append(b)
        else:
            out.append([b])
    return out


def write(out, pages: list, font: str, body: float, pictures=None, mark: bool = True, title: str = ""):
    d = _Doc(font, pictures, mark)
    sizes = sorted({int(2 * b.size) / 2 for pg in pages for b in pg.blocks if b.kind == "heading"}, reverse=True)
    levels = {s: min(3, i + 1) for i, s in enumerate(sizes)}
    pitches = sorted(b.pitch for pg in pages for b in pg.blocks for _ in b.rows if b.pitch)
    pitch = pitches[len(pitches) // 2] if pitches else 1.6 * body
    x, pending = [], None
    for pg in pages:
        flow = [b for b in pg.blocks if b.kind not in ("head", "foot")]
        refs = d.edge("head", [b for b in pg.blocks if b.kind == "head"], body, pg.width) \
            + d.edge("foot", [b for b in pg.blocks if b.kind == "foot"], body, pg.width)
        groups = bands(flow) or [[[]]]
        top = None
        for gi, cols in enumerate(groups):
            spans = [(min(min(b.box[0], b.column[0]) if len(cols) == 1 else b.box[0] for b in c),
                      max(max(b.box[2], b.column[1]) if len(cols) == 1 else b.box[2] for b in c)) if c else (50.0, pg.width - 50.0) for c in cols]
            y0 = min((b.rows[0].base - BASE * (b.pitch or pitch) if b.rows else b.box[1]) for c in cols for b in c) if any(cols) else 50.0
            if top is None:
                top = y = max(10.0, y0)
            if len(cols) > 1 and y0 - y > 2:        # space above a set of columns: every column would start with it
                x.append(para("", pitch=y0 - y)); y = y0
            start = y
            for ci, (c, (a, b1)) in enumerate(zip(cols, spans)):
                if ci:
                    x.append(para('<w:r><w:br w:type="column"/></w:r>', pitch=1)); y = start
                for b in c:
                    xml, y = d.block(b, a, b1, y, pitch, levels, pg.rules)
                    x.append(xml)
            y = max([y] + [b.box[3] for c in cols for b in c])
            left, right = min(s[0] for s in spans), max(s[1] for s in spans)
            sect = (refs if gi == 0 else "") + f'<w:type w:val="{"nextPage" if gi == 0 else "continuous"}"/>'
            land = ' w:orient="landscape"' if pg.width > pg.height else ""
            sect += (f'<w:pgSz w:w="{tw(pg.width)}" w:h="{tw(pg.height)}"{land}/><w:pgMar w:top="{tw(top)}" w:bottom="{tw(min(28.0, top))}" '
                     f'w:left="{max(0, tw(left))}" w:right="{max(0, tw(pg.width - right))}" w:header="{tw(_edge_y(pg, "head", top))}" '
                     f'w:footer="{tw(_edge_y(pg, "foot", 20.0))}" w:gutter="0"/>')
            if len(cols) > 1:
                sect += f'<w:cols w:num="{len(cols)}" w:equalWidth="0">'
                for ci, (a, b1) in enumerate(spans):
                    gap = max(0.0, a - spans[ci + 1][1]) if ci + 1 < len(spans) else 0.0
                    sect += f'<w:col w:w="{tw(b1 - a)}" w:space="{tw(gap)}"/>'
                sect += "</w:cols>"
            pending = f"<w:sectPr>{sect}<w:bidi/></w:sectPr>"
            x.append(("SECT", pending))
    # the last section's settings stand at the end of the body, every other section's in its last paragraph
    last = max(i for i, v in enumerate(x) if isinstance(v, tuple))
    bodyxml = "".join(v if isinstance(v, str) else v[1] if i == last else para("", pitch=1, extra=v[1]) for i, v in enumerate(x))
    f = escape(_BAD.sub("", font), {'"': "&quot;"})
    heads = "".join(f'<w:style w:type="paragraph" w:styleId="Heading{i}"><w:name w:val="heading {i}"/><w:basedOn w:val="Normal"/>'
                    f'<w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:outlineLvl w:val="{i - 1}"/></w:pPr></w:style>' for i in (1, 2, 3))
    styles = (f'<w:styles {W}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="{f}" w:hAnsi="{f}" w:eastAsia="{f}" w:cs="{f}"/>'
              f'<w:sz w:val="{int(2 * body)}"/><w:szCs w:val="{int(2 * body)}"/><w:lang w:val="en-US" w:bidi="fa-IR"/></w:rPr></w:rPrDefault></w:docDefaults>'
              f'<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>{heads}</w:styles>')
    d.rel("styles", "styles.xml")
    typ = {"header": "header", "footer": "footer"}
    over = "".join(f'<Override PartName="/{p}" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.{typ[re.sub("[^a-z]", "", p[5:-4])]}+xml"/>'
                   for p in d.parts if p.endswith(".xml"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", HEAD + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
                   '<Default Extension="jpg" ContentType="image/jpeg"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                   '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
                   '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>' + over + "</Types>")
        z.writestr("_rels/.rels", HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{OFF}/officeDocument" Target="word/document.xml"/><Relationship Id="rId2" '
                   'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>')
        z.writestr("docProps/core.xml", HEAD + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                   f'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{escape(_BAD.sub("", title))}</dc:title><dc:creator></dc:creator></cp:coreProperties>')
        z.writestr("word/document.xml", HEAD + f"<w:document {NS}><w:body>{bodyxml}</w:body></w:document>")
        z.writestr("word/styles.xml", HEAD + styles)
        z.writestr("word/_rels/document.xml.rels", HEAD + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="{i}" Type="{OFF}/{k}" Target="{t}"/>' for i, k, t in d.rels) + "</Relationships>")
        for p, data in d.parts.items():
            z.writestr(p, data, zipfile.ZIP_STORED if p.endswith(".jpg") else zipfile.ZIP_DEFLATED)


def _edge_y(pg, kind, default):
    b = [b for b in pg.blocks if b.kind == kind]
    if not b:
        return default
    return max(5.0, min(v.box[1] for v in b) if kind == "head" else pg.height - max(v.box[3] for v in b))

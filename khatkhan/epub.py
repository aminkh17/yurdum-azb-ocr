"""An EPUB 3 book from document.Page: text that flows on any screen, right to left, with a contents list.

    write(out, pages, body, pictures)

The same pages as khatkhan/docx.py writes, and the same joining of printed lines (docx.joined). A book for a small screen has
no pages of its own, so three things go further than in the Word file: a paragraph that runs over a page's end (or a
column's) is one paragraph, the running heads and page numbers are left out (each printed page's place is kept as a
page mark, so a reader app can still go to "page 12"), and a footnote is linked with the number that points to it.

Nothing is guessed: a note is linked only when its number stands once in the page's text and once in front of a note at
the page's end. Every other note stays where it was printed, as a paragraph, because some apps show a linked note only
on a tap: a wrong or missing link would hide it.

Written as plain XML in a zip (no library), so that browser/epub.js can be the same code.
"""
from __future__ import annotations

import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4
from xml.sax.saxutils import escape

from khatkhan.docx import _BAD, _LATIN, _UP, joined

HEAD = '<?xml version="1.0" encoding="UTF-8"?>\n'
FILE_PAGES = 20         # a file of the book is closed at the first page end after this many pages: apps open a file whole
_NUM = "[0-9۰-۹٠-٩]"
# the number that points to a note: raised (khatkhan.numbers.raised_in), or in brackets as many books set it
_REF = re.compile(f"[⁰¹²³⁴-⁹]+|[(]{_NUM}{{1,2}}[)]|\\[{_NUM}{{1,2}}\\]")
# the number a note begins with: raised, in brackets, or plain with a dash, a dot or a space after it
_NOTE = re.compile(f"[(\\[]?([⁰¹²³⁴-⁹]+|{_NUM}{{1,2}}(?=[)\\]]| ?[-–ـ.:]| ))")
_SIGN = re.compile(f"[(\\[]?([⁰¹²³⁴-⁹]+|{_NUM}{{1,2}})([)\\]]| ?[-–ـ.:])|[-–ـ] ")      # surely a note's beginning, its number read or not
_LETTER = re.compile(r"[^\W\d_]")
_END = re.compile("[.!?؟:؛…»)\\]]$")       # a line that ends so ends its paragraph, as far as a page's end can tell

CSS = """body { margin: 0 5%; line-height: 1.9; }
p { margin: 0; text-indent: 1.2em; text-align: justify; }
h1, h2, h3 { margin: 1.6em 0 0.8em; line-height: 1.6; text-align: center; page-break-after: avoid; break-after: avoid; }
h1 { font-size: 1.5em; } h2 { font-size: 1.3em; } h3 { font-size: 1.1em; }
.c, .e, .row { text-indent: 0; } .c { text-align: center; } .e { text-align: left; }
.b { font-weight: bold; } .s { font-size: 0.85em; } .l { font-size: 1.2em; }
.row { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0 1em; } .verse { margin: 0.8em 4%; }
figure { margin: 1em auto; text-align: center; page-break-inside: avoid; break-inside: avoid; } img { width: 100%; height: auto; }
table { width: 100%; margin: 1em 0; border-collapse: collapse; } td { padding: 0.3em; vertical-align: middle; font-size: 0.85em; overflow-wrap: anywhere; }
.ruled td { border: 1px solid; }
mark { color: inherit; background: rgba(255, 200, 0, 0.3); }
sup { font-size: 0.7em; line-height: 0; } a { text-decoration: none; }
nav ol { list-style: none; } .notes { margin-top: 2em; padding-top: 0.6em; border-top: 1px solid; font-size: 0.85em; } .notes p { text-indent: 0; }
"""


def number(s: str) -> int:
    return int(re.sub(r"\D", "", unicodedata.normalize("NFKC", s)))


@dataclass
class Item:
    """A piece of the book: a block, or a paragraph out of several that a page's end had cut."""
    block: object
    rows: list
    page: object
    before: list = field(default_factory=list)      # numbers of the printed pages that begin before it
    breaks: list = field(default_factory=list)      # [place in its text, page number]: pages that begin inside it
    links: list = field(default_factory=list)       # [start, end, page number, note number] of the numbers that point to a note
    level: int = 0
    text: str = ""
    spans: list = field(default_factory=list)


def inline(text: str, spans: list, mark: bool, links=(), breaks=(), note=None) -> str:
    """Text as XHTML: Latin stretches left to right, raised numbers small, unsure spans marked, numbers linked.
    links: [start, end, target's id, own id]; note: the same for the number a note begins with."""
    raised = [m.span() for m in _UP.finditer(text)]
    latin = [m.span() for m in _LATIN.finditer(text)]
    tied = [*links, *([note] if note else [])]
    cut = {0, len(text)} | {v for s in raised + latin for v in s} | {v for t in tied for v in t[:2]} | {b[0] for b in breaks}
    if mark:
        cut |= {min(v, len(text)) for s in spans for v in s}
    cut, out = sorted(cut), []

    def pages(at):
        return "".join(pagebreak(n) for p, n in breaks if p == at)
    for a, b in zip(cut, cut[1:]):
        t = text[a:b]
        ltr = any(s <= a and b <= e for s, e in latin)
        if any(s <= a and b <= e for s, e in raised):     # drawn as docx.runs draws them, the mark before them for the same reason
            persian = not ltr and not re.search(r"[A-Za-z0-9]$", text[:a])
            rlm = "‏" * (persian and text[:a][-1:].isdigit())
            t = rlm + "<sup>" + "".join(chr((0x6F0 if persian else 0x30) + int(unicodedata.normalize("NFKC", c))) for c in t) + "</sup>"
        else:
            t = escape(_BAD.sub("", t))
        if ltr:
            t = f'<span dir="ltr">{t}</span>'
        for s, e, to, own in links:
            if s <= a and b <= e:
                t = f'<a epub:type="noteref" role="doc-noteref" href="#{to}"' + (f' id="{own}"' if a == s else "") + f">{t}</a>"
        if note and note[0] <= a and b <= note[1]:
            t = f'<a role="doc-backlink" href="#{note[2]}">{t}</a>'
        if mark and any(s <= a and b <= e for s, e in spans):
            t = f"<mark>{t}</mark>"
        out.append(pages(a) + t)
    return "".join(out) + pages(len(text))


def pagebreak(n: int) -> str:
    return f'<span epub:type="pagebreak" role="doc-pagebreak" id="page-{n}" aria-label="{n}"></span>'


def _plain(b) -> bool:
    return b.kind == "para" and not b.table and bool(b.rows)


def _starts(r):
    """The number a printed line begins with, when words follow it: None for any other line."""
    t = r.pieces[0].text
    m = _NOTE.match(t)
    return number(m.group()) if m and (_LETTER.search(t[m.end():]) or len(r.pieces) > 1) else None


def _refs(text: str) -> list:
    """The numbers in a text that may point to a note; one at its very beginning is a note's or a list's own."""
    return [number(m.group()) for m in _REF.finditer(text) if m.start()]


def notes_of(blocks: list) -> tuple[list, list, set]:
    """The notes at a page's end: ([(block, its rows)] before them, [(number or None, rows, block)], the numbers that can be linked)."""
    whole = [(b, b.rows) for b in blocks]
    seen, known = set(), []         # the numbers the lines above point to; the lines that begin with one of them
    for j, b in enumerate(blocks):
        for k, r in enumerate(b.rows):
            d = _starts(r) if _plain(b) else None
            if d in seen:
                known.append((d, j, k))
            seen |= set(_refs(" ".join(p.text for p in r.pieces)))
    if not known:
        return whole, [], set()
    low = min(known)[0]
    _, j0, k0 = [s for s in known if s[0] == low][-1]       # the notes run from there to the page's end
    head = whole[:j0] + ([(blocks[j0], blocks[j0].rows[:k0])] if k0 else [])
    tail = [(blocks[j0], blocks[j0].rows[k0:])] + whole[j0 + 1:]
    size = lambda bs: sum(len(p.text) for _, rows in bs for r in rows for p in r.pieces)  # noqa: E731
    if not all(_plain(b) for b, _ in tail) or size(tail) > 2 * size(head):
        return whole, [], set()
    notes, last, begin = [], None, []
    for b, rows in tail:
        for k, r in enumerate(rows):
            d = _starts(r)
            begin.append(d)
            if last is None or (d is not None and last < d <= last + 3):
                notes.append((d, [r], b)); last = d
            elif not k and _SIGN.match(r.pieces[0].text):       # a note whose number was lost or misread: one of its own, never linked
                notes.append((None, [r], b))
            else:
                notes[-1][1].append(r)
    refs = [d for b, rows in head if not b.table for d in _refs(joined(rows)[0])]
    return head, notes, {d for d, _, _ in notes if d is not None and begin.count(d) == 1 and refs.count(d) == 1}


def _goes_on(a: Item, b, page, blocks_page) -> bool:
    """Is block b the rest of paragraph a, cut by the end of a page or a column?"""
    p, q = a.block, b
    if not _plain(p) or not _plain(q) or p.bold != q.bold or not (p.size and q.size) or abs(p.size - q.size) > 0.1 * p.size:
        return False
    if blocks_page is page and q.box[1] >= a.rows[-1].box[1]:       # on one page only from a column's foot to the next one's head
        return False
    x, y = a.rows[-1], q.rows[0]
    if p.align not in ("both", "right") or q.align not in ("both", "right") or any(len(r.pieces) > 1 for r in (x, y)):
        return False
    hx, hy = x.box[3] - x.box[1], y.box[3] - y.box[1]
    full = x.box[0] - p.column[0] < 1.2 * hx and q.column[1] - y.box[2] < 0.7 * hy
    return full and not _END.search(x.pieces[-1].text) and _LETTER.search(y.pieces[0].text) is not None


def items_of(pages: list) -> tuple[list, list]:
    """The book in reading order: (items, notes), notes as [page number, number, rows, item index] for the linked ones."""
    sizes = sorted({int(2 * b.size) / 2 for pg in pages for b in pg.blocks if b.kind == "heading"}, reverse=True)
    levels = {s: min(3, i + 1) for i, s in enumerate(sizes)}
    out, linked, waiting, last_page = [], [], [], None
    for n, pg in enumerate(pages, 1):
        waiting.append(n)
        flow = [b for b in pg.blocks if b.kind not in ("head", "foot")]
        keep, notes, good = notes_of(flow)
        first = len(out)
        for b, rows in keep:
            if out and rows and _goes_on(out[-1], b, pg, last_page):
                it = out[-1]
                it.rows = it.rows + rows
                text = joined(it.rows)[0]
                at = text.find(" ", max(0, len(text) - len(joined(rows)[0]) - 1))       # never inside a word a hyphen had cut
                it.breaks += [[at if at >= 0 else len(text), w] for w in waiting]
                it.block = _follow(it.block, b)
            else:
                out.append(Item(b, rows, pg, before=waiting, level=levels[int(2 * b.size) / 2] if b.kind == "heading" else 0))
            waiting, last_page = [], pg
        old = {}
        for d, rows, b in notes:
            if d not in good:
                out.append(Item(b, rows, pg, before=waiting)); waiting = []
            else:
                old[d] = rows
        # the numbers that point to the linked notes: looked for in this page's part of the text
        for i in range(max(0, first - 1), len(out)):
            it = out[i]
            it.text, it.spans = joined(it.rows) if it.rows else ("", [])
            if i < first and not any(w == n for _, w in it.breaks):
                continue            # it ended on the page before
            start = next(p for p, w in it.breaks if w == n) if i < first else 0
            for m in _REF.finditer(it.text):
                d = number(m.group())
                if d in old and m.start() > start:
                    it.links.append([m.start(), m.end(), n, d])
                    linked.append([n, d, old.pop(d), i])
        for d, rows in old.items():         # its number was lost in the joining: the note stays in sight
            text, spans = joined(rows)
            out.append(Item(next(b for v, _, b in notes if v == d), rows, pg, text=text, spans=spans))
        last_page = pg
    if waiting and out:
        out[-1].breaks += [[len(out[-1].text), w] for w in waiting]     # empty pages at the end
    return out, linked


def _follow(a, b):
    """The block a joined paragraph is measured by from now on: the first one's look, the last one's column."""
    from dataclasses import replace
    return replace(a, column=b.column, box=b.box, align="both")


class _Book:
    def __init__(self, pictures, mark, body):
        self.pictures, self.mark, self.body, self.images = pictures, mark, body, []

    def item(self, it: Item) -> str:
        b, pages = it.block, "".join(pagebreak(n) for n in it.before)
        if b.kind == "image":
            self.images.append((f"images/image{len(self.images) + 1}.jpg", self.pictures(b.image)))
            flow = [v for v in it.page.blocks if v.kind not in ("head", "foot")]
            wide = max(1.0, max(v.box[2] for v in flow) - min(v.box[0] for v in flow))
            share = max(5, min(100, int(100 * (b.box[2] - b.box[0]) / wide + 0.5)))
            alt = escape(_BAD.sub("", b.text or ""), {'"': "&quot;"})
            return f'<figure style="width: {share}%">{pages}<img src="{self.images[-1][0]}" alt="{alt}"/></figure>\n'
        if b.table:
            return (f"<div>{pages}</div>\n" if pages else "") + self.table(b)
        cls = {"center": ["c"], "left": ["e"]}.get(b.align, [])
        links = [[s, e, f"note-{n}-{d}", f"ref-{n}-{d}"] for s, e, n, d in it.links]
        if it.level:
            return f"<h{it.level}>{pages}{inline(it.text, it.spans, self.mark, links, it.breaks)}</h{it.level}>\n"
        if len(it.rows) == 1 and len(it.rows[0].pieces) > 1:        # hemistichs, or a label and its value: apart, as printed
            parts, at = [], 0
            for p in it.rows[0].pieces:
                e = at + len(p.text)
                parts.append("<span>" + inline(p.text, p.unsure, self.mark, [[s - at, f - at, *r] for s, f, *r in links if at <= s and f <= e]) + "</span>")
                at = e + 1
            text, cls = pages + " ".join(parts) + "".join(pagebreak(n) for _, n in it.breaks), ["row"]
        else:
            text = pages + inline(it.text, it.spans, self.mark, links, it.breaks)
        cls += ["b"] * bool(b.bold) + (["s"] if b.size and b.size < 0.9 * self.body else ["l"] if b.size > 1.15 * self.body else [])
        return "<p" + (f' class="{" ".join(cls)}"' if cls else "") + f">{text}</p>\n"

    def table(self, b) -> str:
        t = b.table
        n, m = t["n_rows"], t["n_cols"]
        grid = [[None] * m for _ in range(n)]
        for c, cell in enumerate(t["cells"]):
            for i in range(cell[0], min(n, cell[0] + cell[2])):
                for j in range(cell[1], min(m, cell[1] + cell[3])):
                    grid[i][j] = c
        x, done = f'<table{" class=" + chr(34) + "ruled" + chr(34) if t["ruled"] else ""}>\n', set()
        for i in range(n):
            x += "<tr>"
            for j in range(m):
                c = grid[i][j]
                if c in done:
                    continue
                if c is None:
                    x += "<td></td>"; continue
                done.add(c)
                _, _, rs, cs, _, rows = t["cells"][c]
                rs, cs = min(rs, n - i), min(cs, m - j)
                x += "<td" + (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "") + ">"
                x += "<br/>".join(inline(*joined([r]), self.mark) for r in rows) + "</td>"
            x += "</tr>\n"
        return x + "</table>\n"

    def note(self, n: int, d: int, rows: list) -> str:
        text, spans = joined(rows)
        a, b = _NOTE.match(text).span(1)
        body = inline(text, spans, self.mark, note=[a, b, f"ref-{n}-{d}"])
        return f'<aside epub:type="footnote" role="doc-footnote" id="note-{n}-{d}"><p>{body}</p></aside>\n'


def _contents(entries: list) -> str:
    """[(level, address, text)] as nested lists; a level that skips one is only one deeper."""
    out, stack = "", []
    for level, href, text in entries:
        was = len(stack)
        while stack and stack[-1] >= level:
            stack.pop()
        stack.append(level)
        now = len(stack)
        out += "<ol>\n" if now > was else "</li>\n" + "</ol>\n</li>\n" * (was - now)
        out += f'<li><a href="{href}">{text}</a>'
    return out + "</li>\n" + "</ol>\n</li>\n" * (len(stack) - 1) + "</ol>\n"


def _digits(n: int) -> str:
    return "".join(chr(0x6F0 + int(c)) for c in str(n))


def parts(pages: list, body: float, pictures=None, mark: bool = True, title: str = "", uid: str = "", modified: str = "") -> list:
    """The files of the book in order: [(name, text or bytes)]."""
    book = _Book(pictures, mark, body)
    items, notes = items_of(pages)
    title = escape(_BAD.sub("", title)).strip() or "بی‌نام"
    # files: a new one where a large heading opens a page, and at the first page end after FILE_PAGES pages
    files, begun = [], 0
    for i, it in enumerate(items):
        if not files or (it.before and ((it.level == 1 and not items[i - 1].level) or it.before[0] - begun >= FILE_PAGES)):
            files.append([]); begun = it.before[0] if it.before else 1
        files[-1].append(i)
    xs, heads, places = [], [], []
    for k, idx in enumerate(files or [[]], 1):
        name, x, verse = f"text-{k:03d}.xhtml", "", False
        for i in idx:
            it = items[i]
            pair = _plain(it.block) and len(it.rows) == 1 and len(it.rows[0].pieces) == 2
            near = [items[o] for o in (i - 1, i + 1) if idx[0] <= o <= idx[-1]]
            inside = pair and any(_plain(o.block) and len(o.rows) == 1 and len(o.rows[0].pieces) == 2 for o in near)
            if inside != verse:
                x += '<div class="verse">\n' if inside else "</div>\n"
                verse = inside
            h = book.item(it)
            if it.level:
                heads.append((it.level, f"{name}#head-{len(heads) + 1}", escape(_BAD.sub("", _UP.sub("", it.text))).strip() or "…"))
                h = h.replace(f"<h{it.level}>", f'<h{it.level} id="head-{len(heads)}">', 1)
            places += [(n, name) for n in it.before] + [(n, name) for _, n in it.breaks]
            x += h
        x += "</div>\n" if verse else ""
        mine = [v for v in notes if v[3] in idx]
        if mine:
            x += '<section class="notes" epub:type="footnotes">\n' + "".join(book.note(n, d, rows) for n, d, rows, _ in mine) + "</section>\n"
        xs.append((name, _xhtml(title, x or "<p></p>\n")))
    places = places or [(1, xs[0][0])]
    page_list = [(1, f"{f}#page-{n}" if items else f, _digits(n)) for n, f in places]
    toc = _contents(heads or [(1, h, "صفحه‌ی " + t) for _, h, t in page_list])
    nav = _xhtml(title, f'<nav epub:type="toc" role="doc-toc" id="toc">\n<h1>فهرست</h1>\n{toc}</nav>\n'
                        f'<nav epub:type="page-list" role="doc-pagelist" id="pages" hidden="hidden">\n<h1>صفحه‌ها</h1>\n{_contents(page_list)}</nav>\n')
    uid = uid or f"urn:uuid:{uuid4()}"
    modified = modified or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    man = '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>\n<item id="css" href="style.css" media-type="text/css"/>\n'
    man += "".join(f'<item id="text{k}" href="{n}" media-type="application/xhtml+xml"/>\n' for k, (n, _) in enumerate(xs, 1))
    man += "".join(f'<item id="image{k}" href="{n}" media-type="image/jpeg"/>\n' for k, (n, _) in enumerate(book.images, 1))
    opf = (HEAD + '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid" xml:lang="fa" dir="rtl">\n'
           f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n<dc:identifier id="uid">{escape(uid)}</dc:identifier>\n<dc:title>{title}</dc:title>\n'
           f'<dc:language>fa</dc:language>\n<meta property="dcterms:modified">{escape(modified)}</meta>\n</metadata>\n<manifest>\n{man}</manifest>\n'
           '<spine page-progression-direction="rtl">\n' + "".join(f'<itemref idref="text{k}"/>\n' for k in range(1, len(xs) + 1)) + "</spine>\n</package>\n")
    box = (HEAD + '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n<rootfiles>\n'
           '<rootfile full-path="book/package.opf" media-type="application/oebps-package+xml"/>\n</rootfiles>\n</container>\n')
    return [("mimetype", "application/epub+zip"), ("META-INF/container.xml", box), ("book/package.opf", opf), ("book/nav.xhtml", nav), ("book/style.css", CSS),
            *[(f"book/{n}", x) for n, x in xs], *[(f"book/{n}", d) for n, d in book.images]]


def _xhtml(title: str, body: str) -> str:
    return (HEAD + '<!DOCTYPE html>\n<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="fa" xml:lang="fa" dir="rtl">\n'
            f'<head>\n<title>{title}</title>\n<link rel="stylesheet" type="text/css" href="style.css"/>\n</head>\n<body dir="rtl">\n{body}</body>\n</html>\n')


def write(out, pages: list, body: float, pictures=None, mark: bool = True, title: str = "", uid: str = "", modified: str = ""):
    with zipfile.ZipFile(out, "w") as z:
        for name, data in parts(pages, body, pictures, mark, title, uid, modified):
            # the mimetype comes first and unpacked: that is how a file is known for an EPUB
            z.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_STORED if name == "mimetype" or name.endswith(".jpg") else zipfile.ZIP_DEFLATED)

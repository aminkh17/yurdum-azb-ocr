"""The text of a typed Persian PDF, put right from where its letters stand on the page.

    page_text(textpage) -> str          lines rebuilt from the letters' places
    best(textpage, words) -> (text or None, Verdict, "as it is" | "rebuilt")    None: read the page from its picture
    page_lines(textpage) -> [(text, left, right, baseline, size)];  page_blocks(lines, width, height) -> document.Page
    python -m khatkhan.pdftext FILE.pdf [MODEL_DIR]       (the model folder's word list decides what is real text)
    python -m khatkhan.pdftext FILE.pdf MODEL_DIR OUT.docx     a Word file of right-to-left paragraphs and headings

A PDF stores letters in the order they were drawn. Chrome's print puts whole words of a Persian line in the drawing
order, sets the dots of Noto Naskh as shapes of their own under or over the line, and loses spaces, so a copy is
nonsense, yet every letter's place is exact. So the order stored in the file is thrown away: letters whose baselines are
near are one line, a line is sorted from left to right as the eye sees it, and khatkhan.bidi.reading, which turns what the
reader sees into text, turns it into reading order, numbers and Latin words included. What a word list then does not
recognise is not shown as text (khatkhan/textlayer.py): that page is read from its picture.
"""
from __future__ import annotations

import ctypes
import re
import statistics
import sys
import unicodedata
from collections import Counter

from khatkhan import bidi, textlayer

ZWNJ = "\u200c"
ALM = "\u061c"       # Arabic letter mark: no shape, and to the reordering an Arabic letter
SAME_LINE = 0.55      # letters this much of the letter size apart in height are on one line: dots drawn as their own
                      # shapes sit up to 0.5 off the baseline (Noto Naskh), lines of text at least 1.0 apart
GAP = 0.18            # a gap this wide without a space character is a space, where a page has next to no spaces
PIECES = 0.05         # more of the letters than this off their line's baseline: the font sets the dots as shapes of their
                      # own and PDFium drops the dotless letters under them, so the text has holes (Chrome, Noto Naskh)
NUM_WIDE = 0.5        # two digits this far apart (of the letter size: about one digit's own advance) are two numbers, always: a
                      # table sets its cells without a space between them, and «31,237» «207» «24589» came out as one number
NUM_UNSURE = 0.08     # from here up to NUM_WIDE the gap may be a lost space or a tight table's cells: broken, and both numbers
                      # marked unsure. Digits of one number stand under 0.05 apart in every font measured (84 files; but
                      # 0.15 for Noto Naskh's ۱ as Chrome sets it in pieces, pages that are given up anyway). Closer than
                      # this, two cells cannot be told from one number. (0.2 at first; the report half's tables, set 0.1
                      # apart, showed 2-3 of 324 numbers glued, and it was lowered after that was seen.)
GUTTER = 0.9          # a gap this wide (of the letter size) ...
GUTTER_LINES = 2      # ... at one place in this many lines: columns or a table. A line is read across the whole page here,
                      # so such a page is not shown as text: it is read from its picture, which knows columns and tables
HOLE = "\ufffd"       # a shape the file gave no letter for
DOUBT = "\ue000"      # stands beside a digit while a line is put together: its number is unsure (never in what comes out)
_NUMBER = "0-9۰-۹٠-٩.,٫٬/:٪%−-"
NO_JOIN = set("اآأإدذرزژوؤةۀء")       # letters that never join the next one: no half-space can hide after them
ALEF = set("اآأإ")
TO_FA = {0x64A: "ی", 0x649: "ی", 0x643: "ک", 0x200F: None, 0x200E: None, 0xAD: None, 0x200D: None}


def letters(tp) -> list[tuple]:
    """(x, baseline y, x of the right edge, size, character, width of the ink, its number) of each character that was drawn."""
    import pypdfium2.raw as c
    out = []
    x, y, r, m = ctypes.c_double(), ctypes.c_double(), c.FS_RECTF(), c.FS_MATRIX()
    x0, x1, y0, y1 = (ctypes.c_double() for _ in range(4))
    for i in range(c.FPDFText_CountChars(tp)):
        u = c.FPDFText_GetUnicode(tp, i)
        if not u or u in (10, 13) or c.FPDFText_IsGenerated(tp, i) == 1:
            continue
        if not c.FPDFText_GetCharOrigin(tp, i, x, y) or not c.FPDFText_GetLooseCharBox(tp, i, r):
            continue
        size = c.FPDFText_GetFontSize(tp, i) or 1.0
        if c.FPDFText_GetMatrix(tp, i, m):       # the size as printed: the font's times its matrix's scale
            size *= (m.c ** 2 + m.d ** 2) ** 0.5 or 1.0
        c.FPDFText_GetCharBox(tp, i, x0, x1, y0, y1)
        out.append((x.value, y.value, max(r.right, x.value), size, chr(u), round((x1.value - x0.value) / size, 2), len(out)))
    return out


def lines(ls: list[tuple], size: float) -> dict[float, list[tuple]]:
    """The letters by the baseline of their line, top to bottom: the heights most letters stand on are the baselines, and
    a letter at another height joins the nearest one."""
    count = Counter(round(l[1], 1) for l in ls)
    base = []
    for y, _ in count.most_common():
        if all(abs(y - b) > SAME_LINE * size for b in base):
            base.append(y)
    rows = {b: [] for b in sorted(base, reverse=True)}
    for l in ls:
        rows[min(base, key=lambda b: abs(b - l[1]))].append(l)
    return rows


def _mark(ch: str) -> bool:
    return unicodedata.combining(ch) > 0


def _letter(ch: str) -> bool:
    """What a vowel mark can stand on: beside a number it belongs to the word on its other side («بعداً ۳» came out «بعدا ً۳»)."""
    return ch.isalpha() and not _mark(ch)


def base_of(m: int, ls: list[tuple]) -> int | None:
    """The letter a vowel mark was stored beside: drawn from left to right, a mark comes just after its letter, so where
    PDFium has turned the run round (the letters go from right to left) it stands just before it. Its own place misleads: a mark on ر is drawn over the next letter."""
    a, b = (next((i for i in js if _letter(ls[i][4])), None)
            for js in (range(m - 1, -1, -1), range(m + 1, len(ls))))
    off = lambda i: max(ls[i][0] - ls[m][0], ls[m][0] - ls[i][2], 0) / ls[m][3] + (9 if abs(ls[i][1] - ls[m][1]) > ls[m][3] else 0)   # noqa: E731
    near = [i for i in (a, b) if i is not None and off(i) < 0.5]
    if len(near) == 2:
        return b if ls[b][0] < ls[a][0] else a
    if near:
        return near[0]
    # Chrome stores some marks away from their letter: the nearest one on the page then
    i = min((i for i, l in enumerate(ls) if _letter(l[4])), key=off, default=None)
    return i if i is not None and off(i) < 0.5 else None


def seen_order(row: list[tuple], ls: list[tuple]) -> list[tuple]:
    """One line from left to right as the eye sees it, each vowel mark just after its letter."""
    # at one place, from the left: a half-space (it follows its letter, which stands to the right of this place), the
    # alef of a lam-alef drawn as one shape, the letter, a space
    rank = lambda l: 0 if l[4] == ZWNJ else 3 if l[4].isspace() else 1 if l[4] in ALEF else 2      # noqa: E731
    out = sorted((l for l in row if not _mark(l[4])), key=lambda l: (round(l[0], 1), rank(l)))
    for m in (l for l in row if _mark(l[4])):
        i = base_of(m[6], ls)
        at = next((k for k, l in enumerate(out) if i is not None and l[6] == ls[i][6]), None)
        if at is not None:
            out.insert(at + 1, m)
    return out


PAIRS = ("()", "[]", "{}", "«»")


def _balanced(seen: str, at: list[int], opening: str) -> bool:
    depth, ok = 0, True
    for i in at:
        depth += 1 if seen[i] == opening else -1
        ok &= depth >= 0
    return ok and depth == 0


def _sides(seen: str, i: int) -> tuple[bool, bool]:
    return i > 0 and seen[i - 1].isalnum(), i + 1 < len(seen) and seen[i + 1].isalnum()


def by_meaning(lines: list[str]) -> bool:
    """A file names a bracket by its look (Chrome: the shape that was drawn) or by its meaning (Khatkhan's own writer, as
    pdf.js hands it out; then every one is the other way round as seen). Which, is one fact about the page, and no
    single line can tell: a bracket that opens on one line and closes on the next pairs up neither way. So the page's
    lines vote: a line whose brackets pair up only one way, and a bracket with its word on one side only (as seen, «(»
    has its word on the right). A page named by meaning is turned round as a whole before its lines are put right.
    (browser/pdftext.js byMeaning: 2 numbers beside brackets were silently wrong there without it.)"""
    look = meaning = 0
    for seen in lines:
        for p in PAIRS:
            at = [i for i, ch in enumerate(seen) if ch in p]
            if not at:
                continue
            a, b = _balanced(seen, at, p[0]), _balanced(seen, at, p[1])
            if a != b:
                look, meaning = look + a * len(at), meaning + b * len(at)
            for i in at:
                left, right = _sides(seen, i)
                if left != right:
                    if (seen[i] == p[0]) == right:
                        look += 1
                    else:
                        meaning += 1
    return meaning > 2 * look and meaning >= 2


def turned(seen: str) -> str:
    return seen.translate(str.maketrans("".join(PAIRS), "".join(p[::-1] for p in PAIRS)))


def brackets(seen: str) -> str:
    """Whichever way a line runs, a bracket with its word on the right looks like «(» and one with its word on the left
    like «)». PDFium turns some round and not others beside Latin words, so in a line whose brackets do not pair up as
    seen, each is set by the side its word is on."""
    for p in PAIRS:
        at = [i for i, ch in enumerate(seen) if ch in p]
        if _balanced(seen, at, p[0]):
            continue
        t = list(seen)
        for i in at:
            left, right = _sides(seen, i)
            if left != right:
                t[i] = p[1] if left else p[0]
        seen = "".join(t)
    return seen


def end_shapes(rows: list[list[tuple]]) -> set[tuple]:
    """(letter, ink width) pairs that are a letter's shape at the end of a joined run. Chrome leaves half-spaces out of a
    PDF, but «می» before «شد» is still drawn with the ی that ends a word: the same letter and width as before a space."""
    end, inside = Counter(), Counter()
    for row in rows:
        for left, l in zip([None] + row, row):
            if bidi._rtl(l[4]) and l[4] not in NO_JOIN:
                k = (l[4], l[5])
                if left is None or left[4].isspace():
                    end[k] += 1
                elif bidi._rtl(left[4]):
                    inside[k] += 1
    return {k for k, n in end.items() if n >= 2 and n >= 2 * inside[k]}


def seen_text(row: list[tuple], size: float, gaps: bool, ends: set, doubt: set | None = None) -> str:
    """One line in seen_order as text, still as seen from left to right. `doubt` collects the numbers that may be one
    number or two (unsure_spans finds them again once the line is in reading order: a number keeps its own order)."""
    out, right = [], None
    for l in row:
        x, ch = l[0], l[4]
        if ch.isspace():
            out.append(" "); right = None; continue
        # Chrome also loses spaces beside Latin words, brackets and commas; between two Persian letters a gap may be the
        # letter's own shape, so there only a page without spaces is judged by its gaps
        turn = bool(out) and not (bidi._rtl(ch) and bidi._rtl(out[-1][-1])) and not (ch.isdigit() and out[-1][-1].isdigit())
        if right is not None and ch.isdigit() and out and out[-1][-1].isdigit() and x - right > NUM_UNSURE * size:
            out.append(" " if x - right > NUM_WIDE * size else DOUBT + " " + DOUBT)
        elif (gaps or turn) and right is not None and x - right > GAP * size:
            out.append(" ")
        elif (ch, l[5]) in ends and out and bidi._rtl(out[-1][-1]):
            out.append(ZWNJ)
        out.append(ch)
        right = max(l[2], right or l[2])
    text = " ".join(unicodedata.normalize("NFKC", "".join(out)).translate(TO_FA).split())
    if DOUBT in text:
        for m in re.finditer(f"[{_NUMBER}]*{DOUBT}[{_NUMBER}]*", text):
            if doubt is not None:
                doubt.add(m.group(0).replace(DOUBT, ""))
        text = text.replace(DOUBT, "")
    return text


def unsure_spans(text: str, doubt: set = frozenset()) -> list[tuple]:
    """What of a line in reading order must be shown as unsure, never as plain text: a shape without a letter; the whole
    number such a shape stands in (the digits on its two sides change places when the line is turned: «۱۲?۳۴» may be
    «۳۴?۱۲»); and a number that may be two, or two that may be one (seen_text's doubt)."""
    spans = []
    for m in re.finditer(r"\S+", text):
        w = m.group(0)
        if HOLE in w and any(ch.isdigit() for ch in w):
            spans.append(m.span())
        else:
            spans += [(m.start() + i, m.start() + i + 1) for i, ch in enumerate(w) if ch == HOLE]
    for d in doubt:
        if d:
            spans += [m.span() for m in re.finditer(f"(?<![{_NUMBER}]){re.escape(d)}(?![{_NUMBER}])", text)]
    out = []
    for a, b in sorted(set(spans)):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def gutter(rows: list[list[tuple]], size: float, bases: list[float] | None = None) -> bool:
    """Columns or a table: a wide gap that stands at the same place in GUTTER_LINES lines or more. rows: seen_order's,
    bases: their baselines. The two sides of the gap need not be one line: columns whose lines stand at other heights
    are lines of their own here, so a piece with another to its right within 0.8 of the letter size up or down counts
    (lines of one column are at least one letter size apart)."""
    pieces = []                                          # (left, right, baseline): a line cut at its wide gaps
    for n, row in enumerate(rows):
        right = None
        for l in row:
            if l[4].isspace() or l[4] == ZWNJ:
                continue
            if right is None or l[0] - right > GUTTER * size:
                pieces.append([l[0], l[2], bases[n] if bases else float(n) * 9 * size])
            pieces[-1][1] = right = max(l[2], right if right is not None and l[0] - right <= GUTTER * size else l[2])
    strips = []
    for a in pieces:
        beside = [b[0] for b in pieces if b[0] - a[1] > GUTTER * size and abs(b[2] - a[2]) <= 0.8 * size]
        if beside:
            strips.append((a[1] + 0.15 * size, min(beside) - 0.15 * size))
    # the most strips open at one place: it is some strip's left edge
    return any(sum(x0 <= a <= x1 for x0, x1 in strips) >= GUTTER_LINES for a, _ in strips)


def logical(s: str) -> str:
    """A line as seen, turned into reading order (khatkhan/pastefix.py turns pasted lines with it too)."""
    # A number at the left end of a line: read, it comes after the Persian word on its right, and that word decides how
    # the number and its signs were laid out («۱٪» after a Persian letter is drawn «٪۱»). The reordering looks to the
    # left for that word and finds the edge of the line, so «دارای ٪۱» came back as «٪۱»: it is told what stood there
    k = next((i for i, ch in enumerate(s) if ch.isalpha()), len(s))
    if k < len(s) and bidi._rtl(s[k]) and any(ch.isdigit() for ch in s[:k]):
        s = ALM + s
    # bidi.reading leaves a line without letters as seen; here a Persian comma or the like still says which way it runs
    s = bidi.to_logical(s) if any(ch in "،؛؟٪" for ch in s) else bidi.reading(s)
    return s.replace(ALM, "")


def read(seen: str) -> str:
    """A line as seen, in reading order."""
    return " ".join(logical(brackets(seen)).split())


def page_lines(tp) -> list[tuple] | None:
    """The page's lines from top to bottom: (text, left end, right end, baseline, letter size, unsure spans), in the
    page's own measure (points, from the bottom). None: the page is not to be shown as text (page_why says why)."""
    return page_why(tp)[0]


def page_why(tp, columns: bool = True) -> tuple[list | None, str]:
    """(page_lines, "") or (None, why): "letters in pieces" (some are missing), "columns or a table". columns=False
    rebuilds a page of columns or a table all the same, each line read across the whole page."""
    ls = letters(tp)
    if not ls:
        return [], ""
    size = statistics.median(l[3] for l in ls)
    rows = lines(ls, size)
    seen = [seen_order(r, ls) for r in rows.values()]
    if columns and gutter(seen, size, list(rows)):
        return None, "columns or a table"
    rtl = [abs(l[1] - b) > 0.1 * size for b, r in rows.items() for l in r if bidi._rtl(l[4])]
    if sum(rtl) > PIECES * len(rtl):
        return None, "letters in pieces"
    gaps = sum(l[4].isspace() for l in ls) < 0.08 * len(ls)
    # a producer that writes half-spaces needs no guessing
    ends = set() if any(l[4] == ZWNJ for l in ls) else end_shapes(seen)
    doubts = [set() for _ in seen]
    texts = [seen_text(r, size, gaps, ends, d) for r, d in zip(seen, doubts)]
    if by_meaning(texts):
        texts = [turned(t) for t in texts]
    out = []
    for (b, r), t, d in zip(rows.items(), map(read, texts), doubts):
        ink = [l for l in r if not l[4].isspace() and l[4] != ZWNJ]
        if t and ink:
            out.append((t, min(l[0] for l in ink), max(l[2] for l in ink), b, statistics.median(l[3] for l in ink), unsure_spans(t, d)))
    return out, ""


def page_text(tp) -> str | None:
    """None: the letters are in pieces, some of them missing."""
    rows = page_lines(tp)
    return None if rows is None else "\n".join(r[0] for r in rows)


HEADING = 1.15        # a line whose letters are this much bigger than the body's is a heading
NEW_PARA = 1.25       # a line this much further down than the lines before it are from each other begins a paragraph


def page_blocks(rows: list[tuple], width: float, height: float, body: float | None = None):
    """The lines of page_lines as a document.Page of paragraphs and headings, for khatkhan.docx. A typed page
    says where a paragraph ends by the room it leaves: lines of one paragraph are one pitch apart, the next paragraph
    begins further down, and a heading is set in bigger letters. `body`: the document's body letter size (body_size),
    else the page's own."""
    from khatkhan.document import Block, Page, Piece, Row
    if not rows:
        return Page(width, height, [])
    body = body or body_size([rows])
    steps = sorted(a[3] - b[3] for a, b in zip(rows, rows[1:]) if abs(a[4] - b[4]) < 0.1 * body and a[3] - b[3] > 0)
    pitch = steps[len(steps) // 4] if steps else 1.6 * body          # the lower quartile: steps between paragraphs are the larger ones
    groups = []
    for prev, r in zip([None] + rows, rows):
        if prev is None or abs(r[4] - prev[4]) > 0.1 * body or not 0 < prev[3] - r[3] < NEW_PARA * pitch * max(r[4], prev[4]) / body:
            groups.append([])
        groups[-1].append(r)
    x0, x1 = min(r[1] for r in rows), max(r[2] for r in rows)
    blocks = []
    for g in groups:
        size = statistics.median(r[4] for r in g)
        rs = []
        for t, a, b, base, s, *more in g:
            y = height - base
            box = [a, y - 0.8 * s, b, y + 0.25 * s]
            # a shape the file gave no letter for stands in the text as «\ufffd»: shown as unsure, never left out; so
            # is a number that holds one, or that may be two numbers (unsure_spans)
            rs.append(Row([Piece(t, box, list(more[0]) if more else unsure_spans(t), base=y)], box))
        right, left = [r.box[2] for r in rs], [r.box[0] for r in rs]
        mid = [(a + b) / 2 for a, b in zip(left, right)]
        spread = lambda v: max(v) - min(v)      # noqa: E731
        if spread(right) < size and (len(rs) == 1 and x1 - right[0] < size or len(rs) > 1):
            align = "both" if len(rs) > 2 and spread(left[:-1]) < size else "right"
        elif spread(mid) < size and abs(mid[0] - (x0 + x1) / 2) < 2 * size:
            align = "center"
        elif spread(left) < size:
            align = "left"
        else:
            align = "right"
        gaps = sorted(a.pieces[0].base - b.pieces[0].base for a, b in zip(rs[1:], rs))
        blocks.append(Block("heading" if size >= HEADING * body and len(rs) <= 3 else "para", [min(left), rs[0].box[1], max(right), rs[-1].box[3]], rs,
                            align=align, column=[x0, x1], size=size, pitch=gaps[len(gaps) // 2] if gaps else 0.0))
    return Page(width, height, blocks)


def body_size(pages: list) -> float:
    """The letter size most of the text of these pages (their page_lines) is set in, by characters."""
    c = Counter()
    for rows in pages:
        for r in rows or []:
            c[round(2 * r[4]) / 2] += len(r[0])
    return c.most_common(1)[0][0] if c else 12.0


def best(tp, words: set | None):
    """The page's text if it is real Persian: rebuilt from the letters' places, or as stored if only that is known words.
    The word list cannot see numbers, and PDFium's own order turns some round («7.62x51» -> «51x7.62»): the rebuilt text
    goes first even where the stored one has a word more in the list."""
    rows, why = page_why(tp)
    return _best(tp, None if rows is None else "\n".join(r[0] for r in rows), words, why)


def marked(rows: list[tuple]) -> str:
    """page_lines as text with what is unsure in ⟦ ⟧, as `khatkhan read` prints a scan's lines."""
    out = []
    for r in rows:
        t, last, parts = r[0], 0, []
        for a, b in r[5]:
            parts += [t[last:a], "⟦", t[a:b], "⟧"]; last = b
        out.append("".join(parts) + t[last:])
    return "\n".join(out)


def best_marked(tp, words: set | None):
    """best(), the rebuilt text with its unsure numbers and shapes in ⟦ ⟧ (a number that may be two, a shape without a
    letter): what a person is shown."""
    rows, why = page_why(tp)
    t, v, how = _best(tp, None if rows is None else "\n".join(r[0] for r in rows), words, why)
    return (marked(rows) if t is not None and how == "rebuilt" else t), v, how


def _best(tp, new, words, why="letters in pieces"):
    if new is None:
        say = {"letters in pieces": "dots drawn apart from their letters", "columns or a table": "wide gaps at one place down the page"}
        return None, textlayer.Verdict(False, why, say.get(why, why)), "rebuilt"
    raw = tp.get_text_bounded()
    a, b = textlayer.check(raw, words), textlayer.check(new, words)
    if b.take:
        return new, b, "rebuilt"
    if a.take:
        return raw, a, "as it is"
    return None, b if b.hit > a.hit else a, "rebuilt"


def to_docx(pdf, out, words: set | None, font: str = "Vazirmatn", mark: bool = True) -> str:
    """A typed PDF as a Word file of right-to-left paragraphs and headings. Returns "good" and writes `out`, or says why
    not and writes nothing: every page must be rebuilt and known as real Persian (a page given as it is stored has no
    places to make paragraphs from, and one read from its picture goes through `khatkhan convert`)."""
    import pypdfium2 as pdfium
    from khatkhan import docx
    doc = pdfium.PdfDocument(str(pdf))
    try:
        lines_, sizes = [], []
        for i in range(len(doc)):
            tp = doc[i].get_textpage()
            rows, why = page_why(tp)
            t, v, how = _best(tp, None if rows is None else "\n".join(r[0] for r in rows), words, why)
            if t is None or how != "rebuilt":
                return v.kind if t is None else "only the stored text is known words"
            lines_.append(rows); sizes.append(doc[i].get_size())
        body = body_size(lines_)
        pages = [page_blocks(rows, w, h, body) for rows, (w, h) in zip(lines_, sizes)]
        docx.write(out, pages, font, body, None, mark=mark)
        return "good"
    finally:
        doc.close()


if __name__ == "__main__":
    import pypdfium2 as pdfium
    ws = textlayer.word_list(sys.argv[2]) if len(sys.argv) > 2 else None
    if len(sys.argv) > 3:
        print(to_docx(sys.argv[1], sys.argv[3], ws))
        raise SystemExit
    doc = pdfium.PdfDocument(sys.argv[1])
    for i in range(len(doc)):
        t, v, how = best_marked(doc[i].get_textpage(), ws)
        print(f"--- page {i + 1}: " + (how if t is not None else "read the picture") + f" ({v.why})")
        if t is not None:
            print(t)

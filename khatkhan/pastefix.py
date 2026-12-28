"""Broken Persian text put right from the text alone: what was copied out of a PDF and pasted.

    fix(text, words) -> Fix(text, kind, steps, unsure)        words: the reader's word list (khatkhan.textlayer.word_list)
    python -m khatkhan.pastefix MODEL_DIR < pasted.txt

A copy out of a typed PDF is broken in a few known ways, and three of them can be seen in the text
itself and undone without the file:
  - the joined letter shapes (presentation forms, U+FB50-FEFF) in place of the letters: folded back, Arabic ي ى ك
    among them written ی ک; typed Arabic ي ك and Arabic-Indic digits are changed only in a text that has no Persian
    ی, ک or digit of its own (a text from an Arabic keyboard), so a quotation in Arabic inside right text is left alone;
  - every line in the order it is seen, left to right («ملاس» for «سلام»): turned into reading order by khatkhan.bidi,
    numbers, Latin words and brackets with it;
  - single words turned round while the line's order is right (what Chrome's own viewer copies out of a PDF that Chrome
    printed), with brackets and commas on the wrong side of their word: each word the word list knows only backwards is
    turned round.
Which of these a text has is decided by the word list, over the whole text: how many of its words are known only as
they are, and how many only backwards. Text with neither sign keeps its order and its words; what may still change in it
is the Arabic ي, ك and digits of a text that has no Persian ones (3 of 3,000 right Wikipedia paragraphs):
a tool that harms good text is worse than none.

Limits, known and not solved: a text typed wholly on an Arabic keyboard with an Arabic quotation in it has the
quotation's ي and ك made Persian with the rest (nothing cheap tells the two apart inside one text); text in joined
shapes without a single Persian letter or digit is taken for Arabic and left alone unless the word list knows 78 % of
its words; a run of 20,000 characters without a space is handled in well under a second, as any other text.

What cannot be seen in the text is not guessed. Half-spaces that the copy lost leave no trace (the word list holds
«میشود» and «می‌شود» as one word), and numbers that an extractor turned round while leaving the letters right (pypdf
does) look like any other number: both come back as they went in. Where the letters are scrambled inside the words, or
are not Persian letters at all, kind says "not repairable": the file itself is needed (khatkhan/pdftext.py).

browser/pastefix.js is the same code for the browser.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass, field

from khatkhan import bidi, pdftext
from khatkhan.lexicon import norm

HIT = 0.78           # as khatkhan.textlayer: under this share of known words a text is not called right
VISUAL = 0.15        # at most this share of the telling words known only as they are: every line is in seen order
RATIO = 20.0         # as the kaf/gaf chooser: a word seen this many times more often than its mirror image is the one meant
LONE = 0.10          # more of the words than this single letters other than «و», and five of them: the letters are in pieces
                     # (right Wikipedia paragraphs with «د» and «ل» of Spanish and French names reached 0.05-0.12 with 1-2)
LEFT = 0.01          # more of the words than this still known only backwards after the lines were turned: not that simple
MIXED = 0.10         # at least this share known only backwards (and two of them): single words are turned round
_FORM = re.compile("[ﭐ-﷿ﹰ-ﻼ]")
_WORD = re.compile("[ء-يٱ-ۓەۺ-ۿ‌ً-ٰٟ]+")
_LETTER = re.compile("[ء-يٱ-ۓەۺ-ۿ]")
_ODD = re.compile("[-�\x00-\x08\x0b\x0c\x0e-\x1f]")
_FA_YEH, _FA_KAF = re.compile("[یﯼ-ﯿ]"), re.compile("[کﮎ-ﮑ]")
_PERSIAN = re.compile("[پچژگیک۰-۹]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")
_FA_DIGIT = re.compile("[\u06f0-\u06f9]")
_COMMA = re.compile("(^|[ (\u00ab\\[])\u060c([0-9\u06f0-\u06f9\u0660-\u0669]+)(?= |$)")
_TURNED = re.compile("\u00bb\\S[^\u00ab\u00bb\\n]*\\S\u00ab")       # »word« : closing first, tight against the words
_PROPER = re.compile("\u00ab\\S[^\u00ab\u00bb\\n]*\\S\u00bb")
_LEAD = re.compile("(?m)^[.\u060c\u061b][\u0621-\u064a\u067e-\u06d3]")      # a line that begins with its full stop
_ZERO = "0\u06f0\u0660"
_D = "[0-9\u06f0-\u06f9\u0660-\u0669]"
# two numbers with a sign between them, a number with a decimal sign, or one beside a percent sign
_JOINED = re.compile(f"{_D}+(?:[^\\s\\w()]{_D}+|[x\u00d7]{_D}+)+|[%\u066a]{_D}+|{_D}+[%\u066a]")
_NUMBER = re.compile("[0-9\u06f0-\u06f9\u0660-\u0669]{2,}")
_YK = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک"})
PAIRS = ("()", "[]", "{}", "«»")


@dataclass
class Fix:
    text: str
    kind: str                   # right, repaired, not repairable, not Persian
    steps: list = field(default_factory=list)       # what was done, in words
    unsure: list = field(default_factory=list)      # (start, end) in text: words that are words both ways round


def _mark(ch: str) -> bool:
    return unicodedata.combining(ch) > 0


def turn(word: str) -> str:
    """A word backwards, each vowel mark still after its letter."""
    groups = []
    for ch in word:
        if _mark(ch) and groups:
            groups[-1] += ch
        else:
            groups.append(ch)
    return "".join(reversed(groups))


def fold(text: str, seen: bool = False, yk: bool = True) -> str:
    """The joined shapes as the letters they stand for (yk: their ي ى ك as ی ک). A shape of two letters (lam-alef) holds
    them in reading order; in a line that is in seen order they go in the other way round, to be turned with the line."""
    def one(m):
        s = unicodedata.normalize("NFKC", m.group(0))
        s = s.translate(_YK) if yk else s
        return turn(s) if seen and len(s) > 1 else s
    return _FORM.sub(one, text)


def _count(text: str, words):
    """(words known only as they are, known only backwards, known as they are, all), of words of two letters or more."""
    ws = [norm(w) for w in _WORD.findall(text)]
    ws = [w for w in ws if len(w) >= 2]
    f = [w in words for w in ws]
    b = [w[::-1] in words for w in ws]
    return sum(x and not y for x, y in zip(f, b)), sum(y and not x for x, y in zip(f, b)), sum(f), len(ws)


def _inverted(text: str) -> list[str]:
    """The kinds of bracket that pair up the wrong way round over the whole text, and not the right way (a pair may
    open on one line and close on the next, so no single line can tell)."""
    out = []
    for p in PAIRS:
        seq = [ch for ch in text if ch in p]
        def ok(opening):
            depth, good = 0, True
            for ch in seq:
                depth += 1 if ch == opening else -1
                good &= depth >= 0
            return good and depth == 0
        if seq and ok(p[1]) and not ok(p[0]):
            out.append(p)
    return out


def _brackets(line: str, pairs: list[str]) -> str:
    """In Chrome's copy a bracket has changed sides and looks: «ادو) امروزه توکیو( توسط» for «ادو (امروزه توکیو) توسط»."""
    for p in pairs:
        o, c = re.escape(p[0]), re.escape(p[1])
        line = re.sub(rf"(\S){c} (?=\S)", lambda m: m.group(1) + " \0", line)          # «ادو) امروزه» -> «ادو (امروزه»
        line = re.sub(rf"(\S) {c}(?=\S)", lambda m: m.group(1) + "\1 ", line)          # «TNA )با» -> «TNA) با»
        line = re.sub(rf"(\S){o}(?=[ ،.؛:]|$)", lambda m: m.group(1) + "\1", line)      # «توکیو( توسط» -> «توکیو) توسط»
        line = re.sub(rf"(\S){c}(?=\S)", lambda m: m.group(1) + "\0", line)            # «ترینیداد)متولد» -> «ترینیداد(متولد»
        line = line.replace("\0", p[0]).replace("\1", p[1])
    return line


def _words_round(line: str, words, at: int, unsure: list) -> str:
    out, k, done = [], 0, 0
    count = words.get if isinstance(words, dict) else None
    for m in _WORD.finditer(line):
        w = m.group(0)
        out.append(line[k:m.start()]); done += m.start() - k; k = m.end()
        n = norm(w)
        if len(n) >= 2 and n != n[::-1]:
            f, b = n in words, n[::-1] in words
            start = at + done
            if b and not f:
                w = turn(w)
            elif b and f:
                # a word both ways round («هب», seen a few times, and «به»): the one seen RATIO times more often;
                # without counts, or nearer than that, it stays and the reader is told
                cf, cb = (count(n, 0), count(n[::-1], 0)) if count else (1, 1)
                if cb >= RATIO * cf:
                    w = turn(w)
                elif cf < RATIO * cb:
                    unsure.append((start, start + len(w)))
        out.append(w); done += len(w)
    out.append(line[k:])
    return "".join(out)


def counts(model_dir) -> dict | None:
    """The word list with how often each word was seen (words.tsv.gz beside the model): a set of words does as well,
    but cannot choose between two words that are each other backwards."""
    import gzip
    from pathlib import Path
    f = Path(model_dir) / "words.tsv.gz"
    if not f.exists():
        return None
    out = {}
    with gzip.open(f, "rt", encoding="utf-8") as r:
        for line in r:
            w, _, n = line.rstrip("\n").partition("\t")
            if len(w) >= 2 and int(n or 0) >= 3:
                out[w] = int(n)
    return out


def _numbers(text: str) -> list:
    """Where the words with a digit in them stand, but a digit alone (which has no order to lose)."""
    # word by word: «\S*\d\S*» tried from every letter of a long run without spaces took 8-12 s on 20,000 characters
    return [m.span() for m in re.finditer(r"\S+", text)
            if any(ch.isdigit() for ch in m.group(0)) and sum(ch.isalnum() for ch in m.group(0)) >= 2]


def fix(text: str, words: set) -> Fix:
    steps = []
    letters, forms = len(_LETTER.findall(text)), len(_FORM.findall(text))
    if letters + forms < 2:
        return Fix(text, "not Persian")
    odd = len(_ODD.findall(text))
    if odd > 0.01 * len(text):
        return Fix(text, "not repairable", ["shapes without letters: the file is needed"])
    # typed Arabic yeh, kaf and digits: only in a text that has none of the Persian ones
    out = fold(text)
    persian = bool(_PERSIAN.search(fold(text, yk=False)))
    if forms and not persian:
        # Joined shapes without one Persian letter or digit among them: Persian whose few lines happen to have none, or
        # Arabic. The word list says which (either way round: the lines may be in seen order); Arabic is left alone,
        # its ي and ك with it
        fo, bo, f, n = _count(out, words)
        if n < 3 or f + bo < HIT * n:
            return Fix(text, "not Persian")
        persian = True
    table = {}
    for name, ar, fa, t in (("Arabic \u064a as \u06cc", "[\u064a\u0649]", _FA_YEH, {0x64a: "\u06cc", 0x649: "\u06cc"}),
                            ("Arabic \u0643 as \u06a9", "\u0643", _FA_KAF, {0x643: "\u06a9"}),
                            ("Arabic-Indic digits as Persian", "[\u0660-\u0669]", _FA_DIGIT, _AR_DIGITS)):
        if persian and re.search(ar, out) and not fa.search(text):
            table.update(t); steps.append(name)
    out = out.translate(table)
    if forms:
        steps.insert(0, "joined shapes folded to letters")
    fo, bo, f, n = _count(out, words)
    unsure = []
    if bo >= 1 and fo <= VISUAL * (fo + bo):
        # every line as it is seen: the lam-alefs folded the other way round, then the line turned
        out = "\n".join(pdftext.logical(l) for l in fold(text, seen=True).translate(table).split("\n"))
        steps.append("lines turned from seen order into reading order")
    elif bo >= 2 and bo >= MIXED * (fo + bo):
        lines, at, pairs = [], 0, _inverted(out)
        for l in out.split("\n"):
            l = _brackets(l, pairs)
            l = _COMMA.sub(lambda m: m.group(1) + m.group(2) + "\u060c", l)      # «سال ،۱۸۶۸ نام» -> «سال ۱۸۶۸، نام»
            l = _words_round(l, words, at, unsure)
            lines.append(l); at += len(l) + 1
        out = "\n".join(lines)
        steps.append("words turned round")
    fo, bo, f, n = _count(out, words)
    if n >= 5 and f < HIT * n and (steps or bo > fo or _FORM.search(text)):
        return Fix(text, "not repairable", [f"{100 * f / n:.0f} % of words known after " + (", ".join(steps) or "nothing") + ": the file is needed"])
    if steps and steps[-1].startswith("lines turned") and bo >= 2 and bo > LEFT * n:
        # pdf.js's own text of a page Chrome printed is in seen order with its spaces moved: turned, 80 % of one page's
        # words were known and 11.5 % of its characters wrong. What gives it away is words still backwards afterwards
        # (1.6 % there; in lines that were only in seen order none, or one word)
        return Fix(text, "not repairable", [f"{bo} words still backwards after the lines were turned: the file is needed"])
    lone = sum(1 for w in _WORD.findall(out) if len(norm(w)) == 1 and norm(w) != "\u0648")
    if lone >= 5 and lone > LONE * (n + lone):
        return Fix(text, "not repairable", [f"{lone} single letters among {n} words: the letters are in pieces, the file is needed"])
    # Numbers. What an extractor did to them cannot be seen in them, so none is changed; where the text shows that it
    # went through one, those it may have turned are marked:
    #  - »word« the wrong way round, or a line that begins with its full stop, in text whose letters are right, or more
    #    numbers that begin with a zero than end in one («۰۹۹۱» for «۱۹۹۰»): every line was turned round letter by
    #    letter, the numbers with it (pypdf does): every word with a digit in it, but a digit alone;
    #  - words were turned round here (Chrome's viewer): PDFium puts numbers joined by a sign, or standing by a percent
    #    sign, in the other order («۵۱x۷٫۶۲» for «۷٫۶۲x۵۱», «B1» for «1B»): those too.
    nums = [m.group(0) for m in _NUMBER.finditer(out)]
    zeros = sum(x[0] in _ZERO for x in nums) >= 2 and sum(x[0] in _ZERO for x in nums) > sum(x[-1] in _ZERO for x in nums)
    marks = []
    if _TURNED.search(out) and not _PROPER.search(out) or _LEAD.search(out) or zeros:
        marks = _numbers(out)
    elif steps and steps[-1] == "words turned round":
        marks = sorted({m.span() for m in _JOINED.finditer(out)} | set(_numbers(out)))
    if marks:
        unsure += marks
        steps.append("numbers may be backwards: marked, not changed")
    return Fix(out, "repaired" if out != text else "right", steps, sorted(unsure))


if __name__ == "__main__":
    from khatkhan import textlayer
    r = fix(sys.stdin.read(), counts(sys.argv[1]) or textlayer.word_list(sys.argv[1]))
    print(r.kind + (": " + ", ".join(r.steps) if r.steps else ""), file=sys.stderr)
    sys.stdout.write(r.text)

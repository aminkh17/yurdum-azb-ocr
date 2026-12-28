"""Is a PDF page's text layer real Persian, or must the page be read from its picture?

    check(text, words) -> Verdict(take, kind, why, ...)     text: what a PDF library extracts from one page
    page_texts(pdf) -> [str, ...]                           the text of each page, by PDFium (as Chrome reads it)
    python -m khatkhan.textlayer FILE.pdf [MODEL_DIR]           the verdict of each page

A typed Persian PDF often copies as nonsense, and in different ways: letters in the order they
are drawn, left to right, so every word comes out backwards; the joined letter shapes (presentation forms, U+FB50-
FEFF) in place of the letters; letters glued with the spaces lost; a font of its own encoding whose shapes stand on
Latin code points or none. Only a page whose text is plain Persian in reading order is taken as it is. Any other page
is read from its picture, like a scan: it is not repaired here.

The test is on the text alone, so it runs the same in the browser on pdf.js's text:
  - too few Persian letters: no Persian text layer (a scan, or not Persian): read the picture;
  - more than FORMS of the letters in presentation forms, or more than ODD of the characters private-use,
    replacement or control characters: broken;
  - the words (runs of Persian letters) looked up in the reader's word list (khatkhan/lexicon.py), as they are and
    backwards. Real text finds most as they are; text in drawing order finds more backwards; glued or substituted
    letters find few either way. Taken only when at least HIT of the words are known and more than backwards.
The word list is the one shipped beside the model for the per-word flag; without it only the first two tests run,
and a page passing them is taken, which lets reversed text through: say so where it is used.

Thresholds set on the tune half of bench.pagesets' PDFs (12 Wikipedia articles, 7 producers) and reported on the other
half.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass

MIN_LETTERS = 40     # fewer Persian letters on a page: no Persian text layer worth taking
FORMS = 0.02         # share of letters in presentation forms above which the layer is broken
ODD = 0.01           # share of private-use, replacement and control characters above which the layer is broken
HIT = 0.78           # share of words the word list must know, as they are. Tune half (2026-12-19): real layers
                     # 0.83-1.00 (0.83: an article on a village, full of place names), Chrome's broken ones (PDFium,
                     # letters partly in drawing order, spaces lost) 0.55-0.70; 0.70 let a Chrome page through with
                     # 31 % of its characters wrong. A real page refused costs little: it is read from its picture

_LETTER = re.compile(r"[ء-يٱ-ۓەۺ-ۿ]")
_FORM = re.compile(r"[ﭐ-﷿ﹰ-﻾]")
_ODD = re.compile(r"[-�\x00-\x08\x0b\x0c\x0e-\x1f]")
_WORD = re.compile(r"[ء-يٱ-ۓەۺ-ۿ‌]+")


@dataclass
class Verdict:
    take: bool          # the text can be used as it is
    kind: str           # good, none, forms, odd, reversed, unknown words
    why: str
    letters: int = 0
    hit: float = 0.0     # share of words known as they are
    hit_back: float = 0.0  # ... and written backwards


def check(text: str, words: set | None = None) -> Verdict:
    from khatkhan.lexicon import norm
    text = text or ""
    letters = len(_LETTER.findall(text))
    forms = len(_FORM.findall(text))
    if letters + forms < MIN_LETTERS:
        # a page with no text at all is a scan; a page with text but no Persian letters, on a Persian document, has its
        # letters on other code points (an old font's own encoding) or glyph numbers for text (no letter table)
        other = len(re.findall(r"\S", text))
        kind = "none" if other < MIN_LETTERS else "not Persian letters"
        return Verdict(False, kind, f"{letters + forms} Persian letters, {other} other characters", letters)
    if forms > FORMS * (letters + forms):
        return Verdict(False, "forms", f"{100 * forms / (letters + forms):.0f} % of letters in presentation forms", letters)
    odd = len(_ODD.findall(text))
    if odd > ODD * max(len(text), 1):
        return Verdict(False, "odd", f"{odd} private-use, replacement or control characters", letters)
    if words is None:
        return Verdict(True, "good", "no word list: letters only checked", letters)
    ws = [norm(w) for w in _WORD.findall(unicodedata.normalize("NFC", text))]
    ws = [w for w in ws if len(w) >= 2]
    if not ws:
        return Verdict(False, "none", "no Persian words", letters)
    hit = sum(w in words for w in ws) / len(ws)
    back = sum(w[::-1] in words for w in ws) / len(ws)
    if hit >= HIT and hit > back:
        return Verdict(True, "good", f"{100 * hit:.0f} % of words known", letters, hit, back)
    if back > hit:
        return Verdict(False, "reversed", f"{100 * back:.0f} % of words known backwards, {100 * hit:.0f} % as they are", letters, hit, back)
    return Verdict(False, "unknown words", f"{100 * hit:.0f} % of words known (glued or wrong letters)", letters, hit, back)


def page_texts(pdf) -> list[str]:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    try:
        return [doc[i].get_textpage().get_text_bounded() for i in range(len(doc))]
    finally:
        doc.close()


def word_list(model_dir) -> set | None:
    from pathlib import Path
    f = Path(model_dir) / "lexicon.txt.gz"
    if not f.exists():
        return None
    from khatkhan.lexicon import Lexicon
    return Lexicon(f).words


if __name__ == "__main__":
    ws = word_list(sys.argv[2]) if len(sys.argv) > 2 else None
    for i, t in enumerate(page_texts(sys.argv[1])):
        v = check(t, ws)
        print(i + 1, "take" if v.take else "read the picture", v.kind, v.why)

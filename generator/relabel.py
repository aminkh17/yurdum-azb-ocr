"""Mend or drop packed training lines whose label is not what the print shows.

Of 240 real lines drawn as training draws them and judged by eye (2026-12-24), 17 had a seriously wrong label: the typed
edition writes «به او» where the print joins «باو» (8 of them), or the typist slipped. Three rules, each from that look:

  be       «به X» in the label, «بX» in the readings of k4 and of k6: the label is mended (8 of 8 looked at right). Where
           only one of them joins it the line is dropped: mended, 3 of 16 would have been wrong.
  alike    k4 and k6 make the same letter change to the label, dots and strokes aside, and k6 is sure of it: the line
           is dropped.
           Of the 300 lines judged by eye (51 bad), "be" (with either reader) touched 9 bad ones and no good one; "alike" then caught 22 bad
           ones and lost 3 good ones. The threshold was picked on these same lines.
  small    old-print crops with 9 or more letters per 100 px: right labels, but nobody can read the picture.

The rule "alike" is not for the old-print lines: there the readers' disagreement marks hard print, not a wrong label.
The old sets stay; the new ones are written beside them, file by file (a restart skips what is done).

    python -m generator.relabel real SRC DST READINGS.jsonl [--cap N]     # READINGS: {"file", "n", "k6", "sc"} a line
    python -m generator.relabel agreed SRC DST [--drop PREFIX ...]        # PREFIX: line ids to leave out, e.g. a book
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import random
import re
from collections import Counter, defaultdict

from rapidfuzz.distance import Levenshtein

from generator.lines import Exclude
from generator.packed import files, records
from khatkhan import bidi, paths

MARKS = re.compile(r"[ً-ٰٕ]")
SKELETON = {ord(c): g[0] for g in ("بپتثنیئ", "جچحخ", "دذ", "رزژ", "سش", "صض", "طظ", "عغ", "فق", "کگ", "اآأإٱ", "وؤ")
            for c in g}
DIGITS = {ord(c): str(i % 10) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩")}
FOLD = str.maketrans("يكۀة", "یکهه")
SURE = 0.9
SMALL = 9.0          # letters per 100 px of the crop


def letters(s: str) -> str:
    """Letters and digits only: spaces, half-spaces, vowel marks, tatweel and signs are never a wrong label here."""
    return re.sub(r"[^\w]|_|ـ", "", MARKS.sub("", s.translate(FOLD)).translate(DIGITS))


def changes(a: str, b: str) -> set:
    return {(o.src_start, a[o.src_start:o.src_end], b[o.dest_start:o.dest_end])
            for o in Levenshtein.opcodes(a, b) if o.tag != "equal"}


def alike(vis: str, k4: str, k6: str, scores: list) -> bool:
    """Do both readers change the label's letters in one same way, k6 surely? All three in visual order; `scores` are
    k6's, one per character of its reading. Unsure changes are mostly hard print with a right label: those lines are
    the ones worth keeping."""
    a, b, c = (letters(s).translate(SKELETON) for s in (vis, k4, k6))
    at = [s for ch, s in zip(k6, scores) if letters(ch)]
    k4s = changes(a, b)
    for o in Levenshtein.opcodes(a, c):
        if o.tag != "equal" and (o.src_start, a[o.src_start:o.src_end], c[o.dest_start:o.dest_end]) in k4s:
            i, j = o.dest_start, o.dest_end
            near = at[i:j] or at[max(0, i - 1):i + 1]       # letters k6 leaves out: how sure it is of their neighbours
            if len(at) != len(c) or min(near, default=0) >= SURE:
                return True
    return False


def mend_be(label: str, reading: str) -> str:
    """«به او» as the print has it, «باو», where a reader's `reading` (in logical order) has it joined, dots aside: k4 reads
    «بابرانیها» for a printed «بایرانیها»."""
    word = lambda w: letters(w).translate(SKELETON)
    seen = {word(w) for w in re.split(r"[\s\u200c]+", reading)}

    def one(m):
        x = word(m.group(1).split("\u200c")[0])
        return "ب" + m.group(1) if x and "ب" + x in seen else m.group(0)
    return re.sub(r"(?<![^\s\u200c«(\[])به[ \u200c]+(\S+)", one, label)


def width(jpg: bytes) -> int:
    from PIL import Image
    return Image.open(io.BytesIO(jpg)).width


def write(dst: str, src: str, f, rows):
    out = paths.sub(dst, *f.relative_to(paths.sub(src)).parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".pkl.part")
    with open(part, "wb") as fd:
        for r in rows:
            pickle.dump(r, fd)
    part.rename(out)


def done(dst, src, f) -> bool:
    return paths.sub(dst, *f.relative_to(paths.sub(src)).parts).exists()


def real(src: str, dst: str, readings: str, cap: int):
    k6 = defaultdict(dict)
    with open(readings, encoding="utf-8") as fd:
        for j in map(json.loads, fd):
            k6[j["file"]][j["n"]] = (j["k6"], j["sc"])
    root, total, ex = paths.sub(src), Counter(), Exclude.load()
    fs = files(src)
    size = Counter()                      # lines per book: a cap keeps one long book from being a sixth of all draws
    book = lambda f: re.sub(r"~\d+$", "", f.stem)
    for f in fs:
        size[book(f)] += len(k6[str(f.relative_to(root))])
    for f in fs:
        if done(dst, src, f):
            continue
        name, c, rows = str(f.relative_to(root)), Counter(), []
        keep = min(1.0, cap / max(size[book(f)], 1)) if cap else 1.0
        rng = random.Random(name)
        for n, (r, label, _) in enumerate(records(f)):
            if n not in k6[name]:
                raise SystemExit(f"{name}: line {n} has no k6 reading")
            read, scores = k6[name][n]
            new, too = mend_be(label, r[4]), mend_be(label, bidi.to_logical(read))
            if new != too:
                c["«به» joined for one reader only"] += 1; continue
            if new != label:
                if ex.bad(new):          # one line in 7,550 became evaluation text by being mended
                    c["evaluation text"] += 1; continue
                c["mended"] += 1
                r = (r[0], bidi.to_visual(new), new, *r[3:])
            if alike(r[1], bidi.to_visual(r[4]), read, scores):
                c["dropped"] += 1
            elif rng.random() >= keep:
                c["over the cap"] += 1
            else:
                rows.append(r); c["kept"] += 1
        write(dst, src, f, rows)
        total += c
        print(name, dict(c), flush=True)
    print("all:", dict(total))


def agreed(src: str, dst: str, drop: list[str], small: list[str]):
    for f in files(src):
        if done(dst, src, f):
            continue
        c, rows = Counter(), []
        for r, _, i in records(f):
            if drop and str(i).startswith(tuple(drop)):
                c["left out by id"] += 1
            elif f.stem in small and 100 * len(letters(r[1])) / width(r[0]) >= SMALL:
                c["small type"] += 1
            else:
                rows.append(r); c["kept"] += 1
        write(dst, src, f, rows)
        print(f.stem, dict(c), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("real"); p.add_argument("src"); p.add_argument("dst"); p.add_argument("readings")
    p.add_argument("--cap", type=int, default=0, help="most lines of one book")
    p = sub.add_parser("agreed"); p.add_argument("src"); p.add_argument("dst"); p.add_argument("--drop", nargs="*", default=[])
    p.add_argument("--small", nargs="*", default=["midband"], help="files the small-type rule is for")
    a = ap.parse_args()
    real(a.src, a.dst, a.readings, a.cap) if a.what == "real" else agreed(a.src, a.dst, a.drop, a.small)

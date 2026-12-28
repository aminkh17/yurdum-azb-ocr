"""Persian word knowledge in the decoder: a read word that is not a word is replaced by the likeliest real word the
image also allows, and the replacement is flagged.

    python -m khatkhan.words build OUT_DIR      # OUT_DIR/words.tsv.gz: word and count, from KHATKHAN_DATA/text/wiki

Why: most of k3's wrong letters on real print are lost dots (ظ/ط, ض/ص, ز/ر, ت/ن, 2026-11-27); the reader often
gives the right letter a fair score and the wrong one a slightly better one. Which of the two makes a word is
knowledge of Persian, not of the image.

How, for each word of a line (CTC reads the crop left to right, so in visual order):
  - only words with no digits and no Latin letters, 2 or more letters, and not in the word list are touched;
  - a prefix beam search over the word's frames, keeping each frame's likely characters (score >= MIN_P), gives up to
    BEAM spellings with their image probability;
  - spellings that are real words are scored log P(image) + LAMBDA * log(count); the best is taken only if its image
    probability is at least MARGIN times the reader's own reading's.
The image decides between what it shows; the word list only breaks near-ties. A digit is never changed, and a
replaced word is reported so the reader can keep it flagged ("no silent corruption").
"""
from __future__ import annotations

import gzip
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from khatkhan.lexicon import _WORD, norm

# Chosen on the first 1,500 Reza2kn lines (2026-11-27), words right 73.5 % without: MARGIN 0.2 / 0.05 / 0.01 gave
# 76.3 / 77.6 / 78.0 % at LAMBDA 0.3 (LAMBDA 0.15-1.0 within 0.3 points); MIN_P 0.005 instead of 0.02 78.3 %;
# MARGIN 0.001 78.6 % but lets the word list overrule the image more, and 0 fell back to 77.8 %.
MIN_P = 0.005
BEAM = 24
LAMBDA = 0.6
MARGIN = 0.01
GAPS = True       # also weigh a space against a half-space or none, between and inside words
_RTL = re.compile("^[ء-يٮ-ۓەۺ-ۿ‌]+$")
_LEFT = re.compile("^([^ء-يٮ-ۓەۺ-ۿ‌0-9۰-۹٠-٩A-Za-z]*)([ء-يٮ-ۓەۺ-ۿ‌]+)$")      # a visual word, signs after it
_RIGHT = re.compile("^([ء-يٮ-ۓەۺ-ۿ‌]+)([^ء-يٮ-ۓەۺ-ۿ‌0-9۰-۹٠-٩A-Za-z]*)$")     # ... and signs before it
# A word split at a non-joining letter: old and display type set wide letter gaps after ا د ذ ر ز ژ و, and
# the reader writes a space there as sure as between words («استرالیا» read «استر الیا»). Such a pair is joined when the
# joined letters make a word and the pieces do not stand as two words: one of them is not a word, or the joined word is
# far likelier than the two pieces side by side (log of count(joined) * total / (count(first) * count(second)) over
# JOIN_PMI), or likelier enough (JOIN_PMI_NARROW) where the gap itself is narrow: at most JOIN_SHARE of the median of
# the line's other gaps (the gap only lowers the bar, never raises it: on the tune newspaper pages a split's gap measured
# 0.18 core heights at the median, p90 0.45, against 0.68 between words, but on fa_printed's lines, whose splits are
# real wide gaps, 0.88 against 0.50). Three or four pieces are joined too (join_more). Moving a space that stands at the
# wrong non-joining letter («خو درا» -> «خود را») was tried: no change on the generated headlines, and on PersianML
# as many moves wrong as right («مدد و» -> «مد دو»); left out. Set on fa_printed's files 0-6, PersianML's even
# pages, the newspaper tune pages and the first half of the generated headlines
# (2026-12-19). Every word joined is flagged.
NONJOIN = set("اآأإدذرزژوؤ")
JOIN_PMI, JOIN_PMI_NARROW = 10.0, 6.0
JOIN_SHARE = 0.6
# a short piece (3 letters or fewer) seen fewer times than this is no word here (the list keeps anything seen 3 times:
# «ود», «زدا»), unless the joined word is rarer still; three pieces are joined only into a word seen this often
# («را ا ز» became «رااز», seen 10 times)
JOIN_RARE = 100
JOIN = True
# The picture's say on a space against a half-space. The word list knows «کلمه‌ها» and «شده‌اند» as one
# word each, so the word model made the reader's own space a half-space wherever a half-space had a hundredth of the
# space's score: on old print, which sets these with a full word space, 63 of 107 such changes went against the typed
# truth (held-out tune books), and of 12 looked at 11 went against the print. And it made a half-space the reader had
# seen a space when the word with the half-space is not in the list («افسرده‌ای» -> «افسرده ای»). Now the picture
# decides both ways, with the gap the reader's frames give (reader.space_gaps):
#   KEEP_SPACE  a space whose gap is a word gap (at least SPACE_WIDE of the median of the line's other spaces, and
#               SPACE_MIN core heights; SPACE_ALONE where the line has no other space) is not made a half-space: the
#               word model's letters are taken, the space stays. It may still join the two words into one;
#   KEEP_HALF   where the word model's spelling of a word differs from the reader's in a space for each half-space
#               (and perhaps in letters), the half-spaces stay if their gaps are no word gaps and each stands after a
#               prefix or before a suffix (the lists of generator/halfspace.py) or the reader is sure of it
#               (HALF_SURE): without that limit it also kept the half-spaces the reader writes between two words set
#               close in a tight newspaper column («که‌شوهر», «گوشت‌مرغ»; 28 lines on PersianML's even pages, most of
#               them worse). A first version took the spellings without the half-space away from the word model's
#               choice instead, and got its second choice: a half-space beside a space, «بی‌ا جازه» for «بی اجازه».
# Neither rule touches a letter or a digit that the word model would not have set as it does without them.
# Chosen on the tune halves (6 held-out books, fa_printed's files 0-6, PersianML's even pages):
# SPACE_WIDE 0.5-0.9 within 10 word edits of each other on all three, 1.0 worse; HALF_SURE 0.98 is the lowest that
# changes nothing on PersianML. Measured 2026-12-23.
SPACE_WIDE, SPACE_MIN, SPACE_ALONE = 0.7, 0.4, 0.45
KEEP_SPACE = True
KEEP_HALF = True
HALF_SURE = 0.98
ZWNJ = "\u200c"
PREFIX = {"می", "نمی", "همی", "بی"}
SUFFIX = {"ها", "های", "هایی", "هائی", "ای", "ام", "ات", "اش", "اند", "ایم", "اید", "تر", "ترین", "تری"}


def build(out_dir: Path):
    import pyarrow.parquet as pq
    from khatkhan import paths
    c = Counter()
    for p in sorted(paths.sub("text", "wiki").glob("*.parquet")):
        for t in pq.read_table(p, columns=["text"]).column("text"):
            c.update(norm(w) for w in _WORD.findall(t.as_py()))
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "words.tsv.gz", "wt", encoding="utf-8") as f:
        for w, n in c.most_common():
            if n >= 3 and len(w) >= 2:
                f.write(f"{w}\t{n}\n")
    print(out_dir / "words.tsv.gz", sum(1 for w, n in c.items() if n >= 3 and len(w) >= 2), "words")


def spans_of(parts: list[str], which: list[int]) -> list[tuple[int, int]]:
    """(start, end) of the parts at the indices `which` once all parts are joined with spaces."""
    which, out, k = set(which), [], 0
    for i, p in enumerate(parts):
        if i in which:
            out.append((k, k + len(p)))
        k += len(p) + 1
    return out


class Words:
    def __init__(self, path: Path | str, table: list[str]):
        self.count: dict[str, int] = {}
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                w, n = line.rstrip("\n").split("\t")
                self.count[w] = int(n)
        self.table = table
        self.join = JOIN        # join words split at a non-joining letter (join_split)
        self.keep_space, self.keep_half, self.half_sure = KEEP_SPACE, KEEP_HALF, HALF_SURE
        self.zw = table.index(ZWNJ) if ZWNJ in table else 0
        self.wide, self.wide_min, self.wide_alone = SPACE_WIDE, SPACE_MIN, SPACE_ALONE
        # word counts as probabilities need a total; "و" is left out of the list (one letter) but is the commonest
        # Persian word, so it gets the largest count
        self.total = sum(self.count.values())
        self.count.setdefault("و", max(self.count.values()))
        # characters a replacement may use: letters and the half-space, never digits or signs; space only in gaps
        self.ok = np.array([bool(_RTL.match(c)) if len(c) == 1 else False for c in table])
        self.ok[0] = True     # blank
        self.ok_gap = self.ok.copy()
        self.ok_gap[table.index(" ")] = True

    def lm(self, s: str) -> float | None:
        """LAMBDA * log P(words) for a visual reading, each word by its share of the counts; None if a word is
        not known."""
        parts = [p for p in s.split(" ") if p]
        if not parts:
            return None
        total = 0.0
        for p in parts:
            n = self.count.get(norm(p[::-1]))
            if n is None or (len(p) < 2 and p != "و"):
                return None
            total += math.log(n / self.total)
        return LAMBDA * total

    def known(self, w: str, than: int = 0) -> bool:
        """A word on its own: two letters or more (or «و»), and if short, seen JOIN_RARE times or more than `than`."""
        n = self.count.get(w, 0)
        return (len(w) >= 2 or w == "و") and n > 0 and (len(w) > 3 or n >= min(JOIN_RARE, than + 1))

    def join_split(self, left: str, right: str, gap=None) -> bool:
        """Two neighbouring words of a visual reading, the right one read first: one word split at a non-joining
        letter? A sign outside the pair («, ., ،) stays where it is. gap: None, or a callable giving (this gap, median of
        the line's other gaps or None) in core heights."""
        ml, mr = _LEFT.match(left), _RIGHT.match(right)
        if not ml or not mr or mr.group(1)[0] not in NONJOIN:
            return False
        a, b = norm(mr.group(1)[::-1]), norm(ml.group(2)[::-1])
        j = self.count.get(a + b)
        if not j or (a == "و" and len(b) == 1):      # «و ج», «و ش»: lists and initials, as often as not
            return False
        if not self.known(a, j) or not self.known(b, j):
            return True
        pmi = math.log(j * self.total / (self.count[a] * self.count[b]))
        if pmi > JOIN_PMI:
            return True
        if pmi <= JOIN_PMI_NARROW or gap is None:
            return False
        g, med = gap()
        return g is not None and med is not None and g <= JOIN_SHARE * med

    def join_more(self, ws: list[str]) -> bool:
        """Three or four neighbouring visual words, one word in pieces at its non-joining letters («کا رو لینای»)? Only
        into a word seen JOIN_RARE times, and only when one piece is not a word on its own."""
        ml, mr = _LEFT.match(ws[0]), _RIGHT.match(ws[-1])
        if not ml or not mr or any(not _RTL.match(w) for w in ws[1:-1]):
            return False
        cores = [ml.group(2)] + ws[1:-1] + [mr.group(1)]
        if any(c[0] not in NONJOIN for c in cores[1:]):
            return False
        parts = [norm(c[::-1]) for c in reversed(cores)]
        j = self.count.get("".join(parts), 0)
        return j >= JOIN_RARE and not all(self.known(x, j) for x in parts)

    def spellings(self, p: np.ndarray, gaps: bool = False) -> list[tuple[str, float]]:
        """CTC prefix beam search over frames p (T x C): [(visual string, probability)], best first."""
        ok = self.ok_gap if gaps else self.ok
        beams = {(): (1.0, 0.0)}     # prefix -> (ends in blank, ends in a character)
        for t in range(p.shape[0]):
            row = p[t]
            cand = [int(c) for c in np.flatnonzero((row >= MIN_P) & ok)]
            if 0 not in cand:
                cand.append(0)
            nxt = defaultdict(lambda: [0.0, 0.0])
            for pre, (pb, pn) in beams.items():
                for c in cand:
                    q = float(row[c])
                    if c == 0:
                        nxt[pre][0] += (pb + pn) * q
                    elif pre and pre[-1] == c:
                        nxt[pre + (c,)][1] += pb * q
                        nxt[pre][1] += pn * q
                    else:
                        nxt[pre + (c,)][1] += (pb + pn) * q
            beams = dict(sorted(nxt.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:BEAM])
            s = sum(a + b for a, b in beams.values()) or 1.0      # keep the numbers in range on long words
            beams = {k: (a / s, b / s) for k, (a, b) in beams.items()}
        res = {}
        for k, (a, b) in beams.items():     # leading, trailing and doubled spaces are one reading
            s = " ".join("".join(self.table[i] for i in k).split(" ")).strip()
            s = " ".join(x for x in s.split(" ") if x)
            res[s] = res.get(s, 0.0) + a + b
        return sorted(res.items(), key=lambda kv: -kv[1])

    def fix(self, probs: np.ndarray, text: str, frames: list[int], gaps=None) -> tuple[str, list[tuple[int, int]]]:
        """text: the greedy visual reading; frames: the frame of each of its characters; gaps: None, or a callable
        giving each space's and half-space's blank width in core heights (khatkhan.reader.space_gaps), for joining a word
        split at a non-joining letter (join_split) and for keeping a space or a half-space the picture shows (KEEP_SPACE,
        KEEP_HALF). Returns the new visual text and the (start, end) spans in it of the words put
        in."""
        words = text.split(" ")
        starts, k = [], 0
        for w in words:
            starts.append(k); k += len(w) + 1
        T = probs.shape[0]

        def window(i, j):
            """Frames of words i..j: from just after the space before to just before the space after."""
            a, b = starts[i], starts[j] + len(words[j])
            return probs[(frames[a - 1] + 1 if a > 0 else 0):(frames[b] if b < len(frames) else T)]

        def best_of(sp, own_text):
            """The likeliest reading among sp whose every word is a known word, or None to keep own_text."""
            own = next((pr for s, pr in sp if s == own_text), None)
            if own is None:
                own = min(pr for _, pr in sp)
            own_lm = self.lm(own_text)
            best, score = None, (math.log(own) + own_lm) if own > 0 and own_lm is not None else -math.inf
            for s, pr in sp:
                if s == own_text or pr <= 0 or pr < MARGIN * own:
                    continue
                lm = self.lm(s)
                if lm is not None and math.log(pr) + lm > score:
                    best, score = s, math.log(pr) + lm
            return best

        widths = []

        def gap_at(k):
            """(the blank width at text[k], the median of the line's other widths), measured once a line."""
            if gaps is None:
                return None

            def get():
                if not widths:
                    widths.append(gaps())
                d = widths[0]
                others = sorted(v for j, v in d.items() if j != k and text[j] == " ")
                return d.get(k), others[len(others) // 2] if others else None
            return get

        def is_wide(k):
            """Is the gap at text[k] a word gap: as wide as the line's other spaces are? None when not measured."""
            if gaps is None:
                return None
            g, med = gap_at(k)()
            if g is None:
                return None
            return g >= max(self.wide_min, self.wide * med if med is not None else self.wide_alone)

        out, changed, src, i = [], [], [], 0      # changed: indices into out; src: the greedy word each entry begins at
        while i < len(words):
            w = words[i]
            src.append(i)
            # two words that are one: "می توانید", "خر ید" (a space the reader saw where a half-space or nothing is)
            if GAPS and i + 1 < len(words) and _RTL.match(w) and _RTL.match(words[i + 1]) \
                    and norm((w + words[i + 1])[::-1]) in self.count:
                pair = w + " " + words[i + 1]
                best = best_of(self.spellings(window(i, i + 1), gaps=True), pair)
                if best is not None and self.keep_space and " " not in best \
                        and best.count(ZWNJ) == pair.count(ZWNJ) + 1 and is_wide(starts[i + 1] - 1):
                    # the word model's spelling has a half-space for the reader's wide space: its letters are
                    # taken, the space stays
                    parts, a = best.split(ZWNJ), w.count(ZWNJ) + 1
                    best = ZWNJ.join(parts[:a]) + " " + ZWNJ.join(parts[a:])
                    if best == pair:
                        best = None
                if best is not None:
                    changed.append(len(out)); out.append(best)
                    i += 2; continue
            if len(w) < 2 or not _RTL.match(w) or norm(w[::-1]) in self.count:
                out.append(w); i += 1; continue
            best = best_of(self.spellings(window(i, i), gaps=GAPS), w)
            if best is not None and self.keep_half and ZWNJ in w and ZWNJ not in best \
                    and best.count(" ") == w.count(ZWNJ):
                # the word model's spelling has a space for each half-space of the reader's: its letters are taken,
                # the half-spaces stay
                pieces = [norm(x) for x in w[::-1].split(ZWNJ)]         # in reading order
                at = [starts[i] + k for k, c in enumerate(w) if c == ZWNJ][::-1]
                meant = all(a in PREFIX or b in SUFFIX or probs[frames[k], self.zw] >= self.half_sure
                            for a, b, k in zip(pieces, pieces[1:], at))
                if meant and all(is_wide(k) is False for k in at):
                    best = best.replace(" ", ZWNJ)
                    if best == w:
                        best = None
            if best is None:
                out.append(w)
            else:
                changed.append(len(out)); out.append(best)
            i += 1
        if self.join:
            # the spaces between entries are the reader's own, so their widths are known; spaces the word model put
            # inside an entry have none
            toks = []
            for n, (e, g) in enumerate(zip(out, src)):
                for k, t in enumerate(e.split(" ")):
                    toks.append((t, n in changed, gap_at(starts[g] - 1) if k == 0 and g > 0 else None))
            return self.rejoin(toks)
        return " ".join(out), spans_of(out, changed)

    def rejoin(self, toks: list[tuple]) -> tuple[str, list[tuple[int, int]]]:
        """After the word model: words split at a non-joining letter joined. It comes after, not before: the
        word model first mends a misread piece from the image («یاند و» -> «یابد و»), which a rule on the letters alone
        would have joined into a non-word («یاندو»; on fa_printed's tune lines, joining first lost 62 pairs this way).
        toks: (visual word, changed, gap before it or None), left to right."""
        out, changed, i = [], [], 0
        words = [t for t, _, _ in toks]
        while i < len(toks):
            w, was, _ = toks[i]
            if i + 1 < len(toks):
                k = next((k for k in (4, 3) if i + k <= len(toks) and self.join_more(words[i:i + k])), 0)
                if k:
                    changed.append(len(out)); out.append("".join(words[i:i + k]))
                    i += k; continue
                if self.join_split(w, words[i + 1], toks[i + 1][2]):
                    changed.append(len(out)); out.append(w + words[i + 1])
                    i += 2; continue
            if was:
                changed.append(len(out))
            out.append(w); i += 1
        return " ".join(out), spans_of(out, changed)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))

"""The ک/گ chooser: old print often sets گ without its second stroke, so it reads, and is labelled, as ک.
This step proposes the گ form beside the printed text; it never changes the text itself.

    kg = KafGaf(words_path)                  # words.tsv.gz beside the model (khatkhan/words.py)
    kg = KafGaf(words_path, ngrams)          # with Virastar's word counts in sequence (khatkhan/virastar.py) as a veto
    edition, spans = kg.propose(text)        # spans: (start, end) of each word changed; edition has the same length

Why it is a proposal and not a correction: a line's text is what was set (decided 2026-12-08: labels and readings stay
as printed, ک set for گ included), and pairs of real words (کرد/گرد, کم/گم, کل/گل) mean that a guess can turn one
word into another. So the edition is kept apart from the reading, and every word it changes is flagged as unsure.

How, for each Persian word holding ک (at most MAX_K of them):
  - every form with some of its ک turned to گ is a candidate if the word list has it at least MIN_COUNT times;
  - a candidate is proposed when the word list knows it RATIO times better than the printed form («جنک» 8 times in
    Persian Wikipedia, «جنگ» 39,976): the printed form is then a word rarely written that way, or none;
  - with Virastar's n-gram counts (khatkhan/virastar.py), when given, the neighbouring words can stop a proposal: by
    the log probability of the three trigrams that hold the word, the گ form must beat the printed one by more than
    VETO («را کاو عشق» is «که او», not «گاو»).
A ک form the word list knows nearly as well as the گ form or better (کرد, کم, کل, کاه) is left as it is. Letting the n-grams propose the other
word of such real pairs, when they spoke for it by more than 8 (log), gained one word and broke two on the pages tuned
on (2026-12-18), so it is not done.

Small enough to port: a dictionary lookup per form, and with the n-grams three trigram look-ups per form.
"""
from __future__ import annotations

import gzip
import itertools
import math
import re
from pathlib import Path

from khatkhan.lexicon import norm

KAF, GAF = "ک", "گ"
MAX_K = 3          # a word with more ک is left alone (2^3 forms at most)
MIN_COUNT = 20     # a proposed form must be this common in the word list
RATIO = 20.0       # by this factor the word list must know the گ form better than the printed one
# «که» joined to the next word in verse and older prose: «کاو» is «که او» («ببر غرورت را کاو عشق…», Forough), never «گاو»,
# the one truly wrong proposal on the held-out books (2026-12-18); its kin are kept as printed too
KEEP = frozenset({"کاو", "کاین", "کان", "کز", "کین", "کایشان", "کامد", "کافتاد"})
VETO = 3.0         # with n-grams: a proposal whose context gives it no more than this (log) is dropped
_TOKEN = re.compile("[\u0621-\u064a\u064b-\u065f\u0670\u066e-\u06d3\u06d5-\u06ff\u200c]+")   # letters, marks, half-space


def forms(w: str) -> list[str]:
    """Every spelling of w with one or more of its ک turned to گ."""
    at = [i for i, c in enumerate(w) if c in (KAF, "ك")]
    if not at or len(at) > MAX_K:
        return []
    out = []
    for n in range(1, len(at) + 1):
        for pick in itertools.combinations(at, n):
            s = list(w)
            for i in pick:
                s[i] = GAF
            out.append("".join(s))
    return out


class KafGaf:
    def __init__(self, words: Path | str | dict, ngrams=None):
        if isinstance(words, dict):
            self.count = words
        else:
            self.count = {}
            with gzip.open(words, "rt", encoding="utf-8") as f:
                for line in f:
                    w, n = line.rstrip("\n").split("\t")
                    self.count[w] = int(n)
        self.ng = ngrams

    def _uni(self, w: str) -> float:
        return math.log(self.count.get(w, 0) + 1)

    def _ctx(self, toks: list[str], i: int, w: str) -> float:
        from khatkhan.virastar import BOS, UNK
        ids = [BOS, BOS] + [self.ng.idx.get(t, UNK) for t in toks] + [BOS, BOS]
        j = i + 2
        ids[j] = self.ng.idx.get(w, UNK)
        # the trigrams that hold the word: before it, around it, after it (an end of line counts as a sentence end)
        return sum(self.ng.logp(ids[k - 2], ids[k - 1], ids[k]) for k in (j, j + 1, j + 2) if k < len(ids))

    def propose(self, text: str) -> tuple[str, list[tuple[int, int]]]:
        """The text with the proposed گ forms put in, and the (start, end) spans of the words changed."""
        ms = list(_TOKEN.finditer(text))
        toks = [norm(m.group()) for m in ms]
        out, spans = list(text), []
        for i, (m, w) in enumerate(zip(ms, toks)):
            if w in KEEP:
                continue
            cands = [f for f in forms(w) if self.count.get(f, 0) >= MIN_COUNT]
            if not cands:
                continue
            best = max(cands, key=self._uni)
            if self._uni(best) - self._uni(w) < math.log(RATIO):
                continue
            if self.ng is not None and self._ctx(toks, i, best) - self._ctx(toks, i, w) <= VETO:
                continue
            # put گ where the chosen form has it; the printed word may carry a half-space or vowel marks that norm()
            # dropped, so walk both together and touch only its ک letters
            a, k = m.start(), 0
            for p in range(m.start(), m.end()):
                c = text[p]
                if c in (KAF, "ك"):
                    if best[k] == GAF:
                        out[p] = GAF
                if norm(c):
                    k += 1
            spans.append((a, m.end()))
        return "".join(out), spans

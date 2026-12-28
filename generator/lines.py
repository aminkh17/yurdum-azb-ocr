"""The stream of training text: endless, seeded (language, logical text, extras) lines, Persian and Dari only.

    python -m generator.lines vocab              # sizes of the word lists per language
    python -m generator.lines exclude            # build the evaluation filter (KHATKHAN_DATA/exclude/built.pkl)

Two kinds of line, as documents hold them:
  wiki   a piece of a Persian Wikipedia sentence (CC BY-SA 4.0), cut at word boundaries as a column wraps it;
  doc    a form or letter line: a value alone, label: value, a label with a fill-in leader, two fields on one line,
         a heading, or a sentence piece with a value inside (generator/fields.py).
Dari lines (prs) take Afghan place names, Dari labels and zodiac month names, afghani and tazkira numbers. Names
are Wikidata labels (CC0) split into given and family names and recombined at random, so no line names a real
person.

**Persian and Dari labels never hold Arabic ي ك ى.** The joint Arabic/Persian/Dari reader wrote them inside Persian
words (22 % of its wrong words on synthetic Persian letters, 42 % on Dari ones); every line is folded and then
checked (text.assert_persian). Pashto, which writes ي as a letter of its own, is left out: folded to ی it would be a
wrong Pashto label.

**Evaluation text is kept out** (Exclude). Every text file in KHATKHAN_DATA/exclude/ and the truth of every public set
bench/sets.py scores is read; a line sharing a run of four words with any of it is dropped, and a line equal to or
containing a `.whole.txt` string too. Reading evaluation text only to throw lines away is not training on it.
"""
from __future__ import annotations

import csv
import json
import multiprocessing
import pickle
import random
import re
import sys

from generator import fields as F
from generator.text import (ZWNJ, FA_DIG, AR_DIG, ARABIC_ONLY, assert_persian, clean, digits, eastern_separators,
                            latinish, pieces, zwnj_variant)
from khatkhan import paths

FA_LETTERS = re.compile(r"^[آ-ی‌]+$")
MIX = (("fa", 2 / 3), ("prs", 1 / 3))        # j4's 40 : 20 Persian to Dari, with its 40 % Arabic taken out
MAX_LEN = 90
# The share of points between Persian digits drawn (and labelled) as a full stop, the rest as the momayyez ٫. Until
# k5c every one was a ٫, and k5c lost the point of 37-49 % of numbers printed ۳۸.۵۴ against 10-15 % of ۳۸٫۵۴;
# PersianML and Reza2kn print 54 such lines with a full stop and none with ٫ (2026-12-23).
P_FULL_STOP = 0.7


# --------------------------------------------------------------------------------------------------------------
# Evaluation text, kept out

class Exclude:
    """Word 4-grams of every evaluation text, and whole strings of the `.whole.txt` files (short synthetic ladder
    units such as a lone label, which a 4-gram cannot catch).

    A rented training machine has none of the sources: `python -m generator.lines exclude` pickles the built filter (normalised text
    only) to KHATKHAN_DATA/exclude/built.pkl, and a machine given only that file filters exactly the same.

    Whoever trains on lines of their own may have no evaluation set at all: load() then filters with what is there and says
    what is not. sources() alone, which the built filter and the check of packed lines come from, stops on a missing set."""

    told = False

    def __init__(self, sources: list[tuple[str, list[str], bool]]):
        self.units, self.short, self.grams = set(), set(), set()
        self.counts = {}
        for name, strings, whole in sources:
            self.counts[name] = len(strings)
            for s in strings:
                s = self.norm(s)
                if whole:
                    (self.units if len(s) >= 10 else self.short).add(s)
                w = s.split()
                self.grams.update(tuple(w[i:i + 4]) for i in range(len(w) - 3))

    @staticmethod
    def norm(s: str) -> str:
        s = re.sub(r"[ً-ْ]", "", clean(s).replace(ZWNJ, " "))
        return re.sub(r"\s+", " ", digits(s, "en").translate(str.maketrans(FA_DIG + AR_DIG, "0123456789" * 2))).strip()

    def bad(self, line: str) -> bool:
        s = self.norm(line)
        if s in self.short or any(u in s for u in self.units if len(u) <= len(s)):
            return True
        w = s.split()
        return any(tuple(w[i:i + 4]) in self.grams for i in range(len(w) - 3))

    @classmethod
    def sources(cls, missing: list | None = None) -> list[tuple[str, list[str], bool]]:
        """Every evaluation text. A public set that is not there stops it, or goes into `missing` when a list is given."""
        from bench import sets
        out = []
        for p in sorted(paths.sub("exclude").glob("*.txt")):
            out.append((p.name, [l for l in p.read_text(encoding="utf-8").split("\n") if l.strip()], p.name.endswith(".whole.txt")))
        for name in sets.PUBLIC_TEXT:
            if not sets.there(name):
                if missing is None:
                    raise SystemExit(f"no {paths.sub('bench', name)}: the evaluation filter needs the text of every public set (docs/data.md)")
                missing.append(name); continue
            out.append((name, list(sets.truth_text(name)), False))
        return out

    @classmethod
    def load(cls, strict: bool = False) -> "Exclude":
        built = paths.sub("exclude", "built.pkl")
        if built.exists():
            ex = cls.__new__(cls)
            with open(built, "rb") as f:
                ex.__dict__.update(pickle.load(f))
            return ex
        missing = []
        ex = cls(cls.sources(None if strict else missing))       # strict: a missing public set stops it
        # said once: not at every load, and not again by each of the worker processes
        if missing and multiprocessing.parent_process() is None and not cls.told:
            cls.told = True
            have = [n for n, k in ex.counts.items() if k]
            print(f"evaluation filter: no text of {' and '.join(missing)} in {paths.sub('bench')}; "
                  + ("filtering with " + ", ".join(have) if have else "NOTHING IS FILTERED")
                  + ". Do not judge the result on a set that was not filtered: its text may have been trained on.", file=sys.stderr, flush=True)
        return ex

    def save(self):
        with open(paths.sub("exclude", "built.pkl"), "wb") as f:
            pickle.dump(vars(self), f)


# --------------------------------------------------------------------------------------------------------------
# Names, places and attested words

def _attested() -> set[str]:
    p = paths.sub("text", "attested.json")
    if not p.exists():
        raise SystemExit(f"no {p}: run python -m generator.fetch --attest")
    return set(json.loads(p.read_text(encoding="utf-8"))["fa"]["found"])


def _col(name: str) -> list[str]:
    p = paths.sub("text", "wikidata", f"{name}.csv")
    if not p.exists():
        raise SystemExit(f"no {p}: run python -m generator.fetch --lists")
    return [r["l"] for r in csv.DictReader(open(p, encoding="utf-8"))]


def _ok(w: str) -> bool:
    return FA_LETTERS.fullmatch(w) is not None and not (ARABIC_ONLY & set(w))


def _split_names(rows):
    given, family = set(), set()
    for r in rows:
        w = clean(r).split()
        if 2 <= len(w) <= 4 and all(_ok(x) for x in w):
            given.add(w[0]); family.add(" ".join(w[1:]))
    return sorted(given), sorted(family)


def _places(rows):
    out = set()
    for r in rows:
        w = clean(re.sub(r"\s*\(.*?\)\s*", " ", r)).split()     # "X (روستا)" disambiguators
        if 1 <= len(w) <= 3 and all(_ok(x) for x in w):
            out.add(" ".join(w))
    return sorted(out)


class Vocab:
    """The words of one language (fa or prs): names, places, attested field words."""

    def __init__(self, lang: str):
        att = _attested()
        keep = lambda ws: [w for w in (clean(x) for x in ws) if w in att]  # noqa: E731
        # Wikidata has 1,318 Afghan people with a Persian label against 21,444 Iranian (2026-11-23): Dari lines take
        # both, so a Dari name list is not a few hundred words long.
        rows = _col("people_fa_iran") + (_col("people_fa_afghanistan") if lang == "prs" else [])
        self.given, self.family = _split_names(rows)
        self.places = _places(_col("places_fa_afghanistan" if lang == "prs" else "places_fa_iran"))
        if lang == "prs":
            self.labels = keep(F.DARI_LABELS + F.LABELS[:40]); self.heads = keep(F.OFFICIAL_PRS)
            self.months = keep(F.DARI_MONTHS); self.curr = keep(["افغانی", "دالر", "یورو", "کلدار"])
        else:
            self.labels = keep(F.LABELS); self.heads = keep(F.OFFICIAL_FA)
            self.months = keep(F.MONTHS); self.curr = keep(F.CURR)
        self.gmonths = keep(F.GMONTHS); self.weekdays = keep(F.WEEKDAYS); self.units = keep(F.UNITS_FA)
        self.comb_labels = keep(F.COMB_LABELS)
        for k in ("given", "family", "places", "labels", "months", "weekdays", "curr", "comb_labels"):
            assert getattr(self, k), f"{lang}: empty {k}"

    def sizes(self):
        return {k: len(v) for k, v in vars(self).items() if isinstance(v, list)}


# --------------------------------------------------------------------------------------------------------------
# Lines

class Lines:
    def __init__(self, seed: int, charset, wiki: list[str], exclude: Exclude | None = None,
                 points: bool = False):
        self.rng = random.Random(seed)
        self.ok = set(charset) | {" "}
        self.wiki = wiki
        self.voc = {k: Vocab(k) for k, _ in MIX}
        self.latin = sorted({w for s in wiki[:20000] for w in re.findall(r"\b[A-Za-z][A-Za-z\-]{2,14}\b", s)})
        self.ex = exclude if exclude is not None else Exclude.load()
        self.dropped = 0
        # training from k6 on. Off, the stream is what it was: test pages drawn from it stay the same pages
        self.points = points

    def __iter__(self):
        return self

    def email(self):
        rng = self.rng
        return f"{rng.choice(self.latin).lower()}{rng.choice(['', '.', '_'])}{rng.choice(['', str(rng.randint(1, 99))])}" \
               f"@{rng.choice(F.DOMAINS)}"

    def url(self):
        rng = self.rng
        return rng.choice(["www.", "https://", ""]) + rng.choice(self.latin).lower() + "." + \
            rng.choice(["ir", "af", "de", "gov.ir", "gov.af", "com", "org"]) + rng.choice(["", "/fa"])

    def value(self, lang: str) -> str:
        rng, v = self.rng, self.voc[lang]
        gens = [lambda: F.national_code(rng), lambda: F.iban(rng),
                lambda: F.hijri_date(rng, v.months, v.weekdays, lang == "prs"),
                lambda: F.letter_no(rng), lambda: F.postal(rng), lambda: F.mobile(rng, lang), lambda: F.money(rng, v.curr),
                lambda: f"{rng.choice(v.given)} {rng.choice(v.family)}", lambda: rng.choice(v.places),
                lambda: f"{rng.choice(v.places)}، {rng.choice(['خیابان', 'کوچه', 'بلوار'] if lang == 'fa' else ['سرک', 'گذر', 'ناحیه'])} "
                        f"{rng.choice(v.given)}، {'پلاک' if lang == 'fa' else 'خانه'} {F.num(rng, 1, 400)}",
                lambda: F.time_(rng), lambda: F.percent(rng), lambda: str(F.num(rng, 0, 9999999)), lambda: F.doubled(rng),
                lambda: rng.choice(self.latin), self.email, self.url]
        if self.points:
            gens += [lambda: F.decimal(rng)] * 2
            # k7: short numbers alone, ranges, and numbers with signs (fields.small, span, signed): 3 of 22 values
            gens += [lambda: F.small(rng), lambda: F.span(rng), lambda: F.signed(rng)]
        if lang == "prs":
            gens += [lambda: F.tazkira(rng)] * 2
        return rng.choice(gens)()

    def doc_line(self, lang: str):
        rng, v = self.rng, self.voc[lang]
        dk = F.digit_kind(rng)
        val = self.value(lang)
        if not latinish(val) or rng.random() < 0.2:       # Latin values (IBAN, e-mail) mostly keep Latin digits
            val = digits(val, dk)
        lab = rng.choice(v.labels + v.heads[:len(v.labels) // 3])
        f = rng.random()
        extras = {}
        if f < 0.25:
            t = val
        elif f < 0.50:
            t = lab + rng.choice([":", ": ", " :", ""]) + " " + val
        elif f < 0.62:                       # a form line still to fill in: the label, then dots or a rule
            t = lab + rng.choice([":", " :", ""]); extras["leader"] = F.leader(rng)
        elif f < 0.72:                       # two fields on one line, as a form's columns are often read
            t = lab + ": " + val + "   " + rng.choice(v.labels) + ": " + digits(self.value(lang), dk)
        elif f < 0.80:
            t = rng.choice(v.heads or v.labels)
        else:                                # a sentence piece with a value inside
            w = rng.choice(self.wiki).split()
            a = rng.randint(0, max(0, len(w) - 3)); seg = w[a:a + rng.randint(2, 8)]; k = rng.randint(0, len(seg))
            t = " ".join(seg[:k] + [val] + seg[k:])
        return t, extras

    def wiki_line(self):
        rng = self.rng
        t = rng.choice(list(pieces(rng.choice(self.wiki), rng)))
        if rng.random() < 0.08:
            # a numbered item, as on forms and questionnaires: PersianML's list numbers («۳– آیا ...», «۴- پرسش»)
            # were among the numbers k2 read wrong without a flag (2026-11-27)
            mark = rng.choice(["– ", "- ", ") ", ". ", "-", ")", " - "])
            t = (f"({F.num(rng, 1, 30)}) " if rng.random() < 0.15 else f"{F.num(rng, 1, 30)}{mark}") + t
        if self.points:
            # k7: the two vowel marks modern print still sets, on words that take them: the tashdid of «اوّل», «مدّت» (half of
            # the lines that hold such a word) and the kasra of an ezafe («کتابِ خوب», 2 % of the pieces). Wikipedia writes
            # neither (tashdid on 13 of 20,000 lines), and k6 dropped the tashdid on 54 of 150 clean lines and the kasra on
            # 49, nearly all shown as sure (2026-12-24)
            w = t.split(" ")
            hit = [i for i, x in enumerate(w) if x in F.TASHDID]
            if hit and rng.random() < 0.5:
                i = rng.choice(hit); w[i] = F.TASHDID[w[i]]
            if rng.random() < 0.02:
                ok = [i for i, x in enumerate(w[:-1]) if FA_LETTERS.fullmatch(x) and len(x) >= 3 and x[-1] in "بپتثجچحخدذرزژسشصضطظعغفقکگلمن"
                      and FA_LETTERS.fullmatch(w[i + 1])]
                if ok:
                    i = rng.choice(ok); w[i] += "ِ"
            # ... and the ezafe after a silent «ه» in the other spelling, «خانه‌ی بزرگ» for «خانهٔ بزرگ», with the endings that
            # hang on a half-space («کتاب‌شان»). Wikipedia writes «هٔ»: of 20,000 lines 2 held «ه‌ی», and k6 lost its «ی» on 6 of
            # 12 such lines of printed novels (2026-12-24)
            w = [x[:-2] + "ه" + ZWNJ + "ی" if x.endswith("هٔ") and rng.random() < 0.5 else x for x in w]
            if rng.random() < 0.04:
                ok = [i for i, x in enumerate(w[:-1]) if FA_LETTERS.fullmatch(x) and len(x) >= 4 and FA_LETTERS.fullmatch(w[i + 1])]
                he = [i for i in ok if w[i].endswith("ه")]
                if he:
                    w[rng.choice(he)] += ZWNJ + "ی"
                elif ok:
                    w[rng.choice(ok)] += ZWNJ + rng.choice(["شان", "مان", "تان", "اش", "ام", "شون", "مون", "تون", "رو", "ای"])
            t = " ".join(w)
        if self.points and rng.random() < 0.05 and not t.endswith((".", "؟", "!", ":", "،")):
            # k7: three dots, typed or as one sign, at the end of a piece or inside it. 14 of 20,000 lines held any; k6 read
            # «...» as two dots or one on 100 of 150 clean lines and «…» on 146 of 150, most shown as sure (2026-12-24)
            dots = rng.choice(["...", "...", "…", " ...", " …"])
            w = t.split(" ")
            k = rng.randint(1, len(w)) if rng.random() < 0.4 else len(w)
            t = " ".join(w[:k]) + dots + (" " + " ".join(w[k:]) if k < len(w) else "")
        if self.points and rng.random() < 0.06:
            # k7: square brackets and curly quotes round a word or two, and a footnote mark after a word. Of 20,000 lines
            # none held «[», two «“», one «*»; k6 read «[سخت]» wrong on 99 of 150 clean lines («(نزدیکی]», «[درا»), 95 of
            # them shown as sure, and «“سطح”» on 150 of 150 (2026-12-24)
            w = t.split(" ")
            i = rng.randrange(len(w)); j = min(len(w), i + rng.choice([1, 1, 1, 2, 3]))
            f = rng.random()
            if f < 0.35:
                w[i], w[j - 1] = "[" + w[i], w[j - 1] + "]"
            elif f < 0.70:
                w[i], w[j - 1] = "“" + w[i], w[j - 1] + "”"
            elif f < 0.85:
                w[i], w[j - 1] = "«" + w[i], w[j - 1] + "»"
            else:
                w[i] += rng.choice(["*", "*", f"({F.num(rng, 1, 30)})", f"[{F.num(rng, 1, 99)}]"])
            t = " ".join(w)
        if re.search(r"[0-9]", t):
            t = digits(t, F.digit_kind(rng))
        return t, {}

    def __next__(self):
        rng = self.rng
        while True:
            lang = rng.choices([k for k, _ in MIX], [w for _, w in MIX])[0]
            t, extras = self.wiki_line() if rng.random() < 0.45 else self.doc_line(lang)
            t = eastern_separators(clean(zwnj_variant(rng, t)))
            # «ۀ» is drawn exactly as «هٔ»: one label for one shape (k6 read all 150 clean «ۀ» as «هٔ», the stream had 242 lines
            # of the one and 14 of the other)
            t = t.replace("ۀ", "هٔ")
            if self.points and "٫" in t and rng.random() < P_FULL_STOP:
                t = t.replace("٫", ".")
            assert_persian(t)
            if not t or len(t) > MAX_LEN or any(c not in self.ok for c in t):
                continue
            if self.ex.bad(t):
                self.dropped += 1
                continue
            return lang, t, extras


if __name__ == "__main__":
    if sys.argv[1] == "vocab":
        for k, _ in MIX:
            print(k, Vocab(k).sizes())
    elif sys.argv[1] == "exclude":
        ex = Exclude(Exclude.sources())
        ex.save()
        print("evaluation filter:", ", ".join(f"{k} {v}" for k, v in ex.counts.items()),
              f"| {len(ex.grams)} four-word runs, {len(ex.units) + len(ex.short)} whole strings")

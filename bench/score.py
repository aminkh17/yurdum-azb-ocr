"""The scorer: what "99 % of characters" and "97-98 % of words" mean, measured, and every number that went wrong.

    python -m bench.score read MODEL_DIR NAME SET [SET ...] [--nastaliq on|off] [--edge on|off] [--curved on|off] [--nreader DIR]   # one JSONL row per item, resumable
    python -m bench.score table NAME,NAME SET [SET ...] [--md FILE]

Readings land in KHATKHAN_DATA/out/score/<NAME>/<SET>.jsonl, one row per item as it is read; a restart skips the items
already there, and scoring only reads those files. Sets: bench/sets.py.

  word accuracy  1 - (substituted + deleted + inserted words) / true words, the reading aligned to the truth IN ORDER
                 (word-level edit distance). Read lines are put in the truth's unit order (truth_order); the plain
                 geometric order is scored beside it ("page order"), and so is order-free recall, so the gaps show
                 what order costs.
  CER            character edit distance of the normalised words, one space between words, in the same order.
  raw            the texts exactly as written, split on white space only, nothing folded.
  exact lines    share of truth units (lines) read with no word wrong.
  numbers        every truth word holding a digit: right, wrong and SILENT (line confidence >= 0.90; with the digit
                 gate, its weakest digit >= 0.90 too), wrong but FLAGGED, or lost (nothing read there). A number
                 invented where the truth has none, on a sure line, is silent too. Khatkhan's rule is no silent wrong
                 number: the digit-gate column is the one that rule is checked on.
  kinds          each wrong truth word by kind: digits (merged doubles, ring or dot zero, order, other), word gaps,
                 hamza, dot letters, teh marbuta, Arabic against Persian kaf and yeh, kaf against gaf, other.
  interval       95 % bootstrap over items (pages, or lines for line sets), 2,000 draws, seed 0.

Normalisation: NFKC, tatweel and harakat removed, ZWNJ removed (a missing half-space only counts where it changes
the split into words), quotes, dashes and Persian punctuation folded, digits of any script compared by value.
`strict` keeps kaf/yeh, hamza and teh marbuta apart; `folded` merges them, for public sets whose truth spells
loosely (PersianML's truth omits or varies hamza). Public sets are scored folded; both are printed.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from bench import sets as SETS
from khatkhan import paths
from khatkhan.lexicon import number_unsure

CONF = 0.90                       # a line under this is flagged, not shown as sure
DIGIT_CONF = 0.993                # a digit (or separator inside a number) under this is flagged. At 0.90, 10.0 % of the
                                  # digit runs k2 + PP-OCRv6 showed as sure on printed PersianML pages were wrong; at
                                  # 0.98, 6.9 %; on Reza2kn lines 3.8 -> 1.5 % (2026-11-27).
                                  # 0.993 for k7, which is surer of itself than k6 was (2026-12-24): tables
                                  # of older readers were made at 0.98
SILENT = None                     # a list to collect the silent wrong numbers into (analysis scripts)
NUM_RULE = __import__("os").environ.get("KHATKHAN_NUM_RULE", "1") == "1"   # numbers glued to letters or in two digit styles are flagged (khatkhan.lexicon)
LEX = None                        # the reader's word list (khatkhan/lexicon.py), set per reader by table()

# ----------------------------------------------------------------------------------------------------------------
# Normalisation

DIG = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")} | {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
BASE = {0x200C: None, 0x200D: None, 0x200E: None, 0x200F: None, 0x202A: None, 0x202B: None, 0x202C: None,
        0x00AD: None, 0x0640: None, 0xFEFF: None,
        ord("„"): '"', ord("“"): '"', ord("”"): '"', ord("«"): '"', ord("»"): '"', ord("‘"): "'", ord("’"): "'",
        ord("–"): "-", ord("—"): "-", ord("−"): "-", ord("‑"): "-", ord("_"): "-",
        ord("٫"): ".", ord("٬"): ",", ord("،"): ",", ord("؛"): ";", ord("؟"): "?", ord("٪"): "%"}
LOOSE = {ord("ي"): "ی", ord("ى"): "ی", ord("ك"): "ک", ord("ة"): "ه", ord("أ"): "ا", ord("إ"): "ا", ord("آ"): "ا",
         ord("ٱ"): "ا", ord("ؤ"): "و", ord("ئ"): "ی", ord("ء"): None, ord("ۀ"): "ه"}
HARAKAT = re.compile(r"[ً-ٰٟۖ-ۭ]")
PUNCT = ".,;:!?()[]{}\"'-·*•|<>=+"


def clean(s, loose):
    s = unicodedata.normalize("NFKC", s or "").translate(BASE)
    s = HARAKAT.sub("", s)
    return s.translate(LOOSE) if loose else s


def tokens(s, loose):
    """Words of a text, digits kept in their own script (the kinds need it); compare with key()."""
    out = []
    # a comma or semicolon between letters ends a word even without a space ("ولعائلتي،مما" is two words); between
    # digits it is part of the number
    for w in re.sub(r"(?<!\d)[,;](?!\d)", " ", clean(s, loose)).split():
        w = w.strip(PUNCT)
        if w:
            out.append(w)
    return out


def key(w):
    return w.translate(DIG)



# ----------------------------------------------------------------------------------------------------------------
# Alignment

def align(ref, hyp):
    """Word-level Levenshtein with a backtrace: ops ('=', i, j), ('s', i, j), ('d', i, None), ('i', None, j)."""
    a, b = [key(x) for x in ref], [key(x) for x in hyp]
    p = 0
    while p < len(a) and p < len(b) and a[p] == b[p]:
        p += 1
    q = 0
    while q < len(a) - p and q < len(b) - p and a[-1 - q] == b[-1 - q]:
        q += 1
    A, B = a[p:len(a) - q], b[p:len(b) - q]
    import numpy as np
    n, m = len(A), len(B)
    # the DP a row at a time in numpy (MDPBench photo pages hold up to ~2,000 words a side; pure Python took minutes):
    # substitutions and deletions from the row above, then insertions as a running minimum along the row
    vocab = {w: k for k, w in enumerate(set(A) | set(B))}
    ai = np.array([vocab[w] for w in A], np.int64); bj = np.array([vocab[w] for w in B], np.int64)
    D = np.zeros((n + 1, m + 1), np.int32); D[0] = np.arange(m + 1)
    ar = np.arange(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        row = np.empty(m + 1, np.int32); row[0] = i
        row[1:] = np.minimum(D[i - 1, 1:] + 1, D[i - 1, :-1] + (bj != ai[i - 1]))
        D[i] = np.minimum.accumulate(row - ar) + ar
    ops, i, j = [], n, m
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (A[i - 1] != B[j - 1]):
            ops.append(("=" if A[i - 1] == B[j - 1] else "s", p + i - 1, p + j - 1)); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            ops.append(("d", p + i - 1, None)); i -= 1
        else:
            ops.append(("i", None, p + j - 1)); j -= 1
    ops.reverse()
    return [("=", k, k) for k in range(p)] + ops + [("=", len(a) - q + k, len(b) - q + k) for k in range(q)]


def lev(a, b):
    """Edit distance of two sequences (characters or words), the same row-at-a-time numpy DP as align()."""
    import numpy as np
    p = 0
    while p < len(a) and p < len(b) and a[p] == b[p]:
        p += 1
    a, b = a[p:], b[p:]
    q = 0
    while q < len(a) and q < len(b) and a[-1 - q] == b[-1 - q]:
        q += 1
    a, b = a[:len(a) - q], b[:len(b) - q]
    if not a or not b:
        return max(len(a), len(b))
    vocab = {w: k for k, w in enumerate(set(a) | set(b))}
    ai = np.array([vocab[w] for w in a], np.int64); bj = np.array([vocab[w] for w in b], np.int64)
    ar = np.arange(len(b) + 1, dtype=np.int32); prev = ar.copy()
    for i in range(1, len(a) + 1):
        row = np.empty(len(b) + 1, np.int32); row[0] = i
        row[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (bj != ai[i - 1]))
        prev = np.minimum.accumulate(row - ar) + ar
    return int(prev[-1])



# ----------------------------------------------------------------------------------------------------------------
# Kinds of error

HAMZA = set("اأإآٱءؤئ")
DOT_GROUPS = ["بتثنیيپى", "جحخچ", "دذ", "رزژ", "سش", "صض", "طظ", "عغ", "فق"]
TEETH = set("بتثنیيپى")
KAFYEH = [set("يیى"), set("كک")]


def same_group(x, y):
    return any(x in g and y in g for g in DOT_GROUPS)


def kind(t, r):
    """Kind of one substituted word (strict forms, digits in their own script)."""
    kt, kr = key(t), key(r)
    if re.search(r"\d", kt + kr):
        for i in range(len(kt) - 1):
            if kt[i] == kt[i + 1] and kt[:i] + kt[i + 1:] == kr:
                return "digits: merged double"
        if sorted(kt) == sorted(kr):
            return "digits: order"
        ops = [o for o in difflib.SequenceMatcher(None, kt, kr, autojunk=False).get_opcodes() if o[0] != "equal"]
        if any("0" in kt[i1:i2] and (kr[j1:j2] in ("", ".", "5") or set(kr[j1:j2]) <= {".", "5"}) for _, i1, i2, j1, j2 in ops):
            return "digits: ring or dot zero"
        if kt == kr:
            return "digits: script only"
        return "digits: other"
    ops = [o for o in difflib.SequenceMatcher(None, t, r, autojunk=False).get_opcodes() if o[0] != "equal"]
    changed = set()
    for _, i1, i2, j1, j2 in ops:
        changed |= set(t[i1:i2]) | set(r[j1:j2])
    if changed and changed <= HAMZA | {"و", "ی", "ي"} and changed & HAMZA:
        return "hamza"
    if changed and all(
            (tag == "replace" and i2 - i1 == j2 - j1 and all(same_group(x, y) for x, y in zip(t[i1:i2], r[j1:j2])))
            or (tag in ("insert", "delete") and set(t[i1:i2] + r[j1:j2]) <= TEETH)
            for tag, i1, i2, j1, j2 in ops):
        if all(any(x in g and y in g for g in KAFYEH) for tag, i1, i2, j1, j2 in ops for x, y in zip(t[i1:i2], r[j1:j2])) \
                and all(tag == "replace" for tag, *_ in ops):
            return "kaf/yeh (Arabic vs Persian)"
        return "dot letters"
    if changed and changed <= set("ةهت"):
        return "teh marbuta"
    if changed and all(any(x in g and y in g for g in KAFYEH) for tag, i1, i2, j1, j2 in ops if tag == "replace"
                       for x, y in zip(t[i1:i2], r[j1:j2])) and all(tag == "replace" for tag, *_ in ops):
        return "kaf/yeh (Arabic vs Persian)"
    if changed and changed <= set("کگ"):
        return "kaf/gaf"
    return "other letters"


# ----------------------------------------------------------------------------------------------------------------
# Scoring one item

def reading_order(lines):
    """The reader's own reading order (khatkhan.reader.reading_order) on scored rows, from their boxes."""
    from khatkhan.reader import reading_order as order
    return order(lines, box=lambda l: l["box"], text=lambda l: l["text"])


def truth_order(lines, units, loose, placements=None):
    """Read lines put in the truth's unit order, reading order kept inside a unit. Truth without boxes cannot say
    which unit a line belongs to by position, so each read line goes to the unit sharing most of its words (ties:
    the unit after the previous line's). Without this, two table cells side by side that wrap onto several lines are
    read row by row across both cells, and a page scored 7 points below recall with every word read right: that is
    layout, not reading. The plain geometric order is still scored, as "page order"."""
    ordered = reading_order(lines)
    ut = [Counter(key(w) for w in tokens(u, loose)) for u in units]
    placed, prev = [], 0
    for k, l in enumerate(ordered):
        lt = Counter(key(w) for w in tokens(l["text"], loose))
        best, bu = 0, prev
        for ui, u in enumerate(ut):
            sc = sum((lt & u).values()) - 1e-3 * abs(ui - prev)
            if sc > best:
                best, bu = sc, ui
        placed.append((bu, k, l)); prev = bu
        if placements is not None and best > 0:
            placements.append((k, bu))
    return [l for _, _, l in sorted(placed, key=lambda p: (p[0], p[1]))]


def swapped(ref, hyp, i, j, reach=4):
    t, r = key(ref[i]), key(hyp[j])
    return r in {key(x) for x in ref[max(0, i - reach):i + reach + 1]} and t in {key(x) for x in hyp[max(0, j - reach):j + reach + 1]}


def _sure(meta_j, word=None):
    """(sure by the line score, sure by the line and digit scores); a number the reader marks unsure by its shape
    (khatkhan.lexicon.number_unsure: glued to letters, mixed digit styles) is sure by neither."""
    c, d = meta_j
    line = c is None or c >= CONF
    if word is not None and NUM_RULE and number_unsure(word):
        return False, False
    return line, line and (d is None or d >= DIGIT_CONF)


def score_seq(units, lines, loose, acc, line_stats=None):
    """Align one page or line: units = truth texts in order, lines = read lines in order. line_stats, if given,
    gets (confidence, words, wrong words) per read line: a read word is wrong if it replaces a truth word with
    another or is inserted; truth words never read cannot be charged to a line."""
    ref, owner = [], []
    for ui, u in enumerate(units):
        for w in tokens(u, loose):
            ref.append(w); owner.append(ui)
    hyp, meta, src = [], [], []
    for li, l in enumerate(lines):
        for w in tokens(l["text"], loose):
            hyp.append(w); meta.append((l.get("conf"), l.get("dmin"))); src.append(li)
    ops = align(ref, hyp)
    wrong_hyp = set()
    inv_nums, lost_nums, sub_nums, missed = [], Counter(), [], Counter()
    rs, hs = " ".join(key(x) for x in ref), " ".join(key(x) for x in hyp)
    acc["cE"] += lev(rs, hs); acc["cN"] += len(rs)
    rr, rh = " ".join(units).split(), " ".join(l["text"] for l in lines).split()
    acc["rwE"] += lev(rr, rh); acc["rwN"] += len(rr)
    acc["rcE"] += lev(" ".join(rr), " ".join(rh)); acc["rcN"] += len(" ".join(rr))
    bad_units, last_unit = set(), -1
    for k, (op, i, j) in enumerate(ops):
        if op == "i":
            # an inserted word spoils the unit it sits in (the one of the truth word before it, else after)
            bad_units.add(last_unit if last_unit >= 0 else (owner[0] if owner else -1))
            acc["I"] += 1; wrong_hyp.add(j)
            if re.search(r"\d", key(hyp[j])):
                inv_nums.append((key(hyp[j]),) + _sure(meta[j], hyp[j]) + ((None, hyp[j], lines[src[j]]["text"], meta[j]),))
            continue
        last_unit = owner[i]
        t = ref[i]
        isnum = bool(re.search(r"\d", key(t)))
        acc["N"] += 1; acc["num"] += isnum
        if op == "=":
            acc["num_right"] += isnum
            acc["num_right_flagged"] += isnum and not _sure(meta[j], hyp[j])[1]
            continue
        bad_units.add(owner[i])
        if op == "d":
            acc["D"] += 1
            if isnum:
                lost_nums[key(t)] += 1; missed[key(t)] += 1
            prv = ops[k - 1] if k else None
            if prv and prv[0] == "s" and key(hyp[prv[2]]) == key(ref[prv[1]]) + key(t):
                acc["kind:word gap: two read as one"] += 1
            else:
                acc["kind:word missing"] += 1
            continue
        acc["S"] += 1
        r = hyp[j]
        wrong_hyp.add(j)
        if swapped(ref, hyp, i, j):
            # the right word in another place of the same line: a Latin address or a date inside a Persian line
            # comes back with its runs in the other order. Order, not a misread: kept out of the silent numbers.
            acc["kind:word order (mixed direction)"] += 1; acc["num_order"] += isnum
            wrong_hyp.discard(j)
            continue
        if i + 1 < len(ref) and key(r) == key(t) + key(ref[i + 1]):
            acc["kind:word gap: two read as one"] += 1
        elif k + 1 < len(ops) and ops[k + 1][0] == "i" and key(t) == key(r) + key(hyp[ops[k + 1][2]]):
            acc["kind:word gap: one read as two"] += 1
        else:
            acc["kind:" + kind(t, r)] += 1
        if isnum and not re.search(r"\d", key(r)):
            # a truth number paired with a read word that has no digit: the number was not read, nothing wrong was
            # shown. 61 of k2+PP-OCRv6's 125 "silent wrong" numbers on printed PersianML pages were this (2026-11-27).
            lost_nums[key(t)] += 1; missed[key(t)] += 1
        elif isnum and key(r).strip("%٪") == key(t).strip("%٪"):
            acc["num_order"] += 1        # the same value with its percent sign on the other side of a right-to-left run
        elif isnum:
            missed[key(t)] += 1
            sub_nums.append((key(r),) + _sure(meta[j], r) + ((t, r, lines[src[j]]["text"], meta[j]),))
    # A number read right but placed elsewhere on the page (table cells, side columns) leaves the in-order alignment
    # as one truth number lost and one read number inserted. Matched by value on the same page it is right, out of
    # order. Before this, k1's "invented, silent" numbers on PersianML were 175, and 58 of the 63 sure ones in
    # number-only lines were real numbers on the page, mostly table cells (looked at by eye, 2026-11-26).
    # The same holds for a number read in place of another: in a table read in another order, the aligner pairs a
    # right cell with the wrong truth cell. PP-OCRv6's detector found more table cells on PersianML and its silent
    # wrong numbers rose 150 -> 214, but 120 of the 214 were values that are on the page (62 of k1's 150); numbers
    # whose value is nowhere on the page were 88 and 94 (2026-11-27). Matched by value they count as out of order.
    for k_, line, digit, info in sub_nums:
        if missed[k_] > 0:
            missed[k_] -= 1; lost_nums[k_] = max(0, lost_nums[k_] - 1); acc["num_order"] += 1; acc["num_moved"] += 1
        else:
            acc["num_wrong_silent_line"] += line; acc["num_wrong_silent_digit"] += digit; acc["num_wrong_flagged"] += not digit
            if digit and SILENT is not None:
                SILENT.append(info)
    for k_, line, digit, info in inv_nums:
        if missed[k_] > 0:
            missed[k_] -= 1; lost_nums[k_] = max(0, lost_nums[k_] - 1); acc["num_order"] += 1; acc["num_moved"] += 1
        else:
            acc["num_invented_silent_line"] += line; acc["num_invented_silent_digit"] += digit
            if digit and SILENT is not None:
                SILENT.append(info)       # truth None: invented
    acc["num_lost"] += sum(lost_nums.values())
    # per-word flags: a read word is flagged if its line is unsure or it is a Persian word not in the word list
    from khatkhan.lexicon import norm as lnorm
    for j, w in enumerate(hyp):
        c = meta[j][0]
        wf = (c is not None and c < CONF) or (NUM_RULE and number_unsure(w)) or (LEX is not None and len(w) >= 2 and re.fullmatch(r"[\u0600-\u06ff]+", w)
                                               and not re.search(r"[\u0660-\u0669\u06f0-\u06f9]", w) and lnorm(w) not in LEX) \
             or lnorm(w) in lines[src[j]].get("fixed", ())     # put in by the word model (khatkhan/words.py): flagged
        acc["wN"] += 1; acc["wFlag"] += bool(wf); acc["wErr"] += j in wrong_hyp; acc["wErrFlag"] += bool(wf) and j in wrong_hyp
    if line_stats is not None:
        per = Counter(src[j] for j in range(len(hyp))); bad = Counter(src[j] for j in wrong_hyp)
        for li, l in enumerate(lines):
            if per[li]:
                line_stats.append((l.get("conf") if l.get("conf") is not None else 1.0, per[li], bad[li]))
    acc["units"] += len(units)
    acc["units_exact"] += sum(1 for ui in range(len(units)) if ui not in bad_units and ui in owner)
    acc["units_empty"] += sum(1 for ui in range(len(units)) if ui not in owner)
    g, p = Counter(key(x) for x in ref), Counter(key(x) for x in hyp)
    acc["hit"] += sum((g & p).values())


def order_pairs(placements):
    """Concordant and discordant pairs between the reader's line order and the truth's unit order (Kendall's tau
    over lines placed in a unit; lines in the same unit are ties and not counted)."""
    c = d = 0
    for a in range(len(placements)):
        for b in range(a + 1, len(placements)):
            x = placements[a][1] - placements[b][1]
            if x:
                if (placements[a][0] - placements[b][0]) * x > 0:
                    c += 1
                else:
                    d += 1
    return c, d


def score_item(truth, row, loose, line_stats=None):
    acc = Counter()
    lines = [l for l in row["lines"] if l.get("text", "").strip()]
    if row.get("line"):
        score_seq(truth["units"], lines, loose, acc, line_stats)
    else:
        pl = []
        score_seq(truth["units"], truth_order(lines, truth["units"], loose, pl), loose, acc, line_stats)
        acc["tauC"], acc["tauD"] = order_pairs(pl)
        global SILENT
        geo, keep, SILENT = Counter(), SILENT, None
        score_seq(truth["units"], reading_order(lines), loose, geo)
        SILENT = keep
        acc["geoE"] = geo["S"] + geo["D"] + geo["I"]; acc["geoN"] = geo["N"]
    acc["items"] = 1
    return acc


# ----------------------------------------------------------------------------------------------------------------
# Reading

def out_dir(name):
    return paths.sub("out", "score", name)


def read(model_dir, name, sets, det_min_long=0, det_rules=False, det=None, words=None, nastaliq=None,
         edge=None, curved=None, nreader=None):
    """Pages go in at most 2,560 px on the long side; lines are cut to their ink first (khatkhan.reader.ink_crop)."""
    import cv2
    from khatkhan.lexicon import norm as lnorm
    from khatkhan.reader import Reader
    kw = {} if nastaliq is None else dict(nastaliq=nastaliq)
    if edge is not None:
        kw["edge"] = edge
    if curved is not None:
        kw["curved"] = curved
    if nreader:                 # the Nastaliq reader on the lines the finder marks
        kw["nastaliq_model"] = nreader
    r = Reader(model_dir, det=det, det_min_long=det_min_long, det_rules=det_rules, words=words, **kw)
    for s in sets:
        f = out_dir(name) / f"{s}.jsonl"; f.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["id"] for l in open(f, encoding="utf-8")} if f.exists() else set()
        n = 0
        with open(f, "a", encoding="utf-8") as w:
            for it in SETS.items(s):
                if it["id"] in done:
                    continue
                img = SETS.load(it["src"])
                if img is None:
                    print("unreadable", it["id"], flush=True); continue
                if it["line"]:
                    ls = [r.read_line(img)]; k = 1.0
                else:
                    k = min(1.0, 2560 / max(img.shape[:2]))
                    if k < 1:
                        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    ls = r.read_page(img)
                lines = [dict(box=[v / k for v in l.box], text=l.text, conf=l.conf, dmin=l.weakest_digit) for l in ls]
                for d, l in zip(lines, ls):     # words the word model put in: the scorer counts them as flagged
                    if l.nastaliq:
                        d["nastaliq"] = True
                    if l.fixed:
                        d["fixed"] = sorted({lnorm(l.text[a:b]) for a, b in l.fixed})
                w.write(json.dumps(dict(id=it["id"], line=it["line"], lines=lines), ensure_ascii=False) + "\n"); w.flush()
                n += 1
                if n % 200 == 0:
                    print(name, s, n, flush=True)
        print(name, s, "read", n, "new", flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Tables

def boot(per, draws=2000):
    """95 % interval of pooled word accuracy, resampling items with replacement."""
    import numpy as np
    if not per:
        return float("nan"), float("nan")
    n = np.array([a["N"] for a in per], float); e = np.array([a["S"] + a["D"] + a["I"] for a in per], float)
    idx = np.random.default_rng(0).integers(0, len(per), size=(draws, len(per)))
    accs = 1 - e[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def boot_cer(per, draws=2000):
    import numpy as np
    e = np.array([a["cE"] for a in per], float); n = np.array([a["cN"] for a in per], float)
    idx = np.random.default_rng(0).integers(0, len(per), size=(draws, len(per)))
    v = 100 * e[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


KINDS = ["digits: merged double", "digits: ring or dot zero", "digits: order", "digits: other", "word order (mixed direction)",
         "word gap: two read as one", "word gap: one read as two", "hamza", "dot letters", "teh marbuta",
         "kaf/yeh (Arabic vs Persian)", "kaf/gaf", "other letters", "word missing"]


def flag_row(s, nm, ls, A):
    W = sum(n for _, n, _ in ls) or 1
    fl = [(c, n, e) for c, n, e in ls if c < CONF]; ok = [(c, n, e) for c, n, e in ls if c >= CONF]
    rate = lambda g: 100 * sum(e for _, _, e in g) / max(sum(n for _, n, _ in g), 1)  # noqa: E731

    def aurc(order):
        cn = ce = tot = 0.0
        for _, n, e in order:
            cn += n; ce += e; tot += n * ce / cn
        return 100 * tot / W
    real = aurc(sorted(ls, key=lambda t: -t[0]))
    best = aurc(sorted(ls, key=lambda t: t[2] / t[1]))
    tau = (A["tauC"] - A["tauD"]) / (A["tauC"] + A["tauD"]) if A["tauC"] + A["tauD"] else None
    wn = max(A["wN"], 1)
    words = (f"{100 * A['wFlag'] / wn:.1f} | {100 * A['wErrFlag'] / max(A['wErr'], 1):.1f} | "
             f"{100 * (A['wErr'] - A['wErrFlag']) / max(A['wN'] - A['wFlag'], 1):.1f}") if LEX is not None else "- | - | -"
    return (f"| {s} | {nm} | {W} | {100 * sum(n for _, n, _ in fl) / W:.1f} | {rate(ok):.1f} | {rate(fl):.1f} | "
            f"{real:.1f} ({best:.1f}) | {words} | {'-' if tau is None else f'{tau:.3f}'} |")


def digit_runs(truth, row):
    """Order-free digit check for one item: (digit runs shown sure, of them found by value in the truth, flagged).
    Separators, glued words and the side of a percent sign do not matter; a wrong, lost or extra digit and two cells
    run together do. This is the number a user can trust: it does not depend on the order lines are read in, which on
    tables made in-order counts charge right numbers as wrong (2026-11-27)."""
    pool = Counter(m.group() for u in truth["units"] for m in re.finditer(r"\d+", key(u)))
    sure = ok = fl = 0
    for ln in row["lines"]:
        for w in tokens(ln.get("text", ""), True):
            for m in re.finditer(r"\d+", key(w)):
                if not _sure((ln.get("conf"), ln.get("dmin")), w)[1]:
                    fl += 1; continue
                sure += 1
                if pool[m.group()] > 0:
                    pool[m.group()] -= 1; ok += 1
    return sure, ok, fl


def table(names, sets):
    global LEX
    head = ("| set | reader | items | words | **word accuracy %** [95 % CI] | CER % [95 % CI] | raw word acc. % / raw CER % "
            "| strict % | order-free recall % | page order % | exact lines % | numbers right | right, out of order "
            "| wrong, silent (line / digit gate) | wrong, flagged | lost | invented, silent (line / digit gate) |")
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    kinds_rows, flag_rows, digit_rows = [], [], []
    for s in sets:
        truths = {it["id"]: it["truth"] for it in SETS.items(s)}
        same = None    # score every reader on the items all of them read
        for nm in names:
            f = out_dir(nm) / f"{SETS.PARENT.get(s, s)}.jsonl"
            ids = {json.loads(l)["id"] for l in open(f, encoding="utf-8")} if f.exists() else set()
            same = ids if same is None else same & ids
        same &= set(truths)
        for nm in names:
            lx = paths.sub("models", nm, "lexicon.txt.gz")
            if lx.exists():
                from khatkhan.lexicon import Lexicon
                LEX = Lexicon(lx).words
            else:
                LEX = None
            f = out_dir(nm) / f"{SETS.PARENT.get(s, s)}.jsonl"
            rows = [x for x in (json.loads(l) for l in open(f, encoding="utf-8")) if x["id"] in same]
            ls = []
            per = [score_item(truths[x["id"]], x, True, ls) for x in rows]
            strict = sum((score_item(truths[x["id"]], x, False) for x in rows), Counter())
            A = sum(per, Counter())
            acc = 1 - (A["S"] + A["D"] + A["I"]) / max(A["N"], 1)
            sacc = 1 - (strict["S"] + strict["D"] + strict["I"]) / max(strict["N"], 1)
            lo, hi = boot(per); clo, chi = boot_cer(per)
            geo = f"{100 * (1 - A['geoE'] / max(A['geoN'], 1)):.1f}" if A["geoN"] else "-"
            out.append(f"| {s} | {nm} | {A['items']} | {A['N']} | **{100 * acc:.1f}** [{100 * lo:.1f}–{100 * hi:.1f}] | "
                       f"{100 * A['cE'] / max(A['cN'], 1):.2f} [{clo:.2f}–{chi:.2f}] | "
                       f"{100 * (1 - A['rwE'] / max(A['rwN'], 1)):.1f} / {100 * A['rcE'] / max(A['rcN'], 1):.1f} | {100 * sacc:.1f} | "
                       f"{100 * A['hit'] / max(A['N'], 1):.1f} | {geo} | {100 * A['units_exact'] / max(A['units'] - A['units_empty'], 1):.1f} | "
                       f"{A['num_right']} / {A['num']} | {A['num_order']} | {A['num_wrong_silent_line']} / {A['num_wrong_silent_digit']} | "
                       f"{A['num_wrong_flagged']} | {A['num_lost']} | {A['num_invented_silent_line']} / {A['num_invented_silent_digit']} |")
            flag_rows.append(flag_row(s, nm, ls, A))
            dr = [digit_runs(truths[x["id"]], x) for x in rows]
            ds, dk, df = (sum(v[i] for v in dr) for i in range(3))
            digit_rows.append(f"| {s} | {nm} | {ds} | {dk} | {ds - dk} ({100 * (ds - dk) / max(ds, 1):.1f} %) | {df} |")
            wrong = sum(A[f"kind:{k}"] for k in KINDS) or 1
            kinds_rows.append(f"| {s} | {nm} | " + " | ".join(f"{100 * A[f'kind:{k}'] / wrong:.0f}" for k in KINDS) + f" | {wrong} |")
    out += ["", "Flags and order. A read line is flagged when its confidence is under %.2f. Error = read words that are wrong"
            " (another word, or not in the truth), per read word. AURC: the error left among accepted lines, averaged"
            " over every share of lines accepted from the surest down (lower is better); 'best' is the same if lines"
            " were accepted in the order of their real error, so the gap is what a better flag could gain. Kendall's tau:"
            " the page's line order against the truth's (1 = same order). Word flags: a read word is flagged if its line is, or"
            " if it is a Persian word missing from the reader's word list (khatkhan/lexicon.py; '-' when the reader has none)." % CONF, "",
            "| set | reader | read words | on flagged lines % | error, unflagged % | error, flagged % | AURC % (best) "
            "| words flagged, line or word % | wrong words caught % | error, unflagged words % | page order, Kendall's tau |",
            "|---|---|---|---|---|---|---|---|---|---|---|"] + flag_rows
    out += ["", "Digits by value, in any order: every run of digits a reader shows as sure (line confidence >= %.2f, every"
            " digit and separator inside a number >= %.2f, and not glued to letters or other cells), looked for among the"
            " digit runs of the same item's truth. Note: some truths leave out list numbers (1-, 2-) the page shows." % (CONF, DIGIT_CONF), "",
            "| set | reader | digit runs shown sure | found in the truth | not in the truth (silent wrong) | flagged |",
            "|---|---|---|---|---|---|"] + digit_rows
    out += ["", "Wrong truth words by kind, % of the reader's wrong words (folded normalisation):", "",
            "| set | reader | " + " | ".join(KINDS) + " | wrong words |", "|" + "---|" * (len(KINDS) + 3)] + kinds_rows
    return "\n".join(out)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], [a for a in sys.argv[2:]]
    md = rest[rest.index("--md") + 1] if "--md" in rest else None
    dml = int(rest[rest.index("--det-min-long") + 1]) if "--det-min-long" in rest else 0
    rules = "--det-rules" in rest
    det = rest[rest.index("--det") + 1] if "--det" in rest else None
    wd = rest[rest.index("--words") + 1] if "--words" in rest else None
    nq = {"on": True, "off": False}[rest[rest.index("--nastaliq") + 1]] if "--nastaliq" in rest else None
    eg = {"on": True, "off": False}[rest[rest.index("--edge") + 1]] if "--edge" in rest else None
    cv = {"on": True, "off": False}[rest[rest.index("--curved") + 1]] if "--curved" in rest else None
    nr = rest[rest.index("--nreader") + 1] if "--nreader" in rest else None
    rest = [a for a in rest if a not in ("--md", md, "--det-min-long", str(dml), "--det-rules", "--det", det,
                                         "--words", wd, "--nastaliq", "--edge", "--curved", "on", "off", "--nreader", nr)]
    if cmd == "read":
        read(rest[0], rest[1], rest[2:], dml, rules, det, wd, nq, eg, cv, nr)
    elif cmd == "table":
        t = table(rest[0].split(","), rest[1:])
        print(t)
        if md:
            Path(md).write_text(t + "\n", encoding="utf-8")

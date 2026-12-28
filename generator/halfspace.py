"""Half-spaces, spaces and joins in the real-book training labels, decided from the line image.

The real-book labels (generator/realbooks.py, KHATKHAN_DATA/real/) are the typist's text: Wikisource and Ganjoor typists
put a half-space (ZWNJ) where today's spelling wants one («می‌شود», «خانه‌ها»), 31 % of Wikisource lines and 19 % of
Ganjoor's hold one, but the printed line may show a full space, a half-space or the letters joined, and the matcher
ignores the difference (it folds ZWNJ to a space). Here each joint of a label between two Persian letters is looked up
in the image and written the way it is printed.

    python -m generator.halfspace measure [--workers W] [--threads T] [--only A,B]   # every line's joints; KHATKHAN_DATA/real-halfspace/measure/
    python -m generator.halfspace sheet N OUT [--seed S] [--half tune|report]   # N joints to check by eye: OUT/sheet-*.png + OUT/joints.jsonl
    python -m generator.halfspace check OUT [--grid]                     # the rule against OUT/checked.jsonl (filled in by hand)
    python -m generator.halfspace write                                  # corrected labels: KHATKHAN_DATA/real-halfspace/<src>/<tag>.pkl
    python -m generator.halfspace stats                                  # how often label and image disagree, how many labels change

How a joint is measured. k5c reads the line crop (the very 48 px crop training sees) and the label's letters, without
its spaces and half-spaces, are force-aligned to k5c's frames (CTC Viterbi, 8 px a frame). At each joint between two
neighbouring Persian letters with a space or half-space between them, from the ink between the two letters' frames:
  - gap:  the widest run of blank columns, in core heights (the height of the rows holding most ink), as
          khatkhan.reader.space_gaps measures a word gap; once on whole columns, once on the rows down to just under the
          baseline (without the tails of final ی and ن that run under the next word);
  - join: one ink stroke along the baseline runs from one letter to the other (and no blank column between them).
A joint after a letter that joins the next one (ب ت س ... ه ی) can be printed joined, as a half-space (the letter in
its final form, the next one starting a new piece, a narrow gap or none) or as a space (a wide gap). After ا د ذ ر ز
ژ و the letters never join, and a half-space and nothing look the same: only the width tells a space.

The rule (decide; tuned on hand-checked joints of half the books, reported on the other half, 2026-12-19). The
bar is max(MIN_WIDE, WIDE x the line's median word gap, measured the same way).
  typed half-space after a joining letter: joined -> nothing; whole-column gap >= bar -> space; else stays.
  typed half-space after a non-joining letter: whole-column gap >= bar -> space; else stays.
  typed space at a prefix or suffix (PREFIX, SUFFIX): joined -> nothing; gap without tails < bar -> half-space.
  any other space, and any joint inside a typed word: never changed.
Lines whose alignment is poor (k5c's best path under ALIGN_MIN mean probability) keep their label.

Every line's measurement is written as it is done (one JSON row per line, per book share, as realbooks writes), and a
restart skips books already measured. The old labels are never touched: the corrected set is a new folder with the
same records, (jpg, visual label, label, cer, reading, book, page), so train.py reads it with --real-dir.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from khatkhan import alphabet, bidi, paths

ZWNJ = alphabet.ZWNJ
# letters that join the next letter (dual-joining); all other Persian letters join only the one before
DUAL = set("بپتثجچحخسشصضطظعغفقکگلمنهیئيكـ")
RIGHT = set("اآأإٱدذرزژوؤۀة")
LETTERS = DUAL | RIGHT | {"ء"}
MARKS = set(chr(c) for c in range(0x064B, 0x0660)) | {"ٰ"}

WIDE = 0.55        # of the line's median word gap (tuned on the two tune samples, see `check --grid`)
MIN_WIDE = 0.30    # core heights: under this nothing is a space, whatever the line's spacing
ALIGN_MIN = 0.35   # mean probability of the forced path, per letter, under which a line is left as typed
# Which gap: "whole" columns (j[2]), "tails" left out (j[5]), or "both": a label is changed only when both say so,
# a typed half-space made a space only if the gap is wide on whole columns, a typed space made a half-space only if
# it is narrow without the tails. Whole columns miss a clear space when a final ی's tail runs under the next letter
# («می کند»); without tails, a modern half-space after «می» (the ی's bowl under the next letter) looks like a space:
# "tails" won on the tune books (old print, 186 against 181 of 216 joints) and lost on the report books (modern,
# 67 against 84 % of half-spaces). Measured 2026-12-19.
TAILS = "both"
OUT = lambda *p: paths.sub("real-halfspace", *p)


# --------------------------------------------------------------------------------------------------------------
# Forced alignment

def force_align(logp: np.ndarray, target: list[int]) -> tuple[list[tuple[int, int]], float] | None:
    """CTC Viterbi: for each target symbol the (first, last) frame it is emitted on, and the mean probability of its
    best frame. logp: (T, C) log probabilities, blank = 0. None if the target cannot fit in T frames."""
    T, L = logp.shape[0], len(target)
    S = 2 * L + 1
    ext = np.zeros(S, np.int64); ext[1::2] = target
    if L == 0 or T < L + sum(1 for i in range(1, L) if target[i] == target[i - 1]):
        return None
    NEG = -1e30
    skip = np.zeros(S, bool)
    for s in range(3, S, 2):
        skip[s] = ext[s] != ext[s - 2]
    a = np.full(S, NEG); a[0] = logp[0, 0]; a[1] = logp[0, ext[1]]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        b1 = np.concatenate(([NEG], a[:-1]))
        b2 = np.concatenate(([NEG, NEG], a[:-2])); b2[~skip] = NEG
        st = np.stack([a, b1, b2])
        k = st.argmax(0)
        a = st[k, np.arange(S)] + logp[t, ext]
        back[t] = k
    s = S - 1 if a[S - 1] >= a[S - 2] else S - 2
    path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans, best = [None] * L, np.full(L, NEG)
    for t, s in enumerate(path):
        if s % 2:
            i = s // 2
            spans[i] = (t, t) if spans[i] is None else (spans[i][0], t)
            best[i] = max(best[i], logp[t, ext[s]])
    if any(x is None for x in spans):
        return None
    return spans, float(np.exp(best).mean())


# --------------------------------------------------------------------------------------------------------------
# The joints of a label

def joints(label: str) -> list[tuple[int, int, str]]:
    """(index of the letter before, index of the letter after, separator) for every pair of Persian letters with only
    spaces, half-spaces or vowel marks between them, in logical order. The separator is ' ', ZWNJ or ''."""
    out, prev, sep = [], None, ""
    for i, c in enumerate(label):
        if c in LETTERS:
            if prev is not None:
                out.append((prev, i, sep))
            prev, sep = i, ""
        elif c in MARKS:
            continue
        elif c == " ":
            sep = " " if prev is not None else sep
        elif c == ZWNJ:
            sep = sep if sep == " " else ZWNJ
        else:
            prev, sep = None, ""
    return out


def measure_line(img: np.ndarray, label: str, logp: np.ndarray, idx: dict, px: float) -> dict | None:
    """The gap and join of each joint of one line: {"p": mean path probability, "core": px, "j": [[i, sep, gap, join,
    dual, gap without tails], ...]} with i the index of the joint in joints(label). None if the label cannot be aligned."""
    vis = bidi.to_visual(label)
    units = [k for k, c in enumerate(vis) if c not in (" ", ZWNJ)]
    target = [idx[vis[k]] for k in units]
    al = force_align(logp, target)
    if al is None:
        return None
    spans, prob = al
    # the letters of the label in visual order; Persian letters keep their order reversed, so the k-th letter from
    # the right in vis is the k-th Persian letter of the label
    vletters = [u for u, k in enumerate(units) if vis[k] in LETTERS]
    lletters = [i for i, c in enumerate(label) if c in LETTERS]
    if len(vletters) != len(lletters):
        return None
    to_unit = dict(zip(lletters, reversed(vletters)))

    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    _, m = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = m.shape
    rows = m.sum(1)
    core_rows = np.flatnonzero(rows >= 0.25 * max(1, rows.max()))
    core = max(1, len(core_rows))
    base = int(rows.argmax())
    blank = m.sum(0) == 0
    # the gap is measured on whole columns (j[2]), and on the rows down to just under the baseline (j[5]), without
    # the tails of final ی and ن that run under the next word and hide a clear space («می کند»); TAILS picks one
    open_ = m[: min(h, base + 3)].sum(0) == 0
    # the joining stroke runs along the baseline: rows from a little above it to just under it, where dots and the
    # tails of final letters mostly are not
    band = m[max(0, base - int(0.6 * core)): min(h, base + max(2, int(0.15 * core)) + 1)].astype(np.uint8)

    def x_of(u):         # centre of the letter's frames, in px
        a, b = spans[u]
        return int(((a + b) / 2 + 0.5) * px)

    def joined(lo, hi):  # one stroke along the baseline from column lo to column hi
        n, lab = cv2.connectedComponents(np.ascontiguousarray(band[:, lo: hi + 1]), connectivity=8)
        return bool(set(lab[:, 0][lab[:, 0] > 0]) & set(lab[:, -1][lab[:, -1] > 0]))

    out = []
    for k, (a, b, sep) in enumerate(joints(label)):
        if sep == "":
            continue             # inside a typed word: never changed (see decide), so not kept
        ua, ub = to_unit[a], to_unit[b]       # a is to the right of b in the picture: ua > ub
        # k5c emits a letter near its right edge, a few px into the blank beyond it (the space symbol sits 3 px right
        # of its gap's centre at the median, 200 lines of one book): so look from a frame left of the left letter to
        # just short of the right one, and drop blank columns at both ends, which belong to the gaps outside
        lo, hi = max(0, x_of(ub) - int(px)), min(w - 1, x_of(ua) - 2)
        while lo < hi and blank[lo]:
            lo += 1
        while hi > lo and blank[hi]:
            hi -= 1
        if hi - lo < 2:
            out.append([k, sep, None, None, label[a] in DUAL]); continue
        best = []
        for col in (blank, open_):
            run = b = 0
            for x in range(lo, hi + 1):
                run = run + 1 if col[x] else 0
                b = max(b, run)
            best.append(round(b / core, 3))
        out.append([k, sep, best[0], bool(best[0] == 0 and joined(lo, hi)), label[a] in DUAL, best[1]])
    return {"p": round(prob, 3), "core": core, "j": out}


# --------------------------------------------------------------------------------------------------------------
# Measuring every line, book share by book share

def _measure_job(args):
    src, f, threads = args
    from khatkhan.reader import Reader, rec_preprocess
    from generator.realbooks import load
    out = OUT("measure", src); out.mkdir(parents=True, exist_ok=True)
    tag = Path(f).stem
    dst = out / f"{tag}.jsonl"
    if (out / f"{tag}.done").exists():
        return tag, "skip"
    done = 0
    if dst.exists():
        with open(dst, encoding="utf-8") as fh:
            for l in fh:
                try:
                    json.loads(l); done += 1
                except Exception:
                    break
        # cut a torn last row
        with open(dst, "r+", encoding="utf-8") as fh:
            keep = "".join(fh.readline() for _ in range(done))
            fh.seek(0); fh.write(keep); fh.truncate()
    r = Reader(paths.sub("models", "khatkhan-k5c"), threads=threads)
    idx = {c: i for i, c in enumerate(r.table)}
    name = r.rec.get_inputs()[0].name
    recs = load(Path(f))
    c = Counter()
    with open(dst, "a", encoding="utf-8") as fh:
        for k in range(done, len(recs)):
            jpg, vis, label = recs[k][:3]
            row = {"k": k}
            t0 = time.perf_counter()
            if any(ch not in idx for ch in vis):
                row["skip"] = "alphabet"
            else:
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                bw = int(np.ceil(img.shape[1] / 8) * 8)
                p = r.rec.run(None, {name: rec_preprocess(img, bw, r.stretch)[None]})[0][0]
                res = measure_line(img, label, np.log(np.maximum(p, 1e-12)), idx, bw / p.shape[0])
                if res is None:
                    row["skip"] = "align"
                else:
                    row.update(res)
            row["ms"] = round(1000 * (time.perf_counter() - t0), 1)
            c["skip " + row["skip"] if "skip" in row else "lines"] += 1
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 50 == 0:
                fh.flush()
    (out / f"{tag}.done").write_text(json.dumps(c) + "\n")
    return tag, dict(c)


def measure(workers: int = 4, threads: int = 1, only: str = ""):
    from multiprocessing import get_context
    jobs = []
    for src in ("wikisource", "ganjoor"):
        for f in sorted(paths.sub("real", src).glob("*.pkl")):
            if only and not any(o in f.stem for o in only.split(",")):
                continue
            jobs.append((f.stat().st_size, (src, str(f), threads)))
    jobs = [j for _, j in sorted(jobs, key=lambda x: -x[0])]
    with get_context("spawn").Pool(workers) as pool:
        for tag, res in pool.imap_unordered(_measure_job, jobs):
            print(tag, res, flush=True)


def measured(src: str, tag: str) -> list[dict]:
    f = OUT("measure", src, f"{tag}.jsonl")
    rows = []
    with open(f, encoding="utf-8") as fh:
        for l in fh:
            try:
                rows.append(json.loads(l))
            except Exception:
                break
    return rows


# --------------------------------------------------------------------------------------------------------------
# The rule

def line_word_gap(row: dict) -> tuple[float | None, float | None]:
    """The median gap of the line's label spaces, on whole columns and without tails."""
    out = []
    for i in (2, 5):
        g = [j[i] for j in row["j"] if j[1] == " " and j[2] is not None]
        out.append(float(np.median(g)) if len(g) >= 2 else None)
    return tuple(out)


# where a typed space may stand for a half-space: after these first words and before these last ones (a verb's
# prefix, a plural or a clitic). Elsewhere a narrow gap between two words is a narrow word space: 4 of 4 label spaces
# that the gap alone would have made half-spaces were plain word spaces set tight (tune sample).
PREFIX = {"می", "نمی", "همی", "بی"}
SUFFIX = {"ها", "های", "هایی", "هائی", "ای", "ام", "ات", "اش", "اند", "ایم", "اید", "تر", "ترین", "تری"}


def decide(j: list, wg, before: str = "", after: str = "", wide: float = WIDE,
           min_wide: float = MIN_WIDE, tails: str = TAILS) -> str:
    """The separator the image shows at one measured joint: ' ', ZWNJ or ''. before/after: the label's words on
    either side (without marks), for the space rule."""
    sep, gap, joined, dual = j[1:5]
    use_tails = tails == "tails" or (tails == "both" and sep == " ")
    if gap is not None and use_tails:
        gap = j[5]
    wg = wg[1 if use_tails else 0] if isinstance(wg, tuple) else wg
    if gap is None or sep == "":
        return sep               # a break inside a typed word: 20 of 20 in the tune sample were a misplaced joint
    if sep == " " and not (before in PREFIX or after in SUFFIX):
        return sep
    bar = max(min_wide, wide * wg) if wg else max(min_wide, 0.45)
    if not dual:                 # after ا د ذ ر ز ژ و a half-space and nothing look alike: only a space shows
        return " " if gap >= bar else sep
    if joined:
        return ""
    return " " if gap >= bar else ZWNJ


def _words_at(label: str, a: int, b: int) -> tuple[str, str]:
    strip = lambda w: "".join(c for c in w if c not in MARKS)
    left = label[:a + 1].replace(ZWNJ, " ").split()
    right = label[b:].replace(ZWNJ, " ").split()
    return strip(left[-1]) if left else "", strip(right[0]) if right else ""


def rewrite(label: str, row: dict, **kw) -> str:
    """The label with each joint's separator as decided; marks and everything else stay."""
    if "j" not in row or row.get("p", 0) < ALIGN_MIN:
        return label
    wg = line_word_gap(row)
    js = joints(label)
    new = {}
    for j in row["j"]:
        if j[0] >= len(js):
            return label
        a, b, sep = js[j[0]]
        if sep != j[1]:
            return label
        d = decide(j, wg, *_words_at(label, a, b), **kw)
        if d != sep:
            new[(a, b)] = d
    if not new:
        return label
    out, last = [], 0
    for (a, b), d in sorted(new.items()):
        out.append(label[last:a + 1])
        between = "".join(c for c in label[a + 1:b] if c in MARKS)     # keep vowel marks, drop old separators
        out.append(between + d)
        last = b
    out.append(label[last:])
    return "".join(out)


# --------------------------------------------------------------------------------------------------------------
# Checking by eye

def _all_files():
    for src in ("wikisource", "ganjoor"):
        for f in sorted(paths.sub("real", src).glob("*.pkl")):
            if OUT("measure", src, f"{f.stem}.jsonl").exists():
                yield src, f


def half_of(book: str) -> str:
    """'tune' or 'report': a fixed split of the books (by a stable hash of the name), so the joints the rule is tuned
    on and the joints it is reported on never come from the same book."""
    import zlib
    return "tune" if zlib.crc32(book.encode()) % 2 == 0 else "report"


def _kind(label: str, j: list) -> str:
    a, b, _ = joints(label)[j[0]]
    if j[1] == ZWNJ:
        return "half-space"
    if not j[4]:
        return "space after non-joining"
    wa, wb = _words_at(label, a, b)
    return "space, prefix or suffix" if wa in PREFIX or wb in SUFFIX else "space, other"


STRATA = {"half-space": 0.5, "space, prefix or suffix": 0.25, "space, other": 0.13, "space after non-joining": 0.12}


def sheet(n: int, out: Path, seed: int = 0, half: str | None = None, per: int = 20, strata: dict | None = None):
    """n joints drawn at random from measured lines of one half of the books, by kind (STRATA: half at a half-space
    of the label, a quarter at a space where a half-space could stand, the rest other spaces). Each joint is drawn as a
    strip 3x enlarged with a red tick at the joint, `per` to a sheet in two columns; OUT/joints.jsonl says where
    each comes from. The population of each kind is written too, to weigh the sample's rates back to all joints."""
    from generator.realbooks import load
    rng = random.Random(seed)
    pool = {k: [] for k in STRATA}
    for src, f in _all_files():
        book = f.stem.split("~")[0]
        if half and half_of(book) != half:
            continue
        recs = None
        for row in measured(src, f.stem):
            if "j" not in row or row["p"] < ALIGN_MIN:
                continue
            for j in row["j"]:
                if j[2] is None:
                    continue
                if recs is None:
                    recs = load(f)
                pool[_kind(recs[row["k"]][2], j)].append((src, f.stem, row["k"], j[0]))
    pick = []
    for k, share in (strata or STRATA).items():
        pick += [(k,) + x for x in rng.sample(pool[k], min(round(n * share), len(pool[k])))]
    rng.shuffle(pick)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({k: len(v) for k, v in pool.items()}, open(out / "population.json", "w"), indent=1)
    cache = {}
    strips, meta = [], []
    for i, (kind, src, tag, k, ji) in enumerate(pick):
        if (src, tag) not in cache:
            cache.clear()
            cache[(src, tag)] = (load(paths.sub("real", src, f"{tag}.pkl")), {r["k"]: r for r in measured(src, tag)})
        recs, rows = cache[(src, tag)]
        jpg, vis, label = recs[k][:3]
        row = rows[k]
        a, b, sep = joints(label)[ji]
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        x = _joint_x(img, label, ji)
        x0 = max(0, x - 50); strip = img[:, x0: x0 + 100].copy()
        strip = cv2.copyMakeBorder(strip, 0, 0, 0, 100 - strip.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        strip = cv2.resize(strip, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        cv2.line(strip, (3 * (x - x0), 0), (3 * (x - x0), 12), (0, 0, 255), 3)
        cv2.line(strip, (3 * (x - x0), 132), (3 * (x - x0), 143), (0, 0, 255), 3)
        cv2.putText(strip, str(i), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 0), 2)
        strip = cv2.copyMakeBorder(strip, 0, 4, 0, 6, cv2.BORDER_CONSTANT, value=(200, 200, 200))
        strips.append(strip)
        wa, wb = _words_at(label, a, b)
        meta.append({"i": i, "kind": kind, "src": src, "tag": tag, "k": k, "joint": ji, "label_sep": sep,
                     "before": wa, "after": wb})
    blank = np.full_like(strips[0], 255) if strips else None
    for s in range(0, len(strips), per):
        page = strips[s:s + per]
        page += [blank] * (per - len(page))
        h = per // 2
        cv2.imwrite(str(out / f"sheet-{s // per:03d}.png"), np.hstack([np.vstack(page[:h]), np.vstack(page[h:])]))
    with open(out / "joints.jsonl", "w", encoding="utf-8") as fh:
        for m in meta:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(len(meta), "joints ->", out)


def _joint_x(img, label, ji) -> int:
    """Where joint ji sits in the picture: the middle of its widest blank run, else between the two letters."""
    from khatkhan.reader import Reader
    global _R
    try:
        _R
    except NameError:
        _R = Reader(paths.sub("models", "khatkhan-k5c"), threads=1)
    from khatkhan.reader import rec_preprocess
    idx = {c: i for i, c in enumerate(_R.table)}
    bw = int(np.ceil(img.shape[1] / 8) * 8)
    p = _R.rec.run(None, {_R.rec.get_inputs()[0].name: rec_preprocess(img, bw, _R.stretch)[None]})[0][0]
    vis = bidi.to_visual(label)
    units = [k for k, c in enumerate(vis) if c not in (" ", ZWNJ)]
    spans, _ = force_align(np.log(np.maximum(p, 1e-12)), [idx[vis[k]] for k in units])
    vletters = [u for u, k in enumerate(units) if vis[k] in LETTERS]
    lletters = [i for i, c in enumerate(label) if c in LETTERS]
    to_unit = dict(zip(lletters, reversed(vletters)))
    a, b, _ = joints(label)[ji]
    px = bw / p.shape[0]
    xr = int(((sum(spans[to_unit[a]]) / 2) + 0.5) * px); xl = int(((sum(spans[to_unit[b]]) / 2) + 0.5) * px)
    return (xl + xr) // 2


def check(out: Path, grid: bool = False):
    """The rule against the hand-checked joints: OUT/checked.jsonl, one row {"i": .., "printed": "space"|"half"|
    "joined"|"?"} per joint looked at, from the current measurement and rule. After a non-joining letter "half" means
    no word gap shows; there a half-space and nothing are one class ("close"). Rates per kind, and weighed by each
    kind's share of all joints (OUT/population.json). grid: the rule's two bars tried over a grid (tune only)."""
    from generator.realbooks import load
    meta = {m["i"]: m for m in map(json.loads, open(out / "joints.jsonl", encoding="utf-8"))}
    seen = {s["i"]: s["printed"] for s in map(json.loads, open(out / "checked.jsonl", encoding="utf-8"))}
    pop = json.load(open(out / "population.json")) if (out / "population.json").exists() else None
    name = {" ": "space", ZWNJ: "half", "": "joined"}
    rows, labels = {}, {}
    items = []
    for i, printed in sorted(seen.items()):
        m = meta[i]
        key = (m["src"], m["tag"])
        if key not in rows:
            rows[key] = {r["k"]: r for r in measured(*key)} if OUT("measure", *key).with_suffix(".jsonl").exists() else {}
            labels[key] = [r[2] for r in load(paths.sub("real", m["src"], f"{m['tag']}.pkl"))]
        if m["k"] not in rows[key]:
            continue             # not measured (yet)
        row, label = rows[key][m["k"]], labels[key][m["k"]]
        j = next((x for x in row.get("j", []) if x[0] == m["joint"]), None)
        kind = m["kind"] if m["kind"] in STRATA else (_kind(label, j) if j else "?")
        items.append((i, printed, m, row, label, j, kind))

    def run(wide, min_wide, show, tails=TAILS):
        c, conf = Counter(), Counter()
        for i, printed, m, row, label, j, kind in items:
            if printed == "?" or j is None:
                c["unsure"] += 1; continue
            if row.get("p", 0) < ALIGN_MIN:
                rule = m["label_sep"]
            else:
                rule = decide(j, line_word_gap(row), m["before"], m["after"], wide, min_wide, tails)
            truth, lab, rl = printed, name[m["label_sep"]], name[rule]
            if not j[4]:
                f = lambda x: "space" if x == "space" else "close"
                truth, lab, rl = f(truth), f(lab), f(rl)
            c[(kind, "n")] += 1; c[(kind, "label")] += lab == truth; c[(kind, "rule")] += rl == truth
            c[(kind, "changed")] += rl != lab
            c[(kind, "changed right")] += rl != lab and rl == truth
            c[(kind, "changed wrong")] += rl != lab and rl != truth and lab == truth
            conf[(kind, truth, lab, rl)] += 1
            if show and rl != truth:
                print(f"    wrong: #{i} {kind}: printed {truth}, label {lab}, rule {rl}; {m['before']} | {m['after']}"
                      f" gap {j[2]} joined {j[3]} word gap {line_word_gap(row)}")
        return c, conf

    if grid:
        res = []
        for tails in ("whole", "tails", "both"):
            for wide in (0.4, 0.5, 0.55, 0.6, 0.7, 0.8):
                for mw in (0.2, 0.25, 0.3, 0.35, 0.4):
                    c, _ = run(wide, mw, False, tails)
                    res.append((sum(c[(k, "rule")] for k in STRATA), wide, mw, tails))
        for r in sorted(res, reverse=True)[:None if os.environ.get("KHATKHAN_GRID_ALL") else 12]:
            print("  right %d  WIDE %.2f  MIN_WIDE %.2f  %s" % r)
        return
    c, conf = run(WIDE, MIN_WIDE, True)
    tot = Counter()
    print(f"{sum(c[(k, 'n')] for k in STRATA)} joints checked, {c['unsure']} unsure")
    print("| kind | joints | label as printed | rule as printed | rule changes | of them right | of them wrong (label was right) |")
    print("|---|---|---|---|---|---|---|")
    for k in STRATA:
        n = c[(k, "n")]
        if not n:
            continue
        print(f"| {k} | {n} | {c[(k, 'label')]} ({100 * c[(k, 'label')] / n:.0f} %) | {c[(k, 'rule')]} "
              f"({100 * c[(k, 'rule')] / n:.0f} %) | {c[(k, 'changed')]} | {c[(k, 'changed right')]} | {c[(k, 'changed wrong')]} |")
        for x in ("n", "label", "rule", "changed", "changed right", "changed wrong"):
            tot[x] += c[(k, x)]
    if pop:
        P = sum(pop.values())
        w = lambda x: sum(pop[k] / P * c[(k, x)] / c[(k, "n")] for k in STRATA if c[(k, "n")])
        print(f"weighed to all {P} joints: label as printed {100 * w('label'):.1f} %, rule {100 * w('rule'):.1f} %, "
              f"changed {100 * w('changed'):.1f} % (right {100 * w('changed right'):.1f}, wrong {100 * w('changed wrong'):.1f})")
    print("kind, printed, label, rule: count")
    for k, v in sorted(conf.items(), key=lambda x: (x[0][0], -x[1])):
        print(" ", k, v)
    return c, conf


# --------------------------------------------------------------------------------------------------------------
# Writing the corrected set

def write():
    """KHATKHAN_DATA/real-halfspace/<src>/<tag>.pkl: the same records as real/, the label (and its visual form)
    rewritten, less the lines today's evaluation filter flags; a book is written whole to a .part file and renamed,
    so a restart redoes only unfinished books."""
    import pickle
    from generator.realbooks import load
    from generator.lines import Exclude
    ex = Exclude.load()
    tot = Counter()
    for src, f in _all_files():
        mdone = OUT("measure", src, f"{f.stem}.done")
        dst = OUT(src, f"{f.stem}.pkl")
        if not mdone.exists():
            print("not measured yet:", f.stem); continue
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        recs, rows = load(f), {r["k"]: r for r in measured(src, f.stem)}
        c = Counter()
        part = dst.with_suffix(".pkl.part")
        with open(part, "wb") as fh:
            for k, r in enumerate(recs):
                label = r[2]
                c["lines"] += 1
                if ex.bad(label):
                    # the filter has grown since the lines were matched (2026-11-28): 964 lines, all from
                    # one book held out later (706 of them its own Wikisource scan), are evaluation text today
                    c["dropped: evaluation filter"] += 1
                    continue
                new = rewrite(label, rows[k]) if k in rows else label
                if new != label and ex.bad(new):
                    new = label          # never let a rewrite slip past the evaluation filter
                    c["kept as typed: filter"] += 1
                c["changed"] += new != label
                pickle.dump((r[0], bidi.to_visual(new) if new != label else r[1], new) + tuple(r[3:]), fh)
        part.rename(dst)
        (dst.with_suffix(".json")).write_text(json.dumps(c) + "\n")
        tot.update(c)
        print(src, f.stem, dict(c), flush=True)
    print("written:", dict(tot))


def stats():
    """Label against image over every measured joint, and the lines the rule changes."""
    from generator.realbooks import load
    name = {" ": "space", ZWNJ: "half", "": "none"}
    for src in ("wikisource", "ganjoor"):
        c, lines = Counter(), Counter()
        for f in sorted(OUT("measure", src).glob("*.jsonl")):
            recs = load(paths.sub("real", src, f"{f.stem}.pkl"))
            for row in measured(src, f.stem):
                lines["lines"] += 1
                if "j" not in row:
                    lines["skipped: " + row.get("skip", "?")] += 1; continue
                if row["p"] < ALIGN_MIN:
                    lines["left as typed: poor alignment"] += 1; continue
                wg = line_word_gap(row)
                label = recs[row["k"]][2]
                new = rewrite(label, row)
                lines["changed"] += new != label
                lines["with ZWNJ before"] += ZWNJ in label; lines["with ZWNJ after"] += ZWNJ in new
                js = joints(label)
                for j in row["j"]:
                    a, b, _ = js[j[0]]
                    d = decide(j, wg, *_words_at(label, a, b))
                    c[(("after joining" if j[4] else "after non-joining"), name[j[1]], name[d])] += 1
        print(f"== {src}: {dict(lines)}")
        tot = Counter()
        for (side, a, b), v in sorted(c.items()):
            tot[(side, a)] += v
        for (side, a, b), v in sorted(c.items()):
            print(f"  {side:18} label {a:5} -> {b:5} {v:8} ({100 * v / tot[(side, a)]:.1f} % of label {a})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    if cmd == "measure":
        measure(arg("--workers", 4), arg("--threads", 1), arg("--only", ""))
    elif cmd == "sheet":
        st = arg("--strata", "")      # e.g. "half-space:0.5;space, prefix or suffix:0.5"
        sheet(int(sys.argv[2]), Path(sys.argv[3]), arg("--seed", 0), arg("--half", "") or None,
              strata={k: float(v) for k, v in (x.rsplit(":", 1) for x in st.split(";"))} if st else None)
    elif cmd == "check":
        check(Path(sys.argv[2]), "--grid" in sys.argv)
    elif cmd == "write":
        write()
    elif cmd == "stats":
        stats()

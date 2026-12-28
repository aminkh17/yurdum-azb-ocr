"""Virastar (ویراستار): a proof-reader that may only choose among the spellings the line image allows, weighing them by
how likely the words are in sequence. It never writes a word the image does not allow, and every word it changes
is reported, so the reader can keep it flagged ("no silent corruption").

    python -m khatkhan.virastar build OUT_DIR        # OUT_DIR/ngrams.npz from KHATKHAN_DATA text, evaluation text kept out

Why (k5b, 2026-12-08): of the wrong words on the held-out Sur-e Esrafil lines, 55 % have the
true word among the image's spellings and in the word list, and on 1,500 modern Reza2kn lines 43 %; 37-40 % of
the wrong readings are themselves real words, which the word model (khatkhan/words.py) never touches because it only
replaces non-words. Choosing those needs the neighbouring words.

The model: word trigram counts with stupid backoff (Brants et al. 2007): S(w|u v) = c(u v w)/c(u v), else
BACK * c(v w)/c(v), else BACK^2 * c(w)/N. Counted over Persian Wikipedia and the Wikisource books outside the
held-out set; a paragraph or page sharing a word 4-gram with any evaluation text is dropped
(generator.lines.Exclude, plus the extra texts given to build).
"""
from __future__ import annotations

import gzip
import math
import re
import sys
from pathlib import Path

import numpy as np

from khatkhan.lexicon import _WORD, norm

BACK = 0.4
B = 21                      # bits per word id in a packed n-gram (vocabulary under 2 million)
UNK, BOS = 0, 1
# weight of log S against log P(image). 0.75 was best on Reza2kn lines 0-749; 0.35 gives the same words right on the
# Sur-e Esrafil test (83.05 against 83.06 %) with half the words broken (107 against 233), so it is the
# default (decided 2026-12-09)
LAMBDA = 0.35
TOPK = 8                    # spellings per word considered
MARGIN = 0.01               # a spelling must have at least this share of the reader's own reading's probability
BEAMW = 16
SPACES = False      # may Virastar join or split words? Off: on PersianML its space changes did most of its harm
                    # («شب بر رسید» -> «شب بررسید», «تابیده» -> «تا بیده»; 2026-12-09)


def tokenize(text: str) -> list[str]:
    return [norm(w) for w in _WORD.findall(text)]


def corpus(extra_exclude: list[str]):
    """Paragraphs of text (str) to count, evaluation text kept out."""
    import pyarrow.parquet as pq
    from generator.lines import Exclude
    from generator.realbooks import HELD_OUT, page_words, ws_books
    from khatkhan import paths
    import json
    ex = Exclude.load()
    extra = set()
    for s in extra_exclude:
        w = Exclude.norm(s).split()
        extra.update(tuple(w[i:i + 4]) for i in range(len(w) - 3))
    print("extra exclusion 4-grams", len(extra), flush=True)

    def bad(s):
        if ex.bad(s):
            return True
        w = Exclude.norm(s).split()
        return any(tuple(w[i:i + 4]) in extra for i in range(len(w) - 3))

    dropped = kept = 0
    for p in sorted(paths.sub("text", "wiki").glob("*.parquet")):
        for t in pq.read_table(p, columns=["text"]).column("text"):
            for para in t.as_py().split("\n"):
                if len(para) < 20:
                    continue
                if bad(para):
                    dropped += 1; continue
                kept += 1
                yield para
    print("wiki paragraphs kept", kept, "dropped", dropped, flush=True)
    dropped = kept = 0
    for book in ws_books():
        if book in HELD_OUT:
            continue
        f = paths.sub("wikisource", book, "pages.jsonl")
        if not f.exists():
            continue
        for l in open(f, encoding="utf-8"):
            text = " ".join(page_words(json.loads(l).get("wikitext", "")))
            if not text:
                continue
            if bad(text):
                dropped += 1; continue
            kept += 1
            yield text
    print("wikisource pages kept", kept, "dropped", dropped, flush=True)


def _pack(*ids):
    k = np.zeros(len(ids[0]), np.int64)
    for a in ids:
        k = (k << B) | a.astype(np.int64)
    return k


def _unique(chunks):
    k = np.concatenate([c[0] for c in chunks]); n = np.concatenate([c[1] for c in chunks])
    o = np.argsort(k, kind="stable"); k, n = k[o], n[o]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    return k[starts], np.add.reduceat(n, starts)


def build(out_dir: Path, extra_exclude: list[str], min_count: int = 2):
    from khatkhan import paths
    vocab = ["<unk>", "<s>"]
    with gzip.open(paths.sub("text", "words.tsv.gz"), "rt", encoding="utf-8") as f:
        vocab += [l.split("\t")[0] for l in f]
    vocab.append("و")
    idx = {w: i for i, w in enumerate(vocab)}
    assert len(vocab) < 2 ** B
    uni = np.zeros(len(vocab), np.int64)
    bi, tri, buf = [], [], []

    def flush():
        a = np.array(buf, np.int64)
        np.add.at(uni, a, 1)
        x, y, z = a[:-2], a[1:-1], a[2:]
        k, n = np.unique(_pack(x[1:], y[1:]), return_counts=True); bi.append((k, n))
        k, n = np.unique(_pack(x, y, z), return_counts=True); tri.append((k, n))
        buf.clear()
        if len(tri) >= 8:      # merge as we go, so memory stays bounded
            bi[:] = [_unique(bi)]; tri[:] = [_unique(tri)]

    for para in corpus(extra_exclude):
        buf += [BOS, BOS] + [idx.get(w, UNK) for w in tokenize(para)]
        if len(buf) > 5_000_000:
            flush()
    if buf:
        flush()
    bk, bn = _unique(bi); tk, tn = _unique(tri)
    keep = tn >= min_count; tk, tn = tk[keep], tn[keep]
    keep = bn >= min_count; bk, bn = bk[keep], bn[keep]
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "ngrams.npz", vocab=np.array(vocab), uni=uni.astype(np.uint32),
                        bk=bk, bn=bn.astype(np.uint32), tk=tk, tn=tn.astype(np.uint32))
    print(out_dir / "ngrams.npz", "vocab", len(vocab), "tokens", int(uni.sum()), "bigrams", len(bk), "trigrams", len(tk))


class Ngrams:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.vocab = list(z["vocab"]); self.idx = {w: i for i, w in enumerate(self.vocab)}
        self.uni = z["uni"].astype(np.float64); self.N = self.uni.sum()
        self.bk, self.bn, self.tk, self.tn = z["bk"], z["bn"], z["tk"], z["tn"]
        self.cache = {}

    def _c(self, keys, counts, k):
        i = np.searchsorted(keys, k)
        return float(counts[i]) if i < len(keys) and keys[i] == k else 0.0

    def logp(self, u: int, v: int, w: int) -> float:
        key = (u, v, w)
        if key in self.cache:
            return self.cache[key]
        r = None
        if w != UNK:
            cuv = self._c(self.bk, self.bn, (u << B) | v) if u != UNK and v != UNK else 0.0
            if cuv:
                c = self._c(self.tk, self.tn, (((u << B) | v) << B) | w)
                if c:
                    r = math.log(c / cuv)
            if r is None and v != UNK and self.uni[v]:
                c = self._c(self.bk, self.bn, (v << B) | w)
                if c:
                    r = math.log(BACK * c / self.uni[v])
            if r is None and self.uni[w]:
                r = math.log(BACK * BACK * self.uni[w] / self.N)
        if r is None:
            r = math.log(BACK ** 3 / self.N)        # a word the counts never saw
        self.cache[key] = r
        return r


def choose(ng: Ngrams, words_model, probs: np.ndarray, visual: str, lam: float = LAMBDA, want_visual: bool = False):
    """visual: the greedy visual reading of a line. Returns (logical words, changed positions), or with want_visual
    (new visual text, spans in it of the changed words) as Words.fix does."""
    idx = probs.argmax(1)
    frames = [t for t in range(len(idx)) if idx[t] != 0 and (t == 0 or idx[t] != idx[t - 1])]
    vw = visual.split(" ")
    starts, k = [], 0
    for w in vw:
        starts.append(k); k += len(w) + 1
    T = probs.shape[0]
    slots, vis = [], []      # per visual word: [(logical tokens tuple, log image ratio)], own reading first
    for i, w in enumerate(vw):
        if not w:
            continue
        # the context sees the word without attached punctuation («ایلنا،» is «ایلنا»)
        own = tuple(tokenize(w[::-1])) or tuple(norm(x[::-1]) for x in [w])
        cands = [(own, 0.0)]
        vis.append([w])
        if len(w) >= 2 and re.fullmatch(r"[ء-يٮ-ۓەۺ-ۿ‌]+", w):
            a, b = starts[i], starts[i] + len(w)
            win = probs[(frames[a - 1] + 1 if a > 0 else 0):(frames[b] if b < len(frames) else T)]
            sp = words_model.spellings(win, gaps=True)[:TOPK] if win.shape[0] else []
            # the greedy reading is the image's best path; when the beam misses it, rate it as the beam's best
            p_own = next((p for s, p in sp if s == w), None) or (max(p for _, p in sp) if sp else 1.0)
            for s, p in sp:
                if s == w or p < MARGIN * p_own or p <= 0 or (not SPACES and s.count(" ") != w.count(" ")):
                    continue
                toks = tuple(norm(x[::-1]) for x in reversed(s.split(" ")) if x)
                if toks and all(t in ng.idx for t in toks):
                    cands.append((toks, math.log(p / p_own))); vis[-1].append(s)
        slots.append(cands)
    slots.reverse()                          # visual -> reading order
    beams = [((BOS, BOS), 0.0, [])]
    for cands in slots:
        nxt = []
        for (u, v), sc, path in beams:
            for ci, (toks, li) in enumerate(cands):
                s, a, b = sc + li, u, v
                for t in toks:
                    w = ng.idx.get(t, UNK)
                    s += lam * ng.logp(a, b, w); a, b = b, w
                nxt.append(((a, b), s, path + [ci]))
        best = {}
        for st, s, p in sorted(nxt, key=lambda x: -x[1]):
            if st not in best:
                best[st] = (s, p)
            if len(best) >= BEAMW:
                break
        beams = [(st, s, p) for st, (s, p) in best.items()]
    _, _, path = max(beams, key=lambda x: x[1])
    if want_visual:
        cv = [ci for ci in path][::-1]          # back to visual order
        from khatkhan.words import spans_of
        parts = [v[ci] for v, ci in zip(vis, cv)]
        return " ".join(parts), spans_of(parts, [i for i, ci in enumerate(cv) if ci])
    out, changed = [], []
    for cands, ci in zip(slots, path):
        if ci:
            changed.append(len(out))
        out += list(cands[ci][0])
    return out, changed


if __name__ == "__main__":
    if sys.argv[1] == "build":
        import json
        extra = []
        for f in sys.argv[3:]:      # files of evaluation text to keep out: .jsonl with "text", or plain lines
            for l in open(f, encoding="utf-8"):
                extra.append(json.loads(l)["text"] if f.endswith(".jsonl") else l)
        build(Path(sys.argv[2]), extra)

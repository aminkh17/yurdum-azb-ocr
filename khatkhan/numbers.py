"""The small number reader: a second, separately trained reading of a line's numbers.

It sees the line in a slightly taller cut (TALL), so the numbers raised over the words are whole, and writes only the numbers,
in visual order: digits, the separators between them, raised digits as classes of their own, and one TEXT for whatever ink
stands between two numbers. It never changes a digit of the first reader's: the two readings are compared, and only the
doubt about the line's numbers can change.
"""
from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from khatkhan import bidi

TEXT = "T"
RAISED = "⁰¹²³⁴⁵⁶⁷⁸⁹"
SEPS = ".,/-:٫٬"
TOKENS = ["", TEXT] + list("0123456789") + list(RAISED) + list(SEPS) + [" "]      # 0 is CTC's blank
INDEX = {t: i for i, t in enumerate(TOKENS)}
TALL = (0.35, 0.05)     # more than the reader's cut, in heights of it, at the top and at the bottom
HIGH = 64
BLANK = 16      # px behind a line, as in training's batches; with none 2 of 551 lines lost or changed a number at their end
_UP = str.maketrans("0123456789", RAISED)
_DOWN = str.maketrans(RAISED, "0123456789")
_RUN = re.compile(rf"[0-9]+(?:[{re.escape(SEPS)}][0-9]+)*|[{RAISED}]+")


def latin(s: str) -> str:
    return "".join(str(int(c)) if c.isdecimal() else c for c in s)


def raise_digits(s: str) -> str:
    return latin(s).translate(_UP)


def lower(s: str) -> str:
    return s.translate(_DOWN)


def tokens(visual: str) -> str:
    """A visual-order label as the number reader writes it. Raised digits are given as superscripts."""
    s, out, k = latin(visual), [], 0
    for m in _RUN.finditer(s):
        gap = s[k:m.start()]
        if gap.strip():
            out.append(TEXT)
        elif gap and out:
            out.append(" ")
        out.append(m.group()); k = m.end()
    if s[k:].strip():
        out.append(TEXT)
    return "".join(out)


def split(t: str) -> list[str]:
    """The numbers of a token string, left to right; raised ones as superscripts."""
    return _RUN.findall(t)


def taller(q: np.ndarray, up: float = TALL[0], down: float = TALL[1]) -> np.ndarray:
    q = np.float32(q).copy()
    v, w = q[3] - q[0], q[2] - q[1]
    q[0] -= v * up; q[1] -= w * up; q[3] += v * down; q[2] += w * down
    return q


def prepare(crop: np.ndarray) -> np.ndarray:
    """The tall cut as the net's input: grey, HIGH px high, -1..1."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    w = max(8, int(round(g.shape[1] * HIGH / g.shape[0])))
    if g.shape != (HIGH, w):
        g = cv2.resize(g, (w, HIGH), interpolation=cv2.INTER_AREA if g.shape[0] > HIGH else cv2.INTER_LINEAR)
    return g.astype(np.float32) / 127.5 - 1


def decode(probs: np.ndarray):
    """(token string, lowest score of its digits and separators or None, [(raised digits, place 0-1 from the left, lowest score)])"""
    idx, top = probs.argmax(1), probs.max(1)
    em, prev = [], 0
    for t, i in enumerate(idx):
        if i and i != prev:
            em.append([TOKENS[i], float(top[t]), t])
        elif i:
            em[-1][1] = max(em[-1][1], float(top[t]))
        prev = i
    low = [s for c, s, _ in em if c not in (TEXT, " ")]
    notes, run = [], []
    for c, s, t in em + [["", 0.0, 0]]:
        if c and c in RAISED:
            run.append((c, t, s))
        elif run:
            notes.append(("".join(x[0] for x in run), (run[0][1] + run[-1][1] + 1) / 2 / len(idx), min(x[2] for x in run))); run = []
    return "".join(c for c, _, _ in em), min(low) if low else None, notes


class Numbers:
    def __init__(self, path, threads: int = 4):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 1        # `threads` lines side by side, each on one thread
        self.net, self.threads = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"]), max(1, threads)

    def one(self, crop: np.ndarray):
        """decode() of one tall cut. A line at a time with BLANK behind it: eight in a batch took 2.4 times the processor
        work (551 lines, 7.6 s against 3.2 s), and a line's reading hung on how long its neighbours in the batch were."""
        x = prepare(crop)
        w = x.shape[1]
        full = np.zeros((1, 1, HIGH, -(-(w + BLANK) // 8) * 8), np.float32)
        full[0, 0, :, :w] = x
        return decode(self.net.run(None, {"x": full})[0][0][:max(1, -(-w // 4))])

    def read(self, crops: list[np.ndarray]):
        if self.threads == 1 or len(crops) < 2:
            return [self.one(c) for c in crops]
        with ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(self.one, crops))


def same(first: str, second: str) -> bool | None:
    """(`first` as bidi.reading turns a text back: a line with no Persian letter stands as printed. With to_visual every line of
    two numbers and nothing else was turned round and doubted.) Do the first reader's visual text and the number reader's tokens hold the same numbers? Raised ones count when
    the first reader wrote them, as plain digits, and are passed over when it did not. None: no number in either."""
    a, b = split(tokens(first)), split(second)
    if not a and not b:
        return None
    k = 0
    for x in b:
        if k < len(a) and lower(a[k]) == lower(x):
            k += 1
        elif x[0] not in RAISED:
            return False
    return k == len(a)


# ------------------------------------------------------------------------------------------------------------------
# The two readings put together

# Chosen on 5,996 generated numbers in the training fonts, before any test
LIFT = 0.95         # both read the same and the second is this sure: the doubt goes
DOUBT = 0.5         # they differ and the second is this sure: the numbers are doubted
# Of the marks on five real test sets, looked at one by one, 46 lines were right and one wrong at 0.93
MARK = 0.93
BOTH = 0.3          # enough where the first reader wrote the very same digits at that place
HAMZA = "ءٔأإؤئ"    # a loose hamza is drawn like a raised ۶ (3 of the 5 false marks on 160 book pages)


def weigh(first: str, weakest: float | None, second: str, low: float | None, sure: float, checked: float) -> float | None:
    """The line's weakest digit after the second reading. `sure`: the bar from which a number is shown as sure. `checked`:
    the score the reader's own number checks give (NUM_DOUBT); a doubt of theirs is about the form of the number, a lost
    point or a split number, which reading the same digits again does not answer: it stays."""
    if weakest is None:
        return None
    ok = same(first, second)
    if ok and low is not None and low >= LIFT and weakest > checked:
        return max(weakest, sure)
    if ok is False and (low is None or low >= DOUBT):
        return min(weakest, checked)
    return weakest


def lost(text: str, second: str, low: float | None) -> list:
    """The words to mark when the first reader wrote no number and the second is sure of one (on 18,660 lines of eight real
    sets it was that sure four times, and four times the print had the number; under LIFT it was half wrong). The number
    itself is not written in. At one end of the line it is the word there that is marked, else the whole line."""
    parts = split(second)
    if low is None or low < LIFT or not text.strip() or not any(p[0] not in RAISED for p in parts):
        return []
    words = [m.span() for m in re.finditer(r"\S+", text)]
    if len(parts) == 1 and second[-1:] == "T" != second[:1]:
        left = True
    elif len(parts) == 1 and second[:1] == "T" != second[-1:]:
        left = False
    else:
        return [(words[0][0], words[-1][1])]
    return [words[-1] if left == any(bidi._rtl(c) for c in text) else words[0]]


def repeated(lines: list) -> None:
    """A footnote number that stands twice on a page is misread in one of the two places, or is one printed twice: both
    are marked as doubtful, in place."""
    n = Counter(d for l in lines for _, d, _ in l.raised)
    for l in lines:
        l.raised = [(at, d, bad or n[d] > 1) for at, d, bad in l.raised]


def _letters_right(emitted: list, x: float) -> int:
    return sum(1 for c, p in emitted if p > x and not c.isspace())


def _index(text: str, k: int) -> int:
    """The place in `text` where `k` of its characters, spaces not counted, are behind."""
    n = 0
    for i, c in enumerate(text):
        if n >= k:
            return i
        n += not (c.isspace() or c == "\u200c")
    return len(text)


def place(text: str, k: int) -> int | None:
    """The edge of a word at most one letter from the place `k` letters into `text`; None inside a word."""
    n, edges = 0, []
    for i, c in enumerate(text):
        if c.isspace() or c == "\u200c":
            continue
        n += 1
        after = text[i + 1:i + 2]
        if not after or after.isspace() or after in ".،؛:؟!»)]…" or c in ".،؛:؟!»)]…":
            edges.append((abs(n - k), i + 1))
    best = min(edges, default=None)
    return best[1] if best and best[0] <= 1 else None


NEAR = 0.04         # of the line's width: the two readers' places of one raised number lie this close
HIGH_UP = 0.3       # a digit's foot this far over the line, as a share of the tall letters: raised (training pages, below)


def glued(text: str, emitted: list) -> list:
    """[(span, digits, place)] of the numbers of one to three digits the first reader hung on the end of a word."""
    at, k = [], 0
    while k < len(emitted):
        j = k
        while j < len(emitted) and emitted[j][0].isdecimal():
            j += 1
        if j > k:
            at.append((latin("".join(c for c, _ in emitted[k:j])), (emitted[k][1] + emitted[j - 1][1]) / 2))
        k = max(j, k + 1)
    found = list(re.finditer(r"\d+", text))
    if any(bidi._rtl(c) for c in text):
        at = at[::-1]
    if [latin(m.group()) for m in found] != [d for d, _ in at]:
        return []
    out = []
    for m, (d, x) in zip(found, at):
        a, b = m.span()
        if text[a - 1:a] == "(" and text[b:b + 1] == ")":
            a, b = a - 1, b + 1
        before, after = text[a - 1:a] if a else "", text[b:b + 1]
        if len(d) <= 3 and before and not before.isspace() and before not in "(/-–.,:؛،٫٬«[ـ" and (not after or after.isspace() or after in ".،؛:؟!»)]…("):
            out.append(((a, b), d, x))
    return out


def marks(notes: list, emitted: list, text: str, height=None) -> tuple[str, list, list]:
    """(the text without the raised numbers the first reader wrote into it as plain digits, [(place in it, number, doubtful)] of every
    raised number that is sure enough, the spans taken out of the old text).

    The first reader's line cut takes the tops off raised digits: k8 writes them at the right place, but ۳ as ۲ and ۱۰ as ۱
    (on 220 of its training pages 480 of 565 the same as here, 70 another digit). So where it hung a number on a word and a raised
    one is seen here at that place, the place is the first reader's and the digits are these. Seen by the first reader only, it is
    a footnote number when it stands high (`height(place)`: its foot over the line), and doubtful."""
    found, hung = [], glued(text, emitted)
    for d, x, s in notes:
        if s < BOTH:
            continue
        d, k = lower(d), _letters_right(emitted, x)
        near = _index(text, k)
        here = min((g for g in hung if abs(g[2] - x) < NEAR), key=lambda g: abs(g[2] - x), default=None)
        same_there = [m for m in re.finditer(r"\(\d{1,3}\)|(?<!\d)\d{1,3}(?!\d)", text)
                      if latin(m.group()).strip("()") == d and m.start() - 4 <= near <= m.end() + 4 and m.start()
                      and not text[m.start() - 1].isspace()]
        if here:
            hung.remove(here)
            found.append((here[0][0], d, here[0], here[1] != d and s < MARK))
        elif same_there:
            m = min(same_there, key=lambda m: abs((m.start() + m.end()) / 2 - near))
            hung = [g for g in hung if g[0] != m.span()]
            found.append((m.start(), d, m.span(), False))
        elif s >= MARK:
            at = place(text, k)
            if at is not None and not any(c in HAMZA for c in text[max(0, at - 1):at + 1]):
                found.append((at, d, None, False))
    for span, d, x in hung:
        if height is not None and (h := height(x)) is not None and h >= HIGH_UP and all(c != span for _, _, c, _ in found):
            found.append((span[0], d, span, True))
    cuts = sorted({c for _, _, c, _ in found if c})
    gone = lambda i: sum(min(b, i) - a for a, b in cuts if a < i)
    new, k = [], 0
    for a, b in cuts:
        new.append(text[k:a]); k = b
    return "".join(new) + text[k:], sorted((at - gone(at), d, bad) for at, d, _, bad in found), cuts


def shifted(spans: list, cuts: list) -> list:
    """Spans of the old text in the new one; what is left of none is dropped."""
    gone = lambda i: sum(min(b, i) - a for a, b in cuts if a < i)
    return [(a - gone(a), b - gone(b)) for a, b in spans if b - gone(b) > a - gone(a)]


def raised_in(text: str, raised: list, spans: list = ()) -> tuple[str, list]:
    """The text with its footnote numbers in it as raised characters («پاپانین⁴»), and the spans moved with it. Line.text
    itself stays without them: whoever writes a document or shows the line asks for them here. Unicode has no raised
    Persian digits; the writers draw a small raised ۴ for ⁴, and it copies as ⁴, so a number never runs into the word
    or the number before it («۱۳۴۵⁴», not «۱۳۴۵۴»)."""
    spans = [list(s) for s in spans]
    for at, d, doubtful in sorted(raised, reverse=True):
        up = raise_digits(d)
        text = text[:at] + up + text[at:]
        spans = [[a + len(up) * (a >= at), b + len(up) * (b > at)] for a, b in spans] + [[at, at + len(up)]] * doubtful
    return text, spans

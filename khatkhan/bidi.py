"""Logical and visual order of right-to-left lines: the Unicode Bidirectional Algorithm (UAX #9) in plain Python, so
that an installed Khatkhan needs no system library.

The reader reads a crop left to right, so CTC emits characters in *visual* order: a Persian word comes out reversed,
a number or a Latin word inside it the right way round, and a bracket as the glyph it looks like (the logical `(`
before a Persian word is drawn as `)`). So:

    training label = to_visual(logical text)       what the crop shows, left to right
    reading        = reading(CTC output)           back to logical order

The reordering is its own inverse for the lines documents hold. Until 2026-12-23 this was GNU FriBidi through ctypes, the
library Pillow's libraqm lays the training lines out with. The rules here are those a line of a document can reach: one right-to-left paragraph, W1-W7, N0-N2, I1-I2,
L1, L2 and mirroring. Explicit embeddings and isolates are not followed; their control characters are taken as FriBidi takes
a half-space: they get the level of the character before them.
"""
from __future__ import annotations

import unicodedata

# each bracket or sign and its mirror image, side by side; and the opening ones of the paired brackets (Unicode's
# BidiMirroring and BidiBrackets, as FriBidi has them)
_MIRROR = (
    "()<>[]{}\u00ab\u00bb\u0f3a\u0f3b\u0f3c\u0f3d\u169b\u169c\u2039\u203a\u2045\u2046\u207d\u207e\u208d\u208e"
    "\u2208\u220b\u2209\u220c\u220a\u220d\u2215\u29f5\u221f\u2bfe\u2220\u29a3\u2221\u299b\u2222\u29a0\u2224"
    "\u2aee\u223c\u223d\u2243\u22cd\u2245\u224c\u2252\u2253\u2254\u2255\u2264\u2265\u2266\u2267\u2268\u2269"
    "\u226a\u226b\u226e\u226f\u2270\u2271\u2272\u2273\u2274\u2275\u2276\u2277\u2278\u2279\u227a\u227b\u227c"
    "\u227d\u227e\u227f\u2280\u2281\u2282\u2283\u2284\u2285\u2286\u2287\u2288\u2289\u228a\u228b\u228f\u2290"
    "\u2291\u2292\u2298\u29b8\u22a2\u22a3\u22a6\u2ade\u22a8\u2ae4\u22a9\u2ae3\u22ab\u2ae5\u22b0\u22b1\u22b2"
    "\u22b3\u22b4\u22b5\u22b6\u22b7\u22b8\u27dc\u22c9\u22ca\u22cb\u22cc\u22d0\u22d1\u22d6\u22d7\u22d8\u22d9"
    "\u22da\u22db\u22dc\u22dd\u22de\u22df\u22e0\u22e1\u22e2\u22e3\u22e4\u22e5\u22e6\u22e7\u22e8\u22e9\u22ea"
    "\u22eb\u22ec\u22ed\u22f0\u22f1\u22f2\u22fa\u22f3\u22fb\u22f4\u22fc\u22f6\u22fd\u22f7\u22fe\u2308\u2309"
    "\u230a\u230b\u2329\u232a\u2768\u2769\u276a\u276b\u276c\u276d\u276e\u276f\u2770\u2771\u2772\u2773\u2774"
    "\u2775\u27c3\u27c4\u27c5\u27c6\u27c8\u27c9\u27cb\u27cd\u27d5\u27d6\u27dd\u27de\u27e2\u27e3\u27e4\u27e5"
    "\u27e6\u27e7\u27e8\u27e9\u27ea\u27eb\u27ec\u27ed\u27ee\u27ef\u2983\u2984\u2985\u2986\u2987\u2988\u2989"
    "\u298a\u298b\u298c\u298d\u2990\u298e\u298f\u2991\u2992\u2993\u2994\u2995\u2996\u2997\u2998\u29a4\u29a5"
    "\u29a8\u29a9\u29aa\u29ab\u29ac\u29ad\u29ae\u29af\u29c0\u29c1\u29c4\u29c5\u29cf\u29d0\u29d1\u29d2\u29d4"
    "\u29d5\u29d8\u29d9\u29da\u29db\u29e8\u29e9\u29f8\u29f9\u29fc\u29fd\u2a2b\u2a2c\u2a2d\u2a2e\u2a34\u2a35"
    "\u2a3c\u2a3d\u2a64\u2a65\u2a79\u2a7a\u2a7b\u2a7c\u2a7d\u2a7e\u2a7f\u2a80\u2a81\u2a82\u2a83\u2a84\u2a85"
    "\u2a86\u2a87\u2a88\u2a89\u2a8a\u2a8b\u2a8c\u2a8d\u2a8e\u2a8f\u2a90\u2a91\u2a92\u2a93\u2a94\u2a95\u2a96"
    "\u2a97\u2a98\u2a99\u2a9a\u2a9b\u2a9c\u2a9d\u2a9e\u2a9f\u2aa0\u2aa1\u2aa2\u2aa6\u2aa7\u2aa8\u2aa9\u2aaa"
    "\u2aab\u2aac\u2aad\u2aaf\u2ab0\u2ab1\u2ab2\u2ab3\u2ab4\u2ab5\u2ab6\u2ab7\u2ab8\u2ab9\u2aba\u2abb\u2abc"
    "\u2abd\u2abe\u2abf\u2ac0\u2ac1\u2ac2\u2ac3\u2ac4\u2ac5\u2ac6\u2ac7\u2ac8\u2ac9\u2aca\u2acb\u2acc\u2acd"
    "\u2ace\u2acf\u2ad0\u2ad1\u2ad2\u2ad3\u2ad4\u2ad5\u2ad6\u2aec\u2aed\u2af7\u2af8\u2af9\u2afa\u2e02\u2e03"
    "\u2e04\u2e05\u2e09\u2e0a\u2e0c\u2e0d\u2e1c\u2e1d\u2e20\u2e21\u2e22\u2e23\u2e24\u2e25\u2e26\u2e27\u2e28"
    "\u2e29\u2e55\u2e56\u2e57\u2e58\u2e59\u2e5a\u2e5b\u2e5c\u3008\u3009\u300a\u300b\u300c\u300d\u300e\u300f"
    "\u3010\u3011\u3014\u3015\u3016\u3017\u3018\u3019\u301a\u301b\ufe59\ufe5a\ufe5b\ufe5c\ufe5d\ufe5e\ufe64"
    "\ufe65\uff08\uff09\uff1c\uff1e\uff3b\uff3d\uff5b\uff5d\uff5f\uff60\uff62\uff63")
_OPEN = (
    "([{\u0f3a\u0f3c\u169b\u2045\u207d\u208d\u2308\u230a\u2329\u2768\u276a\u276c\u276e\u2770\u2772\u2774"
    "\u27c5\u27e6\u27e8\u27ea\u27ec\u27ee\u2983\u2985\u2987\u2989\u298b\u298d\u298f\u2991\u2993\u2995\u2997"
    "\u29d8\u29da\u29fc\u2e22\u2e24\u2e26\u2e28\u2e55\u2e57\u2e59\u2e5b\u3008\u300a\u300c\u300e\u3010\u3014"
    "\u3016\u3018\u301a\ufe59\ufe5b\ufe5d\uff08\uff3b\uff5b\uff5f\uff62")

MIRROR = {}
for _a, _b in zip(_MIRROR[::2], _MIRROR[1::2]):
    MIRROR[_a], MIRROR[_b] = _b, _a
PAIR = {}       # bracket -> (is it the opening one, what both of a pair have in common)
for _a in _OPEN:
    _k = unicodedata.normalize("NFKD", _a)
    PAIR[_a], PAIR[MIRROR[_a]] = (True, _k), (False, _k)

_SKIP = {"BN", "LRE", "RLE", "LRO", "RLO", "PDF", "LRI", "RLI", "FSI", "PDI"}
_NEUTRAL = {"B", "S", "WS", "ON"}
_CLASS: dict[str, str] = {}


def _class(c: str) -> str:
    t = _CLASS.get(c)
    if t is None:
        t = unicodedata.bidirectional(c)
        if not t:                      # not assigned in this Python's Unicode: the block's default
            o = ord(c)
            t = "AL" if 0x600 <= o <= 0x7BF or 0x860 <= o <= 0x8FF or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF else \
                "R" if 0x590 <= o <= 0x5FF or 0x7C0 <= o <= 0x85F or 0xFB1D <= o <= 0xFB4F else "L"
        _CLASS[c] = t
    return t


def _brackets(chars: list[str], t: list[str]) -> list[tuple[int, int]]:
    """BD16: the pairs, by the place of the opening bracket."""
    stack, pairs = [], []
    for i, c in enumerate(chars):
        if t[i] != "ON" or c not in PAIR:
            continue
        opening, kind = PAIR[c]
        if opening:
            if len(stack) == 63:
                return []
            stack.append((kind, i))
        else:
            for k in range(len(stack) - 1, -1, -1):
                if stack[k][0] == kind:
                    pairs.append((stack[k][1], i))
                    del stack[k:]
                    break
    return sorted(pairs)


def levels(s: str) -> list[int]:
    """The level of each character in a right-to-left paragraph (odd: right to left), for a writer that places the
    letters itself."""
    first = [_class(c) for c in s]
    at = [i for i, t in enumerate(first) if t not in _SKIP]
    chars, t = [s[i] for i in at], [first[i] for i in at]
    n = len(t)
    # W1: a mark is what it stands on
    for i in range(n):
        if t[i] == "NSM":
            t[i] = t[i - 1] if i else "R"
    # W2, W3: digits after an Arabic letter are Arabic numbers; Arabic letters are right to left
    strong = "R"
    for i in range(n):
        if t[i] in ("L", "R", "AL"):
            strong = t[i]
        elif t[i] == "EN" and strong == "AL":
            t[i] = "AN"
    t = ["R" if x == "AL" else x for x in t]
    # W4: one separator between two numbers of a kind belongs to them
    for i in range(1, n - 1):
        if t[i - 1] == t[i + 1] and (t[i] == "ES" and t[i - 1] == "EN" or t[i] == "CS" and t[i - 1] in ("EN", "AN")):
            t[i] = t[i - 1]
    # W5: percent and currency signs beside a European number belong to it
    i = 0
    while i < n:
        if t[i] == "ET":
            j = i
            while j < n and t[j] == "ET":
                j += 1
            if i and t[i - 1] == "EN" or j < n and t[j] == "EN":
                t[i:j] = ["EN"] * (j - i)
            i = j
        else:
            i += 1
    # W6, W7
    t = ["ON" if x in ("ES", "ET", "CS") else x for x in t]
    strong = "R"
    for i in range(n):
        if t[i] in ("L", "R"):
            strong = t[i]
        elif t[i] == "EN" and strong == "L":
            t[i] = "L"
    # N0: a pair of brackets goes the way of what it holds
    side = lambda x: "L" if x == "L" else "R" if x in ("R", "EN", "AN") else None     # noqa: E731
    for a, b in _brackets(chars, t):
        inside = {side(x) for x in t[a + 1:b]}
        if "R" in inside:
            way = "R"
        elif "L" in inside:
            way = next((side(x) for x in reversed(t[:a]) if side(x)), "R")
        else:
            continue
        for k in (a, b):
            t[k] = way
            k += 1
            while k < n and first[at[k]] == "NSM":       # marks on a bracket go with it
                t[k] = way; k += 1
    # N1, N2: what stands between goes with its two sides if they agree, else with the paragraph
    i = 0
    while i < n:
        if t[i] in _NEUTRAL:
            j = i
            while j < n and t[j] in _NEUTRAL:
                j += 1
            left, right = side(t[i - 1]) if i else "R", side(t[j]) if j < n else "R"
            t[i:j] = [left if left == right else "R"] * (j - i)
            i = j
        else:
            i += 1
    # I2, and what was set aside takes the level before it
    out, last, k = [], 1, 0
    for i in range(len(s)):
        if k < n and at[k] == i:
            last = 1 if t[k] == "R" else 2; k += 1
        out.append(last)
    # L1: white space at the end of the line, and before a tab, is the paragraph's
    back = True
    for i in range(len(s) - 1, -1, -1):
        if first[i] in ("B", "S"):
            back = True
        elif first[i] != "WS" and first[i] not in _SKIP:
            back = False
        if back:
            out[i] = 1
    return out


def _reorder(s: str) -> str:
    """Mirror what is right to left, and turn the runs round. No shaping: the characters stay the abstract letters the
    alphabet holds. A vowel mark stays after its letter in visual order too."""
    if not s:
        return s
    lv = levels(s)
    seq = [MIRROR.get(c, c) if l % 2 else c for c, l in zip(s, lv)]
    n = len(seq)
    # a letter with its marks (and a half-space among them) is turned round first, so that it comes out as it went in
    i = n - 1
    while i >= 0:
        if lv[i] % 2 and _class(s[i]) == "NSM":
            end = i
            i -= 1
            while i >= 0 and lv[i] == lv[end] and (_class(s[i]) == "NSM" or _class(s[i]) in _SKIP):
                i -= 1
            if i < 0 or lv[i] != lv[end]:
                i += 1
            seq[i:end + 1] = seq[i:end + 1][::-1]
        i -= 1
    for level in range(max(lv), 0, -1):
        i = 0
        while i < n:
            if lv[i] >= level:
                j = i
                while j < n and lv[j] >= level:
                    j += 1
                seq[i:j] = seq[i:j][::-1]
                i = j
            else:
                i += 1
    return "".join(seq)


def to_visual(logical: str) -> str:
    """The left-to-right sequence of characters a crop of this right-to-left line shows."""
    return _reorder(logical)


def to_logical(visual: str) -> str:
    return _reorder(visual)


def _rtl(c: str) -> bool:
    """A right-to-left letter (bidi class R or AL). Persian and Arabic-Indic digits and signs are numbers to the UBA."""
    return unicodedata.bidirectional(c) in ("R", "AL")


def reading(visual: str) -> str:
    """A CTC reading in logical order. A line with a right-to-left letter goes through the UBA as a right-to-left
    paragraph; a line with none (a phone number alone, an IBAN, a Latin name) keeps the order the crop shows, because
    forced right to left a form's ۰۹۱ ۲۳۴۵۶۷۸۹ comes out ۲۳۴۵۶۷۸۹ ۰۹۱: which order the author meant cannot be seen in
    the crop, so the reading keeps what is printed rather than guess."""
    return _reorder(visual) if any(_rtl(c) for c in visual) else visual

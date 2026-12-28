"""Words Khatkhan cannot read, drawn beside Persian in a few training lines, with alphabet.UNK in the label.

k1 never saw another script and read what it found as the nearest Persian or Latin it knew: Russian came out as sure
Latin (6 of 24 lines unflagged), and Latin with transliteration marks (ā ḥ ṣ ʿ) as plain Latin with the marks dropped
(30 of 30 unflagged; bench/foreign.py, 2026-11-26). Khatkhan is not meant to read these, only to say it cannot, so the
label gives one UNK per word of another script, and one UNK per marked Latin letter (the plain letters stay: an
academic page's "Abū ʿAlī" reads "Ab� �Al�", and the line is flagged).

The words are random letters of each script: what they say does not matter, only that they are not Persian. The
fonts are open (generator/fetch.py FOREIGN); bench/foreign.py tests with the computer's own fonts, which no training
line is drawn in.
"""
from __future__ import annotations

from khatkhan.alphabet import UNK


def _chars(*ranges) -> str:
    return "".join(chr(c) for a, b in ranges for c in range(a, b + 1))


CYR = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
SCRIPTS = {   # name: (letters, font file prefixes, has spaces between words)
    "cyrillic": (CYR + CYR.upper(), ("NotoSans[", "NotoSerif[", "PT_Serif"), True),
    "greek": ("αβγδεζηθικλμνξοπρστυφχψωάέήίόύώ" + "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ", ("NotoSans[", "NotoSerif["), True),
    "hebrew": (_chars((0x05D0, 0x05EA)), ("NotoSansHebrew",), True),
    "devanagari": (_chars((0x0915, 0x0939)), ("NotoSansDevanagari",), True),
    "thai": (_chars((0x0E01, 0x0E2E)), ("NotoSansThai",), False),
    "armenian": (_chars((0x0561, 0x0586)), ("NotoSansArmenian",), True),
    "georgian": (_chars((0x10D0, 0x10F0)), ("NotoSansGeorgian",), True),
    "chinese": (_chars((0x4E00, 0x9FA5)), ("NotoSansSC",), False),
    "japanese": (_chars((0x3041, 0x3093), (0x30A1, 0x30F3), (0x4E00, 0x6FFF)), ("NotoSansJP",), False),
    "korean": (_chars((0xAC00, 0xD7A3)), ("NotoSansKR",), True),
}
# Cyrillic first: it is the script k1 passed as sure Latin. Transliterated Latin is the case most likely on a Persian
# academic page.
WEIGHTS = {"translit": 30, "cyrillic": 20, "greek": 8, "hebrew": 8, "devanagari": 6, "thai": 4, "armenian": 4,
           "georgian": 4, "chinese": 8, "japanese": 4, "korean": 4}
MARKED = {"a": "āâáàä", "i": "īîíï", "u": "ūûúü", "e": "ēéèê", "o": "ōôóö", "h": "ḥḫ", "s": "ṣšś", "t": "ṭ", "z": "ẓž",
          "d": "ḍḏ", "g": "ġ", "c": "çč", "n": "ñ", "A": "ĀÁ", "I": "Ī", "U": "Ū", "S": "ṢŠ", "H": "Ḥ", "Z": "Ẓ"}
AYN = "ʿʾ"


def _translit(rng, latin: list[str]) -> tuple[str, str]:
    """(drawn, label) for 1-3 Latin words with marked letters; every marked letter or ayn is UNK in the label."""
    drawn, label = [], []
    for _ in range(rng.choice([1, 1, 2, 2, 3])):
        w = list(rng.choice(latin))
        idx = [i for i, c in enumerate(w) if c in MARKED]
        for i in rng.sample(idx, k=min(len(idx), rng.randint(1, 2))):
            w[i] = rng.choice(MARKED[w[i]])
        d = "".join(w)
        if rng.random() < 0.3:
            d = rng.choice(AYN) + d if rng.random() < 0.6 else d + rng.choice(AYN)
        drawn.append(d)
        label.append("".join(c if c.isascii() else UNK for c in d))
    return " ".join(drawn), " ".join(label)


def phrase(rng, fonts: list, latin: list[str]):
    """(drawn text, visual label, font, script name) or None when no font has the letters."""
    name = rng.choices(list(WEIGHTS), list(WEIGHTS.values()))[0]
    if name == "translit":
        drawn, label = _translit(rng, latin)
        prefixes = SCRIPTS["cyrillic"][1]
    else:
        letters, prefixes, spaced = SCRIPTS[name]
        if spaced:
            words = ["".join(rng.choice(letters) for _ in range(rng.randint(2, 9))) for _ in range(rng.randint(1, 4))]
        else:
            words = ["".join(rng.choice(letters) for _ in range(rng.randint(2, 10)))]
        drawn, label = " ".join(words), " ".join(UNK for _ in words)
    ok = [f for f in fonts if f.name.startswith(prefixes) and set(drawn) - {" "} <= f.cmap]
    if not ok:
        return None
    return drawn, label, rng.choice(ok), name

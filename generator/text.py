"""Text normalisation, digits, and Wikipedia pieces: what every generated label goes through.

Labels are folded only where the glyph cannot tell two characters apart: Arabic ي ى ك become Persian ی ک (in the
middle of a word ي and ی are the same glyph, so asking the reader to tell them apart would be asking it to guess).
ZWNJ (U+200C) is kept: it changes the letter shapes on either side, and the alphabet has a class for it.
"""
from __future__ import annotations

import re
import unicodedata

FA_DIG = "۰۱۲۳۴۵۶۷۸۹"
AR_DIG = "٠١٢٣٤٥٦٧٨٩"
ZWNJ = "‌"
ARABIC_ONLY = set("يكى")
FOLD = {ord("ي"): "ی", ord("ى"): "ی", ord("ك"): "ک", 0x200D: None, 0x200E: None, 0x200F: None, 0x200B: None,
        0x00A0: " ", 0x202A: None, 0x202B: None, 0x202C: None, 0x202D: None, 0x202E: None, 0xFEFF: None}
EAST = "[۰-۹٠-٩]"


def clean(s: str) -> str:
    """NFC, Arabic presentation forms folded (NFKC on those blocks only), yeh and kaf folded, spaces collapsed."""
    s = unicodedata.normalize("NFC", s)
    s = "".join(unicodedata.normalize("NFKC", c) if 0xFB50 <= ord(c) <= 0xFEFC else c for c in s)
    return re.sub(r"\s+", " ", s.translate(FOLD)).strip()


def assert_persian(t: str):
    if ARABIC_ONLY & set(t):
        raise AssertionError(f"Arabic yeh or kaf in a Persian or Dari label: {t!r}")


def digits(s: str, kind: str) -> str:
    """0-9 in s as Persian ('fa') or Arabic-Indic ('ar') digits, or left Latin ('en')."""
    if kind == "en":
        return s
    t = FA_DIG if kind == "fa" else AR_DIG
    return eastern_separators(re.sub(r"[0-9]", lambda m: t[int(m.group())], s))


def eastern_separators(s: str) -> str:
    """Between Persian or Arabic-Indic digits a Latin '.' becomes the momayyez '٫' (dates take '/').

    An early run (2026-10-22) learnt the opposite: its generator wrote decimals and German-style dates with a Latin
    full stop between Persian digits, and in many Persian fonts the zero ۰ *is* a dot. By step 12,000 it read ۱۴۰۵
    as ۱۴.۵ on 6 of 65 clean-page numbers (step 4,000: 0). But print does use the full stop there, more than ٫
    (2026-12-23), so generator/lines.py draws a share of these points as a full stop again, with as many
    look-alike zeros beside them (fields.decimal)."""
    s = re.sub(rf"(?<={EAST})\.(?={EAST}{{2}}\.)", "/", s)            # dd.mm.yyyy -> dd/mm/yyyy
    s = re.sub(rf"(?<={EAST}/{EAST}{EAST})\.(?={EAST})", "/", s)
    return re.sub(rf"(?<={EAST})\.(?={EAST})", "٫", s)


def zwnj_variant(rng, t: str) -> str:
    """Writers differ: a half-space, a full space, or nothing. The label follows what is printed."""
    f = rng.random()
    if f < 0.15:
        return t.replace(ZWNJ, " ")
    if f < 0.22:
        return t.replace(ZWNJ, "")
    return t


def latinish(v: str) -> bool:
    return bool(re.search(r"[A-Za-z@]", v))


def wiki_sentences(path, limit: int, rng) -> list[str]:
    """Prose sentences from a Wikipedia parquet shard (HF wikimedia/wikipedia, CC BY-SA 4.0), shuffled."""
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["text"]).column("text")
    idx = list(range(len(t)))
    rng.shuffle(idx)
    seen, out = set(), []
    for i in idx:
        for para in t[i].as_py().split("\n"):
            para = clean(para)
            if len(para) < 20 or re.search(r"[|{}=<>\[\]]", para):     # markup leftovers
                continue
            if sum("؀" <= c <= "ۿ" for c in para) < 0.6 * len(para.replace(" ", "")):
                continue
            for s in re.split(r"(?<=[.!?؟])\s+", para):
                # village stubs repeat one template thousands of times: keep a sentence shape once
                key = re.sub(r"[\d۰-۹]+", "0", " ".join(s.split()[-6:]))
                if key in seen:
                    continue
                seen.add(key)
                out.append(s)
        if len(out) >= limit:
            break
    return out


def pieces(sentence: str, rng, lo: int = 1, hi: int = 13):
    """A sentence cut into line-sized pieces at word boundaries, as a column wraps it."""
    w = sentence.split()
    i = 0
    while i < len(w):
        n = rng.randint(lo, hi)
        yield " ".join(w[i:i + n])
        i += n

"""FONTS.md: every font file the generator may read, its licence as read at fetch time, its split, and whether it is
used (all Persian letters and digits, weight at least 300) and how it draws the Persian zero.

    python -m generator.fonts_table     # after python -m generator.fetch --fonts; it writes FONTS.md anew
"""
from __future__ import annotations

import json
from pathlib import Path

from generator import fonts as FT
from khatkhan import paths

NASKH = ("Amiri", "Scheherazade", "NotoNaskh", "Markazi", "Lateef", "Harmattan", "Parastoo", "Gandom", "Nahid", "Behdad", "Mirza")
DISPLAY = FT.RARE + ("ElMessiri", "Alexandria")
OUT = Path(__file__).resolve().parents[1] / "FONTS.md"


def main():
    fetched = json.loads(paths.sub("fonts", "fetched.json").read_text(encoding="utf-8"))
    rows = []
    for split in ("train", "test", "foreign"):
        used = {f.path for f in (FT.load_foreign() if split == "foreign" else FT.load(split))}
        for p in sorted(FT.folder(split).glob("*.ttf")):
            meta = fetched.get(p.name)
            if meta is None:
                raise SystemExit(f"{p.name} is not in fonts/fetched.json: its licence is unknown, and this list is of fonts whose licence was looked up")
            f = FT.Font(p)
            fam = meta["family"]
            style = "other script" if split == "foreign" else \
                "naskh" if p.stem.startswith(NASKH) else ("display" if p.stem.startswith(DISPLAY) else "sans/kufi")
            kind, ref = meta["source"].split(":", 1)
            src = f"github.com/google/fonts/tree/main/ofl/{ref}" if kind == "gf" else \
                f"macOS system font {ref}" if kind == "macos" else f"github.com/{ref}"
            rows.append((split, fam, p.name, style, "-" if split == "foreign" else "ring" if f.ring_zero else "dot",
                         "yes" if str(p) in used else "no (letters or weight < 300)", meta["licence"].replace("owner-allowed", "not open"), src))      # the word of lists fetched before 2026-12-27
    n = {s: sum(r[0] == s and r[5] == "yes" for r in rows) for s in ("train", "test", "foreign")}
    out = ["# Fonts", "",
           "The fonts Khatkhan was trained and tested with, written by `python -m generator.fonts_table`. `python -m generator.fetch`",
           "gets the open ones and reads each licence at the source. The `not open` ones (the IR standard fonts, the old B-fonts,",
           "FarsiWeb's, and macOS's Arabic-script fonts) are not open, or not clearly so: they were used for training and testing",
           "only (decided 2026-11-27), are never committed or published, and `generator.fetch` does not get them. A font of your",
           "own goes into `KHATKHAN_DATA/fonts/train`. `train` fonts are the only ones",
           "training lines are drawn in; `test` fonts are held out (official-letter look-alikes no training line sees)",
           "and are used to test only. `foreign` fonts draw only words in other scripts beside Persian, labelled as",
           "unreadable (�), so the reader learns to flag them. No font file is in this repository.", "",
           f"Train: {n['train']} files used; test: {n['test']} files used; foreign: {n['foreign']}.", "",
           "| split | family | file | style | Persian zero | used | licence | source |", "|---|---|---|---|---|---|---|---|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(OUT, f"train {n['train']}, test {n['test']}, foreign {n['foreign']}")


if __name__ == "__main__":
    main()

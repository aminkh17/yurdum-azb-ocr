"""Your own line pictures and what each says, made into training lines for train.train.

    python -m generator.own FOLDER LIST.tsv NAME [--check 0.1] [--trim] [--replace]

FOLDER holds one picture for each line of print. LIST.tsv is a UTF-8 text file with one row for each picture: the file's
name in FOLDER, a tab, and the text as printed, in the order it is typed. No heading, no quotes.

Written into KHATKHAN_DATA:
  own/NAME.pkl                training lines: train.train --real SHARE --real-dir own takes every NAME in own/
  own/NAME.report.tsv         every row that was dropped and why, and every text that was changed, before and after
  own-check/NAME/set.jsonl    the lines set aside (--check, a share of the texts), with their pictures: training never
                              reads this folder, python -m bench.lines does. Rows with the same text stay on one side.
                              --check 1 sets everything aside: a book or font kept out whole is the harder test.

Each line goes through what the real book lines go through (generator/realbooks.py): the text through generator.text.clean
(Arabic yeh and kaf become the Persian letters, invisible marks go, spaces are collapsed) and into visual order, the
picture to 48 px height. Nothing else is changed. A row is dropped when its picture or text is missing, when it holds a character the
reader has no class for, when the picture is under 14 px high, too wide (over 30 times its height: the reader cuts such
lines in two) or too narrow for its letters, or when the text is part of an evaluation set (generator.lines.Exclude).

Cut the pictures as the line finder does, close around the ink. --trim does it for loosely cut ones, by the rule the
reader uses for a single line picture. A raised footnote number is written as a plain number where it stands («کتاب۱»).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from khatkhan import alphabet, bidi, paths

MIN_HIGH = 14       # as generator/realbooks.py's "small"
LOOSE = 0.6         # ink under this share of the height: of 1,500 real book lines cut by the line finder 1 in 100 is under 0.83


def rows(path: Path):
    """(row number, file name, text or None) of each row that is not empty."""
    try:
        t = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        raise SystemExit(f"{path} is not UTF-8 text (byte {e.start}): save it as UTF-8")
    for n, l in enumerate(t.split("\n"), 1):
        l = l.rstrip("\r")
        if l.strip():
            name, tab, text = l.partition("\t")
            yield n, name.strip(), text if tab else None


def picture(f: Path):
    """The picture as BGR. A see-through background becomes paper: OpenCV alone would make it black."""
    b = np.fromfile(f, np.uint8)        # not imread, which cannot open Persian file names on Windows
    if not len(b):
        return None
    raw = cv2.imdecode(b, cv2.IMREAD_UNCHANGED)
    if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.dtype == np.uint8:
        a = raw[:, :, 3:].astype(np.float32) / 255
        return np.rint(raw[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    return cv2.imdecode(b, cv2.IMREAD_COLOR)


def steps_needed(y: list[int]) -> int:
    """The reader gives at most one letter a step and needs a step between two alike."""
    return len(y) + sum(a == b for a, b in zip(y, y[1:]))


def look(folder: Path, name: str, text: str | None, idx: dict, ex, trim: bool):
    """(why the row is dropped or None, picture, label)"""
    from generator.generate import MAX_ASPECT
    from generator.text import clean
    from khatkhan.reader import ink_crop
    if text is None:
        return "no tab between file name and text", None, ""
    f, label = folder / name, clean(text)
    if not name or not f.is_file():
        return "no such file", None, label
    if not label:
        return "no text", None, label
    im = picture(f)
    if im is None:
        return "not a picture", None, label
    odd = sorted({c for c in label if c not in idx})
    if odd:
        return "outside the alphabet: " + " ".join(f"{c} (U+{ord(c):04X})" for c in odd), im, label
    if ex.bad(label):
        return "text of an evaluation set", im, label
    if trim:
        im = ink_crop(im)
    h, w = im.shape[:2]
    if h < MIN_HIGH:
        return f"under {MIN_HIGH} px high", im, label
    if w / h > MAX_ASPECT:
        return f"over {MAX_ASPECT:.0f} times as wide as high", im, label
    need, room = steps_needed(alphabet.encode(bidi.to_visual(label), idx)), lambda p: math.ceil(48 * p.shape[1] / p.shape[0] / 8)
    if need > room(im):
        # a wide empty edge makes the letters small at 48 px: then the cut is at fault and not the print
        return "too narrow for its letters" + ("" if trim or need > room(ink_crop(im)) else ", but not with --trim"), im, label
    return None, im, label


def build(folder: Path, listing: Path, name: str, check: float, trim: bool, replace: bool, seed: int) -> Counter:
    from generator.lines import Exclude
    from generator.render import _to48
    from khatkhan.reader import ink_crop
    for p, what in ((folder, "folder"), (listing, "list")):
        if not p.exists():
            raise SystemExit(f"no {what} {p}")
    taught, aside = paths.sub("own", f"{name}.pkl"), paths.sub("own-check", name)
    report = taught.with_suffix(".report.tsv")
    old = [p for p in (taught, report, aside) if p.exists()]
    if old and not replace:
        raise SystemExit(f"{old[0]} is there already: take another NAME, or --replace")
    _, idx = alphabet.load()
    ex, c, notes, kept = Exclude.load(), Counter(), [], []
    for n, file, text in rows(listing):
        c["rows"] += 1
        why, im, label = look(folder, file, text, idx, ex, trim)
        if why:
            c["dropped"] += 1; c["  " + why.split(":")[0]] += 1
            notes.append((n, file, "dropped", why, text or "", "")); continue
        if label != text:
            what = "spaces only" if label.split() == text.split() else "letters"
            c["changed: " + what] += 1; notes.append((n, file, "changed", what, text, label))
        if not trim and ink_crop(im).shape[0] < LOOSE * im.shape[0]:
            c["loosely cut"] += 1; notes.append((n, file, "kept", "loosely cut", text, label))
        ok, jpg = cv2.imencode(".jpg", _to48(im), [cv2.IMWRITE_JPEG_QUALITY, 93])
        kept.append((file, label, jpg.tobytes()))
    # by text and not by row: the same words on both sides would make the check easier than it is
    texts = sorted({k[1] for k in kept})
    out = set(random.Random(seed).sample(texts, min(len(texts), math.ceil(check * len(texts)))))
    for p in old:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    taught.parent.mkdir(parents=True, exist_ok=True)
    part = taught.with_suffix(".pkl.part")
    with open(part, "wb") as fd:
        for file, label, jpg in kept:
            if label not in out:
                pickle.dump((jpg, bidi.to_visual(label), label, file), fd); c["training lines"] += 1
    part.rename(taught) if c["training lines"] else part.unlink()
    if out:
        aside.mkdir(parents=True)
        with open(aside / "set.jsonl", "w", encoding="utf-8") as fd:
            for file, label, _ in kept:
                if label in out:
                    png = f"{c['set aside']:05d}.png"; c["set aside"] += 1
                    cv2.imencode(".png", picture(folder / file))[1].tofile(aside / png)
                    fd.write(json.dumps(dict(image=png, text=label, line=file), ensure_ascii=False) + "\n")
    cell = lambda x: str(x).replace("\t", " ")  # noqa: E731
    report.write_text("row\tfile\twhat\twhy\ttext given\tlabel used\n" + "".join("\t".join(map(cell, r)) + "\n" for r in notes), encoding="utf-8")
    for k in ("rows", "dropped", *sorted(k for k in c if k.startswith("  ")), *sorted(k for k in c if k.startswith("changed")), "loosely cut",
              "training lines", "set aside"):
        if c[k] or not k.startswith(("  ", "changed", "loosely")):
            print(f"{k:42} {c[k]:7}")
    for what in ("dropped", "changed"):
        for r in [r for r in notes if r[2] == what][:5]:
            print(f"  row {r[0]} {r[1]}: {what}, {r[3]}" + (f": {r[4]!r} -> {r[5]!r}" if what == "changed" else ""))
    if c["loosely cut"]:
        print("loosely cut pictures teach the reader little: cut them close around the ink, or run again with --trim")
    print("every dropped and changed row:", report)
    if c["training lines"]:
        print("training lines:", taught)
    if out:
        print("set aside:", aside / "set.jsonl")
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path); ap.add_argument("list", type=Path); ap.add_argument("name")
    ap.add_argument("--check", type=float, default=0.1, help="share of the texts set aside for checking (default 0.1; 0: none, 1: all)")
    ap.add_argument("--trim", action="store_true", help="cut each picture to its ink first")
    ap.add_argument("--replace", action="store_true", help="replace what an earlier run wrote under NAME")
    ap.add_argument("--seed", type=int, default=1, help="which texts are set aside")
    a = ap.parse_args()
    if not 0 <= a.check <= 1:
        ap.error("--check is a share between 0 and 1")
    if not a.name or Path(a.name).name != a.name or a.name.startswith("."):
        ap.error("NAME is a plain name, not a path")
    c = build(a.folder, a.list, a.name, a.check, a.trim, a.replace, a.seed)
    raise SystemExit(0 if c["training lines"] + c["set aside"] else 1)


if __name__ == "__main__":
    main()

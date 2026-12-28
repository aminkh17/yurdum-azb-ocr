"""Is any evaluation text in the packed training lines? Asked of every set, just before a training machine gets them.

The evaluation filter (generator.lines.Exclude) runs when lines are packed. A book held out *later* stays in the sets
packed before: real/ kept 706 lines of a book matched on 2026-11-28 and held out on 2026-12-11, and k5c trained on
them. So the filter runs again here over what is already packed, built fresh from its sources, never from
built.pkl, whose own age is the second thing checked.

Text alone misses short lines (the filter needs four words in a row) and lines whose print and typed edition differ.
Lines known by their id to be from a held-out text are listed in KHATKHAN_DATA/exclude/held_lines.json ({"set": [ids]}).

    python -m generator.packed check [FOLDER ...]      # default: real-clean agreed-clean-2; exit 1 if any
    python -m generator.packed clean agreed agreed-clean      # a copy of a set without those lines; the old set stays
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter

from generator.lines import Exclude
from khatkhan import paths

SETS = ("real-clean", "agreed-clean-2")


def records(path):
    """(record, label, id) of each packed line. The three kinds of file differ: scans hold lists of lines, the others
    one record after another; a scan line's own text may only exist in its visual order."""
    from khatkhan import bidi
    with open(path, "rb") as f:
        while True:
            try:
                r = pickle.load(f)
            except EOFError:
                return
            for x in (r if isinstance(r, list) else [r]):
                label = x[2] if len(x) > 2 and isinstance(x[2], str) else bidi.to_visual(x[1])
                yield x, label, x[3] if len(x) == 4 else None


def files(folder: str) -> list:
    d = paths.sub(folder)
    return sorted(f for f in d.rglob("*.pkl") if "measure" not in f.relative_to(d).parts)


def held() -> dict[str, set]:
    p = paths.sub("exclude", "held_lines.json")
    return {k: set(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()} if p.exists() else {}


def built_is_current(ex: Exclude) -> bool:
    old = Exclude.load()
    return all(getattr(old, k) == getattr(ex, k) for k in ("grams", "units", "short"))


def check(folders) -> int:
    ex, ids, wrong = Exclude(Exclude.sources()), held(), 0
    if not built_is_current(ex):
        print("built.pkl is older than its sources: python -m generator.lines exclude")
        wrong += 1
    for folder in folders:
        fs = files(folder)
        if not fs:
            print(f"{folder}: no packed lines there"); wrong += 1; continue
        c = Counter()
        for f in fs:
            n = Counter()
            for _, label, i in records(f):
                n["lines"] += 1
                n["bad"] += ex.bad(label) or i in ids.get(f.stem, ())
            if n["bad"]:
                print(f"  {folder}/{f.stem}: {n['bad']} of {n['lines']} lines are evaluation text")
            c += n
        print(f"{folder}: {c['lines']} lines, {c['bad']} evaluation text", flush=True)
        wrong += c["bad"]
    return wrong


def clean(src: str, dst: str):
    ex, ids = Exclude(Exclude.sources()), held()
    for f in files(src):
        out = paths.sub(dst, *f.relative_to(paths.sub(src)).parts)
        out.parent.mkdir(parents=True, exist_ok=True)
        part, c = out.with_suffix(".pkl.part"), Counter()
        with open(part, "wb") as fd:
            for r, label, i in records(f):
                if i in ids.get(f.stem, ()):
                    c["held line"] += 1
                elif ex.bad(label):
                    c["evaluation filter"] += 1
                else:
                    pickle.dump(r, fd); c["kept"] += 1
        part.rename(out)
        print(f.stem, dict(c))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        sys.exit(1 if check(sys.argv[2:] or SETS) else 0)
    elif len(sys.argv) == 4 and sys.argv[1] == "clean":
        clean(*sys.argv[2:])
    else:
        print(__doc__)

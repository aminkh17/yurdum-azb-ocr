"""Readers compared on single line images whose true text is known, such as the held-out Sur-e Esrafil
issues (6, 17 and 31: lines settled by volunteers or by agreeing readers; evaluation only).

    python -m bench.lines read SET.jsonl NAME MODEL [MODEL ...]   # SET.jsonl: {"image", "text", "line", ...} per line,
                                                                 # images relative to the file's folder
    python -m bench.lines table NAME MODEL [MODEL ...] [--by settled_by]      # MODEL: the folder's name

Such a SET.jsonl is also what generator.own sets aside of your own lines, and the labels.jsonl of generator.generate sample.

Each line is read whole by the model folder's reader (Reader.read_line, word model on as shipped) and scored by the
character error rate against its text, both normalised as in matching (no vowel marks, no half-spaces, Persian
letters and digits). Results go line by line to KHATKHAN_DATA/bench/lines/NAME/MODEL.jsonl; a rerun skips lines done.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

from generator.realbooks import _norm
from khatkhan import paths


def read(src: str, name: str, models: list[str]) -> None:
    from rapidfuzz.distance import Levenshtein
    from khatkhan.reader import Reader
    base = Path(src).parent
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    out = paths.sub("bench", "lines", name); out.mkdir(parents=True, exist_ok=True)
    for m in models:
        f = out / f"{Path(m).name}.jsonl"
        done = {json.loads(l)["line"] for l in open(f, encoding="utf-8")} if f.exists() else set()
        r = Reader(m, threads=2)
        with open(f, "a", encoding="utf-8") as fo:
            for row in rows:
                if row["line"] in done:
                    continue
                img = cv2.imread(str(base / row["image"]))
                if img is None:
                    continue
                got = r.read_line(img).text
                t, g = _norm(row["text"]), _norm(got)
                fo.write(json.dumps({"line": row["line"], "part": row.get("part"), "settled_by": row.get("settled_by"),
                                     "chars": len(t), "errors": Levenshtein.distance(g, t), "read": got,
                                     "truth": row["text"]}, ensure_ascii=False) + "\n")
                fo.flush()
        print(m, "done", flush=True)


def table(name: str, models: list[str], by: str | None = None) -> None:
    out = paths.sub("bench", "lines", name)
    res = {Path(m).name: {json.loads(l)["line"]: json.loads(l) for l in open(out / f"{Path(m).name}.jsonl", encoding="utf-8")}
           for m in models}
    common = set.intersection(*(set(v) for v in res.values()))
    groups = {"all": common}
    if by:
        for k in common:
            groups.setdefault(f"{by}={next(iter(res.values()))[k].get(by)}", set()).add(k)
    names = list(res)
    print("group".ljust(28) + "lines".rjust(7) + "".join(n.rjust(12) for n in names) + "   better/worse (2nd vs 1st)")
    for g, ks in groups.items():
        cer = [100 * sum(res[n][k]["errors"] for k in ks) / max(1, sum(res[n][k]["chars"] for k in ks)) for n in names]
        bw = ""
        if len(names) >= 2:
            a, b = res[names[0]], res[names[1]]
            bw = f"   {sum(b[k]['errors'] < a[k]['errors'] for k in ks)}/{sum(b[k]['errors'] > a[k]['errors'] for k in ks)}"
        print(g.ljust(28) + str(len(ks)).rjust(7) + "".join(f"{c:11.2f}%" for c in cer) + bw)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "read" and len(a) >= 4:
        read(a[1], a[2], a[3:])
    elif a and a[0] == "table" and len(a) >= 3:
        by = a[a.index("--by") + 1] if "--by" in a else None
        ms = [x for x in a[2:] if x not in ("--by", by)]
        table(a[1], ms, by)
    else:
        print(__doc__)

"""Lines of old print whose text several readers agree on, checked by a person on a sample, as training lines.

The first set is Sur-e Esrafil (1907-09): 10,887 lines where three AI models read the same letters with no
word flagged, outside the held-out issues 6, 17 and 31 and the held-out Wikisource issue. The author checked 300 at
random against the scan (2026-12-08): 286 right, 3 wrong, 10 unsure; the fixes, the edge-mark rule and the joined
word rule are applied before this step, by a script of the data folder. Labels follow the word that was set: lost
dots do not count, a missing or wrong whole letter is labelled as printed.

    python -m generator.agreed build TRAIN.jsonl IMAGE_ROOT NAME

writes KHATKHAN_DATA/agreed/NAME.pkl: one pickled (jpg, visual label, label, line id) per line, the line image scaled
to the reader's height. Lines whose text the evaluation filter knows, or with a letter outside the alphabet, are
left out and counted.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2

from khatkhan import alphabet, bidi, paths


def build(src: str, root: str, name: str) -> dict:
    from generator.lines import Exclude
    from generator.render import _to48
    ex = Exclude.load()
    _, idx = alphabet.load()
    out = paths.sub("agreed"); out.mkdir(parents=True, exist_ok=True)
    c = {"lines": 0, "kept": 0, "no image": 0, "excluded": 0, "alphabet": 0}
    tmp = out / f"{name}.pkl.part"
    with open(tmp, "wb") as fd:
        for l in open(src, encoding="utf-8"):
            r = json.loads(l); c["lines"] += 1
            label = " ".join(r["text"].split())
            im = cv2.imread(str(Path(root) / r["image"]), cv2.IMREAD_COLOR)
            if im is None:
                c["no image"] += 1; continue
            if ex.bad(label):
                c["excluded"] += 1; continue
            vis = bidi.to_visual(label)
            if any(ch not in idx for ch in vis):
                c["alphabet"] += 1; continue
            ok, jpg = cv2.imencode(".jpg", _to48(im), [cv2.IMWRITE_JPEG_QUALITY, 93])
            pickle.dump((jpg.tobytes(), vis, label, r["line"]), fd)
            c["kept"] += 1
    tmp.rename(out / f"{name}.pkl")
    (out / f"{name}.json").write_text(json.dumps(c, ensure_ascii=False, indent=1))
    return c


def load(path: Path) -> list:
    res = []
    with open(path, "rb") as f:
        while True:
            try:
                res.append(pickle.load(f))
            except EOFError:
                break
    return res


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "build":
        print(json.dumps(build(*sys.argv[2:]), ensure_ascii=False, indent=1))
    else:
        print(__doc__)

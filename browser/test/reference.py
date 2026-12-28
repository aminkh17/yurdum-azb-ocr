"""What the Python reader makes of some pages, for browser/test/compare.mjs to hold the JavaScript reader against.

    python browser/test/reference.py OUT MODEL_DIR [--opts JSON] [--pml N] [IMAGE ...]

Writes browser/test/data/OUT/ (not committed): per page its pixels as raw RGB (so both sides start from the same pixels,
not two image decoders), the detector's boxes, the lines read and, with tables on, the tables and each line's cell;
index.json lists the pages with the Reader's options, so compare.mjs reads them the same way. --opts are Reader keyword
arguments, e.g. '{"tables": true}'. --pml N: the first N printed pages of PersianML (bench/sets.py says where they go).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from bench import sets
from khatkhan.reader import DET_STRIP, Reader


def spans(s):
    return [list(x) for x in s]


def main() -> int:
    a = sys.argv[1:]
    if len(a) < 3:
        print(__doc__); return 2
    name, model, rest, opts, pages = a[0], a[1], a[2:], {}, []
    while rest:
        k = rest.pop(0)
        if k == "--opts":
            opts = json.loads(rest.pop(0))
        elif k == "--pml":
            pages += [(it["id"], it["src"]) for it, _ in zip(sets.items("persianml_printed"), range(int(rest.pop(0))))]
        else:
            pages.append((Path(k).stem, k))
    out = Path(__file__).parent / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    opts.setdefault("det_strip", list(DET_STRIP))      # lines found strip by strip, as the browser does
    r = Reader(model, **opts)
    for pid, src in pages:
        img = sets.load(src)
        h, w = img.shape[:2]
        (out / f"{pid}.rgb").write_bytes(np.ascontiguousarray(img[:, :, ::-1]).tobytes())
        quads, lines = r.detect(img), r.read_page(img)
        rec = dict(id=pid, w=w, h=h, quads=[q.tolist() for q in quads],
                   lines=[dict(box=l.box, quad=np.asarray(l.quad).tolist(), text=l.text, conf=l.conf, weakest_digit=l.weakest_digit,
                               unsure=spans(l.unsure), fixed=spans(l.fixed), nastaliq=l.nastaliq, bent=l.bent,
                               edition=l.edition, proposed=spans(l.proposed)) for l in lines],
                   edges=[None if e is None else float(e) for e in r.edges])
        if getattr(r, "rules", None) is not None:
            rec["ruled"] = dict(v=r.rules.v, h=r.rules.h, boxes=r.rules.boxes)
        if r.find_tables:
            rec["tables"] = [dict(box=t.box, n_rows=t.n_rows, n_cols=t.n_cols, ruled=t.ruled, quad=np.asarray(t.quad).tolist(),
                                  cells=[dict(row=c.row, col=c.col, row_span=c.row_span, col_span=c.col_span, box=c.box) for c in t.cells])
                             for t in r.tables]
            rec["cell_of"] = [list(c) if c else None for c in r.cell_of]
        (out / f"{pid}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        print(pid, w, h, len(quads), "boxes", len(lines), "lines", flush=True)
    (out / "index.json").write_text(json.dumps(dict(pages=[p for p, _ in pages], opts=opts)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

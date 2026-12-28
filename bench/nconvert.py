"""The Nastaliq reader wired into Reader: calibration, mixed pages, the page path timed, the converter.

    python -m bench.nconvert calib dev|test            # every line of bench/nreader.py's set read by the Nastaliq reader
                                                       # as Reader.read_nastaliq reads it, with and without the word model
    python -m bench.nconvert ctable dev|test [T ...]   # characters wrong by the reader's own score; what a bar T keeps
    python -m bench.nconvert mixed dev|test N          # N generated pages: ordinary lines with Nastaliq lines among them
    python -m bench.nconvert pages SET [SET ...]       # pages read with the option off and on in turn, layout included
    python -m bench.nconvert ptable SET [SET ...]      # what came out on the Nastaliq lines and the others; the time
    python -m bench.nconvert mem off|on [N]            # peak memory of a fresh process reading N mixed test pages

Pages: `mixed-dev` (IranNastaliq 2.001 lines, for tuning) and `mixed-test` (IranNastaliq 1.001, a version the reader
never saw: reported on), the ordinary lines in the 7 held-out test fonts; `persianml`
and the other page sets of bench/nastaliq.py (the finder's false alarms there are now read by the wrong reader). Readings in KHATKHAN_DATA/runs/2026-12-19-nastaliq-convert/, item by item; a restart skips what is
done. `--nreader NAME` first (E, F, ...: a folder in runs/2026-12-18-nastaliq-reader/models) reads with that Nastaliq reader
into calib-NAME/ and pages-NAME/, off and on both, so two readers are compared under the same code. Nothing from IranNastaliq is committed: its licence text says all rights reserved.
"""
from __future__ import annotations

import json
import random
import resource
import sys
import time

import cv2
import numpy as np

from bench.common import _quad, drawable, pct, rows, texts as plain_texts
from khatkhan import paths

RUN = "2026-12-19-nastaliq-convert"
THREADS = 4
NMODEL = ("runs", "2026-12-18-nastaliq-reader", "models", "E")
K5C = ("models", "khatkhan-k5c")


TAG = ""


def use(name):
    global NMODEL, TAG
    NMODEL, TAG = NMODEL[:-1] + (name,), "-" + name


def run_dir(*p):
    return paths.sub("runs", RUN, *p)


def counts(truth, text):
    from bench.nreader import counts as c
    return c(truth, text)


# ----------------------------------------------------------------------------------------------------------------
# Calibration: the Nastaliq reader's own score against the characters it gets wrong, line by line

def calib(name):
    from bench import sets as BS
    from bench import nreader as NR
    from khatkhan import reader as R
    out = run_dir("calib" + TAG, f"{name}.jsonl"); out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in rows(out)}
    r = R.Reader(paths.sub(*K5C), threads=THREADS, nastaliq_model=paths.sub(*NMODEL))
    words = r.words
    with open(out, "a", encoding="utf-8") as w:
        for it in NR.items(name):
            if it["id"] in done:
                continue
            img = BS.load(it["src"])
            row = dict(id=it["id"], truth=it["text"], **{k: it["meta"][k] for k in ("font", "px", "cond")})
            for tag, wm in (("plain", None), ("words", words)):
                r._nr.words = wm
                t0 = time.perf_counter()
                first = r._nr.read_long(img)
                l = r._line((0, 0, img.shape[1], img.shape[0]), *first)
                ms = 1000 * (time.perf_counter() - t0)
                e, n = counts(it["text"], l.text)
                row[tag] = dict(text=l.text, edition=l.edition, score=round(float(l.conf), 4), cE=e, cN=n, ms=round(ms, 2))
                if l.edition:
                    row[tag]["eE"] = counts(it["text"], l.edition)[0]
            w.write(json.dumps(row, ensure_ascii=False) + "\n"); w.flush()


def ctable(name, bars=(0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9), T="words"):
    rs = rows(run_dir("calib" + TAG, f"{name}.jsonl"))
    for tag in ("plain", "words"):
        e = sum(r[tag]["cE"] for r in rs); n = sum(r[tag]["cN"] for r in rs)
        ee = sum(r[tag].get("eE", r[tag]["cE"]) for r in rs)
        ms = [r[tag]["ms"] for r in rs]
        print(f"{name} {tag}: {len(rs)} lines, CER {100 * e / n:.1f} % (edition {100 * ee / n:.1f} %), "
              f"ms a line {pct(ms, 50):.1f} / {pct(ms, 90):.1f}")
    print(f"\nby score ({T}): | score | lines | CER % | lines over 50 % wrong |")
    edges = [0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]
    for a, b in zip(edges, edges[1:]):
        s = [r for r in rs if a <= r[T]["score"] < b]
        if s:
            e = sum(r[T]["cE"] for r in s); n = sum(r[T]["cN"] for r in s)
            bad = sum(r[T]["cE"] > 0.5 * r[T]["cN"] for r in s)
            print(f"| {a:.2f}-{b:.2f} | {len(s)} | {100 * e / max(n, 1):.1f} | {bad} |")
    print("\nbar: | bar | kept typed % | CER of typed % | hopeless (over 50 % wrong) typed | good (under 10 %) to pictures |"
          " characters wrong, a picture counting as all wrong |")
    for bar in bars:
        for cond in ("clean", "damaged", "all"):
            s = [r for r in rs if cond == "all" or (r["cond"] == "clean") == (cond == "clean")]
            typed = [r for r in s if r[T]["score"] >= bar]
            e = sum(r[T]["cE"] for r in typed); n = sum(r[T]["cN"] for r in typed)
            hop = sum(r[T]["cE"] > 0.5 * r[T]["cN"] for r in typed)
            hop_all = sum(r[T]["cE"] > 0.5 * r[T]["cN"] for r in s)
            good_out = sum(r[T]["cE"] < 0.1 * r[T]["cN"] for r in s if r not in typed)
            good_all = sum(r[T]["cE"] < 0.1 * r[T]["cN"] for r in s)
            allE = e + sum(r[T]["cN"] for r in s if r not in typed); allN = sum(r[T]["cN"] for r in s)
            print(f"| {bar:.2f} {cond} | {100 * len(typed) / len(s):.1f} | {100 * e / max(n, 1):.1f} | {hop} of {hop_all} |"
                  f" {good_out} of {good_all} | {100 * allE / allN:.1f} |")


# ----------------------------------------------------------------------------------------------------------------
# Mixed pages: ordinary print with Nastaliq lines among it, as a heading, a verse or a couplet is set in a book

BIG = 44                    # ink height of an ordinary line as drawn, px; the page is then brought to BODY
BODY = (16, 22, 30)         # ordinary lines' ink height on the finished page, px, turn by turn
CONDS = ("clean", "scan", "photo", "copy")


def draw_mixed(spec, seed):
    """spec: [(Font, text, nastaliq)]. One column, right aligned, Nastaliq lines centred and 1.3-2.2 times as tall
    (its ink box is about twice its letter bodies). (BGR image, ink boxes)."""
    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    fts, bbs = [], []
    for font, t, nas in spec:
        ft0 = font.get(64, 400 if font.variable else None)
        b = d.textbbox((0, 0), t, font=ft0, direction="rtl", anchor="rs")
        want = BIG * (rng.uniform(1.3, 2.2) if nas else 1.0)
        ft = font.get(max(8, round(64 * want / max(b[3] - b[1], 1))), 400 if font.variable else None)
        fts.append(ft); bbs.append(d.textbbox((0, 0), t, font=ft, direction="rtl", anchor="rs"))
    W = int(max(b[2] - b[0] for b in bbs)) + 6 * BIG
    H = int(sum(b[3] - b[1] for b in bbs) + 0.9 * BIG * len(spec)) + 5 * BIG
    im = Image.new("RGB", (W, H), (255, 255, 255)); dr = ImageDraw.Draw(im)
    boxes, y = [], int(2.5 * BIG)
    for (font, t, nas), ft, b in zip(spec, fts, bbs):
        w = b[2] - b[0]
        x = W // 2 + w // 2 if nas else W - 3 * BIG - int(rng.uniform(0, 0.1) * BIG)
        base = int(y - b[1])
        dr.text((x, base), t, font=ft, fill=(15, 15, 15), direction="rtl", anchor="rs")
        boxes.append((x + b[0], base + b[1], x + b[2], base + b[3])); y += (b[3] - b[1]) + int(0.9 * BIG)
    return np.asarray(im)[:, :, ::-1].copy(), boxes


def mixed(name, n):
    """n pages of ordinary lines (the 7 held-out test fonts, a page each in turn) with 2-6 Nastaliq lines among 12-20
    (dev: IranNastaliq 2.001; test: 1.001), alone or as couplets. Page by page; a restart skips pages done."""
    from bench import nreader as NR
    from generator import fonts as FT
    from scansim import simulate
    out = run_dir("mixed", name); (out / "img").mkdir(parents=True, exist_ok=True)
    f = out / "pages.jsonl"
    done = {r["page"] for r in rows(f)}
    nas_font = FT.Font(paths.sub(*NR.SETS[name][f"IranNastaliq-{'2.001' if name == 'dev' else '1.001'}"]))
    others = [FT.Font(p) for p in sorted(paths.sub("fonts", "test").glob("*.ttf"))]
    nok = drawable(nas_font)
    nstream, ostream = NR.texts(name), plain_texts()
    rng = random.Random({"dev": 1219, "test": 1912}[name])
    for p in range(n):
        font = others[p % len(others)]; ok = drawable(font)
        lines = rng.randint(12, 20)
        spec, k = [], 0
        nas_at, want = set(), rng.randint(2, 6)
        while len(nas_at) < want:
            j = rng.randrange(lines)
            nas_at.add(j)
            if rng.random() < 0.4 and j + 1 < lines:
                nas_at.add(j + 1)                    # a couplet
        for j in range(lines):
            if j in nas_at:
                spec.append((nas_font, nstream(k, nok), True)); k += 1     # half verse, half prose (nreader.texts)
            else:
                spec.append((font, ostream(j, ok), False))
        if p in done:
            continue
        big, boxes = draw_mixed(spec, 300 + p)
        body = float(np.median([b[3] - b[1] for b, s in zip(boxes, spec) if not s[2]]))
        px, cond = BODY[p % len(BODY)], CONDS[p % len(CONDS)]
        q = np.float32([_quad(b) for b in boxes])
        if cond == "clean":
            s = px / body
            img = cv2.resize(big, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); q = q * s
        else:
            kw = dict(seed=7000 + p, mode=cond)
            _, qq, _ = simulate(big, q, long_side=2000, **kw)
            got = float(np.median([np.linalg.norm(qq[i, 3] - qq[i, 0]) for i, s in enumerate(spec) if not s[2]]))
            img, q, _ = simulate(big, q, long_side=max(64, round(2000 * px / got)), **kw)
        fn = f"{name}-{p:03d}.png"
        cv2.imwrite(str(out / "img" / fn), img)
        with open(f, "a", encoding="utf-8") as w:
            w.write(json.dumps(dict(page=p, img=fn, px=px, cond=cond, font=font.name, lines=[
                dict(text=t, nastaliq=nas, quad=np.round(qd, 1).tolist()) for (_, t, nas), qd in zip(spec, q)]),
                ensure_ascii=False) + "\n")
        print(name, p, cond, px, img.shape[:2], flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Pages through the whole page path, the option off and on in turn

def page_items(name):
    """(id, loader, truth lines or None): pages at bench.score's reading size (long side at most 2,560 px)."""
    def small(load):
        def f():
            img = load()
            k = min(1.0, 2560 / max(img.shape[:2]))
            return img if k >= 1 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        return f
    if name.startswith("mixed-"):
        d = run_dir("mixed", name[6:])
        for r in rows(d / "pages.jsonl"):
            yield str(r["page"]), (lambda r=r: cv2.imread(str(d / "img" / r["img"]))), r
        return
    from bench import nastaliq as BN
    for pid, load in BN.page_items(name):
        yield pid, small(load), None


def readers():
    from khatkhan.reader import Reader
    off = Reader(paths.sub(*K5C), tables=True, threads=THREADS)
    on = Reader(paths.sub(*K5C), tables=True, threads=THREADS, nastaliq_model=paths.sub(*NMODEL))
    return {"off": off, "on": on}


def one_page(r, img):
    from khatkhan.document import layout_page, readable
    t0 = time.perf_counter()
    ls = r.read_page(img)
    t1 = time.perf_counter()
    try:
        layout_page(img, ls, None, tables=r.tables or [], save=lambda crop: "x.jpg")
    except Exception as e:          # the converter keeps such a page as a picture; here it is only named
        print("layout failed:", type(e).__name__, e, flush=True)
    t2 = time.perf_counter()
    return dict(ms_read=round(1000 * (t1 - t0), 1), ms_layout=round(1000 * (t2 - t1), 1), lines=[
        dict(box=[round(v, 1) for v in l.box], text=l.text, edition=l.edition, conf=round(float(l.conf), 4),
             nastaliq=bool(l.nastaliq), nread=None if l.nread is None else round(l.nread, 4), typed=bool(readable(l)))
        for l in ls])


def pages(names):
    rs = None
    for name in names:
        f = run_dir("pages" + TAG, f"{name}.jsonl"); f.parent.mkdir(parents=True, exist_ok=True)
        done = {(r["page"], r["mode"]) for r in rows(f)}
        n = 0
        with open(f, "a", encoding="utf-8") as w:
            for pid, load, _ in page_items(name):
                todo = [m for m in ("off", "on") if (pid, m) not in done]
                if not todo:
                    continue
                rs = rs or readers()
                img = load()
                if n % 2:
                    todo = todo[::-1]                # the two take turns going first
                for m in todo:
                    w.write(json.dumps(dict(page=pid, mode=m, **one_page(rs[m], img)), ensure_ascii=False) + "\n")
                    w.flush()
                n += 1
                print(name, pid, flush=True)


def _ix(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def match(truth, lines):
    """For each truth line, the page's lines that lie mostly on it (each line goes to the truth line it overlaps most),
    right to left."""
    tb = [(min(p[0] for p in t["quad"]), min(p[1] for p in t["quad"]), max(p[0] for p in t["quad"]),
           max(p[1] for p in t["quad"])) for t in truth]
    got = [[] for _ in truth]
    for l in lines:
        b = l["box"]; area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        ov = [_ix(b, t) / area for t in tb]
        k = int(np.argmax(ov)) if ov else -1
        if k >= 0 and ov[k] >= 0.3:
            got[k].append(l)
    return [sorted(g, key=lambda l: -l["box"][2]) for g in got]


def ptable(names):
    from khatkhan.document import LINE_CONF
    for name in names:
        rs = rows(run_dir("pages" + TAG, f"{name}.jsonl"))
        truth = {pid: t for pid, _, t in page_items(name)}
        print(f"\n### {name}")
        for mode in ("off", "on"):
            R = [r for r in rs if r["mode"] == mode]
            ms = [r["ms_read"] + r["ms_layout"] for r in R]
            # times a page: only pages read both ways, so the two medians are over the same pages
            both = {r["page"] for r in rs if r["mode"] == "off"} & {r["page"] for r in rs if r["mode"] == "on"}
            ms = [r["ms_read"] + r["ms_layout"] for r in R if r["page"] in both]
            L = [l for r in R for l in r["lines"]]
            flagged = [l for l in L if l["nastaliq"]]
            print(f"{mode}: {len(R)} pages, ms a page median {pct(ms, 50):.0f} p90 {pct(ms, 90):.0f}; lines {len(L)}, "
                  f"marked Nastaliq {len(flagged)}, of them typed {sum(l['typed'] for l in flagged)}")
            if mode == "on":
                off = {r["page"]: r["ms_read"] + r["ms_layout"] for r in rs if r["mode"] == "off"}
                d = [r["ms_read"] + r["ms_layout"] - off[r["page"]] for r in R if r["page"] in off]
                q = [(r["ms_read"] + r["ms_layout"]) / off[r["page"]] for r in R if r["page"] in off]
                print(f"  on minus off, same page: median {pct(d, 50):.0f} ms (p90 {pct(d, 90):.0f}), on / off median "
                      f"{pct(q, 50):.2f}")
            if truth.get(next(iter(truth), None)) is None:
                continue
            acc = {}
            for r in R:
                t = truth[r["page"]]
                for tl, got in zip(t["lines"], match(t["lines"], r["lines"])):
                    kind = "Nastaliq" if tl["nastaliq"] else "ordinary"
                    a = acc.setdefault(kind, dict(n=0, typed=0, pic=0, part=0, lost=0, cE=0, cN=0, aE=0, aN=0, sure_wrong=0,
                                                  marked=0, line_cer=[], fE=0, fN=0))
                    a["n"] += 1
                    n_chars = counts(tl["text"], "")[1]
                    a["aN"] += n_chars
                    if not got:
                        a["lost"] += 1; a["aE"] += n_chars; continue
                    a["fN"] += n_chars
                    a["marked"] += any(l["nastaliq"] for l in got)
                    ty = [l for l in got if l["typed"]]
                    text = " ".join((l["edition"] or l["text"]) for l in ty)
                    e, n = counts(tl["text"], text)
                    a["aE"] += e; a["fE"] += e
                    if len(ty) == len(got):
                        a["typed"] += 1; a["cE"] += e; a["cN"] += n; a["line_cer"].append(e / max(n, 1))
                        if e > 0 and all(l["conf"] >= LINE_CONF and not l["nastaliq"] for l in ty):
                            a["sure_wrong"] += 1
                    elif ty:
                        a["part"] += 1
                    else:
                        a["pic"] += 1
            for kind, a in sorted(acc.items()):
                print(f"  {kind}: {a['n']} lines; marked Nastaliq {a['marked']}; typed {a['typed']}, pictures {a['pic']}, "
                      f"part {a['part']}, not found {a['lost']}; CER of typed lines {100 * a['cE'] / max(a['cN'], 1):.1f} %"
                      f" (median line {100 * pct(a['line_cer'], 50):.1f}); characters wrong or not typed "
                      f"{100 * a['aE'] / max(a['aN'], 1):.1f} %, {100 * a['fE'] / max(a['fN'], 1):.1f} % of lines found; "
                      f"typed, shown sure and wrong {a['sure_wrong']}")
        if all(t is None for t in truth.values()):
            # no truth: how the readings of the lines differ between off and on
            off = {r["page"]: r for r in rs if r["mode"] == "off"}
            ch = dict(flagged=0, changed=0, typed_now=0, typed_off=0)
            for r in rs:
                if r["mode"] != "on" or r["page"] not in off:
                    continue
                before = {tuple(l["box"]): l for l in off[r["page"]]["lines"]}
                for b in r["lines"]:
                    a = before.get(tuple(b["box"]))
                    if a is None:
                        continue
                    ch["flagged"] += b["nastaliq"]; ch["changed"] += a["text"] != b["text"]
                    ch["typed_now"] += b["nastaliq"] and b["typed"]
            print(f"  lines marked Nastaliq {ch['flagged']}, of them read differently {ch['changed']}, typed with the option"
                  f" {ch['typed_now']}")
            eye = by_eye(name)
            if eye:
                k = {}
                for r in rs:
                    if r["mode"] != "on":
                        continue
                    for l in r["lines"]:
                        if l["nastaliq"]:
                            v = eye_label(eye, r["page"], l["box"])
                            k.setdefault(v, [0, 0]); k[v][0] += 1; k[v][1] += l["typed"]
                print("  marked lines by the finder's eye labels (2026-12-18), marked / typed with the option:",
                      ", ".join(f"{v} {a} / {b}" for v, (a, b) in sorted(k.items())))


def mem(mode, n=8):
    """Peak memory of a fresh process that reads n mixed test pages, and 2 pages of each set that is all Nastaliq, with
    the option off or on."""
    from khatkhan.reader import Reader
    kw = dict(nastaliq_model=paths.sub(*NMODEL)) if mode == "on" else {}
    r = Reader(paths.sub(*K5C), tables=True, threads=THREADS, **kw)
    from bench import nastaliq as BN
    its = list(page_items("mixed-test"))[:n] + [it for s in sorted(BN.ALL_NASTALIQ) if n > 1 for it in list(page_items(s))[:2]]
    for _, load, _ in its:
        r.read_page(load())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "darwin" else 1 / 1024)
    print(json.dumps(dict(mode=mode, pages=len(its), peak_mb=round(peak / 2 ** 20))), flush=True)


def by_eye(name):
    """The finder run's labels by eye (2026-12-18) for a page set: {page: [(box, label)]}, label Nastaliq, unclear or
    other (looked at, not Nastaliq); lines nobody looked at are not there."""
    f = paths.sub("runs", "2026-12-18-nastaliq-finder", "labels.json")
    lab = json.load(open(f, encoding="utf-8")).get(name) if f.exists() else None
    if not lab:
        return {}
    kind = {}
    for page, k in lab["looked"]:
        kind[(page, k)] = "other"
    for page, k in lab["unclear"]:
        kind[(page, k)] = "unclear"
    for page, k in lab["yes"]:
        kind[(page, k)] = "Nastaliq"
    out = {}
    for r in rows(paths.sub("runs", "2026-12-18-nastaliq-finder", "pages", name, "lines.jsonl")):
        if (r["page"], r.get("k")) in kind:
            out.setdefault(r["page"], []).append((r["box"], kind[(r["page"], r["k"])]))
    return out


def eye_label(eye, page, box):
    best, lab = 0.0, "not looked at"
    for b, v in eye.get(page, []):
        i = _ix(box, b)
        u = (box[2] - box[0]) * (box[3] - box[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
        if u > 0 and i / u > best:
            best, lab = i / u, v
    return lab if best >= 0.5 else "not looked at"


def main():
    a = sys.argv[1:]
    if a[0] == "--nreader":
        use(a[1]); a = a[2:]
    if a[0] == "calib":
        calib(a[1])
    elif a[0] == "ctable":
        ctable(a[1], tuple(map(float, a[2:])) or (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9))
    elif a[0] == "mixed":
        mixed(a[1], int(a[2]))
    elif a[0] == "pages":
        pages(a[1:])
    elif a[0] == "mem":
        mem(a[1], int(a[2]) if len(a) > 2 else 8)
    elif a[0] == "ptable":
        ptable(a[1:])


if __name__ == "__main__":
    main()

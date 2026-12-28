"""Lines to teach and test the Nastaliq finder (khatkhan/script.py), and its scores.

    python -m bench.nastaliq fonts            # the macOS Nastaliq faces cut out of their .ttc files, and the six
                                              # "unseen display" faces (bench/common.py), into the run folder
    python -m bench.nastaliq make train 48000 # generated lines, resumable: img/<split>/NNNNN.png + <split>.jsonl
    python -m bench.nastaliq make test 6000
    python -m bench.nastaliq train v3 10 8,16,24,32 --augment   # the net, on the CPU: finder-v3.onnx in the run folder
    python -m bench.nastaliq report v3 8,16,24,32                # found and false alarms on the test lines
    python -m bench.nastaliq pages [SET ...]  # every line k5c finds on the page sets, its crop, reading and score
    python -m bench.nastaliq judge v3 MODEL [SET ...]            # the finder's chance and time on each of those lines
    python -m bench.nastaliq label SET v0,v1  # numbered sheets of the lines any net scored 0.3 or more, to label by eye
    python -m bench.nastaliq eval v3          # found, missed, false alarms by set and half (labels.json)
    python -m bench.nastaliq grid v0          # the same on the tune halves for a range of bars
    python -m bench.nastaliq timing           # whole pages with the finder off and on, in alternation

Page sets: persianml, heldout (the held-out book pages), gen (the 2026-12-15 trial's generated pages) and gen2 (another seed,
reported on only), and what a module of its own adds to EXTRA. Each is split into a tune half and a report half by alternate pages (half()).

Lines are drawn by generator/render.py (sizes, print damage, phone optics, detector-like crops, neighbour lines),
each in a font of one group, half Nastaliq and half not. Fonts:

  train, Nastaliq   IranNastaliq 2.001, Noto Nastaliq Urdu (the variable file and the macOS regular and bold)
  train, other      every other font in KHATKHAN_DATA/fonts/train, display faces drawn as often as text faces
  test, Nastaliq    fonts the finder never saw: DecoType Nastaleeq Urdu (macOS, regular and bold) and Gulzar
  test, other       KHATKHAN_DATA/fonts/test and the six "unseen display" faces of bench/common.py

The fonts of unclear licence and every line drawn here stay in KHATKHAN_DATA/runs/<RUN>; nothing of it is committed.
"""
from __future__ import annotations

import json
import random
import sys

import cv2

from khatkhan import paths

RUN = "2026-12-18-nastaliq-finder"
NASTALIQ_TRAIN = ["IranNastaliq", "NotoNastaliqUrdu[wght]", "NotoNastaliq-0", "NotoNastaliq-2"]
NASTALIQ_TEST = ["DecoTypeNastaleeqUrdu-0", "DecoTypeNastaleeqUrdu-1", "Gulzar-Regular"]
UNSEEN_DISPLAY = ["Blaka-Regular", "Oi-Regular", "DiwanKufi", "Farah", "Muna-Black", "Sana"]

OLD_FONTS = ("runs", "2026-12-15-lines", "fonts")      # where the display faces were first put


def run_dir(*p):
    return paths.sub("runs", RUN, *p)


def fonts():
    from fontTools.ttLib import TTFont
    out = run_dir("fonts"); out.mkdir(parents=True, exist_ok=True)
    for name, k in (("NotoNastaliq", 0), ("NotoNastaliq", 2), ("DecoTypeNastaleeqUrdu", 0), ("DecoTypeNastaleeqUrdu", 1)):
        f = out / f"{name}-{k}.ttf"
        if not f.exists():
            TTFont(f"/System/Library/Fonts/{name}.ttc", fontNumber=k).save(f)
    if not all((paths.sub(*OLD_FONTS) / f"{n}.ttf").exists() for n in UNSEEN_DISPLAY):
        from bench.common import unseen_faces
        unseen_faces(out)


def font_files(split: str):
    """(Nastaliq font paths, other font paths) of a split."""
    tr, te = paths.sub("fonts", "train"), paths.sub("fonts", "test")

    def find(n):
        for d in (tr, run_dir("fonts"), paths.sub(*OLD_FONTS)):
            if (d / f"{n}.ttf").exists():
                return d / f"{n}.ttf"
        raise SystemExit(f"no font {n}: run python -m bench.nastaliq fonts")
    if split == "train":
        nas = [find(n) for n in NASTALIQ_TRAIN]
        held = {n for n in NASTALIQ_TEST}
        other = [p for p in sorted(tr.glob("*.ttf")) if p.stem not in NASTALIQ_TRAIN and p.stem not in held]
    else:
        nas = [find(n) for n in NASTALIQ_TEST]
        other = sorted(te.glob("*.ttf")) + [find(n) for n in UNSEEN_DISPLAY]
    return nas, other


def persian_words(t: str) -> bool:
    """A line Nastaliq would show as Nastaliq: at least six Persian letters and four in five of its signs letters. A
    Nastaliq font draws digits and Latin like any other (the first sheet: «925/11/8016» labelled Nastaliq)."""
    s = [c for c in t if not c.isspace() and c != "\u200c"]
    fa = sum("\u0621" <= c <= "\u06d3" and not "\u0660" <= c <= "\u06f9" for c in s)
    return fa >= 6 and fa >= 0.8 * len(s)


def make(split: str, n: int):
    from generator import fonts as FT
    from generator import render
    from generator.generate import Generator
    out = run_dir("lines"); (out / "img" / split).mkdir(parents=True, exist_ok=True)
    lab = out / f"{split}.jsonl"
    done = {json.loads(l)["i"] for l in open(lab, encoding="utf-8")} if lab.exists() else set()
    nas_p, oth_p = font_files(split)
    g = Generator(18 if split == "train" else 1218, "train")
    nas = [f for f in map(FT.Font, nas_p) if FT.NEED_FA <= f.cmap]
    # display faces may lack a Persian digit or two (Oi, Blaka): pick() then just skips them for such a line
    oth = [f for f in map(FT.Font, oth_p) if len(FT.NEED_FA - f.cmap) <= 12 and f.weight >= 300]
    print(split, "Nastaliq", [f.name for f in nas], "other", len(oth), flush=True)
    with open(lab, "a", encoding="utf-8") as w:
        for i in range(n):
            if i in done:
                continue
            rng = random.Random(7_000_003 * (split == "test") + i)
            g.lines.rng = random.Random(rng.random())
            is_nas = i % 2 == 0
            # every font of the group equally often: pick() would draw display faces a quarter as often
            fonts = [rng.choice(nas if is_nas else oth)]
            r = None
            while r is None:
                lang, t, extras = next(g.lines)
                if is_nas and not persian_words(t):
                    continue
                r = render.line(rng, lang, t, extras, fonts, lambda: next(g.lines)[1], g.pad, None)
                if r is None:
                    fonts = [rng.choice(nas if is_nas else oth)]
            im, vis, meta = r
            cv2.imwrite(str(out / "img" / split / f"{i:05d}.png"), im)
            w.write(json.dumps(dict(i=i, nastaliq=is_nas, font=meta["font"], height=meta["height"],
                                    damage=meta["print"] + meta["photo"]), ensure_ascii=False) + "\n")
            w.flush()
            if i % 1000 == 0:
                print(split, i, flush=True)


PAGE_SETS = ["persianml", "heldout", "gen", "gen2"]
EXTRA = {}            # further page sets, by name: a function giving (id, loader); their names go into PAGE_SETS too
ALL_NASTALIQ = set()  # page sets every line of which is Nastaliq


def page_items(name: str):
    """(id, loader) of every page of a page set, the reading size as bench.score's: long side at most 2,560 px."""
    if name in EXTRA:
        yield from EXTRA[name]()
    elif name == "persianml":
        from bench import sets as SETS
        for it in SETS.items("persianml"):
            yield it["id"], (lambda it=it: SETS.load(it["src"]))
    elif name == "heldout":                 # the 138 held-out book pages bench.heldout reads
        root = paths.sub("bench", "heldout", "pages")
        for f in sorted(root.glob("*/*.png")):
            yield f"{f.parent.name}/{f.stem}", (lambda f=f: cv2.imread(str(f)))
    elif name == "gen":                     # the trial's generated pages
        for f in sorted(paths.sub("runs", "2026-12-15-lines", "sets", "gen", "img").glob("*.jpg")):
            yield f.stem, (lambda f=f: cv2.imread(str(f)))
    elif name == "gen2":                    # generated pages of another seed (2026-12-17): reported on, never looked at
        for f in sorted(paths.sub("runs", "2026-12-17-columns-tilt", "sets", "gen2", "img").glob("*.jpg")):
            yield f.stem, (lambda f=f: cv2.imread(str(f)))


def pages(names):
    """Every line Khatkhan (k5c, as shipped) finds on the page sets: its crop as the reader cuts it, its reading and
    score. Page by page; a restart skips pages done."""
    import time
    import numpy as np
    from khatkhan.reader import Reader, crop_quad
    r = Reader(paths.sub("models", "khatkhan-k5c"), threads=4)
    for name in names:
        out = run_dir("pages", name); (out / "crops").mkdir(parents=True, exist_ok=True)
        f = out / "lines.jsonl"
        done = {json.loads(l)["page"] for l in open(f, encoding="utf-8")} if f.exists() else set()
        with open(f, "a", encoding="utf-8") as w:
            for pid, load in page_items(name):
                if pid in done:
                    continue
                img = load()
                k = min(1.0, 2560 / max(img.shape[:2]))
                if k < 1:
                    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                t0 = time.perf_counter()
                ls = r.read_page(img)
                ms = 1000 * (time.perf_counter() - t0)
                rows = []
                for j, l in enumerate(ls):
                    fn = f"{pid.replace('/', '__')}_{j:03d}.png"
                    cv2.imwrite(str(out / "crops" / fn), crop_quad(img, np.asarray(l.quad, np.float32)))
                    rows.append(dict(page=pid, k=j, img=fn, box=[round(v, 1) for v in l.box], text=l.text,
                                     conf=round(l.conf, 4), page_ms=round(ms), page_hw=list(img.shape[:2])))
                if not rows:
                    rows = [dict(page=pid, k=-1)]
                w.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)); w.flush()
                print(name, pid, len(ls), f"{ms:.0f} ms", flush=True)


def line_feats(split: str):
    """(features, is Nastaliq, rows) of a generated split, cached in the run folder."""
    import numpy as np
    from khatkhan.script import features
    d = run_dir("lines"); cache = run_dir("feats", f"lines-{split}.npz")
    rows = [json.loads(l) for l in open(d / f"{split}.jsonl", encoding="utf-8")]
    if cache.exists():
        z = np.load(cache)
        if len(z["y"]) == len(rows):
            return z["X"], z["y"], rows
    X, keep = [], []
    for r in rows:
        f = features(cv2.imread(str(d / "img" / split / f"{r['i']:05d}.png")))
        X.append(f if f is not None else None); keep.append(f is not None)
    nf = len(next(x for x in X if x is not None))
    X = np.array([x if x is not None else np.zeros(nf, np.float32) for x in X], np.float32)
    y = np.array([r["nastaliq"] for r in rows], bool)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, y=y)
    return X, y, rows


def fit_logistic(X, y, l2=1e-3, iters=60):
    """Newton's method on the logistic loss with a little L2: (w, b) over standardised features."""
    import numpy as np
    A = np.hstack([X, np.ones((len(X), 1))]).astype(np.float64)
    t = y.astype(np.float64); w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        g = A.T @ (p - t) / len(t) + l2 * np.r_[w[:-1], 0]
        Hm = (A * (p * (1 - p))[:, None]).T @ A / len(t) + l2 * np.diag(np.r_[np.ones(len(w) - 1), 0])
        step = np.linalg.solve(Hm, g); w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w[:-1], w[-1]


MAXW = 512                     # the net sees at most this many px of a line (16 line heights): the middle of it


def line_inks(split: str):
    """(list of ink maps from khatkhan.script.ink, is Nastaliq) of a generated split, cached."""
    import numpy as np
    from khatkhan.script import ink
    d = run_dir("lines"); cache = run_dir("feats", f"inks-{split}.npz")
    rows = [json.loads(l) for l in open(d / f"{split}.jsonl", encoding="utf-8")]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if len(z["y"]) == len(rows):
            off, flat = z["off"], z["flat"]         # z["flat"] reads the whole array again at every use
            return [flat[off[k]:off[k + 1]].reshape(32, -1) for k in range(len(rows))], z["y"], rows
    out = []
    for r in rows:
        a = ink(cv2.imread(str(d / "img" / split / f"{r['i']:05d}.png")))
        out.append((a if a is not None else np.zeros((32, 8), np.float32)).astype(np.float16))
    y = np.array([r["nastaliq"] for r in rows], bool)
    off = np.r_[0, np.cumsum([a.size for a in out])]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, flat=np.concatenate([a.ravel() for a in out]), off=off, y=y)
    return out, y, rows


def net(ch=(8, 16, 24, 32)):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            c = [1, *ch]
            L = []
            for k in range(4):
                L += [nn.Conv2d(c[k], c[k + 1], 3, padding=1), nn.BatchNorm2d(c[k + 1]), nn.ReLU()]
                if k < 3:
                    L.append(nn.MaxPool2d(2))
            self.body = nn.Sequential(*L)
            self.head = nn.Linear(2 * ch[-1], 1)

        def forward(self, x):                   # x: N x 1 x 32 x W, ink 1 on paper 0
            import torch
            f = self.body(x)
            f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
            return self.head(f)[:, 0]
    return Net()


AUGMENT = False


def augment(a, rng):
    """Other fonts than the training ones: wider or narrower letters, thicker or thinner strokes, softer edges, paler
    ink. v1 learnt its 166 fonts by heart (loss 0.008) and judged unseen ones worse than v0 (10 false alarms per
    1,000 lines against 9)."""
    import numpy as np
    if rng.random() < 0.5:
        a = cv2.resize(a, (max(4, int(a.shape[1] * rng.uniform(0.75, 1.33))), 32), interpolation=cv2.INTER_AREA)
    r = rng.random()
    if r < 0.2:
        a = cv2.dilate(a, np.ones((2, 2), np.uint8))
    elif r < 0.4:
        a = cv2.erode(a, np.ones((2, 1), np.uint8))
    if rng.random() < 0.2:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.5, 1.2))
    if rng.random() < 0.3:
        a = a * rng.uniform(0.6, 1.0)
    return a


def batch(inks, idx, rng, train=True):
    import numpy as np
    src = [inks[i].astype(np.float32) for i in idx]
    if train and AUGMENT:
        src = [augment(a, rng) for a in src]
    ws = [min(a.shape[1], MAXW) for a in src]
    W = max(16, -(-max(ws) // 8) * 8)
    x = np.zeros((len(idx), 1, 32, W), np.float32)
    for n, a in enumerate(src):
        if a.shape[1] > MAXW:
            o = rng.integers(0, a.shape[1] - MAXW + 1) if train else (a.shape[1] - MAXW) // 2
            a = a[:, o:o + MAXW]
        x[n, 0, :, :a.shape[1]] = a
    return x


def train_cnn(tag="v0", epochs=6, ch=(8, 16, 24, 32), bs=64, seed=0):
    """The finder's net, trained on the CPU on the generated train lines; judged after each epoch on the test lines
    (fonts it never saw). Saves the weights as ONNX into the run folder."""
    import time
    import numpy as np
    import torch
    torch.set_num_threads(4); torch.manual_seed(seed)
    tr, ytr, _ = line_inks("train"); te, yte, rte = line_inks("test")
    m = net(ch); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    steps = epochs * (len(tr) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    # batches of similar width, so little is padding
    order = np.argsort([a.shape[1] for a in tr])
    for ep in range(epochs):
        m.train(); t0 = time.time()
        chunks = [order[k:k + bs] for k in range(0, len(order) - bs + 1, bs)]
        rng.shuffle(chunks); tot = 0
        for c in chunks:
            x = torch.from_numpy(batch(tr, c, rng)); y = torch.from_numpy(ytr[c].astype(np.float32))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss.detach())
        p = predict(m, te)
        print(f"epoch {ep} loss {tot / len(chunks):.4f} {time.time() - t0:.0f}s | test found {(p[yte] >= 0.5).mean():.4f}"
              f" false/1000 {1000 * (p[~yte] >= 0.5).mean():.1f}", flush=True)
    m.eval()
    torch.onnx.export(m, torch.zeros(1, 1, 32, 64), str(run_dir(f"finder-{tag}.onnx")), input_names=["x"], output_names=["z"],
                      dynamic_axes={"x": {3: "w"}}, opset_version=17, dynamo=False)
    torch.save(m.state_dict(), run_dir(f"finder-{tag}.pt"))
    return m


def predict(m, inks):
    import numpy as np
    import torch
    m.eval(); out = np.zeros(len(inks), np.float32)
    order = np.argsort([a.shape[1] for a in inks]); rng = np.random.default_rng(0)
    with torch.no_grad():
        for k in range(0, len(order), 128):
            c = order[k:k + 128]
            out[c] = torch.sigmoid(m(torch.from_numpy(batch(inks, c, rng, train=False)))).numpy()
    return out


def lines_report(tag="v0", ch=(8, 16, 24, 32)):
    """The net on the generated test lines: found and false alarms by threshold, height and font."""
    from collections import Counter, defaultdict
    import numpy as np
    import torch
    te, y, rows = line_inks("test")
    m = net(ch); m.load_state_dict(torch.load(run_dir(f"finder-{tag}.pt"))); p = predict(m, te)
    for th in (0.5, 0.8, 0.9, 0.95, 0.98):
        print(th, "found", (p[y] >= th).mean().round(4), "false/1000", (1000 * (p[~y] >= th).mean()).round(1))
    by = defaultdict(list)
    for r, pp, yy in zip(rows, p, y):
        by[(bool(yy), r["height"])].append(pp >= 0.5)
    for k in sorted(by):
        print(k, len(by[k]), np.mean(by[k]).round(3))
    print("false", Counter(r["font"] for r, pp, yy in zip(rows, p, y) if not yy and pp >= 0.5))
    print("missed", Counter(r["font"] for r, pp, yy in zip(rows, p, y) if yy and pp < 0.5))
    return p


def judge(tag: str, model: str, names=PAGE_SETS):
    """The finder on every line found on the page sets: its chance and its time (ink + net, one thread), page by page
    into pages/<set>/finder-<tag>.jsonl; a restart skips pages done."""
    import time
    from khatkhan.script import Finder
    f = Finder(model)
    for name in names:
        d = run_dir("pages", name); out = d / f"finder-{tag}.jsonl"
        done = {json.loads(l)["page"] for l in open(out, encoding="utf-8")} if out.exists() else set()
        by = {}
        for r in map(json.loads, open(d / "lines.jsonl", encoding="utf-8")):
            by.setdefault(r["page"], []).append(r)
        with open(out, "a", encoding="utf-8") as w:
            for pg, rows in by.items():
                if pg in done:
                    continue
                res = []
                for r in rows:
                    if r["k"] < 0:
                        continue
                    c = cv2.imread(str(d / "crops" / r["img"]))
                    t0 = time.perf_counter(); p, asp = f.judge(c); ms = 1000 * (time.perf_counter() - t0)
                    res.append(dict(k=r["k"], p=round(p, 4), asp=round(asp, 2), ms=round(ms, 3)))
                w.write(json.dumps(dict(page=pg, lines=res)) + "\n"); w.flush()
        print(name, "judged", flush=True)


def table(tag: str, names=PAGE_SETS):
    """Lines flagged per set, alone and after the page's vote, with the time a line."""
    import numpy as np
    from khatkhan.script import vote
    for name in names:
        d = run_dir("pages", name)
        rows = {(r["page"], r["k"]): r for r in map(json.loads, open(d / "lines.jsonl", encoding="utf-8"))}
        ps, flags, ms, sure = [], [], [], []
        for pg in map(json.loads, open(d / f"finder-{tag}.jsonl", encoding="utf-8")):
            p = np.array([l["p"] for l in pg["lines"]], np.float32)
            a = np.array([l["asp"] for l in pg["lines"]], np.float32)
            tx = [rows[(pg["page"], l["k"])]["text"] for l in pg["lines"]]
            ps += list(np.where(a >= 2, p, 0)); flags += list(vote(p, a, tx)); ms += [l["ms"] for l in pg["lines"]]
            sure += [rows[(pg["page"], l["k"])]["conf"] >= 0.6 for l in pg["lines"]]
        ps, flags, sure = np.array(ps), np.array(flags), np.array(sure)
        n = len(ps)
        print(f"{name:11s} lines {n:6d} | alone >=0.9 {int((ps >= 0.9).sum()):5d} ({1000 * (ps >= 0.9).mean():.1f}/1000)"
              f" | with vote {int(flags.sum()):5d} ({1000 * flags.mean():.1f}/1000) | read >=0.6 not flagged"
              f" {int((sure & ~flags).sum())} | ms a line {np.median(ms):.2f} / {np.percentile(ms, 90):.2f}")


def sheet(tag: str, name: str, lo: float = 0.9, hi: float = 1.01, n: int = 60, out=None):
    """A contact sheet of the lines of a set whose chance is in [lo, hi): to look at by eye."""
    import numpy as np
    d = run_dir("pages", name)
    rows = {(r["page"], r["k"]): r for r in map(json.loads, open(d / "lines.jsonl", encoding="utf-8"))}
    hits = [(pg["page"], l["k"], l["p"]) for pg in map(json.loads, open(d / f"finder-{tag}.jsonl", encoding="utf-8"))
            for l in pg["lines"] if lo <= l["p"] < hi and l.get("asp", 9) >= 2]
    strips = []
    for pg, k, p in hits[:n]:
        im = cv2.imread(str(d / "crops" / rows[(pg, k)]["img"]))
        im = cv2.resize(im, (max(1, min(760, int(im.shape[1] * 36 / im.shape[0]))), 36))
        c = np.full((40, 1000, 3), 255, np.uint8); c[2:38, 1000 - im.shape[1]:] = im
        cv2.putText(c, f"{p:.2f} {pg[-22:]}:{k}", (2, 25), 0, 0.4, (0, 0, 200), 1); strips.append(c)
    f = out or run_dir("pages", f"sheet-{name}-{tag}.png")
    if strips:
        cv2.imwrite(str(f), np.vstack(strips))
    print(len(hits), "lines;", min(n, len(hits)), "drawn in", f)


def half(name: str, page: str, pages: list) -> str:
    """Which half a page is in: "tune" (thresholds were chosen on it) or "report" (never used to choose anything).
    Alternate pages of each set; the trial's gen pages are all tune, gen2 all report."""
    if name in ("gen", "gen2"):
        return "tune" if name == "gen" else "report"
    return "tune" if sorted(pages).index(page) % 2 == 0 else "report"


def evaluate(tag: str, names=PAGE_SETS, line=None, unsure=None, quiet=False, split=True):
    """Lines found and missed, false alarms per 1,000 other lines, by set, after the page's vote; Nastaliq by the hand
    labels in labels.json (every line of a set in ALL_NASTALIQ is Nastaliq, no line of gen is); "unclear" lines are left out of
    both counts. PersianML's handwritten pages are reported apart."""
    import numpy as np
    from khatkhan.script import vote
    L = json.loads(run_dir("labels.json").read_text(encoding="utf-8"))
    out = {}
    for name in names:
        d = run_dir("pages", name)
        rows = {(r["page"], r["k"]): r for r in map(json.loads, open(d / "lines.jsonl", encoding="utf-8"))}
        yes = {tuple(x) for x in L.get(name, {}).get("yes", [])}
        unc = {tuple(x) for x in L.get(name, {}).get("unclear", [])}
        acc = {}
        pgs = [json.loads(l) for l in open(d / f"finder-{tag}.jsonl", encoding="utf-8")]
        allp = [pg["page"] for pg in pgs]
        for pg in pgs:
            if not pg["lines"]:
                continue
            p = np.array([l["p"] for l in pg["lines"]], np.float32)
            a = np.array([l["asp"] for l in pg["lines"]], np.float32)
            tx = [rows[(pg["page"], l["k"])]["text"] for l in pg["lines"]]
            cf = [rows[(pg["page"], l["k"])]["conf"] for l in pg["lines"]]
            f = vote(p, a, tx, cf, line, unsure)
            part = name + (" handwritten" if handwritten(name, pg["page"]) else "")
            if split:
                part += " " + half(name, pg["page"], allp)
            c = acc.setdefault(part, dict(nas=0, found=0, typed=0, before=0, sure_before=0, other=0, false=0, unclear=0,
                                          ms=[]))
            for l, fl, t in zip(pg["lines"], f, tx):
                key = (pg["page"], l["k"]); c["ms"].append(l["ms"])
                nas = name in ALL_NASTALIQ or key in yes
                if key in unc:
                    c["unclear"] += 1
                elif nas:
                    c["nas"] += 1; c["found"] += bool(fl)
                    c["before"] += rows[key]["conf"] >= 0.6 and bool(t.strip())      # typed without the finder
                    c["sure_before"] += rows[key]["conf"] >= 0.9 and bool(t.strip())
                    c["typed"] += (not fl) and rows[key]["conf"] >= 0.6 and bool(t.strip())
                else:
                    c["other"] += 1; c["false"] += bool(fl)
        for part, c in acc.items():
            ms = np.array(c.pop("ms"))
            c.update(ms_med=float(np.median(ms)), ms_p90=float(np.percentile(ms, 90)))
            out[part] = c
            if not quiet:
                print(f"{part:22s} Nastaliq {c['found']:4d}/{c['nas']:4d} found, {c['nas'] - c['found']:3d} missed "
                  f"({c['typed']} of them typed; {c['before']} typed, {c['sure_before']} sure without the finder) | false {c['false']:4d}/{c['other']:5d} = "
                  f"{1000 * c['false'] / max(c['other'], 1):5.1f}/1000 | unclear {c['unclear']} | "
                  f"ms {c['ms_med']:.2f}/{c['ms_p90']:.2f}")
    return out


def grid(tag: str):
    """Found and false alarms on the tune halves for a range of bars: what the thresholds were chosen from."""
    names = [n for n in PAGE_SETS if n != "gen2"]
    for line in (0.6, 0.7, 0.8, 0.9, 0.95):
        for unsure in (0.5, 0.6, 0.7, 0.8, 0.9):
            if unsure > line:
                continue
            r = evaluate(tag, names, line, unsure, quiet=True)
            t = {k: v for k, v in r.items() if k.endswith("tune") and "handwritten" not in k}
            print(f"line {line:.2f} unsure {unsure:.2f} | " + " | ".join(
                f"{k.split()[0][:6]} {v['found']}/{v['nas']} f{1000 * v['false'] / max(v['other'], 1):.1f}"
                for k, v in t.items()))


def timing(per_set: int = 12):
    """Whole pages read with the finder off and on, in alternation on the same page (other jobs
    use the CPU too), into timing.jsonl page by page; a restart skips pages done. Also checks the text is the same."""
    import time
    from khatkhan.reader import Reader
    out = run_dir("timing.jsonl")
    done = {(r["set"], r["page"]) for r in map(json.loads, open(out, encoding="utf-8"))} if out.exists() else set()
    m = paths.sub("models", "khatkhan-k5c")
    rd = {False: Reader(m, threads=4, nastaliq=False), True: Reader(m, threads=4, nastaliq=True)}
    with open(out, "a", encoding="utf-8") as w:
        for name in [n for n in PAGE_SETS if n != "gen"]:
            items = list(page_items(name))
            pick = items[::max(1, len(items) // per_set)][:per_set]
            for n, (pid, load) in enumerate(pick):
                if (name, pid) in done:
                    continue
                img = load()
                k = min(1.0, 2560 / max(img.shape[:2]))
                if k < 1:
                    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                ms, text = {}, {}
                for on in ((False, True) if n % 2 == 0 else (True, False)):
                    t0 = time.perf_counter(); ls = rd[on].read_page(img); ms[on] = 1000 * (time.perf_counter() - t0)
                    text[on] = [l.text for l in ls]
                w.write(json.dumps(dict(set=name, page=pid, off=round(ms[False]), on=round(ms[True]),
                                        lines=len(text[True]), same=text[True] == text[False])) + "\n"); w.flush()
    import numpy as np
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    for name in sorted({r["set"] for r in rows}) + ["all"]:
        rs = [r for r in rows if name in ("all", r["set"])]
        off, on = np.array([r["off"] for r in rs]), np.array([r["on"] for r in rs])
        print(f"{name:11s} pages {len(rs):3d} | off {np.median(off):6.0f} / {np.percentile(off, 90):6.0f} ms | on "
              f"{np.median(on):6.0f} / {np.percentile(on, 90):6.0f} ms | added, median {np.median(on - off):5.0f} ms "
              f"| text the same on {sum(r['same'] for r in rs)}/{len(rs)}")


def handwritten(name: str, page: str) -> bool:
    """PersianML's handwritten pages: out of Khatkhan's scope; reported apart, never labelled."""
    from bench.sets import PML_HANDWRITTEN
    return name == "persianml" and int(page.split("_")[1]) in PML_HANDWRITTEN


def candidates(name: str, tags, lo: float = 0.3):
    """(page, k) of every line any of the finders gave at least lo, long enough to judge: the lines to label by eye."""
    out = set()
    for t in tags:
        f = run_dir("pages", name, f"finder-{t}.jsonl")
        for pg in map(json.loads, open(f, encoding="utf-8")):
            out |= {(pg["page"], l["k"]) for l in pg["lines"] if l["p"] >= lo and l.get("asp", 9) >= 2}
    return sorted(out)


def label_sheets(name: str, tags, per: int = 40):
    """Numbered sheets of the candidates, to label by eye: pages/<set>/label-NN.png and label-index.json."""
    import numpy as np
    d = run_dir("pages", name)
    rows = {(r["page"], r["k"]): r for r in map(json.loads, open(d / "lines.jsonl", encoding="utf-8"))}
    cand = [c for c in candidates(name, tags) if not handwritten(name, c[0])]
    (d / "label-index.json").write_text(json.dumps(cand), encoding="utf-8")
    for s in range(0, len(cand), per):
        strips = []
        for n, (pg, k) in enumerate(cand[s:s + per], s):
            im = cv2.imread(str(d / "crops" / rows[(pg, k)]["img"]))
            im = cv2.resize(im, (max(1, min(860, int(im.shape[1] * 40 / im.shape[0]))), 40))
            c = np.full((44, 1000, 3), 255, np.uint8); c[2:42, 1000 - im.shape[1]:] = im
            cv2.putText(c, str(n), (4, 28), 0, 0.7, (0, 0, 200), 2); strips.append(c)
        cv2.imwrite(str(d / f"label-{s // per:02d}.png"), np.vstack(strips))
    print(name, len(cand), "candidates")


def main():
    global AUGMENT
    cmd = sys.argv[1]
    if cmd == "fonts":
        fonts()
    elif cmd == "make":
        make(sys.argv[2], int(sys.argv[3]))
    elif cmd == "train":
        AUGMENT = "--augment" in sys.argv
        train_cnn(sys.argv[2], int(sys.argv[3]), tuple(map(int, sys.argv[4].split(","))))
    elif cmd == "report":
        lines_report(sys.argv[2], tuple(map(int, sys.argv[3].split(","))))
    elif cmd == "judge":
        judge(sys.argv[2], sys.argv[3], sys.argv[4:] or PAGE_SETS)
    elif cmd == "eval":
        evaluate(sys.argv[2], sys.argv[3:] or PAGE_SETS)
    elif cmd == "timing":
        timing()
    elif cmd == "grid":
        grid(sys.argv[2])
    elif cmd == "table":
        table(sys.argv[2], sys.argv[3:] or PAGE_SETS)
    elif cmd == "sheet":
        sheet(sys.argv[2], sys.argv[3], *map(float, sys.argv[4:6]))
    elif cmd == "label":
        label_sheets(sys.argv[2], sys.argv[3].split(","))
    elif cmd == "pages":
        pages(sys.argv[2:] or PAGE_SETS)


if __name__ == "__main__":
    main()

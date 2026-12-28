"""Train the small number reader (khatkhan/numbers.py) on a GPU.

    python -m train.numbers train --out RUN_DIR [--steps 24000] [--bs 128] [--workers 16] [--real-dir real-tall]
    python -m train.numbers export RUN_DIR/best.pt OUT.onnx
    python -m train.numbers look OUT.png [N]        # lines of the stream with their labels, to look at

About 0.7 M weights, from nothing: it shares no weights and no lines with the reader it checks, so that the two do not
make the same mistakes (k6 agreed with its child k7 on 108 of 242 numbers k7 had wrong and doubted). Lines: the ordinary stream,
numbers of every shape alone or beside words, raised note numbers, and real lines cut taller.
A step every 4 px, half the reader's: narrow digits stand 8 px apart in small print.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from khatkhan import numbers as N, paths

BUCKET = 64
MAX_COLS = 128 * 640


# ------------------------------------------------------------------------------------------------------------------
# The net

class Res(nn.Module):
    """Widen, look around with one filter a channel, narrow; added to its input where the shape stays."""

    def __init__(self, a, b, stride=1, k=3, grow=2):
        super().__init__()
        m = a * grow
        self.f = nn.Sequential(
            nn.Conv2d(a, m, 1, bias=False), nn.BatchNorm2d(m), nn.Hardswish(),
            nn.Conv2d(m, m, k, stride, (k // 2 if isinstance(k, int) else tuple(x // 2 for x in k)), groups=m, bias=False),
            nn.BatchNorm2d(m), nn.Hardswish(), nn.Conv2d(m, b, 1, bias=False), nn.BatchNorm2d(b))
        self.keep = a == b and stride == 1

    def forward(self, x):
        return x + self.f(x) if self.keep else self.f(x)


class Net(nn.Module):
    def __init__(self, c=(24, 40, 56, 80, 112, 144)):
        super().__init__()
        L = [nn.Conv2d(1, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.Hardswish(),      # 32 x W/2
             Res(c[0], c[1], 2), Res(c[1], c[1]),                                                  # 16 x W/4
             Res(c[1], c[2]), Res(c[2], c[2]),
             Res(c[2], c[3], (2, 1)), Res(c[3], c[3]), Res(c[3], c[3]),                            # 8
             Res(c[3], c[4], (2, 1)), Res(c[4], c[4]), Res(c[4], c[4]),                            # 4
             Res(c[4], c[5], (2, 1)), Res(c[5], c[5]),                                             # 2
             nn.Conv2d(c[5], c[5], (2, 1), bias=False), nn.BatchNorm2d(c[5]), nn.Hardswish()]      # 1
        L += [Res(c[5], c[5], k=(1, 9)) for _ in range(4)]
        self.body, self.drop, self.head = nn.Sequential(*L), nn.Dropout(0.1), nn.Conv2d(c[5], len(N.TOKENS), 1)

    def forward(self, x):
        return self.head(self.drop(self.body(x))).squeeze(2).transpose(1, 2)        # batch, steps, tokens


# ------------------------------------------------------------------------------------------------------------------
# Lines

def shape(rng) -> str:
    """A number as printed: plain, long, dates, thousands, decimals, times, codes, page and year ranges, short."""
    d = lambda n: "".join(str(rng.randint(0, 9)) for _ in range(n))
    f = rng.random()
    if f < 0.20:
        return d(rng.randint(1, 4))
    if f < 0.36:
        return d(rng.randint(5, 16))
    if f < 0.46:
        return d(rng.randint(0, 5)) + str(rng.randint(0, 9)) * rng.randint(2, 4) + d(rng.randint(0, 4))
    if f < 0.58:
        s = rng.choice("//-.")
        y = str(rng.choice([rng.randint(1300, 1410), rng.randint(1900, 2030), rng.randint(0, 99)])).zfill(2)
        p = [y, f"{rng.randint(1, 12):02d}", f"{rng.randint(1, 31):02d}"]
        return s.join(p if rng.random() < 0.7 else p[::-1])
    if f < 0.74:
        return f"{rng.randint(1000, 10 ** rng.randint(4, 11)):,}".replace(",", rng.choice("٬٬,."))
    if f < 0.86:
        return d(rng.randint(1, 4)) + rng.choice("٫./") + d(rng.randint(1, 4))
    if f < 0.91:
        return f"{rng.randint(0, 23)}:{rng.randint(0, 59):02d}"
    if f < 0.96:
        return rng.choice("-/").join(d(rng.randint(2, 6)) for _ in range(rng.randint(2, 4)))
    return str(rng.randint(1200, 2030))


KINDS = ["۰۱۲۳۴۵۶۷۸۹"] * 7 + ["0123456789"] * 2 + ["٠١٢٣٤٥٦٧٨٩"]


class Lines:
    """The stream: at() -> (grey tall cut, HIGH px high; token label)."""

    def __init__(self, seed: int, split: str = "train", real: list | None = None, p_real: float = 0.2):
        from generator import render
        from generator.generate import Generator, wiki
        self.g, self.rng, self.render, self.real, self.p_real = Generator(seed, split, points=True), random.Random(seed), render, real or [], p_real
        self.wiki, self.i, self.k = wiki(), 0, 0
        render.NOTE_CUT = 1.0           # the taller cut starts from the words, as on a real page

    def label(self, vis: str, meta: dict) -> str:
        w = meta.get("note_word")
        if w:
            a = vis.find(w)
            if a < 0:
                return ""
            vis = vis[:a] + "".join(N.raise_digits(c) if c.isdecimal() else c for c in w) + vis[a + len(w):]
        return N.tokens(vis)

    def draw(self, text, lang="fa", extras=None, note=False, heights=None):
        r, g = self.render, self.g
        old = r.P_NOTE; r.P_NOTE = 1.0 if note else old
        try:
            tall = (N.TALL[0] + self.rng.uniform(-0.08, 0.08), N.TALL[1] + self.rng.uniform(-0.05, 0.05), N.HIGH)
            return r.line(self.rng, lang, text, extras or {}, g.fonts, lambda: self.rng.choice(self.wiki), g.pad, g.foreign,
                          raised=True, tall=tall, **({"heights": heights} if heights else {}))
        finally:
            r.P_NOTE = old

    def words(self, a, b):
        w = self.rng.choice(self.wiki).split(); n = self.rng.randint(a, b); s = self.rng.randint(0, max(0, len(w) - n))
        return w[s:s + n]

    def at(self):
        import cv2
        rng = self.rng
        while True:
            self.i += 1
            if self.real and rng.random() < self.p_real:
                jpg, lab = self.real[self.k % len(self.real)]; self.k += 1
                return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE), lab
            f = rng.random()
            if f < 0.05:                    # digits in boxes
                q = self.render.comb(rng, self.g.fonts, self.g.comb_labels, self.g.pad)
                if q is None:
                    continue
                im = cv2.copyMakeBorder(q[0], 14, 2, 0, 0, cv2.BORDER_REPLICATE); q = (im, q[1], {})
            elif f < 0.45:
                self.g.lines.rng = random.Random(rng.random())
                lang, t, extras = next(self.g.lines)
                q = self.draw(t, lang, extras)
            elif f < 0.80:
                dig = rng.choice(KINDS); num = lambda: shape(rng).translate(str.maketrans("0123456789", dig))
                if rng.random() < 0.4:
                    t = num()
                else:
                    w = self.words(1, 7)
                    for _ in range(1 if rng.random() < 0.7 else 2):
                        w.insert(rng.randint(0, len(w)), num())
                    t = " ".join(w)
                q = self.draw(t)
            else:
                q = self.draw(" ".join(self.words(3, 12)), note=True)
            if q is None or q[0].shape[1] / q[0].shape[0] > 24:
                continue
            if q[2].get("note_word") and q[2].get("height_px", 99) < 18:       # a raised digit of 6 px reads as two specks
                continue
            lab = self.label(q[1], q[2])
            if lab:
                return cv2.cvtColor(q[0], cv2.COLOR_BGR2GRAY), lab


def load_real(folder: str, part: int = 0, parts: int = 1) -> list:
    import pickle
    out = []
    for f in sorted(paths.sub(folder).glob("*.pkl")):
        with open(f, "rb") as fd:
            k = 0
            while True:
                try:
                    r = pickle.load(fd)
                except EOFError:
                    break
                if k % parts == part:
                    out.append((r[0], r[1]))
                k += 1
    return out


def shake(rng, im):
    """The same line once more, lit and squeezed differently: drawing is the slow part."""
    import cv2
    if rng.random() < 0.5:
        im = cv2.resize(im, (max(8, int(im.shape[1] * rng.uniform(0.75, 1.15))), im.shape[0]), interpolation=cv2.INTER_AREA)
    a = im.astype(np.float32)
    if rng.random() < 0.6:
        a = (a - 128) * rng.uniform(0.5, 1.15) + 128 + rng.uniform(-30, 30)
    if rng.random() < 0.4:
        dy = rng.randint(-4, 4); a = np.roll(a, dy, 0)
        if dy > 0: a[:dy] = a[dy]
        if dy < 0: a[dy:] = a[dy - 1]
    if rng.random() < 0.3:
        a += np.random.default_rng(rng.randint(0, 2 ** 31)).normal(0, rng.uniform(2, 9), a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def fits(im, y) -> bool:
    return im.shape[1] / 4 >= len(y) + sum(a == b for a, b in zip(y, y[1:])) + 1


def collate(items):
    W = max(-(-im.shape[1] // BUCKET) * BUCKET for im, _ in items)
    x = np.zeros((len(items), 1, N.HIGH, W), np.float32)
    for k, (im, _) in enumerate(items):
        x[k, 0, :, :im.shape[1]] = im.astype(np.float32) / 127.5 - 1
    ys = [y for _, y in items]
    return torch.from_numpy(x), torch.tensor([c for y in ys for c in y], dtype=torch.long), torch.tensor([len(y) for y in ys])


class Stream(IterableDataset):
    def __init__(self, seed, bs, real_dir, repeat):
        self.seed, self.bs, self.real_dir, self.repeat = seed, bs, real_dir, repeat

    def __iter__(self):
        import cv2
        cv2.setNumThreads(1)
        wi = torch.utils.data.get_worker_info(); w, n = (wi.id, wi.num_workers) if wi else (0, 1)
        real = load_real(self.real_dir, w, n) if self.real_dir else []
        rng = random.Random(self.seed * 1000 + w); rng.shuffle(real)
        L, buf = Lines(self.seed * 1000 + w, real=real), []
        while True:
            im, lab = L.at()
            if im.shape[0] != N.HIGH:
                im = cv2.resize(im, (max(8, round(im.shape[1] * N.HIGH / im.shape[0])), N.HIGH), interpolation=cv2.INTER_AREA)
            y = [N.INDEX[c] for c in lab]
            for im in [im] + [shake(rng, im) for _ in range(self.repeat - 1)]:
                if fits(im, y):
                    buf.append((im, y))
            if len(buf) >= 24 * self.bs:
                buf.sort(key=lambda b: b[0].shape[1])
                batches, cur = [], []
                for b in buf:
                    W = -(-b[0].shape[1] // BUCKET) * BUCKET
                    if cur and (len(cur) >= self.bs or (len(cur) + 1) * W > MAX_COLS):
                        batches.append(cur); cur = []
                    cur.append(b)
                batches.append(cur); rng.shuffle(batches)
                for b in batches:
                    yield collate(b)
                buf = []


# ------------------------------------------------------------------------------------------------------------------

def evaluate(net, val, dev):
    """Share of lines whose numbers are all right, and of lines right among those with a raised number."""
    net.eval(); ok = n = nr = okr = 0
    with torch.no_grad():
        for x, labs in val:
            p = net(x.to(dev)).float().softmax(-1).cpu().numpy()
            for q, l in zip(p, labs):
                g = N.split(N.decode(q)[0]) == N.split(l); n += 1; ok += g
                if any(c in N.RAISED for c in l):
                    nr += 1; okr += g
    net.train()
    return 100 * ok / max(n, 1), 100 * okr / max(nr, 1)


def train(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev == "cuda" or a.steps <= 20, "training runs on a rented GPU, not here"
    torch.manual_seed(a.seed)
    net = Net().to(dev); print("weights", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 1000) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    step, best, ck = 0, 0.0, out / "ckpt.pt"
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); step, best = c["step"], c["best"]
        print("resumed at", step, flush=True)
    vp = out / "val.pt"
    if vp.exists():
        val = torch.load(vp, weights_only=False)
    else:
        L = Lines(987654); items = sorted((L.at() for _ in range(a.val)), key=lambda t: t[0].shape[1])
        val = [(collate([(im, [1]) for im, _ in items[i:i + 64]])[0], [l for _, l in items[i:i + 64]]) for i in range(0, len(items), 64)]
        torch.save(val, vp)
    dl = iter(DataLoader(Stream(a.seed + step, a.bs, a.real_dir, a.repeat), batch_size=None, num_workers=a.workers,
                         prefetch_factor=4 if a.workers else None, multiprocessing_context="spawn" if a.workers else None, timeout=900 if a.workers else 0))
    ctc, run, t0, lines, waited = nn.CTCLoss(blank=0, zero_infinity=True), [], time.time(), 0, 0.0
    log = open(out / "log.jsonl", "a")
    while step < a.steps:
        tq = time.time(); x, y, yl = next(dl); waited += time.time() - tq
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            z = net(x.to(dev, non_blocking=True))
        lp = z.float().log_softmax(-1).permute(1, 0, 2)
        loss = ctc(lp, y.to(dev), torch.full((x.shape[0],), lp.shape[0], dtype=torch.long), yl)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        step += 1; lines += x.shape[0]; run.append(loss.item())
        if step % 200 == 0:
            el = time.time() - t0
            print(f"step {step} loss {np.mean(run):.4f} {lines / el:.0f} lines/s waiting {100 * waited / el:.0f}%", flush=True)
            run, lines, waited, t0 = [], 0, 0.0, time.time()
        if step % a.eval_every == 0 or step == a.steps:
            ok, okr = evaluate(net, val, dev); print(f"step {step} lines with every number right {ok:.2f}%, with a raised one {okr:.2f}%", flush=True)
            log.write(json.dumps(dict(step=step, ok=ok, raised=okr)) + "\n"); log.flush()
            torch.save(net.state_dict(), out / "last.pt")
            if ok > best:
                best = ok; torch.save(net.state_dict(), out / "best.pt")
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, best=best), out / "ckpt.pt.part")
            os.replace(out / "ckpt.pt.part", ck); t0, lines, waited = time.time(), 0, 0.0
    print("done", step, "best", best, flush=True); os._exit(0)


def export(weights, out):
    """ONNX with half-precision weights, widened on loading: half the download, the same reading."""
    import onnx, onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    net = Net(); net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)); net.eval()
    m = nn.Sequential(net, nn.Softmax(-1)).eval(); x = torch.randn(2, 1, N.HIGH, 256)
    torch.onnx.export(m, x, out, input_names=["x"], output_names=["p"], opset_version=17, dynamo=False,
                      dynamic_axes={"x": {0: "n", 3: "w"}, "p": {0: "n", 1: "t"}})
    m.eval()        # the export puts it back in training mode
    g = onnx.load(out); casts = []
    for t in list(g.graph.initializer):
        a = numpy_helper.to_array(t)
        if a.dtype == np.float32 and a.size > 16:
            g.graph.initializer.remove(t); g.graph.initializer.append(numpy_helper.from_array(a.astype(np.float16), t.name + "_h"))
            casts.append(helper.make_node("Cast", [t.name + "_h"], [t.name], to=TensorProto.FLOAT))
    for c in reversed(casts):
        g.graph.node.insert(0, c)
    onnx.checker.check_model(g); onnx.save(g, out)
    y = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})[0]
    print(out, Path(out).stat().st_size, "bytes, largest difference from the trained net", float(np.abs(y - m(x).detach().numpy()).max()))


def look(out, n):
    import cv2
    L, rows, t = Lines(4242, real=load_real("real-tall") if paths.sub("real-tall").exists() else []), [], time.time()
    items = [L.at() for _ in range(n)]; print(f"{n / (time.time() - t):.0f} lines/s, one core")
    for im, l in items:
        p = np.full((N.HIGH + 26, 1200), 255, np.uint8); w = min(1200, im.shape[1]); h = min(N.HIGH, im.shape[0]); p[:h, :w] = im[:h, :w]
        t = re.sub(f"[{N.RAISED}]+", lambda m: "^" + N.lower(m.group()) + "^", l).replace("٫", "d").replace("٬", "k")
        cv2.putText(p, t, (4, N.HIGH + 18), 0, .55, 0, 1); rows.append(p)
    cv2.imwrite(out, np.vstack(rows))


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(*sys.argv[2:4])
    elif sys.argv[1] == "look":
        look(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
    else:
        p = argparse.ArgumentParser(); p.add_argument("what"); p.add_argument("--out", required=True)
        p.add_argument("--steps", type=int, default=24000); p.add_argument("--bs", type=int, default=128); p.add_argument("--lr", type=float, default=2e-3)
        p.add_argument("--workers", type=int, default=16); p.add_argument("--val", type=int, default=3000); p.add_argument("--eval-every", type=int, default=1000)
        p.add_argument("--seed", type=int, default=71); p.add_argument("--repeat", type=int, default=2); p.add_argument("--real-dir", default="")
        train(p.parse_args())

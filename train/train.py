"""Fine-tune the PP-OCRv5 `arabic` mobile reader on generated Persian and Dari lines (CTC). Runs on a GPU; the
Nastaliq reader can also train on an Apple GPU.

    python -m train.train --out RUN_DIR --init START.pt [--steps 16000] [--bs 128] [--lr 2e-4] [--workers 16] [--compile]
    python -m train.train --out RUN_DIR --init START.pt --real 0.3 --real-dir own      # with lines of your own (docs/train-further.md)
    python -m train.train ... --dry-run      # everything up to the first step, and no step: is all there, does the data flow?
    python -m train.train --out RUN_DIR --init START.pt --stream nastaliq [--pool 1] [--stretch 1.5] --device mps

--stream nastaliq draws lines from generator/nastaliq.py (85 % Nastaliq, 15 % the ordinary stream); --pool 1 sets the
pooling stride before the neck to 1 (a step every 4 px, train/model_io.py); --stretch draws every line, the validation
lines too, that many times as wide. On "mps" the CTC loss runs on the Apple GPU too: in PyTorch 2.16 it gives the CPU's
loss and gradients to 7e-8 and takes 7.8 ms against 47 for a batch of 64 lines of 167 steps (2026-12-18).

Data: generator.generate.Generator, line i of a seeded stream per DataLoader worker (seed * 1000 + worker id), so
the stream is endless and no two workers repeat. Batches are bucketed by width (a buffer of 32 batches sorted by
width, at most --bs lines and MAX_COLS padded columns each) and padded with 0 in normalised space, as the reader
pads a batch to its widest crop. Loss: CTC over the full padded width (the reader decodes the padded tail too, so
the model must learn blanks there). AdamW, linear warm-up then cosine; BatchNorm statistics frozen.

Every --eval-every steps: greedy-CTC CER on a fixed synthetic validation set (val.pt, a seed no worker uses), and
the save point: last.pt (weights), ckpt.pt (weights, optimiser, schedule, step), best.pt; a rerun with the same
--out continues from ckpt.pt. --init starts from another run's weights with a new schedule (train/from_onnx.py
rebuilds them from a released ONNX file). No evaluation set is looked at during training.

Every 100 steps the log gives lines a second over those 100 steps and the share of that time spent waiting for the
generator: near 0 the GPU sets the pace, near 1 the CPUs do. (Run j4 logged a running average since the start,
compile time included, and could not tell which; 2026-11-26.)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from khatkhan import alphabet, paths
from train import model_io
from train.model_io import stock_path

MAX_COLS = 128 * 448     # the converted graph keeps every activation; 128 full-width lines do not fit in 24 GB
VAL_SEED = 987654


class Stream(IterableDataset):
    def __init__(self, seed, bs, bucket, books=0.0, scans=0.0, real=0.0, agreed=0.0, stream="plain", stretch=1.0,
                 real_dir="real", agreed_dir="agreed", points=False, narrow=0.0,
                 note_cut=0.0):
        self.seed, self.bs, self.bucket, self.books, self.scans, self.real = seed, bs, bucket, books, scans, real
        self.agreed, self.stream, self.stretch, self.real_dir = agreed, stream, stretch, real_dir
        self.agreed_dir, self.points, self.narrow, self.note_cut = agreed_dir, points, narrow, note_cut
        assert not (points and stream == "nastaliq"), "--points is for the plain stream"
        # a share asked for and no lines there: the stream would quietly fill it with generated ones
        for share, d in ((real, real_dir), (agreed, agreed_dir)):
            assert not share or any(paths.sub(d).rglob("*.pkl")), f"a share of {d} asked for, no lines in {paths.sub(d)}"

    def __iter__(self):
        import cv2
        from generator.generate import Generator
        # one thread per worker: OpenCV starts one per visible core (17 on a 4090 pod capped at 17.85 CPUs), and the
        # workers then throttle each other: 26 lines/s per process with them, 42 with one (run j4, 2026-11-26)
        cv2.setNumThreads(1)
        wi = torch.utils.data.get_worker_info()
        seed = self.seed * 1000 + (wi.id if wi else 0)
        if self.stream == "nastaliq":
            from generator.nastaliq import Nastaliq
            gen = Nastaliq(seed, self.stretch)
        else:
            assert self.stretch == 1.0, "--stretch is for the Nastaliq stream"
            from generator import render
            render.NOTE_CUT = self.note_cut
            gen = Generator(seed, points=self.points)
        i, rng = 0, random.Random(seed)
        _, idx = alphabet.load()
        # book lines (generator/books.py): a page gives a dozen or more lines, kept in a queue and handed out one at
        # a time among the generated ones
        books, queue = None, []
        if self.books > 0:
            from generator.books import Books
            books = Books(seed)
        # simulated scans of generated pages (generator/scanned.py), made ahead into KHATKHAN_DATA/scans: each worker
        # holds its own share of the shards, so no two workers repeat a line and memory stays a shard or two each
        scans = []
        if self.scans > 0:
            from generator.scanned import load
            shards = sorted(paths.sub("scans").glob("*.pkl"))
            n = wi.num_workers if wi else 1
            scans = load(shards[(wi.id if wi else 0)::n])
            rng.shuffle(scans)
        # real book lines matched to their typed text (generator/realbooks.py), KHATKHAN_DATA/real/<source>/<book>.pkl:
        # each worker holds every n-th book file, so memory stays a share of the whole. --real-dir real-halfspace takes
        # the same lines with each half-space, space and join as printed (generator/halfspace.py)
        real = []
        if self.real > 0:
            from generator.realbooks import load as load_real
            files = sorted(f for f in paths.sub(self.real_dir).rglob("*.pkl") if "measure" not in f.parts)
            n, k = (wi.num_workers, wi.id) if wi else (1, 0)
            if len(files) >= n:
                for f in files[k::n]:
                    real += [r[:2] for r in load_real(f)]
            else:
                # fewer files than workers, as with one set of somebody's own lines (generator/own.py): shared out by
                # line, or by file most workers would have none and quietly draw generated lines in their place
                every = [r[:2] for f in files for r in load_real(f)]
                real = every[k::n] or every
            rng.shuffle(real)
        # old-print lines whose readers agree (generator/agreed.py), KHATKHAN_DATA/agreed/*.pkl: few and small, so each
        # worker takes every n-th line of all of them
        agreed = []
        if self.agreed > 0:
            from generator.agreed import load as load_agreed
            n = wi.num_workers if wi else 1
            for f in sorted(paths.sub(self.agreed_dir).glob("*.pkl")):
                agreed += [r[:2] for r in load_agreed(f)[(wi.id if wi else 0)::n]]
            rng.shuffle(agreed)
        si = ri = ai = 0
        buf = []
        while True:
            i += 1
            r = rng.random()
            if scans and r < self.scans:
                jpg, vis = scans[si % len(scans)][:2]; si += 1
                if any(c not in idx for c in vis):     # a form page's ■ and the like, outside the alphabet (k4b, 2026-11-27)
                    continue
                im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            elif real and r < self.scans + self.real:
                jpg, vis = real[ri % len(real)]; ri += 1
                if any(c not in idx for c in vis):
                    continue
                im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            elif agreed and r < self.scans + self.real + self.agreed:
                jpg, vis = agreed[ai % len(agreed)]; ai += 1
                if any(c not in idx for c in vis):
                    continue
                im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            elif books is not None and r < self.scans + self.real + self.agreed + self.books:
                while not queue:
                    queue = [(c, v) for c, v, _ in books.page()[0]]
                im, vis = queue.pop()
            else:
                im, vis, _ = gen.at(i)
            y = alphabet.encode(vis, idx)
            if self.narrow and rng.random() < self.narrow:
                im = squeeze(im, y, rng.uniform(*NARROW))
            buf.append((im, y))
            if len(buf) >= 32 * self.bs:
                buf.sort(key=lambda b: b[0].shape[1])
                batches, cur = [], []
                for b in buf:
                    w = int(math.ceil(b[0].shape[1] / self.bucket) * self.bucket)
                    if cur and (len(cur) >= self.bs or (len(cur) + 1) * w > MAX_COLS):
                        batches.append(cur); cur = []
                    cur.append(b)
                if cur:
                    batches.append(cur)
                rng.shuffle(batches)
                for b in batches:
                    yield collate(b, self.bucket)
                buf = []


# Type set narrow: k6 loses letters on it, 9.9 wrong in 100 on lines squeezed to 1-0.6 of their width
# against 4.9 when the dense ones are drawn wider for it. A step every 8 px must still leave room for every letter and a
# blank between two alike, with a tenth to spare: a line with less is squeezed only as far as that.
NARROW = (0.6, 0.95)


def squeeze(im, y, by):
    import cv2
    w = im.shape[1]
    need = 8 * 1.1 * (len(y) + sum(a == b for a, b in zip(y, y[1:])))
    to = int(round(max(w * by, need)))
    return im if to >= w else cv2.resize(im, (to, im.shape[0]), interpolation=cv2.INTER_AREA)


def collate(items, bucket=8):
    W = max(16, max(int(math.ceil(im.shape[1] / bucket) * bucket) for im, _ in items))
    x = np.zeros((len(items), 3, 48, W), np.float32)
    for k, (im, _) in enumerate(items):
        a = im[:, :, ::-1].astype(np.float32) / 255.0           # BGR -> RGB, as the reader
        x[k, :, :, :im.shape[1]] = ((a - 0.5) / 0.5).transpose(2, 0, 1)
    tg = [t for _, t in items]
    return torch.from_numpy(x), torch.tensor([c for t in tg for c in t], dtype=torch.long), torch.tensor([len(t) for t in tg])


def greedy(logits, chars):
    table = alphabet.table(chars)
    out = []
    for row in logits.argmax(-1).cpu().numpy():
        s, prev = [], -1
        for b in row:
            if b != 0 and b != prev:
                s.append(table[b])
            prev = b
        out.append("".join(s))
    return out


def evaluate(model, val, chars, device):
    from rapidfuzz.distance import Levenshtein
    model.eval()
    edits = n = exact = 0
    with torch.no_grad():
        for x, labels in val:
            for p, l in zip(greedy(model(x.to(device)).float(), chars), labels):
                edits += Levenshtein.distance(p, l); n += len(l); exact += p == l
    model.train()
    lines = sum(len(ls) for _, ls in val)
    return 100 * edits / max(n, 1), 100 * exact / max(lines, 1)


def make_val(n, bs, seed=VAL_SEED, stream="plain", stretch=1.0):
    from generator.generate import Generator
    if stream == "nastaliq":
        from generator.nastaliq import Nastaliq
        gen = Nastaliq(seed, stretch)
    else:
        gen = Generator(seed)
    items = sorted((gen.at(i)[:2] for i in range(n)), key=lambda t: t[0].shape[1])
    return [(collate([(im, [1]) for im, _ in items[i:i + bs]])[0], [v for _, v in items[i:i + bs]]) for i in range(0, n, bs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--val", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--compile", action="store_true")
    ap.add_argument("--bucket", type=int, default=8, help="pad batch widths to a multiple of this (fewer shapes to compile)")
    ap.add_argument("--static", action="store_true", help="with --compile: one graph per padded width (torch 2.8 cannot trace dynamic Reshape)")
    ap.add_argument("--init", default=None, help="start from these weights (a state dict), new schedule")
    ap.add_argument("--books", type=float, default=0.0, help="share of lines from simulated book pages (generator/books.py)")
    ap.add_argument("--scans", type=float, default=0.0, help="share of lines from the simulated-scan cache (generator/scanned.py)")
    ap.add_argument("--real", type=float, default=0.0, help="share of lines from real scans, matched to their text (generator/realbooks.py) or your own (generator/own.py)")
    ap.add_argument("--real-dir", default="real", help="KHATKHAN_DATA folder of those lines: real, real-halfspace (generator/halfspace.py), or own")
    ap.add_argument("--agreed-dir", default="agreed", help="KHATKHAN_DATA folder of those lines: agreed, or agreed-clean (generator/packed.py)")
    ap.add_argument("--points", action="store_true", help="more decimal numbers, most with a full stop; validation lines stay the old ones")
    ap.add_argument("--narrow", type=float, default=0.0, help="share of all lines squeezed to 0.6-0.95 of their width")
    ap.add_argument("--note-cut", type=float, default=0.0, help="share of raised note numbers with part of their top cut off, as on real pages")
    ap.add_argument("--agreed", type=float, default=0.0, help="share of old-print lines whose readers agree (generator/agreed.py)")
    ap.add_argument("--stream", choices=["plain", "nastaliq"], default="plain", help="generator.generate or generator.nastaliq")
    ap.add_argument("--pool", type=int, default=2, help="the pooling stride before the neck: 2 = a step every 8 px, 1 = every 4")
    ap.add_argument("--stretch", type=float, default=1.0, help="draw every line this many times as wide (Nastaliq stream)")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: cuda, else mps, else cpu)")
    ap.add_argument("--dry-run", action="store_true", help="stop before the first step: checks the data, the start weights and the workers; trains nothing")
    a = ap.parse_args()
    from generator.generate import missing
    if gone := missing():
        raise SystemExit("training draws generated lines too, and for them this computer lacks:\n  " + "\n  ".join(gone))
    if not stock_path().exists():
        raise SystemExit(f"no {stock_path()}: PaddleOCR's published reader, whose layers the training takes over (docs/data.md)")
    from generator.lines import Exclude
    # said here once, and not in every worker. A run on scanned books or on lines read by AI models, as the released readers'
    # were, does not start without the whole filter; one on somebody's own lines is only told what is not filtered.
    Exclude.load(strict=bool(a.agreed or (a.real and a.real_dir != "own")))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    chars, _ = alphabet.load()
    model = model_io.load_stock(stock_path(), pool=(model_io.POOL[0], a.pool)).to(device)
    if a.init:
        model.load_state_dict(model_io.grow(torch.load(a.init, map_location=device, weights_only=True), model.state_dict()))
    model.train()
    params = list(model.parameters())
    raw = model
    if a.compile:   # fuses onnx2torch's elementwise ops: 476 -> 1,464 lines/s on an RTX 4090
        torch._dynamo.config.cache_size_limit = 64   # each batch width is a shape; at the default 8 j4 fell back to eager
        model = torch.compile(model, dynamic=not a.static)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    start = 0
    ck = out / "ckpt.pt"
    if ck.exists():
        c = torch.load(ck, map_location=device, weights_only=False)
        raw.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); start = c["step"]
        print(f"resumed at step {start}", flush=True)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    t0 = time.time()
    vp = out / "val.pt"
    if vp.exists():
        val = torch.load(vp, weights_only=False)
    else:
        val = make_val(a.val, 64, stream=a.stream, stretch=a.stretch); torch.save(val, vp)
    print(f"val {sum(len(l) for _, l in val)} lines ready in {time.time() - t0:.0f}s", flush=True)
    log = open(out / "log.jsonl", "a")
    if not start:
        cer0, ex0 = evaluate(model, val, chars, device)
        print(f"step 0 val CER {cer0:.2f}% exact {ex0:.1f}%", flush=True)
        log.write(json.dumps(dict(step=0, val_cer=cer0, val_exact=ex0)) + "\n"); log.flush()
        best = cer0
    else:
        best = min(json.loads(l)["val_cer"] for l in open(out / "log.jsonl"))
    # spawn, not fork: k2's first start forked the workers from a main process holding ~280 threads (the compiler's)
    # and every worker sat in a futex with the GPU idle for 30 minutes (2026-11-27). The timeout turns any such stall
    # into an error instead of a silently billed pod.
    dl = DataLoader(Stream(a.seed + start, a.bs, a.bucket, a.books, a.scans, a.real, a.agreed, a.stream, a.stretch, a.real_dir,
                           a.agreed_dir, a.points, a.narrow, a.note_cut),
                    batch_size=None, num_workers=a.workers, prefetch_factor=4,
                    persistent_workers=True, multiprocessing_context="spawn", timeout=600)
    step, run, lines, waited, tw = start, [], 0, 0.0, time.time()
    it = iter(dl)
    if a.dry_run:
        x, tg, tl = next(it)
        print(f"dry run: first batch {tuple(x.shape)}, {len(tg)} letters; no step was made and nothing was trained", flush=True)
        os._exit(0)
    while step < a.steps:
        tq = time.time()
        x, tg, tl = next(it)
        waited += time.time() - tq
        x = x.to(device, non_blocking=True)
        lp = model(x).float().log_softmax(-1).permute(1, 0, 2)       # T, N, C; fp32 (bf16 gained nothing)
        il = torch.full((x.shape[0],), lp.shape[0], dtype=torch.long)
        loss = ctc(lp, tg.to(device), il.to(device), tl.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step(); sched.step()
        step += 1; lines += x.shape[0]; run.append(loss.item())
        if step % 100 == 0:
            el = time.time() - tw
            print(f"step {step} loss {np.mean(run):.4f} lr {sched.get_last_lr()[0]:.2e} {lines / el:.0f} lines/s "
                  f"waiting for data {100 * waited / el:.0f}%", flush=True)
            run, lines, waited, tw = [], 0, 0.0, time.time()
        if step % a.eval_every == 0 or step == a.steps:
            cer, ex = evaluate(model, val, chars, device)
            print(f"step {step} val CER {cer:.2f}% exact {ex:.1f}%", flush=True)
            log.write(json.dumps(dict(step=step, val_cer=cer, val_exact=ex, s=time.time() - t0)) + "\n"); log.flush()
            torch.save(raw.state_dict(), out / "last.pt")
            torch.save(dict(model=raw.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step), out / "ckpt.pt.part")
            os.replace(out / "ckpt.pt.part", out / "ckpt.pt")
            if cer < best:
                best = cer; torch.save(raw.state_dict(), out / "best.pt")
            tw, lines, waited = time.time(), 0, 0.0
    print("done", step, "best val CER", best, flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()

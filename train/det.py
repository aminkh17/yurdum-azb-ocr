"""Fine-tune the line finder (PP-OCRv6 small det) on generated pages, and export it to ONNX.

    python -m train.det train --init DIR --out RUN [--steps 8000 --bs 16 --lr 1e-4 --workers 28]
    python -m train.det export RUN/step_N.pt OUT_DIR [--init DIR]     # OUT_DIR/inference.onnx (+ inference.yml copied)

DIR is the Hugging Face safetensors copy of PP-OCRv6 small det (PaddlePaddle/PP-OCRv6_small_det_safetensors, Apache
2.0), loaded with transformers; on PersianML image_034 its map equals the published ONNX file's to 1e-4 (2026-11-27).
That copy is only the probability branch, which is all the line finding uses (khatkhan/reader.py db_postprocess), so it
is trained on the probability map alone: Dice plus binary cross-entropy with hard negatives 3:1 (as in the DB paper),
on boxes shrunk by DB's rule (offset = area * (1 - 0.4^2) / perimeter). Pages come from generator/pages.py, made on
the fly by the data workers, four 640 x 640 crops each at a random scale 0.6-1.4.

Every evaluation step saves step_N.pt: generated validation pages say whether it learns, real pages say whether it
helps, and the checkpoint is chosen on half of PersianML's printed pages and reported on the other half too.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyclipper
import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader, IterableDataset

MEAN = np.float32([0.485, 0.456, 0.406]); STD = np.float32([0.229, 0.224, 0.225])
CROP = 640
SHRINK = 0.4


def targets(quads, ignore, shape):
    """(gt, mask) float32 maps: gt 1 inside shrunk boxes; mask 0 over ignored boxes and boxes too thin to shrink."""
    gt = np.zeros(shape, np.float32); mask = np.ones(shape, np.float32)
    for q, ig in zip(quads, ignore):
        poly = q.astype(np.float64)
        area = abs(cv2.contourArea(poly.astype(np.float32)))
        peri = cv2.arcLength(poly.astype(np.float32), True)
        if ig or area < 4 or peri <= 0:
            cv2.fillPoly(mask, [q.astype(np.int32)], 0); continue
        d = area * (1 - SHRINK ** 2) / peri
        pc = pyclipper.PyclipperOffset(); pc.AddPath([tuple(p) for p in poly.round().astype(int)], pyclipper.JT_ROUND,
                                                     pyclipper.ET_CLOSEDPOLYGON)
        s = pc.Execute(-d)
        if not s:
            cv2.fillPoly(mask, [q.astype(np.int32)], 0); continue
        cv2.fillPoly(gt, [np.array(s[0], np.int32)], 1)
    return gt, mask


def norm(img):
    x = img[:, :, ::-1].astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def crops(img, quads, ignore, rng, k=4):
    """k random crops (CROP x CROP, padded with grey) at a random scale, with their targets."""
    out = []
    s = rng.uniform(0.6, 1.4)
    im = cv2.resize(img, (max(int(img.shape[1] * s), 8), max(int(img.shape[0] * s), 8)))
    q = quads * s
    h, w = im.shape[:2]
    for _ in range(k):
        # three crops in four start at a text box, so most crops hold text; the rest anywhere
        if len(q) and rng.random() < 0.75:
            c = q[rng.randrange(len(q))].mean(0)
            x0 = int(np.clip(c[0] - rng.uniform(0, CROP), 0, max(0, w - CROP))); y0 = int(np.clip(c[1] - rng.uniform(0, CROP), 0, max(0, h - CROP)))
        else:
            x0 = rng.randint(0, max(0, w - CROP)); y0 = rng.randint(0, max(0, h - CROP))
        c = np.full((CROP, CROP, 3), 128, np.uint8)
        part = im[y0:y0 + CROP, x0:x0 + CROP]
        c[:part.shape[0], :part.shape[1]] = part
        qq = q - np.float32([x0, y0]) if len(q) else q
        gt, mask = targets(qq, ignore, (CROP, CROP))
        mask[part.shape[0]:, :] = 0; mask[:, part.shape[1]:] = 0
        out.append((norm(c), gt, mask))
    return out


class Stream(IterableDataset):
    def __init__(self, seed, bs, split="train"):
        self.seed, self.bs, self.split = seed, bs, split

    def __iter__(self):
        from generator.pages import Pages
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        P = Pages(self.seed * 1000 + wid, self.split)
        rng = random.Random(self.seed * 7919 + wid)
        i, buf = 0, []
        while True:
            img, quads, ign = P.at(i); i += 1
            buf += crops(img, quads, ign, rng)
            while len(buf) >= self.bs:
                b, buf = buf[:self.bs], buf[self.bs:]
                yield (torch.from_numpy(np.stack([x[0] for x in b])), torch.from_numpy(np.stack([x[1] for x in b])),
                       torch.from_numpy(np.stack([x[2] for x in b])))


def loss_fn(p, gt, mask):
    p = p.float().clamp(1e-6, 1 - 1e-6)
    bce = Fn.binary_cross_entropy(p, gt, reduction="none")
    pos = (gt * mask) > 0; neg = ((1 - gt) * mask) > 0
    npos = int(pos.sum()); nneg = min(int(neg.sum()), 3 * max(npos, 1))
    lneg = bce[neg].topk(nneg).values if nneg else bce.new_zeros(1)
    l_bce = (bce[pos].sum() + lneg.sum()) / (npos + nneg + 1e-6)
    inter = (p * gt * mask).sum(); dice = 1 - 2 * inter / ((p * mask).sum() + (gt * mask).sum() + 1e-6)
    return l_bce + dice, l_bce.item(), dice.item()


def load(init, device):
    from transformers import PPOCRV6SmallDetForObjectDetection as M
    return M.from_pretrained(init).to(device)


def evaluate(model, val, device):
    model.eval(); tot, tp, fp, fn = 0.0, 0, 0, 0
    with torch.no_grad():
        for x, gt, mask in val:
            p = model(x.to(device)).last_hidden_state[:, 0]
            l, _, _ = loss_fn(p, gt.to(device), mask.to(device)); tot += l.item()
            b = (p > 0.2).float(); g = gt.to(device); m = mask.to(device)
            tp += int((b * g * m).sum()); fp += int((b * (1 - g) * m).sum()); fn += int(((1 - b) * g * m).sum())
    model.train()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return tot / len(val), 100 * f1


def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--init", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--val", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    model = load(a.init, device); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    start = 0
    ck = out / "ckpt.pt"
    if ck.exists():
        c = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); start = c["step"]
        print(f"resumed at step {start}", flush=True)
    vp = out / "val.pt"
    if vp.exists():
        val = torch.load(vp, weights_only=False)
    else:     # validation crops from a seed of their own, made once (the test fonts are not on the training machine: FONTS.md)
        it = iter(Stream(99_999, 16)); val = [next(it) for _ in range(max(1, a.val // 4))]; torch.save(val, vp)
    log = open(out / "log.jsonl", "a")
    if not start:
        vl, f1 = evaluate(model, val, device)
        print(f"step 0 val loss {vl:.4f} pixel F1 {f1:.1f}", flush=True)
        log.write(json.dumps(dict(step=0, val_loss=vl, f1=f1)) + "\n"); log.flush()
    dl = DataLoader(Stream(a.seed + start, a.bs), batch_size=None, num_workers=a.workers, prefetch_factor=4,
                    persistent_workers=True, multiprocessing_context="spawn", timeout=600)
    step, run, waited, tw = start, [], 0.0, time.time()
    it = iter(dl)
    while step < a.steps:
        tq = time.time(); x, gt, mask = next(it); waited += time.time() - tq
        x, gt, mask = x.to(device, non_blocking=True), gt.to(device), mask.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            p = model(x).last_hidden_state[:, 0]
        loss, lb, ld = loss_fn(p, gt, mask)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step(); step += 1; run.append((loss.item(), lb, ld))
        if step % 50 == 0:
            el = time.time() - tw; r = np.mean(run, 0)
            print(f"step {step} loss {r[0]:.4f} (bce {r[1]:.4f} dice {r[2]:.4f}) lr {sched.get_last_lr()[0]:.2e} "
                  f"{50 / el:.1f} steps/s waiting for data {100 * waited / el:.0f}%", flush=True)
            run, waited, tw = [], 0.0, time.time()
        if step % a.eval_every == 0 or step == a.steps:
            vl, f1 = evaluate(model, val, device)
            print(f"step {step} val loss {vl:.4f} pixel F1 {f1:.1f}", flush=True)
            log.write(json.dumps(dict(step=step, val_loss=vl, f1=f1)) + "\n"); log.flush()
            torch.save(model.state_dict(), out / f"step_{step}.pt")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step), out / "ckpt.pt.part")
            os.replace(out / "ckpt.pt.part", out / "ckpt.pt")
            tw, waited = time.time(), 0.0
    print("done", step, flush=True)
    os._exit(0)


def export(weights, out_dir, init):
    import shutil
    model = load(init, "cpu"); model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)); model.eval()

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, x):
            return self.m(x).last_hidden_state

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    # the reference first: computed after the export it differed by up to 1.0 from the file, which matched a fresh
    # load to 1e-5 (2026-11-27)
    x = np.random.default_rng(0).normal(0, 1, (1, 3, 480, 704)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).last_hidden_state.numpy()
    torch.onnx.export(Wrap(model), torch.zeros(1, 3, 640, 640), str(out / "inference.onnx"), input_names=["x"],
                      output_names=["prob"], dynamic_axes={"x": {0: "n", 2: "h", 3: "w"}, "prob": {0: "n", 2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)
    shutil.copy(Path(init) / "inference.yml", out / "inference.yml")
    import onnxruntime as ort
    s = ort.InferenceSession(str(out / "inference.onnx"), providers=["CPUExecutionProvider"])
    print("exported", out / "inference.onnx", "max diff to torch %.5f" % np.abs(s.run(None, {"x": x})[0] - ref).max())


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "export":
        init = sys.argv[sys.argv.index("--init") + 1] if "--init" in sys.argv else None
        if init is None:
            from khatkhan import paths
            init = str(paths.sub("models", "det", "PP-OCRv6_small_det_torch"))
        export(sys.argv[2], sys.argv[3], init)

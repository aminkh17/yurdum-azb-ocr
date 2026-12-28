"""Write trained weights back into the published ONNX graph, and check the file reads as the trained model does.

    python -m train.export RUN_DIR/best.pt OUT_DIR [--pool 1] [--stretch 1.5]

Rather than re-export from PyTorch (onnx2torch's Reshape bakes the trace width into the graph), every trained tensor
is written into the Constant node it came from in the published arabic_PP-OCRv5_mobile_rec ONNX (opset 7, fp32,
input `x` [N,3,48,W], output softmax [N,W/8,C]). Tensors are matched to Constants by value on a freshly converted
stock model, before the trained weights are loaded; a tensor Paddle2ONNX keeps twice (layer-norm weights and their
`auto.cast` copies) is written to both. The head's Constants take the extended shape (750 classes).

--pool 1 sets the AveragePool's horizontal stride to 1 (model_io: a step every 4 px) and --stretch records how much wider
than its 48-px height the reader must draw each line; both go to OUT_DIR/rec.json, which khatkhan/reader.py reads (no
rec.json: the stock stride and no stretch). The defaults come from RUN_DIR/args.json when it holds them.

Writes OUT_DIR/rec.onnx and rec.dict.txt (one character per line; the CTC table is ["<blank>"] + lines + [" "]),
and checks the ONNX file against the PyTorch model on 200 lines (model_io.check_lines): the largest probability difference and
identical greedy readings. Prints the file's SHA-256, by which releases pin it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from khatkhan import alphabet
from train import model_io
from train.model_io import stock_path


def mapping(stock):
    """torch tensor name -> stock Constant output names holding the same value."""
    fresh = model_io.load_stock(stock, n_added=0)
    m = model_io._surgery(onnx.load(str(stock)), 0)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    inits = {k: v for k, v in inits.items() if v.dtype == np.float32}
    by_shape = {}
    for k, v in inits.items():
        by_shape.setdefault(v.shape, []).append(k)
    out = {}
    for name, t in fresh.state_dict().items():
        a = t.detach().numpy()
        if a.dtype != np.float32 or a.size <= 1:
            continue
        c = [k for k in by_shape.get(a.shape, []) if np.array_equal(inits[k], a)]
        if c:
            out[name] = c
    return out


def constant_source(g):
    """name -> the Constant node behind it, through Identity copies."""
    const = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
    ident = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}

    def source(name):
        while name not in const and name in ident:
            name = ident[name]
        return const.get(name)
    return source


def write(state, stock, out_onnx, pool=model_io.POOL):
    mp = mapping(stock)
    raw = onnx.load(str(stock))
    g = raw.graph
    if tuple(pool) != model_io.POOL:
        model_io.set_pool(g, pool)
    source = constant_source(g)
    written, missing = set(), []
    for tname, names in mp.items():
        val = state[tname].detach().cpu().float().numpy()
        nodes = {id(n): n for n in (source(x) for x in names) if n is not None}
        if not nodes:
            missing.append(tname); continue
        for n in nodes.values():
            n.attribute[0].t.CopyFrom(numpy_helper.from_array(val.astype(np.float32), n.output[0]))
            written.add(n.output[0])
    trained = [k for k, v in state.items() if v.dtype == torch.float32 and v.numel() > 1]
    unmapped = [k for k in trained if k not in mp]
    assert not missing and not unmapped, (missing, unmapped)
    g.output[0].type.tensor_type.shape.dim[-1].dim_value = len(alphabet.load()[0]) + 2
    del g.value_info[:]
    onnx.checker.check_model(raw)
    onnx.save(raw, str(out_onnx))
    return len(written)


def check(rec, out_onnx, n=200, stretch=1.0):
    from train.train import collate, greedy
    chars, _ = alphabet.load()
    items = model_io.check_lines(n, 4242)
    if stretch != 1.0:
        import cv2
        items = [cv2.resize(im, (max(1, round(im.shape[1] * stretch)), im.shape[0])) for im in items]
    s = model_io.session(out_onnx)
    worst, same = 0.0, 0
    rec = rec.eval()
    for i in range(0, n, 8):
        x, _, _ = collate([(im, [1]) for im in items[i:i + 8]])
        a = s.run(None, {"x": x.numpy()})[0]
        with torch.no_grad():
            b = torch.softmax(rec(x), -1).numpy()
        worst = max(worst, float(np.abs(a - b).max()))
        same += sum(p == q for p, q in zip(greedy(torch.from_numpy(a), chars), greedy(torch.from_numpy(b), chars)))
    return worst, same, n


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out_dir")
    ap.add_argument("--pool", type=int, default=None); ap.add_argument("--stretch", type=float, default=None)
    a = ap.parse_args()
    ckpt, out_dir = Path(a.ckpt), Path(a.out_dir)
    run = json.loads((ckpt.parent / "args.json").read_text()) if (ckpt.parent / "args.json").exists() else {}
    pool = (model_io.POOL[0], a.pool if a.pool is not None else run.get("pool", model_io.POOL[1]))
    stretch = a.stretch if a.stretch is not None else run.get("stretch", 1.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    out = out_dir / "rec.onnx"
    k = write(state, stock_path(), out, pool)
    (out_dir / "rec.dict.txt").write_text("\n".join(alphabet.load()[0]), encoding="utf-8")
    meta = out_dir / "rec.json"
    if tuple(pool) != model_io.POOL or stretch != 1.0:
        meta.write_text(json.dumps(dict(pool=list(pool), step_px=model_io.step_px(pool), stretch=stretch)) + "\n")
    elif meta.exists():
        meta.unlink()
    rec = model_io.load_stock(stock_path(), pool=pool); rec.load_state_dict(state)
    worst, same, n = check(rec, out, stretch=stretch)
    print(f"{out}: {k} constants written, {out.stat().st_size / 1e6:.1f} MB, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
    print(f"ONNX against PyTorch on {n} lines: max |dp| {worst:.2e}, identical greedy readings {same}/{n}")


if __name__ == "__main__":
    main()

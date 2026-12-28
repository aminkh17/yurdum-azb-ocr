"""Rebuild trainable weights from a released reader's ONNX file: the start of a run.

    python -m train.from_onnx MODEL_DIR/rec.onnx START.pt

A file train/export.py wrote holds every trained tensor in the stock graph's Constant nodes, so each tensor is read
back from the node export.py writes it to (export.mapping), into the layout train.py builds. Then the rebuilt model
and the ONNX file must read 40 lines alike (the same best letter at every step), or nothing is written.
It needs the ONNX file and PaddleOCR's published reader in KHATKHAN_DATA/models/stock (docs/data.md), nothing else.
Run k1 starts this way from the earlier model j4 (released to Khatkhan by version and hash, KHATKHAN_DATA/models/j4).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from train import export, model_io
from train.train import collate


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    stock = model_io.stock_path()
    for f, what in ((src, "the reader to start from"), (stock, "PaddleOCR's published reader (docs/data.md)")):
        if not os.path.exists(f):
            raise SystemExit(f"no {f}: {what}")
    model = model_io.load_stock(stock).eval()
    state = model.state_dict()
    source = export.constant_source(onnx.load(src).graph)
    mp = export.mapping(stock)
    for tname, names in mp.items():
        n = next(x for x in (source(k) for k in names) if x is not None)
        val = numpy_helper.to_array(n.attribute[0].t)
        assert val.shape == tuple(state[tname].shape), (tname, val.shape, tuple(state[tname].shape))
        state[tname] = torch.from_numpy(val.copy())
    trained = [k for k, v in state.items() if v.dtype == torch.float32 and v.numel() > 1]
    assert all(k in mp for k in trained), [k for k in trained if k not in mp]
    model.load_state_dict(state)
    sess = model_io.session(src)
    worst, differ = 0.0, 0
    for im in model_io.check_lines(40, 5):
        x = collate([(im, [1])])[0]
        y = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        with torch.no_grad():
            z = torch.softmax(model(x), -1).numpy()
        worst = max(worst, float(np.abs(z - y).max()))
        differ += int((z.argmax(-1) != y.argmax(-1)).any())
    print(f"rebuilt from {src}: max difference {worst:.2e}, lines whose best letters differ: {differ} of 40")
    if differ:
        raise SystemExit("not written")
    torch.save(state, dst)
    print("written", dst)


if __name__ == "__main__":
    main()

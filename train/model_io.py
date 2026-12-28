"""PP-OCRv5 `arabic` mobile rec: published ONNX -> trainable PyTorch, and the layout back.

The training framework here is PyTorch, not PaddlePaddle: the published ONNX inference graph
(PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx, Apache-2.0) is converted with onnx2torch, which
makes every weight trainable and reproduces the ONNX output to 1e-5 (checked in `selfcheck`).
What that gives up: the NRTR auxiliary head PaddleOCR trains with (it is not in the inference
graph; it only guides training), and BatchNorm statistics are frozen (6 BN layers are left; the
rest were folded into convolutions at export). A fine-tune needs neither.

Graph surgery before conversion:
  - Paddle2ONNX stores weights as Constant nodes (and Identity copies of them); onnx2torch wants
    initializers, so they are moved there;
  - the graph ends Add(logits) -> Flatten -> Softmax -> Reshape; training reads the logits, the
    export puts the softmax back, so a reader gets probabilities as from the stock model;
  - for the extended alphabet the final MatMul/Add gain a column per added character, inserted
    before the space class (khatkhan/alphabet.py), copied from the space column with its bias lowered;
  - `pool`: the horizontal stride of the one AveragePool before the neck (kernel [3,2], stride [3,2] in the stock
    graph). With stride [3,1] the reader gives a step every 4 px of the 48-px-high line instead of 8 (W/4 - 1
    steps): the Nastaliq reader, whose letters are 5.7 px wide where ordinary print's are 16. A stride is
    an attribute, not a weight, so every pretrained weight still fits; at width 448 it cost no measurable time
    (42 and 39 ms a line, one thread, 2026-12-17).
"""
import warnings

import onnx
import numpy as np
import torch
from onnx import numpy_helper, version_converter

from khatkhan import alphabet, paths

# onnx2torch indexes with a list, and PyTorch warns of it at the first step of every process; the checks against the ONNX
# file (selfcheck, from_onnx, export) would show it if the meaning ever changed
warnings.filterwarnings("ignore", message="Using a non-tuple sequence", category=UserWarning)

ZWNJ_BIAS_OFFSET = -4.0   # the new class starts well below space: the stock reading is unchanged


POOL = (3, 2)     # the stock AveragePool's stride: one step every 8 px


def set_pool(g, pool):
    """Set the stride of the graph's one AveragePool (its kernel stays [3, 2])."""
    pools = [n for n in g.node if n.op_type == "AveragePool"]
    assert len(pools) == 1, len(pools)
    for a in pools[0].attribute:
        if a.name == "strides":
            del a.ints[:]; a.ints.extend(pool)


def step_px(pool) -> int:
    """Pixels of the 48-px line per output step: Conv.0 and Conv.11 halve the width, the pool divides it again."""
    return 4 * pool[1]


def _surgery(m, n_added, pool=POOL):
    m = version_converter.convert_version(m, 17)
    g = m.graph
    if tuple(pool) != POOL:
        set_pool(g, pool)
    keep = []
    for n in g.node:
        if n.op_type == "Constant" and n.attribute[0].name == "value":
            g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(n.attribute[0].t), n.output[0]))
        else:
            keep.append(n)
    del g.node[:]; g.node.extend(keep)
    inits = {i.name: i for i in g.initializer}
    keep = []
    for n in g.node:
        if n.op_type == "Identity" and n.input[0] in inits:
            t = numpy_helper.from_array(numpy_helper.to_array(inits[n.input[0]]), n.output[0])
            g.initializer.append(t); inits[n.output[0]] = t
        else:
            keep.append(n)
    del g.node[:]; g.node.extend(keep)

    # the head: last Softmax's input chain back to MatMul + Add
    prod = {o: n for n in g.node for o in n.output}
    sm = [n for n in g.node if n.op_type == "Softmax"][-1]
    x = prod[sm.input[0]]
    while x.op_type in ("Flatten", "Identity", "Reshape"):
        x = prod[x.input[0]]
    assert x.op_type == "Add", x.op_type
    add = x
    mm = prod[add.input[0]] if add.input[0] in prod else prod[add.input[1]]
    while mm.op_type == "Identity":
        mm = prod[mm.input[0]]
    assert mm.op_type == "MatMul"
    wname = [i for i in mm.input if i in inits][0]
    bname = [i for i in add.input if i in inits][0]
    W = numpy_helper.to_array(inits[wname]).copy(); b = numpy_helper.to_array(inits[bname]).copy()
    assert W.shape[1] == b.shape[0] == len(alphabet.stock_chars()) + 2, (W.shape, b.shape)
    if n_added:
        sp = W.shape[1] - 1
        newW = np.concatenate([W[:, :sp]] + [W[:, sp:sp + 1]] * n_added + [W[:, sp:]], axis=1)
        newb = np.concatenate([b[:sp]] + [b[sp:sp + 1] + ZWNJ_BIAS_OFFSET] * n_added + [b[sp:]])
        for name, arr in ((wname, newW), (bname, newb)):
            i = [k for k, t in enumerate(g.initializer) if t.name == name][0]
            g.initializer[i].CopyFrom(numpy_helper.from_array(arr.astype(np.float32), name))
    # output = logits
    out = add.output[0]
    del g.output[:]
    g.output.append(onnx.helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT, ["n", "t", "c"]))
    # drop nodes after the head
    for n in [n for n in g.node if n.op_type in ("Flatten", "Softmax", "Reshape", "Shape") and _after(n, add, g)]:
        g.node.remove(n)
    ncls = W.shape[1]   # stale shapes (749 classes) from the export would contradict the new head
    vi = [v for v in g.value_info if ncls not in [d.dim_value for d in v.type.tensor_type.shape.dim]]
    del g.value_info[:]; g.value_info.extend(vi)
    m = onnx.shape_inference.infer_shapes(m); g = m.graph
    bn = {n.input[0] for n in g.node if n.op_type == "BatchNormalization"}
    vi = [v for v in g.value_info if v.name not in bn]
    del g.value_info[:]; g.value_info.extend(vi)
    for name in bn:   # onnx2torch needs the rank to pick BatchNorm2d; Paddle2ONNX left it unknown
        g.value_info.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, ["n", "c", "h", "w"]))
    return m


def _after(node, head, g):
    """True if node consumes (transitively) the head's output."""
    reach = {head.output[0]}
    changed = True
    while changed:
        changed = False
        for n in g.node:
            if any(i in reach for i in n.input) and not all(o in reach for o in n.output):
                reach.update(n.output); changed = True
    return any(i in reach for i in node.input)


def stock_path():
    """PaddleOCR's published reader, whose graph every trained reader is written back into."""
    return paths.sub("models", "stock", "inference.onnx")


def check_lines(n: int, seed: int) -> list:
    """Line pictures (48 px high, BGR) to compare two forms of one model on. Generated lines where the generator's fonts and
    text are there; else plain drawn letters and numbers, so that the comparison needs nothing but the model."""
    import random
    import cv2
    from generator.generate import Generator, missing
    if not (gone := missing()):
        gen = Generator(seed)
        return [gen.at(i)[0] for i in range(n)]
    print("the check draws plain letters and numbers: for generated lines this computer lacks\n  " + "\n  ".join(gone))
    rng, out = random.Random(seed), []
    for _ in range(n):
        s = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789 ") for _ in range(rng.randint(3, 40)))
        w, b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        im = np.full((48, w[0] + 24, 3), rng.randint(200, 255), np.uint8)
        cv2.putText(im, s, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (rng.randint(0, 90),) * 3, 2, cv2.LINE_AA)
        out.append(im)
    return out


def session(path):
    """The ONNX file, run on the CPU, without the two dozen lines about unused constants that Paddle's export makes it print."""
    import onnxruntime as ort
    opts = ort.SessionOptions(); opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Rec(torch.nn.Module):
    """logits [N, T, C] from x [N, 3, 48, W] normalised (x/255 - 0.5)/0.5, RGB."""
    def __init__(self, gm):
        super().__init__()
        self.gm = gm

    def forward(self, x):
        return self.gm(x)

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():   # BatchNorm statistics stay frozen
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) or type(m).__name__.startswith("OnnxBatchNorm"):
                m.eval()
        return self


def grow(old: dict, new: dict) -> dict:
    """Weights trained with a smaller alphabet (k1: 750 classes, before UNK) fitted to this head: each missing class
    row is the space row with the lower bias, inserted before space, as _surgery does for the stock model."""
    out = {}
    for k, v in old.items():
        t = new[k]
        if v.shape == t.shape:
            out[k] = v; continue
        dim = [i for i, (a, b) in enumerate(zip(v.shape, t.shape)) if a != b]
        assert len(dim) == 1 and t.shape[dim[0]] > v.shape[dim[0]], (k, v.shape, t.shape)
        d, n = dim[0], t.shape[dim[0]] - v.shape[dim[0]]
        sp = v.narrow(d, v.shape[d] - 1, 1)
        add = sp + (ZWNJ_BIAS_OFFSET if v.dim() == 1 else 0.0)
        out[k] = torch.cat([v.narrow(d, 0, v.shape[d] - 1)] + [add] * n + [sp], dim=d)
    return out


def _traceable_reshape():
    """onnx2torch's Reshape builds torch.Size from a shape tensor, which torch.compile (torch 2.8) cannot trace: the
    k1 pod crashed in it with dynamic and with static shapes. Reading the shape as a list of ints gives the same
    result eagerly and lets the compiler treat it as sizes."""
    import torch
    from onnx2torch.node_converters import reshape as R
    torch._dynamo.config.capture_scalar_outputs = True

    def _do_reshape(x, shape):
        dims = shape.tolist()
        return torch.reshape(x, [x.shape[i] if d == 0 else d for i, d in enumerate(dims)])
    R.OnnxReshape._do_reshape = staticmethod(_do_reshape)


def load_stock(onnx_path, n_added=len(alphabet.ADDED), pool=POOL):
    import onnx2torch
    _traceable_reshape()
    m = _surgery(onnx.load(str(onnx_path)), n_added, pool)
    gm = onnx2torch.convert(m)
    # weights onnx2torch kept as buffers (MatMul/Add/Mul constants in the SVTR neck and the head)
    # become parameters, so the whole network trains
    for mod in list(gm.modules()):
        for name, buf in list(mod.named_buffers(recurse=False)):
            if buf.dtype == torch.float32 and buf.numel() > 1 and "running" not in name:
                delattr(mod, name)
                mod.register_parameter(name, torch.nn.Parameter(buf.clone()))
    return Rec(gm).eval()


class WithSoftmax(torch.nn.Module):
    def __init__(self, rec):
        super().__init__()
        self.rec = rec

    def forward(self, x):
        return torch.softmax(self.rec(x), dim=-1)


def export(rec, path):
    """fp32 ONNX, input `x` [N, 3, 48, W], output probabilities [N, T, C], like the stock file (T = W/8, or W/4 - 1
    with the finer pool)."""
    rec = rec.cpu().eval()
    x = torch.zeros(1, 3, 48, 320)
    torch.onnx.export(WithSoftmax(rec), (x,), str(path), input_names=["x"], output_names=["fetch_name_0"],
                      dynamic_axes={"x": {0: "n", 3: "w"}, "fetch_name_0": {0: "n", 1: "t"}}, opset_version=17,
                      dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))


def selfcheck(onnx_path, pool=POOL):
    """The converted stock model (no added classes) against ONNX Runtime on random input; with another pool stride,
    against the stock graph given the same stride."""
    import onnxruntime as ort
    rec = load_stock(onnx_path, n_added=0, pool=pool)
    m = onnx.load(str(onnx_path))
    if tuple(pool) != POOL:
        set_pool(m.graph, pool)
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    worst = 0.0
    for W in (160, 400, 1200):
        x = np.random.RandomState(W).rand(2, 3, 48, W).astype(np.float32) * 2 - 1
        a = s.run(None, {"x": x})[0]
        with torch.no_grad():
            b = torch.softmax(rec(torch.from_numpy(x)), -1).numpy()
        worst = max(worst, float(np.abs(a - b).max()))
    return worst

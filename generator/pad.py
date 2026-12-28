"""How much margin does the detector leave around a Persian line? Measured, not guessed.

    python -m generator.pad          # rewrites generator/pad_calib.json (needs KHATKHAN_DATA/models/det)

Generated lines (the training text stream and fonts; no evaluation text) are drawn three to a strip on plain paper,
16-44 px high, and run through the PP-OCRv5 mobile detector with Khatkhan's post-processing (khatkhan/reader.py). For each
line, the detected box's margins beyond the glyph ink box are recorded as fractions of the ink height; the renderer
draws its crop margins from these. pad_calib.json holds 1,190 such margins (measured 2026-10-22 with the same
detector and post-processing); it is generated data, nothing from a real page.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "pad_calib.json"


def pad_model():
    rows = json.load(open(OUT))["pads"]

    def f(rng, th):
        # a measured margin, jittered: other detector settings and page scales vary it
        pt, pb, pl, pr = rows[rng.randrange(len(rows))]
        j = rng.uniform(0.8, 1.35)
        return pt * th * j, pb * th * j, (pl + rng.uniform(-0.03, 0.08)) * th, (pr + rng.uniform(-0.03, 0.08)) * th
    return f


def main():
    from PIL import Image, ImageDraw
    from generator import fonts as FT
    from generator.generate import Generator
    from khatkhan import paths, reader as KR
    det = KR.Reader(paths.sub("models", "stock"))
    gen = Generator(99)
    rng = random.Random(5)
    pads, miss = [], 0
    for _ in range(400):
        texts = [next(gen.lines)[1] for _ in range(3)]
        font = FT.pick(rng, gen.fonts, "".join(texts))
        if font is None:
            continue
        size = rng.randint(16, 44)
        ft = font.get(size, rng.choice([400, 700]) if font.variable else None)
        asc, desc = ft.getmetrics()
        pitch = int((asc + desc) * rng.uniform(1.2, 1.6))
        img = Image.new("RGB", (1400, 4 * pitch + 80), (250, 250, 250))
        d = ImageDraw.Draw(img)
        boxes = []
        for i, t in enumerate(texts):
            y = 40 + asc + i * pitch
            x0, y0, x1, y1 = d.textbbox((1360, y), t, font=ft, direction="rtl", anchor="rs")
            if x0 < 20:
                boxes.append(None); continue
            d.text((1360, y), t, font=ft, fill=(20, 20, 20), direction="rtl", anchor="rs")
            boxes.append((x0, y0, x1, y1))
        quads = det.detect(np.asarray(img)[:, :, ::-1].copy())
        for b in boxes:
            if b is None:
                continue
            x0, y0, x1, y1 = b
            th = y1 - y0
            best, bo = None, 0
            for q in quads:
                qx0, qy0, qx1, qy1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
                ov = max(0, min(x1, qx1) - max(x0, qx0)) * max(0, min(y1, qy1) - max(y0, qy0))
                if ov > bo:
                    best, bo = (qx0, qy0, qx1, qy1), ov
            if best is None or (best[2] - best[0]) < 0.9 * (x1 - x0):   # split at a wide gap, or missed
                miss += 1; continue
            qx0, qy0, qx1, qy1 = best
            pads.append([(y0 - qy0) / th, (qy1 - y1) / th, (x0 - qx0) / th, (qx1 - x1) / th])
    p = np.array(pads)
    q = {k: np.percentile(p[:, i], [5, 25, 50, 75, 95]).round(3).tolist() for i, k in enumerate(["top", "bottom", "left", "right"])}
    json.dump(dict(n=len(pads), split_or_missed=miss, quantiles=q, pads=p.round(4).tolist()), open(OUT, "w"))
    print(len(pads), "lines;", miss, "split or missed"); print(json.dumps(q, indent=1))


if __name__ == "__main__":
    main()

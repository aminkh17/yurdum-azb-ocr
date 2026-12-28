"""Try the simulator on any page picture.

    python -m scansim PAGE.png OUT_DIR [N] [--mode scan|photo|copy|fax] [--seed S]

Writes N simulated versions of PAGE (default 12), each with what was done to it in OUT_DIR/meta.jsonl, and a
contact sheet of all of them (OUT_DIR/sheet.jpg).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from scansim import simulate


def main(argv):
    args = [a for a in argv]
    mode = args[args.index("--mode") + 1] if "--mode" in args else None
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 0
    args = [a for a in args if a not in ("--mode", mode, "--seed", str(seed))]
    page, out = Path(args[0]), Path(args[1])
    n = int(args[2]) if len(args) > 2 else 12
    img = cv2.imread(str(page), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {page}")
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            res, _, meta = simulate(img, seed=seed + i, mode=mode)
            cv2.imwrite(str(out / f"{i:03d}.jpg"), res, [cv2.IMWRITE_JPEG_QUALITY, 95])
            f.write(json.dumps(dict(image=f"{i:03d}.jpg", seed=seed + i, steps=meta)) + "\n")
            tiles.append(cv2.resize(res, (480, int(480 * res.shape[0] / res.shape[1]))))
    hh = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 4)
    cv2.imwrite(str(out / "sheet.jpg"), np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]))
    print(out / "sheet.jpg")


if __name__ == "__main__":
    main(sys.argv[1:])

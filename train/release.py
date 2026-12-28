"""The release's files, gathered in one folder and one zip, and the list of their hashes the package carries.

    python -m train.release khatkhan-k8 khatkhan-nastaliq-f [--url URL]

writes KHATKHAN_DATA/out/release/<name>/ and <name>.zip (the same bytes every time) and khatkhan/release.json. It publishes
nothing. The folder is what `--model DIR` takes, what `khatkhan fetch` unpacks and what browser/build.mjs reads.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

from khatkhan import paths

ROOT = Path(__file__).resolve().parent.parent
# the typed PDF's faces, each with its licence (SIL OFL 1.1 asks for it beside the font; from browser/'s npm ci)
FONTS = ("NotoNaskhArabic[wght].ttf", "Vazirmatn[wght].ttf")
LICENCES = {"NotoNaskhArabic-OFL.txt": "@expo-google-fonts/noto-naskh-arabic/LICENSE_FONT", "Vazirmatn-OFL.txt": "vazirmatn/OFL.txt"}


def sources(name: str, nastaliq: str) -> dict[str, Path]:
    m, n = paths.sub("models", name), paths.sub("models", nastaliq)
    out = {r: m / r for r in ("rec.onnx", "rec.dict.txt", "lexicon.txt.gz", "words.tsv.gz", "det/inference.onnx", "det/inference.yml")}
    out["numbers.onnx"] = m / "numbers.onnx"
    out["nastaliq.onnx"] = paths.sub("models", "nastaliq-finder", "nastaliq.onnx")
    out.update({f"nastaliq/{r}": n / r for r in ("rec.onnx", "rec.dict.txt", "rec.json")})
    out.update({f"fonts/{f}": paths.sub("fonts", "test", f) for f in FONTS})
    out.update({f"fonts/{f}": ROOT / "browser" / "node_modules" / p for f, p in LICENCES.items()})
    out.update({"LICENSE": ROOT / "LICENSE", "NOTICE": ROOT / "NOTICE"})
    return out


def main(name: str, nastaliq: str, url: str = ""):
    src = sources(name, nastaliq)
    gone = [str(p) for p in src.values() if not p.exists()]
    if gone:
        raise SystemExit("missing: " + ", ".join(gone))
    assert src["rec.dict.txt"].read_bytes() == src["nastaliq/rec.dict.txt"].read_bytes(), "the two readers' letter lists differ"
    out = paths.sub("out", "release", name)
    if out.exists():
        shutil.rmtree(out)                 # made by this script, from files that stay where they are
    files = {}
    for rel, p in sorted(src.items()):
        d = out / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        b = p.read_bytes()
        d.write_bytes(b)
        files[rel] = dict(size=len(b), sha256=hashlib.sha256(b).hexdigest())
    z = out.with_name(name + ".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for rel in files:                  # a fixed date: the same files make the same zip
            f.writestr(zipfile.ZipInfo(rel, (2026, 1, 1, 0, 0, 0)), (out / rel).read_bytes(), zipfile.ZIP_DEFLATED)
    (ROOT / "khatkhan" / "release.json").write_text(json.dumps(dict(name=name, nastaliq=nastaliq, url=url, files=files),
                                                            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{z}  {z.stat().st_size / 1e6:.1f} MB  sha256 {hashlib.sha256(z.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    a = sys.argv[1:]
    url = a.pop(a.index("--url") + 1) if "--url" in a else ""
    a = [x for x in a if x != "--url"]
    main(*a, url=url) if len(a) == 2 else print(__doc__)

"""Where models, fonts, text and runs live: in the folder KHATKHAN_DATA names, never in the repository.

    KHATKHAN_DATA/
      fonts/train/  fonts/test/        open-licence fonts (generator/fetch.py); test fonts never reach training
      text/wiki/  text/wikidata/       Persian Wikipedia shard, Wikidata name and place lists, attested.json
      exclude/                         text of every evaluation set, kept out of training (generator/lines.py)
      models/stock/                    PP-OCRv5 `arabic` mobile rec as published (inference.onnx, inference.yml)
      models/det/PP-OCRv6_small_det/   line detector (inference.onnx + inference.yml, PaddlePaddle/PP-OCRv6_small_det_onnx)
      models/<name>/                   a trained reader: rec.onnx and rec.dict.txt (a release folder also has
                                       lexicon.txt.gz, words.tsv.gz and det/; models/khatkhan is the default)
      bench/<set>/                     public evaluation sets (bench/sets.py)
      own/  own-check/                 your own lines, to train on and set aside (generator/own.py)
      runs/<name>/                     training runs; out/ for samples and readings
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def data() -> Path:
    v = os.environ.get("KHATKHAN_DATA")
    if not v:
        raise SystemExit("KHATKHAN_DATA is not set: point it at the folder that holds Khatkhan's models, fonts and text")
    return Path(v).expanduser()


def sub(*parts: str) -> Path:
    return data().joinpath(*parts)


def command():
    """For `python -m bench.score` and its like (their packages' __init__.py calls this): --help prints the file's own text, and a
    file missing from KHATKHAN_DATA is named in one line and not by a traceback. Nothing happens when the package is only imported."""
    if sys.argv[:1] != ["-m"] or sys.excepthook is not sys.__excepthook__:
        return
    argv = sys.orig_argv
    module, args = argv[argv.index("-m") + 1], sys.argv[1:]

    def about() -> str:
        import ast
        import importlib.util
        spec = importlib.util.find_spec(module)
        src = Path(spec.origin).read_text(encoding="utf-8") if spec and spec.origin else ""
        return "" if "argparse" in src and args else ast.get_docstring(ast.parse(src)) or ""

    def hook(kind, e, tb):
        v, f = os.environ.get("KHATKHAN_DATA"), str(getattr(e, "filename", None) or e)
        if isinstance(e, FileNotFoundError) and v and f.startswith(str(Path(v).expanduser())):
            print(f"missing: {f}\n{module} needs it. docs/data.md says what each command needs and where it comes from; "
                  f"`python -m {module} --help` says how it is used.", file=sys.stderr)
        elif isinstance(e, IndexError) and not args and about():
            print(about(), file=sys.stderr)
        else:
            sys.__excepthook__(kind, e, tb)

    if args[:1] in (["-h"], ["--help"]) and (text := about()):
        print(text)
        raise SystemExit(0)
    sys.excepthook = hook

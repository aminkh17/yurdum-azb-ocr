# What each command needs

Reading a page needs only the model (`khatkhan fetch`). The benchmark, the generator and the training need a data folder:
`export KHATKHAN_DATA=/some/folder`. Nothing in it belongs in the repository; `khatkhan/paths.py` shows its layout. A command
that misses a file names it; `python -m bench.score --help` (and so on) says how each is used. Run them from a copy of this
repository, after `pip install ".[convert,generator,train,bench]"`. The generator also needs FriBidi: `brew install fribidi`, or
`apt install libfribidi0`; on macOS start it with `DYLD_LIBRARY_PATH=/opt/homebrew/lib`.

| command | needs in KHATKHAN_DATA | where it comes from |
|---|---|---|
| all that read with a model | a model folder, given by name or path | `khatkhan fetch`; `khatkhan where` prints it |
| `bench.opentest run`, `table` | `bench/open-test/` | the open test set, published apart from this code |
| `bench.score`, `bench.pagesets read persianml` | `bench/persianml/` | Hugging Face, `PersianML/persian-ocr-benchmark` |
| the same with `fa_printed` | `bench/fa_printed/printed-*.parquet` | Hugging Face, `Reza2kn/persian-ocr-double-benchmark` |
| `bench.heldout`, `bench.opentest build`, `generator.realbooks` | `wikisource/<book>/`, `ganjoor/<book>/` | scans and proofread text of Persian Wikisource and Ganjoor; the scripts that fetched them are not in this repository |
| `bench.foreign make` | `fonts/other/` | fonts of your own computer, linked there |
| `bench.nastaliq`, `bench.nreader`, `bench.nconvert` | `fonts/train/IranNastaliq.ttf`, `fonts/nastaliq-train/`, `fonts/test-nastaliq/`, `runs/` | IranNastaliq is not a free font: it has to be bought or found; without it these do not run |
| `generator.*` | `fonts/`, `text/` | `python -m generator.fetch`, then `python -m generator.fetch --attest` |
| | `models/stock/inference.yml` (the first reader's letters) | the `inference.yml` of PaddleOCR's `arabic_PP-OCRv5_mobile_rec` |
| | `bench/persianml/`, `bench/fa_printed/` (their text is kept out of every line). Not needed: without them the commands say that nothing is filtered | as above |
| `generator.own` | `models/stock/inference.yml`; writes `own/` and `own-check/` | your own line pictures and their text ([train-further.md](train-further.md)) |
| `train.from_onnx`, `train.export` | `models/stock/` (`inference.onnx`, `inference.yml`) | Hugging Face, `PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx` |
| `train.train` | what `generator.*` needs, and `models/stock/` | as above |

The fonts marked `not open` in FONTS.md are not fetched, and the lines read by AI models and the lines cut from scanned books are not
published: the released model can be trained further ([train-further.md](train-further.md)), not rebuilt.

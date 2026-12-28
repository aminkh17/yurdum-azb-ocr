# How the models were trained, as commands

This is the record of how the released models came about. To go on from them with fonts and pages of your own, see
[train-further.md](train-further.md).

Training needs a GPU with CUDA (the last runs used 28 workers on 32 CPU cores, and took one to two hours each on an
A100). The data is not in this repository: it is fetched and made in the folder `KHATKHAN_DATA` names
(`khatkhan/paths.py` shows its layout). These are the commands that were run; they were not run again from this copy of the
code, and the lines read by AI models cannot be fetched, so the result will not be the same file.

## The data

    pip install ".[convert,generator,train,bench]"         # the generator also needs FriBidi (pyproject.toml)
    python -m generator.fetch                              # open fonts (not the `not open` ones of FONTS.md), a Wikipedia shard, Wikidata names
    python -m generator.fetch --attest                     # which field words Wikipedia has
    python -m generator.realbooks heldout                  # the text of the books kept out, into exclude/
    python -m generator.realbooks match                    # lines of scanned books matched to their typed text
    python -m generator.lines exclude                      # the evaluation filter, for a machine without its sources

Then, each a step of its own whose file says what it does and why: `generator.halfspace` (half-spaces as printed),
`generator.relabel` (wrong labels mended or dropped), `generator.notelines` (raised footnote numbers put back),
`generator.packed` (no evaluation text in what was packed), `generator.agreed` and `generator.hardlines` (lines read by AI
models).

## The ordinary reader

Each run starts from the one before (`--init`). Before k1 stand PaddleOCR's published reader for Arabic script and an earlier
model of the author's, j4. Every run also had `--workers 28 --compile --bucket 64`.

| run | `python -m train.train --out RUN --init START.pt` and |
|---|---|
| k1, k2 | `--steps 16000 --lr 2e-4` |
| k3 | `--steps 20000 --lr 2e-4` |
| k4 | `--steps 10000 --lr 1e-4 --seed 4` |
| k5 | `--steps 15000 --lr 1e-4 --seed 5 --real 0.4` |
| k5b | `--steps 15000 --lr 1e-4 --seed 6 --real 0.4 --agreed 0.05` |
| k5c | `--steps 15000 --lr 1e-4 --seed 7 --real 0.4 --agreed 0.10` |
| k6 | `--steps 15000 --lr 1e-4 --seed 8 --real 0.4 --real-dir real-clean --agreed 0.10 --agreed-dir agreed-clean-2 --points` |
| k7 | `--steps 20000 --lr 1e-4 --seed 9 --real 0.4 --real-dir real-clean-2 --agreed 0.14 --agreed-dir agreed-k7 --points --narrow 0.15` |
| k8 | `--steps 16000 --lr 1e-4 --seed 10 --real 0.4 --real-dir real-notes --agreed 0.14 --agreed-dir agreed-k7 --points --narrow 0.15 --note-cut 0.6` |

## The number reader and the Nastaliq reader

    python -m train.numbers train --out RUN --steps 24000 --workers 28 --real-dir real-tall
    python -m train.train --out RUN --init K5C.pt --stream nastaliq --pool 1 --stretch 1.5 --bs 64 --steps 15000 --lr 2e-4 \
        --eval-every 500 --val 1000 --workers 28 --warmup 200 --bucket 16 --seed 3 --device cuda

## From weights to a release

`python -m train.export` turns a run's weights into `rec.onnx`, `python -m train.numbers export` the number reader's, and
`python -m train.release` gathers a release's files, makes its zip and writes `khatkhan/release.json`.

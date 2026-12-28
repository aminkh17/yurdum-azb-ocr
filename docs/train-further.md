# Train Khatkhan further

Teach the reader your own fonts, or the print of your own pages, starting from the released model. You do not need to rebuild it from
zero, and could not: part of what it learned from is not published ([training.md](training.md)).

**What has been tried.** Every command here was run as written on a small set of generated lines, except the training itself. No
model has been trained by this guide yet, so its settings are a careful guess and not a recipe that is known to work. That is what the
comparison in step 6 is for.

## What you need

- A copy of this repository and Python 3.10 or newer. FriBidi, which draws Persian: `brew install fribidi` or
  `apt install libfribidi0`. On macOS also `export DYLD_LIBRARY_PATH=/opt/homebrew/lib`.
- For step 5 a computer with an NVIDIA graphics card, your own or rented. The other steps run on an ordinary one.
- Your own fonts (step 4), or pictures of printed lines with what they say (step 3), or both. How many lines it takes has not been
  measured.

Run everything from the repository's folder. Models, fonts, lines and runs go into one folder outside it:

    pip install ".[convert,generator,train,bench]"
    export KHATKHAN_DATA=$HOME/khatkhan-data

## 1. Get the model and make it trainable

    khatkhan fetch
    mkdir -p "$KHATKHAN_DATA/models/stock"
    for f in inference.onnx inference.yml; do curl -fL -o "$KHATKHAN_DATA/models/stock/$f" \
      "https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx/resolve/main/$f"; done
    python -m train.from_onnx "$(khatkhan where)/rec.onnx" "$KHATKHAN_DATA/start.pt"

The two `inference` files are PaddleOCR's published reader for Arabic script (Apache 2.0, 8 MB). Khatkhan has its shape, and the
training and the export need that shape. `from_onnx` writes `start.pt` only if it reads 40 lines as the released file does.

## 2. Get what the generated lines are made of

    python -m generator.fetch              # open fonts, Persian Wikipedia, names and places
    python -m generator.fetch --attest     # which form words Wikipedia has

Training always mixes in generated lines, so that the reader does not forget other print while it learns yours. All of it is openly
licensed. If it breaks off, run it again: it goes on where it stopped.

## 3. Your own lines

One picture for each printed line, cut close around it, and a UTF-8 text file with one row for each: file name, a tab, the text exactly
as printed.

    0001.png	کتاب‌های تازه رسید
    0002.png	صفحهٔ ۱۲

    python -m generator.own LINES_FOLDER lines.tsv mine --check 0.1

It says how many lines it took, dropped (and why) and changed; `own/mine.report.tsv` lists each one. A tenth is set aside for step 6
and never trained on. If all your lines come from one book, set aside another book instead (`--check 0` for the first, `--check 1` for
the second, each with a name of its own): that is the honest test. The note about the evaluation filter means that none of the public
test sets are on your computer; then do not judge your model on those sets.

## 4. Your own fonts

Put `.ttf` or `.otf` files into `$KHATKHAN_DATA/fonts/train` and look which can be used:

    python -m generator.fonts
    python -m generator.generate sample "$KHATKHAN_DATA/out/look" 50      # 50 lines to look at

Each font gets about the same share of the lines. To see more of yours, move others out of the folder. A font is used only to draw
lines on your computer; whether its licence allows that is for you to check.

## 5. Train

First without training, to see that everything is there:

    python -m train.train --out "$KHATKHAN_DATA/runs/mine" --init "$KHATKHAN_DATA/start.pt" --real 0.2 --real-dir own \
      --steps 2000 --lr 5e-5 --warmup 200 --eval-every 500 --points --narrow 0.15 --note-cut 0.6 --dry-run

Then the same command without `--dry-run`, on the graphics card. With fonts only, leave out `--real 0.2 --real-dir own`.

- `--real 0.2`: a fifth of the lines are yours. Each is shown about steps × 128 × 0.2 ÷ (number of your lines) times: 26 times with
  2,000 lines. With few lines take a smaller share or fewer steps, or it learns them by heart.
- `--steps 2000 --lr 5e-5`: the released model's last run had 16,000 steps at 1e-4. This is meant to be gentler.
- `--points --narrow 0.15 --note-cut 0.6`: the generated lines as that run had them.
- `--bs 64` if the card's memory is too small. `--compile --bucket 64` is faster on a large card.
- A run that was stopped goes on when the same command is given again. A new run needs a new `--out`.

The log's `val CER` is the share of wrong characters on generated lines. It should stay about where it was at step 0; if it climbs, the
reader is forgetting: use fewer steps or a smaller `--lr`.

## 6. Export, compare, use

    cp -R "$(khatkhan where)" "$KHATKHAN_DATA/models/my-model"
    python -m train.export "$KHATKHAN_DATA/runs/mine/last.pt" "$KHATKHAN_DATA/models/my-model"

Take `last.pt`: `best.pt` is chosen by the generated lines, and is not there when none of them got better. `my-model` keeps the released
line finder, word lists and number reader; only the line reader is new. (To try the export without any training, give it `start.pt`: the
result reads exactly as the released model.)

    python -m bench.lines read "$KHATKHAN_DATA/own-check/mine/set.jsonl" mine "$(khatkhan where)" "$KHATKHAN_DATA/models/my-model"
    python -m bench.lines table mine khatkhan-k8 my-model

That gives the share of wrong characters before and after on the lines set aside (half-spaces and vowel marks do not count), and how
many lines got better and worse. Then see that nothing else was lost, on generated lines in fonts no training line is drawn in:

    python -m generator.generate sample "$KHATKHAN_DATA/out/general" 500 --split test
    python -m bench.lines read "$KHATKHAN_DATA/out/general/labels.jsonl" general "$(khatkhan where)" "$KHATKHAN_DATA/models/my-model"
    python -m bench.lines table general khatkhan-k8 my-model

Lines that were read once are not read again, so give every new export a folder name of its own. If it is better, use it:

    khatkhan read page.jpg --model "$KHATKHAN_DATA/models/my-model"
    khatkhan convert scan.pdf typed.pdf --model "$KHATKHAN_DATA/models/my-model"

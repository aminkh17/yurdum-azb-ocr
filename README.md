<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RezaRoustaei/khatkhan/main/logo/wordmark-dark.svg">
  <img src="https://raw.githubusercontent.com/RezaRoustaei/khatkhan/main/logo/wordmark.svg" alt="خط‌خوان" width="240">
</picture>

# Khatkhan · خط‌خوان

**Free, small, private text recognition for printed Persian.**
خط‌خوان (“text reader”) reads printed Persian from a photo or scan on an ordinary
laptop or phone. It needs no graphics card, no internet connection and no account, and your document never leaves
your device.

**Try it now: [khatkhan.app](https://khatkhan.app)**, in the browser, with nothing to install. The page is read on your own device.

> Status: version 1.0, the first release. The model files are not in this repository, they come with the release. The numbers
> below are measured, not wished for, and they are still short of the targets.

## What it is

- **A small reader.** It is about 8 MB, plus 1.6 MB for a second reader that only checks numbers, about 10 MB for the step
  that finds the text lines and 1.6 MB of Persian word lists. It runs on the computer's processor (ONNX Runtime), with no
  graphics card. Phones and old laptops have not been measured yet.
- **Built for Persian print.** Persian and Arabic-Indic digits, the half-space (ZWNJ), the Persian letters ک and ی
  (never the Arabic ك ي), ring and dot zeros, official forms with digit boxes, and the fonts Iranian books and
  offices print with. Dari is written with the same letters, but Khatkhan has no Dari test set, so nothing is claimed
  for it.
- **Honest about doubt.** A word or number it is unsure of is marked, never silently replaced by a guess. The marks are a help
  and not a guarantee: some wrong numbers come without one (counted below).
- **Footnote numbers stay footnote numbers.** A small raised number is set raised in the text, the Word file and the PDF.

## How to use it

- **In the browser:** the same reader in JavaScript, at [khatkhan.app](https://khatkhan.app); its code is in [browser/](https://github.com/RezaRoustaei/khatkhan/blob/main/browser/README.md). Your
  scan is read on your own computer. Nothing is uploaded.
- **Python:** `pip install "khatkhan[convert]"`, then once `khatkhan fetch`, which gets the model files from the release on GitHub (26 MB,
  every file in it is checked; with no network, `khatkhan fetch --from khatkhan-k8.zip`), then `khatkhan read page.jpg`, or `khatkhan convert scan.pdf typed.pdf` (or
  `typed.docx`, a Word file, or `typed.epub`, a book); `--nastaliq` also reads printed Nastaliq, a first version. Reading never uses the network. Unsure
  lines start with «?», unsure words and numbers are put in ⟦ ⟧.
- **The model file itself** (ONNX), for your own app: with the [release](https://github.com/RezaRoustaei/khatkhan/releases) and on
  [Hugging Face](https://huggingface.co/RezaRoustaei/khatkhan).

## How good it is

Not yet at its targets (99 % of characters on clean print, no number wrong without a flag). These are measurements of the
model `khatkhan-k8` (reader `rec.onnx` sha256 `a79a712f…072728`, number reader `numbers.onnx` `f2186c4d…bdb327`, line
finder PP-OCRv6 small `inference.onnx` `d73e0058…c9410e`), reading as `khatkhan read` does, on **khatkhan-open-test v1**: 368 pages that may
be passed on freely, none of them trained on (it is on [Hugging Face](https://huggingface.co/datasets/RezaRoustaei/khatkhan-open-test)):

    python -m bench.opentest run khatkhan --model DIR

Measured on 2026-12-28 with the code of version 1.0. "Per page" is what you get when you copy the whole page: wrong letters, lines
in the wrong order and lost lines all count. "Per line" counts the letters of the lines Khatkhan gives. Ranges are 95 % ranges over
pages.

| pages | how many | characters wrong per page | per line | words right | numbers wrong and shown as sure |
|---|---|---|---|---|---|
| Eight Wikisource books | 96 | 1.6 [1.4-1.9] % | 1.5 % | 89.8 % | 3 of 204 |
| A book scanned as two-page spreads | 12 | 3.2 [2.8-3.8] % | 1.5 % | 91.1 % | 0 of 10 |
| Constitution, 1907 print | 12 | 5.9 [3.6-9.8] % | 3.4 % | 85.7 % | 0 of 6 |
| Sur-e Esrafil, one 1909 issue | 8 | 4.1 [2.7-6.5] % | 2.5 % | 83.8 % | 2 of 30 |
| Generated pages, as drawn | 80 | 1.3 [0.7-2.2] % | 0.7 % | 97.2 % | 8 of 1227 |
| Generated pages, simulated scan | 80 | 6.4 [3.9-9.8] % | 3.3 % | 87.4 % | 6 of 1227 |
| Generated pages, simulated photo | 80 | 7.9 [4.8-11.8] % | 3.2 % | 85.4 % | 9 of 1227 |

**Numbers.** A number counts as wrong here when a digit, a thousands mark or a space in it differs from the typed text. The 5
on the book and old-print pages were looked at beside the scan: all 5 are read as printed (three are spaced differently in the
typed text, two are page numbers it gives wrongly). The 23 of 3,681 on the generated pages are Khatkhan's own: 8 come from one test
font that draws ۴ and ۷ in their Urdu shapes, others are lost thousands marks and decimal points, or two cells of a table read
as one. Another 383 wrong numbers there were flagged. So a flag is not a guarantee. Check the numbers that matter.

**Footnote numbers.** Of 281 raised numbers on 193 book pages kept out of training, 269 came out raised after the right word and 7
stayed in the text as ordinary digits (2026-12-25).

**Everyday pages are harder.** On the 75 printed pages of the public set PersianML (papers, forms, letters, screens, many of
them phone photos) the lines Khatkhan gives have 4.9 % of characters wrong, but only 50.2 % of words stand in the right order; 84.0 % are
somewhere on the page (`python -m bench.pagesets read persianml`, 2026-12-28). The order of columns, tables and forms is the largest
fault left. PersianML's licence allows measuring but not passing on, so it is not in the open test set.

**What these numbers are and are not.**
- The book pages were also the pages this project looked at while choosing between its own models and settings. Nothing was
  trained on them, but the choices were made with them in view, so they flatter Khatkhan a little.
- A book page's running head, page number and footnotes are not always in the typed text, and a word Wikisource spaces
  differently counts as wrong, so the book rates overstate the reader's own errors.
- The set is not unseen for four faults it showed: the order of verse halves, of the two pages of an open book and of a
  newspaper's front page, and a «±» written in wide gaps. Each repair was worked out on other pages.
- The generated pages were drawn for this test. Their scans and photos are simulated; real phone photos of pages with a known
  text are not measured yet.
- Time, measured on 2026-12-28 on the 368 pages: 1.1 seconds a page (median; nine in ten under 1.9) on an Apple M6 with 4 threads,
  while the computer did a little other work (load average 5 on 12 cores; one reading of each page). In the browser on the same machine a 50-page scanned PDF
  took 4.8 seconds a page (nine in ten under 7.9). Phones are not measured yet.

More in [docs/model-card.md](https://github.com/RezaRoustaei/khatkhan/blob/main/docs/model-card.md): by kind of page, other public sets, Nastaliq.

## How it is made

Khatkhan is a fine-tuned [PP-OCRv5](https://github.com/PaddlePaddle/PaddleOCR) mobile reader (Apache 2.0), trained on in steps; one
step was an earlier model of the author's, j4, trained on generated Persian, Dari and Arabic lines. Text lines are found by
PaddleOCR's PP-OCRv6 small detector (Apache 2.0), used as published. The number reader was trained from nothing, so that it does
not make the same mistakes. khatkhan-k8 learned from three kinds of lines:

- **Generated lines** (46 %): Persian Wikipedia text and made-up names, numbers and forms, drawn in 169 font files with print and
  phone-camera damage simulated. 95 of them are not, or not clearly, under an open licence: they are used to learn to read the
  typefaces Persian is printed in, and no font is part of this repository or of the model.
- **Real book lines** (40 %): 195,977 lines from scanned books whose proofread text exists separately (Persian Wikisource,
  Ganjoor), each line matched to its text, and dropped unless digits and end words agree. Books used for testing are kept out
  whole, text included.
- **Lines read by AI models** (14 %): 24,679 lines of old and hard print (the newspaper Sur-e Esrafil, scanned books) whose text
  AI readers read from the picture, checked by samples and not proofread line by line.

No real person's private document was used. Part of these lines is not published, so nobody can rebuild the same model from zero.

## Train it further

You can go on from the released model with your own fonts and your own pages: the line generator, the training code and a command that
takes in your line pictures with their text are in this repository, and [docs/train-further.md](https://github.com/RezaRoustaei/khatkhan/blob/main/docs/train-further.md) goes through it
step by step. You need a graphics card for the training itself. No model has been trained by that guide yet, so compare before and
after, as it shows. How the released model was trained is in [docs/training.md](https://github.com/RezaRoustaei/khatkhan/blob/main/docs/training.md), and what each command needs in
[docs/data.md](https://github.com/RezaRoustaei/khatkhan/blob/main/docs/data.md).

## What comes next

See [ROADMAP.md](https://github.com/RezaRoustaei/khatkhan/blob/main/ROADMAP.md). Wishes and faults are welcome as issues.

## Licence

Apache License 2.0, for both the code and the model. See [LICENSE](https://github.com/RezaRoustaei/khatkhan/blob/main/LICENSE) and [NOTICE](https://github.com/RezaRoustaei/khatkhan/blob/main/NOTICE).

Free, for the Persian-speaking community.

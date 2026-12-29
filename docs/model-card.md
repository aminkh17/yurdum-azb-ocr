---
license: apache-2.0
language:
  - fa
library_name: onnxruntime
pipeline_tag: image-to-text
base_model: PaddlePaddle/arabic_PP-OCRv5_mobile_rec
base_model_relation: finetune
tags:
  - ocr
  - persian
  - farsi
  - onnx
  - text-recognition
---

# Khatkhan (خط‌خوان): text recognition for printed Persian

**[Try the demo: khatkhan.app](https://khatkhan.app)**. It runs in your own browser, with nothing to install, and your page stays on your device.

Khatkhan reads printed Persian from a scan or a photo on an ordinary processor, with no network. This page describes the
model files of the first release and what was measured for each. The code that runs them, the line
generator, the training code and the scorer are in [the repository](https://github.com/RezaRoustaei/khatkhan) (Apache-2.0).

| file | what it does | size | SHA-256 |
|---|---|---|---|
| `rec.onnx` (khatkhan-k8) | reads one text line of ordinary print | 7,999,915 bytes | `a79a712ff9543d36e725a4ca01165cd6b5180f03ba8391a7aa7578e4f3072728` |
| `numbers.onnx` | reads only the line's numbers, a second time, and tells raised footnote numbers from others | 1,587,413 bytes | `f2186c4d88f02c304026d6b8aed85d34ca1afb5709dd6c47f2fbab52bbbdb327` |
| `rec.dict.txt` | its alphabet | 2,376 bytes | `1db33cbe81a24bf3b31ec13cf13e8eaac8a7f93a5b0ea738802e79256d740eb0` |
| `det/inference.onnx` | finds the text lines on a page: PaddleOCR's PP-OCRv6 small detector, as published, not retrained | 9,880,512 bytes | `d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e` |
| `words.tsv.gz`, `lexicon.txt.gz` | Persian word counts and word list for the word model and the unsure-word marks; made from Persian Wikipedia, CC BY-SA 4.0 | 1,007,517 and 586,167 bytes | `b911df32cf864e45b1da11d7aba764b2caf366d8be903e720b01cd1b3499eb27`, `0769419c7a8c650459cb7a8355ba7607c75670f8057dc7e7a88244996480b151` |
| `nastaliq/rec.onnx` (khatkhan-nastaliq-f) | reads a line of printed Nastaliq; used only when asked for (`--nastaliq`) | 7,999,915 bytes | `06deab9a241578cd842a6d22e689ebd5114a837c7f32f632b76438f8ad2ff0e3` |
| `nastaliq.onnx` | tells a Nastaliq line from other print (12,000 weights) | 49,617 bytes | `3ee5fb00c49d50c3e1288a5d89f75a434837cb9291ae14a2145e14947055044b` |

Licence: Apache-2.0 for the model files and the code. The two word files are CC BY-SA 4.0 (Wikipedia). The line
reader descends from PaddleOCR's PP-OCRv5 mobile recognition model for Arabic script and the line finder is
PaddleOCR's PP-OCRv6 small detection model (both Apache-2.0, Copyright PaddlePaddle Authors).

## How to use it

    pip install "khatkhan[convert]"
    khatkhan fetch                        # these files, from the release on GitHub, each checked against its hash
    khatkhan read page.jpg
    khatkhan convert scan.pdf typed.docx

A copy of this folder serves as well: `khatkhan read page.jpg --model FOLDER`. The two word files are CC BY-SA 4.0, the two typefaces in
`fonts/` (for the typed PDF) OFL 1.1, everything else Apache-2.0; see NOTICE.

## Intended use

- Printed Persian: books, letters, forms, tables, newspapers, as flatbed scans or phone photos, read on the user's own
  machine (ONNX Runtime on the CPU; in the browser through onnxruntime-web).
- Persian and Arabic-Indic digits, the half-space, Persian ک and ی.
- A line or a number the reader is unsure of is marked, so that a person can check it. The marks are part of the
  output and are meant to be shown.
- Raised footnote numbers come out raised, after their word.

## Not intended, and known limits

- Handwriting, calligraphy and lithographs are out of scope. Arabic, Urdu, Pashto and Kurdish are not tested. Dari is
  written with the same letters, but there is no Dari test set, so nothing is claimed for it.
- Nastaliq: the ordinary reader cannot read it. The Nastaliq reader is a first version: measured mostly on generated
  lines in one font family (below), on 49 real lines only, and off unless asked for.
- Text in other scripts is meant to come out flagged, not read.
- Reading order: pages of several columns, forms, tables and photos lose more to line order and lost lines than to
  wrong letters (the table below shows both). Two-page spreads and newspaper pages are harder still.
- Old lead type (before about 1930) is read several times worse than modern print.
- Numbers: some are read wrong without a flag (counts below), and ۴ and ۷ in their Urdu shapes are misread. Do not use the output for numbers that matter without
  a person's check.
- The text of `rec.onnx` alone is not what is measured here. Khatkhan's own code puts right or marks what the file gets wrong: signs
  with no ink under them, numbers of an impossible form, numbers on which the two readers differ, and where a footnote number
  stands. Whoever uses the file without that code gets more errors and fewer marks.
- Speed was measured on one shared desktop machine only. Phones and old laptops were not measured.

## How the ordinary reader (khatkhan-k8) was trained

It was fine-tuned in steps, each from the one before: PaddleOCR's PP-OCRv5 mobile recognition model for Arabic
script; an earlier model of the author's (j4), trained on generated Persian, Dari and Arabic lines; then the runs k1
to k5b of this repository, on Persian and Dari only; then k5c, k6, k7 (20,000 steps) and k8 (16,000 steps of 128 lines each;
the commands are in [training.md](training.md)). k8's lines:

- **46 % generated** (`generator/`): sentences of Persian Wikipedia (60,000 sentences from the 2023-11-01 dump,
  CC BY-SA 4.0) and made-up names, numbers, dates, codes and form lines, some with raised footnote numbers and some set narrow,
  drawn in 169 font files with print and phone-camera damage simulated. 74 of the font files are under open licences (OFL and
  similar). 95 are not, or not clearly: the Iranian standard IR fonts, the older B fonts, FarsiWeb's, IranNastaliq 2.001 and
  Arabic-script fonts that come with macOS and Microsoft Office. The full list with each licence is FONTS.md. No font file, and
  no page drawn with a font that is not open, is in the repository or in the model files.
- **40 % real book lines**: 195,977 lines cut from scans of books whose typed text exists separately
  (Persian Wikisource's proofread pages, Ganjoor's poems linked to the printed edition), each line matched to its
  text and dropped unless it matches cleanly (`python -m generator.realbooks match`). Typed texts often leave out the printed
  footnote numbers; where a line holds one, it was put back into the label by machine (`generator/notelines.py`). The scans are
  not published.
- **14 % lines read by AI models**, 24,679 lines (`generator/agreed.py`, `generator/hardlines.py`): 10,763 of the newspaper Sur-e
  Esrafil (1907-09) on which three AI readers gave the same letters (the author checked 300 against the scan: 286 right, 3 wrong,
  10 unsure), 9,669 from scans of books the author owns on which two AI readers agreed (a 100-line check by the author), and
  4,247 lines the earlier reader k6 had misread, read again by one AI model from the picture. These labels are machine
  readings, not proofread text.

**The number reader** (`numbers.onnx`, about 0.7 million weights, `train/numbers.py`) was trained from nothing on generated lines and
13,704 of the real lines cut taller, so that it does not share the first reader's mistakes. It never changes a digit of the
first reader's text, with one exception: the digits of a raised footnote number are its own. Where both read the same number and
it is sure, the doubt is taken away; where they differ, the number is marked. That takes away many needless marks and some needed
ones: of the 23 wrong numbers shown as sure on the generated pages below, both readers agreed on at least 16 the first had doubted.

Kept out of the training, text included: the open test set below, the public sets PersianML and Reza2kn, and the
author's private test pages. The filter drops any training line that shares a run of four words with a test text
(`generator/lines.py`, `Exclude`); of k8's newer labels 24 of 234,360 still share one, everyday phrases in those looked at. k5c, from
which k6, k7 and k8 descend, had trained on 706 lines of one book held out later (not in the open test set).

## Measured: khatkhan-open-test v1

A test set made for this release from material that may be passed on (`python -m bench.opentest build`; 368 pages,
274 MB): 96 pages of eight Persian Wikisource books kept out of training whole, 12 pages of a book scanned as two-page
spreads, 12 pages of the 1907 print of the Constitution, the 8 pages of one 1909 issue of Sur-e Esrafil, and 80
generated pages (forms, tables, columns, letters, verse layout) in seven open fonts no training line was drawn in,
each as drawn, as a simulated flatbed scan and as a simulated phone photo. Its own README gives every page's licence
and source and the check of its text against the training lines.

| set | pages | chars wrong per page % | chars wrong per line % | words right % | words found % | numbers wrong, shown as sure (of true numbers) | wrong but flagged | lines flagged % |
|---|---|---|---|---|---|---|---|---|
| books | 96 | 1.6 [1.4-1.9] | 1.5 [1.3-1.7] | 89.8 [88.5-91.0] | 93.3 | 3 of 204: 1.5 % [0.0-3.1] | 17 | 3.2 |
| spreads | 12 | 3.2 [2.8-3.8] | 1.5 [1.4-1.7] | 91.1 [89.8-92.4] | 92.8 | 0 of 10: 0.0 % [0.0-0.0] | 0 | 6.8 |
| constitution | 12 | 5.9 [3.6-9.8] | 3.4 [2.0-5.5] | 85.7 [81.5-89.1] | 90.8 | 0 of 6: 0.0 % [0.0-0.0] | 1 | 15.2 |
| sur-e-esrafil | 8 | 4.1 [2.7-6.5] | 2.5 [2.2-2.9] | 83.8 [78.4-87.8] | 87.3 | 2 of 30: 6.7 % [0.0-18.8] | 0 | 7.1 |
| gen-clean | 80 | 1.3 [0.7-2.2] | 0.7 [0.4-0.9] | 97.2 [96.1-98.0] | 98.5 | 8 of 1227: 0.7 % [0.2-1.2] | 45 | 1.5 |
| gen-scan | 80 | 6.4 [3.9-9.8] | 3.3 [2.3-4.6] | 87.4 [83.0-91.2] | 90.4 | 6 of 1227: 0.5 % [0.1-0.9] | 142 | 17.3 |
| gen-photo | 80 | 7.9 [4.8-11.8] | 3.2 [2.1-4.3] | 85.4 [80.9-89.6] | 87.7 | 9 of 1227: 0.7 % [0.2-1.4] | 197 | 20.2 |

Generated pages by kind, characters wrong per page % (words right %):

| kind | clean | scan | photo |
|---|---|---|---|
| form | 2.7 (94.5) | 12.2 (75.1) | 12.1 (76.2) |
| table | 0.4 (98.1) | 2.2 (92.2) | 4.2 (88.0) |
| columns | 2.3 (96.4) | 7.3 (89.6) | 6.2 (90.8) |
| letter | 0.9 (97.6) | 3.1 (91.7) | 4.9 (88.3) |
| verse | 0.3 (98.1) | 15.3 (74.1) | 23.4 (69.1) |

Ranges are 95 % bootstrap ranges over pages. Numbers "shown as sure" are wrong numbers Khatkhan gave without a flag.

The set has been read more than once. 2026-12-23, after the first reading (with k5c): the order rules for verse, for
books scanned open and for a newspaper's front page were repaired on other pages, and the generated verse pages were
drawn again. 2026-12-24, after k6's first reading: the «±» in wide gaps was found here, and the rule against it was set on
other lines; it changed 19 lines, all with that sign, and took wrong numbers shown as sure from 15, 16 and 11 to 12, 14
and 11. So the set is not unseen for these faults. 2026-12-26: read once with k8. 2026-12-28: read three times more with the code of version 1.0. First with a step in
which columns set close together are read one after the other, a step worked out on other pages; pages as drawn went from 1.6 to 1.3 % of
characters wrong and scans from 6.6 to 6.4, letters as drawn from 0.4 to 0.9. Then with a photographed page laid flat before
its lines are put in order (the tables above), worked out on other pages: photos went from 7.8 to 7.9, because on one photo of verse the
two halves of the couplets are now read as two columns, while forms, tables and letters got a little better. The third reading, after the typed page
was given even margins and lost page numbers a second look, gave the same figures in every cell. k5c, read on 2026-12-23 with the code of that day, had 1.8, 3.7, 7.8, 4.4,
1.5, 6.7 and 8.4 % of characters wrong per page in the table's order, and 8, 16 and 17 wrong numbers shown as sure on the
generated pages, counted with the lower bar for a sure digit of its time (0.98; k8's is 0.993).

Time with k8, measured on 2026-12-28 on the 368 pages: 1.1 s a page, median (90th percentile 1.9 s), Apple M6, 4 threads, one reading of each page, on a machine
that carried a little other work (load average 5 on 12 cores). In headless Chrome on the same machine a 50-page scanned PDF took 4.8 s a page
(90th percentile 7.9 s).

```
python -m bench.opentest build                 # the set, from the sources named in its manifest
python -m bench.opentest check                 # its text against the training lines
python -m bench.opentest run khatkhan             # read, then the table
```

## Measured earlier, on other pages

These were measured before the open test set existed, with an earlier reader, khatkhan-k5c, unless k8 is named.

- Other public sets, whose licences do not allow them to be the release's test set: Reza2kn's 6,669 printed lines,
  81.0 % of words right and 8.8 % of characters wrong; PersianML's 75 printed pages, 51.8 % of words right in reading
  order and 83.3 % found (`python -m bench.score read KHATKHAN_DATA/models/khatkhan-k5c k5c-merged persianml fa_printed`,
  2026-12-17).
- Khatkhan's versions were compared with each other on these sets while they were made, so they are not unseen.
- k8 on Reza2kn's printed lines: 83.8 % of words right, 7.8 % of characters wrong; on PersianML's 75 printed pages 50.2 % of words
  right in reading order and 84.0 % found (`python -m bench.score`, 2026-12-26; `python -m bench.pagesets read persianml`, 2026-12-28).
- Lines in other scripts and in Latin transliteration with marks: k8 gave none of 246 without a flag. Vowelled Arabic: 2 of 30
  (`python -m bench.foreign table k8`, 2026-12-26).

## The Nastaliq reader (khatkhan-nastaliq-f)

Trained from khatkhan-k5c, an earlier ordinary reader, with a finer step along the line (every 4 px, lines drawn 1.5 times as wide), 85 % of its lines
generated Nastaliq and 15 % ordinary generated lines (`generator/nastaliq.py`; runs D, E, then F). The
Nastaliq lines were drawn in three font files: IranNastaliq 2.001 (40 %), IranNastaliq 3.09 (40 %) and Noto Nastaliq
Urdu (20 %, OFL). IranNastaliq is under a proprietary licence: the licence text that comes with 2.001 says all rights
are reserved, and version 3.09 is sold and was bought by the author. Neither font file is in the repository or in the
model, and no page drawn with them is published. The text: half verse from Ganjoor, half the
ordinary generator's Wikipedia and form lines.

Measured (`python -m bench.nreader read test E F G --tag f1222`, 2026-12-22; `python -m bench.nconvert`, 2026-12-23):

- Generated lines in IranNastaliq 1.001, a version it was not trained on (520 lines): 8.6 % of characters wrong
  clean, 25.2 % damaged (scan, photo or copy). This font decided between training runs, so it is no longer an unseen
  test.
- Generated lines in a trained font with unseen text (IranNastaliq 2.001): 1.6 % clean, 10.6 % damaged.
- Real printed Nastaliq: 49 lines from newspaper and PersianML pages, typed out by an AI model from the scan and
  checked by no person: 18.2 % of characters wrong. This is the only number on real print.
- Ordinary print read by this reader instead of k5c: 10.4 % of characters wrong on Reza2kn's printed lines (k5c 9.7 %
  without the word model), so it is used only for lines the finder marks.
- Not measured: real Nastaliq with a person's truth; any other Nastaliq font family; handwriting-like lettering.

## The Nastaliq finder (nastaliq.onnx)

Four small convolutions over the line's ink at 32 px height give the chance that a line is Nastaliq. Trained on
48,000 generated lines, half Nastaliq (IranNastaliq 2.001, Noto Nastaliq Urdu) and half in the other training fonts
(`python -m bench.nastaliq make train 48000 && python -m bench.nastaliq train v3 10 8,16,24,32 --augment`). On 3,000 +
3,000 generated test lines in fonts it never saw: 91.0 % of Nastaliq lines found at the page threshold 0.9, with 1.7
false alarms per 1,000 other lines (2026-12-18). On real pages, with the Nastaliq lines marked by eye and on the half
of each set that was not used to choose the net or its threshold: 15 of 26 Nastaliq lines found on newspaper pages
(1.0 false alarm per 1,000 other lines), 27 of 41 on PersianML's printed pages (2.5 per 1,000), no false alarm on
1,974 lines of the held-out books, 3.4 per 1,000 on generated pages. What it misses is
mostly small hand-lettered text in adverts and mastheads.

## The line finder

PaddleOCR's PP-OCRv6 small text detection model, exactly as published (PaddlePaddle/PP-OCRv6_small_det_onnx; the hash
above is the published file's). Two attempts to fine-tune it on generated pages lost words on real pages and were
dropped (2026-11-27). Its
misses and merges are part of every page number on this card: "characters wrong per page" includes lines it lost.

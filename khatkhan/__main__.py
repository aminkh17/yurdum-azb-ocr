"""Read a page, or turn a scan into a document, from the command line.

    python -m khatkhan read PAGE.jpg [--model DIR] [--json] [--as-printed] [--nastaliq [DIR]]

Prints the page's text, one line per line found, in reading order. What the reader is unsure of is marked, never
hidden: a whole line it is unsure of starts with "? " (so does a line in Nastaliq, which the ordinary reader cannot read:
--nastaliq reads such lines with the Nastaliq reader, still marked "? "), and a word it is unsure of (not in the word list, a lone
letter other than «و», a number under the digit check, a number glued to letters, or text it cannot read, shown as
�) is put in ⟦ ⟧.
--json prints every line with its box, score, weakest digit score and unsure spans instead.

A word the Persian word model put in place of what the reader saw (khatkhan/words.py) is marked unsure too.
Where old print set گ without its stroke, the line is printed with the گ put back (khatkhan/kafgaf.py) and that word marked
unsure; --as-printed prints the print's ک instead and, under such a line, the proposal with each changed word in « ».
In --json a line keeps its printed "text" and gets "edition" and "proposed" (its spans).

    python -m khatkhan convert SCAN.pdf OUT.docx|OUT.epub|OUT.pdf     # a Word file, a book or a typed PDF (khatkhan/convert.py)

    python -m khatkhan text FILE.pdf [--model DIR]           # the text of a typed PDF, put right (khatkhan/pdftext.py)
    khatkhan fetch                                           # once, before the first page: gets the model (khatkhan/models.py)

`khatkhan ...` and `python -m khatkhan ...` are the same. DIR is a release folder (rec.onnx, rec.dict.txt, lexicon.txt.gz,
words.tsv.gz, det/); without --model it is the one `khatkhan fetch` got, or KHATKHAN_DATA/models/khatkhan.
The Nastaliq reader is off unless asked for, in `read` and `convert` alike: --nastaliq DIR takes its folder
(rec.onnx, rec.dict.txt, rec.json), and --nastaliq with no folder after it the one in the release (khatkhan-nastaliq-f, the
same model the browser reader takes).
"""
from __future__ import annotations

import json
import sys

LINE_CONF = 0.90    # as bench/score.py CONF: a line under this is shown as unsure
DIGIT_CONF = 0.993  # as bench/score.py DIGIT_CONF: a number with a digit under this is shown as unsure


def marked(line) -> str:
    import re
    t, spans = line.edition or line.text, list(line.unsure)       # the edition has the text's length: spans hold
    if line.weakest_digit is not None and line.weakest_digit < DIGIT_CONF:
        spans += [m.span() for m in re.finditer(r"\S*\d\S*", t)]
    from khatkhan.numbers import raised_in
    t, spans = raised_in(t, line.raised, spans)
    out, last = [], 0
    for a, b in sorted(map(tuple, set(map(tuple, spans)))):
        if a < last:
            continue
        out += [t[last:a], "⟦", t[a:b], "⟧"]; last = b
    out.append(t[last:])
    return ("? " if line.conf < LINE_CONF or line.nastaliq else "") + "".join(out)


def proposed(line) -> str:
    out, last = [], 0
    for a, b in line.proposed:
        out += [line.edition[last:a], "«", line.edition[a:b], "»"]; last = b
    return "  → " + "".join(out) + line.edition[last:]


def nastaliq_arg(argv: list) -> list:
    """argv with the folder filled in after a bare --nastaliq: the word after it counts as its folder only when it is an
    existing folder, so `--nastaliq OUT.pdf` and `--nastaliq --json` both take the default."""
    from pathlib import Path
    if "--nastaliq" not in argv:
        return argv
    i = argv.index("--nastaliq")
    if i + 1 < len(argv) and Path(argv[i + 1]).is_dir():
        return argv
    from khatkhan import models
    model = Path(argv[argv.index("--model") + 1]) if "--model" in argv[:-1] else None
    return argv[:i + 1] + [str(models.nastaliq(model))] + argv[i + 1:]


def main(argv):
    if argv and argv[0] in ("fetch", "where"):
        from khatkhan import models
        if argv[0] == "fetch":
            return models.fetch(argv[1:])
        print(models.folder()); return 0
    if argv and argv[0] == "text":
        return text(argv[1:])
    argv = nastaliq_arg(list(argv))
    if argv and argv[0] == "convert":
        from khatkhan.convert import main as convert
        return convert(argv[1:])
    if len(argv) < 2 or argv[0] != "read":
        print(__doc__); return 0 if argv and argv[0] in ("--help", "-h", "help") else 2
    import cv2
    from khatkhan.reader import Reader
    model = argv[argv.index("--model") + 1] if "--model" in argv else None
    img = cv2.imread(argv[1])
    if img is None:
        print(f"cannot read the image {argv[1]}", file=sys.stderr); return 1
    lines = Reader(model, nastaliq_model=argv[argv.index("--nastaliq") + 1] if "--nastaliq" in argv else None).read_page(img)
    if "--json" in argv:
        print(json.dumps([dict(box=l.box, text=l.text, conf=round(l.conf, 4), weakest_digit=l.weakest_digit,
                               unsure=l.unsure, nastaliq=l.nastaliq, raised=l.raised, **(dict(nread=round(l.nread, 4)) if l.nread is not None else {}),
                               **(dict(edition=l.edition, proposed=l.proposed)
                                                                       if l.proposed else {})) for l in lines],
                         ensure_ascii=False, indent=1))
    else:
        if "--as-printed" in argv:
            from dataclasses import replace
            print("\n".join(marked(replace(l, edition="")) + ("\n" + proposed(l) if l.proposed else "") for l in lines))
        else:
            print("\n".join(marked(l) for l in lines))
    return 0


def text(argv) -> int:
    """A typed PDF's text; a page whose letters cannot be trusted is read from its picture, like a scan."""
    from pathlib import Path
    from khatkhan import models, pdftext, textlayer
    model = Path(argv[argv.index("--model") + 1]) if "--model" in argv[:-1] else models.folder()
    if not argv or not Path(argv[0]).is_file():
        print("khatkhan text FILE.pdf [--model DIR]", file=sys.stderr); return 2
    import pypdfium2 as pdfium
    try:
        doc = pdfium.PdfDocument(argv[0])
    except pdfium.PdfiumError as e:
        print(f"cannot open {argv[0]}: {e}", file=sys.stderr); return 1
    words, reader = textlayer.word_list(model), None
    for i in range(len(doc)):
        t, v, _ = pdftext.best_marked(doc[i].get_textpage(), words)      # unsure numbers in ⟦ ⟧, as a scan's
        if t is None:
            if reader is None:
                from khatkhan.pdf import Scan
                from khatkhan.reader import Reader
                reader, scan = Reader(model), Scan([argv[0]])
            t = "\n".join(marked(l) for l in reader.read_page(scan.image(i)[0]))
            print(f"page {i + 1}: read from its picture ({v.why})", file=sys.stderr)
        print(("\n" if i else "") + t)
    return 0


def run():
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    run()

"""A scan in, an editable document out.

    python -m khatkhan convert SCAN.pdf [PAGE.jpg ...] OUT.docx|OUT.epub|OUT.pdf [--model DIR] [--font FILE.ttf] [--font-name NAME]
                            [--pages 1-20] [--searchable] [--plain] [--keep] [--nastaliq DIR] [--strips]

OUT.docx is a Word file with flowing right-to-left paragraphs, OUT.epub a book for phones and e-readers (khatkhan/epub.py),
OUT.pdf a typed PDF. --searchable keeps the scan visible in
the PDF and lays the text under it. Words Khatkhan is unsure of are marked yellow; --plain leaves the marks out.

Pages are read one at a time and each is saved in OUT's work folder (OUT.khatkhan/) before the next begins, so a long book
that is interrupted goes on where it stopped; the folder is removed when the document is written, unless --keep.

Lines in Nastaliq are kept as pictures of the scan. --nastaliq DIR (a folder with the Nastaliq reader: rec.onnx,
rec.dict.txt, rec.json) types them instead, every word marked unsure, and keeps the picture only where the reader
finds its own reading hopeless (khatkhan/document.py NASTALIQ_HOPELESS).

--strips finds the lines strip by strip, as the browser page does (khatkhan.reader.DET_STRIP), instead of on the whole
page at once: about half a gigabyte less memory at the peak (1.0-1.2 against 1.6-1.8 GB on 20 generated phone photos),
the text as good within chance, 6-15 % slower. Off by default.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

from khatkhan import models, paths

FACES = ["NotoNaskhArabic[wght].ttf", "Vazirmatn[wght].ttf"]


def faces(font: str | None, model: Path):
    """(regular, bold, family name): the font asked for, else the open ones beside the model, then in KHATKHAN_DATA."""
    from khatkhan.pdf import Face
    found = []
    for n in FACES:
        for d in [model / "fonts"] + ([paths.sub("fonts", "test")] if os.environ.get("KHATKHAN_DATA") else []):
            if (d / n).exists():
                found.append(d / n); break
    files = ([Path(font)] if font else []) + found
    if not files:
        raise SystemExit("no font: give one with --font FILE.ttf")
    from fontTools.ttLib import TTFont
    var = ["fvar" in TTFont(f, lazy=True, fontNumber=0) for f in files]
    name = TTFont(files[0], lazy=True, fontNumber=0)["name"].getDebugName(1)
    return [Face(f, 400 if v else None) for f, v in zip(files, var)], [Face(f, 700 if v else None) for f, v in zip(files, var)], name


def page_numbers(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a) - 1, min(n, int(b or a)))
    return list(dict.fromkeys(i for i in out if 0 <= i < n))       # 1-3,2-4 asks for page 2 once


def read_pages(reader, scan, which: list[int], work: Path, log=print):
    """Read and lay out each page not yet in `work`: page-0001.json, its pictures, and the time it took."""
    import cv2
    from khatkhan.document import layout_page
    work.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(which):
        f = work / f"page-{i + 1:04d}.json"
        if f.exists():
            continue
        t0 = time.perf_counter()
        img, width = scan.image(i)
        t1 = time.perf_counter()
        lines = reader.read_page(img)
        # the document shows the ک/گ chooser's edition (decided 2026-12-18), its changed words already marked unsure
        from dataclasses import replace
        lines = [replace(l, text=l.edition) if l.edition else l for l in lines]
        t2 = time.perf_counter()
        count = [0]

        def save(crop):
            count[0] += 1
            name = f"page-{i + 1:04d}-{count[0]}.jpg"
            cv2.imwrite(str(work / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
            return name
        try:
            pg = layout_page(img, lines, width, tables=getattr(reader, "tables", None) or [], save=save,
                             flat=getattr(reader, "flat", None))
        except Exception as e:      # one odd page must not cost a book, nor vanish: it stays as a picture, and is named
            pg = picture_page(img, width, save)
            log(f"page {i + 1} is kept as a picture, its layout failed: {type(e).__name__}: {e}", flush=True)
        for what, box, *text in getattr(pg, "left", None) or []:       # said, not hidden
            where = f"at {', '.join(f'{v:.0f}' for v in box)} points"
            log(f"page {i + 1}: " + (f"brown spots on the paper left out, {where}" if what == "spots" else
                                     f"an ornament beside a heading, read as {text[0]}, kept as a picture and not as text, {where}"), flush=True)
        t3 = time.perf_counter()
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(page=pg.to_dict(), ms=dict(load=1e3 * (t1 - t0), read=1e3 * (t2 - t1), layout=1e3 * (t3 - t2))),
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)
        log(f"page {k + 1} of {len(which)}: {len(lines)} lines, {t3 - t0:.1f} s", flush=True)


def picture_page(img, width, save):
    """A page that is nothing but its scan."""
    from khatkhan.document import A4_H, A4_W, Block, Page
    H, W = img.shape[:2]
    w = width or (min(A4_W, A4_H * W / H) if H >= W else min(A4_H, A4_W * W / H))
    w, h = round(w, 2), round(H * w / W, 2)
    return Page(w, h, [Block("image", [0.0, 0.0, w, h], column=[0.0, w], align="center", image=save(img))])


def source_key(src: list, model: Path, nmodel: Path | None = None) -> str:
    """What the saved pages depend on: the scans, the models' files and Khatkhan's own code."""
    stat = lambda p: [str(p.resolve()), p.stat().st_size, p.stat().st_mtime]  # noqa: E731
    files = [q for m in [model] + ([nmodel] if nmodel else []) for p in sorted(m.iterdir())
             for q in (sorted(p.iterdir()) if p.is_dir() else [p]) if q.is_file()]
    code = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()
    return json.dumps([[stat(Path(s)) for s in src], [stat(p) for p in files], code])


def build(out: Path, work: Path, which: list[int], reg, bold, name, scan=None, searchable=False, mark=True, title=""):
    """Write OUT from the saved pages."""
    import cv2
    from khatkhan import docx, epub, pdf
    from khatkhan.document import Page, harmonise
    pages = [Page.from_dict(json.loads((work / f"page-{i + 1:04d}.json").read_text(encoding="utf-8"))["page"]) for i in which]
    body = harmonise(pages, pdf.measurer(reg, bold), apart=not searchable or out.suffix.lower() == ".docx")
    pics = lambda n: (work / n).read_bytes()  # noqa: E731
    if out.suffix.lower() == ".docx":
        docx.write(out, pages, name, body, pics, mark=mark, title=title)
    elif out.suffix.lower() == ".epub":
        epub.write(out, pages, body, pics, mark=mark, title=title)
    else:
        scans = None
        if searchable:
            from khatkhan.document import level

            def scans(n):       # turned as the page was turned to be laid out, so the hidden text lies on its words
                img = scan.image(which[n])[0]
                turn = pages[n].flat["turn"] if pages[n].flat else pages[n].turn     # a sheet put flat: pdf.write takes its words back
                img = level(img, turn)[0] if turn else img
                return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        pdf.write(out, pages, reg, bold, pics, scans, mark=mark, title=title)
    return pages


def main(argv: list[str]) -> int:
    opt, rest, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a in ("--model", "--font", "--font-name", "--pages", "--nastaliq"):
            if i + 1 >= len(argv):
                print(f"{a} needs a value", file=sys.stderr); return 2
            opt[a] = argv[i + 1]; i += 2
        elif a.startswith("--"):
            opt[a] = True; i += 1
        else:
            rest.append(a); i += 1
    if len(rest) < 2 or Path(rest[-1]).suffix.lower() not in (".docx", ".epub", ".pdf") or set(opt) - {
            "--model", "--font", "--font-name", "--pages", "--searchable", "--plain", "--keep", "--nastaliq", "--strips"}:
        print(__doc__); return 2
    out, src = Path(rest[-1]), rest[:-1]
    if any(Path(s).resolve() == out.resolve() for s in src):
        print("the output would overwrite the scan", file=sys.stderr); return 2
    from khatkhan.pdf import Scan
    from khatkhan.reader import DET_STRIP, Reader
    strip = DET_STRIP if "--strips" in opt else None
    model = Path(opt["--model"]) if "--model" in opt else models.folder()
    nmodel = Path(opt["--nastaliq"]) if "--nastaliq" in opt else None
    if nmodel is not None and not (nmodel / "rec.onnx").is_file():
        print(f"no Nastaliq reader in {nmodel}", file=sys.stderr); return 2
    reg, bold, name = faces(opt.get("--font"), model)
    missing = [s for s in src if not Path(s).is_file()]
    if missing:
        print("no such file: " + ", ".join(missing), file=sys.stderr); return 2
    try:
        scan = Scan(src)
    except (RuntimeError, ValueError) as e:     # PDFium's own error: a damaged file, or one with a password
        print(f"cannot open the scan: {e}", file=sys.stderr); return 1
    try:
        which = page_numbers(opt.get("--pages"), len(scan))
    except ValueError:
        print(f"--pages takes numbers, as in 1-20 or 3,7-9, not {opt['--pages']}", file=sys.stderr); return 2
    if not which:
        print("no such pages", file=sys.stderr); return 2
    # the save points belong to these scans read by this model: anything else starts afresh
    work = out.with_name(out.name + ".khatkhan")
    # (pages found in strips are not mixed with pages found on the whole page)
    key, mine = source_key(src, model, nmodel) + ("strips" if strip else ""), work / "source.json"
    if work.exists() and (not mine.exists() or mine.read_text() != key):
        if not mine.exists() and any(p.name != "source.part" for p in work.iterdir()):
            print(f"{work} is in the way and is not Khatkhan's", file=sys.stderr); return 2
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    part = work / "source.part"
    part.write_text(key); part.replace(mine)
    try:
        read_pages(Reader(model, tables=True, nastaliq_model=nmodel, det_strip=strip), scan, which, work)   # tables: costs ordinary reading a little order
    except (RuntimeError, ValueError) as e:     # a file that is no picture, a damaged page; the pages read so far stay for the next try
        print(e, file=sys.stderr); return 1
    build(out, work, which, reg, bold, opt.get("--font-name") or name, scan, "--searchable" in opt, "--plain" not in opt, Path(src[0]).stem)
    if "--keep" not in opt:
        shutil.rmtree(work)
    print(out)
    return 0

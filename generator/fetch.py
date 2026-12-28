"""Everything the generator reads that is not code: fonts, Persian Wikipedia, Wikidata names and places, and which
field words Wikipedia attests. All of it lands in KHATKHAN_DATA; each step skips what is already there, so a broken
connection is resumed by running it again.

    python -m generator.fetch            # fonts (train and test), the Wikipedia shard, the Wikidata lists
    python -m generator.fetch --fonts | --wiki | --lists
    python -m generator.fetch --attest   # then text/attested.json: which field words Wikipedia has (a few minutes)

Open licences only, read at the source when fetched:
  fonts     a Google Fonts family's `license:` line in its METADATA.pb, or a GitHub repository's licence through
            the GitHub API, must read OFL or Apache-2.0, or the font is refused. Where GitHub cannot classify a
            repository's licence file (NOASSERTION), the file was read by hand and its reading is in BY_HAND:
            Sahel, Samim, Shabnam, Gandom are SIL OFL 1.1 with Latin glyphs under Apache-2.0 (read 2026-11-26);
            Tanha and Nahid are their designer's changes in the public domain over Roboto (Apache-2.0) and DejaVu
            (Bitstream Vera licence) (read 2026-10-22). A font in neither is refused.
            FONTS.md lists every font Khatkhan was trained on with its licence and split (python -m generator.fonts_table);
            the ones marked `not open` there are not fetched here. Fonts of your own go into KHATKHAN_DATA/fonts/train.
  text      Persian Wikipedia, HF wikimedia/wikipedia 20231101.fa, shard 1 of 4 (CC BY-SA 4.0).
  names     Wikidata (CC0): the Persian labels of people with Iranian or Afghan citizenship, and of Iranian and
            Afghan settlements. They are split into given and family names and recombined at random, so no line
            names a real person.

The test split holds official-letter look-alikes (naskh text faces and plain sans faces) that no training line ever
sees.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request

from khatkhan import paths

UA = {"User-Agent": "ocr-training-data-fetch/0.1"}
GF = "https://raw.githubusercontent.com/google/fonts/main/ofl"
OPEN = {"OFL", "OFL-1.1", "Apache-2.0", "APACHE2"}

# Google Fonts families with Arabic-script coverage and their files (as listed on 2026-11-26). Whether a file has every Persian letter and
# digit is checked per font when it is loaded (generator/fonts.py), not trusted from here. Calligraphic and display
# faces that are not document type (Blaka, Ruwudu) are left out; Aref Ruqaa came in for k2, see below.
GOOGLE_TRAIN = {
    # added for k2 (2026-11-26): Nastaliq for poetry, titles and signs, Ruqaa and display faces; real pages use them
    # and k1 never saw them. Kept only if they hold every Persian letter and digit (generator/fonts.py). Qahiri
    # (square Kufic) and Vibes were tried and left out: lines drawn in them were unreadable to a person.
    "notonastaliqurdu": ["NotoNastaliqUrdu[wght].ttf"],
    "gulzar": ["Gulzar-Regular.ttf"],
    "arefruqaa": ["ArefRuqaa-Bold.ttf", "ArefRuqaa-Regular.ttf"],
    "jomhuria": ["Jomhuria-Regular.ttf"],
    "katibeh": ["Katibeh-Regular.ttf"],
    "rakkas": ["Rakkas-Regular.ttf"],
    "marhey": ["Marhey[wght].ttf"],
    "handjet": ["Handjet[ELGR,ELSH,wght].ttf"],
    "amiri": ["Amiri-Bold.ttf", "Amiri-BoldItalic.ttf", "Amiri-Italic.ttf", "Amiri-Regular.ttf"],
    "scheherazadenew": ["ScheherazadeNew-Bold.ttf", "ScheherazadeNew-Medium.ttf", "ScheherazadeNew-Regular.ttf", "ScheherazadeNew-SemiBold.ttf"],
    "notosansarabic": ["NotoSansArabic[wdth,wght].ttf"],
    "notokufiarabic": ["NotoKufiArabic[wght].ttf"],
    "harmattan": ["Harmattan-Bold.ttf", "Harmattan-Medium.ttf", "Harmattan-Regular.ttf", "Harmattan-SemiBold.ttf"],
    "markazitext": ["MarkaziText[wght].ttf"],
    "lateef": ["Lateef-Bold.ttf", "Lateef-ExtraBold.ttf", "Lateef-ExtraLight.ttf", "Lateef-Light.ttf", "Lateef-Medium.ttf", "Lateef-Regular.ttf", "Lateef-SemiBold.ttf"],
    "mada": ["Mada[wght].ttf"],
    "cairo": ["Cairo[slnt,wght].ttf"],
    "tajawal": ["Tajawal-Black.ttf", "Tajawal-Bold.ttf", "Tajawal-ExtraBold.ttf", "Tajawal-ExtraLight.ttf", "Tajawal-Light.ttf", "Tajawal-Medium.ttf", "Tajawal-Regular.ttf"],
    "ibmplexsansarabic": ["IBMPlexSansArabic-Bold.ttf", "IBMPlexSansArabic-ExtraLight.ttf", "IBMPlexSansArabic-Light.ttf", "IBMPlexSansArabic-Medium.ttf", "IBMPlexSansArabic-Regular.ttf", "IBMPlexSansArabic-SemiBold.ttf", "IBMPlexSansArabic-Thin.ttf"],
    "almarai": ["Almarai-Bold.ttf", "Almarai-ExtraBold.ttf", "Almarai-Light.ttf", "Almarai-Regular.ttf"],
    "readexpro": ["ReadexPro[HEXP,wght].ttf"],
    "elmessiri": ["ElMessiri[wght].ttf"],
    "changa": ["Changa[wght].ttf"],
    "alexandria": ["Alexandria[wght].ttf"],
    "lalezar": ["Lalezar-Regular.ttf"],
    "reemkufi": ["ReemKufi[wght].ttf"],
    "baloobhaijaan2": ["BalooBhaijaan2[wght].ttf"],
    "kufam": ["Kufam-Italic[wght].ttf", "Kufam[wght].ttf"],
    "mirza": ["Mirza-Bold.ttf", "Mirza-Medium.ttf", "Mirza-Regular.ttf", "Mirza-SemiBold.ttf"],
    "lemonada": ["Lemonada[wght].ttf"],
    "notosansarabicui": ["NotoSansArabicUI[wdth,wght].ttf"],
    "rubik": ["Rubik-Italic[wght].ttf", "Rubik[wght].ttf"],
    "playpensansarabic": ["PlaypenSansArabic[wght].ttf"],
}
# family -> (source, files, split). gf: Google Fonts family; gh: a GitHub repository (owner/name).
FONTS = {
    "Sahel": ("gh:rastikerdar/sahel-font", ["dist/Sahel.ttf", "dist/Sahel-Bold.ttf"], "train"),
    "Samim": ("gh:rastikerdar/samim-font", ["dist/Samim.ttf", "dist/Samim-Bold.ttf"], "train"),
    "Shabnam": ("gh:rastikerdar/shabnam-font", ["dist/Shabnam.ttf", "dist/Shabnam-Bold.ttf"], "train"),
    "Tanha": ("gh:rastikerdar/tanha-font", ["dist/Tanha.ttf"], "train"),
    "Parastoo": ("gh:rastikerdar/parastoo-font", ["dist/Parastoo.ttf", "dist/Parastoo-Bold.ttf"], "train"),
    "Gandom": ("gh:rastikerdar/gandom-font", ["dist/Gandom.ttf"], "train"),
    "Nahid": ("gh:rastikerdar/nahid-font", ["dist/Nahid.ttf"], "train"),
    "Estedad": ("gh:aminabedi68/Estedad", ["fonts/ttf/Estedad-Regular.ttf", "fonts/ttf/Estedad-Bold.ttf"], "train"),
    "Zain": ("gf:zain", ["Zain-Regular.ttf", "Zain-Bold.ttf", "Zain-Light.ttf"], "train"),
    # held out, for testing only
    "Vazirmatn": ("gf:vazirmatn", ["Vazirmatn[wght].ttf"], "test"),
    "Noto Naskh Arabic": ("gf:notonaskharabic", ["NotoNaskhArabic[wght].ttf"], "test"),
    "Noto Naskh Arabic UI": ("gf:notonaskharabicui", ["NotoNaskhArabicUI[wght].ttf"], "test"),
    "Beiruti": ("gf:beiruti", ["Beiruti[wght].ttf"], "test"),
    "Behdad": ("gh:font-store/BehdadFont", ["dist/Behdad-Regular.ttf"], "test"),
    "Mikhak": ("gh:aminabedi68/Mikhak", ["fonts/ttf/Mikhak-Regular.ttf", "fonts/ttf/Mikhak-Bold.ttf"], "test"),
}
# Other scripts, drawn beside Persian in a few training lines and labelled as unreadable (alphabet.UNK), so that
# text Khatkhan cannot read comes out flagged: k1 read Russian as sure Latin (6 of 24 lines unflagged, 2026-11-26).
FOREIGN = {
    "notosans": ["NotoSans[wdth,wght].ttf"], "notoserif": ["NotoSerif[wdth,wght].ttf"],
    "ptserif": ["PT_Serif-Web-Regular.ttf", "PT_Serif-Web-Bold.ttf"],
    "notosanshebrew": ["NotoSansHebrew[wdth,wght].ttf"], "notosansdevanagari": ["NotoSansDevanagari[wdth,wght].ttf"],
    "notosansthai": ["NotoSansThai[wdth,wght].ttf"], "notosansarmenian": ["NotoSansArmenian[wdth,wght].ttf"],
    "notosansgeorgian": ["NotoSansGeorgian[wdth,wght].ttf"], "notosanssc": ["NotoSansSC[wght].ttf"],
    "notosanskr": ["NotoSansKR[wght].ttf"], "notosansjp": ["NotoSansJP[wght].ttf"],
}
BY_HAND = {
    "rastikerdar/sahel-font": "SIL OFL 1.1",
    "rastikerdar/samim-font": "SIL OFL 1.1; Latin glyphs from Open Sans, Apache-2.0",
    "rastikerdar/shabnam-font": "SIL OFL 1.1; Latin glyphs from Roboto, Apache-2.0",
    "rastikerdar/gandom-font": "SIL OFL 1.1; Latin glyphs from Noto Serif, Apache-2.0",
    "rastikerdar/tanha-font": "public domain (designer's changes); Roboto glyphs Apache-2.0; DejaVu: Bitstream Vera licence",
      "rastikerdar/nahid-font": "public domain (designer's changes); Roboto glyphs Apache-2.0; DejaVu: Bitstream Vera licence",
}
WIKI = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.fa/train-00001-of-00004.parquet"
PEOPLE = {"people_fa_iran": "Q794", "people_fa_afghanistan": "Q889"}
PLACES = {"places_fa_iran": "Q794", "places_fa_afghanistan": "Q889"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as f:
        return f.read()


def licence(source: str) -> str:
    kind, ref = source.split(":", 1)
    if kind == "gf":
        return re.search(r'license:\s*"([^"]+)"', get(f"{GF}/{ref}/METADATA.pb").decode()).group(1)
    spdx = json.loads(get(f"https://api.github.com/repos/{ref}/license"))["license"]["spdx_id"]
    if spdx == "NOASSERTION" and ref in BY_HAND:
        return BY_HAND[ref]
    return spdx


def fonts():
    fj = paths.sub("fonts", "fetched.json")
    got = json.loads(fj.read_text(encoding="utf-8")) if fj.exists() else {}      # other fonts' lines stay
    todo = [(fam, f"gf:{fam}", files, "train") for fam, files in GOOGLE_TRAIN.items()] + [(k, *v) for k, v in FONTS.items()] + \
        [(fam, f"gf:{fam}", files, "foreign") for fam, files in FOREIGN.items()]
    for fam, source, files, split in todo:
        lic = licence(source)
        if lic not in OPEN and lic not in BY_HAND.values():
            print("refused", fam, lic); continue
        kind, ref = source.split(":", 1)
        d = paths.sub("fonts", split); d.mkdir(parents=True, exist_ok=True)
        for f in files:
            name = f.rsplit("/", 1)[-1]
            dst = d / name
            if not dst.exists():
                url = f"{GF}/{ref}/{urllib.parse.quote(f)}" if kind == "gf" else \
                    f"https://raw.githubusercontent.com/{ref}/HEAD/{urllib.parse.quote(f)}"
                dst.write_bytes(get(url))
            got[name] = dict(family=fam, split=split, licence=lic, source=source)
        print(fam, lic, split, len(files), flush=True)
    fj.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")


def wiki():
    dst = paths.sub("text", "wiki", "fa-00001.parquet")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.with_suffix(".part").write_bytes(get(WIKI))
        dst.with_suffix(".part").rename(dst)
    print("wiki", dst)


def sparql(q: str) -> list[dict]:
    url = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": q})
    req = urllib.request.Request(url, headers={**UA, "Accept": "text/csv"})
    # The query service allowed one request a minute while it was rate-limiting (429, 2026-11-23): wait before each.
    for attempt in range(6):
        time.sleep(65)
        try:
            with urllib.request.urlopen(req, timeout=300) as f:
                return list(csv.DictReader(io.StringIO(f.read().decode())))
        except Exception as e:  # noqa: BLE001  (timeouts and 429: wait and retry)
            print("retry", attempt, e, flush=True)
    raise SystemExit("Wikidata did not answer")


def lists():
    d = paths.sub("text", "wikidata"); d.mkdir(parents=True, exist_ok=True)
    # settlements by direct type only: the subclass path (P31/P279* Q486972) timed out (504, 2026-11-23)
    types = "wd:Q515 wd:Q3957 wd:Q532 wd:Q486972 wd:Q1549591 wd:Q5119 wd:Q1637706 wd:Q2039348"
    for name, c in {**PEOPLE, **PLACES}.items():
        out = d / f"{name}.csv"
        if out.exists():
            continue
        if name.startswith("people"):
            q = f'SELECT ?l WHERE {{ ?p wdt:P31 wd:Q5; wdt:P27 wd:{c}; rdfs:label ?l. FILTER(lang(?l)="fa") }} LIMIT 60000'
        else:
            q = (f'SELECT DISTINCT ?l WHERE {{ VALUES ?t {{ {types} }} ?p wdt:P31 ?t; wdt:P17 wd:{c}; rdfs:label ?l. '
                 f'FILTER(lang(?l)="fa") }} LIMIT 40000')
        rows = sparql(q)
        out.write_text("l\n" + "\n".join(r["l"].replace("\n", " ") for r in rows) + "\n", encoding="utf-8")
        print(name, len(rows), flush=True)
    (d / "README.txt").write_text("Wikidata (CC0 1.0), queried with generator/fetch.py on " + time.strftime("%Y-%m-%d") +
                                  ": Persian labels of people (P31 Q5) by citizenship (P27) and of settlements (P17).\n")


def attest():
    """Which field words occur verbatim in the Wikipedia shard: text/attested.json."""
    import pyarrow.parquet as pq
    from generator.fields import candidate_words
    from generator.text import clean
    out = paths.sub("text", "attested.json")
    left, found = set(candidate_words()), set()
    col = pq.read_table(paths.sub("text", "wiki", "fa-00001.parquet"), columns=["text"]).column("text")
    for i in range(len(col)):
        txt = " " + re.sub(r"\s+", " ", clean(col[i].as_py())) + " "
        hit = {w for w in left if f" {w} " in txt or f" {w}:" in txt or f" {w}،" in txt}
        found |= hit; left -= hit
        if not left:
            break
    out.write_text(json.dumps({"fa": dict(found=sorted(found), missing=sorted(left), articles=i + 1)}, ensure_ascii=False, indent=1))
    print(len(found), "attested,", len(left), "not:", sorted(left)[:40])


if __name__ == "__main__":
    a = set(sys.argv[1:])
    if "--attest" in a:
        attest()
    else:
        everything = not a & {"--fonts", "--wiki", "--lists"}
        if everything or "--fonts" in a:
            fonts()
        if everything or "--wiki" in a:
            wiki()
        if everything or "--lists" in a:
            lists()

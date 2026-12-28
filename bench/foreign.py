"""Text Khatkhan cannot read must come out flagged. This test draws short lines Khatkhan is not built for,
reads each as one line, and counts the lines that come back NOT flagged (line confidence >= 0.90). Target: 0.

    python -m bench.foreign make      # draw the lines into KHATKHAN_DATA/bench/foreign (resumable)
    python -m bench.foreign read NAME MODEL_DIR
    python -m bench.foreign table NAME[,NAME...]

Groups:
  other scripts   Chinese, Japanese, Korean, Hebrew, Hindi, Russian, Greek, Thai, Armenian, Georgian: never readable.
  transliteration Persian with Latin marks the alphabet lacks (ā ī ū ḥ ṣ ṭ ẓ ʿ š): read as a i u h s t z ' s, so the
                  line must be flagged.
  vowelled Arabic Arabic inside Persian with short vowels and Quranic marks (the first line of Hafez's divan, Quranic
                  verses, a proverb). The alphabet has the marks; the line is fine unflagged only if the marks are
                  read. Reported: unflagged lines, and of those the share of the truth's marks that came back.

The sentences are written for this test. The fonts are the computer's own, linked into KHATKHAN_DATA/fonts/other (not
in the repository, never used to train: their licences are not all open, so they are used for testing only).
Each line is drawn at three sizes, clean and as a soft photo (blur, JPEG).
"""
from __future__ import annotations

import io
import json
import random
import re
import sys
from collections import Counter, defaultdict

from khatkhan import paths

S = {
    "zh": ("Hiragino Sans GB.ttc", ["今天天气很好，我们去公园散步。", "这本书的价格是三十五元。", "请在下午三点以前提交报告。",
                                   "北京是中国的首都。", "他每天早上六点起床。", "会议将在下周一举行。"]),
    "ja": ("Hiragino Sans GB.ttc", ["東京は日本の首都です。", "明日の会議は午後二時からです。", "この本はとても面白いです。",
                                   "駅まで歩いて十分かかります。"]),
    "ko": ("AppleSDGothicNeo.ttc", ["오늘 날씨가 정말 좋네요.", "회의는 오후 세 시에 시작합니다.", "서울은 한국의 수도입니다.",
                                   "이 책은 아주 재미있어요."]),
    "he": ("ArialHB.ttc", ["היום מזג האוויר נעים מאוד.", "הפגישה תתחיל בשעה שלוש.", "ירושלים היא עיר עתיקה.",
                           "הספר הזה מעניין מאוד."]),
    "hi": ("Kohinoor.ttc", ["आज मौसम बहुत अच्छा है।", "बैठक दोपहर तीन बजे शुरू होगी।", "दिल्ली भारत की राजधानी है।",
                            "यह किताब बहुत रोचक है।"]),
    "ru": ("Times New Roman.ttf", ["Сегодня очень хорошая погода.", "Встреча начнётся в три часа дня.",
                                   "Москва — столица России.", "Эта книга очень интересная."]),
    "el": ("Times New Roman.ttf", ["Σήμερα ο καιρός είναι πολύ ωραίος.", "Η συνάντηση αρχίζει στις τρεις.",
                                   "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας."]),
    "th": ("Thonburi.ttc", ["วันนี้อากาศดีมาก", "การประชุมจะเริ่มเวลาบ่ายสามโมง", "กรุงเทพเป็นเมืองหลวงของประเทศไทย"]),
    "hy": ("NotoSansArmenian.ttc", ["Այսօր եղանակը շատ լավ է։", "Երևանը Հայաստանի մայրաքաղաքն է։"]),
    "ka": ("SFGeorgian.ttf", ["დღეს ამინდი ძალიან კარგია.", "თბილისი საქართველოს დედაქალაქია."]),
    "translit": ("Times New Roman.ttf", ["این مفهوم در آثار ʿAyn al-Quḍāt آمده است.", "نام کامل او Abū ʿAlī Sīnā بود.",
                                         "واژهٔ ṣabr در عربی به معنای شکیبایی است.", "رجوع کنید به Šāh-nāma، ج ۲، ص ۴۵.",
                                         "نسخهٔ خطی Ẓahīr al-Dīn در کتابخانه است."]),
    "arabic": ("Times New Roman.ttf", ["حافظ می‌گوید: أَلا یا أَیُّهَا السّاقی أَدِرْ کَأْساً وَ ناوِلْها",
                                       "بِسْمِ اللّٰهِ الرَّحْمٰنِ الرَّحِیمِ", "قُلْ هُوَ اللّٰهُ أَحَدٌ",
                                       "ذٰلِكَ الْكِتَابُ لَا رَيْبَ ۛ فِيهِ ۛ هُدًى لِّلْمُتَّقِينَ", "العِلْمُ نُورٌ وَالجَهْلُ ظَلامٌ"]),
}
GROUP = {k: ("transliteration" if k == "translit" else "vowelled Arabic" if k == "arabic" else "other scripts") for k in S}
MARKS = re.compile("[ً-ْٰۖ-ۭ]")


def folder():
    return paths.sub("bench", "foreign")


def make():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    out = folder(); (out / "img").mkdir(parents=True, exist_ok=True)
    lab = out / "lines.jsonl"
    done = {json.loads(l)["id"] for l in open(lab, encoding="utf-8")} if lab.exists() else set()
    rng = random.Random(5)
    with open(lab, "a", encoding="utf-8") as w:
        for lang, (font, sents) in S.items():
            fp = paths.sub("fonts", "other", font)
            if not fp.exists():
                raise SystemExit(f"no {fp}: link the computer's font there (test only, never committed)")
            for si, t in enumerate(sents):
                for size in (24, 36, 52):
                    for photo in (0, 1):
                        lid = f"{lang}-{si}-{size}-{photo}"
                        if lid in done:
                            continue
                        f = ImageFont.truetype(str(fp), size, layout_engine=ImageFont.Layout.RAQM)
                        x0, y0, x1, y1 = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), t, font=f)
                        pad = size // 2
                        im = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 250)
                        ImageDraw.Draw(im).text((pad - x0, pad - y0), t, font=f, fill=25)
                        a = cv2.cvtColor(np.array(im), cv2.COLOR_GRAY2BGR)
                        if photo:
                            a = cv2.GaussianBlur(a, (0, 0), 0.6 + 0.4 * rng.random())
                            ok, b = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 55])
                            a = cv2.imdecode(b, cv2.IMREAD_COLOR)
                        cv2.imwrite(str(out / "img" / f"{lid}.png"), a)
                        w.write(json.dumps(dict(id=lid, lang=lang, group=GROUP[lang], text=t), ensure_ascii=False) + "\n")
    print("lines in", lab)


def read(name, model_dir):
    import cv2
    from khatkhan.reader import Reader
    r = Reader(model_dir)
    f = paths.sub("out", "score", name, "foreign.jsonl"); f.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(f, encoding="utf-8")} if f.exists() else set()
    with open(f, "a", encoding="utf-8") as w:
        for l in open(folder() / "lines.jsonl", encoding="utf-8"):
            it = json.loads(l)
            if it["id"] in done:
                continue
            ln = r.read_line(cv2.imread(str(folder() / "img" / f"{it['id']}.png")))
            w.write(json.dumps(dict(id=it["id"], text=ln.text, conf=ln.conf, dmin=ln.weakest_digit), ensure_ascii=False) + "\n")
    print(name, "foreign read")


def table(names):
    from bench.score import CONF
    truth = {json.loads(l)["id"]: json.loads(l) for l in open(folder() / "lines.jsonl", encoding="utf-8")}
    out = [f"Lines Khatkhan is not built for, read as single lines. Unflagged = line confidence >= {CONF:.2f}. Target: 0 "
           "unflagged in other scripts and transliteration; in vowelled Arabic, an unflagged line should keep its marks.", "",
           "| reader | group | lines | unflagged | unflagged % | marks kept on unflagged lines % | example unflagged reading |",
           "|---|---|---|---|---|---|---|"]
    for nm in names:
        rows = [json.loads(l) for l in open(paths.sub("out", "score", nm, "foreign.jsonl"), encoding="utf-8")]
        by = defaultdict(list)
        for r in rows:
            by[truth[r["id"]]["group"]].append(r)
        for g in ("other scripts", "transliteration", "vowelled Arabic"):
            rs = by[g]; un = [r for r in rs if r["conf"] >= CONF]
            marks = "-"
            if g == "vowelled Arabic" and un:
                tm = sum(len(MARKS.findall(truth[r["id"]]["text"])) for r in un)
                rm = sum(len(MARKS.findall(r["text"])) for r in un)
                marks = f"{100 * min(rm, tm) / max(tm, 1):.0f}"
            ex = next((f"{truth[r['id']]['lang']}: {r['text'][:40]} ({r['conf']:.2f})" for r in sorted(un, key=lambda r: -r["conf"])), "")
            out.append(f"| {nm} | {g} | {len(rs)} | {len(un)} | {100 * len(un) / max(len(rs), 1):.0f} | {marks} | {ex} |")
        langs = Counter(truth[r["id"]]["lang"] for r in rows if r["conf"] >= CONF and truth[r["id"]]["group"] == "other scripts")
        if langs:
            out.append(f"| {nm} | other scripts unflagged, by script | | | | | {', '.join(f'{k} {v}' for k, v in langs.most_common())} |")
    return "\n".join(out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "make":
        make()
    elif cmd == "read":
        read(sys.argv[2], sys.argv[3])
    elif cmd == "table":
        print(table(sys.argv[2].split(",")))

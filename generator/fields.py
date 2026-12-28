"""Field words and values for document lines: labels, names of months, and numbers with valid structure.

Where the words come from. The label lists below were first typed by hand for an earlier research generator. Khatkhan
keeps a word only where Persian Wikipedia has it verbatim (generator/fetch.py --attest writes attested.json, and
lines.Vocab drops the rest), so every word sequence in a line is from Wikipedia or Wikidata; only the templates that
join a label to a value, and the numbers, are this code.

What the values cover, with valid structure, because official papers carry them: Iranian national codes with their
check digit, IBANs with a valid mod-97 check (IR, and DE/AT for papers from Germany and Austria), Solar Hijri dates
that exist (month lengths, Persian month names, Dari zodiac months, weekdays), Afghan e-tazkira and paper-tazkira
numbers, postal codes, letter numbers (شماره نامه ۱۲۳/۴۵/ص), and money with the separators Persian print uses.
Numbers with zeros are over-represented on purpose: the Persian zero is a dot (or a ring) and is the digit a
reader drops first.
"""
from __future__ import annotations

# --------------------------------------------------------------------------------------------------------------
# Words (kept only where Wikipedia attests them)

LABELS = ["نام", "نام خانوادگی", "نام پدر", "شماره ملی", "کد ملی", "شماره شناسنامه", "محل تولد", "تاریخ ورود",
          "تاریخ خروج", "تاریخ انقضا", "تاریخ اعتبار", "تاریخ ثبت", "تاریخ پرداخت", "تاریخ مراجعه", "شماره تماس",
          "تلفن همراه", "تلفن ثابت", "نمابر", "پست الکترونیک", "رایانامه", "نشانی محل سکونت", "نشانی محل کار",
          "کدپستی", "شهر", "استان", "کشور", "جنسیت", "وضعیت", "شغل", "تحصیلات", "شماره کارت", "شماره شبا",
          "شماره قرارداد", "شماره فاکتور", "شماره سفارش", "شماره نامه", "شماره بیمه", "کد رهگیری", "کد پیگیری",
          "مبلغ کل", "مبلغ", "جمع کل", "مالیات", "تخفیف", "قیمت واحد", "تعداد", "مقدار", "واحد", "شرح کالا",
          "ردیف", "توضیحات", "امضا", "مهر و امضا", "تاریخ", "ساعت", "موضوع", "پیوست", "گیرنده", "فرستنده",
          "بانک", "شعبه", "نوع حساب", "نام بیمار", "نام پزشک", "نوع آزمایش", "نتیجه", "محدوده مرجع", "دوز مصرف",
          "تاریخ نوبت", "بخش", "اتاق", "طبقه", "مدت اعتبار", "نوع ویزا", "شماره پاسپورت", "تابعیت", "مذهب",
          "وضعیت اشتغال", "درآمد ماهانه", "اجاره بها", "ودیعه", "شماره پلاک", "کد اقتصادی", "شناسه ملی",
          "شماره ثبت", "نام شرکت", "مدیر عامل", "شماره پرسنلی", "سمت", "حقوق پایه", "اضافه کار", "کسورات",
          "خالص پرداختی", "شماره دانشجویی", "رشته تحصیلی", "معدل", "نیمسال", "واحد درسی", "نمره"]
DARI_MONTHS = ["حمل", "ثور", "جوزا", "سرطان", "اسد", "سنبله", "میزان", "عقرب", "قوس", "جدی", "دلو", "حوت"]
DARI_LABELS = ["نمبر تذکره", "تذکره تابعیت", "ولایت", "ولسوالی", "ناحیه", "قریه", "نام پدرکلان", "نمبر تماس",
               "نمبر مکتوب", "شهرت", "محل سکونت اصلی", "محل سکونت فعلی", "وزارت", "ریاست", "مدیریت", "معاش", "مکتوب"]
MONTHS = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
GMONTHS = ["ژانویه", "فوریه", "مارس", "آوریل", "مه", "ژوئن", "ژوئیه", "اوت", "سپتامبر", "اکتبر", "نوامبر", "دسامبر"]
WEEKDAYS = ["شنبه", "یکشنبه", "دوشنبه", "سه‌شنبه", "چهارشنبه", "پنجشنبه", "جمعه"]
CURR = ["ریال", "تومان", "یورو", "دلار", "پوند", "درهم", "لیر", "فرانک", "افغانی"]
UNITS_FA = ["کیلوگرم", "گرم", "میلی‌گرم", "متر", "سانتی‌متر", "میلی‌متر", "کیلومتر", "لیتر", "میلی‌لیتر", "متر مربع",
            "عدد", "بسته", "جعبه", "ساعت", "دقیقه", "روز", "ماه", "سال", "درصد", "نفر", "قرص", "واحد"]
DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "web.de", "gmx.de", "t-online.de", "ut.ac.ir", "sharif.edu",
           "chmail.ir", "mail.ru", "posteo.de", "uni-koeln.de", "example.org", "amt.de", "behoerde.de"]
OFFICIAL_FA = ["شماره نامه", "پیوست", "رونوشت", "موضوع", "بسمه تعالی", "باسمه تعالی", "به نام خدا", "جناب آقای",
               "سرکار خانم", "ریاست محترم", "مدیر کل", "معاون", "با سلام", "احتراماً", "محترماً", "خواهشمند است",
               "بدینوسیله", "گواهی می‌شود", "اداره کل", "دادگستری", "دادگاه", "شعبه", "وزارت کشور", "ثبت احوال",
               "اداره ثبت اسناد", "شهرداری", "دانشگاه", "بیمارستان", "سازمان تأمین اجتماعی", "اداره مالیات",
               "گواهی اشتغال به کار", "فیش حقوقی", "صورتحساب", "قبض", "قرارداد", "اجاره‌نامه", "وکالت‌نامه",
               "شناسنامه", "کارت ملی", "گذرنامه", "دانشنامه", "ریز نمرات", "گواهی", "تأییدیه", "استعلام",
               "مهر", "امضا", "نام و نام خانوادگی", "صادره از", "متولد", "فرزند", "به شماره", "مورخ", "تاریخ تولد"]
OFFICIAL_PRS = ["جمهوری اسلامی افغانستان", "امارت اسلامی افغانستان", "وزارت امور داخله", "وزارت امور خارجه",
                "وزارت صحت عامه", "وزارت معارف", "وزارت تحصیلات عالی", "ریاست", "مدیریت", "اداره", "ولایت",
                "ولسوالی", "شاروالی", "محترم", "مقام محترم", "پیشنهاد", "استعلام", "تصدیق", "شهادتنامه", "تذکره",
                "نمبر", "مکتوب", "صادره", "وارده", "معاش", "پدرکلان", "ناحیه", "قریه", "سرک", "گذر", "کوچه",
                "دیپلوم", "لیسه", "پوهنتون", "پوهنځی", "شفاخانه", "داکتر", "ماموریت", "کارمند", "مامور"]
COMB_LABELS = ["کد ملی", "شماره ملی", "شماره شناسنامه", "شماره خط", "شماره سریال", "کد پستی", "شماره حساب", "شماره کارت",
                  "تلفن همراه", "شماره پرونده", "نمبر تذکره"]


# Words print often sets with their tashdid (the unmarked spelling is what Wikipedia has): generator/lines.py marks them.
TASHDID = {"اول": "اوّل", "مدت": "مدّت", "محمد": "محمّد", "البته": "البتّه", "معلم": "معلّم", "حتی": "حتّی", "اما": "امّا", "ملت": "ملّت",
           "توجه": "توجّه", "تشکر": "تشکّر", "قوه": "قوّه", "تمدن": "تمدّن", "مقدس": "مقدّس", "مؤثر": "مؤثّر", "تصور": "تصوّر", "تحول": "تحوّل",
           "بچه": "بچّه", "نقاشی": "نقّاشی", "محل": "محلّ", "حق": "حقّ", "خط": "خطّ", "کل": "کلّ", "متعلق": "متعلّق", "مشخص": "مشخّص",
           "تولد": "تولّد", "مجسمه": "مجسّمه", "معرفی": "معرّفی", "توسط": "توسّط", "ترقی": "ترقّی", "متحد": "متّحد", "اتحاد": "اتّحاد",
           "اتفاق": "اتّفاق", "اطلاع": "اطّلاع", "اطلاعات": "اطّلاعات", "مهم": "مهمّ", "عده": "عدّه", "قصه": "قصّه", "حد": "حدّ", "سنت": "سنّت",
           "موفق": "موفّق", "مرتب": "مرتّب", "مجدد": "مجدّد", "متوجه": "متوجّه", "تعجب": "تعجّب", "تأسف": "تأسّف", "تفکر": "تفکّر",
           "تسلط": "تسلّط", "تخصص": "تخصّص", "تشخص": "تشخّص", "مکرر": "مکرّر", "مقرر": "مقرّر", "معظم": "معظّم", "مکه": "مکّه", "شدت": "شدّت",
           "قلعه": "قلعه", "دقت": "دقّت", "صحت": "صحّت", "لذت": "لذّت", "ذره": "ذرّه", "دره": "درّه", "اره": "ارّه", "تپه": "تپّه", "جاده": "جادّه"}
del TASHDID["قلعه"]


def candidate_words() -> list[str]:
    """Every field word a line may use, before the Wikipedia check."""
    from generator.text import clean
    ws = LABELS + DARI_LABELS + MONTHS + DARI_MONTHS + GMONTHS + WEEKDAYS + CURR + UNITS_FA + COMB_LABELS + \
        OFFICIAL_FA + OFFICIAL_PRS
    return sorted({clean(w) for w in ws})


# --------------------------------------------------------------------------------------------------------------
# Values

def num(rng, lo=1, hi=99999):
    # a third of numbers are round, so zeros (the dot a reader drops first) are frequent
    n = rng.randint(lo, hi)
    if rng.random() < 0.35:
        n = int(round(n, -rng.randint(1, max(1, len(str(n)) - 1))))
    return max(n, lo)


def group(n, sep):
    return f"{n:,}".replace(",", sep)


def phone(rng):
    return rng.choice([f"09{rng.randint(10, 39)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}",
                       f"09{rng.randint(100000000, 399999999)}", f"0{rng.randint(11, 87)}-{rng.randint(10000000, 99999999)}",
                       f"+98 {rng.randint(900, 939)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}",
                       f"+49 {rng.randint(30, 999)} {rng.randint(100, 9999)} {rng.randint(100, 9999)}",
                       f"({rng.randint(10, 99)}) {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}"])


def mobile(rng, lang):
    if lang == "prs":
        return rng.choice([f"07{rng.randint(0, 99):02d} {rng.randint(100, 999)} {rng.randint(100, 999)}",
                           f"+93 7{rng.randint(0, 99):02d} {rng.randint(100, 999)} {rng.randint(100, 999)}"])
    return phone(rng)


def time_(rng):
    return f"{rng.randint(0, 23):02d}:{rng.choice([0, 0, 15, 30, 45, rng.randint(0, 59)]):02d}" if rng.random() < 0.6 else \
        f"{rng.randint(1, 12)}:{rng.choice(['00', '30', '15', '45'])}"


def percent(rng):
    v = rng.choice([str(rng.randint(1, 100)), f"{rng.randint(0, 99)}.{rng.randint(0, 9)}"])
    return rng.choice([f"{v}%", f"%{v}", f"{v}٪", f"٪{v}", f"{v} درصد"])


def decimal(rng):
    """A number with a decimal point as prices, measures and table cells have it, and as often the same kind of number
    with a zero where the point would stand: the reader has to tell ۳۸.۵ from ۳۸۰۵, in fonts whose zero is a dot too
    (run 2026-10-22 read ۱۴۰۵ as ۱۴.۵ when points were common and such zeros were not)."""
    a = str(rng.randint(0, 10 ** rng.randint(1, 4) - 1))
    b = "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([1, 1, 2, 2, 3])))
    s = f"{a}.{b}" if rng.random() < 0.6 or a == "0" else f"{a}0{b}"
    if rng.random() < 0.15:
        s = rng.choice(["-", "+", "±"]) + s
    return s + rng.choice(["", "", "", " درصد", "%", "٪", " متر", " کیلوگرم", " میلیون", " دلار"])


def small(rng):
    """A number of one or two digits standing alone, as a table's row numbers and counts do. Of 20,000 lines of the k6
    stream 29 were a single digit; k6 read a lone «9» as «و» on 15 of 15 clean lines and showed every one as sure
    (2026-12-24). A lone «۰» stays what it is, a dot nobody can tell from a full stop: it is not drawn alone."""
    n = rng.randint(1, 9) if rng.random() < 0.5 else rng.randint(10, 99)
    return str(n) + rng.choice(["", "", "", "", ".", "-", ")"])


def span(rng):
    """Two numbers with a dash between them: pages, years, hours. The en dash stood between digits on 37 of 20,000 lines
    and k6 read it as a hyphen on 114 to 144 of 150 clean lines, losing a digit beside it on 17 after a label."""
    a = rng.choice([rng.randint(1, 600), rng.randint(1280, 1400), rng.randint(1900, 2020)])
    b = a + rng.randint(1, 40)
    return f"{a}{rng.choice(['–', '–', '–', '-', '-', ' – ', ' - ', ' تا '])}{b}"


def signed(rng):
    """Numbers with the signs print puts beside them and the stream never drew: of 20,000 lines none held «$», «°» or «=»,
    one «€», one «×», three «−». k6 read «۳۸°» as «۳۸۰» (82 of 150 clean lines with a wrong digit), «$۳۵۱» as «۶۳۵۱»
    (14 of 150), and left «€» out of 74 of 150 lines it showed as sure (2026-12-24)."""
    n, a, b = num(rng, 1, 99999), rng.randint(1, 99), rng.randint(1, 99)
    return rng.choice([f"${n}", f"{n} $", f"{n}$", f"€{n}", f"{n} €", f"£{n}", f"{rng.randint(-30, 99)}°", f"{a}°",
                       f"{a} × {b}", f"{a}×{b}", f"{a} + {b} = {a + b}", f"{a} × {b} = {a * b}", f"{a} = {b}", f"{a} ÷ {b}",
                       f"-{n}", f"-{a}.{rng.randint(0, 9)}", f"{a} < {b}", f"{a} > {b}"])


def doubled(rng):
    """A number with a doubled digit (00, 77, 1100): CTC needs a blank between two identical characters, and the
    joint reader merged ٠٠ into ٠ and an IBAN's 77 into 7 at confidence 1.0 on phone photos."""
    d = str(rng.randint(0, 9))
    a = "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(0, 5)))
    b = "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(0, 6)))
    s = a + d * rng.choice([2, 2, 2, 3, 4]) + b
    return rng.choice([s, " ".join(s[i:i + 4] for i in range(0, len(s), 4)), s + rng.choice(["", ".", "/" + str(rng.randint(1, 99))])])


def national_code(rng):
    """Iranian کد ملی: nine digits and the check digit (sum of d_i * (10 - i) mod 11; < 2 as is, else 11 - r)."""
    d = [rng.randint(0, 9) for _ in range(9)]
    if rng.random() < 0.3:
        d[0] = 0; d[1] = 0                     # codes from Tehran start 00: doubled zeros, the merged-double trap
    r = sum(x * (10 - i) for i, x in enumerate(d)) % 11
    s = "".join(map(str, d + [r if r < 2 else 11 - r]))
    return rng.choice([s, s, f"{s[:3]}-{s[3:9]}-{s[9]}"])


def iban(rng):
    cc = rng.choices(["IR", "DE", "AT"], [0.7, 0.2, 0.1])[0]
    n = {"IR": 22, "DE": 18, "AT": 16}[cc]
    bban = "".join(str(rng.randint(0, 9)) for _ in range(n))
    if cc == "IR":
        bban = "0" + f"{rng.choice([12, 15, 16, 17, 18, 19, 55, 56, 57, 58, 59, 62, 69, 70])}" + bban[3:]
    v = int("".join(str(int(c, 36)) for c in bban + cc + "00"))
    s = f"{cc}{98 - v % 97:02d}{bban}"
    if rng.random() < 0.7:
        s = " ".join(s[i:i + 4] for i in range(0, len(s), 4))
    return rng.choice(["", "", "IBAN ", "شبا "]) + s if cc == "IR" else rng.choice(["", "IBAN "]) + s


def hijri_date(rng, months, weekdays, dari=False):
    y = rng.randint(1300, 1406) if rng.random() < 0.85 else rng.randint(1250, 1299)
    m = rng.randint(1, 12)
    d = rng.randint(1, 31 if m <= 6 else (30 if m <= 11 else rng.choice([29, 30])))
    if rng.random() < 0.45:
        return rng.choice([f"{y}/{m:02d}/{d:02d}", f"{y}/{m}/{d}", f"{d:02d}/{m:02d}/{y}", f"{y % 100:02d}/{m:02d}/{d:02d}",
                           f"{y}-{m:02d}-{d:02d}"])
    s = f"{d} {months[m - 1] if len(months) == 12 else rng.choice(months)} {y}"
    if rng.random() < 0.3:
        s = rng.choice(weekdays) + " " + s
    if rng.random() < 0.2:
        s += " " + ("هـ.ش" if not dari else rng.choice(["هـ.ش", "ه‍.ش"]))
    return s


def tazkira(rng):
    if rng.random() < 0.6:   # e-tazkira
        return f"{rng.randint(1394, 1404)}-{rng.randint(0, 9999):04d}-{rng.randint(0, 99999):05d}"
    return f"جلد {rng.randint(1, 400)} صفحه {rng.randint(1, 300)} ثبت {rng.randint(1, 9999)}"


def letter_no(rng):
    a = rng.randint(1, 9999)
    return rng.choice([f"{a}/{rng.randint(1, 99)}/{rng.choice('صدبالفپ')}", f"{rng.randint(1, 99)}/{a}",
                       f"{a}/{rng.randint(1390, 1405)}", f"{rng.randint(100, 999)}/{rng.randint(10, 99)}/{rng.randint(1000, 9999)}"])


def postal(rng):
    s = "".join(str(rng.randint(0, 9)) for _ in range(10))
    return rng.choice([s, f"{s[:5]}-{s[5:]}"])


def money(rng, curr):
    n = num(rng, 1, 999999999 if rng.random() < 0.4 else 99999)
    sep = rng.choice(["٬", ",", ".", ""])
    s = group(n, sep) if sep else str(n)
    return f"{s} {rng.choice(curr)}" if rng.random() < 0.8 else s


def digit_kind(rng):
    """Persian lines print Persian digits mostly, Latin often, Arabic-Indic seldom: 3 %, because a reader that sees
    Arabic-Indic digits often reads a ring-shaped Persian zero ۰ as the Arabic five ٥ (۱۰ read as ۱٥ at 0.99)."""
    f = rng.random()
    return "fa" if f < 0.62 else ("en" if f < 0.97 else "ar")


def leader(rng):
    """A fill-in line drawn after a label. Not text: the renderer draws dots or a rule there, the label holds nothing."""
    return rng.choice(["dots", "dots", "rule", "dashes"])

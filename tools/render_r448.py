"""Rebuild the R448 accuracy figure from the public data in English or Turkish."""

from pathlib import Path
from html import escape
import json, sys
from xml.etree import ElementTree

BASE = Path(__file__).resolve().parents[1] / "benchmarks"
NAMES = [
    ("v443", "Valeya v443"),
    ("selective", "R448 · Selective"),
    ("full", "R448 · Full"),
    ("jev", "Jev 1.14"),
    ("ultra", "d1.3 Ultra"),
]


def render(d, tr=False):
    txt = lambda a, b: b if tr else a
    fmt = lambda n: f"{n:,}".replace(",", "." if tr else ",")
    pct = lambda x: (
        ("%" + f"{100 * x:.2f}".replace(".", ",")) if tr else f"{100 * x:.2f}%"
    )
    keys = (
        NAMES
        if not tr
        else [
            NAMES[0],
            ("selective", "R448 · Seçici"),
            ("full", "R448 · Tam"),
            *NAMES[3:],
        ]
    )
    ink = "#102F43"
    dark = "#344F61"
    light = "#DFE9EE"
    pale = "#EFF8F6"
    teal = "#00766A"
    blue = "#4066A4"
    orange = "#D4743B"
    red = "#973C5F"
    title = txt(
        "What changed with a second reader?", "İkinci model hangi kararları düzeltti?"
    )
    desc = txt(
        "R448 adds 251 exact answers over v443, with 749 false refusals left. Both hosted models lead overall.",
        "R448 tam doğru sayısını 251 artırdı. Cevabı olan 749 soruda hâlâ seçimden kaçınıyor. Genel sıralamada iki rakip de önde.",
    )
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1200" viewBox="0 0 1200 1200" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title><desc id="d">{desc}</desc>',
        '<rect width="1200" height="1200" fill="#fff"/><g font-family="Helvetica Neue,Arial,sans-serif" transform="translate(0,15)" style="font-variant-numeric:tabular-nums">',
    ]

    def t(x, y, a, size=20, c=dark, w=400, anchor="start"):
        s.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{c}" text-anchor="{anchor}">{escape(str(a))}</text>'
        )

    def bar(x, y, b, h, c, r=0):
        s.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{b:.2f}" height="{h:.2f}" fill="{c}" rx="{r}"/>'
        )

    def r(x, y, a, size=20, c=dark, w=500):
        t(x, y, a, size, c, w, "end")

    t(44, 41, "VALEYA    /    R448", 16, teal, 700)
    r(
        1156,
        41,
        txt("TEXT   ·   INTERNAL STUDY", "METİN   ·   DENEY SONUÇLARI"),
        16,
        dark,
        600,
    )
    t(44, 95, title, 42, ink, 700)
    t(
        44,
        131,
        txt(
            "Same 4,412 decisions. Every selection and the action must match the reference.",
            "Aynı 4.412 kararda hem eylem hem de seçilenlerin tamamı doğru olmalı.",
        ),
        22,
    )
    t(44, 186, txt("Model", "Model"), 17)
    t(272, 186, txt("Exact decisions", "Tam doğru"), 17)
    r(816, 186, txt("Count", "Sayı"), 17)
    r(958, 186, txt("Accuracy", "Doğruluk"), 17)
    r(1156, 186, txt("Both of two¹", "İkisi de doğru¹"), 17)
    bar(44, 201, 1112, 1.5, light)
    for i, (key, name) in enumerate(keys):
        y = 237 + i * 52
        z = d["models"][key]
        color = teal if key == "full" else (blue if i > 2 else "#79909E")
        if key == "full":
            bar(33, y - 32, 1134, 48, pale, 4)
        t(44, y, name, 21, ink, 700 if key == "full" else 500)
        bar(272, y - 18, 419, 18, light, 3)
        bar(272, y - 18, 419 * z["accuracy"], 18, color, 3)
        r(816, y, fmt(z["exact"]), 22, ink)
        r(958, y, pct(z["accuracy"]), 22, color if key == "full" else ink, 700)
        r(1156, y, fmt(z["requests"]["multiple_exact"]) + " / 922", 20)
    t(
        44,
        488,
        txt(
            "¹ Requests with two questions. Full used 3,544 additional reads. Selective used 1,010.",
            "¹ İki sorulu istekler. Tam profil 3.544, seçici profil 1.010 ek okuma yaptı.",
        ),
        17,
    )
    bar(44, 518, 1112, 1.5, light)
    t(
        44,
        564,
        txt(
            "Where the 2,628 answerable cases went", "Cevabı olan 2.628 soruda ne oldu?"
        ),
        30,
        ink,
        700,
    )
    t(
        44,
        599,
        txt(
            "A false refusal means the model asked for information or picked “none” despite a valid answer.",
            "Gereksiz ret, geçerli seçenek varken “hiçbiri” demek veya ek bilgi istemek.",
        ),
        19,
    )
    headers = [
        (789, teal, txt("Exact", "Doğru")),
        (912, orange, txt("Refusal", "Ret")),
        (1036, blue, txt("Bad count", "Yanlış sayı")),
        (1156, red, txt("Other²", "Diğer²")),
    ]
    for x, c, v in headers:
        r(x, 644, v, 17, ink, 600)
        bar(x - 88, 655, 88, 4, c)
    for i, (key, name) in enumerate(keys):
        y = 696 + i * 47
        if key == "full":
            bar(33, y - 30, 1134, 44, pale, 4)
        t(44, y, name, 20, ink, 700 if key == "full" else 500)
        z = d["models"][key]["when_present"]
        nums = [z["exact"], z["n"] - z["picks"], z["wrong_size"], z["same_size_wrong"]]
        assert sum(nums) == z["n"] == 2628
        left = 272
        for n, (x, c, label) in zip(nums, headers):
            w = n * 419.0 / z["n"]
            bar(left, y - 17, w, 17, c)
            r(x, y, fmt(n), 20, ink, 650 if key == "full" else 500)
            left += w
    t(
        44,
        926,
        txt(
            "² Correct number of options but the set or action is wrong.",
            "² Seçenek sayısı doğru ama küme veya eylem yanlış.",
        ),
        17,
    )
    bar(44, 950, 1112, 1.5, light)
    t(
        44,
        1007,
        txt(
            "R448 Full versus d1.3 Ultra",
            "R448 Tam’ın d1.3 Ultra’ya göre doğru cevap farkı",
        ),
        26,
        ink,
        700,
    )
    m = d["models"]["full"]
    u = d["models"]["ultra"]
    parts = [
        (44, "needs_clarification", txt("Missing information", "Eksik bilgi")),
        (335, "none_of_the_above", txt("None fit", "Hiçbiri")),
        (596, None, txt("Answerable", "Cevabı var")),
        (911, "total", txt("Net exact answers", "Toplam")),
    ]
    for left, k, lbl in parts:
        get = lambda z: (
            z["exact"]
            if k == "total"
            else (z["actions"][k]["correct"] if k else z["supported"]["correct"])
        )
        g = get(m) - get(u)
        t(
            left,
            1062,
            ("+" if g > 0 else "−") + fmt(abs(g)),
            32,
            teal if g > 0 else red,
            700,
        )
        t(left, 1095, lbl, 18)
    t(
        44,
        1150,
        txt(
            "Research only. Contrast accuracy fell from 88 to 84 of 120. No new hosted calls.",
            "Araştırma sonucu. Yakın senaryoları ayırt etme testinde 88/120’den 84/120’ye düştük. Karşılaştırma için yeni API çağrısı yapılmadı.",
        ),
        17,
        dark,
        500,
    )
    s.append("</g></svg>")
    text = "\n".join(s) + "\n"
    ElementTree.fromstring(text)
    return text


if __name__ == "__main__":
    data = json.loads((BASE / "r448-comparison.json").read_bytes())
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(render(data, True), encoding="utf8")
    else:
        (BASE / "r448.svg").write_text(render(data), encoding="utf8")

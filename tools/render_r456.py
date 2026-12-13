"""Render the public matched study and an equivalent Turkish summary using the same counts."""

from pathlib import Path
from html import escape
import json
import sys
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent


def render(d, tr=False):
    use = lambda a, b: b if tr else a
    multiple = d["panels"]["multiple"]
    scope = d["audit"]["covered"]
    pct = lambda p: (
        ("%" + f"{p * 100:.1f}".replace(".", ",")) if tr else (f"{p * 100:.1f}%")
    )
    num = lambda k: f"{k:,}".replace(",", "." if tr else ",")
    navy = "#112F43"
    fg = "#2B485F"
    soft = "#DDE7EC"
    teal = "#007969"
    pale = "#F6F9FA"
    gap = "#466395"
    burn = "#A94D29"
    rose = "#973957"
    title = use(
        "Where multi-select answers go wrong", "Çoklu seçimde nerede hata yapıyoruz?"
    )
    alt = use(
        "On the same 4,412 questions R456 gains 71 exact decisions over v443, but loses six on a separate contrast panel.",
        "Aynı 4.412 soruda R456, v443’e göre 71 ek doğru kazandı. Ayrı karşıtlık testinde altı doğru kaybetti.",
    )
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="1120" viewBox="0 0 1120 1120" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{alt}</desc>',
        '<rect width="1120" height="1120" fill="#FFFFFF"/><g font-family="Helvetica Neue,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def t(x, y, txt, px=19, color=fg, w=400, anchor="start"):
        s.append(
            f'<text x="{x}" y="{y}" font-size="{px}" fill="{color}" font-weight="{w}" text-anchor="{anchor}">{escape(str(txt))}</text>'
        )

    def r(x, y, w, h, c, rad=0):
        s.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{rad}"/>'
        )

    t(40, 39, "VALEYA   /   v443    +    R456", 15, teal, 700)
    t(1080, 39, use("RESEARCH   ·   TEXT", "ARAŞTIRMA   ·   METİN"), 15, fg, 600, "end")
    t(40, 88, title, 37, navy, 700)
    t(
        40,
        124,
        use(
            "v443 had to pick one or more options in 2,507 decisions with full scores. Only exact sets count.",
            "Tüm puanları kayıtlı 2.507 kararda v443 en az bir seçenek seçmeliydi. Tam eşleşme gerekiyor.",
        ),
        20,
    )
    pieces = [
        ("positive_correct", teal, "Exact answer", "Tam doğru"),
        ("unnecessary_abstention", gap, "Abstained¹", "Gereksiz çekimser¹"),
        ("wrong_count", burn, "Wrong count²", "Sayı hatası²"),
        ("wrong_members", rose, "Wrong members³", "Şık hatası³"),
    ]
    assert sum(scope[k] for k, *_ in pieces) == scope["positives"]
    x = 40
    for j, (k, c, en, local) in enumerate(pieces):
        share = scope[k] / scope["positives"]
        end = round(x + 1040 * share) if j < 3 else 1080
        r(x, 153, end - x - 2, 57, c, 3)
        t((x + end) / 2, 190, num(scope[k]), 24, "#FFFFFF", 700, "middle")
        col = 40 + 263 * j
        r(col, 237, 12, 12, c, 2)
        t(col + 21, 250, use(en, local), 17, navy, 550)
        t(col + 21, 277, pct(share), 19, c, 700)
        x = end
    for j, (en, local) in enumerate(
        [
            (
                "1    The right set led among positive answers, but v443 chose none or asked for information.",
                "1    Doğru küme, seçenek içeren cevaplarda öndeydi ama v443 “hiçbiri” dedi veya ek bilgi istedi.",
            ),
            (
                "2    The right set led only when the evaluation restricted the choices to the true answer size.",
                "2    Model ancak kaç seçenek seçmesi gerektiği verildiğinde doğru kümeyi ilk sıraya koydu.",
            ),
            (
                "3    Even with the correct count, v443 ranked at least one other set higher.",
                "3    Seçenek sayısını doğru bilse bile model başka bir kümeyi daha üstte sıraladı.",
            ),
        ]
    ):
        t(40, 314 + 27 * j, use(en, local), 18)
    r(40, 389, 1040, 1, soft)
    t(40, 428, use("The same 4,412 decisions", "Aynı 4.412 karar"), 26, navy, 700)
    t(1080, 428, use("Correct / total", "Doğru / toplam"), 17, fg, 500, "end")
    for i, (k, label, c) in enumerate(
        [
            ("ultra", "d1.3 Ultra", fg),
            ("jev", "Jev 1.14", fg),
            ("r456", "Valeya R456", teal),
            ("v443", "Valeya v443", gap),
        ]
    ):
        y = 468 + i * 45
        v = d["models"][k]
        assert v["questions"] == multiple["n"]
        value = v["exact"] / multiple["n"]
        t(40, y, label, 19, navy, 600)
        r(220, y - 18, 568, 20, soft, 3)
        r(220, y - 18, round(value * 568), 20, c, 3)
        t(883, y, pct(value), 20, c, 700, "end")
        t(1080, y, f"{num(v['exact'])} / {num(multiple['n'])}", 18, fg, 500, "end")
    r(40, 641, 1040, 1, soft)
    t(
        40,
        681,
        use("What the small projection changed", "Küçük katman neyi değiştirdi?"),
        25,
        navy,
        700,
    )
    for i, (k, en, local) in enumerate(
        [
            ("multiple", "Shared decisions", "Ortak test"),
            ("turkish", "Turkish", "Türkçe"),
            ("contrast", "Contrast", "Karşıtlık testi"),
        ]
    ):
        v = d["panels"][k]
        x = 40 + i * 352
        r(x, 703, 336, 95, pale, 5)
        t(x + 16, 733, use(en, local), 18, fg, 500)
        t(x + 16, 775, f"{num(v['v443'])}  →  {num(v['r456'])}", 24, navy, 700)
        delta = v["r456"] - v["v443"]
        t(x + 316, 775, f"{delta:+d}", 24, teal if delta >= 0 else rose, 700, "end")
    r(40, 822, 1040, 1, soft)
    t(
        40,
        862,
        use("When only one option applies", "Doğru olan tek bir seçenek varsa"),
        24,
        navy,
        700,
    )
    t(
        1080,
        862,
        use("497 multi-select cases", "497 çoklu seçim sorusu"),
        17,
        fg,
        500,
        "end",
    )
    for j, (k, label, c) in enumerate(
        [
            ("v443", "Valeya v443", gap),
            ("r456", "Valeya R456", teal),
            ("jev", "Jev 1.14", fg),
            ("ultra", "d1.3 Ultra", fg),
        ]
    ):
        x = 40 + 264 * j
        v = d["models"][k]["sizes"]["1"]
        assert v["n"] == 497
        t(x, 909, label, 18, navy, 550)
        t(x + 233, 909, pct(v["correct"] / v["n"]), 19, c, 700, "end")
        r(x, 924, 233, 14, soft, 2)
        r(x, 924, round(233 * v["correct"] / v["n"]), 14, c, 2)
        t(x, 969, f"{v['correct']} / {v['n']}", 17, fg, 500)
    r(40, 997, 1040, 1, soft)
    t(
        40,
        1042,
        use(
            "The known-size check is for diagnosis only. Neither model sees the reference count at inference.",
            "Doğru seçenek sayısı yalnızca hata incelemesinde kullanıldı. Model yanıt verirken bu sayıyı görmüyor.",
        ),
        17,
    )
    t(
        40,
        1075,
        use(
            "R456 is an experiment. Panels overlap and totals should be read separately. No new hosted calls.",
            "R456 deneysel. Testler kısmen örtüşüyor. Her satır kendi içinde karşılaştırıldı. Yeni ücretli çağrı yapılmadı.",
        ),
        17,
    )
    s.append("</g></svg>")
    doc = "\n".join(s) + "\n"
    ET.fromstring(doc)
    return doc


if __name__ == "__main__":
    root = HERE.parent / "benchmarks"
    d = json.loads((root / "r456-comparison.json").read_bytes())
    lang = sys.argv[1:] == ["--tr"]
    target = Path("valeya-r456-tr.svg") if lang else root / "r456.svg"
    target.write_text(render(d, lang), encoding="utf-8")

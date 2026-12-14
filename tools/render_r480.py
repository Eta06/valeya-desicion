"""Render paired language slices from versioned aggregate counts, with a Turkish option."""

import json, sys
from pathlib import Path
from html import escape
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
NAMES = {
    "en": ("English", "İngilizce"),
    "es": ("Spanish", "İspanyolca"),
    "fr": ("French", "Fransızca"),
    "ja": ("Japanese", "Japonca"),
    "id": ("Indonesian", "Endonezce"),
    "de": ("German", "Almanca"),
    "ar": ("Arabic", "Arapça"),
    "hi": ("Hindi", "Hintçe"),
    "ko": ("Korean", "Korece"),
    "pt": ("Portuguese", "Portekizce"),
    "nl": ("Dutch", "Felemenkçe"),
    "zh": ("Chinese", "Çince"),
}


def render(d, tr=False):
    def t(en, turkish):
        return turkish if tr else en

    def display(n):
        return str(n).replace(".", ",") if tr else str(n)

    def signed(v):
        if abs(v) < 0.05:
            return display("0.0")
        return display(f"{v:+.1f}".replace("-", "−"))

    rows = sorted(
        ((k, r) for k, r in d["locales"].items() if r["n"] >= 50),
        key=lambda x: -x[1]["n"],
    )
    ink = "#173454"
    green = "#006d60"
    rust = "#b0402f"
    sub = "#4a6075"
    title = t(
        "Where does the accuracy gap come from?", "Doğruluk farkı nereden geliyor?"
    )
    text = t(
        "Correct answers by locale. Points show the difference in accuracy between R448 and each rival.",
        "Dile göre doğru cevaplar. Noktalar R448 ile rakip arasındaki doğruluk farkını gösteriyor.",
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="944" viewBox="0 0 1200 944" role="img" aria-labelledby="title description">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="description">{escape(text)}</desc>',
        '<rect width="1200" height="944" fill="#ffffff"/>',
        '<g font-family="Helvetica Neue,Arial,sans-serif" font-variant-numeric="tabular-nums">',
    ]

    def label(x, y, s, size=17, color=ink, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(a, b, y, shade, width=1):
        out.append(
            f'<path d="M{a:.2f} {y}H{b:.2f}" stroke="{shade}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    label(
        36,
        38,
        t(
            "VALEYA    /    R480    •    4,412 DECISIONS    /    3,490 REQUESTS",
            "VALEYA    /    R480    •    4.412 KARAR    /    3.490 İSTEK",
        ),
        15,
        green,
        700,
    )
    label(
        1164,
        38,
        t("Exact match  ·  Multiple selection", "Tam eşleşme  ·  Çoklu seçim"),
        15,
        sub,
        500,
        "end",
    )
    label(35, 89, title, 37, ink, 700)
    label(
        36,
        125,
        t(
            "English, Spanish and French account for 216 of the 226 decisions separating R448 from Jev.",
            "Jev ile R448 arasındaki 226 kararlık farkın 216’sı İngilizce, İspanyolca ve Fransızca örneklerden geliyor.",
        ),
        20,
        sub,
    )
    label(36, 169, t("CORRECT ANSWERS", "DOĞRU CEVAPLAR"), 14, sub, 700)
    label(540, 169, t("R448  −  JEV 1.14", "R448  −  JEV 1.14"), 15, sub, 700)
    label(866, 169, "R448  −  d1.3 ULTRA", 15, sub, 700)
    label(36, 204, t("Locale", "Dil"), 16, sub, 600)
    for x, tag in zip(
        (200, 274, 348, 417, 492),
        (t("Total", "Toplam"), "v443", "R448", "Jev", "Ultra"),
    ):
        label(
            x, 204, tag, 16, green if x == 348 else sub, 700 if x == 348 else 500, "end"
        )
    line(36, 1164, 218, ink, 1.6)
    for i, (k, r) in enumerate(rows):
        top = 219 + i * 48
        if i < 3 or i % 2 == 0:
            shade = "#fcf3ee" if i < 3 else "#f4f7f9"
            out.append(
                f'<rect x="25" y="{top}" width="1150" height="48" fill="{shade}"/>'
            )
        label(36, top + 31, NAMES[k][int(tr)], 17, ink, 600)
        label(200, top + 31, r["n"], 17, sub, 400, "end")
        for x, model in zip((274, 348, 417, 492), ("v443", "full", "jev", "ultra")):
            label(
                x,
                top + 31,
                r["exact"][model],
                18,
                green if model == "full" else ink,
                700 if model == "full" else 400,
                "end",
            )
    for offset, key in ((540, "jev"), (866, "ultra")):

        def pos(v):
            return offset + 102 + v * 3.68

        for unit in (-20, 0, 20):
            x = pos(unit)
            stroke = "#a4b2bd" if unit == 0 else "#e0e6ea"
            out.append(
                f'<path d="M{x:.2f} 218V795" stroke="{stroke}" stroke-width="{1.6 if unit == 0 else 1}"/>'
            )
            label(
                x,
                204,
                str(unit).replace("-", "−") if unit <= 0 else "+20",
                15,
                sub,
                500,
                "middle",
            )
        label(offset + 296, 204, t("pp", "puan"), 15, sub, 500, "end")
        for i, (_, r) in enumerate(rows):
            y = 243 + i * 48
            entry = r["comparisons"][key]
            v = entry["difference_pp"]
            lo, hi = entry["interval_pp"]
            shade = green if v > 0 else (rust if v < 0 else sub)
            line(pos(lo), pos(hi), y, shade, 2.2)
            out.append(
                f'<circle cx="{pos(v):.2f}" cy="{y}" r="5.2" fill="{shade}" stroke="#fff" stroke-width="1.2"/>'
            )
            label(offset + 296, y + 6, signed(v), 17, shade, 600, "end")
    line(36, 1164, 795, ink, 1.4)
    label(
        36,
        833,
        t(
            "Dots show percentage-point gaps. Lines show 95% intervals from resampling whole requests.",
            "Noktalar yüzde puan farkını, çizgiler ise istekleri birlikte örnekleyerek hesaplanan %95 güven aralığını gösterir.",
        ),
        17,
        ink,
        500,
    )
    label(
        36,
        865,
        t(
            "Positive values favor R448. Each row has at least 50 decisions. Topics and question types vary by locale.",
            "Pozitif değerler R448 lehine. En az 50 karar içeren diller gösteriliyor. Konular ve soru türleri dile göre değişiyor.",
        ),
        16,
        sub,
    )
    label(
        36,
        903,
        t(
            "R448 uses the full Inkling reader. v443 is the released comparison model. Both run locally.",
            "R448 deneyinde Inkling her uygun soruda çalışıyor. Yayımlanmış v443 ile bu deneme yerel olarak çalışıyor.",
        ),
        16,
        sub,
    )
    out.append("</g></svg>")
    xml = "\n".join(out) + "\n"
    ElementTree.fromstring(xml)
    return xml


if __name__ == "__main__":
    f = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "r480.svg"
    f.write_text(
        render(json.loads((ROOT / "r480-locales.json").read_bytes()), len(sys.argv) > 1)
    )

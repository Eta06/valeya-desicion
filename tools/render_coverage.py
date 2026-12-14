"""Render non-overlapping exact scores and the paired evidence gap from published aggregates only."""

from pathlib import Path
from html import escape
from xml.etree import ElementTree
import json, sys

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def render(d, tr=False):
    def t(en, other):
        return other if tr else en

    def f(n, digits=0):
        s = f"{n:,.{digits}f}"
        return s.translate(str.maketrans(",.", ".,")) if tr else s

    def pct(v):
        s = f(100 * v, 2)
        return "%" + s if tr else s + "%"

    counts = d["totals"]
    common = counts["all"]
    cluster = counts["two_select_digits"]
    misses = d["blocks"]["two_select_digits"]["actions"]["v483"]
    rest = counts["remainder"]
    union = counts["union"]
    n = cluster["n"]
    ink = "#122f3c"
    green = "#006f62"
    muted = "#47626d"
    gray = "#dce5e7"
    ochre = "#99570f"
    coral = "#ac3d2d"
    blue = "#40608b"
    title = t("Where does Valeya lose ground?", "Valeya en çok nerede zorlanıyor?")
    desc = t(
        f"On {f(n)} decisions with both conditions, v483 chose “none” {misses['none']} times. Every question had an answer.",
        f"İki koşulun birleştiği {n} sorunun tamamında doğru seçenek vardı. v483, {misses['none']} kez “hiçbiri” dedi.",
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1200" viewBox="0 0 1200 1200" role="img" aria-labelledby="title desc"><title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc><rect width="1200" height="1200" fill="#fff"/><g font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-variant-numeric="tabular-nums">'
    ]

    def label(x, y, msg, sz=18, c=ink, w=400, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{sz}" font-weight="{w}" text-anchor="{align}">{escape(str(msg))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}"/>'
        )

    def line(y, w=1120, x=40, c=gray):
        rect(x, y, w, 1, c)

    label(40, 52, title, 34, ink, 700)
    label(1160, 48, "VALEYA    /    v483", 16, muted, 600, "end")
    label(40, 96, desc, 21, ink)
    line(124, c=ink)
    label(
        40,
        163,
        t("Exact accuracy by group", "Gruplara göre tam doğruluk"),
        23,
        ink,
        700,
    )
    label(
        1160,
        163,
        t(
            "Each of the 4,412 decisions appears once.",
            "4.412 kararın her biri yalnız bir kez sayıldı.",
        ),
        17,
        muted,
        500,
        "end",
    )
    cols = [
        ("v483", "Valeya v483", green),
        ("jev", "Jev 1.14", blue),
        ("ultra", "d1.3 Ultra", ochre),
    ]
    for j, (_, name, color) in enumerate(cols):
        label(467 + j * 240, 211, name, 19, color, 700)
    label(
        40,
        211,
        t("Record and required answers", "Metin ve beklenen cevaplar"),
        18,
        muted,
        600,
    )

    def row(tags, name, y, highlight=False):
        cells = [counts[key] for key in tags]
        total = sum(c["n"] for c in cells)
        if highlight:
            rect(26, y - 29, 1148, 81, "#fbf1eb")
        label(40, y, name, 20, ink, 600)
        label(40, y + 31, f(total) + t(" decisions", " karar"), 17, muted)
        for j, (k, _, color) in enumerate(cols):
            exact = sum(c[k] for c in cells)
            x = 467 + 240 * j
            rect(x, y + 17, 193, 9, gray)
            rect(x, y + 17, 193 * exact / total, 9, color)
            label(x, y, pct(exact / total), 22, color, 700)
            label(x + 193, y, f(exact) + t(" right", " doğru"), 15, muted, 400, "end")

    row(
        ["two_select_digits"],
        t("Two selections and numbers", "İki seçim sorusu ve sayılar"),
        265,
        True,
    )
    row(
        ["two_select_other"], t("Two selections only", "Yalnızca iki seçim sorusu"), 358
    )
    row(
        ["alone_digits", "other_pair_digits"],
        t("Numbers only", "Yalnızca sayılar"),
        451,
    )
    row(["remainder"], t("Remaining decisions", "Kalan kararlar"), 544)
    line(603, c=ink)
    label(40, 644, t("Overall", "Genel sonuç"), 21, ink, 700)
    for j, (k, _, color) in enumerate(cols):
        x = 467 + 240 * j
        label(x, 644, pct(common[k] / common["n"]), 23, color, 700)
        label(x + 193, 644, f(common[k]) + t(" right", " doğru"), 15, muted, 400, "end")
    label(
        40,
        695,
        t(
            "“Numbers” means at least two distinct digit sequences in the record, including dates, IDs and measurements.",
            "“Sayılar” metinde en az iki farklı sayı geçtiğini gösterir. Tarihler, kodlar ve ölçümler de sayıldı.",
        ),
        17,
        muted,
    )
    label(
        40,
        724,
        t(
            "“Two selections” means both questions require a set of choices within the allowed limit.",
            "“İki seçim sorusu” aynı metindeki iki soruda da sınırı aşmadan en az bir seçenek işaretlenmesi demek.",
        ),
        17,
        muted,
    )
    line(758)
    label(40, 804, t("How the gap adds up", "Fark nasıl oluşuyor?"), 24, ink, 700)
    label(
        1160,
        803,
        t(
            "Valeya correct minus competitor correct",
            "Valeya’nın doğru sayısı eksi rakibin doğru sayısı",
        ),
        17,
        muted,
        400,
        "end",
    )
    for j, titlepart in enumerate(
        [
            t("First three groups", "İlk üç grup"),
            t("Remaining", "Kalanlar"),
            t("Net difference", "Net fark"),
        ]
    ):
        x = 565 + 237 * j
        label(x, 852, titlepart, 18, muted, 600, "middle")
    for j, (k, name, color) in enumerate(cols[1:]):
        y = 905 + 61 * j
        label(40, y, t("Compared with ", "") + name + t("", " ile fark"), 21, ink, 600)
        for i, a in enumerate([union, rest, common]):
            delta = a["v483"] - a[k]
            x = 565 + 237 * i
            label(
                x,
                y,
                f"{delta:+d}".replace("-", "−"),
                27,
                green if delta > 0 else coral,
                700,
                "middle",
            )
            if i != 2:
                label(x + 118, y, "+" if i == 0 else "=", 21, muted, 400, "middle")
    line(1003, c=ink)
    label(
        40,
        1046,
        t("Why the first row matters", "İlk satır neden önemli?"),
        23,
        ink,
        700,
    )
    label(
        40,
        1085,
        t(
            "Among 129 training pairs, both answers contained choices in 20. None had exactly one correct option in each.",
            "Eğitimdeki 129 çiftin 20’sinde iki cevap da seçenek içeriyor. İkisinde de tek doğru seçenek bulunan çift yok.",
        ),
        18,
        ink,
        500,
    )
    label(
        40,
        1123,
        t(
            "Groups were defined after evaluation. Related tasks can share wording and logic across files.",
            "Gruplar sonuçlar görüldükten sonra belirlendi. Farklı dosyalarda benzer soru kalıpları bulunuyor.",
        ),
        17,
        muted,
    )
    label(
        40,
        1161,
        t(
            "Source    Valeya multi-select archive   /   3,490 requests   /   286 files   /   internal evaluation",
            "Kaynak    Valeya çoklu seçim arşivi   /   3.490 istek   /   286 dosya   /   dahili değerlendirme",
        ),
        16,
        muted,
        500,
    )
    out.append("</g></svg>")
    svg = "\n".join(out) + "\n"
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "r521.svg"
    path.write_text(
        render(
            json.loads((ROOT / "r521-coverage.json").read_bytes()), len(sys.argv) > 1
        )
    )

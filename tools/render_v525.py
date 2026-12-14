"""Rebuild the public scorecard using only the matched observations."""

from html import escape
import json
from pathlib import Path
from xml.etree import ElementTree

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks"


def render(d, tr=False):
    def t(en, other):
        return other if tr else en

    ink = "#12273b"
    gray = "#475f75"
    teal = "#007461"
    blue = "#577692"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 780" width="1140" height="780" role="img" aria-labelledby="title desc">'
    ]
    a = parts.append
    title = t(
        "More correct sets, slower outliers",
        "Doğruluk arttı, bazı yanıtlar gecikti",
    )
    a('<title id="title">' + title + "</title>")
    a(
        '<desc id="desc">'
        + t(
            "Accuracy on 4,412 decisions and latency on 256 warmed requests.",
            "4.412 kararda doğruluk ve 256 istekte çalışma süresi.",
        )
        + "</desc>"
    )

    def box(x, y, w, h, c, r=0):
        a(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}" rx="{r}"/>')

    def text(x, y, s, size=17, color=ink, weight=400, anchor="start"):
        a(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def number(v, n=0):
        result = f"{v:,.{n}f}"
        return result.translate(str.maketrans(".,", ",.")) if tr else result

    box(0, 0, 1140, 780, "#f7fafb")
    a(
        '<g font-family="Inter, Arial, sans-serif" style="font-variant-numeric:tabular-nums">'
    )
    text(44, 43, "VALEYA   /   v525   EXPERT", 16, teal, 700)
    text(1096, 43, "14.12.2026", 16, gray, 500, "end")
    text(44, 93, title, 34, ink, 700)
    box(44, 119, 1052, 1, "#cbd7df")
    text(44, 157, t("Exact decisions", "Tam doğru kararlar"), 22, ink, 700)
    text(
        44,
        187,
        t("4,412 questions on the same text panel", "Aynı metin testinde 4.412 soru"),
        16,
        gray,
    )
    text(626, 157, t("Both answers correct", "İki cevabı da doğru"), 22, ink, 700)
    text(
        626,
        187,
        t("922 requests with two questions", "İkişer sorulu 922 istek"),
        16,
        gray,
    )
    models = d["models"]
    for i, (k, key) in enumerate(
        [
            ("ultra", "d1.3 Ultra"),
            ("jev", "Jev 1.14"),
            ("v525", "Valeya v525"),
            ("v483", "Valeya v483"),
        ]
    ):
        m = models[k]
        y = 224 + 43 * i
        c = teal if k == "v525" else blue
        bold = 700 if k == "v525" else 500
        text(44, y + 3, key, 17, teal if k == "v525" else ink, bold)
        for x, w, val, total in [
            (182, 260, m["exact"], m["questions"]),
            (626, 330, m["requests"]["multiple_exact"], 922),
        ]:
            box(x, y - 12, w, 17, "#dfebef", 4)
            box(x, y - 12, w * val / total, 17, c, 4)
            text(x + w + 15, y + 3, number(val), 17, ink, bold)
            pc = number(100 * val / total, 2)
            text(x + w + 137, y + 3, "%" + pc if tr else pc + "%", 16, c, 600, "end")
    box(44, 389, 1052, 1, "#cbd7df")
    text(44, 427, t("Local response time", "Yerel yanıt süresi"), 22, ink, 700)
    text(
        44,
        456,
        t(
            "256 requests   ·   M4 Max   ·   warm models   ·   milliseconds",
            "256 istek   ·   M4 Max   ·   yüklü modeller   ·   milisaniye",
        ),
        16,
        gray,
    )
    for x, k, c in [(836, "v483", blue), (983, "v525", teal)]:
        box(x, 415, 17, 12, c, 2)
        text(x + 26, 427, k, 16, ink, 600)
    info = d["timing"]["results"]
    for i, label in enumerate(
        [t("Median", "Medyan"), t("Mean", "Ortalama"), "P95", "P99"]
    ):
        y = 493 + i * 47
        text(44, y + 12, label, 17, ink, 500)
        for j, k in enumerate(["v483", "v525"]):
            rec = info[k]
            scale = rec["p50_p95_p99_ms"]
            v = [scale[0], rec["mean_ms"], scale[1], scale[2]][i]
            color = (blue, teal)[j]
            w = v / 2200 * 824
            box(182, y - 9 + j * 18, w, 12, color, 2)
            text(192 + w, y + 2 + j * 18, number(v, 1), 15, color, 600)
    box(44, 694, 1052, 1, "#cbd7df")
    n = info["v525"]["paired_delta"]["faster"]
    text(
        44,
        728,
        t(
            f"v525 finished first on {n} of 256 requests.",
            f"v525, 256 isteğin {n} tanesinde önce bitirdi.",
        ),
        17,
        teal,
        700,
    )
    text(
        44,
        754,
        t(
            "The median difference remains uncertain. Requests with two Inkling reads drive the long tail.",
            "Medyan farkı belirsiz. En yavaş isteklerde Inkling iki kez çalıştı.",
        ),
        16,
        gray,
    )
    a("</g></svg>")
    out = "\n".join(parts) + "\n"
    ElementTree.fromstring(out)
    return out


if __name__ == "__main__":
    d = json.loads((FOLDER / "v525-comparison.json").read_bytes())
    for tr in (False, True):
        (FOLDER / ("v525-tr.svg" if tr else "v525.svg")).write_text(render(d, tr))

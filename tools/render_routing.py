"""Render the reader speed and accuracy comparison from published aggregates only."""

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

    m = d["models"]
    p = d["panels"]
    tm = d["timing"]["results"]
    base = m["v483"]["exact"]
    gain = m["R509"]["exact"] - base
    fewer = p["multiple"]["R477-full"]["inkling"] - p["multiple"]["R509"]["inkling"]
    gap = m["R477-full"]["exact"] - m["R509"]["exact"]
    ink = "#102e39"
    green = "#006e66"
    muted = "#48636e"
    gray = "#e2e9ea"
    ochre = "#986110"

    title = t(
        "When is another read worth the wait?", "İkinci okuma ne zaman işe yarıyor?"
    )
    desc = t(
        f"R509 fixed {gain} more decisions than it lost. It fell short on contrast.",
        f"R509, v483’e göre {gain} ek doğru karar verdi. Karşıt örnek testinde eşiği kaçırdı.",
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1176" viewBox="0 0 1200 1176" role="img" aria-labelledby="title desc"><title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc><rect width="1200" height="1176" fill="#fff"/><g font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-variant-numeric="tabular-nums">'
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

    label(40, 49, title, 34, ink, 700)
    label(1160, 46, "VALEYA    /    R498–R511", 16, muted, 600, "end")
    label(40, 87, desc, 22, ink)
    line(115, c=ink)
    label(
        40,
        154,
        t(
            "Exact answers on the same 4,412 questions",
            "Aynı 4.412 soruda tam doğru cevaplar",
        ),
        24,
        ink,
        700,
    )
    label(1160, 154, t("Both questions", "İki cevap da doğru"), 18, muted, 600, "end")
    systems = [
        ("v483", "Valeya v483", ink),
        ("R498", "R498", green),
        ("R509", "R509", green),
        ("R477-full", "R477 full", ochre),
        ("jev", "Jev 1.14", muted),
        ("ultra", "d1.3 Ultra", muted),
    ]
    for i, (k, name, c) in enumerate(systems):
        y = 202 + i * 42
        count = m[k]["exact"]
        label(40, y, name, 20, c, 650)
        rect(220, y - 16, 498, 16, gray)
        rect(220, y - 16, 498 * count / 4412, 16, c)
        label(801, y, f(count), 19, c, 600, "end")
        label(915, y, pct(count / 4412), 20, c, 700, "end")
        label(
            1160,
            y,
            f(m[k]["requests"]["multiple_exact"]) + " / 922",
            19,
            ink,
            500,
            "end",
        )
    label(
        40,
        453,
        t(
            "R505 matched v483 on every decision. R511 and R509 tied on the main panel.",
            "R505 tüm kararlarda v483 ile aynı cevabı verdi. R511 ile R509 ana testte aynı sayıda doğru yaptı.",
        ),
        18,
        muted,
    )
    line(484, c=ink)
    label(
        40,
        526,
        t("Local latency on 256 requests", "256 istekte yerel yanıt süreleri"),
        24,
        ink,
        700,
    )
    label(
        1160,
        524,
        t("Apple M4 Max   /   AC power   /   ms", "Apple M4 Max   /   Prizde   /   ms"),
        17,
        muted,
        500,
        "end",
    )
    label(220, 570, t("Median", "Medyan"), 17, muted, 600)
    label(692, 570, t("95th percentile", "95. yüzdelik"), 17, muted, 600)
    systems = [systems[0], ("R505", "R505", green), *systems[1:4]]
    for j in range(2):
        maxval = max(tm[k]["p50_p95_p99_ms"][j] for k, _, _ in systems)
        x = 220 + j * 472
        for i, (k, name, c) in enumerate(systems):
            y = 611 + i * 43
            v = tm[k]["p50_p95_p99_ms"][j]
            if j == 0:
                label(40, y, name, 20, c, 650)
            rect(x, y - 16, 330, 16, gray)
            rect(x, y - 16, 330 * v / maxval, 16, c)
            label(x + 451, y, f(v, 1), 20, c, 700, "end")
    label(
        40,
        824,
        t(
            "Each column has its own scale. Shorter times are better. Online API requests include network time and are omitted.",
            "Her sütunun ölçeği ayrı. Kısa süre daha iyi. Ağ süresi içeren API istekleri grafiğe dahil edilmedi.",
        ),
        17,
        muted,
    )
    line(854, c=ink)
    label(
        40,
        896,
        t(
            "What kept the research models from release?",
            "Deneysel modeller neden yayımlanmadı?",
        ),
        24,
        ink,
        700,
    )
    a = m["R498"]["exact"] - base
    label(40, 940, "R498", 19, green, 700)
    label(
        204,
        940,
        t(
            f"Gained {a} decisions. The minimum was 89. Contrast reached {p['contrast']['R498']['exact']}/120.",
            f"{a} ek doğru karar verdi. Alt sınır 89’du. Karşıt örneklerde {p['contrast']['R498']['exact']}/120 aldı.",
        ),
        19,
        ink,
    )
    label(40, 983, "R509", 19, green, 700)
    label(
        204,
        983,
        t(
            f"Saved {f(fewer)} Inkling reads vs R477 full and trailed by {gap} correct decisions.",
            f"R477 full’e göre {f(fewer)} daha az Inkling okuması yaptı ve {gap} doğru geride kaldı.",
        ),
        19,
        ink,
    )
    label(40, 1026, "R511", 19, green, 700)
    label(
        204,
        1026,
        t(
            f"Scored {p['contrast']['R511']['exact']}/120 on contrast. R509 and R477 full scored {p['contrast']['R509']['exact']}. The minimum was 86.",
            f"Karşıt örneklerde {p['contrast']['R511']['exact']}/120 aldı. R509 ve R477 full {p['contrast']['R509']['exact']} doğru yaptı. Alt sınır 86’ydı.",
        ),
        19,
        ink,
    )
    line(1070, c=ink)
    label(
        40,
        1114,
        t(
            "All paths used the same requests. Each local run used 12 warmups and shuffled execution order.",
            "Aynı test soruları kullanıldı. Yerel modeller 12 ısınma isteğinden sonra değişen sırayla çalıştı.",
        ),
        18,
        ink,
        600,
    )
    label(
        40,
        1151,
        t(
            "Internal tests with archived hosted predictions. Exact scoring requires the whole set and the correct action.",
            "Dahili testler ve kayıtlı rakip yanıtları. Puan almak için seçilen küme ve karar türü birlikte doğru olmalı.",
        ),
        17,
        muted,
    )
    out.append("</g></svg>")
    svg = "\n".join(out) + "\n"
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "r509.svg"
    path.write_text(
        render(json.loads((ROOT / "r509-routing.json").read_bytes()), len(sys.argv) > 1)
    )

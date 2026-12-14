"""Render the v467 paired scorecard from published aggregates only."""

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
    b = m["v443"]
    v = m["v467"]
    n = v["questions"]
    gain = v["exact"] - b["exact"]
    change = d["paired"]["v443"]["decisions"]
    ink = "#102e39"
    green = "#006e66"
    muted = "#48636e"
    bar = "#698897"
    gray = "#e2e9ea"
    red = "#ab4936"
    ochre = "#ac6716"
    title = t(
        "Valeya v467   /   More complete answers",
        "Valeya v467   /   Daha fazla tam doğru yanıt",
    )
    desc = t(
        f"{gain} additional exact decisions on the same {f(n)} questions. The new reader still avoids some supported answers.",
        f"Aynı {f(n)} kararda {gain} ek doğru. Model bazı yanıtlanabilir sorularda hâlâ seçimden kaçınıyor.",
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="944" viewBox="0 0 1200 944" role="img" aria-labelledby="title desc"><title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc><rect width="1200" height="944" fill="#fff"/><g font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-variant-numeric="tabular-nums">'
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

    label(40, 46, title, 31, ink, 700)
    label(
        1160,
        44,
        t("TEXT    /    EXPERT", "METİN    /    EXPERT"),
        16,
        green,
        700,
        "end",
    )
    line(65, c=ink)
    label(40, 105, t("Exact decision", "Tam doğru karar"), 22, ink, 600)
    label(
        1160,
        105,
        t("Both questions correct", "İki yanıt da doğru"),
        20,
        ink,
        600,
        "end",
    )
    rows = [
        ("ultra", "d1.3 Ultra"),
        ("jev", "Jev 1.14"),
        ("v467", "Valeya v467"),
        ("v443", "Valeya v443"),
    ]
    for i, (key, name) in enumerate(rows):
        val = m[key]
        y = 143 + 46 * i
        c = green if key == "v467" else (bar if key != "v443" else "#96a9b0")
        color = green if key == "v467" else ink
        label(40, y + 6, name, 19, color, 700 if key == "v467" else 500)
        rect(218, y - 10, 415, 20, gray)
        rect(218, y - 10, 415 * val["accuracy"], 20, c)
        label(736, y + 6, pct(val["accuracy"]), 20, color, 600, "end")
        label(896, y + 6, f(val["exact"]) + " / " + f(n), 18, color, 500, "end")
        pair = val["requests"]
        label(
            1160,
            y + 6,
            f(pair["multiple_exact"]) + " / " + f(pair["multiple"]),
            20,
            color,
            600,
            "end",
        )
    line(316)
    rect(40, 334, 1120, 72, "#eef6f3")
    label(60, 380, f"+{gain}", 34, green, 700)
    label(
        171, 362, t("net decisions over v443", "v443’e göre ek doğru"), 18, green, 600
    )
    label(
        171,
        386,
        t(
            f"{change['gained']} fixed, {change['lost']} lost",
            f"{change['gained']} düzeldi, {change['lost']} bozuldu",
        ),
        17,
        muted,
    )
    ci = change["interval_pp"]
    label(
        558,
        362,
        t(
            f"+{f(100 * gain / n, 2)} percentage points",
            f"+{f(100 * gain / n, 2)} yüzde puan",
        ),
        18,
        green,
        600,
    )
    label(
        558,
        386,
        t(
            f"95% paired interval   +{f(ci[0], 2)} to +{f(ci[1], 2)}",
            f"%95 eşlenik aralık   +{f(ci[0], 2)} ile +{f(ci[1], 2)}",
        ),
        17,
        muted,
    )
    label(1134, 362, t("Brier score", "Brier skoru"), 18, green, 600, "end")
    label(1134, 386, f(b["brier"], 4) + " → " + f(v["brier"], 4), 17, muted, 500, "end")
    label(
        40,
        454,
        t(
            "Why a supported answer was missed",
            "Doğru seçenek varken verilen hatalı kararlar",
        ),
        22,
        ink,
        600,
    )
    label(
        1160,
        454,
        t("v467    /    answerable questions", "v467    /    yanıtlanabilir sorular"),
        16,
        muted,
        500,
        "end",
    )
    sel = v["when_present"]
    miss = v["outcomes"]["present"]
    total = sel["n"] - sel["exact"]
    label(
        40,
        495,
        t(
            f"{f(total)} of {f(sel['n'])} answerable questions were missed.",
            f"{f(sel['n'])} yanıtlanabilir sorunun {f(total)} tanesi yanlış.",
        ),
        19,
        muted,
    )
    parts = [
        (t("Chose none", "Hiçbiri dedi"), miss["empty"], red),
        (t("Asked for details", "Ek bilgi istedi"), miss["missing"], "#ce7451"),
        (t("Wrong count", "Yanlış adet"), sel["wrong_size"], ochre),
        (
            t("Wrong set or action", "Yanlış küme veya işlem"),
            sel["same_size_wrong"],
            bar,
        ),
    ]
    x = 40
    for name, val, c in parts:
        a = 1120 * val / total
        rect(x, 520, a - 2, 32, c)
        x += a
    for i, (name, val, c) in enumerate(parts):
        pos = 40 + i * 276
        rect(pos, 579, 9, 18, c)
        label(pos + 17, 594, f(val), 21, c, 700)
        label(pos + 65, 594, name, 17, ink)
    line(629)
    label(40, 673, t("Local request latency", "Yerel yanıt süresi"), 22, ink, 600)
    label(
        1160,
        673,
        t(
            "Warm runs on AC power    /    M4 Max",
            "Isınma sonrası, şarjda    /    M4 Max",
        ),
        17,
        muted,
        500,
        "end",
    )
    z = d["timing"]["results"]
    cols = [(758, "p50"), (950, "p95"), (1160, "p99")]
    for x, key in cols:
        label(x, 709, key + "  (ms)", 16, muted, 500, "end")
    largest = max(g["p50_p95_p99_ms"][1] for g in z.values())
    for i, k in enumerate(("v467", "v443")):
        c = green if i == 0 else bar
        p = z[k]["p50_p95_p99_ms"]
        y = 749 + i * 42
        label(40, y + 5, "Valeya " + k, 19, ink, 600)
        rect(218, y - 3, 415 * p[1] / largest, 6, c)
        rect(218, y - 9, 415 * p[0] / largest, 18, c)
        for (x, _), v0 in zip(cols, p, strict=True):
            label(x, y + 6, f(v0, 1), 20, ink, 600, "end")
    line(833, c=ink)
    label(
        40,
        870,
        t(
            "Time includes all local readers and decoding on the same 256 requests. Bars show median and p95.",
            "Aynı 256 istekte tüm yerel okumalar ve karar süresi ölçüldü. Çubuklar medyan ve p95’i gösterir.",
        ),
        17,
        ink,
    )
    label(
        40,
        904,
        t(
            "Scores use the full fixed panel. Jev and Ultra results come from saved API responses. No new calls.",
            "Skorlar sabit panelin tamamına ait. Jev ve Ultra için kayıtlı API yanıtları kullanıldı. Yeni istek yapılmadı.",
        ),
        17,
        muted,
    )
    out.append("</g></svg>")
    svg = "\n".join(out) + "\n"
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "v467.svg"
    path.write_text(
        render(
            json.loads((ROOT / "v467-comparison.json").read_bytes()), len(sys.argv) > 1
        )
    )

"""Rebuild a matched latency chart in English or Turkish from the public request data."""

from html import escape
import json, sys, math
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def render(d, tr=False):
    p = d["profiles"]
    text = lambda en, t: t if tr else en

    def num(x):
        return f"{x:.2f}".replace(".", "," if tr else ".")

    rows = [
        ("v443", "Valeya v443"),
        ("r456", "R456"),
        ("selective", text("R448 selective", "R448 seçici")),
        ("full", text("R448 full", "R448 tam")),
    ]
    title = text(
        "What does the extra reader cost in time?",
        "İkinci model ne kadar zaman alıyor?",
    )
    desc = text(
        "Accuracy on 4,412 decisions and warmed latency on 256 matching requests per profile, using an M4 Max.",
        "4.412 kararda doğruluk ve M4 Max üzerinde aynı 256 istek için ısınma sonrası gecikme.",
    )
    navy = "#102e46"
    muted = "#455f70"
    green = "#00695e"
    copper = "#a33a03"
    fine = "#d9e4e8"
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="830" viewBox="0 0 1200 830" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title><desc id="d">{desc}</desc>',
        '<rect width="1200" height="830" fill="white"/><g font-family="Helvetica Neue,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, name, size=19, color=muted, weight=400, anchor="start"):
        s.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(name))}</text>'
        )

    def line(x, y, z, t, c=fine, w=1):
        s.append(
            f'<path d="M{x:.1f} {y:.1f} L{z:.1f} {t:.1f}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    def mark(x, y, c, rad=7):
        s.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{rad}" fill="{c}" stroke="#fff" stroke-width="1.6"/>'
        )

    def right(x, y, name, a=19, c=muted, w=400):
        label(x, y, name, a, c, w, "end")

    label(44, 48, "VALEYA    /    R461", 17, green, 700)
    right(
        1156,
        48,
        text("LOCAL TESTS    /    AC POWER", "YEREL TESTLER    /    PRİZDE"),
        16,
        muted,
        600,
    )
    label(44, 108, title, 42, navy, 700)
    label(44, 148, desc, 21)
    label(44, 212, text("Request latency (ms)", "İstek süresi (ms)"), 22, navy, 600)
    for x, c, key in [(600, green, text("Median", "Medyan")), (797, copper, "p95")]:
        mark(x, 206, c)
        label(x + 16, 212, key, 18, c, 600)
    right(1156, 212, text("Exact", "Doğruluk"), 18, navy, 600)
    limit = math.ceil(max(p[k]["p50_p95_p99_ms"][1] for k, _ in rows) / 500) * 500
    left = 272
    pos = lambda n: left + 721 * n / limit
    for i in range(0, limit + 1, 500):
        x = pos(i)
        line(x, 246, x, 494)
        label(x, 522, i, 16, muted, 400, "middle")
    for i, (k, a) in enumerate(rows):
        row = p[k]
        y = 268 + i * 68
        x, z = [pos(t) for t in row["p50_p95_p99_ms"][:2]]
        label(44, y + 7, a, 21, navy, 600)
        line(left, y, x, y, green, 5)
        line(x, y, z, y, "#c3d2d7", 5)
        mark(x, y, green)
        mark(z, y, copper)
        label(x, y - 14, round(row["p50_p95_p99_ms"][0]), 17, green, 600, "middle")
        label(z, y + 25, round(row["p50_p95_p99_ms"][1]), 17, copper, 600, "middle")
        right(
            1156,
            y + 7,
            num(100 * row["exact"] / d["quality_decisions"]) + "%",
            22,
            navy,
            600,
        )
    line(44, 548, 1156, 548)
    label(
        44,
        592,
        text(
            "How often did the model call Inkling?",
            "Kaç istekte Inkling devreye girdi?",
        ),
        24,
        navy,
        600,
    )
    for i, (k, a) in enumerate(rows[2:]):
        row = p[k]
        n = row["any_call"]
        y = 637 + i * 48
        label(44, y + 6, a, 19, navy, 600)
        line(left, y, 990, y, "#e8f0f3", 13)
        if n:
            line(left, y, left + 718 * n / d["requests"], y, green, 13)
        right(1156, y + 6, f"{n} / {d['requests']}", 20, green, 600)
    label(
        44,
        747,
        text(
            "v443 and R456 used no Inkling calls. The selective policy skips many calls but has a much higher p95 than v443.",
            "v443 ile R456 hiç Inkling çağırmadı. Seçici kullanım birçok çağrıyı atlıyor, ancak p95 süresi v443’ten çok daha yüksek.",
        ),
        18,
        navy,
        500,
    )
    label(
        44,
        786,
        text(
            "Higher accuracy is better. Lower latency is better. R456 and R448 lost ground on contrast and remain experiments.",
            "Yüksek doğruluk ve düşük süre daha iyi. R456 ve R448 yakın örnekleri ayırt etmede gerilediği için deney aşamasında.",
        ),
        17,
    )
    s.append("</g></svg>")
    output = "\n".join(s) + "\n"
    ElementTree.fromstring(output)
    return output


if __name__ == "__main__":
    source = json.loads((ROOT / "r461-timing.json").read_bytes())
    loc = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "r461.svg"
    loc.write_text(render(source, len(sys.argv) > 1), encoding="utf8")

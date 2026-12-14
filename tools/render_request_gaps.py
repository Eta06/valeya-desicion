"""Render the request-level error analysis from published aggregates only."""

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
    v = m["v483"]
    single = v["results"]["single_request"]
    paired = v["results"]["paired_decisions"]
    loss = d["paired"]["v483"]["jev"]
    deficit = -loss["paired_decisions"]["net"]
    total = deficit - loss["single_request"]["net"]
    ink = "#102e39"
    green = "#006e66"
    muted = "#48636e"
    gray = "#e2e9ea"
    red = "#ae412c"
    ochre = "#986110"
    title = t(
        "Where does Valeya v483 lose ground?", "Valeya v483 nerede puan kaybediyor?"
    )
    desc = t(
        f"Of the {total} fewer correct decisions than Jev, {deficit} come from two-question requests.",
        f"Jev ile aradaki {total} doğru cevaplık farkın {deficit}’si iki sorulu isteklerden geliyor.",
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
    label(1160, 46, "VALEYA    /    R503–R506", 16, muted, 600, "end")
    label(40, 87, desc, 23, ink)
    line(115, c=ink)
    label(
        40,
        154,
        t("Correct decisions by request type", "İstek türüne göre doğru karar oranı"),
        24,
        ink,
        700,
    )
    one, tw = 244, 722
    for x, n, msg in [
        (one, single["n"], t("One question", "Tek sorulu")),
        (tw, paired["n"], t("Two questions", "İki sorulu")),
    ]:
        label(
            x, 194, msg + "    ·    " + f(n) + t(" decisions", " karar"), 18, muted, 600
        )
    for i, (k, name, c) in enumerate(
        [
            ("v483", "Valeya v483", green),
            ("R477-full", "R477 full *", ochre),
            ("jev", "Jev 1.14", ink),
            ("ultra", "d1.3 Ultra", ink),
        ]
    ):
        y = 239 + 48 * i
        label(40, y, name, 21, c, 700 if not i else 500)
        for x, kind in [(one, "single_request"), (tw, "paired_decisions")]:
            entry = m[k]["results"][kind]
            a = entry["correct"] / entry["n"]
            rect(x, y - 17, 319, 18, gray)
            rect(x, y - 17, 319 * a, 18, c)
            label(x + 430, y, pct(a), 21, c, 700, "end")
    label(
        40,
        427,
        t(
            "* R477 full is experimental. One question can still require multiple options.",
            "* R477 full deneysel. Tek soruda da birden çok seçenek doğru olabilir.",
        ),
        18,
        muted,
    )
    line(455, c=ink)
    errors = v["errors"]

    def group(k):
        return sum(errors[str(i) + "-" + k] for i in [1, 2])

    rows = [
        (t("Incorrect “none”", "Yanlış “hiçbiri”"), group("none_of_the_above"), red),
        (
            t("Unnecessary clarification", "Gereksiz bilgi talebi"),
            group("needs_clarification"),
            red,
        ),
        (t("Wrong number of options", "Yanlış sayıda seçim"), group("count"), ochre),
        (
            t("Wrong option or action", "Yanlış seçenek veya eylem"),
            group("choice_or_action"),
            ochre,
        ),
        (
            t("Missed clarification", "Eksik bilgiyi fark etmedi"),
            group("expected_needs_clarification"),
            muted,
        ),
        (
            t("Missed “none”", "“Hiçbiri” olması gerekiyordu"),
            group("expected_none_of_the_above"),
            muted,
        ),
    ]
    total_errors = sum(n for _, n, _ in rows)
    refuse = rows[0][1] + rows[1][1]
    label(
        40,
        497,
        t(
            f"Breakdown of all {f(total_errors)} errors",
            f"{f(total_errors)} hatanın dağılımı",
        ),
        24,
        ink,
        700,
    )
    label(
        40,
        532,
        t(
            f"In {refuse} cases there was a supported choice, but the model made no selection.",
            f"{refuse} kararda doğru seçenek vardı, model seçim yapmadı.",
        ),
        19,
        red,
        600,
    )
    for j, (name, n, c) in enumerate(rows):
        y = 575 + j * 41
        label(40, y, name, 19, ink)
        rect(360, y - 15, 610, 15, gray)
        rect(360, y - 15, n * 610 / max(q[1] for q in rows), 15, c)
        label(1046, y, f(n), 19, c, 700, "end")
        label(1160, y, pct(n / total_errors), 18, muted, 500, "end")
    line(817, c=ink)
    n = v["pairs"]["must_change"]
    label(
        40,
        858,
        t(
            "When two questions need different answers",
            "İki soru farklı cevap gerektirdiğinde",
        ),
        24,
        ink,
        700,
    )
    label(
        40,
        894,
        t(
            f"Same options, different targets. How often did the model repeat its answer across {n} pairs?",
            f"Aynı seçeneklere rağmen cevabın değişmesi gereken {n} çiftte model kaç kez kendini tekrarladı?",
        ),
        19,
        muted,
    )
    for i, (label_name, k, c) in enumerate(
        [
            ("Valeya v483", "v483", red),
            ("R506 *", "r506", ochre),
            ("Jev 1.14", "jev", ink),
            ("d1.3 Ultra", "ultra", ink),
        ]
    ):
        nrep = (
            d["contrast"]["errors"]
            if k == "r506"
            else m[k]["pairs"]["unchanged_when_must_change"]
        )
        x = 40 + 288 * i
        label(x, 941, label_name, 18, c, 600)
        label(x, 984, f(nrep), 33, c, 700)
        label(x + 82, 982, pct(nrep / n), 18, muted)
        rect(x, 1006, 247, 11, gray)
        rect(x, 1006, 247 * nrep / n, 11, c)
    label(
        40,
        1058,
        t(
            "* R506 fixed 74 decisions and spoiled 38, including one legitimate same-answer pair. It did not ship.",
            "* R506, 74 kararı düzeltti ve 38 kararı bozdu. İki cevabın aynı olması gereken bir çifti de kaybetti. Yayımlanmadı.",
        ),
        17,
        muted,
    )
    line(1088, c=ink)
    iso = d["isolation"]
    label(
        40,
        1124,
        t(
            f"Reversing or splitting {iso['requests']} pairs changed 0 of {iso['decisions']} v483 decisions.",
            f"{iso['requests']} çiftte soruları ters sırada veya ayrı ayrı sormak {iso['decisions']} karardan hiçbirini değiştirmedi.",
        ),
        19,
        green,
        700,
    )
    label(
        40,
        1154,
        t(
            "Fixed internal multi-select panel. Complete answer required. Hosted results use archived responses.",
            "Sabit çoklu seçim testi. Yanıtın tamamı doğru olmalı. Rakipler için kayıtlı API yanıtları kullanıldı.",
        ),
        16,
        muted,
    )
    out.append("</g></svg>")
    svg = "\n".join(out) + "\n"
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "r503.svg"
    path.write_text(
        render(
            json.loads((ROOT / "r503-request-gaps.json").read_bytes()),
            len(sys.argv) > 1,
        )
    )

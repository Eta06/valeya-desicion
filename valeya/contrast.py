"""R316 contrasts each proposed answer with other questions in the same menu."""

import math

# Frozen on the document-disjoint development split.
WEIGHTS = (
    -0.15408019477867652,
    -0.10927262875439646,
    0.5064645519012295,
    0.16814134645759513,
    0.7498244392038428,
    -0.004185717287611717,
)
BIAS = -0.5361536160527376
THRESHOLD = 0.56
CALIBRATION = (WEIGHTS, BIAS, THRESHOLD)


def signals(pairs, table):
    out = []

    def bounded(val):
        return max(-12.0, min(0.0, val))

    for q, a in pairs:
        score = bounded(table[q, a])
        otherq = [bounded(v) for (p, b), v in table.items() if b == a and p != q]
        othera = [
            bounded(v) for (p, b), v in table.items() if p == q and b != a and v > -39
        ]
        qa = max(otherq, default=score)
        aa = max(othera, default=score)
        out.append(
            [
                score,
                math.exp(score / 2),
                score - qa,
                score - aa,
                max(-1.0, min(1.0, score - qa)),
                max(-1.0, min(1.0, score - aa)),
            ]
        )
    return out


def margins(reader, text, pairs, calibration=CALIBRATION):
    weights, bias, threshold = calibration
    questions = sorted({q for q, _ in pairs})
    answers = sorted({a for _, a in pairs})
    # Competition is unsupported when all questions have only one visible answer.
    if len(questions) < 2 or sum(a in text for a in answers) < 2:
        return None
    cross = [(q, a) for q in questions for a in answers]
    values = reader.score([(text, q, a) for q, a in cross])
    table = dict(zip(cross, values, strict=True))
    if len({a for (_, a), v in table.items() if v > -39}) < 2:
        return None
    offset = bias - math.log(threshold / (1 - threshold))
    return [
        offset + sum(x * y for x, y in zip(f, weights, strict=True))
        if table[k] > -39
        else -20.0
        for k, f in zip(pairs, signals(pairs, table), strict=True)
    ]

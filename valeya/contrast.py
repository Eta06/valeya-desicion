"""Score explicit question and answer pairs using one shared table of span scores."""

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


def _prior(pairs, table, calibration):
    weights, bias, threshold = calibration
    offset = bias - math.log(threshold / (1 - threshold))
    return [
        offset + sum(x * y for x, y in zip(f, weights, strict=True))
        if table[k] > -39
        else -20.0
        for k, f in zip(pairs, signals(pairs, table), strict=True)
    ]


def _shared(pairs, scores):
    owners = {}
    for (question, answer), score in zip(pairs, scores, strict=True):
        # Match the positive boundary in distribution(), including its tie offset.
        if score >= -1e-6 and owners.setdefault(answer, question) != question:
            return True
    return False


def _assign(pairs, table, calibration, assignment):
    """Contrast both directions of a possible swap without enforcing a bijection."""
    cross = list(table)
    prior = _prior(cross, table, calibration)
    if _shared(cross, prior):
        keep = dict(zip(cross, prior, strict=True))
        return [keep[pair] for pair in pairs]
    return _matrix(pairs, table, assignment)


def _matrix(pairs, table, assignment, *, accumulate=sum):
    weights, bias = assignment
    bounded = {k: max(-14.0, min(0.0, s)) for k, s in table.items()}
    questions = sorted({q for q, _ in table})
    answers = sorted({a for (_, a), s in table.items() if s > -39})
    out = []
    for (q, a), features in zip(pairs, signals(pairs, table), strict=True):
        if table[q, a] <= -39:
            out.append(-20.0)
            continue
        s = bounded[q, a]
        others = [p for p in questions if p != q]
        alternatives = [b for b in answers if b != a]
        gap = s - max(bounded[q, b] for b in alternatives)
        competitor = max(
            bounded[p, a] - max(bounded[p, b] for b in alternatives) for p in others
        )
        swaps = [
            s + bounded[p, b] - bounded[q, b] - bounded[p, a]
            for p in others
            for b in alternatives
        ]
        lead = s - max(bounded[p, a] for p in others)
        raw = [gap, gap - competitor, min(swaps), max(swaps), lead]
        features.extend(raw)
        features.extend(math.tanh(v / 2) for v in raw)
        features.extend([min(lead, gap), max(lead, gap), math.exp(s / 4)])
        out.append(bias + accumulate(x * y for x, y in zip(features, weights, strict=True)))
    return out


def margins(reader, text, pairs, calibration=CALIBRATION, *, assignment=None):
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
    if assignment is None:
        return _prior(pairs, table, calibration)
    return _assign(pairs, table, calibration, assignment)

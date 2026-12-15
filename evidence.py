"""Soft local evidence. Built with Bilge — https://bilge.gov.tr/license."""

import re
import unicodedata as u
from functools import lru_cache
from math import log

from concepts import NEGATE, UNCERTAIN


def norm(s):
    return " ".join(u.normalize("NFKC", s).casefold().replace("i\u0307", "i").split())


def bounded(t):
    return not any(
        "\u3040" <= c <= "\u30ff"
        or "\u3400" <= c <= "\u9fff"
        or "\uac00" <= c <= "\ud7a3"
        for c in t
    )


def escape(t):
    s = re.escape(t)
    if not bounded(t):
        return s
    return (
        (r"(?<!\w)" if t[0].isalnum() else "")
        + s
        + (r"(?!\w)" if t[-1].isalnum() else "")
    )


def phrases(words):
    xs = {norm(w) for w in words if norm(w)}
    return re.compile(
        "|".join(escape(w) for w in sorted(xs, key=lambda x: (-len(x), x)))
    )


UNSURE = phrases(UNCERTAIN.replace("\n", "|").split("|"))
NEG = phrases(NEGATE.replace("\n", "|").split("|"))
DIVIDER = re.compile(r"[\n·|;；؛!。！？]+|[.]\s+")


@lru_cache(2048)
def term(s):
    return re.compile(escape(s))


def contains(x, t):
    return bool(term(t).search(x))


def signal(chunk, relations, missing, skip):
    if not skip:
        if (
            chunk.strip(" :—→[]()〈〉,。、؟") == "?"
            or any(contains(chunk, t) for t in missing)
            or UNSURE.search(chunk)
        ):
            return 2
    states = set()
    for yes, no in relations:
        # Inside a compound status such as 'not active', inspect the longest match first.
        matches = sorted([(yes, 1), (no, 0)], key=lambda x: -len(x[0]))
        residue = chunk
        for t, y in matches:
            pat = term(t)
            if pat.search(residue):
                rest = pat.sub(" ", residue)
                if NEG.search(rest):
                    states.add(1 - y)
                else:
                    states.add(y)
                residue = rest
    if len(states) == 1:
        return next(iter(states))
    return -1


def relations(question, lexicon):
    chosen = set()
    for a, b in lexicon["pairs"]:
        ranked = sorted((a, b), key=lambda x: -len(x))
        first = ranked[0]
        if contains(question, first):
            if not contains(term(first).sub(" ", question), ranked[1]):
                chosen.add(tuple(ranked))
        elif contains(question, ranked[1]):
            chosen.add(tuple(ranked[::-1]))
    if not chosen:
        return []
    # Do not treat a question with explicit negation as an affirmative statement.
    remainder = question
    for a, _ in sorted(chosen):
        remainder = term(a).sub(" ", remainder)
    if NEG.search(remainder):
        return []
    return sorted(chosen)


def extract(row, resource):
    names = [norm(c["label"]) for c in row["choices"]]
    no_signal = [-1] * len(names)
    if len(set(names)) != len(names) or any(not s for s in names):
        return no_signal
    question = norm(row["question"])
    missing = resource["unknown"]
    skip = UNSURE.search(question) or any(contains(question, t) for t in missing)
    rel = relations(question, resource)
    sections = re.split(r"\n\s*\n", row["text"].strip())
    explicit = [
        x
        for x in sections
        if norm(x.splitlines()[0]) in resource["current"] and len(x.splitlines()) > 1
    ]
    if len(explicit) == 1:
        text = "\n".join(explicit[0].splitlines()[1:])
    elif len(explicit) > 1:
        return no_signal
    else:
        text = row["text"]
    result = [set() for _ in names]
    choices = phrases(names)
    for c in DIVIDER.split(text):
        unit = norm(c)
        keys = list(choices.finditer(unit))
        if len(keys) != 1 or len(unit) > 260:
            continue
        hit = keys[0]
        key = names.index(hit.group())
        context = (unit[: hit.start()] + " " + unit[hit.end() :]).strip()
        tag = signal(context, rel, missing, skip)
        if tag >= 0:
            result[key].add(tag)
    return [next(iter(v)) if len(v) == 1 else -1 for v in result]


def fit(rows, resource):
    table = [[0] * 3 for _ in range(3)]
    ignored = 0
    for row in rows:
        out = extract(row, resource)
        for given, truth in zip(out, row["states"], strict=True):
            if given < 0:
                ignored += 1
            else:
                table[given][truth] += 1
    # Smoothed likelihood per cue and true state. Bound the contribution on a new domain.
    matrix = []
    for i, t in enumerate(table):
        assert sum(t) > 1
        p = [(v + 1) / (sum(col) + 3) for v, col in zip(t, zip(*table), strict=True)]
        scale = max(p)
        matrix.append([round(max(-log(32.0), log(v / scale)), 9) for v in p])
    return dict(resource, counts=table, ignored=ignored, logp=matrix)


def correction(states, entry):
    n = len(states)
    delta = [0.0] * 257
    cue = [entry["logp"][k] if k >= 0 else [0.0] * 3 for k in states]
    if all(k < 0 for k in states):
        return delta
    for m in range(1 << n):
        delta[m] = sum(c[(m >> j) & 1] for j, c in enumerate(cue))
    # A clarification is warranted if at least one slot is unknown.
    # Unobserved options allow an open slot, so absence of clues is not a rejection.
    delta[256] = max(c[2] for c in cue)
    return delta


def apply(logits, states, entry):
    if min(states) < -1 or max(states) > 2 or not 2 <= len(states) <= 8:
        raise ValueError("Invalid evidence states")
    return (logits + logits.new_tensor(correction(states, entry))).log_softmax(0)

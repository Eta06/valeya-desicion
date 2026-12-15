"""Approved ledger edition. Use timestamps for event labels and withhold all pending states."""

import json
import re
from collections import Counter
from pathlib import Path
from random import Random
from unicodedata import normalize

import b02_source as origin

SEED = 629331
BASE = origin.BASE
SIGN = BASE / "clean-ledger.json"
ROWS = BASE / "clean-records.jsonl"

# Opposed localized status labels and optional upstream activity templates.
KINDS = [
    (
        "repo.issues.open_title",
        "repo.issues.closed_title",
        "repo.issues.reopened_at",
        "repo.issues.closed_at",
    ),
    (
        "enabled",
        "disabled",
        "actions.workflow.enable_success",
        "actions.workflow.disable_success",
    ),
    (
        "repo.issues.review.official",
        "repo.issues.review.rejected",
        "repo.issues.review.approve",
        "repo.issues.review.reject",
    ),
    ("repo.commitstatus.success", "repo.commitstatus.failure", None, None),
    (
        "admin.users.list_status_filter.is_active",
        "admin.users.list_status_filter.not_active",
        None,
        None,
    ),
    ("settings.visibility.public", "settings.visibility.private", None, None),
    ("modal.yes", "modal.no", None, None),
    (
        "repo.settings.webhook.delivery.succeeded",
        "repo.settings.webhook.delivery.failed",
        None,
        None,
    ),
]


def norm(s):
    return " ".join(normalize("NFKC", s).casefold().split())


def code(states):
    return 256 if 2 in states else sum(1 << j for j, k in enumerate(states) if k == 1)


def bucket(s):
    return int(origin.digest(norm(s).encode())[:6], 16) % 5


def languages(d):
    pairs = []
    for p, n, a, b in KINDS:
        if any(k not in d for k in [p, n]):
            continue
        pos, neg = d[p].strip(), d[n].strip()
        if not pos or not neg or norm(pos) == norm(neg):
            continue
        template = None
        if a and a in d and b in d:

            def line(k):
                s = d[k]
                if k.startswith("repo.issues.") and k.endswith("_at"):
                    s = re.sub(r"<a\b[^>]*>.*?</a>", "%s", s)
                if s.count("%s") == 1 and not re.search(r"[%<>]", s.replace("%s", "")):
                    if k.startswith("repo.issues."):
                        # These event strings expect a timestamp, not an entity name.
                        return "〔%s〕 " + s.replace("%s", "{ts}")
                    return s

            pair = list(map(line, (a, b)))
            if all(pair) and len(set(pair)) == 2:
                template = pair
        pairs.append((pos, neg, template))
    assert len(pairs) > 0
    return pairs


def pick_terms(pool, rng, n):
    chosen = []
    for term in rng.sample(pool, min(80, len(pool))):
        if not any(norm(t) in norm(term) or norm(term) in norm(t) for t in chosen):
            chosen.append(term)
        if len(chosen) == n:
            return chosen
    raise AssertionError("term supply exhausted")


def one(options, strings, d, rng, index, n):
    positive, negative, template = rng.choice(strings)
    query = rng.randrange(2)
    names = [
        positive,
        negative,
        rng.choice(
            [
                s
                for s in ["?", d.get("unknown")]
                if s and norm(s) not in (norm(positive), norm(negative))
            ]
        ),
    ]
    # Unknown here always means that the binary status cannot yet be determined.
    kind = index % 8
    cnt = (
        0
        if kind < 2
        else 1
        if kind < 4
        else rng.randint(2, n)
        if kind <= 5
        else rng.randrange(n)
    )
    states = [1] * cnt + [0] * (n - cnt)
    if kind in (6, 7):
        for t in range(rng.randint(1, min(2, n - cnt))):
            states[n - 1 - t] = 2
    rng.shuffle(states)
    current = {
        o: query if s == 1 else 1 - query if s == 0 else 2
        for s, o in zip(states, options, strict=True)
    }
    prior = {o: rng.randrange(3) for o in options}
    fmt = rng.randrange(6)
    stale = bool(rng.randrange(2))
    sentence = bool(template and fmt in (0, 1, 2))
    join = rng.choice(["\n", " · ", " | ", ". "])

    def describe(table, clock):
        shuffled = rng.sample(options, len(options))
        facts = []
        for key in shuffled:
            s = table[key]
            token = names[s]
            if sentence and s != 2:
                rendered = template[s].replace("%s", key).replace("{ts}", clock)
            elif fmt in (0, 1):
                rendered = f"{token} — {key}"
            elif fmt in (2, 3):
                rendered = f"{key} [{token}]"
            elif fmt == 4:
                rendered = f"{key} → {token}"
            else:
                rendered = f"{key}: {token}"
            facts.append((key, rendered))
        return facts

    if any(
        norm(term) in norm(w)
        for term in options
        for w in [*names, d["tool.now"], d["repo.issues.previous"]]
    ):
        return None
    now = d["tool.now"]
    fresh = describe(current, "15:00")
    historical = describe(prior, "09:00") if stale else []
    chunks = [f"{now}\n" + join.join(l for _, l in fresh)]
    if stale:
        chunks.append(
            f"{d['repo.issues.previous']}\n" + join.join(l for _, l in historical)
        )
        rng.shuffle(chunks)
    text = "\n\n".join(chunks)
    question = rng.choice(
        [
            f"{now} / {names[query]}?",
            f"{names[query]} ({now})?",
            f"{now} → {names[query]}?",
        ]
    )
    # Independent reverse lookup from rendered rows. Reject ambiguous actor or status surfaces.
    if len(set(map(norm, names))) < 3 or len(text.split("\n\n")) != len(chunks):
        return None
    try:
        (latest,) = [c for c in text.split("\n\n") if c.startswith(now + "\n")]
    except ValueError:
        return None
    found = {}
    for key, entry in fresh:
        if not entry or latest.count(entry) != 1:
            return None
        if [o for o in options if norm(o) in norm(entry)] != [key]:
            return None
        if sentence:
            inverse = {
                template[st].replace("%s", key).replace("{ts}", "15:00"): st
                for st in (0, 1)
            }
            if entry in inverse:
                v = inverse[entry]
            elif names[2] in entry:
                v = 2
            else:
                return None
        else:
            tokens = [
                (len(w), st)
                for st, w in enumerate(names)
                if w in entry.replace(key, "")
            ]
            if not tokens:
                return None
            v = max(tokens)[1]
        found[key] = v
    assert set(found) == set(options)
    y = [2 if found[o] == 2 else int(found[o] == query) for o in options]
    if y != states:
        return None
    assert names[query] in question
    return dict(
        text=text,
        question=question,
        choices=[
            dict(id=str(i), label=k, description="") for i, k in enumerate(options)
        ],
        config=dict(
            selection_mode="multiple",
            max_selections=None,
            none_of_the_above=True,
            ask_clarification=True,
        ),
        states=states,
        code=code(states),
        details=dict(previous=stale, template=sentence, polarity=query, shape=fmt),
    )


def generate(vocabulary, docs):
    counts = {}
    records = []
    seen = set()
    for lang in origin.LANGS:
        ds = docs[lang]
        pairs = languages(ds)
        nouns = [s for _, s in vocabulary[lang] if norm(s) and len(norm(s)) >= 2]
        for split, n in [("train", 320), ("dev", 40)]:
            rng = Random(f"{SEED}/{lang}/{split}")
            subset = [s for s in nouns if (bucket(s) != 0) == (split == "train")]
            for i in range(n):
                for _ in range(100):
                    width = rng.choice([2, 3, 4, 4, 4, 4, 4, 5, 6, 7, 8])
                    options = pick_terms(subset, rng, width)
                    rec = one(options, pairs, ds, rng, i, width)
                    if rec is None or norm(rec["text"]) in seen:
                        continue
                    seen.add(norm(rec["text"]))
                    records.append(dict(rec, lang=lang, split=split))
                    break
                else:
                    raise AssertionError(lang)
    names = []
    for split in ("train", "dev"):
        selected = [r for r in records if r["split"] == split]
        assert len(selected) == (6400 if split == "train" else 800)
        names.append({norm(c["label"]) for r in selected for c in r["choices"]})
        counts[split] = dict(
            rows=len(selected),
            names=len(names[-1]),
            locales=Counter(r["lang"] for r in selected),
            positives=Counter(
                "ask" if r["code"] == 256 else str(r["code"].bit_count())
                for r in selected
            ),
            old=sum(r["details"]["previous"] for r in selected),
            sentences=sum(r["details"]["template"] for r in selected),
            direct=sum(r["details"]["polarity"] for r in selected),
        )
    assert names[0].isdisjoint(names[1])
    return records, counts


def encode(x):
    return (
        json.dumps(
            x, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
        + b"\n"
    )


def main():
    v, d, c = origin.prepare()
    rows, summary = generate(v, d)
    b = b"".join(map(encode, rows))
    seal = dict(
        inputs=c,
        seed=SEED,
        data=origin.digest(b),
        counts=summary,
        source={
            f.name: origin.digest(f.read_bytes())
            for f in [Path(__file__), Path(origin.__file__)]
        },
    )
    origin.write(ROWS, b)
    origin.write(SIGN, encode(seal))
    for k, r in summary.items():
        print(k, {p: v for p, v in r.items() if p != "locales"})


if __name__ == "__main__":
    main()

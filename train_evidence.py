"""Fit the local observation likelihoods using the training partition only."""

import argparse
import json
from pathlib import Path

import b02_clean as source
import concepts
import evidence
from evidence import extract, fit, norm


def vocabulary(docs):
    current = set()
    unknown = set()
    pairs = set()
    for lang in sorted(docs):
        d = docs[lang]
        current.add(norm(d["tool.now"]))
        if "unknown" in d and norm(d["unknown"]):
            unknown.add(norm(d["unknown"]))
        for left, right, _ in source.languages(d):
            pairs.add(tuple(sorted([norm(left), norm(right)])))
    return dict(
        current=sorted(current),
        unknown=sorted(unknown),
        pairs=[list(x) for x in sorted(pairs)],
    )


def material():
    table = json.loads(source.SIGN.read_bytes())
    assert (
        source.origin.digest(source.SIGN.read_bytes())
        == "0b08df44dbf8f64e66a2910b305648aaea235e8b73e30728eabd510cc00b697e"
    )
    assert source.origin.digest(source.ROWS.read_bytes()) == table["data"]
    locales = {}
    for term, v in table["inputs"].items():
        if term.endswith(".json"):
            b = (source.origin.CACHE / Path(term).name).read_bytes()
            assert source.origin.digest(b) == v
            locales[term] = json.loads(b)
    assert len(locales) == 20
    rows = [json.loads(b) for b in source.ROWS.read_bytes().splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    assert len(train) == 6400 and len(dev) == 800
    return train, dev, vocabulary(locales)


def build():
    train, dev, lex = material()
    result = fit(train, lex)
    result["sources"] = {
        p.name: source.origin.digest(p.read_bytes())
        for p in (Path(__file__), Path(evidence.__file__), Path(concepts.__file__))
    }
    result["records"] = source.origin.digest(source.ROWS.read_bytes())
    verdicts = [extract(row, result) for row in dev]
    result["audit"] = dict(
        complete=sum(min(v) >= 0 for v in verdicts),
        matched=sum(r["states"] == v for r, v in zip(dev, verdicts, strict=True)),
        total=len(dev),
    )
    return result


def main():
    cli = argparse.ArgumentParser(description="Fit observations for Valeya Set Reader")
    cli.add_argument("--out", type=Path, default=Path("run-b02/evidence.json"))
    args = cli.parse_args()
    result = build()
    print("Counts", result["counts"], "unused", result["ignored"], result["audit"])
    source.origin.write(args.out, source.encode(result))


if __name__ == "__main__":
    main()

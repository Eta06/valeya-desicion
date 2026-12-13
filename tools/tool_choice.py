"""Rank English candidate replies for one tool request. No tools are executed."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

WEIGHTS_SHA256 = "fbcc95cc7f03a9b1b8f7e39d9d47f45b9bca02d3914f7307502fb41478d44b45"
STOP = set(
    "a an the this that my you your me i of to is be on in or for a an what when and with from as any please how can get provide if it do could are about will have would need information specific function tool data".split()
)


def words(text):
    return {
        s
        for s in re.findall(
            r"[^\W_]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).casefold()
        )
        if s not in STOP
    }


def cover(a, b):
    return len(a & b) / max(len(a), 1)


def unwrap(text):
    text = text.strip()
    if text.startswith("<TOOLCALL>"):
        text = text.removeprefix("<TOOLCALL>").removesuffix("</TOOLCALL>").strip()
    if text.startswith(("[", "{")):
        try:
            z = json.loads(text)
            if isinstance(z, list) and len(z) == 1:
                z = z[0]
            if isinstance(z, dict) and "name" in z:
                return str(z["name"]), z.get("arguments") or {}
        except (ValueError, TypeError):
            pass
    return "", {}


def encode(query, tools, options):
    """Only public text, tool schemas and answer strings. No gold type, position or ID."""
    q = words(query)
    nums = {s for s in q if s.isnumeric()}
    schemas = []
    for t in tools:
        name = str(t.get("name", ""))
        stem = words(name)
        desc = words(str(t.get("description", "")))
        spec = t.get("parameters") or {}
        props = spec.get("properties") or {}
        req = set(spec.get("required") or [])
        names = words(" ".join(props))
        all_tokens = stem | names | desc | words(json.dumps(props, ensure_ascii=False))
        need = words(" ".join(req))
        schemas.append(
            (
                name.casefold(),
                all_tokens,
                req,
                props,
                [
                    cover(q, stem),
                    cover(stem, q),
                    cover(q, desc),
                    cover(q, names),
                    cover(need, q),
                    cover(q, all_tokens),
                    len(q & all_tokens),
                    len(req),
                    len(props),
                    len(all_tokens),
                ],
            )
        )
    info = [x[-1] for x in schemas]
    stats = [max(a) for a in zip(*info)] if info else [0] * 10
    exact = [x for x in schemas if x[0] in query.casefold()]
    base = [len(q), len(nums), len(tools), len(exact), *stats]
    signals = []
    for answer in options:
        name, args = unwrap(answer)
        tokens = words(answer)
        argvals = words(
            json.dumps(list(args.values()) if isinstance(args, dict) else args)
        )
        argnames = set(args) if isinstance(args, dict) else set()
        matching = [t for t in schemas if name and name.casefold() == t[0]]
        nums_a = {s for s in tokens if s.isnumeric()}
        match = max([cover(tokens, t[1]) for t in schemas], default=0.0)
        choice = [
            int(bool(name)),
            int("?" in answer),
            int(
                bool(
                    re.search(
                        r"\b(?:sorry|apologi\w*|unable|cannot|can't|unfortunately|don't|not available|lack)\b",
                        answer,
                        re.I,
                    )
                )
            ),
            len(tokens),
            len(nums_a),
            cover(nums_a, nums),
            cover(nums, nums_a),
            cover(tokens, q),
            cover(q, tokens),
            len(tokens & q),
            cover(argvals, q),
            cover(q, argvals),
            len(argvals - q),
            match,
            int(bool(matching)),
            max([cover(t[2], argnames) for t in matching], default=0.0),
            max([cover(argnames, set(t[3])) for t in matching], default=0.0),
        ]
        signals.append([*base, *choice])
    return signals


class ToolRanker:
    """Small CPU scorer for requests that need a tool or a follow-up."""

    def __init__(self, weights):
        data = Path(weights).read_bytes()
        if hashlib.sha256(data).hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Expected the R309 tool-choice weights")
        model = json.loads(data)
        self.trees = model["trees"]
        self.bias = model["bias"]

    def _score(self, features):
        score = self.bias
        for tree in self.trees:
            node = tree[0]
            while isinstance(node, list):
                feature, threshold, left, right = node
                node = tree[left if features[feature] <= threshold else right]
            score += node
        return score

    def rank(self, query, tools, options):
        """Return zero-based positions, scores and normalized ranking weights.

        The weights express relative preference. They are uncalibrated.
        Supply the possible replies yourself, including a clarification
        and an inability to answer where appropriate.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a nonempty query")
        if not isinstance(tools, list) or not all(
            isinstance(t, dict)
            and isinstance(t.get("name"), str)
            and isinstance(t.get("parameters", {}), dict)
            and isinstance(t.get("parameters", {}).get("properties", {}), dict)
            and isinstance(t.get("parameters", {}).get("required", []), list)
            and all(
                isinstance(k, str) for k in t.get("parameters", {}).get("required", [])
            )
            for t in tools
        ):
            raise ValueError("Expected a list of named tool schemas")
        if (
            not isinstance(options, list)
            or not 2 <= len(options) <= 8
            or not all(isinstance(x, str) and x.strip() for x in options)
        ):
            raise ValueError("Expected two to eight nonempty candidate replies")
        if len({x.strip() for x in options}) != len(options):
            raise ValueError("Duplicate reply")
        scores = [self._score(f) for f in encode(query, tools, options)]
        best = max(scores)
        exp = [math.exp(x - best) for x in scores]
        total = sum(exp)
        winners = [i for i, score in enumerate(scores) if score == best]
        return {
            "selected_index": winners[0] if len(winners) == 1 else None,
            "tied_indices": winners if len(winners) > 1 else [],
            "scores": scores,
            "weights": [x / total for x in exp],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    req = json.loads(args.request.read_bytes())
    result = ToolRanker(args.weights).rank(req["query"], req["tools"], req["options"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

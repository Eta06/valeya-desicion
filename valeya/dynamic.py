"""v400. Dynamic option sets with caller-selectable inference profiles."""

from pathlib import Path
import json
from tokenizers import Tokenizer
import torch
from .direct import DirectModel, locate, route, parse
from .model import digest
from .extended_readers import scope
from .extended import EnhancedModel, MANIFEST_SHA256 as BASE_SHA256
from .set_scores import SetScores

MANIFEST_SHA256 = "9bceec1d3cc6a3023b2a0a8402d4af04b547ed0e6eb8760c5091e8791be6e6e4"


def verified(root):
    file = root / "manifest.json"
    if root.is_symlink() or file.is_symlink() or digest(file) != MANIFEST_SHA256:
        raise ValueError("Unexpected v400 manifest")
    meta = json.loads(file.read_bytes())
    if (root / "base").is_symlink() or meta["base_manifest_sha256"] != BASE_SHA256:
        raise ValueError("Unexpected v400 base")
    # EnhancedModel authenticates the entire v378 subtree with its own pinned hash.
    for name, record in meta["files"].items():
        if name.startswith("base/"):
            continue
        target = root / name
        if (
            target.is_symlink()
            or target.parent.is_symlink()
            or target.stat().st_size != record["bytes"]
            or digest(target) != record["sha256"]
        ):
            raise ValueError(f"Unexpected v400 file: {name}")
    return meta


def fast_tokenizer(tok):
    t = Tokenizer.from_str(tok.backend_tokenizer.to_str())
    t.no_padding()
    t.no_truncation()
    return t


def locate_tokens(t, q, text, labels):
    s = t.encode(q, text)
    ids = s.ids
    if len(ids) > 512:
        raise ValueError("Length bound")
    offsets = [
        (j, a, b)
        for j, ((a, b), tag) in enumerate(zip(s.offsets, s.sequence_ids, strict=True))
        if tag == 1 and b > a
    ]
    if not offsets:
        raise ValueError("Unmapped evidence")
    spans = []
    for n in labels:
        marks = []
        for a, b in locate(text, n):
            sub = [j for j, l, h in offsets if a < h and b > l]
            if sub:
                marks.append((sub[0], sub[-1]))
        spans.append(list(dict.fromkeys(marks)))
    return ids, spans, (offsets[0][0], offsets[-1][0])


def marked(item):
    """Mark each distinct boundary once, preserving nested and overlapping names."""
    ids, mentions, (left, right) = item
    edges = {a for options in mentions for a, _ in options}
    ends = {b for options in mentions for _, b in options}
    if len(ids) + len(edges) + len(ends) > 512:
        return item
    out = []
    mapped = []
    for j, tok in enumerate(ids):
        if j in edges:
            out.append(94)
        mapped.append(len(out))
        out.append(tok)
        if j in ends:
            out.append(167)
    found = [[(mapped[a], mapped[b]) for a, b in opts] for opts in mentions]
    return (
        out,
        found,
        (mapped[left] - int(left in edges), mapped[right] + int(right in ends)),
    )


class _SetCore(DirectModel):
    def configure(self, root, doc, profile, config, device):
        if device == "mlx":
            from .set_mlx import Readers
        else:
            from .set_encoder import Readers
        self.views = Readers(root / "sets", profile, doc.model)
        self.tokenizer = fast_tokenizer(doc.tok)
        self.set_scores = SetScores(config)
        self.pro = profile == "pro"

    def prepare_sets(self, r):
        if not route(r) or parse(r) or scope(r):
            return None
        try:
            raw = locate_tokens(
                self.tokenizer,
                r["question"],
                r["text"],
                [o["label"] for o in r["choices"]],
            )
        except ValueError as exc:
            if str(exc) in ("Length bound", "Unmapped evidence"):
                return None
            raise
        return (raw if self.pro else marked(raw)), raw

    def packed(self, rows, mentioned):
        if not mentioned:
            return super().packed(rows, False)
        result = []
        for start in range(0, len(rows), 8):
            result.append(self._batch(rows[start : start + 8]))
        return result[0] if len(result) == 1 else torch.cat(result)

    def _batch(self, rows):
        chosen = []
        plans = []
        skip = []
        for j, r in enumerate(rows):
            views = self.prepare_sets(r)
            if views is None:
                skip.append(j)
            else:
                chosen.append(j)
                plans.append(views)
        if not chosen:
            return super().packed(rows, True)
        job = self.views.submit(plans)
        # The public input validator sorts choices, including for the legacy prior.
        prior = super().packed(rows, True) if self.pro else None
        t = self.mentions_temperature
        readers = self.views.collect(job)
        if self.pro:
            readers.append(prior[chosen] / t)
        scores = self.set_scores(readers, [rows[i] for i in chosen]) * t
        if not skip:
            return scores
        if prior is None:
            prior = scores.new_empty((len(rows), 257))
            prior[skip] = super().packed([rows[i] for i in skip], True)
        prior[chosen] = scores
        return prior


class DynamicModel(EnhancedModel):
    """Choose Pro for the calibrated distribution or Flash for lower latency.

    The same model instance can serve many requests with different option lists.
    All decisions use the caller's options and enabled outcomes.
    """

    version = "v400"
    core_type = _SetCore

    def __init__(self, bundle, *, base_dir=None, device="auto", profile="pro"):
        if profile not in ("pro", "flash"):
            raise ValueError("Expected profile pro or flash")
        root = Path(bundle)
        meta = verified(root)
        super().__init__(root / "base", base_dir=base_dir, device=device)
        self.profile = profile
        self.core.configure(
            root, self.documents, profile, meta["profiles"][profile], device
        )

    def _predict_rows(self, rows, **kwargs):
        result = super()._predict_rows(rows, **kwargs)
        result["profile"] = self.profile
        return result

"""Optional v467 Expert. Share one Gemma model between candidate and whole-menu reads."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from valeya.model import digest
from valeya.expert import eligible, _check_files
from valeya.expert_v443 import (
    agreement,
    ExpertModel as Previous,
    MANIFEST_SHA256 as BASE,
    verified as previous,
)
from valeya.expert_head import KIND
from .menu_context import Context

MANIFEST_SHA256 = "72ad756beb913bf12994f328fc4d23b57c77254d7775efaa2e3e7a09b89407c5"


def verified(bundle):
    root = Path(bundle)
    filename = root / "manifest.json"
    if (
        root.is_symlink()
        or filename.is_symlink()
        or not filename.is_file()
        or digest(filename) != MANIFEST_SHA256
    ):
        raise ValueError("Unrecognized v467 manifest")
    meta = json.loads(filename.read_bytes())
    if meta["version"] != "v467" or meta["expert_sha256"] != BASE:
        raise ValueError("Unexpected v467 base")
    if {f.name for f in root.iterdir()} != {
        "manifest.json",
        "expert",
        *meta["files"],
    } or any(f.is_symlink() for f in root.iterdir()):
        raise ValueError("Invalid expert archive")
    _check_files(root, meta["files"])
    base = previous(root / "expert")
    if base["parent_sha256"] != meta["parent_sha256"]:
        raise ValueError("Parent mismatch")
    return meta


def parameters(bundle):
    verified(bundle)
    t = load_file(str(Path(bundle) / "context.safetensors"))
    if set(t) != {"weights"}:
        raise ValueError("Unknown tensor keys")
    w = t["weights"]
    if w.shape != (53,) or w.dtype != torch.float32 or not torch.isfinite(w).all():
        raise ValueError("Invalid v467 weights")
    return w


SIZE = torch.tensor([v.bit_count() for v in range(256)] + [0])
LABEL = SIZE.clone()
LABEL[-1] = 9
IS_SET = (KIND == 1)[None]


def global_terms(w, status, counts):
    """Status and cardinality features on a padded 257-event set distribution."""
    if (
        status.shape != (len(w), 3)
        or counts.shape != (len(w), 10)
        or w.ndim != 1
        or not torch.isfinite(status).all()
        or not torch.isfinite(counts).all()
        or (w < 2).any()
        or (w > 8).any()
    ):
        raise ValueError("Expected one role and count prediction per menu")
    role = (status / 2).log_softmax(1).clamp(-15, 0)[:, KIND]
    slots = torch.arange(10)[None]
    ok = (slots <= w[:, None]) | (slots == 9)
    full = counts.masked_fill(~ok, -1e4).log_softmax(1)
    z = full.clamp(-15, 0)
    totals = full[:, :9].exp()
    masses = totals / totals.sum(1, keepdim=True).clamp_min(1e-10)
    above = masses.flip(1).cumsum(1).flip(1)
    below = masses.cumsum(1)
    more = above.clamp_min(1e-8).log().clamp(-10, 0)[:, SIZE]
    less = below.clamp_min(1e-8).log().clamp(-10, 0)[:, SIZE]
    return torch.stack(
        [role]
        + [role * (KIND == j) for j in range(3)]
        + [
            z[:, 0, None] * (KIND == 0),
            z[:, 9, None] * (KIND == 2),
            z[:, 1:9].logsumexp(1, keepdim=True) * IS_SET,
            z[:, LABEL] * IS_SET,
            z[:, LABEL] * (LABEL == 1),
            more * IS_SET,
            less * IS_SET,
        ],
        2,
    )


def named(readers, widths, status, counts, theta):
    if theta.shape != (53,) or not torch.isfinite(theta).all():
        raise ValueError("Invalid global parameters")
    base = agreement(readers, widths, theta[:42])
    extra = global_terms(widths, status, counts)
    return (base + extra @ theta[42:]).masked_fill(base < -1e3, -1e4).log_softmax(1)


class ContextPool:
    """Preserve the original Pro and v443 fallbacks, including mixed batch order."""

    def __init__(self, prior, reader, weights):
        self.prior = prior
        self.reader = reader
        self.weights = weights

    def __call__(self, readers, rows):
        active = []
        values = []
        for i, row in enumerate(rows):
            if eligible(row):
                z = self.prior.expert(row)
                if z is not None:
                    active.append(i)
                    values.append(z)
        if not active:
            return self.prior.pro(readers, rows)
        width = torch.tensor([len(rows[i]["choices"]) for i in active])
        logits = [v[active] for v in readers] + [torch.stack(values)]
        selected = []
        scores = []
        for j, i in enumerate(active):
            result = self.reader(rows[i])
            if result is not None:
                selected.append(j)
                scores.append(result)
        if selected:
            roles, counts = zip(*scores, strict=True)
            next_scores = named(
                [p[selected] for p in logits],
                width[selected],
                torch.stack(roles),
                torch.stack(counts),
                self.weights,
            )
        if len(selected) == len(active):
            z = next_scores
        else:
            z = agreement(logits, width, self.prior.weights)
            if selected:
                z[selected] = next_scores
        if len(active) == len(rows):
            return z
        base = self.prior.pro(readers, rows).clone()
        base[active] = z
        return base


class ExpertModel(Previous):
    """Text-only contextual profile. Both paths reuse the same verified local checkpoint."""

    version = "v467"

    def __init__(
        self, bundle, *, parent_bundle, gemma_dir, base_dir=None, device="mlx"
    ):
        if device not in ("auto", "mlx"):
            raise ValueError(
                "v467 Expert requires MLX. v400 Pro and Flash support CPU."
            )
        root = Path(bundle)
        theta = parameters(root)
        super().__init__(
            root / "expert",
            parent_bundle=parent_bundle,
            gemma_dir=gemma_dir,
            base_dir=base_dir,
            device=device,
        )
        parent = self.core.set_scores
        self.context = Context(parent.expert, gemma_dir)
        self.core.set_scores = ContextPool(parent, self.context, theta)

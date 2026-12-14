"""v483 Expert. Add a separate local semantic reader to v467."""

import json
from copy import copy
from pathlib import Path
import torch
from torch.nn.functional import normalize
from safetensors.torch import load_file
from valeya.model import digest
from valeya.expert import _check_files
from valeya.expert_head import KIND
from valeya.expert_v443 import described, needs_menu
from valeya.expert_v467 import (
    ExpertModel as Previous,
    verified as previous,
    MANIFEST_SHA256 as BASE,
)
from .inkling import Inkling
from .semantic_support import menu

MANIFEST_SHA256 = "d348c981d71668178e4ed5dcab735273ae183812e62e667e8624c6a0ca8c801c"


def verified(bundle):
    root = Path(bundle)
    filename = root / "manifest.json"
    if (
        root.is_symlink()
        or filename.is_symlink()
        or not filename.is_file()
        or digest(filename) != MANIFEST_SHA256
    ):
        raise ValueError("Unrecognized v483 manifest")
    meta = json.loads(filename.read_bytes())
    if meta["version"] != "v483" or meta["expert_sha256"] != BASE:
        raise ValueError("Unexpected v483 base")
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
    data = load_file(str(Path(bundle) / "semantic.safetensors"))
    expected = {"projection": (5120, 3), "offset": (3,), "menu": (46,)}
    if set(data) != set(expected) or any(
        t.shape != expected[k]
        or t.dtype != torch.float32
        or not torch.isfinite(t).all()
        for k, t in data.items()
    ):
        raise ValueError("Invalid v483 parameters")
    return data


def vectors(h, v):
    raw = normalize(h, dim=2)
    mid = (h * v[..., None]).sum(1, keepdim=True) / v.sum(1)[:, None, None]
    local = normalize(h - mid, dim=2) * v[..., None]
    return torch.cat([raw, local], 2) * (2**-0.5)


def project(h, v, coeff):
    x = vectors(h, v)
    w = coeff["projection"]
    offset = coeff["offset"]
    if w.shape != (x.shape[-1], 3) or offset.shape != (3,):
        raise ValueError("Bad local projection")
    z = ((x @ w) + offset) * v[..., None]
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite transfer")
    return z


class States:
    def __init__(self, old, coefficients, words):
        self.base = old
        self.coeff = coefficients
        self.words = words

    def __call__(self, h, v):
        logits = self.base(h, v)
        clean = ((h - self.base.mu) / self.base.sd).clamp(-7, 7) * v[..., None]
        proxy = project(clean, v, self.coeff)
        return logits, proxy, 30 * torch.tanh((h.float() @ self.words.T) / 30.0)

    def one(self, features):
        n = len(features)
        h = torch.zeros(1, 8, 2560)
        h[0, :n] = torch.as_tensor(features)
        return tuple(x[0] for x in self(h, torch.arange(8)[None] < n))


class Description:
    def __init__(self, old, reader, extra, weight):
        self.old = old
        self.reader = reader
        self.extra = extra
        self.weight = weight

    def __call__(self, row):
        if not needs_menu(row):
            return None
        x = described(row)
        outputs = self.reader(x)
        if outputs is None:
            return None
        score, proxy, native = outputs
        base = (
            (score / self.old.temperature + self.old.bias[KIND])
            .masked_fill(score < -1e3, -1e4)
            .log_softmax(0)
        )
        ink = self.extra(x)
        if ink is None:
            return base
        sizes = torch.tensor([len(x["choices"])])
        return menu(
            base[None], sizes, native[None], proxy[None], ink[None], self.weight
        )[0]


def attach(sem, extra, cfg, words):
    other = copy(sem.reader)
    other.heads = States(sem.reader.heads, cfg, words)
    return Description(sem, other, extra, cfg["menu"])


class ExpertModel(Previous):
    """Text-only local inference. Owns its native model until close() is called."""

    version = "v483"

    def __init__(
        self,
        bundle,
        *,
        parent_bundle,
        gemma_dir,
        inkling_dir,
        adapter_sha256,
        base_dir=None,
        device="mlx",
    ):
        if device not in ("auto", "mlx"):
            raise ValueError(
                "v483 Expert requires MLX. v400 Pro and Flash support CPU."
            )
        folder = Path(bundle)
        params = parameters(folder)
        super().__init__(
            folder / "expert",
            parent_bundle=parent_bundle,
            gemma_dir=gemma_dir,
            base_dir=base_dir,
            device=device,
        )
        self._closed = False
        self.inkling = Inkling(inkling_dir, adapter_sha256=adapter_sha256)
        try:
            self.core.semantic = attach(
                self.core.semantic, self.inkling, params, self.context.words
            )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        if self._closed:
            raise RuntimeError("The model is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            self.inkling.close()

    def predict(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError("The model is closed")
        return super().predict(*args, **kwargs)

"""Optional v525 text expert with selective reads on named options."""

from copy import copy
from pathlib import Path
import json

import torch
from safetensors.torch import load_file

from .model import digest
from .expert import _check_files, eligible
from .expert_v443 import agreement
from .expert_v467 import named as whole
from .expert_v483 import (
    ExpertModel as Previous,
    MANIFEST_SHA256 as BASE,
    project,
    verified as previous,
)
from .selective import named as augment, dispatch

MANIFEST_SHA256 = "4932f90de3359451740c2f4d0252c3c19937caf892b344caf9ed6b48d6cabbf0"


def verified(bundle):
    root = Path(bundle)
    file = root / "manifest.json"
    if (
        root.is_symlink()
        or file.is_symlink()
        or not file.is_file()
        or digest(file) != MANIFEST_SHA256
    ):
        raise ValueError("Unrecognized v525 manifest")
    meta = json.loads(file.read_bytes())
    if meta["version"] != "v525" or meta["expert_sha256"] != BASE:
        raise ValueError("Unexpected v525 base")
    if set(p.name for p in root.iterdir()) != {
        "manifest.json",
        "expert",
        *meta["files"],
    } or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Invalid v525 archive")
    _check_files(root, meta["files"])
    if previous(root / "expert")["parent_sha256"] != meta["parent_sha256"]:
        raise ValueError("Parent mismatch")
    return meta


def parameters(bundle):
    verified(bundle)
    data = load_file(str(Path(bundle) / "router.safetensors"))
    shapes = {
        "x": (1249, 60),
        "mu": (60,),
        "sd": (60,),
        "avg": (2,),
        "coeff": (1249, 2),
        "limits": (2,),
        "proxy": (66,),
        "full": (66,),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected fields")
    for key, tensor in data.items():
        dtype = torch.float32 if key in ("proxy", "full") else torch.float64
        if (
            tensor.shape != shapes[key]
            or tensor.dtype != dtype
            or not tensor.isfinite().all()
        ):
            raise ValueError("Invalid routing tensor")
    if (data["sd"] <= 0).any() or not (
        (data["limits"] > 0) & (data["limits"] < 1)
    ).all():
        raise ValueError("Invalid routing constants")
    return data


class Views:
    """Use the hidden states of the first read for both cheap predictions."""

    def __init__(self, base, coeff):
        self.base, self.coeff = base, coeff

    def __call__(self, h, valid):
        result = self.base(h, valid)
        clean = ((h - self.base.mu) / self.base.sd).clamp(-7, 7) * valid[..., None]
        return result, project(clean, valid, self.coeff)

    def one(self, features):
        n = len(features)
        h = torch.zeros(1, 8, 2560)
        h[0, :n] = torch.as_tensor(features)
        return tuple(x[0] for x in self(h, torch.arange(8)[None] < n))


class SelectivePool:
    def __init__(self, base, extra, wide, coeff, weights, policy):
        self.base = base
        self.reader = copy(base.expert)
        self.reader.heads = Views(base.expert.heads, coeff)
        self.extra = extra
        self.wide = wide
        self.weights = weights
        self.policy = policy

    def __call__(self, readers, rows):
        index, native, proxy = [], [], []
        for i, row in enumerate(rows):
            if eligible(row):
                output = self.reader(row)
                if output is None:
                    continue
                a, b = output
                index.append(i)
                native.append(a)
                proxy.append(b)
        if not index:
            return self.base.pro(readers, rows)
        width = torch.tensor([len(rows[i]["choices"]) for i in index])
        parts = [q[index] for q in readers] + [torch.stack(native)]
        base = agreement(parts, width, self.base.weights)
        cheap = augment(parts, width, torch.stack(proxy), self.weights["proxy"])

        def reader(mask, name):
            ix = mask.nonzero(as_tuple=True)[0].tolist()
            if not ix:
                raise ValueError("Callback on empty subset")
            fn = self.extra if name == "full" else self.wide
            hits = []
            scores = []
            for j, k in enumerate(ix):
                ans = fn(rows[index[k]])
                if ans is not None:
                    hits.append(j)
                    scores.append(ans)
            value = base[ix].clone()
            if hits:
                subset = [ix[l] for l in hits]
                small = [x[subset] for x in parts]
                w = width[subset]
                if name == "full":
                    value[hits] = augment(
                        small, w, torch.stack(scores), self.weights["full"]
                    )
                else:
                    roles, count = zip(*scores, strict=True)
                    value[hits] = whole(
                        small,
                        w,
                        torch.stack(roles),
                        torch.stack(count),
                        self.weights["names"],
                    )
            return value

        z = dispatch(
            base,
            cheap,
            self.policy,
            lambda mask: reader(mask, "full"),
            lambda mask: reader(mask, "context"),
        )
        if len(index) == len(rows):
            return z
        result = self.base.pro(readers, rows).clone()
        result[index] = z
        return result


def attach(parent, extra, cfg, routing):
    weights = {
        "names": parent.weights,
        "full": routing["full"],
        "proxy": routing["proxy"],
    }
    return SelectivePool(parent.prior, extra, parent.reader, cfg, weights, routing)


class ExpertModel(Previous):
    """Load v483 once. The description path and noneligible fallbacks are unchanged."""

    version = "v525"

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
            raise ValueError("v525 requires MLX. Use v400 Pro or Flash on CPU.")
        root = Path(bundle)
        routing = parameters(root)
        super().__init__(
            root / "expert",
            parent_bundle=parent_bundle,
            gemma_dir=gemma_dir,
            inkling_dir=inkling_dir,
            adapter_sha256=adapter_sha256,
            base_dir=base_dir,
            device=device,
        )
        try:
            coeff = self.core.semantic.reader.heads.coeff
            self.core.set_scores = attach(
                self.core.set_scores, self.inkling, coeff, routing
            )
        except BaseException:
            self.close()
            raise

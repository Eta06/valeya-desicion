"""Optional v443 Expert. One Gemma backbone supports two set readers."""

import json
from copy import copy
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from .model import digest
from .expert import _check_files, verify_external, eligible, LocalGemma, PARENT
from .expert_head import Heads, combine, KIND, BITS
from .dynamic import DynamicModel, _SetCore
from .direct import parse, route
from .extended_readers import scope
from .mapped_embeddings import install

MANIFEST_SHA256 = "c0f8986e25018b1c910ab794f47529cf40349685476a82068b548a43b6716f3c"


def verified(bundle):
    root = Path(bundle)
    file = root / "manifest.json"
    if (
        root.is_symlink()
        or file.is_symlink()
        or not file.is_file()
        or digest(file) != MANIFEST_SHA256
    ):
        raise ValueError("Unexpected v443 manifest")
    meta = json.loads(file.read_bytes())
    if meta["parent_sha256"] != PARENT or meta["version"] != "v443":
        raise ValueError("Unexpected v443 parent")
    if set(p.name for p in root.iterdir()) != set(meta["files"]) | {
        "manifest.json"
    } or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Invalid v443 archive")
    _check_files(root, meta["files"])
    return meta


def agreement(readers, widths, parameters):
    """Fuse status, size and membership with the four readers' agreement."""
    if parameters.shape != (42,) or not torch.isfinite(parameters).all():
        raise ValueError("Invalid v443 calibration")
    base = combine(readers, widths, parameters[:22])
    legal = base > -1e3
    raw = torch.stack(readers, -1).masked_fill(~legal[..., None], -1e4)
    conditional = raw[:, 1:256].log_softmax(1)
    p = conditional.exp()
    support = (KIND == 1)[None, :, None].float()
    valid = torch.arange(8)[None, :] < widths[:, None]
    size = widths[:, None, None].float()
    member = torch.einsum("bsk,ws->bwk", p, BITS).clamp(0.0005, 0.9995)
    logits = member.logit() * valid[..., None]
    ideal = logits.clamp_min(0).sum(1, keepdim=True)
    evidence = F.pad(torch.einsum("bwk,ws->bsk", logits, BITS), (0, 0, 1, 1))
    best = conditional.amax(1, keepdim=True)
    # Tie-aware votes are independent of the user-supplied option order.
    v = (conditional == best).float()
    votes = F.pad((v / v.sum(1, keepdim=True)).mean(2, keepdim=True), (0, 0, 1, 1))
    avg = p.mean(2, keepdim=True)
    neg_entropy = (p * conditional).sum(1, keepdim=True)
    divergence = -(avg * avg.clamp_min(1e-12).log()).sum(
        1, keepdim=True
    ) + neg_entropy.mean(2, keepdim=True)
    strength = ((member.mean(2) - 0.5).abs() * valid).sum(1)[:, None, None] / size
    extra = torch.cat(
        [
            support * ((evidence - ideal).clamp(-24, 0) / size.sqrt()),
            support
            * logits.masked_fill(~valid[..., None], -100.0)
            .amax(1, keepdim=True)
            .clamp(-5, 5),
            votes,
            support * votes.amax(1, keepdim=True),
            support * divergence,
            support * strength,
            support * neg_entropy / size,
            support * best / size,
        ],
        2,
    )
    if not torch.isfinite(extra).all():
        raise ValueError("Nonfinite evidence")
    return (base + extra @ parameters[22:]).masked_fill(~legal, -1e4).log_softmax(1)


class AgreementPool:
    def __init__(self, pro, expert, weights):
        self.pro = pro
        self.expert = expert
        self.weights = torch.tensor(weights, dtype=torch.float32)

    def __call__(self, readers, rows):
        active = []
        extra = []
        for i, row in enumerate(rows):
            if eligible(row):
                scores = self.expert(row)
                if scores is not None:
                    active.append(i)
                    extra.append(scores)
        if not active:
            return self.pro(readers, rows)
        width = torch.tensor([len(rows[i]["choices"]) for i in active])
        result = agreement(
            [t[active] for t in readers] + [torch.stack(extra)], width, self.weights
        )
        if len(active) == len(rows):
            return result
        fallback = self.pro(readers, rows).clone()
        fallback[active] = result
        return fallback


def needs_menu(row):
    return bool(eligible(row) and not route(row) and not parse(row) and not scope(row))


def described(row):
    """Keep option IDs and order unchanged when including a nonempty description."""
    choices = []
    for option in row["choices"]:
        name = option["label"]
        detail = option.get("description", "").strip()
        if detail and detail.casefold() not in name.casefold():
            name += " — " + detail
        choices.append(dict(option, label=name))
    return dict(row, choices=choices)


class SemanticMenu:
    def __init__(self, reader, config):
        self.reader = reader
        self.temperature = float(config["temperature"])
        self.bias = torch.tensor(config["status"], dtype=torch.float32)
        if (
            not 0 < self.temperature < 10
            or self.bias.shape != (3,)
            or not self.bias.isfinite().all()
        ):
            raise ValueError("Invalid menu calibration")

    def __call__(self, row):
        if not needs_menu(row):
            return None
        z = self.reader(described(row))
        if z is None:
            return None
        if z.shape != (257,) or not torch.isfinite(z).all():
            raise ValueError("Invalid menu posterior")
        return (
            (z / self.temperature + self.bias[KIND])
            .masked_fill(z < -1e3, -1e4)
            .log_softmax(0)
        )


class MenuCore(_SetCore):
    def packed(self, rows, mentioned):
        if mentioned or self.semantic is None:
            return super().packed(rows, mentioned)
        out = [self.semantic(r) for r in rows]
        if all(z is not None for z in out):
            return torch.stack(out)
        # Preserve shape and row order for legacy fallbacks in mixed batches.
        base = super().packed(rows, False)
        return torch.stack([base[i] if z is None else z for i, z in enumerate(out)])


def menu_heads(folder):
    heads = Heads(folder)
    for i, head in enumerate(heads.nets):
        head.load_state_dict(
            load_file(str(Path(folder) / f"menu-{i}.safetensors")), strict=True
        )
    return heads


class MappedGemma(LocalGemma):
    """Map both large lookup tables read-only and decode only the rows in use."""

    def __init__(self, folder, heads):
        import mlx.core as mx
        from mlx_lm import load

        self.model, self.tokenizer = load(
            str(folder),
            lazy=True,
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        )
        self.model.eval()
        self.encoder = getattr(self.model, "language_model", self.model).model
        install(self.encoder, Path(folder) / "model.safetensors")
        mx.eval(self.model.parameters())
        self.heads = heads


class ExpertModel(DynamicModel):
    """Read named and described choices from a caller's dynamic option list."""

    version = "v443"
    core_type = MenuCore

    def __init__(
        self, bundle, *, parent_bundle, gemma_dir, base_dir=None, device="mlx"
    ):
        if device not in ("auto", "mlx"):
            raise ValueError("v443 Expert requires MLX. Use v400 Pro or Flash on CPU.")
        meta = verified(bundle)
        folder = verify_external(gemma_dir, meta)
        named = Heads(bundle)
        menus = menu_heads(bundle)
        super().__init__(parent_bundle, base_dir=base_dir, device="mlx", profile="pro")
        self.profile = "expert"
        expert = MappedGemma(folder, named)
        other = copy(expert)
        other.heads = menus
        self.core.semantic = SemanticMenu(other, meta["menu"])
        self.core.set_scores = AgreementPool(
            self.core.set_scores, expert, meta["weights"]
        )

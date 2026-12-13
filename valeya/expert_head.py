"""Valeya v431. Permutation-equivariant decision and calibration layers for Gemma states."""

from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

SIZE = torch.tensor([v.bit_count() - 1 for v in range(1, 256)])
KIND = torch.tensor([0] + [1] * 255 + [2])
BITS = ((torch.arange(1, 256)[None, :] >> torch.arange(8)[:, None]) & 1).float()


def _block(width, out):
    return nn.Sequential(nn.Linear(width, out), nn.LayerNorm(out), nn.GELU())


class DecisionHead(nn.Module):
    """Share one vote function across candidates and normalize over all legal sets."""

    def __init__(self):
        super().__init__()
        self.glance = nn.Sequential(
            nn.Identity(),
            nn.Linear(2560, 100, bias=False),
            nn.LayerNorm(100),
            nn.GELU(),
        )
        self.local = _block(200, 112)
        self.vote = nn.Linear(112, 3)
        self.reverse = nn.Sequential(_block(336, 80), nn.Linear(80, 3))
        self.sets = nn.Sequential(_block(255, 144), nn.Linear(144, 11))

    def forward(self, values, valid):
        mask = valid.unsqueeze(-1)
        width = mask.sum(1)
        h = self.glance(values)
        center = (h * mask).sum(1, keepdim=True) / width[:, None]
        x = self.local(torch.cat([h, h - center], 2))
        average = (x * mask).sum(1, keepdim=True) / width[:, None]
        peak = x.masked_fill(~mask, -1e4).amax(1, keepdim=True)
        votes = self.vote(x) + self.reverse(torch.cat([x, x - average, peak - x], 2))
        p = votes.softmax(-1) * mask
        pooled = torch.cat(
            [
                average[:, 0],
                peak[:, 0],
                p.sum(1),
                p.amax(1),
                width / 5,
                p.sort(1, descending=True).values.flatten(1),
            ],
            1,
        )
        views = self.sets(pooled)
        action = views[:, :3].log_softmax(1)
        count = (
            views[:, 3:]
            .masked_fill(torch.arange(8)[None] >= width, -1e4)
            .log_softmax(1)
        )
        legal = (valid.float() @ BITS) == SIZE + 1
        raw = ((votes[..., 1] - votes[..., 0]) @ BITS).masked_fill(~legal, -1e4)
        index = SIZE[None].expand_as(raw)
        maxima = raw.new_full(count.shape, -1e4).scatter_reduce_(
            1, index, raw, reduce="amax"
        )
        delta = (raw - maxima[:, SIZE]).masked_fill(~legal, -1e4)
        normalizer = (
            torch.zeros_like(count)
            .scatter_add_(1, index, delta.exp())
            .clamp_min(1.0e-24)
            .log()
        )
        choice = action[:, 1:2] + count[:, SIZE] + (delta - normalizer[:, SIZE])
        return torch.cat(
            [action[:, :1], choice.masked_fill(~legal, -1e4), action[:, 2:3]], 1
        )


class Heads:
    """Load the two frozen heads after the extension manifest has been verified."""

    def __init__(self, bundle):
        folder = Path(bundle)
        stats = load_file(str(folder / "moments.safetensors"))
        self.mu, self.sd = stats["mu"], stats["sd"]
        self.nets = []
        for i in (0, 1):
            h = DecisionHead()
            h.load_state_dict(
                load_file(str(folder / f"head-{i}.safetensors")), strict=True
            )
            self.nets.append(h.eval().requires_grad_(False))

    @torch.inference_mode()
    def __call__(self, h, valid):
        if (
            h.shape != (len(valid), 8, 2560)
            or valid.shape != (len(h), 8)
            or valid.dtype != torch.bool
        ):
            raise ValueError(
                "Expected padded 2560-dimensional option states and a mask"
            )
        width = valid.sum(1, keepdim=True)
        if (
            (width < 2).any()
            or not torch.equal(valid, torch.arange(8)[None, :] < width)
            or not torch.isfinite(h).all()
        ):
            raise ValueError("Invalid option states")
        x = ((h - self.mu) / self.sd).clamp(-7, 7) * valid[..., None]
        return torch.stack([n(x, valid) for n in self.nets]).mean(0)

    def one(self, features):
        n = len(features)
        h = torch.zeros(1, 8, 2560)
        h[0, :n] = torch.as_tensor(features)
        return self(h, torch.arange(8)[None] < n)[0]


def combine(readers, widths, parameters):
    """Combine three Pro votes with the E4B vote. Both fallback outcomes are enabled."""
    n = len(widths)
    if (
        len(readers) != 4
        or any(a.shape != (n, 257) for a in readers)
        or parameters.shape != (22,)
    ):
        raise ValueError("Unexpected vote shape")
    if ((widths < 2) | (widths > 8)).any():
        raise ValueError("Only 2–8 options are supported")
    valid = torch.arange(257)[None, :] < (1 << widths[:, None])
    valid[:, 256] = True
    raw = torch.stack(readers, 2).masked_fill(~valid[..., None], -1e4)
    sets = raw[:, 1:256]
    positive = valid[:, 1:256, None]
    ids = SIZE[None, :, None].expand_as(sets)
    supported = torch.arange(8)[None, :] < widths[:, None]
    peak = raw.new_full((n, 8, 4), -1e4).scatter_reduce_(1, ids, sets, reduce="amax")
    mass = torch.zeros_like(peak).scatter_add_(
        1, ids, (sets - peak[:, SIZE]).exp() * positive
    )
    grouped = (peak + mass.clamp_min(1.0e-20).log()).masked_fill(
        ~supported[:, :, None], -1e4
    )
    total = grouped.logsumexp(1)
    status = torch.stack([raw[:, 0], total, raw[:, 256]], 1)
    status = (status - status.amax(1, keepdim=True)).clamp(-32, 0).log_softmax(1)
    size = (
        (grouped - total[:, None])
        .clamp(-32, 0)
        .masked_fill(~supported[:, :, None], -1e4)
        .log_softmax(1)
        .clamp_min(-32)
    )
    members = (sets - grouped[:, SIZE]).clamp(-32, 0)
    best = (size[:, SIZE] + members).masked_fill(~positive, -1e4).amax(1)
    pos = (KIND == 1).expand(n, -1)
    abstain = (KIND == 0).expand_as(pos)
    ask = (KIND == 2).expand_as(pos)
    selected = F.pad(SIZE, (1, 1))
    scale = widths.float().log() - math.log(4.0)
    terms = torch.cat(
        [
            status[:, KIND],
            F.pad(size[:, SIZE], (0, 0, 1, 1)),
            F.pad(members, (0, 0, 1, 1)),
            -best[:, None] * pos[..., None],
            torch.stack([abstain * scale[:, None], ask * scale[:, None]], -1),
            torch.stack(
                [
                    abstain,
                    ask,
                    pos & (selected == 0),
                    pos & (selected == widths[:, None] - 1),
                ],
                -1,
            ).float(),
        ],
        -1,
    ).masked_fill(~valid[:, :, None], 0.0)
    if not torch.isfinite(terms).all():
        raise ValueError("Invalid expert scores")
    return (terms @ parameters).masked_fill(~valid, -1.0e4).log_softmax(1)

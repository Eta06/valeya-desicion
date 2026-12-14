"""Probability of a complete answer with three independent support scores per option."""

import torch
from valeya.expert_head import combine, KIND

BITS = ((torch.arange(257)[:, None] >> torch.arange(8)[None, :]) & 1).float()
CARD = BITS.sum(1)
POS = KIND[None] == 1


def dimensions(x, widths):
    if (
        x.shape != (len(widths), 8, 3)
        or x.dtype != torch.float32
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected three finite float32 scores per option")
    if widths.ndim != 1 or (widths < 2).any() or (widths > 8).any():
        raise ValueError("Expected 2–8 options")
    valid = torch.arange(8)[None] < widths[:, None]
    allowed = torch.arange(257)[None] < (1 << widths[:, None])
    allowed[:, 256] = True
    return valid, allowed


def alone(x, valid, allowed):
    """Marginalize all events with any unresolved option into clarification."""
    p = (x / 2).log_softmax(-1) * valid[..., None]
    z = p[:, :, 0].sum(1, keepdim=True) + (p[:, :, 1] - p[:, :, 0]) @ BITS.T
    certain = p[:, :, :2].logsumexp(-1).masked_fill(~valid, 0).sum(1)
    z[:, 256] = (-torch.expm1(certain.clamp(max=-1e-7))).log()
    return z.masked_fill(~allowed, -1e4).log_softmax(1)


def role_evidence(features, stats, allowed):
    x = torch.cat(
        [*features] + [(KIND == k)[None, :, None] * stats[:, None, :] for k in (0, 2)],
        2,
    )
    if x.shape != (*allowed.shape, 24) or not torch.isfinite(x).all():
        raise ValueError("Invalid option score")
    return x.masked_fill(~allowed[..., None], 0.0)


def described_features(x, v, allowed, norm):
    width = v.sum(1, keepdim=True).float()
    u = (x / 2).softmax(-1) * v[..., None]
    no, yes, ask = u.unbind(-1)
    gap = (x[:, :, 1] - x[:, :, 0]).clamp(-18, 18) * v
    top = norm[:, 1:256].log_softmax(1).amax(1, keepdim=True)
    entropy = -(u * u.clamp_min(1e-8).log()).sum(-1)
    stats = torch.cat(
        (
            yes.amax(1, keepdim=True),
            ask.amax(1, keepdim=True),
            entropy.amax(1, keepdim=True),
            yes.sum(1, keepdim=True) / width,
            ask.sum(1, keepdim=True) / width,
            entropy.sum(1, keepdim=True) / width,
            (gap > 0).float().sum(1, keepdim=True) / width,
            gap.abs().masked_fill(~v, 99).amin(1, keepdim=True).clamp_max(10) * 0.25,
            top.clamp_min(-5),
        ),
        1,
    )

    def miss(a):
        return ((a @ BITS.T - a.relu().sum(1, keepdim=True)) / width.sqrt()).clamp(
            -24, 0
        ) * POS

    values = torch.stack(
        (
            miss(yes - no),
            miss(gap),
            miss(yes - 0.5 * v),
            miss(yes - ask),
            POS * (CARD[None] - yes.sum(1, keepdim=True)).abs(),
            POS * (CARD[None] - (gap > 0).sum(1, keepdim=True)).abs(),
        ),
        2,
    )
    return role_evidence([values], stats, allowed)


def menu(base, widths, native, proxy, ink, theta):
    if theta.shape != (46,) or not torch.isfinite(theta).all():
        raise ValueError("Invalid semantic parameters")
    v, legal = dimensions(ink, widths)
    dimensions(native, widths)
    dimensions(proxy, widths)
    readers = [base] + [alone(x, v, legal) for x in (native, proxy, ink)]
    avg = combine(readers, widths, theta[:22])
    other = described_features(ink, v, legal, readers[-1])
    return (avg + other @ theta[22:]).masked_fill(~legal, -1e4).log_softmax(1)

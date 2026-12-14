"""Score the expected movement of two optional local readers, one row at a time."""

import torch
from torch.nn import functional as F

from .expert_head import KIND
from .expert_v443 import agreement
from .expert_v467 import LABEL
from .semantic_support import BITS, CARD, POS, alone, dimensions, role_evidence


def named_features(x, valid, allowed):
    norm = alone(x, valid, allowed)
    w = valid.sum(1, keepdim=True).float()
    prob = (x / 2).softmax(-1) * valid[..., None]
    gap = (x[:, :, 1] - x[:, :, 0]).clamp(-18, 18) * valid
    sets = norm[:, 1:256]
    role = torch.stack((norm[:, 0], sets.logsumexp(1), norm[:, 256]), 1).clamp(-18, 0)
    conditional = sets.log_softmax(1)
    relative = F.pad(conditional.clamp(-24, 0), (1, 1))
    summary = torch.stack((relative, role[:, KIND], norm.clamp(-24, 0)), 2)
    yes = prob[:, :, 1] - prob[:, :, 0]
    entropy = -(prob * prob.clamp_min(1e-12).log()).sum(2)
    diff = yes @ BITS.T - yes.relu().sum(1, keepdim=True)
    match = (gap @ BITS.T - gap.relu().sum(1, keepdim=True)).clamp(min=-30)
    error = (CARD[None] - prob[:, :, 1].sum(1, keepdim=True)).abs()
    member = torch.stack(
        (diff / w.sqrt() * POS, match / w.sqrt() * POS, error * POS), 2
    )
    stats = torch.cat(
        (
            prob[:, :, 2].amax(1, keepdim=True),
            prob[:, :, 1].amax(1, keepdim=True),
            prob[:, :, 1].sum(1, keepdim=True) / w,
            (gap > 0).float().sum(1, keepdim=True) / w,
            (gap.abs().masked_fill(~valid, 99).amin(1, keepdim=True) / 4).clamp_max(3),
            entropy.sum(1, keepdim=True) / w,
            entropy.amax(1, keepdim=True),
            (prob[:, :, 1] + prob[:, :, 0])
            .masked_fill(~valid, 1.0)
            .amin(1, keepdim=True),
            conditional.amax(1, keepdim=True).clamp_min(-6),
        ),
        1,
    )
    return role_evidence([summary, member], stats, allowed)


def named(readers, widths, raw, theta):
    if theta.shape != (66,) or not torch.isfinite(theta).all():
        raise ValueError("Incorrect support weights")
    v, allowed = dimensions(raw, widths)
    z = agreement(readers, widths, theta[:42])
    extra = named_features(raw, v, allowed)
    return (z + extra @ theta[42:]).masked_fill(~allowed, -1e4).log_softmax(1)


def encoded(s):
    p = s.double().exp()
    if not p.isfinite().all() or s.size(1) != 257 or (p.sum(1) - 1).abs().max() > 1e-5:
        raise ValueError("Bad votes")
    top = p.topk(3, dim=1).values
    kinds = p @ torch.nn.functional.one_hot(KIND).double()
    sizes = p @ torch.nn.functional.one_hot(LABEL).double()
    pos = p[:, 1:256]
    ent = -(p * p.clamp_min(1.0e-12).log()).sum(1, keepdim=True)
    strength = sizes[:, 1:9].amax(1, keepdim=True)
    values = torch.cat(
        [
            top,
            top[:, 0:1] - top[:, 1:2],
            ent,
            kinds,
            sizes.topk(3, dim=1).values,
            sizes[:, 1:2],
            strength,
            pos.amax(1, keepdim=True),
            pos.amax(1, keepdim=True) / kinds[:, 1:2].clamp_min(1.0e-8),
        ],
        1,
    )
    return values, (p, kinds, sizes)


def features(a, b):
    if a.shape != b.shape or not torch.equal(a > -1e3, b > -1e3):
        raise ValueError("Menu")
    v, r = encoded(a)
    w, s = encoded(b)
    blocks = [v, w, (v - w).abs()]
    for x, y in zip(r, s, strict=True):
        highest = x == x.amax(1, keepdim=True)
        second = y == y.amax(1, keepdim=True)
        cols = [
            (x - y).abs().sum(1),
            ((x * y).clamp_min(0).sqrt()).sum(1),
            (highest & second).any(1).double(),
            (x * second).sum(1) / second.sum(1),
            (y * highest).sum(1) / highest.sum(1),
        ]
        blocks.append(torch.stack(cols, 1))
    q = torch.cat(blocks, 1)
    return (q * 1.0e9).round() / 1.0e9


def kernel(x, y):
    return torch.exp(-0.5 * torch.cdist(x, y, p=2).square() / x.size(1))


def movements(a, proxy, state):
    """Estimate total variation using only the two distributions already available."""
    z = ((features(a, proxy) - state["mu"]) / state["sd"]).clamp(-4, 4)
    y = kernel(z, state["x"]) @ state["coeff"] + state["avg"]
    if not y.isfinite().all():
        raise ValueError("Nonfinite routing estimate")
    return (y * 1e9).round() / 1e9


def routes(a, proxy, state):
    if a.ndim != 2 or a.shape[1] != 257 or a.shape != proxy.shape:
        raise ValueError("Expected complete event scores")
    if not a.isfinite().all() or not proxy.isfinite().all():
        raise ValueError("Invalid event score")
    change, context = movements(a, proxy, state).unbind(1)
    upper, lower = state["limits"]
    primary = change > upper
    secondary = (context > lower) & ~primary

    def evidence(dist):
        p = dist.double().exp()
        gap = p.topk(2, dim=1).values
        has_support = (p[:, 1:256].sum(1) - p[:, [0, 256]].sum(1)) > 1e-8
        return gap[:, 0] - gap[:, 1], has_support

    gap, selected = evidence(a)
    other, possible = evidence(proxy)
    unstable = (
        (a.argmax(1) != proxy.argmax(1))
        | (gap <= 2 * change.clamp(0, 1))
        | (other <= 0)
    )
    singleton = (LABEL[a.argmax(1)] == 1) & (gap > 1e-8)
    extra = unstable & (selected | possible) & ~singleton
    return primary | extra, secondary & ~extra


def dispatch(a, proxy, state, independent, context):
    """Call a reader only for the subset that was assigned to it."""
    heavy, wide = routes(a, proxy, state)
    if (heavy & wide).any():
        raise ValueError("Duplicate route")
    result = a.clone()
    for mask, read in ((heavy, independent), (wide, context)):
        if not mask.any():
            continue
        out = read(mask)
        if (
            out.shape != result[mask].shape
            or not out.isfinite().all()
            or not torch.equal(out > -1e3, result[mask] > -1e3)
            or not torch.allclose(
                out.double().exp().sum(1),
                torch.ones(len(out), dtype=torch.double),
                atol=1e-5,
            )
        ):
            raise ValueError("Optional reader returned invalid scores")
        result[mask] = out
    return result

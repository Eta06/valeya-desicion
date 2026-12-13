"""Two variable-width set readers. Each reader shares its weights across all options."""

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from .extended_encoder import KEY
from .set_head import Membership


def pack(plans, width):
    # One dummy mention for a label with no literal occurrence.
    m = max(1, max(len(z) for _, v, _ in plans for z in v))
    n = len(plans)
    boundary = np.zeros((n, 8, m, 2), np.int64)
    valid = np.zeros((n, 8), bool)
    context = np.zeros((n, width), bool)
    for i, (_, mentions, (lo, hi)) in enumerate(plans):
        context[i, lo : hi + 1] = True
        valid[i, : len(mentions)] = True
        for j, p in enumerate(mentions):
            if p:
                boundary[i, j, : len(p)] = p
    return tuple(map(torch.from_numpy, (boundary, valid, context)))


def _norm(x, pair):
    return F.layer_norm(x, (x.shape[-1],), *pair, eps=1e-5)


NAMES = (
    "attention.output.dense",
    "attention.output.LayerNorm",
    "intermediate.dense",
    "output.dense",
    "output.LayerNorm",
)


def layout(path, device, shared=None):
    # These compact assets include all head tensors and either six or twelve blocks.
    d = load_file(str(path), device="cpu")
    dim = 768 if shared is not None else 384
    head = Membership(dim)
    head.load_state_dict(
        {k[5:]: d.pop(k) for k in list(d) if k.startswith("head.")}, strict=True
    )
    head.eval().requires_grad_(False)

    def pair(p):
        return tuple(
            d.pop(p + "." + t).to(device=device, dtype=torch.float32)
            for t in ("weight", "bias")
        )

    if shared is None:
        emb = (
            d.pop(KEY).to(device),
            d.pop("word_scale").to(device),
            d.pop("embeddings.position_embeddings.weight").to(device),
            d.pop("embeddings.token_type_embeddings.weight")[0].to(device),
            pair("embeddings.LayerNorm"),
        )
        blocks = []
    else:
        emb = (
            shared.words,
            shared.scales,
            shared.position,
            shared.kind,
            shared.normalization,
        )
        blocks = shared.blocks[:6]
    for j in range(len(blocks), 12):
        p = f"encoder.layer.{j}."
        qkv = tuple(
            torch.cat(t)
            for t in zip(
                *(pair(p + "attention.self." + q) for q in ("query", "key", "value")),
                strict=True,
            )
        )
        blocks.append((qkv, *(pair(p + n) for n in NAMES)))
    if d:
        raise ValueError("Unknown features")
    return emb, blocks, head


def inputs(group):
    w = 8 * ((max(len(p[0]) for p in group) + 7) // 8)
    ids = np.ones((len(group), w), np.int32)
    valid = np.zeros_like(ids, bool)
    for j, (row, _, _) in enumerate(group):
        ids[j, : len(row)] = row
        valid[j, : len(row)] = True
    return ids, valid, pack(group, w)


def torch_forward(ids, valid, emb, blocks):
    ids = torch.as_tensor(ids, device=emb[0].device, dtype=torch.long)
    valid = torch.as_tensor(valid, device=emb[0].device, dtype=torch.bool)
    words, scales, position, kind, ln = emb
    b, n = ids.shape
    dim = words.size(1)
    used = ids.ne(1)
    p = used.int().cumsum(1) * used + 1
    x = _norm((words[ids].float() * scales[ids] + kind) + position[p], ln)
    mask = valid[:, None, None, :]
    for qkv, out, n1, up, down, n2 in blocks:
        q, k, v = (
            F.linear(x, *qkv).reshape(b, n, 3, 12, dim // 12).permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        h = _norm(x + F.linear(a.transpose(1, 2).reshape(b, n, dim), *out), n1)
        x = _norm(h + F.linear(F.gelu(F.linear(h, *up)), *down), n2)
    return x


class Readers:
    def __init__(self, root, profile, doc):
        self.params = (
            layout(root / (profile + ".safetensors"), doc.device, doc),
            layout(root / "mini12.safetensors", doc.device),
        )

    def submit(self, plans):
        result = []
        for group, (emb, blocks, head) in zip(
            zip(*plans, strict=True), self.params, strict=True
        ):
            ids, mask, meta = inputs(group)
            features = torch_forward(ids, mask, emb, blocks)
            result.append(head(features.cpu(), *meta)[0])
        return result

    @staticmethod
    def collect(job):
        return job
